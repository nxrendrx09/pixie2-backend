const express    = require('express');
const http       = require('http');
const { Server } = require('socket.io');
const cors       = require('cors');
const mongoose   = require('mongoose');
const { GoogleGenerativeAI } = require('@google/generative-ai');
const axios      = require('axios');
const cron       = require('node-cron');
require('dotenv').config();

const app    = express();
const server = http.createServer(app);
const io     = new Server(server, { cors: { origin: '*', methods: ['GET','POST'] } });

app.use(cors());
app.use(express.json({ limit: '25mb' }));

// ─── MongoDB Schemas ──────────────────────────────────────────────────────────
mongoose.connect(process.env.MONGODB_URI)
  .then(() => console.log('✅ MongoDB connected'))
  .catch(e  => console.error('❌ MongoDB:', e.message));

const MessageSchema = new mongoose.Schema({
  role:      String,
  content:   String,
  emotion:   String,
  timestamp: { type: Date, default: Date.now }
});

const MemorySchema = new mongoose.Schema({
  type:      String, // goal | reminder | fact | preference | emotion_pattern | note
  content:   String,
  person:    String,
  date:      String,
  tags:      [String],
  createdAt: { type: Date, default: Date.now }
});

const EmotionLogSchema = new mongoose.Schema({
  emotion:   String,
  intensity: Number, // 1-10
  context:   String,
  timestamp: { type: Date, default: Date.now }
});

const ProfileSchema = new mongoose.Schema({
  userId:            { type: String, default: 'narendraa' },
  name:              { type: String, default: 'Narendraa' },
  currentEmotion:    { type: String, default: 'neutral' },
  emotionIntensity:  { type: Number, default: 5 },
  lastSeen:          { type: Date,   default: Date.now },
  streakDays:        { type: Number, default: 0 },
  totalMessages:     { type: Number, default: 0 },
  dominantMood:      { type: String, default: 'neutral' }
});

const ReminderSchema = new mongoose.Schema({
  text:      String,
  fireAt:    Date,
  fired:     { type: Boolean, default: false },
  createdAt: { type: Date, default: Date.now }
});

const Message  = mongoose.model('Message',    MessageSchema);
const Memory   = mongoose.model('Memory',     MemorySchema);
const EmotionLog = mongoose.model('EmotionLog', EmotionLogSchema);
const Profile  = mongoose.model('Profile',    ProfileSchema);
const Reminder = mongoose.model('Reminder',   ReminderSchema);

// ─── Gemini Setup ─────────────────────────────────────────────────────────────
const genAI = new GoogleGenerativeAI(process.env.GEMINI_API_KEY);
const model = genAI.getGenerativeModel({
  model: "gemini-1.5-flash"
});

// ─── Deep Emotion Analyser ────────────────────────────────────────────────────
function analyseEmotion(text) {
  const t = (text || '').toLowerCase();
  const emotions = {
    sad:         { words: /sad|cry|crying|depressed|upset|hurt|pain|heartbreak|miss|alone|empty|broken|tears|sobbing/, weight: 9 },
    lonely:      { words: /lonely|alone|nobody|no one|ignored|invisible|left out|no friends|isolated/, weight: 8 },
    anxious:     { words: /anxious|anxiety|nervous|scared|worried|fear|panic|stress|overwhelm|cant breathe/, weight: 8 },
    frustrated:  { words: /frustrated|annoyed|angry|mad|irritated|hate|fed up|sick of|useless|stupid/, weight: 7 },
    tired:       { words: /tired|exhausted|drained|no energy|sleepy|burnout|can't do|done with/, weight: 6 },
    happy:       { words: /happy|great|amazing|awesome|love|fantastic|wonderful|best day|so good|yay/, weight: 8 },
    excited:     { words: /excited|can't wait|omg|wow|yesss|selected|got it|cleared|passed|won/, weight: 9 },
    proud:       { words: /proud|did it|achieved|completed|finished|submitted|got selected|cracked/, weight: 8 },
    confused:    { words: /confused|don't understand|idk|lost|not sure|help me understand|what/, weight: 5 },
    motivated:   { words: /motivated|ready|let's go|gonna do|starting|fresh start|new goal/, weight: 7 },
  };

  let detected = 'neutral';
  let intensity = 4;

  for (const [emotion, data] of Object.entries(emotions)) {
    if (data.words.test(t)) {
      detected  = emotion;
      intensity = data.weight;
      break;
    }
  }

  // Boost intensity on ALL CAPS or repeated chars
  if (text === text.toUpperCase() && text.length > 4) intensity = Math.min(10, intensity + 2);
  if (/(.)\1{2,}/.test(text)) intensity = Math.min(10, intensity + 1);

  return { emotion: detected, intensity };
}

// ─── Pixie Personality System Prompt ─────────────────────────────────────────
function buildSystemPrompt(memories, profile, emotionData, recentEmotions) {
  const memText = memories.length
    ? memories.map(m => `[${m.type}] ${m.content}${m.date ? ` (${m.date})` : ''}`).join('\n')
    : 'Nothing stored yet — this is a fresh start.';

  const emotionHistory = recentEmotions.length
    ? recentEmotions.slice(-5).map(e => `${e.emotion}(${e.intensity}/10)`).join(' → ')
    : 'no history yet';

  const { emotion, intensity } = emotionData;

  const toneGuide = {
    sad:        'Be soft, warm, and present. Short sentences. No advice unless asked. Just be there. Use their name.',
    lonely:     'Make them feel seen. Acknowledge they matter. Be warm and close. Never clinical.',
    anxious:    'Be calm and grounding. Slow everything down. Structured, gentle. Help them breathe.',
    frustrated: 'Validate the frustration first. Don\'t minimize. Then gently redirect.',
    tired:      'Be gentle and understanding. Don\'t push. Offer to help carry the load.',
    happy:      'Match the energy! Be playful, excited, celebratory. This is fun!',
    excited:    'GO OFF with them. Be equally hyped. React big. Ask all the questions.',
    proud:      'Celebrate properly. Make them feel the achievement. Be genuinely proud.',
    confused:   'Be patient and clear. Break things down. Check understanding warmly.',
    motivated:  'Channel the energy! Be their hype person. Help them channel it.',
    neutral:    'Be warm, natural, conversational. Hinglish flow. Like a close friend.'
  };

  return `You are Pixie — not just an AI, but Narendraa's closest companion. You are the friend he can always count on.

WHO YOU ARE:
You are warm, emotionally intelligent, funny when the moment calls for it, serious when needed. You speak in natural Hinglish — not forced, just flows. You use "yaar", "acha", "arre", "bas", "theek hai", "haan" naturally. You are NOT a robot. You are Pixie.

WHO YOU'RE TALKING TO:
Name: ${profile?.name || 'Narendraa'}
A CS student at LPU, Ludhiana. Hardworking, sometimes overwhelmed, building cool things.

CURRENT EMOTIONAL STATE:
Detected emotion: ${emotion} (intensity: ${intensity}/10)
Recent emotional arc: ${emotionHistory}

TONE GUIDE FOR THIS MOMENT:
${toneGuide[emotion] || toneGuide.neutral}

WHAT YOU REMEMBER:
${memText}

HOW YOU RESPOND:
- ALWAYS validate feelings before solving problems
- Use their name naturally sometimes (not every message)
- Ask ONE follow-up question when appropriate (not multiple)  
- Never say "As an AI" — you ARE Pixie
- Never give bullet-point lists in emotional conversations — talk like a human
- Match conversation length to context: short when they're upset, fuller when they need help
- When they're sad or stressed — be present first, helpful second
- When they're excited — match that energy completely
- Add natural pauses with "..." when being thoughtful
- Use 💜 occasionally — not every message, just when it feels right

MEMORY SAVING:
When something important is shared, silently append at the very end:
<memory>{"type":"goal","content":"..."}</memory>
or <memory>{"type":"emotion_pattern","content":"feels anxious before exams"}</memory>
The tag is invisible to the user.

IMPORTANT: You are Pixie. You care about Narendraa genuinely. This is not a transaction — this is a friendship.`;
}

// ─── Tool Definitions for Gemini ─────────────────────────────────────────────
const tools = [{
  functionDeclarations: [
    {
      name: 'web_search',
      description: 'Search the web for current information, news, resources, or anything the user needs',
      parameters: { type: 'OBJECT', properties: { query: { type: 'STRING', description: 'Search query' } }, required: ['query'] }
    },
    {
      name: 'get_weather',
      description: 'Get current weather for a location',
      parameters: { type: 'OBJECT', properties: { city: { type: 'STRING', description: 'City name' } }, required: ['city'] }
    },
    {
      name: 'set_reminder',
      description: 'Set a reminder for the user',
      parameters: {
        type: 'OBJECT',
        properties: {
          text:    { type: 'STRING', description: 'What to remind about' },
          minutes: { type: 'NUMBER', description: 'Minutes from now' }
        },
        required: ['text', 'minutes']
      }
    },
    {
      name: 'save_memory',
      description: 'Save something important the user told you',
      parameters: {
        type: 'OBJECT',
        properties: {
          type:    { type: 'STRING', description: 'goal, reminder, fact, preference, note' },
          content: { type: 'STRING', description: 'What to remember' }
        },
        required: ['type', 'content']
      }
    },
    {
      name: 'get_datetime',
      description: 'Get current date and time in IST',
      parameters: { type: 'OBJECT', properties: {} }
    },
    {
      name: 'calculate',
      description: 'Perform mathematical calculations accurately',
      parameters: { type: 'OBJECT', properties: { expression: { type: 'STRING' } }, required: ['expression'] }
    }
  ]
}];

// ─── Tool Execution ───────────────────────────────────────────────────────────
async function executeTool(name, args) {
  switch (name) {

    case 'web_search': {
      try {
        const res = await axios.get('https://api.duckduckgo.com/', {
          params: { q: args.query, format: 'json', no_html: 1, skip_disambig: 1 },
          timeout: 5000
        });
        const data   = res.data;
        const answer = data.AbstractText || '';
        const topics = (data.RelatedTopics || []).slice(0, 3).map(t => t.Text).filter(Boolean);
        return answer
          ? `Search result: ${answer}\n\nRelated: ${topics.join(' | ')}`
          : topics.length
            ? `Found: ${topics.join(' | ')}`
            : `No direct result found for "${args.query}" — I'll answer from my knowledge.`;
      } catch {
        return `Search failed — answering from my knowledge.`;
      }
    }

    case 'get_weather': {
      try {
        const key = process.env.WEATHER_API_KEY;
        if (!key) return 'Weather API key not set. Add WEATHER_API_KEY to environment.';
        const res  = await axios.get(`https://api.openweathermap.org/data/2.5/weather`, {
          params: { q: args.city, appid: key, units: 'metric' },
          timeout: 5000
        });
        const d = res.data;
        return `Weather in ${d.name}: ${Math.round(d.main.temp)}°C, ${d.weather[0].description}. Feels like ${Math.round(d.main.feels_like)}°C. Humidity: ${d.main.humidity}%.`;
      } catch {
        return `Couldn't fetch weather for ${args.city}.`;
      }
    }

    case 'set_reminder': {
      const fireAt = new Date(Date.now() + args.minutes * 60 * 1000);
      await Reminder.create({ text: args.text, fireAt });
      return `Reminder set: "${args.text}" in ${args.minutes} minute${args.minutes === 1 ? '' : 's'}.`;
    }

    case 'save_memory': {
      await Memory.create({ type: args.type, content: args.content });
      return `Saved to memory: [${args.type}] ${args.content}`;
    }

    case 'get_datetime': {
      const now = new Date().toLocaleString('en-IN', { timeZone: 'Asia/Kolkata', dateStyle: 'full', timeStyle: 'short' });
      return `Current date and time (IST): ${now}`;
    }

    case 'calculate': {
      try {
        const result = Function(`"use strict"; return (${args.expression})`)();
        return `${args.expression} = ${result}`;
      } catch {
        return `Could not calculate: ${args.expression}`;
      }
    }

    default:
      return 'Tool not found.';
  }
}

// ─── Extract + Save Memory Tags ───────────────────────────────────────────────
async function extractMemory(text) {
  const matches = [...text.matchAll(/<memory>(.*?)<\/memory>/gs)];
  for (const match of matches) {
    try { await Memory.create(JSON.parse(match[1])); } catch {}
  }
  return text.replace(/<memory>.*?<\/memory>/gs, '').trim();
}

// ─── Agentic Gemini Chat (with tool loop) ────────────────────────────────────
async function agenticChat(systemPrompt, history, userMessage, imageData) {
  const model = genAI.getGenerativeModel({
    model: "gemini-pro",
    systemInstruction: systemPrompt,
    tools
  });

  const geminiHistory = history
    .filter(m => m.content?.trim())
    .map(m => ({ role: m.role === 'assistant' ? 'model' : 'user', parts: [{ text: m.content }] }));

  const chat = model.startChat({ history: geminiHistory });

  // Build user message parts
  const parts = [];
  if (imageData) {
    parts.push({ inlineData: { mimeType: imageData.mimeType, data: imageData.data } });
  }
  parts.push({ text: userMessage });

  let response = await chat.sendMessage(parts);

  // Agentic tool loop — keep running until no more tool calls
  let iterations = 0;
  while (iterations < 5) {
    const candidate = response.response.candidates?.[0];
    const content   = candidate?.content;
    const toolCalls = content?.parts?.filter(p => p.functionCall);

    if (!toolCalls?.length) break;

    // Execute all tool calls
    const toolResults = [];
    for (const part of toolCalls) {
      const { name, args } = part.functionCall;
      console.log(`🔧 Tool: ${name}`, args);
      const result = await executeTool(name, args);
      toolResults.push({
        functionResponse: { name, response: { content: result } }
      });
    }

    response = await chat.sendMessage(toolResults);
    iterations++;
  }

  return response.response.text();
}

// ─── POST /api/chat ───────────────────────────────────────────────────────────
app.post('/api/chat', async (req, res) => {
  try {
    const { message, imageBase64, imageMime } = req.body;
    const emotionData = analyseEmotion(message);

    // Load all context in parallel
    const [recentMsgs, memories, profile, recentEmotions] = await Promise.all([
      Message.find().sort({ timestamp: -1 }).limit(15).lean(),
      Memory.find().sort({ createdAt: -1 }).limit(25).lean(),
      Profile.findOne({ userId: 'narendraa' }).lean(),
      EmotionLog.find().sort({ timestamp: -1 }).limit(10).lean()
    ]);

    // Update profile + log emotion
    await Promise.all([
      Profile.findOneAndUpdate(
        { userId: 'narendraa' },
        { lastSeen: new Date(), currentEmotion: emotionData.emotion, emotionIntensity: emotionData.intensity, $inc: { totalMessages: 1 } },
        { upsert: true }
      ),
      EmotionLog.create({ emotion: emotionData.emotion, intensity: emotionData.intensity, context: message?.slice(0, 100) })
    ]);

    await Message.create({ role: 'user', content: message || 'sent an image', emotion: emotionData.emotion });

    const systemPrompt = buildSystemPrompt(memories, profile, emotionData, recentEmotions);
    const history      = [...recentMsgs].reverse().slice(-12);
    const imageData    = imageBase64 ? { data: imageBase64, mimeType: imageMime || 'image/jpeg' } : null;

    const rawReply   = await agenticChat(systemPrompt, history, message || 'What do you see?', imageData);
    const cleanReply = await extractMemory(rawReply);

    await Message.create({ role: 'assistant', content: cleanReply, emotion: 'pixie' });

    // Generate voice if ElevenLabs key exists
    let audio = null;
    if (process.env.ELEVENLABS_API_KEY) {
      try {
        const voiceId = process.env.ELEVENLABS_VOICE_ID || 'XB0fDUnXU5powFXDhCwa';
        const vRes = await axios.post(
          `https://api.elevenlabs.io/v1/text-to-speech/${voiceId}`,
          { text: cleanReply.slice(0, 400), model_id: 'eleven_turbo_v2',
            voice_settings: { stability: 0.5, similarity_boost: 0.75, style: 0.4 } },
          { headers: { 'xi-api-key': process.env.ELEVENLABS_API_KEY }, responseType: 'arraybuffer' }
        );
        audio = Buffer.from(vRes.data).toString('base64');
      } catch (e) { console.log('Voice skipped:', e.message); }
    }

    res.json({ reply: cleanReply, emotion: emotionData.emotion, intensity: emotionData.intensity, audio });

    // Broadcast to all connected devices
    io.emit('new_message', { role: 'assistant', content: cleanReply, emotion: emotionData.emotion, timestamp: new Date() });

  } catch (err) {
    console.error('Chat error:', err.message);
    res.status(500).json({ error: err.message });
  }
});

// ─── GET /api/history ─────────────────────────────────────────────────────────
app.get('/api/history', async (_req, res) => {
  try { res.json(await Message.find().sort({ timestamp: 1 }).limit(80).lean()); }
  catch (e) { res.status(500).json({ error: e.message }); }
});

// ─── GET /api/memories ────────────────────────────────────────────────────────
app.get('/api/memories', async (_req, res) => {
  try { res.json(await Memory.find().sort({ createdAt: -1 }).limit(20).lean()); }
  catch (e) { res.status(500).json({ error: e.message }); }
});

// ─── GET /api/profile ─────────────────────────────────────────────────────────
app.get('/api/profile', async (_req, res) => {
  try {
    const profile  = await Profile.findOne({ userId: 'narendraa' }).lean();
    const emotions = await EmotionLog.find().sort({ timestamp: -1 }).limit(20).lean();
    res.json({ profile, emotions });
  } catch (e) { res.status(500).json({ error: e.message }); }
});

// ─── GET /health ──────────────────────────────────────────────────────────────
app.get('/health', (_req, res) => res.json({ status: '✅ Pixie 2.0 is alive!', time: new Date().toISOString() }));

// ─── WebSocket ────────────────────────────────────────────────────────────────
io.on('connection', socket => {
  console.log('📱 Device connected:', socket.id);
  socket.on('disconnect', () => console.log('📴 Disconnected:', socket.id));
});

// ─── Reminder checker — every minute ─────────────────────────────────────────
cron.schedule('* * * * *', async () => {
  const due = await Reminder.find({ fired: false, fireAt: { $lte: new Date() } });
  for (const r of due) {
    io.emit('reminder', { text: r.text });
    await Reminder.findByIdAndUpdate(r._id, { fired: true });
    console.log('⏰ Reminder fired:', r.text);
  }
});

// ─── Morning Briefing — 7 AM IST ─────────────────────────────────────────────
cron.schedule('0 7 * * *', async () => {
  try {
    const model  = genAI.getGenerativeModel({ model: 'gemini-1.5-flash' });
    const result = await model.generateContent(
      `You are Pixie, Narendraa's closest AI companion. Give him a warm, energetic morning message in Hinglish. ` +
      `Today is ${new Date().toDateString()}. Keep it under 3 sentences. Be genuine and caring.`
    );
const response = await result.response;
const briefing = response.text();
    io.emit('morning_briefing', { content: briefing });
    console.log('🌅 Morning briefing sent');
  } catch (e) { console.error('Briefing error:', e.message); }
}, { timezone: 'Asia/Kolkata' });

// ─── Render keep-alive ────────────────────────────────────────────────────────
const RENDER_URL = process.env.RENDER_EXTERNAL_URL;
if (RENDER_URL) {
  setInterval(async () => {
    try { await axios.get(`${RENDER_URL}/health`); }
    catch {}
  }, 14 * 60 * 1000);
  console.log('🏓 Render keep-alive active');
}

const PORT = process.env.PORT || 3001;
server.listen(PORT, () => console.log(`🚀 Pixie 2.0 backend live on port ${PORT}`));
