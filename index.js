import express from 'express';
import { createServer } from 'http';
import { WebSocketServer } from 'ws';
import path from 'path';
import fs from 'fs';
import { fileURLToPath } from 'url';
import crypto from 'crypto';
import OpenAI from 'openai';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const PORT = process.env.PORT || 3000;
const DAY = 24 * 60 * 60 * 1000;

// ---------- Config (all optional except at least one AI provider) ----------
const WEBHOOK_SECRET = process.env.GITHUB_WEBHOOK_SECRET;
const ADMIN_KEY = process.env.ADMIN_CLUSTER_KEY;
// KILO_FREE is the API KEY. The model id is a separate variable (it was wrongly using the key as the model name).
const KILO_MODEL = process.env.KILO_MODEL || 'kilo-auto/free';
// Set this to a vision-capable model on KILO so the server provider can read screenshots.
const KILO_VISION_MODEL = process.env.KILO_VISION_MODEL || '';
const CF_MODEL = process.env.CF_MODEL || '@cf/meta/llama-3.3-70b-instruct-fp8-fast';
const CF_VISION_MODEL = process.env.CF_VISION_MODEL || '@cf/meta/llama-4-scout-17b-16e-instruct';
// If Kilo sends nothing for this long, give up and use the fallback instead of making the user wait.
const KILO_FIRST_TOKEN_MS = Number(process.env.KILO_FIRST_TOKEN_MS) || 20000;
const MAX_TOKENS = Number(process.env.MAX_TOKENS) || 1500;
const MAX_MSG_CHARS = 120000;
const HISTORY_BUDGET = 100000;

if (!WEBHOOK_SECRET) console.warn('⚠️ GITHUB_WEBHOOK_SECRET is not set: the /webhook auto-update route is disabled.');
if (!ADMIN_KEY) console.warn('⚠️ ADMIN_CLUSTER_KEY is not set: the admin panel is disabled.');

class UserError extends Error {}

// ---------- State ----------
let siteVersion = Date.now().toString();
const startedAt = Date.now();
const visitors = new Map(); // ip -> visitor record
let visitorSeq = 0;
const stats = { requests: 0 };
const neurons = { total: 10000, used: 0, resetTime: Date.now() + DAY };
const cooldowns = {}; // cloudflare account index -> timestamp when usable again
const adminTokens = new Map(); // token -> expiry
const buckets = new Map(); // rate limit buckets

function rollNeurons() {
    if (Date.now() > neurons.resetTime) {
        neurons.used = 0;
        neurons.resetTime = Date.now() + DAY;
    }
}

function hit(key, limit, windowMs) {
    const now = Date.now();
    let b = buckets.get(key);
    if (!b || now > b.reset) {
        b = { count: 0, reset: now + windowMs };
        buckets.set(key, b);
    }
    b.count++;
    return b.count <= limit;
}
setInterval(() => {
    const now = Date.now();
    for (const [k, b] of buckets) if (now > b.reset) buckets.delete(k);
    for (const [t, exp] of adminTokens) if (exp < now) adminTokens.delete(t);
}, 60000).unref();

function safeEqual(a, b) {
    const ha = crypto.createHash('sha256').update(String(a)).digest();
    const hb = crypto.createHash('sha256').update(String(b)).digest();
    return crypto.timingSafeEqual(ha, hb);
}

// ---------- Visitors ----------
async function lookupGeo(v) {
    try {
        const r = await fetch(`https://ipwho.is/${encodeURIComponent(v.ip)}?fields=success,country,flag`, {
            signal: AbortSignal.timeout(3000)
        });
        const d = await r.json();
        if (d.success) {
            v.country = String(d.country || '').slice(0, 60);
            v.flag = String(d.flag?.emoji || '').slice(0, 8);
        }
    } catch { /* geo is cosmetic */ }
}

function touchVisitor(ip) {
    let v = visitors.get(ip);
    if (!v) {
        if (visitors.size >= 500) {
            const oldest = [...visitors.values()].filter(x => !x.timeout).sort((a, b) => a.lastSeen - b.lastSeen)[0];
            if (oldest) visitors.delete(oldest.ip);
        }
        v = { user: `USER#${++visitorSeq}`, ip, country: '', flag: '', requests: 0, lastSeen: Date.now(), timeout: false };
        visitors.set(ip, v);
        lookupGeo(v);
    }
    v.lastSeen = Date.now();
    return v;
}

// ---------- AI providers ----------
function getAccounts() {
    const accounts = [];
    for (let i = 1; i <= 10; i++) {
        const id = process.env[`CF_ACCOUNT_ID_${i}`];
        const token = process.env[`CF_TOKEN_${i}`];
        if (id && token) accounts.push({ index: i - 1, id, token });
    }
    return accounts;
}

const KILO = process.env.KILO_FREE
    ? new OpenAI({ apiKey: process.env.KILO_FREE, baseURL: 'https://ai-gateway.kilo.ai/api/v1' })
    : null;

function baseSystem(custom) {
    const base = `You are the assistant inside Cluster Sync Engine, a chat app. Today is ${new Date().toDateString()}. Be direct and accurate. Use Markdown, and put code in fenced blocks with a language tag. If the user attaches images, analyze them. If you cannot see an attached image, say so instead of guessing.`;
    return custom ? `${base}\n\nUser's custom instructions:\n${custom}` : base;
}

function toOpenAI(system, messages, vision) {
    const out = [{ role: 'system', content: system }];
    for (const m of messages) {
        const n = m.images?.length || 0;
        if (n && vision && m.role === 'user') {
            out.push({
                role: 'user',
                content: [
                    { type: 'text', text: m.content || 'Please look at the attached image(s).' },
                    ...m.images.map(url => ({ type: 'image_url', image_url: { url } }))
                ]
            });
        } else {
            out.push({ role: m.role, content: n ? `[${n} image(s) omitted]\n${m.content}` : m.content });
        }
    }
    return out;
}

async function streamKilo(messages, system, signal, onDelta, onThought) {
    const anyImages = messages.some(m => m.images?.length);
    const vision = anyImages && !!KILO_VISION_MODEL;
    const ctl = new AbortController();
    const onAbort = () => ctl.abort();
    signal.addEventListener('abort', onAbort);
    let timer = setTimeout(() => ctl.abort(), KILO_FIRST_TOKEN_MS);
    const gotData = () => { if (timer) { clearTimeout(timer); timer = null; } };
    try {
        const stream = await KILO.chat.completions.create({
            model: vision ? KILO_VISION_MODEL : KILO_MODEL,
            messages: toOpenAI(system, messages, vision),
            max_tokens: MAX_TOKENS,
            stream: true
        }, { signal: ctl.signal });
        for await (const chunk of stream) {
            const d = chunk.choices?.[0]?.delta;
            if (!d) continue;
            // Gateways name the reasoning field differently; accept both.
            const thought = d.reasoning_content || d.reasoning;
            if (thought) { gotData(); onThought(thought); }
            if (d.content) { gotData(); onDelta(d.content); }
        }
    } catch (e) {
        if (!signal.aborted && ctl.signal.aborted) throw new Error(`no answer within ${KILO_FIRST_TOKEN_MS / 1000}s`);
        throw e;
    } finally {
        gotData();
        signal.removeEventListener('abort', onAbort);
    }
}

async function runCloudflare(messages, system, signal, onDelta, onThought) {
    const accounts = getAccounts();
    if (!accounts.length) throw new UserError('Cloudflare is not configured on the server.');
    rollNeurons();
    if (neurons.used >= neurons.total) throw new UserError('The daily Cloudflare allocation is used up. It resets in 24 hours.');

    const anyImages = messages.some(m => m.images?.length);
    const model = anyImages ? CF_VISION_MODEL : CF_MODEL;
    const body = JSON.stringify({ messages: toOpenAI(system, messages, anyImages), max_tokens: MAX_TOKENS, stream: true });
    let lastErr = null;

    for (const acc of accounts) {
        if ((cooldowns[acc.index] || 0) > Date.now()) continue;
        try {
            const r = await fetch(`https://api.cloudflare.com/client/v4/accounts/${acc.id}/ai/run/${model}`, {
                method: 'POST',
                headers: { Authorization: `Bearer ${acc.token}`, 'Content-Type': 'application/json' },
                body,
                signal
            });
            const isJson = (r.headers.get('content-type') || '').includes('application/json');

            if (r.ok && !isJson) {
                // Streaming reply: lines like  data: {"response":"..."}  (or OpenAI-style choices[].delta)
                const reader = r.body.getReader(), dec = new TextDecoder();
                let buf = '', got = false;
                for (;;) {
                    const { done, value } = await reader.read();
                    if (done) break;
                    buf += dec.decode(value, { stream: true });
                    let i;
                    while ((i = buf.indexOf('\n')) >= 0) {
                        const line = buf.slice(0, i).trim(); buf = buf.slice(i + 1);
                        if (!line.startsWith('data:')) continue;
                        const payload = line.slice(5).trim();
                        if (!payload || payload === '[DONE]') continue;
                        let j; try { j = JSON.parse(payload); } catch (e) { continue; }
                        const d = j.choices?.[0]?.delta;
                        const thought = d?.reasoning_content || d?.reasoning;
                        const text = (typeof j.response === 'string' ? j.response : '') || d?.content || '';
                        if (thought) onThought(thought);
                        if (text) { got = true; onDelta(text); }
                    }
                }
                if (!got) throw new Error('empty reply from Cloudflare');
                neurons.used += 15;
                return;
            }

            const data = await r.json().catch(() => ({}));
            if (r.ok && data.success) {
                // Model did not stream: send the whole reply at once.
                const text = String(data.result?.response ?? data.result?.choices?.[0]?.message?.content ?? '');
                if (!text) throw new Error('empty reply from Cloudflare');
                neurons.used += 15;
                onDelta(text);
                return;
            }
            const errText = JSON.stringify(data.errors || data);
            if (/5021|context window/i.test(errText)) {
                throw new UserError('That conversation is too long for this model. Shorten it or start a new chat.');
            }
            const daily = /4006|daily free allocation/i.test(errText);
            if (r.status === 429 || daily) {
                cooldowns[acc.index] = Date.now() + (daily ? DAY : 10 * 60 * 1000);
            } else if (r.status >= 500) {
                cooldowns[acc.index] = Date.now() + 2 * 60 * 1000;
            }
            // other errors (deprecated/unknown model, bad request) are config problems, not account problems: no cooldown
            lastErr = new Error(errText.slice(0, 200));
        } catch (e) {
            if (e instanceof UserError || signal.aborted) throw e;
            if (!/empty reply/.test(e.message)) cooldowns[acc.index] = Date.now() + 2 * 60 * 1000;
            lastErr = e;
        }
    }
    if (lastErr) throw new Error(`Cloudflare failed: ${lastErr.message}`);
    throw new UserError('All Cloudflare profiles are cooling down. Try again later.');
}

function parseChat(body) {
    const msgs = body?.messages;
    if (!Array.isArray(msgs) || !msgs.length || msgs.length > 80) throw new UserError('Bad request: no messages.');
    const out = [];
    let imgCount = 0;
    for (const m of msgs) {
        if (!m || (m.role !== 'user' && m.role !== 'assistant')) throw new UserError('Bad request: invalid role.');
        const content = String(m.content ?? '').slice(0, MAX_MSG_CHARS);
        let images = [];
        if (Array.isArray(m.images)) {
            images = m.images.filter(u => typeof u === 'string' && u.startsWith('data:image/') && u.length < 4_000_000).slice(0, 8);
            imgCount += images.length;
        }
        out.push({ role: m.role, content, images });
    }
    if (imgCount > 16) throw new UserError('Too many images in one request.');
    if (out.at(-1).role !== 'user') throw new UserError('Bad request: the last message must be from the user.');

    let budget = HISTORY_BUDGET;
    const kept = [];
    for (let i = out.length - 1; i >= 0; i--) {
        budget -= out[i].content.length;
        if (budget < 0 && kept.length) break;
        kept.unshift(out[i]);
    }
    return {
        messages: kept,
        custom: String(body.system || '').slice(0, 8000).trim(),
        provider: body.provider === 'cloudflare' ? 'cloudflare' : (FREE[body.provider] ? body.provider : 'KILO')
    };
}

// ---------- More free AI providers (OpenAI-compatible; each turns on when its key is set on Render) ----------
const FREE_FIRST_TOKEN_MS = Number(process.env.FREE_FIRST_TOKEN_MS) || 15000;
const FREE_DEFS = [
    { id: 'groq', label: 'Groq (Llama)', url: 'https://api.groq.com/openai/v1', key: 'GROQ_API_KEY', model: 'GROQ_MODEL', dflt: 'llama-3.3-70b-versatile' },
    { id: 'gemini', label: 'Google Gemini', url: 'https://generativelanguage.googleapis.com/v1beta/openai/', key: 'GEMINI_API_KEY', model: 'GEMINI_MODEL', dflt: 'gemini-3.5-flash', vision: true },
    { id: 'openrouter', label: 'OpenRouter (free)', url: 'https://openrouter.ai/api/v1', key: 'OPENROUTER_API_KEY', model: 'OPENROUTER_MODEL', dflt: 'nvidia/nemotron-3-super-120b-a12b:free' },
    { id: 'cerebras', label: 'Cerebras', url: 'https://api.cerebras.ai/v1', key: 'CEREBRAS_API_KEY', model: 'CEREBRAS_MODEL', dflt: '' },
    { id: 'nvidia', label: 'NVIDIA NIM', url: 'https://integrate.api.nvidia.com/v1', key: 'NVIDIA_API_KEY', model: 'NVIDIA_MODEL', dflt: '' },
    { id: 'mistral', label: 'Mistral', url: 'https://api.mistral.ai/v1', key: 'MISTRAL_API_KEY', model: 'MISTRAL_MODEL', dflt: 'mistral-small-latest' }
];
const FREE = {};
for (const d of FREE_DEFS) {
    const apiKey = process.env[d.key], model = process.env[d.model] || d.dflt;
    if (apiKey && model) FREE[d.id] = { ...d, modelName: model, client: new OpenAI({ apiKey, baseURL: d.url, maxRetries: 0 }) };
}
const labelOf = n => n === 'kilo' ? 'Kilo Auto' : n === 'cloudflare' ? 'Cloudflare' : (FREE[n]?.label || n);
async function streamFree(p, messages, system, signal, onDelta, onThought) {
    const vision = !!p.vision && messages.some(m => m.images?.length);
    const ctl = new AbortController();
    const onAbort = () => ctl.abort();
    signal.addEventListener('abort', onAbort);
    let timer = setTimeout(() => ctl.abort(), FREE_FIRST_TOKEN_MS);
    const gotData = () => { if (timer) { clearTimeout(timer); timer = null; } };
    try {
        const stream = await p.client.chat.completions.create({ model: p.modelName, messages: toOpenAI(system, messages, vision), max_tokens: MAX_TOKENS, stream: true }, { signal: ctl.signal });
        for await (const chunk of stream) {
            const d = chunk.choices?.[0]?.delta;
            if (!d) continue;
            const thought = d.reasoning_content || d.reasoning;
            if (thought) { gotData(); onThought(thought); }
            if (d.content) { gotData(); onDelta(d.content); }
        }
    } catch (e) {
        if (!signal.aborted && ctl.signal.aborted) throw new Error(`no answer within ${FREE_FIRST_TOKEN_MS / 1000}s`);
        throw e;
    } finally {
        gotData();
        signal.removeEventListener('abort', onAbort);
    }
}

// ---------- App ----------
const app = express();
app.set('trust proxy', 1); // Render sits behind one proxy
app.use(express.json({ limit: '25mb', verify: (req, res, buf) => { req.rawBody = buf; } }));
app.use((req, res, next) => {
    res.setHeader('X-Content-Type-Options', 'nosniff');
    res.setHeader('X-Frame-Options', 'DENY');
    res.setHeader('Referrer-Policy', 'strict-origin-when-cross-origin');
    next();
});

// Serve only the page and /assets, not the whole repo (Index.js, package.json, etc.)
const htmlFile = ['index.html', 'Index.html'].find(f => fs.existsSync(path.join(__dirname, f)));
app.get('/', (req, res) => {
    if (!htmlFile) return res.status(500).send('index.html is missing.');
    res.sendFile(path.join(__dirname, htmlFile));
});
app.use('/assets', express.static(path.join(__dirname, 'assets')));
// Round 20: service worker (notifications that work on phones) and web app manifest (Install button)
app.get('/sw.js', (req, res) => {
    res.type('application/javascript').set('Cache-Control', 'no-cache').send("self.addEventListener('install',()=>self.skipWaiting());self.addEventListener('activate',e=>e.waitUntil(self.clients.claim()));self.addEventListener('fetch',()=>{});self.addEventListener('notificationclick',e=>{e.notification.close();e.waitUntil(self.clients.matchAll({type:'window',includeUncontrolled:true}).then(l=>{for(const c of l){if('focus' in c)return c.focus();}return self.clients.openWindow('/');}));});");
});
app.get('/manifest.webmanifest', (req, res) => {
    res.type('application/manifest+json').json({ name: 'Cluster Sync Engine', short_name: 'Cluster Sync', start_url: '/', display: 'standalone', background_color: '#faf9f5', theme_color: '#0c7c75', icons: [{ src: '/assets/icon-192.png', sizes: '192x192', type: 'image/png' }, { src: '/assets/icon-512.png', sizes: '512x512', type: 'image/png' }] });
});

const server = createServer(app);
const wss = new WebSocketServer({ server });

app.get('/api/version', (req, res) => res.json({ version: siteVersion }));

app.get('/api/config', (req, res) => {
    const cf = getAccounts().length > 0;
    res.json({
        version: siteVersion,
        KILO: !!KILO,
        cloudflare: cf,
        free: Object.values(FREE).map(f => ({ id: f.id, label: f.label, vision: !!f.vision })),
        vision: !!(KILO && KILO_VISION_MODEL) || cf
    });
});

app.post('/api/register-visitor', (req, res) => {
    touchVisitor(req.ip);
    res.json({ success: true });
});

// Streaming chat over Server-Sent Events
// ---------- Web search (Perplexity-style sources; no API key needed) ----------
const SEARCH_UA = 'Mozilla/5.0 (compatible; ClusterSyncBot/1.0)';
const searchCache = new Map();
function stripTags(s) {
    return String(s || '').replace(/<[^>]*>/g, '').replace(/&amp;/g, '&').replace(/&quot;/g, '"').replace(/&#x27;|&#39;/g, "'").replace(/&lt;/g, '<').replace(/&gt;/g, '>').replace(/\s+/g, ' ').trim();
}
async function searchDDG(q, signal) {
    const r = await fetch('https://html.duckduckgo.com/html/', {
        method: 'POST', signal,
        headers: { 'Content-Type': 'application/x-www-form-urlencoded', 'User-Agent': SEARCH_UA },
        body: 'q=' + encodeURIComponent(q)
    });
    if (!r.ok) return [];
    const html = await r.text(), out = [];
    const re = /<a[^>]*class="result__a"[^>]*href="([^"]+)"[^>]*>([\s\S]*?)<\/a>[\s\S]*?class="result__snippet"[^>]*>([\s\S]*?)<\/a>/g;
    let m;
    while ((m = re.exec(html)) && out.length < 5) {
        let url = m[1].replace(/&amp;/g, '&');
        const u = url.match(/[?&]uddg=([^&]+)/);
        if (u) { try { url = decodeURIComponent(u[1]); } catch (e) { continue; } }
        if (url.startsWith('//')) url = 'https:' + url;
        if (!/^https?:\/\//.test(url) || url.includes('duckduckgo.com/y.js')) continue;
        out.push({ title: stripTags(m[2]).slice(0, 120), url, snippet: stripTags(m[3]).slice(0, 300) });
    }
    return out;
}
async function searchWiki(q, signal) {
    const r = await fetch('https://en.wikipedia.org/w/api.php?action=query&list=search&format=json&srlimit=5&srsearch=' + encodeURIComponent(q), { signal, headers: { 'User-Agent': SEARCH_UA } });
    if (!r.ok) return [];
    const j = await r.json();
    return (j.query?.search || []).map(x => ({
        title: x.title,
        url: 'https://en.wikipedia.org/wiki/' + encodeURIComponent(x.title.replace(/ /g, '_')),
        snippet: stripTags(x.snippet).slice(0, 300)
    }));
}
async function searchAcademic(q, signal) {
    const r = await fetch('https://api.crossref.org/works?rows=5&select=title,URL,author,issued,container-title&query=' + encodeURIComponent(q), { signal, headers: { 'User-Agent': SEARCH_UA } });
    if (!r.ok) return [];
    const j = await r.json();
    return (j.message?.items || []).filter(x => x.title?.[0] && x.URL).map(x => {
        const who = (x.author || []).slice(0, 3).map(a => a.family).filter(Boolean).join(', ');
        const yr = x.issued?.['date-parts']?.[0]?.[0] || '';
        return { title: stripTags(x.title[0]).slice(0, 140), url: x.URL, snippet: [who, yr, x['container-title']?.[0]].filter(Boolean).join(' · ').slice(0, 200) };
    });
}
app.post('/api/search', async (req, res) => {
    const visitor = touchVisitor(req.ip);
    if (visitor.timeout) return res.status(403).json({ error: 'The admin has paused your access.' });
    if (!hit(`search:${req.ip}`, 15, 60000)) return res.status(429).json({ error: 'Too many searches. Wait a minute.' });
    const q = String(req.body?.q || '').replace(/\s+/g, ' ').trim().slice(0, 300);
    const focus = ['web', 'academic', 'wiki'].includes(req.body?.focus) ? req.body.focus : 'web';
    if (!q) return res.json({ sources: [] });
    const key = focus + '|' + q.toLowerCase();
    const hitCache = searchCache.get(key);
    if (hitCache && hitCache.t > Date.now() - 300000) return res.json({ sources: hitCache.sources });
    try {
        const signal = AbortSignal.timeout(8000);
        let sources = [];
        if (focus === 'academic') sources = await searchAcademic(q, signal);
        else if (focus === 'wiki') sources = await searchWiki(q, signal);
        else { sources = await searchDDG(q, signal).catch(() => []); if (!sources.length) sources = await searchWiki(q, AbortSignal.timeout(8000)).catch(() => []); }
        if (searchCache.size > 200) searchCache.clear();
        searchCache.set(key, { t: Date.now(), sources });
        res.json({ sources });
    } catch (e) { res.json({ sources: [] }); }
});

app.post('/api/chat', async (req, res) => {
    const visitor = touchVisitor(req.ip);
    if (visitor.timeout) return res.status(403).json({ error: 'The admin has paused your access.' });
    if (!hit(`chat:${req.ip}`, 20, 60000)) return res.status(429).json({ error: 'Too many messages. Wait a minute and try again.' });

    let parsed;
    try { parsed = parseChat(req.body); }
    catch (e) { return res.status(400).json({ error: e.message }); }

    const { messages, custom, provider } = parsed;
    const needsVision = !!messages.at(-1).images?.length;

    const candidates = [];
    const freeOK = id => FREE[id] && (!needsVision || FREE[id].vision);
    if (freeOK(provider)) candidates.push(provider); // the one the visitor picked goes first
    if (provider !== 'cloudflare' && KILO && (!needsVision || KILO_VISION_MODEL)) candidates.push('kilo');
    for (const id of Object.keys(FREE)) if (!candidates.includes(id) && freeOK(id)) candidates.push(id); // spare free quotas, tried when one runs out
    if (getAccounts().length) candidates.push('cloudflare');
    if (!candidates.length) {
        return res.status(503).json({
            error: needsVision
                ? 'The server has no vision model configured. Pick a Puter model that supports images in Settings.'
                : 'No AI provider is configured on the server.'
        });
    }

    res.writeHead(200, {
        'Content-Type': 'text/event-stream',
        'Cache-Control': 'no-cache, no-transform',
        Connection: 'keep-alive',
        'X-Accel-Buffering': 'no'
    });
    res.flushHeaders();
    res.write(': connected\n\n'); // opens the stream right away so nothing buffers it
    const send = obj => res.write(`data: ${JSON.stringify(obj)}\n\n`);

    const ac = new AbortController();
    res.on('close', () => { if (!res.writableEnded) ac.abort(); });

    stats.requests++;
    visitor.requests++;
    const system = baseSystem(custom);
    let emitted = false;
    const onDelta = t => { emitted = true; send({ delta: t }); };
    const onThought = t => send({ thought: t });

    try {
        let lastErr = null;
        for (let i = 0; i < candidates.length; i++) {
            const name = candidates[i];
            try {
                if (name === 'kilo') await streamKilo(messages, system, ac.signal, onDelta, onThought);
                else if (FREE[name]) await streamFree(FREE[name], messages, system, ac.signal, onDelta, onThought);
                else await runCloudflare(messages, system, ac.signal, onDelta, onThought);
                lastErr = null;
                break;
            } catch (e) {
                lastErr = e;
                if (ac.signal.aborted || emitted) break;
                console.warn(`[${name}] failed: ${e.message}`);
                if (i < candidates.length - 1) send({ notice: `${labelOf(name)} didn't answer (${String(e.message).slice(0, 100)}), so this reply came from ${candidates[i + 1] === 'cloudflare' ? 'Cloudflare' : 'Kilo Auto'} instead.` });
            }
        }
        if (lastErr && !ac.signal.aborted) throw lastErr;
        send({ done: true });
    } catch (e) {
        if (!ac.signal.aborted) {
            console.error('[chat error]', e.message);
            send({ error: e instanceof UserError ? e.message : `The AI provider returned an error: ${String(e.message || e).slice(0, 160)}` });
        }
    } finally {
        res.end();
    }
});

// ---------- OpenAI-compatible API: /v1/models and /v1/chat/completions (for other bots and apps) ----------
// Switched off until API_KEY is set on Render. Clients send  Authorization: Bearer <API_KEY>.
// Uses the same provider chain as the site, so the free daily quotas add up here too.
const API_KEY = process.env.API_KEY || '';
app.use('/v1', (req, res, next) => {
    res.setHeader('Access-Control-Allow-Origin', '*');
    res.setHeader('Access-Control-Allow-Headers', 'Authorization, Content-Type');
    res.setHeader('Access-Control-Allow-Methods', 'GET, POST, OPTIONS');
    if (req.method === 'OPTIONS') return res.sendStatus(204);
    next();
});
const v1Err = (res, status, message, type = 'invalid_request_error') => res.status(status).json({ error: { message, type, code: status } });
function v1Guard(req, res, next) {
    if (!hit(`v1:${req.ip}`, 40, 60000)) return v1Err(res, 429, 'Too many requests. Wait a minute and try again.', 'rate_limit_error');
    if (!API_KEY) return v1Err(res, 503, 'The /v1 API is switched off. Set API_KEY on the server (Render > Environment) to turn it on.', 'server_error');
    const got = (req.headers.authorization || '').replace(/^Bearer\s+/i, '');
    const h = x => crypto.createHash('sha256').update(x).digest();
    if (!crypto.timingSafeEqual(h(got), h(API_KEY))) return v1Err(res, 401, 'Incorrect API key.', 'authentication_error');
    next();
}
function v1Ids() {
    const ids = ['auto'];
    if (KILO) ids.push('kilo');
    ids.push(...Object.keys(FREE));
    if (getAccounts().length) ids.push('cloudflare');
    return ids;
}
app.get('/v1/models', v1Guard, (req, res) => {
    res.json({ object: 'list', data: v1Ids().map(id => ({ id, object: 'model', created: 0, owned_by: id === 'auto' ? 'bridgeserver' : labelOf(id) })) });
});
app.post('/v1/chat/completions', v1Guard, async (req, res) => {
    const body = req.body || {};
    if (!Array.isArray(body.messages) || !body.messages.length || body.messages.length > 200) return v1Err(res, 400, '"messages" must be a non-empty array.');
    const systems = [], msgs = [];
    for (const m of body.messages) {
        if (!m) continue;
        let text = '', images = [];
        if (typeof m.content === 'string') text = m.content;
        else if (Array.isArray(m.content)) {
            for (const p of m.content) {
                if (p?.type === 'text') text += (text ? '\n' : '') + String(p.text || '');
                else if (p?.type === 'image_url') { const u = typeof p.image_url === 'string' ? p.image_url : p.image_url?.url; if (typeof u === 'string' && u.startsWith('data:image/') && u.length < 4_000_000 && images.length < 8) images.push(u); }
            }
        }
        text = text.slice(0, MAX_MSG_CHARS);
        if (m.role === 'system' || m.role === 'developer') systems.push(text);
        else if (m.role === 'user') msgs.push({ role: 'user', content: text, images });
        else if (m.role === 'assistant') msgs.push({ role: 'assistant', content: text, images: [] });
    }
    let parsed;
    try { parsed = parseChat({ messages: msgs, system: systems.join('\n\n'), provider: body.model }); }
    catch (e) { return v1Err(res, 400, e.message); }
    const { messages, custom, provider } = parsed;
    const needsVision = !!messages.at(-1).images?.length;

    const candidates = [];
    const freeOK = id => FREE[id] && (!needsVision || FREE[id].vision);
    if (provider === 'cloudflare' && getAccounts().length) candidates.push('cloudflare');
    if (freeOK(provider)) candidates.push(provider);
    if (provider !== 'cloudflare' && KILO && (!needsVision || KILO_VISION_MODEL) && !candidates.includes('kilo')) candidates.push('kilo');
    for (const id of Object.keys(FREE)) if (!candidates.includes(id) && freeOK(id)) candidates.push(id);
    if (getAccounts().length && !candidates.includes('cloudflare')) candidates.push('cloudflare');
    if (!candidates.length) return v1Err(res, 503, needsVision ? 'No server provider can read images right now.' : 'No AI provider is configured on the server.', 'server_error');

    const ac = new AbortController();
    res.on('close', () => { if (!res.writableEnded) ac.abort(); });
    stats.requests++;
    const system = custom || 'You are a helpful assistant.'; // the client's own system prompt only, not the website persona
    const id = 'chatcmpl-' + crypto.randomBytes(12).toString('hex'), created = Math.floor(Date.now() / 1000);
    const wantStream = body.stream === true;
    let cur = candidates[0], started = false, full = '';
    const chunk = (delta, finish = null) => res.write('data: ' + JSON.stringify({ id, object: 'chat.completion.chunk', created, model: cur, choices: [{ index: 0, delta, finish_reason: finish }] }) + '\n\n');
    const startStream = () => {
        if (started) return; started = true;
        res.writeHead(200, { 'Content-Type': 'text/event-stream', 'Cache-Control': 'no-cache, no-transform', Connection: 'keep-alive', 'X-Accel-Buffering': 'no' });
        res.flushHeaders();
        chunk({ role: 'assistant', content: '' });
    };
    const onDelta = t => { full += t; if (wantStream) { startStream(); chunk({ content: t }); } };
    const noThought = () => {};

    try {
        let lastErr = null;
        for (let i = 0; i < candidates.length; i++) {
            const name = candidates[i]; cur = name;
            try {
                if (name === 'kilo') await streamKilo(messages, system, ac.signal, onDelta, noThought);
                else if (FREE[name]) await streamFree(FREE[name], messages, system, ac.signal, onDelta, noThought);
                else await runCloudflare(messages, system, ac.signal, onDelta, noThought);
                lastErr = null; break;
            } catch (e) {
                lastErr = e;
                if (ac.signal.aborted || full) break; // once text went out we cannot switch provider
                console.warn(`[v1:${name}] failed: ${e.message}`);
            }
        }
        if (lastErr && !ac.signal.aborted) throw lastErr;
        if (ac.signal.aborted) return;
        if (!full) throw new Error('The model sent back an empty reply.');
        if (wantStream) { startStream(); chunk({}, 'stop'); res.write('data: [DONE]\n\n'); res.end(); }
        else {
            const pt = Math.round(messages.reduce((n, m) => n + m.content.length, system.length) / 4), ct = Math.round(full.length / 4);
            res.json({ id, object: 'chat.completion', created, model: cur, choices: [{ index: 0, message: { role: 'assistant', content: full }, finish_reason: 'stop' }], usage: { prompt_tokens: pt, completion_tokens: ct, total_tokens: pt + ct } });
        }
    } catch (e) {
        if (ac.signal.aborted) return;
        console.error('[v1 error]', e.message);
        const msg = e instanceof UserError ? e.message : `The AI provider returned an error: ${String(e.message || e).slice(0, 160)}`;
        if (started) { res.write('data: ' + JSON.stringify({ error: { message: msg, type: 'upstream_error' } }) + '\n\ndata: [DONE]\n\n'); res.end(); }
        else v1Err(res, e instanceof UserError ? 503 : 502, msg, 'upstream_error');
    }
});

// ---------- Admin (token-protected) ----------
function requireAdmin(req, res, next) {
    const token = (req.headers.authorization || '').replace(/^Bearer /, '');
    const exp = adminTokens.get(token);
    if (!exp || exp < Date.now()) {
        adminTokens.delete(token);
        return res.status(401).json({ error: 'Admin session expired.' });
    }
    next();
}

function adminSnapshot() {
    rollNeurons();
    const now = Date.now();
    return {
        neurons: { used: neurons.used, total: neurons.total, resetTime: neurons.resetTime },
        stats: {
            visitors: visitors.size,
            requests: stats.requests,
            uptime: Math.round((now - startedAt) / 1000),
            cooldowns: Object.values(cooldowns).filter(t => t > now).length
        },
        visitors: [...visitors.values()].sort((a, b) => b.lastSeen - a.lastSeen)
    };
}

app.post('/api/admin/login', (req, res) => {
    if (!ADMIN_KEY) return res.status(503).json({ error: 'Admin is disabled: ADMIN_CLUSTER_KEY is not set on the server.' });
    if (!hit(`login:${req.ip}`, 5, 10 * 60 * 1000)) return res.status(429).json({ error: 'Too many attempts. Try again in 10 minutes.' });
    if (!safeEqual(req.body?.key ?? '', ADMIN_KEY)) return res.status(403).json({ error: 'Invalid admin key.' });
    const token = crypto.randomBytes(24).toString('hex');
    adminTokens.set(token, Date.now() + 12 * 60 * 60 * 1000);
    res.json({ token });
});

app.get('/api/admin/state', requireAdmin, (req, res) => res.json(adminSnapshot()));

app.post('/api/admin/timeout', requireAdmin, (req, res) => {
    const target = [...visitors.values()].find(v => v.user === req.body?.user);
    if (!target) return res.status(404).json({ error: 'User not found.' });
    target.timeout = !target.timeout;
    res.json({ message: `${target.user} ${target.timeout ? 'is paused' : 'can chat again'}.`, ...adminSnapshot() });
});

app.post('/api/admin/reset-cooldowns', requireAdmin, (req, res) => {
    for (const k of Object.keys(cooldowns)) delete cooldowns[k];
    res.json({ message: 'Provider cooldowns cleared.', ...adminSnapshot() });
});

// ---------- GitHub webhook -> tell open tabs to refresh ----------
function verifySignature(req, res, next) {
    if (!WEBHOOK_SECRET) return res.status(503).send('Webhook disabled.');
    const sig = String(req.headers['x-hub-signature-256'] || '');
    const digest = 'sha256=' + crypto.createHmac('sha256', WEBHOOK_SECRET).update(req.rawBody || '').digest('hex');
    const a = Buffer.from(sig);
    const b = Buffer.from(digest);
    if (a.length !== b.length || !crypto.timingSafeEqual(a, b)) return res.status(401).send('Invalid signature.');
    next();
}

app.post('/webhook', verifySignature, (req, res) => {
    if (req.headers['x-github-event'] === 'push') {
        const branch = (req.body?.ref || '').replace('refs/heads/', '');
        if (branch === 'main') {
            siteVersion = Date.now().toString();
            const msg = JSON.stringify({ type: 'update', version: siteVersion });
            wss.clients.forEach(c => { if (c.readyState === 1) c.send(msg); });
        }
    }
    res.status(200).send('Webhook received.');
});

// ---------- WebSocket: live update notices + latency pings ----------
wss.on('connection', ws => {
    ws.isAlive = true;
    ws.on('pong', () => { ws.isAlive = true; });
    ws.on('message', m => { if (m.toString() === 'ping') ws.send('pong'); });
});
setInterval(() => {
    wss.clients.forEach(ws => {
        if (!ws.isAlive) return ws.terminate();
        ws.isAlive = false;
        ws.ping();
    });
}, 30000).unref();

// ---------- Errors ----------
app.use((err, req, res, next) => {
    if (err?.type === 'entity.too.large') return res.status(413).json({ error: 'That upload is too large. Try fewer or smaller images.' });
    console.error(err);
    res.status(500).json({ error: 'Server error.' });
});

server.listen(PORT, () => console.log(`🚀 Cluster Sync Engine running on port ${PORT}`));
