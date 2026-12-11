import express from 'express';
import { createServer } from 'http';
import { WebSocketServer } from 'ws';
import path from 'path';
import fs from 'fs';
import { fileURLToPath } from 'url';
import crypto from 'crypto';
import OpenAI from 'openai';
import { HttpProxyAgent } from 'http-proxy-agent';
import { SocksProxyAgent } from 'socks-proxy-agent';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const PORT = process.env.PORT || 3000;
const DAY = 24 * 60 * 60 * 1000;

let proxyPool = [];

// Automatically fetches the raw text proxy list from ProxyScrape and parses it line-by-line
async function loadPublicProxies() {
    try {
        const res = await fetch('https://api.proxyscrape.com/v4/free-proxy-list/get?request=display_proxies&proxy_format=protocolipport&format=text', {
            signal: AbortSignal.timeout(8000)
        });
        if (!res.ok) throw new Error(`HTTP ${res.status}`);
        const textData = await res.text();

        proxyPool = textData
            .split('\n')
            .map(line => line.trim())
            .filter(line => line.length > 0 && line.includes('://'))
            .map(line => {
                const [protocol] = line.split('://');
                return {
                    url: line,
                    protocol: protocol.toLowerCase()
                };
            });

        console.log(`[Proxy Setup] Loaded ${proxyPool.length} active text-formatted proxy routing nodes.`);
    } catch (err) {
        console.error("[Proxy Setup] Failed to fetch proxy text list, running raw:", err.message);
        proxyPool = [];
    }
}
loadPublicProxies();
setInterval(loadPublicProxies, 15 * 60 * 1000).unref();

function pickProxy(used = new Set()) {
    const available = proxyPool.filter(p => !used.has(p.url));
    const list = available.length ? available : proxyPool;
    if (!list.length) return null;
    return list[Math.floor(Math.random() * list.length)];
}

function buildProxyAgent(proxy) {
    if (!proxy?.url) return undefined;
    if (proxy.protocol.startsWith('socks')) return new SocksProxyAgent(proxy.url);
    return new HttpProxyAgent(proxy.url);
}

// Translation wrapper that automatically picks a random proxy and hops IPs if a 429 occurs
async function fetchWithProxyHop(url, options = {}, maxHops = 5) {
    const used = new Set();
    let lastRes = null;
    let lastErr = null;

    for (let attempt = 0; attempt <= maxHops; attempt++) {
        if (options.signal?.aborted) throw options.signal.reason || new Error('Aborted');

        const proxy = attempt < maxHops ? pickProxy(used) : null;
        if (proxy) used.add(proxy.url);
        const agent = buildProxyAgent(proxy);

        try {
            const r = await fetch(url, {
                ...options,
                ...(agent ? { agent } : {})
            });
            if (r.status === 429 && attempt < maxHops && proxyPool.length > 0) {
                lastRes = r;
                continue;
            }
            return r;
        } catch (err) {
            if (options.signal?.aborted) throw err;
            lastErr = err;
            if (!proxy) break;
        }
    }

    if (lastRes) return lastRes;
    throw lastErr || new Error('Proxy hop failed.');
}

// ---------- Config (all optional except at least one AI provider) ----------
const WEBHOOK_SECRET = process.env.GITHUB_WEBHOOK_SECRET;
const ADMIN_KEY = process.env.ADMIN_CLUSTER_KEY;
// KILO_FREE is the API KEY. The model id is a separate variable (it was wrongly using the key as the model name).
const KILO_MODEL = process.env.KILO_MODEL || 'kilo-auto/free';
// Set this to a vision-capable model on KILO so the server provider can read screenshots.
const KILO_VISION_MODEL = process.env.KILO_VISION_MODEL || '';
const CF_MODEL = process.env.CF_MODEL || '@cf/meta/llama-3.3-70b-instruct-fp8-fast';
const CF_VISION_MODEL = process.env.CF_VISION_MODEL || '@cf/meta/llama-4-scout-17b-16e-instruct';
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
    const stream = await KILO.chat.completions.create({
        model: vision ? KILO_VISION_MODEL : KILO_MODEL,
        messages: toOpenAI(system, messages, vision),
        max_tokens: MAX_TOKENS,
        stream: true
    }, { signal });
    for await (const chunk of stream) {
        const d = chunk.choices?.[0]?.delta;
        if (!d) continue;
        if (d.reasoning_content) onThought(d.reasoning_content);
        if (d.content) onDelta(d.content);
    }
}

async function runCloudflare(messages, system, signal) {
    const accounts = getAccounts();
    if (!accounts.length) throw new UserError('Cloudflare is not configured on the server.');
    rollNeurons();
    if (neurons.used >= neurons.total) throw new UserError('The daily Cloudflare allocation is used up. It resets in 24 hours.');

    const anyImages = messages.some(m => m.images?.length);
    const model = anyImages ? CF_VISION_MODEL : CF_MODEL;
    const body = JSON.stringify({ messages: toOpenAI(system, messages, anyImages), max_tokens: MAX_TOKENS });
    let lastErr = null;

    for (const acc of accounts) {
        if ((cooldowns[acc.index] || 0) > Date.now()) continue;
        try {
            const r = await fetchWithProxyHop(`https://api.cloudflare.com/client/v4/accounts/${acc.id}/ai/run/${model}`, {
                method: 'POST',
                headers: { Authorization: `Bearer ${acc.token}`, 'Content-Type': 'application/json' },
                body,
                signal
            });
            const data = await r.json().catch(() => ({}));
            if (r.ok && data.success) {
                neurons.used += 15;
                return String(data.result?.response ?? data.result?.choices?.[0]?.message?.content ?? '');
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
            cooldowns[acc.index] = Date.now() + 2 * 60 * 1000;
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
        custom: String(body.system || '').slice(0, 2000).trim(),
        provider: body.provider === 'cloudflare' ? 'cloudflare' : 'KILO'
    };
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

const server = createServer(app);
const wss = new WebSocketServer({ server });

app.get('/api/version', (req, res) => res.json({ version: siteVersion }));

app.get('/api/config', (req, res) => {
    const cf = getAccounts().length > 0;
    res.json({
        version: siteVersion,
        KILO: !!KILO,
        cloudflare: cf,
        vision: !!(KILO && KILO_VISION_MODEL) || cf
    });
});

app.post('/api/register-visitor', (req, res) => {
    touchVisitor(req.ip);
    res.json({ success: true });
});

// Streaming chat over Server-Sent Events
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
    if (provider !== 'cloudflare' && KILO && (!needsVision || KILO_VISION_MODEL)) candidates.push('kilo');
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
                else onDelta(await runCloudflare(messages, system, ac.signal));
                lastErr = null;
                break;
            } catch (e) {
                lastErr = e;
                if (ac.signal.aborted || emitted) break;
                console.warn(`[${name}] failed: ${e.message}`);
                if (i < candidates.length - 1) send({ notice: `${name} failed (${String(e.message).slice(0, 120)}), so this reply came from the ${candidates[i + 1]} fallback.` });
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
