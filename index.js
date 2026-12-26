import express from 'express';
import { createServer } from 'http';
import { WebSocketServer } from 'ws';
import path from 'path';
import fs from 'fs';
import { fileURLToPath } from 'url';
import crypto from 'crypto';
import zlib from 'zlib';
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
const MAX_TOKENS = Number(process.env.MAX_TOKENS) || 6000; // reasoning models spend part of this on thinking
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

async function runCloudflare(messages, system, signal, onDelta, onThought, modelOverride = '', maxTokens = MAX_TOKENS) {
    const accounts = getAccounts();
    if (!accounts.length) throw new UserError('Cloudflare is not configured on the server.');
    rollNeurons();
    if (neurons.used >= neurons.total) throw new UserError('The daily Cloudflare allocation is used up. It resets in 24 hours.');

    const anyImages = messages.some(m => m.images?.length);
    const model = anyImages ? CF_VISION_MODEL : (/^@(cf|hf)\/[\w.\/-]+$/.test(modelOverride) ? modelOverride : CF_MODEL);
    const body = JSON.stringify({ messages: toOpenAI(system, messages, anyImages), max_tokens: maxTokens, stream: true });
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
                throw Object.assign(new Error('the chat is longer than this model can read'), { tooLarge: true });   // runFitted trims it and tries again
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
            if (e instanceof UserError || e.tooLarge || signal.aborted) throw e;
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
        side: body.side === true,
        provider: body.provider === 'cloudflare' ? 'cloudflare' : (FREE[body.provider] ? body.provider : 'KILO'),
        model: /^[\w.:@\/+-]{1,200}$/.test(String(body.model || '')) ? String(body.model) : ''
    };
}

// ---------- More free AI providers (OpenAI-compatible; each turns on when its key is set on Render) ----------
const FREE_FIRST_TOKEN_MS = Number(process.env.FREE_FIRST_TOKEN_MS) || 15000;
const FREE_DEFS = [
    { id: 'groq', label: 'Groq (Llama)', url: 'https://api.groq.com/openai/v1', key: 'GROQ_API_KEY', model: 'GROQ_MODEL', dflt: 'llama-3.3-70b-versatile' },
    { id: 'gemini', label: 'Google Gemini', url: 'https://generativelanguage.googleapis.com/v1beta/openai/', key: 'GEMINI_API_KEY', model: 'GEMINI_MODEL', dflt: 'gemini-3.5-flash', vision: true },
    { id: 'cerebras', label: 'Cerebras', url: 'https://api.cerebras.ai/v1', key: 'CEREBRAS_API_KEY', model: 'CEREBRAS_MODEL', dflt: '' },
    { id: 'nvidia', label: 'NVIDIA NIM', url: 'https://integrate.api.nvidia.com/v1', key: 'NVIDIA_API_KEY', model: 'NVIDIA_MODEL', dflt: '' },
    { id: 'mistral', label: 'Mistral', url: 'https://api.mistral.ai/v1', key: 'MISTRAL_API_KEY', model: 'MISTRAL_MODEL', dflt: 'mistral-small-latest' }
];
// ---------- Custom providers: any OpenAI-compatible API, added with Render variables only (no code change) ----------
// For n = 1 to 8 set EXTRAn_URL (base address, for example https://api.llm7.io/v1), EXTRAn_API_KEY, EXTRAn_MODEL,
// and optionally EXTRAn_LABEL (the name shown in Settings), EXTRAn_VISION=1 (the model reads images) and EXTRAn_MODELS (favourite model list).
for (let n = 1; n <= 8; n++) {
    const url = String(process.env['EXTRA' + n + '_URL'] || '').trim().replace(/\/+$/, '');
    if (!url) continue;
    if (!/^https?:\/\/[^\s]+$/i.test(url)) { console.warn('[custom provider ' + n + '] EXTRA' + n + '_URL must start with https://, skipped.'); continue; }
    FREE_DEFS.push({
        id: 'extra' + n, label: String(process.env['EXTRA' + n + '_LABEL'] || '').trim().slice(0, 60) || 'Custom provider ' + n,
        url, key: 'EXTRA' + n + '_API_KEY', model: 'EXTRA' + n + '_MODEL', dflt: '',
        vision: /^(1|true|yes)$/i.test(String(process.env['EXTRA' + n + '_VISION'] || ''))
    });
}
const FREE = {};
for (const d of FREE_DEFS) {
    // The key variable may hold ONE key or a LIST (KEY1,KEY2): the first is used, the next only if the first is refused (401/403). Key swap and backup, not extra quota.
    const keys = [...new Set(String(process.env[d.key] || '').split(/[\s,;]+/).map(k => k.trim()).filter(Boolean))].slice(0, 5);
    const model = process.env[d.model] || d.dflt;
    // Models to try next when one runs out: the provider's *_MODELS list (the same variable that fills 'Your favorites'). Free limits are per MODEL, so rotating inside one account is allowed and adds capacity.
    const rot = String(process.env[d.key.replace(/_API_KEY$/, '') + '_MODELS'] || '').split(',').map(x => x.trim()).filter(x => /^[\w.:@\/+-]{1,200}$/.test(x));
    if (!rot.length && d.id === 'groq') rot.push('openai/gpt-oss-120b', 'openai/gpt-oss-20b', 'qwen/qwen3.8-27b');
    if (keys.length && model) {
        const clients = keys.map(apiKey => new OpenAI({ apiKey, baseURL: d.url, maxRetries: 0 }));
        FREE[d.id] = { ...d, modelName: model, rot, clients, client: clients[0] };
    }
}
// A free provider that says "too many requests" (429, often with an EMPTY body: that is how a used-up free quota looks) rests for a while, so the next replies
// skip it at once instead of failing the same way every time. The wait grows if it keeps failing and is cleared by the first good reply.
const freeRest = {};   // provider id -> { until, n }
// Key swap: a key that was refused (401/403) while the next key worked is put aside for 30 minutes (only in memory; a redeploy clears it). Key values are never logged.
const KEY_BAD_MS = 30 * 60000, keyBad = {};   // 'id|index' -> until
const keyIsBad = (id, i) => (keyBad[id + '|' + i] || 0) > Date.now();
const pickClient = p => { const all = p.clients || [p.client]; const i = all.findIndex((c, k) => !keyIsBad(p.id, k)); return all[i < 0 ? 0 : i]; };
const restKey = (id, m) => id + '|' + m;
const restingKey = (id, m) => (freeRest[restKey(id, m)] ? freeRest[restKey(id, m)].until : 0) > Date.now();
const resting = id => { const f = FREE[id]; return !!f && [f.modelName, ...(f.rot || [])].every(m => restingKey(id, m)); };   // a provider rests only when ALL its models rest
const hdr = (e, name) => { try { const h = e && e.headers; if (!h) return ''; return String(typeof h.get === 'function' ? (h.get(name) || '') : (h[name] || '')); } catch (x) { return ''; } };
function freeFailure(p, e) {   // turns a provider error into a plain sentence (this is what the page shows in its notice)
    const st = Number(e && e.status) || 0, rk = restKey(p.id, p.modelName), prev = freeRest[rk] || { n: 0 };
    const raw = String((e && e.message) || e || '').replace(/^\d{3}\s+/, '');
    if (st === 429 || st === 402) {
        const ra = Number(hdr(e, 'retry-after')), n = Math.min(prev.n + 1, 5);
        const secs = ra > 0 ? Math.min(Math.max(Math.round(ra), 30), 3600) : Math.min(90 * 2 ** (n - 1), 1800);
        freeRest[rk] = { until: Date.now() + secs * 1000, n };
        const why = /no body|status code/i.test(raw) ? '' : ': ' + raw.slice(0, 70);
        return new Error(`its free quota or rate limit is used up for now${why}. It rests ${secs >= 120 ? Math.round(secs / 60) + ' min' : secs + ' s'}`);
    }
    if (st === 503 || (st >= 500 && /overload|high demand|unavailable|busy/i.test(raw))) {   // 'many people are using it': busy for a moment, not out of quota
        const n = Math.min(prev.n + 1, 4), secs = 20 * n;
        freeRest[rk] = { until: Date.now() + secs * 1000, n };
        return new Error(`the model is busy right now (many people are using it). It rests ${secs} s`);
    }
    if (st === 413 || ((st === 400 || st === 422) && /too (large|long|big)|context (length|window)|maximum (context|number of tokens)|exceeds? the (maximum|max)|reduce the length/i.test(raw))) {
        // The chat is bigger than this model's size limit (on Groq's free tier that limit is tokens per minute). That is not a used-up quota, so no resting: runFitted trims the chat and tries again.
        const er = new Error('the chat is too big for its free size limit'), lm = /limit\D{0,12}(\d{3,7})\D{1,60}requested\D{0,12}(\d{3,7})/i.exec(raw);
        er.tooLarge = true; if (lm) { er.limit = Number(lm[1]); er.requested = Number(lm[2]); }
        return er;
    }
    if (st === 401 || st === 403) { const er = new Error('the API key was refused. Check the key on Render'); er.keyRefused = true; return er; }
    if (st === 404) { freeRest[rk] = { until: Date.now() + 10 * 60000, n: 1 }; return new Error('that model was not found. Check the model name'); }
    if (st >= 500) return new Error('the provider has a problem right now');
    return e;
}
const labelOf = n => n === 'kilo' ? 'Kilo Auto' : n === 'cloudflare' ? 'Cloudflare' : (FREE[n]?.label || n);
async function streamFreeCall(p, messages, system, signal, onDelta, onThought) {
    const vision = !!p.vision && messages.some(m => m.images?.length);
    const ctl = new AbortController();
    const onAbort = () => ctl.abort();
    signal.addEventListener('abort', onAbort);
    let timer = setTimeout(() => ctl.abort(), FREE_FIRST_TOKEN_MS);
    const gotData = () => { if (timer) { clearTimeout(timer); timer = null; } };
    try {
        const stream = await p.client.chat.completions.create({ model: p.modelName, messages: toOpenAI(system, messages, vision), max_tokens: p.maxTokens || MAX_TOKENS, stream: true }, { signal: ctl.signal });
        for await (const chunk of stream) {
            const d = chunk.choices?.[0]?.delta;
            if (!d) continue;
            const thought = d.reasoning_content || d.reasoning;
            if (thought) { gotData(); onThought(thought); }
            if (d.content) { gotData(); onDelta(d.content); }
        }
        delete freeRest[restKey(p.id, p.modelName)];   // it answered: no more resting
    } catch (e) {
        if (!signal.aborted && ctl.signal.aborted) throw new Error(`no answer within ${FREE_FIRST_TOKEN_MS / 1000}s`);
        if (signal.aborted) throw e;
        throw freeFailure(p, e);
    } finally {
        gotData();
        signal.removeEventListener('abort', onAbort);
    }
}

// Tries the provider's keys in order (first usable key first). Moves to the next key only when the key was refused (401/403) and no text was sent yet.
async function streamFreeOne(p, messages, system, signal, onDelta, onThought) {
    const all = p.clients || [p.client];
    if (all.length < 2) return streamFreeCall({ ...p, client: all[0] }, messages, system, signal, onDelta, onThought);
    const order = all.map((c, i) => i).sort((a, b) => (keyIsBad(p.id, a) ? 1 : 0) - (keyIsBad(p.id, b) ? 1 : 0) || a - b);
    let got = false, lastErr = null;
    const od = t => { got = true; onDelta(t); }, th = t => { got = true; onThought(t); };
    const refused = [];
    for (const i of order) {
        try {
            const r = await streamFreeCall({ ...p, client: all[i] }, messages, system, signal, od, th);
            for (const j of refused) { keyBad[p.id + '|' + j] = Date.now() + KEY_BAD_MS; console.warn(`[${p.id}] key ${j + 1} was refused, using key ${i + 1} (key 1 is the first in the list)`); }
            return r;
        } catch (e) {
            lastErr = e;
            if (signal.aborted || got || !(e && e.keyRefused)) throw e;
            refused.push(i);
        }
    }
    throw lastErr;
}

// Tries the provider's models one after the other: a model that is out of quota or busy is skipped silently and the next one answers (only before any text was sent).
async function streamFree(p, messages, system, signal, onDelta, onThought) {
    const models = [...new Set([p.modelName, ...(p.rot || [])])];
    const free = models.filter(m => !restingKey(p.id, m)), list = free.length ? free : [models[0]];
    let got = false, lastErr = null;
    const od = t => { got = true; onDelta(t); };
    for (const m of list) {
        try { return await streamFreeOne({ ...p, modelName: m }, messages, system, signal, od, onThought); }
        catch (e) {
            lastErr = e;
            if (signal.aborted || got || !/free quota or rate limit|busy right now|model was not found/.test(String(e && e.message))) throw e;
            console.warn(`[${p.id}] ${m} skipped: ${e.message}`);
        }
    }
    throw lastErr;
}

// ---------- Round 64: fit the chat to what each provider can take ----------
// The site used to send the same history (up to 100000 characters) to every provider. Free tiers have very different size limits (Groq's free plan counts
// tokens per minute, Cloudflare models have a fixed context window), so long chats failed with "413 Request too large" or "too long for this model".
// Now every provider gets a history that fits ITS limit. Older messages are shortened first, then dropped, and the newest message always stays.
// If a provider still says "too large", the history is cut smaller and the SAME provider is tried again (the size that worked is remembered for an hour),
// and only then does the reply move on to the next provider.
// Optional Render variables per provider: GROQ_HISTORY_CHARS, GROQ_MAX_TOKENS, CF_HISTORY_CHARS, CEREBRAS_HISTORY_CHARS, GEMINI_HISTORY_CHARS, ...
const FIT_DEFAULT_CHARS = { groq: 12000, cerebras: 24000, cloudflare: 40000 };   // characters of history; about 3 characters is 1 token
const FIT_DEFAULT_TOKENS = { groq: 3000 };                                       // Groq counts the reply size too, so it gets a smaller room for the reply
const fitLearned = {};                                                           // provider id -> { chars, maxTokens, until }
const FIT_REMEMBER_MS = 60 * 60000;
const FIT_NOTE = "\n\nNote: the oldest messages of this chat were left out so it fits the model's size limit. If the user mentions something you cannot see, say so briefly and ask them to repeat it.";
function fitLimits(name) {
    const pre = name === 'cloudflare' ? 'CF' : name.toUpperCase(), env = k => Number(process.env[pre + k]) || 0;
    const L = fitLearned[name] && fitLearned[name].until > Date.now() ? fitLearned[name] : null;
    return {
        chars: Math.min(env('_HISTORY_CHARS') || FIT_DEFAULT_CHARS[name] || HISTORY_BUDGET, L ? L.chars : Infinity),
        maxTokens: Math.min(env('_MAX_TOKENS') || FIT_DEFAULT_TOKENS[name] || MAX_TOKENS, L ? L.maxTokens : Infinity)
    };
}
const cutMid = (s, n) => s.length <= n ? s : s.slice(0, Math.round(n * 0.6)) + `\n…[${s.length - n} characters left out]…\n` + s.slice(-Math.round(n * 0.4));
const SUM_MARK = '[Summary of the earlier part of this conversation';   // the page puts its running summary of the old messages at the start of the chat
function fitHistory(messages, maxChars) {
    if (messages.reduce((n, m) => n + m.content.length, 0) <= maxChars) return { messages, trimmed: false };
    // The summary pair (the page's memory of what was left out) is never dropped: it is shortened only if it is very long.
    const hasSum = messages.length > 3 && messages[0].role === 'user' && messages[0].content.startsWith(SUM_MARK) && messages[1].role === 'assistant';
    const pinned = hasSum ? [{ ...messages[0], content: cutMid(messages[0].content, Math.floor(maxChars * 0.4)) }, messages[1]] : [];
    const rest = hasSum ? messages.slice(2) : messages, pinnedChars = pinned.reduce((n, m) => n + m.content.length, 0);
    const room = Math.max(2000, maxChars - pinnedChars);
    const older = Math.max(1200, Math.floor(room / 6));   // an older message may keep this much; the newest may use most of the room
    let left = room;
    const kept = [];
    for (let i = rest.length - 1; i >= 0; i--) {
        const newest = i === rest.length - 1;
        if (!newest && left < 300) break;
        const content = cutMid(rest[i].content, Math.max(300, Math.min(newest ? Math.floor(room * 0.7) : older, left)));
        left -= content.length;
        kept.unshift({ ...rest[i], content });
    }
    while (kept.length > 1 && kept[0].role !== 'user') kept.shift();
    return { messages: [...pinned, ...kept], trimmed: true };
}
const isTooLarge = e => !!e && (e.tooLarge === true || Number(e.status) === 413);
// run(messages, maxTokens, system) makes the real call. o.started() says whether text already went to the visitor (then nothing can be retried); o.onTrim() is told once when history was left out.
async function runFitted(name, messages, system, signal, run, o = {}) {
    let lim = fitLimits(name), told = false;
    for (let attempt = 0; ; attempt++) {
        const fit = fitHistory(messages, lim.chars), sent = fit.messages.reduce((n, m) => n + m.content.length, 0);
        if (fit.trimmed && !told) { told = true; if (o.onTrim) o.onTrim(); }
        try { return await run(fit.messages, lim.maxTokens, fit.trimmed ? system + FIT_NOTE : system); }
        catch (e) {
            if (!isTooLarge(e) || signal.aborted || (o.started && o.started())) throw e;
            if (attempt >= 2) throw new UserError(`${labelOf(name)} cannot take a chat this long, even after trimming it. Start a new chat or shorten the last message.`);
            let chars = Math.floor(sent * 0.6), maxTokens = lim.maxTokens;   // no numbers from the provider: cut 40%
            if (e.limit && e.requested) {                                    // "Limit 8000, Requested 14201": scale the history by the provider's own token count (it includes the reply room)
                if (maxTokens > e.limit * 0.4) maxTokens = Math.max(512, Math.floor(e.limit * 0.35));
                const inputTokens = Math.max(1, e.requested - lim.maxTokens), allowed = e.limit * 0.85 - maxTokens;   // 15% margin
                chars = allowed > 0 ? Math.floor(sent * allowed / inputTokens) : 2000;
            }
            chars = Math.max(2000, Math.min(chars, sent - 500));
            fitLearned[name] = { chars, maxTokens, until: Date.now() + FIT_REMEMBER_MS };
            lim = { chars, maxTokens };
            console.warn(`[${name}] chat too large (${sent} characters sent); trying again with ${chars} characters and ${maxTokens} reply tokens`);
        }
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
app.get('/ping', (req, res) => res.type('text').send('ok')); // tiny reply for uptime pingers (cron-job.org)
// Round 63: the page is about 930 KB of text. It is compressed ONCE in the background (Brotli and gzip, no extra package) and the small version is sent
// to browsers that accept it (about 220 KB instead of 930 KB). Until the compressed copy is ready, or if the file changes, the plain file is sent.
// Repeat visits: the browser asks "has it changed?" and gets a tiny 304 answer (the ETag changes only when the file changes).
let pageCopy = null, pageBuilding = 0;
function buildPageCopy(file, mtime) {
    if (pageBuilding === mtime) return;
    pageBuilding = mtime;
    const raw = fs.readFileSync(file), tag = crypto.createHash('sha1').update(raw).digest('hex').slice(0, 16);
    zlib.brotliCompress(raw, { params: { [zlib.constants.BROTLI_PARAM_QUALITY]: 9, [zlib.constants.BROTLI_PARAM_SIZE_HINT]: raw.length } }, (e1, br) => {
        zlib.gzip(raw, { level: 9 }, (e2, gz) => {
            if (e1 || e2) { console.warn('⚠️ Could not compress the page; sending it as is.', (e1 || e2).message); return; }
            pageCopy = { mtime, raw, br, gz, tag };
            console.log(`✅ Page compressed: ${(raw.length / 1024) | 0} KB -> ${(br.length / 1024) | 0} KB (br), ${(gz.length / 1024) | 0} KB (gzip).`);
        });
    });
}
function servePage(req, res) {
    if (!htmlFile) return res.status(500).send('index.html is missing.');
    const file = path.join(__dirname, htmlFile);
    let st; try { st = fs.statSync(file); } catch (e) { return res.status(500).send('index.html is missing.'); }
    if (!pageCopy || pageCopy.mtime !== st.mtimeMs) { try { buildPageCopy(file, st.mtimeMs); } catch (e) { /* fall back to the plain file */ } }
    if (!pageCopy || pageCopy.mtime !== st.mtimeMs) return res.sendFile(file); // not ready yet
    const ae = String(req.headers['accept-encoding'] || ''), enc = /\bbr\b/.test(ae) ? 'br' : /\bgzip\b/.test(ae) ? 'gz' : 'raw';
    const etag = `"${pageCopy.tag}-${enc}"`;
    res.set({ 'Content-Type': 'text/html; charset=utf-8', 'Cache-Control': 'no-cache', ETag: etag, Vary: 'Accept-Encoding' });
    if (req.headers['if-none-match'] === etag) return res.status(304).end();
    if (enc !== 'raw') res.set('Content-Encoding', enc === 'br' ? 'br' : 'gzip');
    return res.send(pageCopy[enc]);
}
app.get('/', servePage);
if (htmlFile) { try { const st0 = fs.statSync(path.join(__dirname, htmlFile)); buildPageCopy(path.join(__dirname, htmlFile), st0.mtimeMs); } catch (e) { /* built on the first visit instead */ } }
app.use('/assets', express.static(path.join(__dirname, 'assets')));
// Round 20: service worker (notifications that work on phones) and web app manifest (Install button)
app.get('/sw.js', (req, res) => {
    res.type('application/javascript').set('Cache-Control', 'no-cache').send("self.addEventListener('install',()=>self.skipWaiting());self.addEventListener('activate',e=>e.waitUntil(self.clients.claim()));self.addEventListener('fetch',()=>{});self.addEventListener('notificationclick',e=>{e.notification.close();e.waitUntil(self.clients.matchAll({type:'window',includeUncontrolled:true}).then(l=>{for(const c of l){if('focus' in c)return c.focus();}return self.clients.openWindow('/');}));});");
});
const ICON_PNG = { 192: Buffer.from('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', 'base64'), 512: Buffer.from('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', 'base64') };
app.get('/icon-:size.png', (req, res) => { const b = ICON_PNG[req.params.size]; if (!b) return res.sendStatus(404); res.type('image/png').set('Cache-Control', 'public, max-age=86400').send(b); });
const OG_PNG = Buffer.from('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', 'base64'); // 1200x630 link-preview picture
app.get('/og.png', (req, res) => { res.type('image/png').set('Cache-Control', 'public, max-age=86400').send(OG_PNG); });
app.get('/manifest.webmanifest', (req, res) => {
    res.type('application/manifest+json').json({ name: 'Cluster Sync Engine', short_name: 'Cluster Sync', start_url: '/', display: 'standalone', background_color: '#faf9f5', theme_color: '#0c7c75', icons: [{ src: '/icon-192.png', sizes: '192x192', type: 'image/png' }, { src: '/icon-512.png', sizes: '512x512', type: 'image/png' }] });
});

const server = createServer(app);
const wss = new WebSocketServer({ server });

app.get('/api/version', (req, res) => res.json({ version: siteVersion }));

// ---------- Model lists, so the site can offer every model a provider has ----------
const modelListCache = new Map();
const NOT_CHAT = /embed|whisper|tts|speech|image|flux|diffusion|guard|orpheus|playai|canopylabs|rerank|moderat|ocr|clip|resnet|bert|stable|melo|aura|nova-3|indictrans|m2m100|dreamshaper|lucid|phoenix|lyria|transcribe|antigravity|deep-research|robotics|computer-use|banana/i;
const CF_FALLBACK = ['@cf/openai/gpt-oss-120b', '@cf/openai/gpt-oss-20b', '@cf/meta/llama-3.3-70b-instruct-fp8-fast', '@cf/meta/llama-4-scout-17b-16e-instruct', '@cf/qwen/qwen3-30b-a3b-fp8', '@cf/qwen/qwen2.5-coder-32b-instruct', '@cf/qwen/qwq-32b', '@cf/mistralai/mistral-small-3.1-24b-instruct', '@cf/google/gemma-4-26b-a4b-it'];
app.get('/api/models', async (req, res) => {
    if (!hit(`models:${req.ip}`, 30, 60000)) return res.status(429).json({ error: 'Too many requests.' });
    const id = String(req.query.provider || '');
    const cached = modelListCache.get(id);
    if (cached && Date.now() - cached.at < 10 * 60 * 1000) return res.json(cached.data);
    let list = [], current = '';
    // Favourites: set a variable such as GROQ_MODELS, GEMINI_MODELS or CF_MODELS to a comma list. They show first in the Model row.
    const pinEnv = id === 'cloudflare' ? 'CF_MODELS' : ((FREE[id] && FREE[id].key) || 'NONE_API_KEY').replace(/_API_KEY$/, '') + '_MODELS';
    const pinned = String(process.env[pinEnv] || '').split(/[,\n]/).map(x => x.trim()).filter(n => /^[\w.:@\/+-]{1,200}$/.test(n)).slice(0, 30);
    try {
        if (id === 'cloudflare') {
            current = CF_MODEL;
            const acc = getAccounts()[0];
            if (!acc) return res.json({ models: [], current });
            try {
                const r = await fetch(`https://api.cloudflare.com/client/v4/accounts/${acc.id}/ai/models/search?task=Text%20Generation&per_page=100`, { headers: { Authorization: `Bearer ${acc.token}` }, signal: AbortSignal.timeout(8000) });
                const d = await r.json();
                list = (d.result || []).map(m => String(m.name || '')).filter(n => /^@(cf|hf)\//.test(n));
            } catch { /* use the built-in list */ }
            if (!list.length) list = CF_FALLBACK;
        } else if (FREE[id]) {
            current = FREE[id].modelName;
            const page = await pickClient(FREE[id]).models.list({ signal: AbortSignal.timeout(8000) });
            for await (const m of page) { list.push(String(m.id || '').replace(/^models\//, '')); if (list.length >= 600) break; }
        } else return res.json({ models: [], current: '' });
    } catch (e) {
        if (!list.length) return res.json({ models: [...new Set([...pinned, current].filter(Boolean))], current, pinned, error: 'Could not load the model list.' });
    }
    list = [...new Set(list.filter(n => n && !NOT_CHAT.test(n)))].sort((a, b) => a.localeCompare(b));
    if (current && !list.includes(current)) list.unshift(current);
    list = [...pinned, ...list.filter(n => !pinned.includes(n))];
    const data = { models: list.slice(0, 400), current, pinned };
    modelListCache.set(id, { at: Date.now(), data });
    res.json(data);
});

app.get('/api/config', (req, res) => {
    const cf = getAccounts().length > 0;
    res.json({
        version: siteVersion,
        KILO: !!KILO,
        cloudflare: cf,
        free: Object.values(FREE).map(f => ({ id: f.id, label: f.label, vision: !!f.vision, model: String(f.modelName || '').slice(0, 80) })),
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

    const { messages, custom, provider, model: modelPick, side } = parsed;
    const needsVision = !!messages.at(-1).images?.length;

    const candidates = [];
    const freeOK = id => FREE[id] && !resting(id) && (!needsVision || FREE[id].vision);
    if (provider === 'cloudflare' && getAccounts().length) candidates.push('cloudflare'); // Cloudflare picked on purpose: it goes first
    if (freeOK(provider)) candidates.push(provider); // the one the visitor picked goes first
    if (provider !== 'cloudflare' && KILO && (!needsVision || KILO_VISION_MODEL)) candidates.push('kilo');
    for (const id of Object.keys(FREE)) if (!candidates.includes(id) && freeOK(id)) candidates.push(id); // spare free quotas, tried when one runs out
    if (getAccounts().length && !candidates.includes('cloudflare')) candidates.push('cloudflare');
    if (!candidates.length) for (const id of Object.keys(FREE)) if (!needsVision || FREE[id].vision) candidates.push(id); // everything is resting: try them anyway
    // Small side jobs (chat titles, follow-up ideas) must not spend the quota of the provider the visitor picked: free quotas are per PROJECT and shared by every visitor,
    // and each message already costs one request. They go to the spare providers first, then Cloudflare, then Kilo, and the picked provider only as a last resort.
    if (side && candidates.length > 1) { const rank = n => n === provider ? 3 : n === 'kilo' ? 2 : n === 'cloudflare' ? 1 : 0; candidates.sort((a, b) => rank(a) - rank(b)); }
    if (!candidates.length) {
        return res.status(503).json({
            error: needsVision
                ? 'The server has no vision model configured. Google Gemini can read images: add GEMINI_API_KEY on the server.'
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
                await runFitted(name, messages, system, ac.signal, (msgs, maxTokens, sys) => {
                    if (name === 'kilo') return streamKilo(msgs, sys, ac.signal, onDelta, onThought);
                    if (FREE[name]) return streamFree({ ...(name === provider && modelPick ? { ...FREE[name], modelName: modelPick } : FREE[name]), maxTokens }, msgs, sys, ac.signal, onDelta, onThought);
                    return runCloudflare(msgs, sys, ac.signal, onDelta, onThought, name === provider ? modelPick : '', maxTokens);
                }, { started: () => emitted, onTrim: () => { if (!side) send({ notice: `This chat is long, so the oldest messages were left out to fit ${labelOf(name)}.` }); } });
                lastErr = null;
                break;
            } catch (e) {
                lastErr = e;
                if (ac.signal.aborted || emitted) break;
                console.warn(`[${name}] failed: ${e.message}`);
                if (i < candidates.length - 1 && !side) send({ notice: `${labelOf(name)} didn't answer (${String(e.message).slice(0, 100)}), so this reply came from ${labelOf(candidates[i + 1])} instead.` });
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
    const freeOK = id => FREE[id] && !resting(id) && (!needsVision || FREE[id].vision);
    if (provider === 'cloudflare' && getAccounts().length) candidates.push('cloudflare');
    if (freeOK(provider)) candidates.push(provider);
    if (provider !== 'cloudflare' && KILO && (!needsVision || KILO_VISION_MODEL) && !candidates.includes('kilo')) candidates.push('kilo');
    for (const id of Object.keys(FREE)) if (!candidates.includes(id) && freeOK(id)) candidates.push(id);
    if (getAccounts().length && !candidates.includes('cloudflare')) candidates.push('cloudflare');
    if (!candidates.length) for (const id of Object.keys(FREE)) if (!needsVision || FREE[id].vision) candidates.push(id);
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
                await runFitted(name, messages, system, ac.signal, (msgs, maxTokens, sys) => {
                    if (name === 'kilo') return streamKilo(msgs, sys, ac.signal, onDelta, noThought);
                    if (FREE[name]) return streamFree({ ...FREE[name], maxTokens }, msgs, sys, ac.signal, onDelta, noThought);
                    return runCloudflare(msgs, sys, ac.signal, onDelta, noThought, '', maxTokens);
                }, { started: () => !!full });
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

// ---------- Discord bot (private slash commands /ask and /new) ----------
// Discord POSTs each command to /discord/interactions, so no always-on bot connection is needed (works on Render free).
// Switched off until DISCORD_PUBLIC_KEY, DISCORD_APP_ID and DISCORD_OWNER_ID are set. Only the owner's Discord user may use it.
// Optional: DISCORD_BOT_TOKEN registers the commands at startup (add DISCORD_GUILD_ID to make them appear instantly in one server).
const DISCORD = {
    key: (process.env.DISCORD_PUBLIC_KEY || '').trim(),
    app: (process.env.DISCORD_APP_ID || '').trim(),
    owner: (process.env.DISCORD_OWNER_ID || '').trim(),
    token: (process.env.DISCORD_BOT_TOKEN || '').trim(),
    guild: (process.env.DISCORD_GUILD_ID || '').trim()
};
let discordPub = null;
try {
    if (/^[0-9a-f]{64}$/i.test(DISCORD.key)) discordPub = crypto.createPublicKey({ key: Buffer.concat([Buffer.from('302a300506032b6570032100', 'hex'), Buffer.from(DISCORD.key, 'hex')]), format: 'der', type: 'spki' });
} catch (e) { console.warn('⚠️ DISCORD_PUBLIC_KEY could not be read:', e.message); }
const discordOn = !!(discordPub && DISCORD.app && DISCORD.owner);
if ((DISCORD.key || DISCORD.app || DISCORD.owner) && !discordOn) console.warn('⚠️ Discord bot is off: it needs a valid DISCORD_PUBLIC_KEY (64 hex characters), DISCORD_APP_ID and DISCORD_OWNER_ID.');
const discordChats = new Map(); // owner id -> { t, msgs } short memory, lost on restart
const ephemeral = content => ({ type: 4, data: { content, flags: 64 } });

function discordVerified(req) {
    try {
        const sig = String(req.headers['x-signature-ed25519'] || ''), ts = String(req.headers['x-signature-timestamp'] || '');
        if (!/^[0-9a-f]{128}$/i.test(sig) || !/^\d+$/.test(ts) || !req.rawBody) return false;
        if (Math.abs(Date.now() / 1000 - Number(ts)) > 300) return false; // old requests are refused (replay)
        return crypto.verify(null, Buffer.concat([Buffer.from(ts), req.rawBody]), discordPub, Buffer.from(sig, 'hex'));
    } catch (e) { return false; }
}
async function discordAnswer(history, signal) {
    const system = 'You are the assistant behind a private Discord bot. Be direct and accurate. Discord Markdown is allowed. Keep replies under about 1800 characters unless the user asks for more.';
    const { messages } = parseChat({ messages: history, system, provider: 'auto' });
    const candidates = [];
    if (KILO) candidates.push('kilo');
    for (const id of Object.keys(FREE)) if (!resting(id)) candidates.push(id);
    if (getAccounts().length) candidates.push('cloudflare');
    if (!candidates.length) for (const id of Object.keys(FREE)) candidates.push(id);
    if (!candidates.length) throw new UserError('No AI provider is configured on the server.');
    let lastErr = null;
    for (const name of candidates) {
        let full = ''; const onDelta = t => { full += t; }, noThought = () => {};
        try {
            await runFitted(name, messages, system, signal, (msgs, maxTokens, sys) => {
                if (name === 'kilo') return streamKilo(msgs, sys, signal, onDelta, noThought);
                if (FREE[name]) return streamFree({ ...FREE[name], maxTokens }, msgs, sys, signal, onDelta, noThought);
                return runCloudflare(msgs, sys, signal, onDelta, noThought, '', maxTokens);
            }, { started: () => !!full });
            if (full.trim()) return full.trim();
            lastErr = new Error('The model sent back an empty reply.');
        } catch (e) { lastErr = e; if (signal.aborted) break; console.warn(`[discord:${name}] failed: ${e.message}`); }
    }
    throw lastErr || new Error('No reply.');
}
function discordParts(text) { // Discord allows 2000 characters per message
    const out = []; let t = String(text);
    while (t.length > 1900 && out.length < 3) {
        let cut = t.lastIndexOf('\n', 1900); if (cut < 900) cut = t.lastIndexOf(' ', 1900); if (cut < 900) cut = 1900;
        out.push(t.slice(0, cut)); t = t.slice(cut).trimStart();
    }
    if (t) out.push(t.length > 1900 ? t.slice(0, 1890) + '…' : t);
    return out;
}
async function discordSend(token, content, first) {
    const base = `https://discord.com/api/v10/webhooks/${DISCORD.app}/${token}`;
    const r = await fetch(first ? base + '/messages/@original' : base, {
        method: first ? 'PATCH' : 'POST', headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ content, allowed_mentions: { parse: [] } }), signal: AbortSignal.timeout(15000)
    });
    if (!r.ok) throw new Error(`Discord answered ${r.status}`);
}
async function discordRun(token, uid, prompt) {
    const now = Date.now(); let h = discordChats.get(uid);
    if (!h || now - h.t > 3600000) h = { t: now, msgs: [] };
    const history = [...h.msgs, { role: 'user', content: prompt }];
    stats.requests++;
    let text, ok = true;
    try { text = await discordAnswer(history, AbortSignal.timeout(180000)); }
    catch (e) { ok = false; console.error('[discord]', e.message); text = '⚠️ ' + (e instanceof UserError ? e.message : `The AI provider returned an error: ${String(e.message || e).slice(0, 160)}`); }
    if (ok) { h.msgs = [...history, { role: 'assistant', content: text.slice(0, 3000) }].slice(-10); h.t = now; discordChats.set(uid, h); }
    const parts = discordParts(text);
    for (let k = 0; k < parts.length; k++) await discordSend(token, parts[k], k === 0);
}
app.post('/discord/interactions', (req, res) => {
    if (!hit(`dsc:${req.ip}`, 120, 60000)) return res.status(429).send('Too many requests.');
    if (!discordOn) return res.status(503).send('The Discord bot is not set up on this server.');
    if (!discordVerified(req)) return res.status(401).send('invalid request signature');
    const i = req.body || {};
    if (i.type === 1) return res.json({ type: 1 }); // Discord's check that this address works
    if (i.type === 3) { // a click on a button under a suggestion card: "Mark reviewed" / "Reopen"
        const cid = String(i.data?.custom_id || '').split(':'), who = String(i.member?.user?.id || i.user?.id || '');
        if (who !== DISCORD.owner) return res.json(ephemeral('This bot is private.'));
        if (cid[0] !== 'fb' || (cid[1] !== 'rev' && cid[1] !== 'open')) return res.json(ephemeral('That button is not supported.'));
        const kind = FEEDBACK_KINDS[cid[2]] ? cid[2] : 'other', done = cid[1] === 'rev';
        return res.json({ type: 7, data: { embeds: [feedbackReview(i.message, kind, done)], components: feedbackButtons(kind, done), allowed_mentions: { parse: [] } } }); // type 7 = edit the card the button is on
    }
    if (i.type !== 2) return res.json(ephemeral('That is not supported.'));
    const uid = String(i.member?.user?.id || i.user?.id || '');
    if (uid !== DISCORD.owner) return res.json(ephemeral('This bot is private.'));
    const name = i.data?.name;
    if (name === 'new') { discordChats.delete(uid); return res.json(ephemeral('Started a fresh conversation.')); }
    if (name !== 'ask') return res.json(ephemeral('Unknown command.'));
    const prompt = String(i.data?.options?.find(o => o.name === 'prompt')?.value || '').slice(0, 2000).trim();
    if (!prompt) return res.json(ephemeral('Type your question after /ask.'));
    if (!hit(`discord:${uid}`, 20, 60000)) return res.json(ephemeral('Too many requests. Wait a minute and try again.'));
    res.json({ type: 5 }); // "thinking…" now (Discord only waits 3 seconds); the real answer follows
    discordRun(String(i.token), uid, prompt).catch(e => console.error('[discord send]', e.message));
});
async function discordRegister() {
    if (!discordOn || !DISCORD.token) return;
    const commands = [
        { name: 'ask', description: 'Ask the AI something', type: 1, options: [{ type: 3, name: 'prompt', description: 'Your question', required: true, max_length: 2000 }] },
        { name: 'new', description: 'Forget this conversation and start fresh', type: 1 }
    ];
    const url = `https://discord.com/api/v10/applications/${DISCORD.app}/` + (DISCORD.guild ? `guilds/${DISCORD.guild}/` : '') + 'commands';
    const r = await fetch(url, { method: 'PUT', headers: { Authorization: 'Bot ' + DISCORD.token, 'Content-Type': 'application/json' }, body: JSON.stringify(commands), signal: AbortSignal.timeout(15000) });
    console.log(r.ok ? '✅ Discord commands registered (/ask, /new).' : `⚠️ Discord command registration failed (${r.status}): ${(await r.text()).slice(0, 200)}`);
}
discordRegister().catch(e => console.warn('⚠️ Discord command registration failed:', e.message));

// ---------- Visitor suggestions: the site's "Send a suggestion" button -> a Discord message to the owner ----------
// Needs DISCORD_BOT_TOKEN and DISCORD_OWNER_ID. By default the bot sends the owner a direct message (it must share a server with the
// owner, and the owner must allow DMs from server members). Or set DISCORD_FEEDBACK_CHANNEL_ID to post in a channel and @mention the owner.
DISCORD.feedbackChannel = (process.env.DISCORD_FEEDBACK_CHANNEL_ID || '').trim();
let discordDm = '';
async function discordBot(method, apiPath, payload, file) {
    let headers = { Authorization: 'Bot ' + DISCORD.token, 'Content-Type': 'application/json' }, body = JSON.stringify(payload);
    if (file) { // a screenshot goes along as an attachment (multipart); the fetch call sets the content type itself
        const form = new FormData();
        form.append('payload_json', body);
        form.append('files[0]', new Blob([file.buf], { type: file.type }), file.name);
        headers = { Authorization: 'Bot ' + DISCORD.token }; body = form;
    }
    const r = await fetch('https://discord.com/api/v10' + apiPath, { method, headers, body, signal: AbortSignal.timeout(file ? 30000 : 15000) });
    if (!r.ok) throw new Error(`Discord answered ${r.status}: ${(await r.text()).slice(0, 200)}`);
    return r.json();
}
async function notifyOwner(msg) {
    const m = typeof msg === 'string' ? { content: msg } : msg, content = m.content || '';
    const inChannel = !!DISCORD.feedbackChannel;
    let ch = DISCORD.feedbackChannel;
    if (!ch) { if (!discordDm) discordDm = (await discordBot('POST', '/users/@me/channels', { recipient_id: DISCORD.owner })).id; ch = discordDm; }
    try { await discordBot('POST', `/channels/${ch}/messages`, { content: (inChannel ? `<@${DISCORD.owner}> ` : '') + content, embeds: m.embeds, components: m.components, allowed_mentions: { parse: [], users: inChannel ? [DISCORD.owner] : [] } }, m.file); }
    catch (e) {
        if (!inChannel) discordDm = '';
        if (/\b50007\b/.test(e.message)) console.warn('⚠️ The bot cannot send you a direct message. Add it to a server you are in (invite with scope "bot"), allow DMs from server members, or set DISCORD_FEEDBACK_CHANNEL_ID.');
        throw e;
    }
}
const feedbackSeen = new Map(); // text hash -> time (ignores the same text sent again within an hour)
const FEEDBACK_KINDS = { idea: '💡 Idea', bug: '🐞 Bug report', other: '💬 Something else' };
const FEEDBACK_COLORS = { idea: 0xf5b83d, bug: 0xe5484d, other: 0x6b7bff }; // the stripe on the Discord card
const FEEDBACK_TITLES = { idea: '💡 New idea', bug: '🐞 Bug report', other: '💬 New message' };
const FEEDBACK_GREY = 0x6b7280; // a card marked as reviewed
// The kind of card is kept in the button's custom_id ("fb:rev:bug"), so the state lives in the Discord message itself: no database, and it survives a restart.
function feedbackButtons(kind, reviewed) {
    return [{ type: 1, components: [reviewed
        ? { type: 2, style: 2, label: 'Reopen', emoji: { name: '↩️' }, custom_id: 'fb:open:' + kind }
        : { type: 2, style: 3, label: 'Mark reviewed', emoji: { name: '✅' }, custom_id: 'fb:rev:' + kind }] }];
}
// Rebuilds the card from the message Discord sends back with the click. Text, fields and time are copied as they are.
function feedbackReview(msg, kind, reviewed) {
    const old = (msg && Array.isArray(msg.embeds) && msg.embeds[0]) || {};
    const e = {
        title: reviewed ? '✅ Reviewed' : FEEDBACK_TITLES[kind], description: old.description, color: reviewed ? FEEDBACK_GREY : FEEDBACK_COLORS[kind],
        fields: (old.fields || []).map(f => f.inline ? { name: f.name, value: f.value, inline: true } : { name: f.name, value: f.value }),
        timestamp: old.timestamp, footer: { text: 'Cluster AI Feedback' + (reviewed ? ' · Reviewed' : '') }
    };
    const att = msg && Array.isArray(msg.attachments) && msg.attachments[0];
    if (att && att.filename) e.image = { url: 'attachment://' + att.filename }; // keeps the screenshot
    return e;
}
// A screenshot arrives as a data URL from the page. Only real PNG/JPEG/WebP files up to 3.5 MB are accepted (checked by their first bytes, not by what the page claims).
function feedbackShot(dataUrl) {
    const m = /^data:image\/(png|jpeg|webp);base64,([A-Za-z0-9+\/=]+)$/.exec(String(dataUrl || ''));
    if (!m || m[2].length > 4800000) return null;
    const buf = Buffer.from(m[2], 'base64'); if (buf.length > 3.5 * 1024 * 1024 || buf.length < 12) return null;
    const png = buf[0] === 0x89 && buf[1] === 0x50 && buf[2] === 0x4e && buf[3] === 0x47;
    const jpg = buf[0] === 0xff && buf[1] === 0xd8 && buf[2] === 0xff;
    const webp = buf.slice(0, 4).toString('latin1') === 'RIFF' && buf.slice(8, 12).toString('latin1') === 'WEBP';
    const ext = png ? 'png' : jpg ? 'jpg' : webp ? 'webp' : '';
    return ext ? { buf, type: ext === 'jpg' ? 'image/jpeg' : 'image/' + ext, name: 'screenshot.' + ext } : null;
}
// ---------- Python sandbox (a SEPARATE Render service that holds no keys; see the fva-sandbox repo) ----------
const SANDBOX_URL = String(process.env.SANDBOX_URL || '').replace(/\/+$/, ''), SANDBOX_KEY = process.env.SANDBOX_KEY || '';
const SANDBOX_DAILY = Number(process.env.SANDBOX_DAILY) || 600;
const SB_QUEUE_MAX = Math.max(1, Number(process.env.SANDBOX_QUEUE_MAX) || 10);                  // programs that may WAIT in line at the same time; one more is told that the sandbox is full
const SB_USER_RUNS = Math.max(1, Number(process.env.SANDBOX_USER_RUNS) || 20);                  // runs one person may start ...
const SB_USER_WINDOW = Math.max(1, Number(process.env.SANDBOX_USER_MINUTES) || 10) * 60000;     // ... in this many minutes; after that the sandbox is "busy" for that person
let sandboxDay = '', sandboxUsed = 0;
const sandboxOn = () => !!(SANDBOX_URL && SANDBOX_KEY);
// What the sandbox has installed and allows (read from its /info, kept 30 minutes). The page tells the AI exactly this, so it never promises a library that is not there.
let sandboxInfo = null, sandboxInfoAt = 0;
async function getSandboxInfo() {
    if (!sandboxOn()) return null;
    if (sandboxInfo && Date.now() - sandboxInfoAt < 30 * 60000) return sandboxInfo;
    try {
        const r = await fetch(SANDBOX_URL + '/info', { headers: { 'X-Sandbox-Key': SANDBOX_KEY }, signal: AbortSignal.timeout(8000) });
        if ((r.headers.get('content-type') || '').includes('application/json')) {
            const j = await r.json();
            if (j && j.ok) { sandboxInfo = { langs: Object.keys(j.langs || {}).slice(0, 20), python: String(j.python || '').slice(0, 20), libs: Object.fromEntries(Object.entries(j.libs || {}).slice(0, 90).map(([k, v]) => [String(k).slice(0, 40), String(v).slice(0, 20)])), more: (Array.isArray(j.more) ? j.more : []).slice(0, 80).map(x => String(x).slice(0, 30)), limits: { memoryMB: Number(j.limits && j.limits.memoryMB) || 0, seconds: Number(j.limits && j.limits.seconds) || 0, workspaceMinutes: Number(j.limits && j.limits.workspaceMinutes) || 0 }, helpers: (Array.isArray(j.helpers) ? j.helpers : []).slice(0, 12).map(h => String(h).slice(0, 30)) }; sandboxInfoAt = Date.now(); }
        }
    } catch (e) { /* asleep or an older sandbox: the page falls back to its built-in text */ }
    return sandboxInfo;
}
app.get('/api/sandbox/status', async (req, res) => res.json({ on: sandboxOn(), info: await getSandboxInfo() }));
app.post('/api/sandbox/wake', (req, res) => {
    if (!sandboxOn()) return res.json({ ok: false });
    if (hit(`sbw:${req.ip}`, 4, 10 * 60000) && hit('sbw:all', 40, 3600000)) {
        fetch(SANDBOX_URL + '/ping', { signal: AbortSignal.timeout(90000) }).catch(() => {}); // starts the sleeping service; nothing is sent to it
    }
    res.json({ ok: true });
});
// Checks a run request (size, rate limits, daily budget) and returns { code, stdinText, inputs }, or null after answering with an error.
function sbPrepare(req, res) {
    if (!sandboxOn()) { res.status(503).json({ ok: false, error: 'Python is not switched on for this site yet.' }); return null; }
    const code = req.body && req.body.code;
    if (typeof code !== 'string' || !code.trim()) { res.status(400).json({ ok: false, error: 'No code to run.' }); return null; }
    if (code.length > 40000) { res.status(413).json({ ok: false, error: 'That program is too long to run here.' }); return null; }
    if (!hit(`sb:${req.ip}`, SB_USER_RUNS, SB_USER_WINDOW) || !hit(`sbd:${req.ip}`, 200, 86400000)) { res.status(429).json({ ok: false, error: `The sandbox is busy for you right now: ${SB_USER_RUNS} runs in ${Math.round(SB_USER_WINDOW / 60000)} minutes is the limit. Please wait a few minutes and try again.` }); return null; }
    // optional: text for input() / sys.stdin, and the user's attached files (they appear in the folder in/ for the program)
    const stdinText = typeof req.body.stdin === 'string' ? req.body.stdin.slice(0, 20000) : '';
    let inputs = [], inBytes = 0;
    if (Array.isArray(req.body.inputs)) for (const f of req.body.inputs.slice(0, 6)) {
        if (!f || typeof f.name !== 'string' || typeof f.b64 !== 'string') continue;
        inBytes += f.b64.length; if (inBytes > 8 * 1024 * 1024) break;
        inputs.push({ name: f.name.replace(/[^\w.\- ]/g, '_').slice(0, 80), b64: f.b64 });
    }
    const today = new Date().toISOString().slice(0, 10);
    if (sandboxDay !== today) { sandboxDay = today; sandboxUsed = 0; }
    if (sandboxUsed >= SANDBOX_DAILY) { res.status(429).json({ ok: false, error: 'Python has reached its limit for today. It resets at midnight UTC.' }); return null; }
    sandboxUsed++;
    // The chat's id becomes an unguessable workspace id (only this server can make it), so files from earlier runs of THE SAME chat come back in in/
    const wsRaw = typeof req.body.ws === 'string' ? req.body.ws.slice(0, 80) : '';
    const ws = wsRaw ? crypto.createHmac('sha256', SANDBOX_KEY).update('ws:' + wsRaw).digest('hex').slice(0, 32) : '';
    const lang = /^[a-z+]{1,12}$/.test(req.body.lang) ? req.body.lang : 'python';
    return { code, stdinText, inputs, ws, lang };
}
// Sends one program to the sandbox and waits for the answer. The sandbox may be asleep (about a minute to wake), so it tries a few times;
// only the code and the shared password are sent. Returns { status, body }, or null when the caller stopped waiting (isGone() / outer abort).
const SB_REQ_MS = 16 * 60000;   // one run may take up to 10-15 minutes inside the sandbox (it streams spaces while it works, so the connection stays alive)
async function sandboxExec(code, stdinText, inputs, isGone, setNote, deadline, outer, ws, lang) {
    let last = 'The sandbox did not answer.';
    for (let i = 0; i < 6; i++) {
        if (isGone()) return null;
        if (deadline && Date.now() > deadline) break;
        if (setNote) setNote('');
        const at = new AbortController(), tm = setTimeout(() => at.abort(), SB_REQ_MS), onAbort = () => at.abort();
        if (outer) outer.addEventListener('abort', onAbort, { once: true });
        let wait = 8000;
        try {
            const r = await fetch(SANDBOX_URL + '/run', {
                method: 'POST', headers: { 'Content-Type': 'application/json', 'X-Sandbox-Key': SANDBOX_KEY },
                body: JSON.stringify({ code, stdin: stdinText, inputs, ws: ws || undefined, lang }), signal: at.signal
            });
            const ct = r.headers.get('content-type') || '';
            if (ct.includes('application/json')) {
                const j = await r.json();
                if (r.status === 401 || r.status === 503) { console.error('[sandbox] key problem:', j.error); return { status: 502, body: { ok: false, error: 'The sandbox is set up wrongly (key). Tell the site owner.' } }; }
                if (r.status === 429) { last = 'The sandbox is busy with another program.'; wait = 3000; if (setNote) setNote(last); }
                else if (!j.ok) return { status: 502, body: { ok: false, error: String(j.error || 'The sandbox could not run that.').slice(0, 200) } };
                else {
                    const files = (Array.isArray(j.files) ? j.files : []).slice(0, 10).map(f => ({ name: String(f.name || 'file').replace(/[^\w.\- ]/g, '_').slice(0, 80), size: Number(f.size) || 0, b64: String(f.b64 || '') }));
                    return { status: 200, body: { ok: true, stdout: String(j.stdout || '').slice(0, 20000), stderr: String(j.stderr || '').slice(0, 20000), exit: j.exit ?? null, timedOut: !!j.timedOut, truncated: !!j.truncated, blocked: j.blocked ? String(j.blocked).slice(0, 300) : '', ms: Number(j.ms) || 0, peakMB: Number(j.peakMB) || 0, memoryExceeded: !!j.memoryExceeded, files,
                        workspace: (Array.isArray(j.workspace) ? j.workspace : []).slice(0, 30).map(f => ({ name: String(f.name || '').replace(/[^\w.\- ]/g, '_').slice(0, 80), size: Number(f.size) || 0 })) } };
                }
            } else { last = 'The sandbox is waking up.'; if (setNote) setNote(last); } // Render shows an HTML loading page while a free service starts
        } catch (e) {
            if (outer && outer.aborted) return null;
            last = 'The sandbox is waking up.'; if (setNote) setNote(last);
        } finally { clearTimeout(tm); if (outer) outer.removeEventListener('abort', onAbort); }
        if (isGone()) return null;
        await new Promise(r => setTimeout(r, wait));
    }
    return { status: 504, body: { ok: false, error: last + ' Please try again in a minute.' } };
}
app.post('/api/sandbox/run', async (req, res) => {   // the simple way (the Run button of older pages): wait here for the answer
    const p = sbPrepare(req, res); if (!p) return;
    const out = await sandboxExec(p.code, p.stdinText, p.inputs, () => req.destroyed || res.writableEnded, null, 0, null, p.ws, p.lang);
    if (!out) { sandboxUsed = Math.max(0, sandboxUsed - 1); return; }
    if (out.status === 504) sandboxUsed = Math.max(0, sandboxUsed - 1);
    res.status(out.status).json(out.body);
});

// ---------- Background Python jobs: the page starts a run and asks again and again how it is going, so a run keeps going on the server
// when the page is reloaded or closed, and the page can pick the result up later. Jobs live in memory only (a restart of this service
// loses them) and the result is kept for 30 minutes. One program at a time reaches the sandbox; the others wait in line.
const sbJobs = new Map();
const SB_JOB_TTL = 30 * 60000, SB_JOB_MAX_MS = 15 * 60000;
let sbChain = Promise.resolve();
const sbActive = j => j.state === 'queued' || j.state === 'running';
function sbView(j) {
    const now = Date.now(), v = { ok: true, id: j.id, state: j.state, note: j.note || '', elapsedMs: (j.finished || now) - j.created };
    if (j.state === 'queued') {
        const mine = [...sbJobs.values()].filter(x => sbActive(x) && x.created < j.created); v.ahead = mine.length;
        v.waiting = [...sbJobs.values()].filter(x => x.state === 'queued').length; v.max = SB_QUEUE_MAX;
        v.position = [...sbJobs.values()].filter(x => x.state === 'queued' && x.created < j.created).length + 1;   // the line is only shown when it exists: "#2 of 5"
    }
    if (j.state === 'done') v.result = j.result;
    return v;
}
app.post('/api/sandbox/start', (req, res) => {
    if (!sandboxOn()) return res.status(503).json({ ok: false, error: 'Python is not switched on for this site yet.' });
    const active = [...sbJobs.values()].filter(sbActive);
    if (active.filter(j => j.ip === req.ip).length >= 3) return res.status(429).json({ ok: false, error: 'Several of your programs are already waiting. Please wait for them to finish.' });
    if (active.filter(j => j.state === 'queued').length >= SB_QUEUE_MAX) return res.status(429).json({ ok: false, error: `The sandbox is full right now (${SB_QUEUE_MAX} programs are waiting). Please try again in a minute.` });
    const p = sbPrepare(req, res); if (!p) return;
    const job = { id: crypto.randomBytes(16).toString('hex'), ip: req.ip, state: 'queued', note: '', created: Date.now(), started: 0, finished: 0, result: null, ac: new AbortController(), code: p.code, stdin: p.stdinText, inputs: p.inputs, ws: p.ws, lang: p.lang };
    sbJobs.set(job.id, job);
    sbChain = sbChain.then(async () => {
        if (job.state === 'cancelled') return;
        job.state = 'running'; job.started = Date.now();
        const out = await sandboxExec(job.code, job.stdin, job.inputs, () => job.ac.signal.aborted, n => { job.note = n; }, Date.now() + SB_JOB_MAX_MS, job.ac.signal, job.ws, job.lang);
        job.code = null; job.inputs = null; job.finished = Date.now();
        if (job.state === 'cancelled' || !out) { job.state = 'cancelled'; sandboxUsed = Math.max(0, sandboxUsed - 1); return; }
        if (out.status === 504) sandboxUsed = Math.max(0, sandboxUsed - 1);
        job.result = out.body; job.state = 'done'; job.note = '';
    }).catch(e => { console.error('[sandbox job]', e && e.message); job.code = null; job.inputs = null; job.finished = Date.now(); job.result = { ok: false, error: 'The run failed on the server.' }; job.state = 'done'; });
    res.json({ ok: true, id: job.id });
});
app.get('/api/sandbox/job/:id', (req, res) => {
    if (!hit(`sbp:${req.ip}`, 180, 60000)) return res.status(429).json({ ok: false, error: 'Too many checks. Wait a moment.' });
    const j = sbJobs.get(String(req.params.id || ''));
    if (!j) return res.status(404).json({ ok: false, gone: true, error: 'This run is no longer on the server (the service restarted, or the result expired).' });
    res.set('Cache-Control', 'no-store').json(sbView(j));
});
app.post('/api/sandbox/job/:id/cancel', (req, res) => {
    const j = sbJobs.get(String(req.params.id || ''));
    if (j && sbActive(j)) { j.state = 'cancelled'; j.finished = Date.now(); j.ac.abort(); }   // the sandbox stops a program when this service hangs up on it
    res.json({ ok: true });
});
setInterval(() => {
    const now = Date.now();
    for (const [id, j] of sbJobs) if (!sbActive(j) && now - (j.finished || j.created) > SB_JOB_TTL) sbJobs.delete(id);
    const finished = [...sbJobs.values()].filter(j => !sbActive(j)).sort((a, b) => a.finished - b.finished);
    while (finished.length > 40) sbJobs.delete(finished.shift().id);
}, 60000).unref();

app.post('/api/feedback', async (req, res) => {
    if (!DISCORD.token || !/^\d+$/.test(DISCORD.owner)) return res.status(503).json({ error: 'Suggestions are not switched on for this site yet.' });
    if (!hit(`fb:${req.ip}`, 3, 10 * 60000) || !hit('fb:all', 30, 3600000)) return res.status(429).json({ error: 'You sent a few suggestions already. Please try again later.' });
    const b = req.body || {};
    if (b.website) return res.json({ ok: true }); // hidden field that only bots fill in
    const clean = (s, n) => String(s ?? '').replace(/[\u0000-\u0008\u000b\u000c\u000e-\u001f\u007f]/g, '').trim().slice(0, n);
    const text = clean(b.text, 1000), contact = clean(b.contact, 80).replace(/\s+/g, ' '), kind = FEEDBACK_KINDS[b.kind] ? b.kind : 'other';
    if (text.length < 5) return res.status(400).json({ error: 'Please write a few more words.' });
    const key = crypto.createHash('sha256').update(text.toLowerCase()).digest('hex'), now = Date.now();
    if (feedbackSeen.size > 200) for (const [k, t] of feedbackSeen) if (now - t > 3600000) feedbackSeen.delete(k);
    if (now - (feedbackSeen.get(key) || 0) < 3600000) return res.json({ ok: true });
    const file = b.shot ? feedbackShot(b.shot) : null;
    if (b.shot && !file) return res.status(400).json({ error: 'That screenshot could not be used. Try a smaller PNG or JPG.' });
    const fields = [{ name: 'From', value: contact || '_No name or contact left_', inline: true }, { name: 'Type', value: FEEDBACK_KINDS[kind], inline: true }];
    if (kind === 'bug' && b.meta && typeof b.meta === 'object') {
        const mv = (v, n) => clean(v, n).replace(/[`*_~|>]/g, '');
        const info = [['Browser', mv(b.meta.browser, 60)], ['Screen', mv(b.meta.screen, 20)], ['Theme', mv(b.meta.theme, 12)], ['App version', mv(b.meta.version, 40)]].filter(x => x[1]);
        if (info.length) fields.push({ name: 'Context', value: info.map(x => `**${x[0]}:** ${x[1]}`).join('\n').slice(0, 500) });
    }
    if (file) fields.push({ name: 'Screenshot', value: 'Attached below', inline: true });
    const embed = { title: FEEDBACK_TITLES[kind], description: text, color: FEEDBACK_COLORS[kind], fields, timestamp: new Date().toISOString(), footer: { text: 'Cluster AI Feedback' } };
    if (file) embed.image = { url: 'attachment://' + file.name };
    try { await notifyOwner({ embeds: [embed], components: feedbackButtons(kind, false), file }); feedbackSeen.set(key, now); res.json({ ok: true }); }
    catch (e) { console.error('[feedback]', e.message); res.status(502).json({ error: 'Could not send it right now. Please try again later.' }); }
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
    for (const k of Object.keys(freeRest)) delete freeRest[k];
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
