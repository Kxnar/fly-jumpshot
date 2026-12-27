// Reproducible, zero-dependency headless demo capture pipeline for ts fly ballin.
//
// Discovers headless Chromium under ~/.cache/ms-playwright/, serves the repo on
// an ephemeral 127.0.0.1 port, selects a genuine made jump shot deterministically,
// steps the browser frame-by-frame in manual=1 mode via native Node WebSocket CDP,
// and encodes a hero keyframe + animated WebP/GIF (and optional MP4) with ffmpeg.
//
// Usage:
//   node tools/capture_demo.mjs \
//     --brain mlp \
//     --cam broadcast \
//     --seed-start 1000 \
//     --width 960 --height 540 --fps 20 \
//     --out-image /path/to/shot.png \
//     --out-clip /path/to/shot.webp
//
// Also exports headless browser utilities (findChromium, startStaticServer,
// launchHeadlessChrome, CDPClient) for reuse by test/browser.test.mjs.

import { gunzipSync } from 'node:zlib';
import { createServer } from 'node:http';
import {
  accessSync, constants, copyFileSync, createReadStream, existsSync,
  mkdirSync, readdirSync, readFileSync, rmSync, statSync, writeFileSync,
} from 'node:fs';
import { spawn, execFileSync } from 'node:child_process';
import { dirname, extname, join, normalize, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import { randomBytes } from 'node:crypto';
import { homedir } from 'node:os';

import * as C from '../src/config.js';
import { makeEnv, makeRng, observe, step, reset } from '../src/sim.js';
import { weightsRule } from '../src/rule.js';
import { brainOptions, makeBrain } from '../src/factory.js';
import { loadBrainJSON } from './brainfile.mjs';

const HERE = dirname(fileURLToPath(import.meta.url));
export const REPO_ROOT = resolve(HERE, '..');

const DEFAULT_WEIGHTS = {
  cns: 'weights.json',
  mlp: 'weights-mlp-control.json',
  'cns-shuffled': 'weights-shuffled.json',
  'mlp-matched': 'weights-mlp-matched-lr001.json',
};

const MIME_TYPES = {
  '.html': 'text/html; charset=utf-8',
  '.js': 'text/javascript; charset=utf-8',
  '.mjs': 'text/javascript; charset=utf-8',
  '.json': 'application/json; charset=utf-8',
  '.css': 'text/css; charset=utf-8',
  '.svg': 'image/svg+xml',
  '.png': 'image/png',
  '.webp': 'image/webp',
  '.gif': 'image/gif',
  '.ico': 'image/x-icon',
};

export function getCacheRoot() {
  const base = process.env.XDG_CACHE_HOME || join(homedir(), '.cache');
  return join(base, 'fly-jumpshot');
}

function isExecutable(p) {
  try {
    accessSync(p, constants.X_OK);
    return statSync(p).isFile();
  } catch {
    return false;
  }
}

// Dynamically discover an installed Chromium binary under ~/.cache/ms-playwright/
// (or CHROME_PATH / CHROMIUM_PATH if explicitly provided).
export function findChromium() {
  for (const envKey of ['CHROME_PATH', 'CHROMIUM_PATH']) {
    const p = process.env[envKey];
    if (p && isExecutable(p)) {
      return { executablePath: p, isHeadlessShell: p.includes('headless-shell') || p.includes('headless_shell') };
    }
  }

  const roots = [join(homedir(), '.cache', 'ms-playwright')];
  for (const root of roots) {
    if (!existsSync(root)) continue;
    let entries;
    try { entries = readdirSync(root); } catch { continue; }

    const revNum = (name) => {
      const m = name.match(/(\d+)$/);
      return m ? Number(m[1]) : 0;
    };

    // Prefer full chromium-* (--headless=new) over chromium_headless_shell-*.
    const fullDirs = entries.filter((e) => /^chromium-\d+/.test(e)).sort((a, b) => revNum(b) - revNum(a));
    for (const d of fullDirs) {
      for (const rel of ['chrome-linux64/chrome', 'chrome-linux/chrome']) {
        const cand = join(root, d, rel);
        if (isExecutable(cand)) return { executablePath: cand, isHeadlessShell: false };
      }
    }

    const shellDirs = entries.filter((e) => /^chromium_headless_shell-\d+/.test(e)).sort((a, b) => revNum(b) - revNum(a));
    for (const d of shellDirs) {
      for (const rel of ['chrome-headless-shell-linux64/chrome-headless-shell', 'chrome-headless-shell-linux/chrome-headless-shell']) {
        const cand = join(root, d, rel);
        if (isExecutable(cand)) return { executablePath: cand, isHeadlessShell: true };
      }
    }
  }
  return null;
}

// In-process static HTTP server on 127.0.0.1:0 (ephemeral port).
export async function startStaticServer(rootDir = REPO_ROOT, extraRoutes = {}) {
  const absRoot = resolve(rootDir);
  const server = createServer((req, res) => {
    let pathname;
    try {
      pathname = decodeURIComponent(new URL(req.url, 'http://127.0.0.1').pathname);
    } catch {
      res.writeHead(400).end('bad request');
      return;
    }

    let filePath = null;
    if (Object.prototype.hasOwnProperty.call(extraRoutes, pathname)) {
      filePath = extraRoutes[pathname];
    } else {
      const rel = pathname === '/' ? '/index.html' : pathname;
      const candidate = resolve(absRoot, '.' + normalize('/' + rel));
      if (!candidate.startsWith(absRoot + '/') && candidate !== absRoot) {
        res.writeHead(403).end('forbidden');
        return;
      }
      filePath = candidate;
    }

    let st;
    try {
      st = statSync(filePath);
      if (st.isDirectory()) throw new Error('dir');
    } catch {
      res.writeHead(404, { 'content-type': 'text/plain' }).end(`not found: ${pathname}`);
      return;
    }

    res.writeHead(200, {
      'content-type': MIME_TYPES[extname(filePath)] ?? 'application/octet-stream',
      'content-length': st.size,
      'cache-control': 'no-cache',
    });
    createReadStream(filePath).pipe(res);
  });

  await new Promise((res, rej) => {
    server.once('error', rej);
    server.listen(0, '127.0.0.1', res);
  });
  const addr = server.address();
  const baseUrl = `http://127.0.0.1:${addr.port}`;
  return {
    server,
    port: addr.port,
    baseUrl,
    close: () => new Promise((res) => server.close(() => res())),
  };
}

// Minimal CDP client over Node's built-in globalThis.WebSocket.
export class CDPClient {
  constructor(ws) {
    this.ws = ws;
    this.nextId = 1;
    this.pending = new Map();
    this.listeners = new Map();

    ws.addEventListener('message', (ev) => {
      let msg;
      try { msg = JSON.parse(String(ev.data)); } catch { return; }
      if (msg.id !== undefined) {
        const slot = this.pending.get(msg.id);
        if (!slot) return;
        this.pending.delete(msg.id);
        clearTimeout(slot.timer);
        if (msg.error) slot.reject(new Error(`CDP ${slot.method}: ${msg.error.message || JSON.stringify(msg.error)}`));
        else slot.resolve(msg.result);
      } else if (msg.method) {
        const set = this.listeners.get(msg.method);
        if (set) for (const fn of set) fn(msg.params);
      }
    });

    ws.addEventListener('close', () => {
      for (const [, slot] of this.pending) {
        clearTimeout(slot.timer);
        slot.reject(new Error(`CDP WebSocket closed while waiting for ${slot.method}`));
      }
      this.pending.clear();
    });
  }

  on(method, fn) {
    if (!this.listeners.has(method)) this.listeners.set(method, new Set());
    this.listeners.get(method).add(fn);
    return () => this.listeners.get(method)?.delete(fn);
  }

  send(method, params = {}, timeoutMs = 15000) {
    const id = this.nextId++;
    return new Promise((resolvePromise, rejectPromise) => {
      const timer = setTimeout(() => {
        this.pending.delete(id);
        rejectPromise(new Error(`CDP ${method} timed out after ${timeoutMs}ms`));
      }, timeoutMs);
      this.pending.set(id, { resolve: resolvePromise, reject: rejectPromise, timer, method });
      this.ws.send(JSON.stringify({ id, method, params }));
    });
  }

  async evalValue(expression, { awaitPromise = true, timeoutMs = 15000 } = {}) {
    const res = await this.send('Runtime.evaluate', {
      expression,
      returnByValue: true,
      awaitPromise,
    }, timeoutMs);
    if (res.exceptionDetails) {
      const text = res.exceptionDetails.exception?.description || res.exceptionDetails.text || 'JS exception';
      throw new Error(`Runtime.evaluate failed: ${text}`);
    }
    return res.result?.value;
  }

  async waitForCondition(expression, { timeoutMs = 15000, intervalMs = 40 } = {}) {
    const deadline = Date.now() + timeoutMs;
    while (Date.now() < deadline) {
      const val = await this.evalValue(`Boolean(${expression})`, { awaitPromise: false });
      if (val) return true;
      await new Promise((r) => setTimeout(r, intervalMs));
    }
    throw new Error(`Timed out after ${timeoutMs}ms waiting for: ${expression}`);
  }

  close() {
    try { this.ws.close(); } catch { /* ignore */ }
  }
}

async function openWebSocket(url, timeoutMs = 10000) {
  return new Promise((res, rej) => {
    const ws = new WebSocket(url);
    const timer = setTimeout(() => {
      try { ws.close(); } catch { /* ignore */ }
      rej(new Error(`WebSocket connect timeout: ${url}`));
    }, timeoutMs);
    ws.addEventListener('open', () => { clearTimeout(timer); res(ws); }, { once: true });
    ws.addEventListener('error', (ev) => {
      clearTimeout(timer);
      rej(new Error(`WebSocket connect error: ${ev?.message || url}`));
    }, { once: true });
  });
}

// Launch strictly headless, isolated Chromium with a disposable profile under
// ~/.cache/fly-jumpshot/ and return a connected CDP page session + cleanup().
export async function launchHeadlessChrome({ width = 960, height = 540, cacheRoot = getCacheRoot() } = {}) {
  const found = findChromium();
  if (!found) {
    throw new Error('Headless Chromium binary not found under ~/.cache/ms-playwright/');
  }

  mkdirSync(cacheRoot, { recursive: true });
  const suffix = `${process.pid}-${Date.now()}-${randomBytes(3).toString('hex')}`;
  const profileDir = join(cacheRoot, `chrome-profile-${suffix}`);
  mkdirSync(profileDir, { recursive: true });

  const args = [
    found.isHeadlessShell ? '--headless' : '--headless=new',
    '--no-sandbox',
    '--disable-gpu-sandbox',
    '--disable-dev-shm-usage',
    '--disable-background-networking',
    '--disable-default-apps',
    '--disable-extensions',
    '--disable-sync',
    '--metrics-recording-only',
    '--no-first-run',
    '--mute-audio',
    '--hide-scrollbars',
    '--remote-debugging-port=0',
    `--user-data-dir=${profileDir}`,
    `--window-size=${width},${height}`,
    'about:blank',
  ];

  const proc = spawn(found.executablePath, args, {
    stdio: ['ignore', 'pipe', 'pipe'],
    env: { ...process.env, DISPLAY: '' },
  });

  let stderrBuf = '';
  let cdp = null;

  const cleanup = async () => {
    if (cdp) {
      cdp.close();
      cdp = null;
    }
    if (proc.exitCode === null && !proc.killed) {
      try { proc.kill('SIGTERM'); } catch { /* ignore */ }
      await new Promise((r) => {
        const t = setTimeout(() => {
          try { if (proc.exitCode === null) proc.kill('SIGKILL'); } catch { /* ignore */ }
          r();
        }, 2000);
        proc.once('exit', () => { clearTimeout(t); r(); });
      });
    }
    try { rmSync(profileDir, { recursive: true, force: true }); } catch { /* ignore */ }
  };

  try {
    const devToolsUrl = await new Promise((resolveUrl, rejectUrl) => {
      const timer = setTimeout(() => {
        rejectUrl(new Error(`Chromium did not emit DevTools URL within 15s.\nStderr:\n${stderrBuf}`));
      }, 15000);

      proc.stderr.on('data', (chunk) => {
        stderrBuf += chunk.toString('utf8');
        const m = stderrBuf.match(/DevTools listening on (ws:\/\/127\.0\.0\.1:(\d+)\/[^\s]+)/);
        if (m) {
          clearTimeout(timer);
          resolveUrl({ wsUrl: m[1], port: Number(m[2]) });
        }
      });

      proc.once('exit', (code, signal) => {
        clearTimeout(timer);
        rejectUrl(new Error(`Chromium exited prematurely (code=${code}, signal=${signal}).\nStderr:\n${stderrBuf}`));
      });
    });

    // Discover the page target WebSocket URL.
    let pageWsUrl = null;
    for (let attempt = 0; attempt < 20 && !pageWsUrl; attempt++) {
      const r = await fetch(`http://127.0.0.1:${devToolsUrl.port}/json/list`);
      const list = await r.json();
      const page = list.find((t) => t.type === 'page' && t.webSocketDebuggerUrl);
      if (page) {
        pageWsUrl = page.webSocketDebuggerUrl;
        break;
      }
      if (attempt === 5) {
        const created = await fetch(`http://127.0.0.1:${devToolsUrl.port}/json/new?about:blank`, { method: 'PUT' })
          .then((res) => res.ok ? res.json() : null)
          .catch(() => null);
        if (created?.webSocketDebuggerUrl) {
          pageWsUrl = created.webSocketDebuggerUrl;
          break;
        }
      }
      await new Promise((r2) => setTimeout(r2, 100));
    }
    if (!pageWsUrl) throw new Error('Could not find a CDP page target in headless Chromium');

    const ws = await openWebSocket(pageWsUrl);
    cdp = new CDPClient(ws);

    const consoleErrors = [];
    const pageErrors = [];
    cdp.on('Runtime.consoleAPICalled', (p) => {
      if (p.type === 'error') {
        const text = (p.args || []).map((a) => a.value ?? a.description ?? '').join(' ');
        consoleErrors.push(text || 'console.error');
      }
    });
    cdp.on('Runtime.exceptionThrown', (p) => {
      const d = p.exceptionDetails;
      const text = d?.exception?.description || d?.text || 'uncaught exception';
      pageErrors.push(text);
    });

    await cdp.send('Page.enable');
    await cdp.send('Runtime.enable');
    await cdp.send('Emulation.setDeviceMetricsOverride', {
      width,
      height,
      deviceScaleFactor: 1,
      mobile: false,
    });

    return {
      cdp,
      proc,
      profileDir,
      executablePath: found.executablePath,
      consoleErrors,
      pageErrors,
      cleanup,
    };
  } catch (err) {
    await cleanup();
    throw err;
  }
}

// --- Deterministic made-shot selection ---------------------------------------

export function simulateSeed(brain, params, seed, rule = 'legacy') {
  const env = makeEnv(makeRng(seed), rule);
  reset(env, env.rng);
  const act = new Float64Array(C.ACT);
  const h = C.HOOP;

  let pickupStep = -1;
  let releaseStep = -1;
  let releaseDist = 0;
  let apexY = 0;
  let scoreStep = -1;

  for (let k = 0; ; k++) {
    const prevHolding = env.holding;
    const prevShots = env.shots;
    if (k < C.EPISODE_STEPS) brain.forward(params, observe(env), act);
    const over = step(env, act);

    if (!prevHolding && env.holding && pickupStep < 0) pickupStep = k + 1;
    if (env.shots > prevShots) {
      releaseStep = k + 1;
      releaseDist = env.release.rimDist;
      apexY = 0;
    }
    if (releaseStep >= 0 && env.ball.p[1] > apexY) apexY = env.ball.p[1];
    if (env.scored) {
      scoreStep = k + 1;
      break;
    }
    if (over) break;
  }

  return {
    seed, rule, crossing: env.crossing,
    scored: env.scored,
    pickup: env.pickup,
    shots: env.shots,
    pickupStep,
    releaseStep,
    scoreStep,
    flightSteps: (releaseStep >= 0 && scoreStep >= 0) ? (scoreStep - releaseStep) : 0,
    releaseDist,
    apexY,
    rimOffset: rule !== 'legacy' ? env.crossing?.offset ?? Infinity : Math.hypot(env.ball.p[0] - h.x, env.ball.p[1] - h.y),
  };
}

export function findBestMadeShot(brain, params, { seedStart = 1000, maxSeeds = 500, exactSeed = null, rule = 'legacy' } = {}) {
  if (exactSeed !== null) {
    const res = simulateSeed(brain, params, exactSeed, rule);
    if (!res.scored) {
      throw new Error(`Forced --seed ${exactSeed} did not score (pickup=${res.pickup}, shots=${res.shots})`);
    }
    return res;
  }

  const candidates = [];
  const limit = seedStart + maxSeeds;
  for (let s = seedStart; s < limit; s++) {
    const r = simulateSeed(brain, params, s, rule);
    if (!r.scored || !r.pickup) continue;
    if (r.releaseDist < C.SHOT_MIN_DIST) continue;
    if (r.shots !== 1) continue;

    // Aesthetic quality score: clean mid-range arc (6..10m), high visible apex,
    // crisp flight time (>= 10 steps), punchy episode length (~50..105 steps).
    const distIdeal = 1 - Math.min(1, Math.abs(r.releaseDist - 7.8) / 6.0);
    const arcBonus = Math.min(1.5, Math.max(0, (r.apexY - C.HOOP.y) / 2.2));
    const flightBonus = Math.min(1.2, r.flightSteps / 14);
    const lenPenalty = r.scoreStep > 110 ? (r.scoreStep - 110) * 0.03 : 0;
    const swishBonus = Math.max(0, 1 - r.rimOffset / C.HOOP.r) * 0.6;
    r.quality = distIdeal * 2.0 + arcBonus + flightBonus + swishBonus - lenPenalty;
    candidates.push(r);
    if (candidates.length >= 25) break;
  }

  if (!candidates.length) {
    throw new Error(
      `No genuine made jump shot (pickup + releaseDist >= ${C.SHOT_MIN_DIST}m + score) ` +
      `found in seeds ${seedStart}..${limit - 1}.`,
    );
  }
  candidates.sort((a, b) => b.quality - a.quality);
  return candidates[0];
}

// --- CLI ---------------------------------------------------------------------

function parseArgs(argv) {
  const out = {};
  for (let i = 0; i < argv.length; i++) {
    const tok = argv[i];
    if (!tok.startsWith('--')) continue;
    const key = tok.slice(2);
    const next = argv[i + 1];
    if (next === undefined || next.startsWith('--')) out[key] = true;
    else { out[key] = next; i++; }
  }
  return out;
}

function runFfmpeg(args) {
  execFileSync('/usr/bin/ffmpeg', ['-hide_banner', '-loglevel', 'error', '-y', ...args], {
    stdio: ['ignore', 'pipe', 'pipe'],
  });
}

async function main() {
  const args = parseArgs(process.argv.slice(2));
  const kind = String(args.brain || 'cns');
  const cam = String(args.cam || 'broadcast');
  const seedStart = Number(args['seed-start'] ?? 1000);
  const maxSeeds = Number(args['max-seeds'] ?? 500);
  const exactSeed = args.seed !== undefined ? Number(args.seed) : null;
  const width = Number(args.width ?? 960);
  const height = Number(args.height ?? 540);
  const fps = Number(args.fps ?? 20);
  const holdFrames = Number(args['hold-frames'] ?? Math.round(0.75 * fps));
  const outImage = args['out-image'] ? resolve(String(args['out-image'])) : null;
  const outClip = args['out-clip'] ? resolve(String(args['out-clip'])) : null;
  const outGif = args['out-gif'] ? resolve(String(args['out-gif'])) : null;
  const outMp4 = args['out-mp4'] ? resolve(String(args['out-mp4'])) : null;

  if (!outImage && !outClip && !outGif && !outMp4) {
    throw new Error('Specify at least one output: --out-image, --out-clip, --out-gif, or --out-mp4');
  }
  if (!['chase', 'sideline', 'broadcast'].includes(cam)) {
    throw new Error(`Invalid --cam '${cam}' (expected chase, sideline, or broadcast)`);
  }

  const defaultWRel = kind === 'cns' && args.rule !== 'legacy'
    ? 'weights-hoop-pilot.json' : DEFAULT_WEIGHTS[kind];
  const weightsPath = args.weights
    ? resolve(String(args.weights))
    : (defaultWRel ? join(REPO_ROOT, defaultWRel) : null);
  if (!weightsPath || !existsSync(weightsPath)) {
    throw new Error(
      `Weights file not found for --brain ${kind}: ${weightsPath || '(none)'}.\n` +
      `Pass --weights <path> or run with --brain mlp (using weights-mlp-control.json).`,
    );
  }

  const bytes = readFileSync(weightsPath);
  const weightsData = JSON.parse(weightsPath.endsWith('.gz') ? gunzipSync(bytes) : bytes);
  const rule = weightsRule(weightsData, args.rule);
  if (weightsData.kind !== kind) throw new Error(`Expected ${kind} weights, received ${weightsData.kind}`);
  const needsBrain = kind !== 'mlp';
  const brainJson = needsBrain ? loadBrainJSON() : null;
  const brain = makeBrain(kind, brainJson, brainOptions(weightsData));

  if (!Array.isArray(weightsData.params) || weightsData.params.length !== brain.nParams) {
    throw new Error(
      `Weights length mismatch in ${weightsPath}: got ${weightsData.params?.length}, ` +
      `expected ${brain.nParams} for ${kind}.`,
    );
  }
  const params = Float64Array.from(weightsData.params);

  // 1. Deterministically select a clean made jump shot before launching Chromium.
  const shot = findBestMadeShot(brain, params, { seedStart, maxSeeds, exactSeed, rule });

  // 2. Serve repo + optional custom weights override on 127.0.0.1:0.
  const extraRoutes = {};
  let weightsQuery = '';
  if (args.weights) {
    extraRoutes['/__custom_weights.json'] = weightsPath;
    weightsQuery = '&weights=/__custom_weights.json';
  }
  const srv = await startStaticServer(REPO_ROOT, extraRoutes);

  const cacheRoot = getCacheRoot();
  mkdirSync(cacheRoot, { recursive: true });
  const framesDir = join(cacheRoot, `frames-${process.pid}-${Date.now()}-${randomBytes(3).toString('hex')}`);
  mkdirSync(framesDir, { recursive: true });

  let browser = null;
  try {
    browser = await launchHeadlessChrome({ width, height, cacheRoot });
    const { cdp, consoleErrors, pageErrors } = browser;

    const url = `${srv.baseUrl}/?controller=${encodeURIComponent(kind)}` +
      `&cam=${encodeURIComponent(cam)}&seed=${shot.seed}&manual=1&rule=${rule}${weightsQuery}`;
    await cdp.send('Page.navigate', { url });
    await cdp.waitForCondition('window.__fly && window.__fly.ready === true', { timeoutMs: 20000 });

    const captureFrame = async (idx, tSec) => {
      await cdp.evalValue(`window.__fly.renderNow(${tSec})`);
      const shotRes = await cdp.send('Page.captureScreenshot', { format: 'png' });
      const buf = Buffer.from(shotRes.data, 'base64');
      const file = join(framesDir, `frame_${String(idx).padStart(4, '0')}.png`);
      writeFileSync(file, buf);
      return file;
    };

    const frameFiles = [];
    let frameIdx = 0;
    let scoreFrameIdx = -1;

    // Initial frame before stepping
    frameFiles.push(await captureFrame(frameIdx++, 0));

    // Step deterministically until the shot scores, then capture celebratory hold frames.
    const maxTotalSteps = shot.scoreStep + holdFrames;
    let holdLeft = -1;
    for (let s = 0; s < maxTotalSteps; s++) {
      const state = await cdp.evalValue('window.__fly.stepOnce()');
      const tSec = frameIdx * C.CONTROL_DT;
      frameFiles.push(await captureFrame(frameIdx++, tSec));

      if (scoreFrameIdx < 0 && state.scored) {
        if (state.rule !== rule || s + 1 !== shot.scoreStep ||
            (rule !== 'legacy' && Math.abs(state.crossing.offset - shot.rimOffset) > 1e-9)) {
          throw new Error('Browser score disagrees with simulator');
        }
        scoreFrameIdx = frameIdx - 1;
        holdLeft = holdFrames;
      } else if (holdLeft > 0) {
        holdLeft--;
        if (holdLeft === 0) break;
      } else if (scoreFrameIdx < 0 && state.over) {
        throw new Error(`Browser episode ended at step ${s + 1} without scoring (expected score at step ${shot.scoreStep})`);
      }
    }

    if (scoreFrameIdx < 0) {
      throw new Error(`Browser did not trigger SCORE within ${maxTotalSteps} steps for seed ${shot.seed}`);
    }
    if (consoleErrors.length || pageErrors.length) {
      throw new Error(
        `Browser errors during capture: consoleErrors=${JSON.stringify(consoleErrors)}, ` +
        `pageErrors=${JSON.stringify(pageErrors)}`,
      );
    }

    // The first hold frame displays the same crossing, with the toast visible.
    const heroIdx = Math.min(frameFiles.length - 1, scoreFrameIdx + 1);
    const heroFramePath = frameFiles[heroIdx];

    const outputs = {};

    if (outImage) {
      mkdirSync(dirname(outImage), { recursive: true });
      const ext = extname(outImage).toLowerCase();
      if (ext === '.png') {
        copyFileSync(heroFramePath, outImage);
      } else if (ext === '.webp') {
        runFfmpeg(['-i', heroFramePath, '-c:v', 'libwebp', '-quality', '90', '-compression_level', '6', outImage]);
      } else {
        runFfmpeg(['-i', heroFramePath, outImage]);
      }
      outputs.image = { path: outImage, bytes: statSync(outImage).size };
    }

    const pattern = join(framesDir, 'frame_%04d.png');

    if (outClip) {
      mkdirSync(dirname(outClip), { recursive: true });
      const ext = extname(outClip).toLowerCase();
      if (ext === '.webp') {
        runFfmpeg([
          '-framerate', String(fps),
          '-i', pattern,
          '-c:v', 'libwebp_anim',
          '-loop', '0',
          '-lossless', '0',
          '-quality', '82',
          '-compression_level', '6',
          '-pix_fmt', 'yuva420p',
          outClip,
        ]);
      } else if (ext === '.gif') {
        runFfmpeg([
          '-framerate', String(fps),
          '-i', pattern,
          '-vf', 'split[s0][s1];[s0]palettegen=max_colors=128:stats_mode=diff[p];[s1][p]paletteuse=dither=bayer:bayer_scale=4:diff_mode=rectangle',
          '-loop', '0',
          outClip,
        ]);
      } else {
        throw new Error(`Unsupported --out-clip extension '${ext}' (use .webp or .gif)`);
      }
      outputs.clip = { path: outClip, bytes: statSync(outClip).size };
    }

    if (outGif) {
      mkdirSync(dirname(outGif), { recursive: true });
      runFfmpeg([
        '-framerate', String(fps),
        '-i', pattern,
        '-vf', 'split[s0][s1];[s0]palettegen=max_colors=128:stats_mode=diff[p];[s1][p]paletteuse=dither=bayer:bayer_scale=4:diff_mode=rectangle',
        '-loop', '0',
        outGif,
      ]);
      outputs.gif = { path: outGif, bytes: statSync(outGif).size };
    }

    if (outMp4) {
      mkdirSync(dirname(outMp4), { recursive: true });
      runFfmpeg([
        '-framerate', String(fps),
        '-i', pattern,
        '-c:v', 'libx264',
        '-pix_fmt', 'yuv420p',
        '-crf', '20',
        '-movflags', '+faststart',
        outMp4,
      ]);
      outputs.mp4 = { path: outMp4, bytes: statSync(outMp4).size };
    }

    const summary = {
      ok: true,
      controller: kind, rule,
      weights: weightsPath,
      camera: cam,
      viewport: { width, height, fps },
      episode: {
        seed: shot.seed,
        pickupStep: shot.pickupStep,
        releaseStep: shot.releaseStep,
        scoreStep: shot.scoreStep,
        flightSteps: shot.flightSteps,
        releaseDistM: Number(shot.releaseDist.toFixed(2)),
        apexYM: Number(shot.apexY.toFixed(2)),
        crossing: shot.crossing,
        rimOffsetM: Number(shot.rimOffset.toFixed(3)),
      },
      capture: {
        totalFrames: frameFiles.length,
        scoreFrameIdx,
        heroFrameIdx: heroIdx,
        holdFrames,
        consoleErrors: consoleErrors.length,
        pageErrors: pageErrors.length,
      },
      outputs,
    };
    console.log(JSON.stringify(summary, null, 2));
  } finally {
    if (browser) await browser.cleanup();
    await srv.close();
    try { rmSync(framesDir, { recursive: true, force: true }); } catch { /* ignore */ }
  }
}

const isEntry = process.argv[1] && resolve(process.argv[1]) === fileURLToPath(import.meta.url);
if (isEntry) {
  main().catch((err) => {
    console.error(`capture_demo error: ${err && err.stack ? err.stack : err}`);
    process.exit(1);
  });
}
