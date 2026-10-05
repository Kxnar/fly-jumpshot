// fly-hoops browser app.
//
// Three modes share one sim and one connectome brain:
//   watch brain  - the trained MaleCNS controller flies itself, on loop
//   fly it       - you drive it with the keyboard, same actuators
//   train here   - CEM in a worker, weights stream in live so you can watch
//                  the run improve while it happens

import * as C from '../src/config.js';
import { makeEnv, makeRng, observe, step, reset } from '../src/sim.js';
import { makeBrain } from '../src/factory.js';
import * as R from './render.js';

const $ = (id) => document.getElementById(id);
const canvas = $('view');
const ctx = canvas.getContext('2d');

const S = {
  mode: 'brain',              // brain | fly | train
  camMode: 0,                 // 0 chase, 1 sideline
  env: null,
  raw: null,                  // parsed brain.json, kept for the worker
  brain: null,
  params: null,
  trained: null,
  act: new Float64Array(C.ACT),
  ep: 0, scored: 0, shots: 0, holding: false,
  spin: 0, flash: 0, trim: 0,
  hist: [],
  worker: null,
};

const MODES = [['mBrain', 'brain'], ['mFly', 'fly'], ['mTrain', 'train']];
// Debug handle: lets the console (and automated checks) read live sim state.
window.__fly = S;

// --- boot --------------------------------------------------------------------

async function boot() {
  resize();
  addEventListener('resize', resize);

  let raw, weights;
  try {
    [raw, weights] = await Promise.all([
      fetch('./brain.json').then((r) => {
        if (!r.ok) throw new Error(`brain.json: HTTP ${r.status}`);
        return r.json();
      }),
      fetch('./weights.json').then((r) => (r.ok ? r.json() : null)).catch(() => null),
    ]);
  } catch (e) {
    $('banner').innerHTML =
      `<div><b>could not load brain.json</b><br><br>${e.message}<br><br>` +
      `Build it first:<br><code>.venv/bin/python tools/build_brain.py</code><br><br>` +
      `then serve over HTTP (ES modules need a real origin):<br>` +
      `<code>node tools/serve.mjs</code></div>`;
    return;
  }

  S.raw = raw;
  S.brain = makeBrain('cns', raw);
  S.params = S.brain.initParams(makeRng(1));
  S.brain.attachTap();

  if (weights && Array.isArray(weights.params) && weights.params.length === S.brain.nParams) {
    S.params = Float64Array.from(weights.params);
    S.trained = weights;
  }

  S.env = makeEnv(makeRng(20260904));

  $('banner').classList.add('hide');
  $('hudTitle').textContent = S.trained ? 'trained MaleCNS brain' : 'untrained MaleCNS brain';
  $('hudSub').textContent = S.trained
    ? `${(S.trained.successRate * 100).toFixed(0)}% scoring on its training eval`
    : 'no weights.json found - run tools/train.mjs';
  $('brainInfo').innerHTML = S.brain.summary().split(' | ').join('<br>') +
    (S.trained ? `<br><span class="ok">weights.json: ${(S.trained.successRate * 100).toFixed(1)}% scoring</span>` : '');

  wireUI();
  requestAnimationFrame(frame);
}

// --- loop --------------------------------------------------------------------

let acc = 0;
let last = performance.now();

function frame(now) {
  const dt = Math.min(0.25, (now - last) / 1000);
  last = now;
  acc += dt;

  let n = 0;
  while (acc >= C.CONTROL_DT && n < 8) {
    acc -= C.CONTROL_DT;
    n++;
    tick();
  }
  draw(now / 1000);
  requestAnimationFrame(frame);
}

function tick() {
  const env = S.env;
  if (S.mode === 'fly') readKeys();
  else {
    S.brain.forward(S.params, observe(env), S.act);
    if (S.trim) S.act[2] = Math.min(1, Math.max(0, S.act[2] + S.trim));
  }

  S.holding = env.holding;
  S.spin += S.act[2] * 0.6;

  const over = step(env, S.act);
  if (env.scored) { S.flash = 0.5; toast('SCORE'); }

  if (over) {
    S.ep++;
    if (env.scored) S.scored++;
    S.shots += env.shots;
    S.hist.push(env.scored ? 1 : 0);
    if (S.hist.length > 400) S.hist.shift();
    reset(env, S.env.rng);
  }
  updateHUD();
}

// --- manual controls ---------------------------------------------------------

const held = new Set();
const KEYS = ['w', 'a', 's', 'd', 'q', 'e', ' ', 'shift', 'control', 'r'];

addEventListener('keydown', (e) => {
  const k = e.key.toLowerCase();
  if (!KEYS.includes(k)) return;
  e.preventDefault();
  if (k === 'r') { doReset(); return; }
  if (k === ' ') held.has('grab') ? held.delete('grab') : held.add('grab');
  else held.add(k);
});
addEventListener('keyup', (e) => held.delete(e.key.toLowerCase()));
addEventListener('blur', () => held.clear());

function readKeys() {
  const a = S.act;
  const yaw = (held.has('d') ? 1 : 0) - (held.has('a') ? 1 : 0);
  const pitch = (held.has('w') ? 1 : 0) - (held.has('s') ? 1 : 0);
  let thrust = 0.42 + (held.has('shift') ? 0.25 : 0) - (held.has('control') ? 0.2 : 0);
  a[0] = pitch * 0.6;
  a[1] = -yaw * 0.6;
  a[2] = Math.min(1, Math.max(0, thrust));
  a[3] = held.has('grab') ? 1 : -1;                       // >0 close, <0 release
  a[4] = held.has('e') ? 1 : held.has('q') ? 0.05 : 0.35; // leg push power
}

function doReset() {
  reset(S.env, S.env.rng);
  S.ep = 0; S.scored = 0; S.shots = 0;
  S.hist.length = 0;
}

// --- draw --------------------------------------------------------------------

function resize() {
  const dpr = Math.min(2, devicePixelRatio || 1);
  canvas.width = Math.max(1, Math.round(canvas.clientWidth * dpr));
  canvas.height = Math.max(1, Math.round(canvas.clientHeight * dpr));
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
}

const cam = R.makeCamera();

function draw(t) {
  const env = S.env;
  const w = canvas.clientWidth;
  const h = canvas.clientHeight;

  const g = ctx.createLinearGradient(0, 0, 0, h);
  g.addColorStop(0, '#0b1220');
  g.addColorStop(1, '#05080f');
  ctx.fillStyle = g;
  ctx.fillRect(0, 0, w, h);

  const aim = env.holding ? [C.HOOP.x, C.HOOP.y, C.HOOP.z] : env.ball.p;
  const focus = [
    (env.fly.p[0] + aim[0]) / 2,
    (env.fly.p[1] + aim[1]) / 2,
    (env.fly.p[2] + aim[2]) / 2,
  ];
  if (S.camMode === 0) R.chase(cam, env.fly.p, env.fly.yaw, focus, w, h);
  else R.sideline(cam, focus, w, h);

  S.flash = Math.max(0, S.flash - 0.02);
  R.drawGround(ctx, cam, C);
  R.drawHoop(ctx, cam, C, S.flash > 0);
  R.drawBall(ctx, cam, env.ball.p, S.spin);
  R.drawFly(ctx, cam, env.fly.p, env.fly.yaw, env.fly.pitch, env.fly.thrust, env.holding, t);
  R.circle(ctx, cam, aim, 0.3, null,
    env.holding ? 'rgba(52,211,153,0.8)' : 'rgba(56,189,248,0.55)', 1.5);

  drawChart();
}

function drawChart() {
  const c = $('chart');
  const g = c.getContext('2d');
  g.clearRect(0, 0, c.width, c.height);
  const tap = S.brain.brain && S.brain.brain.tap;
  if (!tap) return;

  // mean |activation| per m1 node, folded into 60 buckets
  const B = 60;
  const v = new Float32Array(B);
  for (let i = 0; i < tap.h1.length; i++) v[Math.floor((i / tap.h1.length) * B)] += Math.abs(tap.h1[i]);
  let mx = 1e-6;
  for (let i = 0; i < B; i++) if (v[i] > mx) mx = v[i];

  g.beginPath();
  for (let i = 0; i < B; i++) {
    const x = (i / (B - 1)) * c.width;
    const y = c.height - (v[i] / mx) * (c.height - 4) - 2;
    i ? g.lineTo(x, y) : g.moveTo(x, y);
  }
  g.strokeStyle = '#38bdf8';
  g.lineWidth = 1.5;
  g.stroke();

  // scoring history along the bottom edge
  g.fillStyle = 'rgba(52,211,153,0.85)';
  const bw = Math.max(1, c.width / 400);
  for (let i = 0; i < S.hist.length; i++) {
    if (S.hist[i]) g.fillRect((i / 400) * c.width, c.height - 2, bw, 2);
  }
}

// --- HUD ---------------------------------------------------------------------

function updateHUD() {
  $('sEp').textContent = S.ep;
  $('sHold').textContent = S.holding ? 'yes' : 'no';
  $('sShots').textContent = S.shots;
  $('sScore').textContent = `${S.scored}/${Math.max(1, S.ep)}` +
    ` (${(S.ep ? (S.scored / S.ep) * 100 : 0).toFixed(0)}%)`;
  $('sRet').textContent = S.env.reward.toFixed(2);
}

let toastTimer = 0;
function toast(s) {
  const el = $('toast');
  el.textContent = s;
  el.classList.add('show');
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => el.classList.remove('show'), 900);
}

// --- UI ----------------------------------------------------------------------

function setMode(m) {
  S.mode = m;
  for (const [id, key] of MODES) $(id).setAttribute('aria-pressed', String(key === m));
  $('keysBox').hidden = m !== 'fly';
  $('trainBox').hidden = m !== 'train';
  if (m === 'train' && !S.worker) startWorker();
}

function wireUI() {
  for (const [id, key] of MODES) $(id).onclick = () => setMode(key);
  $('bReset').onclick = doReset;
  $('bCam').onclick = () => {
    S.camMode = 1 - S.camMode;
    $('bCam').textContent = `camera: ${S.camMode ? 'sideline' : 'chase'}`;
  };
  $('trim').oninput = (e) => {
    S.trim = Number(e.target.value) / 100;
    $('lTrim').textContent = S.trim.toFixed(2);
  };
  $('bReport').onclick = downloadReport;
  $('bGo').onclick = () => {
    if (!S.worker) return;
    $('bGo').disabled = true;
    $('bStop').disabled = false;
    S.worker.postMessage({ type: 'train', iters: Number($('trIters').value), chunk: 5 });
  };
  $('bStop').onclick = () => {
    $('bStop').disabled = true;
    $('trainInfo').textContent = 'stopping after the current chunk...';
    if (S.worker) S.worker.postMessage({ type: 'stop' });
  };
}

function startWorker() {
  S.worker = new Worker(new URL('./trainer.js', import.meta.url), { type: 'module' });
  S.worker.onmessage = (e) => {
    const m = e.data;
    if (m.type === 'ready') {
      $('trainInfo').textContent =
        `${m.nParams} trainable scalars, pop ${m.pop}. No GPU: CEM is gradient-free ` +
        `and the MaleCNS wiring is identical in every candidate.`;
    } else if (m.type === 'progress') {
      $('tIter').textContent = `${m.runIter}/${m.max} (total ${m.iter})`;
      $('tMean').textContent = m.mean.toFixed(2);
      $('tSigma').textContent = m.sigma.toFixed(3);
      $('tSucc').textContent = `${(m.eliteSucc * 100).toFixed(0)}%`;
      // fly the current champion as it improves
      if (m.params.length === S.params.length) {
        S.params = Float64Array.from(m.params);
        $('bApply').disabled = false;
      }
    } else if (m.type === 'done') {
      $('bGo').disabled = false;
      $('bStop').disabled = true;
      toast(`${m.stopped ? 'TRAINING STOPPED' : 'TRAINING DONE'} - ${m.iters} iterations`);
      $('trainInfo').textContent =
        `${m.iters} iterations this run, ${m.total} total. ` +
        `The best-so-far weights are already flying the sim.`;
    } else if (m.type === 'error') {
      $('bGo').disabled = false;
      $('bStop').disabled = true;
      $('trainInfo').textContent = `worker error: ${m.message}`;
    }
  };
  S.worker.onerror = (e) => {
    $('bGo').disabled = false;
    $('bStop').disabled = true;
    $('trainInfo').textContent = `worker crashed: ${e.message || 'see console'}`;
  };
  $('trainInfo').textContent = 'compiling brain.json...';
  S.worker.postMessage({ type: 'init', kind: 'cns', json: S.raw, pop: 32, seed: 7 });
}

// --- provenance report -------------------------------------------------------

function downloadReport() {
  const b = S.brain.brain;
  const tap = b.tap;
  const meanAbs = (a) => Array.from(a).reduce((s, v) => s + Math.abs(v), 0) / (a.length || 1);

  const rep = {
    generated: new Date().toISOString(),
    provenance: {
      dataset: 'MaleCNS v1.0',
      paper: 'Berg et al., Cell 189(18):5504-5526, 2026',
      site: 'https://male-cns.janelia.org/',
      license: 'CC-BY 4.0',
      ...b.meta,
    },
    approximation: 'The 151.9M-edge connectome is pruned to a 3-layer ' +
      'senses -> m1 -> m2 -> motor-domain backbone. Every weight is a real ' +
      'MaleCNS synapse count; only gains and biases are trained. ' +
      'Nothing in a fly connectome encodes shooting a basketball.',
    pruning: {
      ...b.prune,
      m1: { count: b.k1, excitatory: Array.from(b.sign1).filter((s) => s > 0).length },
      m2: { count: b.k2, excitatory: Array.from(b.sign2).filter((s) => s > 0).length },
    },
    actuatorDrivers: b.acts.map((a) => ({
      name: a.name, motorDomains: a.domains, driverCellTypes: a.js.length,
    })),
    sensoryChannels: b.channels,
    classToChannel: b.rawClassToChannel || null,
    sampleCellTypes: { m1: b.m1Names.slice(0, 12), m2: b.m2Names.slice(0, 12) },
    trainedWeights: S.trained,
    session: {
      mode: S.mode, episodes: S.ep, scored: S.scored, shots: S.shots,
      successRate: S.ep ? S.scored / S.ep : 0,
    },
    liveActivation: tap ? { meanAbsM1: meanAbs(tap.h1), meanAbsM2: meanAbs(tap.h2) } : null,
  };

  const blob = new Blob([JSON.stringify(rep, null, 2)], { type: 'application/json' });
  const a = document.createElement('a');
  a.href = URL.createObjectURL(blob);
  a.download = 'fly-hoops-report.json';
  a.click();
  setTimeout(() => URL.revokeObjectURL(a.href), 4000);
}

boot();