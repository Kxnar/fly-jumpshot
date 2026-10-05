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
  kind: 'cns',                // cns = MaleCNS backbone, mlp = placeholder MLP control
  camMode: 0,                 // 0 chase, 1 sideline
  env: null,
  raw: null,                  // parsed brain.json, kept for the worker
  weights: {},                // kind -> parsed weights file, or null
  ctlNote: '',                // why the selected weights were (or were not) loaded
  brain: null,
  params: null,
  trained: null,
  act: new Float64Array(C.ACT),
  ep: 0, scored: 0, shots: 0, holding: false,
  spin: 0, flash: 0, trim: 0,
  hist: [],
  worker: null,
  workerKind: null,
};

// The MLP is a CONTROL, not the connectome: it is kept so the numbers can be
// compared, and the UI never lets the two be mistaken for each other.
const CONTROLLERS = {
  cns: {
    kind: 'cns', btn: 'cCns', file: './weights.json',
    title: 'MaleCNS connectome backbone',
    tag: 'MaleCNS v1.0',
    tail: 'connectome backbone. Nothing in a fly connectome encodes shooting.',
  },
  mlp: {
    kind: 'mlp', btn: 'cMlp', file: './weights-mlp-control.json',
    title: 'placeholder MLP control (NOT the connectome)',
    tag: 'placeholder MLP control',
    tail: 'that actually scores, but it is NOT a connectome.',
  },
};

const MODES = [['mBrain', 'brain'], ['mFly', 'fly'], ['mTrain', 'train']];
// Debug handle: lets the console (and automated checks) read live sim state.
window.__fly = S;

// Fetch JSON, or null when the file is not there. Never throws for a weights
// file: a missing run must degrade into a message, not a dead page.
async function fetchJSON(path) {
  try {
    const r = await fetch(path);
    if (!r.ok) return null;
    return await r.json();
  } catch {
    return null;
  }
}

// --- boot --------------------------------------------------------------------

async function boot() {
  resize();
  addEventListener('resize', resize);

  // brain.json is what the connectome arm needs; without it that arm is
  // disabled rather than the page dying. Both weights files are optional and
  // degrade into a HUD message.
  const [raw, cnsW, mlpW] = await Promise.all([
    fetch('./brain.json')
      .then((r) => {
        if (!r.ok) throw new Error(`brain.json: HTTP ${r.status}`);
        return r.json();
      })
      .catch((e) => e),
    fetchJSON('./weights.json'),
    fetchJSON('./weights-mlp-control.json'),
  ]);

  S.raw = raw instanceof Error ? null : raw;
  S.weights.cns = S.raw ? cnsW : null;
  S.weights.mlp = mlpW;
  S.env = makeEnv(makeRng(20260904));

  if (!S.raw) {
    $('banner').innerHTML =
      `<div><b>could not load brain.json</b><br><br>${raw.message}<br><br>` +
      `Build it first:<br><code>.venv/bin/python tools/build_brain.py</code><br><br>` +
      `then serve over HTTP (ES modules need a real origin):<br>` +
      `<code>node tools/serve.mjs</code><br><br>` +
      `The connectome arm is disabled until it exists; the MLP control still runs.</div>`;
    $('cCns').disabled = true;
    $('cCns').title = 'brain.json did not load, so the connectome backbone is unavailable';
  }

  if (S.raw) $('banner').classList.add('hide');
  wireUI();
  selectController(S.raw ? 'cns' : 'mlp');
  requestAnimationFrame(frame);
}

// --- controller selection ----------------------------------------------------

// Swap the brain, its parameter vector and its weights, then start a clean
// episode. No reload: the sim, the camera and the mode all keep running.
function selectController(kind) {
  const c = CONTROLLERS[kind];
  if (!c) return;
  if (kind === 'cns' && !S.raw) return;   // the connectome arm needs brain.json
  S.kind = kind;

  S.brain = makeBrain(kind, kind === 'cns' ? S.raw : null);
  if (S.brain.attachTap) S.brain.attachTap();
  S.params = S.brain.initParams(makeRng(1));

  const w = S.weights[kind];
  if (!w || !Array.isArray(w.params)) {
    S.trained = null;
    S.ctlNote = `no weights for this controller (${c.file} not loaded) - flying random initial gains.`;
  } else if (w.params.length !== S.brain.nParams) {
    S.trained = null;
    S.ctlNote = `weight mismatch: ${c.file} holds ${w.params.length} params, ` +
      `${c.title} expects ${S.brain.nParams}. Not loaded - flying random initial gains.`;
  } else {
    S.params = Float64Array.from(w.params);
    S.trained = w;
    const rate = w.successRate || 0;
    S.ctlNote = rate > 0
      ? `${c.file}: ${(rate * 100).toFixed(1)}% scoring on its training eval.`
      : `${c.file}: trained to ${(rate * 100).toFixed(1)}% scoring - this run failed to learn. ` +
        `Loaded, but the fly does not shoot.`;
  }

  // A worker belongs to one controller's parameter space; a switch invalidates it.
  if (S.worker) {
    S.worker.terminate();
    S.worker = null;
    S.workerKind = null;
    $('bGo').disabled = false;
    $('bStop').disabled = true;
    $('bApply').disabled = true;
    $('tIter').textContent = '0';
    $('tMean').textContent = '-';
    $('tSigma').textContent = '-';
    $('tSucc').textContent = '-';
  }

  doReset();
  paintController();
  if (S.mode === 'train') startWorker();
}

function paintController() {
  const c = CONTROLLERS[S.kind];
  for (const k of Object.keys(CONTROLLERS)) {
    $(CONTROLLERS[k].btn).setAttribute('aria-pressed', String(k === S.kind));
  }

  $('srcTag').textContent = c.tag;
  $('srcTail').textContent = c.tail;
  $('hudTitle').textContent = c.title;

  const rate = S.trained ? S.trained.successRate || 0 : null;
  $('hudSub').textContent = rate === null
    ? 'no usable weights - random initial gains'
    : `${(rate * 100).toFixed(1)}% scoring on its training eval` +
      (rate > 0 ? '' : ' - this run failed to learn');

  const trainedLine = S.trained
    ? `<br><span class="${S.trained.successRate ? 'ok' : 'bad'}">` +
      `${(S.trained.successRate * 100).toFixed(1)}% scoring` +
      `${S.trained.pickupRate != null ? `, ${(S.trained.pickupRate * 100).toFixed(0)}% pickup` : ''}</span>`
    : '';
  $('brainInfo').innerHTML = S.brain.summary().split(' | ').join('<br>') + trainedLine +
    (S.kind === 'mlp'
      ? '<br><span class="warn">CONTROL, not a connectome: this MLP has no neurons, ' +
        'no MaleCNS wiring and no provenance.</span>'
      : '');

  $('ctlInfo').innerHTML = `<b>${c.title}</b><br>` +
    `<span class="${S.trained ? (S.trained.successRate ? 'ok' : 'bad') : 'warn'}">${S.ctlNote}</span>`;

  $('lChart').textContent = S.kind === 'cns'
    ? 'm1 relay activity (mean |h|)'
    : 'no neuron tap: the MLP control has no neurons to tap';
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
  if (!tap) {
    g.fillStyle = 'rgba(148,163,184,0.9)';
    g.font = '10px ui-monospace, monospace';
    g.fillText('no neuron tap - the MLP control has no neurons', 6, c.height / 2);
    return;
  }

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
  for (const k of Object.keys(CONTROLLERS)) {
    $(CONTROLLERS[k].btn).onclick = () => {
      if (k === S.kind) return;
      selectController(k);
      toast(k === 'mlp' ? 'MLP CONTROL (not the connectome)' : 'MaleCNS connectome backbone');
    };
  }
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
      $('trainInfo').textContent = S.kind === 'mlp'
        ? `${m.nParams} trainable scalars on the placeholder MLP control (NOT the ` +
          `connectome), pop ${m.pop}. No GPU: CEM is gradient-free.`
        : `${m.nParams} trainable scalars, pop ${m.pop}. No GPU: CEM is gradient-free ` +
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
  const isCns = S.kind === 'cns';
  $('trainInfo').textContent = isCns ? 'compiling brain.json...' : 'building the MLP...';
  S.workerKind = S.kind;
  S.worker.postMessage({
    type: 'init', kind: S.kind,
    json: isCns ? S.raw : null,
    pop: isCns ? 32 : 48, seed: 7,
  });
}

// --- provenance report -------------------------------------------------------

function downloadReport() {
  const b = S.brain.brain;          // undefined for the MLP control: no neurons exist
  const tap = b && b.tap;
  const meanAbs = (a) => Array.from(a).reduce((s, v) => s + Math.abs(v), 0) / (a.length || 1);
  const c = CONTROLLERS[S.kind];

  const rep = {
    generated: new Date().toISOString(),
    controller: {
      kind: S.kind,
      name: S.brain.name,
      isConnectome: S.kind === 'cns',
      weightsFile: c.file,
      nParams: S.brain.nParams,
      weightStatus: S.ctlNote,
      note: S.kind === 'cns'
        ? 'MaleCNS v1.0 wiring, pruned to a visuomotor backbone.'
        : 'CONTROL, NOT A CONNECTOME: the placeholder MLP has no neurons, no '
          + 'MaleCNS wiring and no provenance. It exists so the connectome arm '
          + 'has something to be compared against.',
    },
    trainedWeights: S.trained,
    session: {
      controller: S.kind, mode: S.mode, episodes: S.ep, scored: S.scored,
      shots: S.shots, successRate: S.ep ? S.scored / S.ep : 0,
    },
  };

  // Connectome provenance only exists for the connectome arm.
  if (b) {
    rep.provenance = {
      dataset: 'MaleCNS v1.0',
      paper: 'Berg et al., Cell 189(18):5504-5526, 2026',
      site: 'https://male-cns.janelia.org/',
      license: 'CC-BY 4.0',
      ...b.meta,
    };
    rep.approximation = 'The 151.9M-edge connectome is pruned to a 3-layer ' +
      'senses -> m1 -> m2 -> motor-domain backbone. Every weight is a real ' +
      'MaleCNS synapse count; only gains and biases are trained. ' +
      'Nothing in a fly connectome encodes shooting a basketball.';
    rep.pruning = {
      ...b.prune,
      m1: { count: b.k1, excitatory: Array.from(b.sign1).filter((s) => s > 0).length },
      m2: { count: b.k2, excitatory: Array.from(b.sign2).filter((s) => s > 0).length },
    };
    rep.actuatorDrivers = b.acts.map((a) => ({
      name: a.name, motorDomains: a.domains, driverCellTypes: a.js.length,
    }));
    rep.sensoryChannels = b.channels;
    rep.classToChannel = b.rawClassToChannel || null;
    rep.sampleCellTypes = { m1: b.m1Names.slice(0, 12), m2: b.m2Names.slice(0, 12) };
    rep.liveActivation = tap ? { meanAbsM1: meanAbs(tap.h1), meanAbsM2: meanAbs(tap.h2) } : null;
  }

  const blob = new Blob([JSON.stringify(rep, null, 2)], { type: 'application/json' });
  const a = document.createElement('a');
  a.href = URL.createObjectURL(blob);
  a.download = 'fly-hoops-report.json';
  a.click();
  setTimeout(() => URL.revokeObjectURL(a.href), 4000);
}

boot();