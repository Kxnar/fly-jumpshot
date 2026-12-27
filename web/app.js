// ts fly ballin browser app.
//
// Three modes share one sim and one connectome brain:
//   watch brain  - the trained MaleCNS controller flies itself, on loop
//   fly it       - you drive it with the keyboard, same actuators
//   train here   - CEM in a worker, weights stream in live so you can watch
//                  the run improve while it happens

import * as C from '../src/config.js';
import { makeEnv, makeRng, observe, step, reset } from '../src/sim.js';
import { checkRule, weightsRule } from '../src/rule.js';
import { brainOptions, makeBrain } from '../src/factory.js';
import { buildWeightsPayload, buildWorkerAppliedPayload } from './provenance.js';
import * as R from './render.js';

const $ = (id) => document.getElementById(id);
const canvas = $('view');
const ctx = canvas.getContext('2d');

const CAM_NAMES = ['chase', 'sideline', 'broadcast'];
const SCORE_HOLD_STEPS = 15;  // 0.75 s at 20 Hz so a swish is clearly visible

const qs = new URLSearchParams(location.search);
const QS_MANUAL = qs.get('manual') === '1' || qs.get('manual') === 'true';
const QS_CONTROLLER = qs.get('controller');
const defaultDemo = !QS_CONTROLLER && !qs.has('weights') && (!qs.has('rule') || qs.get('rule') === 'hoop-v2');
const QS_CAM = qs.get('cam') ?? (defaultDemo ? 'broadcast' : null);
const QS_SEED = qs.has('seed') && Number.isFinite(Number(qs.get('seed'))) ? Number(qs.get('seed')) : (defaultDemo ? 4343 : 20260904);
const QS_RULE = qs.get('rule') ?? undefined;
const QS_WEIGHTS = qs.get('weights');

const S = {
  ready: false,
  manual: QS_MANUAL,
  mode: 'brain',              // brain | fly | train
  kind: 'cns',                // cns | mlp | optional cns-shuffled | mlp-matched
  camMode: 0,                 // 0 chase, 1 sideline, 2 broadcast
  env: null,
  raw: null,                  // parsed brain.json, kept for the worker
  weights: {},                // kind -> parsed weights file, or null
  supportedKinds: new Set(['cns', 'mlp']),
  ctlNote: '',                // why the selected weights were (or were not) loaded
  brain: null,
  params: null,
  trained: null,
  act: new Float64Array(C.ACT),
  ep: 0, scored: 0, shots: 0, holding: false,
  spin: 0, flash: 0, swish: 0, trim: 0,
  holdFrames: 0,
  trail: [],
  lastShotMiss: null,
  lastShotDist: null,
  hist: [],
  worker: null,
  workerKind: null,
  workerReady: false,
  lastWorkerResult: null,
};

// The MLP is a CONTROL, not the connectome: it is kept so the numbers can be
// compared, and the UI never lets the two be mistaken for each other.
const CONTROLLERS = {
  cns: {
    kind: 'cns', btn: 'cCns', file: './weights.json', needsBrain: true, isConnectome: true,
    title: 'MaleCNS connectome backbone',
    tag: 'MaleCNS v1.0',
    tail: 'connectome backbone. Nothing in a fly connectome encodes shooting.',
  },
  mlp: {
    kind: 'mlp', btn: 'cMlp', file: './weights-mlp-control.json', needsBrain: false, isConnectome: false,
    title: 'placeholder MLP control (NOT the connectome)',
    tag: 'placeholder MLP control',
    tail: 'that actually scores, but it is NOT a connectome.',
  },
  'cns-shuffled': {
    kind: 'cns-shuffled', btn: 'cCnsShuffled', file: './weights-shuffled.json', needsBrain: true, isConnectome: false,
    title: 'shuffled MaleCNS wiring control',
    tag: 'shuffled MaleCNS control',
    tail: 'same degree & parameter count, randomised wiring (control).',
  },
  'mlp-matched': {
    kind: 'mlp-matched', btn: 'cMlpMatched', file: './weights-mlp-matched-lr001.json', needsBrain: true, isConnectome: false,
    title: 'Parameter-matched MLP',
    tag: 'matched MLP control',
    tail: 'a dense network with 2,245 trainable parameters.',
  },
};

const MODES = [['mBrain', 'brain'], ['mFly', 'fly'], ['mTrain', 'train']];
// Debug & deterministic capture handle: lets console, capture scripts, and E2E
// tests inspect live state and drive frame-accurate renders.
window.__fly = S;

// Fetch JSON, or null when the file is not there. Never throws for a weights
// file: a missing run must degrade into a message, not a dead page.
async function fetchJSON(path) {
  try {
    const r = await fetch(path);
    if (!r.ok) return null;
    const bytes = new Uint8Array(await r.arrayBuffer());
    if (bytes[0] === 0x1f && bytes[1] === 0x8b) {
      const stream = new Blob([bytes]).stream().pipeThrough(new DecompressionStream('gzip'));
      return await new Response(stream).json();
    }
    return JSON.parse(new TextDecoder().decode(bytes));
  } catch {
    return null;
  }
}

function parseCamParam(v) {
  if (v === null || v === undefined || v === '') return 0;
  const idx = CAM_NAMES.indexOf(String(v).toLowerCase());
  if (idx >= 0) return idx;
  const n = Number(v);
  if (Number.isInteger(n) && n >= 0 && n < CAM_NAMES.length) return n;
  return 0;
}

function setCam(mode) {
  const idx = typeof mode === 'number'
    ? ((mode % CAM_NAMES.length) + CAM_NAMES.length) % CAM_NAMES.length
    : parseCamParam(mode);
  S.camMode = idx;
  $('bCam').textContent = `camera: ${CAM_NAMES[S.camMode]}`;
}

function probeOptionalControllers() {
  for (const kind of ['cns-shuffled', 'mlp-matched']) {
    const c = CONTROLLERS[kind];
    const btn = $(c.btn);
    if (!btn) continue;
    if (c.needsBrain && !S.raw) {
      btn.hidden = true;
      continue;
    }
    try {
      makeBrain(kind, c.needsBrain ? S.raw : null);
      S.supportedKinds.add(kind);
      btn.hidden = false;
    } catch {
      btn.hidden = true;
    }
  }
}

// --- boot --------------------------------------------------------------------

async function boot() {
  resize();
  addEventListener('resize', resize);
  setCam(QS_CAM);

  // brain.json is what the connectome arm needs; without it that arm is
  // disabled rather than the page dying. Weights files are optional and
  // degrade into a HUD message.
  const defaultRule = QS_RULE ?? (defaultDemo ? 'hoop-v2' : !QS_CONTROLLER || QS_CONTROLLER === 'cns' ? 'hoop' : 'legacy');
  if (defaultRule === 'hoop-v2') {
    for (const kind of ['mlp-matched', 'cns', 'cns-shuffled']) {
      CONTROLLERS[kind].file = `./results/confirmation/C-41-${kind}.json.gz`;
    }
  }
  if (defaultRule === 'hoop') CONTROLLERS.cns.file = './weights-hoop-pilot.json';
  const [raw, cnsW, mlpW] = await Promise.all([
    fetch('./brain.json')
      .then((r) => {
        if (!r.ok) throw new Error(`brain.json: HTTP ${r.status}`);
        return r.json();
      })
      .catch((e) => e),
    fetchJSON(CONTROLLERS.cns.file),
    fetchJSON('./weights-mlp-control.json'),
  ]);

  S.raw = raw instanceof Error ? null : raw;
  S.weights.cns = S.raw ? cnsW : null;
  S.weights.mlp = mlpW;

  probeOptionalControllers();

  // Fetch weights for any optional controllers supported by src/factory.js.
  const optKinds = ['cns-shuffled', 'mlp-matched'].filter((k) => S.supportedKinds.has(k));
  if (optKinds.length) {
    const optWeights = await Promise.all(optKinds.map((k) => fetchJSON(CONTROLLERS[k].file)));
    for (let i = 0; i < optKinds.length; i++) S.weights[optKinds[i]] = optWeights[i];
  }

  let initialKind = S.raw ? (defaultDemo ? 'mlp-matched' : 'cns') : 'mlp';
  if (QS_CONTROLLER && S.supportedKinds.has(QS_CONTROLLER)) {
    if (!CONTROLLERS[QS_CONTROLLER].needsBrain || S.raw) initialKind = QS_CONTROLLER;
  }

  if (QS_WEIGHTS) {
    const customW = await fetchJSON(QS_WEIGHTS);
    if (!customW) throw new Error('Could not load requested weights');
    S.weights[initialKind] = customW;
    CONTROLLERS[initialKind].file = QS_WEIGHTS;
  }

  const rule = QS_WEIGHTS ? weightsRule(S.weights[initialKind], QS_RULE) : checkRule(defaultRule);
  S.env = makeEnv(makeRng(QS_SEED), rule);
  for (const key of ['hoop', 'hoop-v2', 'legacy']) {
    const btn = $(key + 'Rule');
    btn.setAttribute('aria-pressed', String(rule === key));
    btn.onclick = () => {
      const url = new URL(location.href);
      url.searchParams.set('rule', key);
      const kind = key === rule ? S.kind : key === 'hoop-v2' ? 'mlp-matched' : 'cns';
      url.searchParams.set('controller', kind);
      if (key !== rule) url.searchParams.delete('weights');
      location.href = url.href;
    };
  }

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
  exposeHelpers();
  selectController(initialKind);
  S.ready = true;
  draw(0);
  if (!S.manual) requestAnimationFrame(frame);
}

// --- controller selection ----------------------------------------------------

// Swap the brain, its parameter vector and its weights, then start a clean
// episode. No reload: the sim, the camera and the mode all keep running.
function selectController(kind) {
  const c = CONTROLLERS[kind];
  if (!c || !S.supportedKinds.has(kind)) return false;
  if (c.needsBrain && !S.raw) return false;
  S.kind = kind;
  S.liveProvenance = null;

  const candidate = S.weights[kind];
  const w = candidate && weightsRule(candidate) === S.env.rule ? candidate : null;
  if (w && w.kind !== kind) throw new Error(`Expected ${kind} weights, received ${w.kind}`);
  S.brain = makeBrain(kind, c.needsBrain ? S.raw : null, brainOptions(w ?? {}));
  if (S.brain.attachTap) S.brain.attachTap();
  S.params = S.brain.initParams(makeRng(1));

  if (!w || !Array.isArray(w.params)) {
    S.trained = null;
    S.ctlNote = candidate ? `Weights use ${weightsRule(candidate)}. Flying random initial gains under ${S.env.rule}.`
      : 'No weights available. Flying random initial gains.';
  } else if (w.params.length !== S.brain.nParams) {
    S.trained = null;
    S.ctlNote = `weight mismatch: ${c.file} holds ${w.params.length} params, ` +
      `${c.title} expects ${S.brain.nParams}. Not loaded - flying random initial gains.`;
  } else {
    S.params = Float64Array.from(w.params);
    S.trained = w;
    S.ctlNote = weightSummary(w);
  }

  // A worker belongs to one controller's parameter space; a switch invalidates it.
  if (S.worker) {
    S.worker.terminate();
    S.worker = null;
    S.workerKind = null;
    S.workerReady = false;
    S.lastWorkerResult = null;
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
  return true;
}

function weightSummary(w) {
  if (w.rule === 'hoop-v2' && w.opt === 'ppo') {
    return `${w.solverStart ? 'Solver-supervised start + PPO' : 'PPO'} · training seed ${w.seed}`;
  }
  if (w.rule === 'hoop' && w.kind === 'cns' && w.seed === 1 && w.validation) {
    return `Validation pilot · ${w.validation.makes}/${w.validation.episodes} makes`;
  }
  if (w.heldOut || w.successRate != null) return `${(100 * (w.heldOut?.scored ?? w.successRate)).toFixed(1)}% on evaluation starts`;
  if (w.validation) {
    const v = w.validation;
    return `${v.makes ?? Math.round(v.scored * v.episodes)}/${v.episodes} validation makes`;
  }
  return 'Unevaluated weights';
}

function paintController() {
  const c = CONTROLLERS[S.kind];
  for (const k of Object.keys(CONTROLLERS)) {
    const btn = $(CONTROLLERS[k].btn);
    if (btn) btn.setAttribute('aria-pressed', String(k === S.kind));
  }

  $('srcTag').textContent = c.tag;
  $('srcTail').textContent = c.tail;
  $('hudTitle').textContent = c.title;

  $('hudRule').textContent = S.env.rule !== 'legacy'
    ? `${S.env.rule === 'hoop-v2' ? 'Hoop v2' : 'Hoop'} · downward crossing · centre offset < ${(C.HOOP.r - C.BALL_R).toFixed(2)} m`
    : `Legacy · vertical target · end-of-step offset < ${(C.HOOP.r + 0.3 * C.BALL_R).toFixed(3)} m`;
  $('hudSub').textContent = S.ctlNote;

  $('brainInfo').innerHTML = S.brain.summary().split(' | ').join('<br>') +
    (!c.isConnectome
      ? `<br><span class="warn">CONTROL, not a connectome: ${
        S.kind === 'cns-shuffled'
          ? 'degree-shuffled wiring control.'
          : 'this MLP has no neurons, no MaleCNS wiring and no provenance.'
      }</span>`
      : '');

  $('ctlInfo').textContent = S.ctlNote;

  $('lChart').textContent = S.brain.brain
    ? 'm1 relay activity (mean |h|)'
    : 'no neuron tap: this MLP control has no neurons to tap';
}

// --- loop --------------------------------------------------------------------

let acc = 0;
let last = performance.now();

function frame(now) {
  if (S.manual) return;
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
  let over = false;

  // Freeze the actual scoring frame. Never invent a post-score trajectory.
  if (S.holdFrames > 0) {
    S.holdFrames--;
    S.flash = Math.max(0, S.flash - 1 / SCORE_HOLD_STEPS);
    S.swish = Math.max(0, S.swish - 1 / SCORE_HOLD_STEPS);
    if (S.holdFrames === 0) {
      reset(env, S.env.rng);
      S.trail.length = 0;
      S.holding = false;
      S.flash = 0;
      S.swish = 0;
    }
    updateHUD();
    return { over: false, swishing: true };
  }

  if (env.k >= C.EPISODE_STEPS) S.act.fill(0);
  else if (S.mode === 'fly') readKeys();
  else {
    S.brain.forward(S.params, observe(env), S.act);
    if (S.trim) S.act[2] = Math.min(1, Math.max(0, S.act[2] + S.trim));
  }

  const prevShots = env.shots;
  const prevHolding = env.holding;
  const preFlyX = env.fly.p[0], preFlyY = env.fly.p[1], preFlyZ = env.fly.p[2];
  S.spin += S.act[2] * 0.6;
  S.flash = Math.max(0, S.flash - 0.06);
  S.swish = Math.max(0, S.swish - 0.06);

  over = step(env, S.act);
  S.holding = env.holding;

  // Clear trail on grab; record ball arc while in flight after release.
  if (env.holding && !prevHolding) {
    S.trail.length = 0;
  } else if (env.shots > prevShots) {
    S.lastShotDist = env.release.rimDist;
    S.lastShotMiss = null;
    S.trail.length = 0;
    S.trail.push([env.ball.p[0], env.ball.p[1], env.ball.p[2]]);
  } else if (!env.holding && env.shots > 0) {
    S.trail.push([env.ball.p[0], env.ball.p[1], env.ball.p[2]]);
    if (S.trail.length > 64) S.trail.shift();
  }

  if (env.crossing) {
    S.lastShotMiss = env.crossing.offset;
    if (env.scored) S.trail[S.trail.length - 1] = env.crossing.point;
  } else if (env.rule === 'legacy' && !env.holding && env.ballPrevZ > C.HOOP.z && env.ball.p[2] <= C.HOOP.z) {
    S.lastShotMiss = Math.hypot(env.ball.p[0] - C.HOOP.x, env.ball.p[1] - C.HOOP.y);
  }
  if (env.scored) {
    S.flash = 1.0;
    S.swish = 1.0;
    toast('SCORE');
    S.ep++;
    S.scored++;
    S.shots += env.shots;
    S.hist.push(1);
    if (S.hist.length > 400) S.hist.shift();
    S.holdFrames = SCORE_HOLD_STEPS;
  } else if (over) {
    S.ep++;
    S.shots += env.shots;
    S.hist.push(0);
    if (S.hist.length > 400) S.hist.shift();
    reset(env, S.env.rng);
    S.trail.length = 0;
    S.holding = false;
  }
  updateHUD();
  return { over, swishing: S.holdFrames > 0 };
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
  const thrust = 0.42 + (held.has('shift') ? 0.25 : 0) - (held.has('control') ? 0.2 : 0);
  a[0] = pitch * 0.6;
  a[1] = -yaw * 0.6;
  a[2] = Math.min(1, Math.max(0, thrust));
  a[3] = held.has('grab') ? 1 : -1;                       // >0 close, <0 release
  a[4] = held.has('e') ? 1 : held.has('q') ? 0.05 : 0.35; // leg push power
}

function doReset() {
  reset(S.env, S.env.rng);
  S.ep = 0; S.scored = 0; S.shots = 0; S.holding = false;
  S.holdFrames = 0; S.flash = 0; S.swish = 0;
  S.trail.length = 0;
  S.lastShotMiss = null;
  S.lastShotDist = null;
  S.hist.length = 0;
  updateHUD();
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
  if (!w || !h) return;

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
  else if (S.camMode === 1) R.sideline(cam, focus, w, h);
  else R.broadcast(cam, focus, w, h);

  R.drawGround(ctx, cam, C);
  if (env.rule !== 'legacy') R.drawHoop(ctx, cam, C, S.flash > 0, S.swish);
  else R.drawLegacyTarget(ctx, cam, C, S.flash > 0);
  R.drawBallTrail(ctx, cam, S.trail, S.swish);
  R.drawBall(ctx, cam, env.scored && env.crossing ? env.crossing.point : env.ball.p, S.spin);
  R.drawFly(ctx, cam, env.fly.p, env.fly.yaw, env.fly.pitch, env.fly.thrust, env.holding, t);
  if (S.holdFrames === 0) {
    R.circle(ctx, cam, aim, 0.3, null,
      env.holding ? 'rgba(52,211,153,0.8)' : 'rgba(56,189,248,0.55)', 1.5);
  }

  drawChart();
}

function drawChart() {
  const c = $('chart');
  const g = c.getContext('2d');
  g.clearRect(0, 0, c.width, c.height);
  const tap = S.brain && S.brain.brain && S.brain.brain.tap;
  if (!tap) {
    g.fillStyle = 'rgba(148,163,184,0.9)';
    g.font = '10px ui-monospace, monospace';
    g.fillText('no neuron tap - this MLP control has no neurons', 6, c.height / 2);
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
  const env = S.env;
  const h = C.HOOP;
  const flyRimDist = Math.hypot(env.fly.p[0] - h.x, env.fly.p[1] - h.y, env.fly.p[2] - h.z);

  $('sEp').textContent = S.ep;
  $('sHold').textContent = S.holding ? 'yes' : 'no';
  $('sPickup').textContent = env.pickup ? 'yes' : 'no';
  $('sDist').textContent = `${flyRimDist.toFixed(1)} m`;
  $('sShots').textContent = S.shots;
  if (S.lastShotMiss === null) {
    $('sMiss').textContent = '-';
    $('sMiss').className = '';
  } else {
    const dStr = S.lastShotDist != null ? ` @ ${S.lastShotDist.toFixed(1)}m` : '';
    $('sMiss').textContent = `${S.lastShotMiss.toFixed(2)} m${dStr}`;
    const limit = env.rule !== 'legacy' ? h.r - C.BALL_R : h.r + C.BALL_R * 0.3;
    $('sMiss').className = S.lastShotMiss < limit ? 'ok' : S.lastShotMiss < 3.0 ? 'warn' : 'bad';
  }
  $('sScore').textContent = `${S.scored}/${Math.max(1, S.ep)}` +
    ` (${(S.ep ? (S.scored / S.ep) * 100 : 0).toFixed(0)}%)`;
  $('sRet').textContent = env.reward.toFixed(2);
}

let toastTimer = 0;
function toast(s) {
  const el = $('toast');
  el.textContent = s;
  el.classList.add('show');
  clearTimeout(toastTimer);
  if (!S.manual) {
    toastTimer = setTimeout(() => el.classList.remove('show'), 900);
  }
}

function clearToast() {
  clearTimeout(toastTimer);
  $('toast').classList.remove('show');
}

// --- UI ----------------------------------------------------------------------

function setMode(m) {
  S.mode = m;
  for (const [id, key] of MODES) $(id).setAttribute('aria-pressed', String(key === m));
  $('keysBox').hidden = m !== 'fly';
  $('trainBox').hidden = m !== 'train';
  if (m === 'train' && !S.worker) startWorker();
}

function applyWorkerResult() {
  const res = S.lastWorkerResult;
  if (!res || res.kind !== S.kind || !Array.isArray(res.params) || res.params.length !== S.brain.nParams) {
    return false;
  }
  const snap = buildWorkerAppliedPayload({
    kind: S.kind,
    brain: S.brain,
    params: res.params,
    workerResult: res,
    rule: S.env.rule,
    dropM2: S.trained?.dropM2 ?? null,
  });
  S.params = Float64Array.from(snap.params);
  S.weights[S.kind] = snap;
  S.trained = snap;
  S.liveProvenance = null;
  S.ctlNote = `In-browser CEM, ${snap.iters} iterations. Unevaluated weights.`;
  paintController();
  updateHUD();
  toast('APPLIED TRAINED WEIGHTS');
  return true;
}

function wireUI() {
  for (const [id, key] of MODES) $(id).onclick = () => setMode(key);
  for (const k of Object.keys(CONTROLLERS)) {
    const btn = $(CONTROLLERS[k].btn);
    if (!btn) continue;
    btn.onclick = () => {
      if (k === S.kind) return;
      if (!selectController(k)) return;
      toast(CONTROLLERS[k].title);
    };
  }
  $('bReset').onclick = () => { clearToast(); doReset(); if (S.manual) draw(0); };
  $('bCam').onclick = () => {
    setCam(S.camMode + 1);
    if (S.manual) draw(S.env ? S.env.t : 0);
  };
  $('trim').oninput = (e) => {
    S.trim = Number(e.target.value) / 100;
    $('lTrim').textContent = S.trim.toFixed(2);
  };
  $('trIters').oninput = (e) => {
    $('lIters').textContent = e.target.value;
  };
  $('bReport').onclick = downloadReport;
  $('bDownloadWeights').onclick = downloadWeights;
  $('bApply').onclick = applyWorkerResult;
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
  S.workerReady = false;
  S.worker = new Worker(new URL('./trainer.js', import.meta.url), { type: 'module' });
  S.worker.onmessage = (e) => {
    const m = e.data;
    if (m.type === 'ready') {
      S.workerReady = true;
      $('trainInfo').textContent = !CONTROLLERS[S.kind].isConnectome
        ? `${m.nParams} trainable scalars on ${CONTROLLERS[S.kind].title}, pop ${m.pop}. No GPU: CEM is gradient-free.`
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
        S.trained = null;
        S.lastWorkerResult = {
          kind: S.kind,
          params: m.params,
          iter: m.iter,
          seed: 7,
          mean: m.mean,
          sigma: m.sigma,
          eliteSucc: m.eliteSucc,
        };
        S.liveProvenance = {
          source: 'in-browser-cem',
          opt: 'cem',
          seed: 7,
          iters: m.iter,
          eliteSuccessRate: m.eliteSucc,
        };
        S.trained = buildWeightsJSON({ source: 'in-browser-cem', seed: 7, iters: S.lastWorkerResult.iter, eliteSuccessRate: m.eliteSucc });
        S.ctlNote = weightSummary(S.trained);
        paintController();
        $('bApply').disabled = false;
      }
    } else if (m.type === 'done') {
      $('bGo').disabled = false;
      $('bStop').disabled = true;
      if (Array.isArray(m.params) && m.params.length === S.params.length) {
        S.params = Float64Array.from(m.params);
        S.trained = null;
        S.lastWorkerResult = {
          kind: S.kind,
          params: m.params,
          iter: m.total,
          seed: 7,
          mean: S.lastWorkerResult ? S.lastWorkerResult.mean : 0,
          sigma: S.lastWorkerResult ? S.lastWorkerResult.sigma : 0,
          eliteSucc: S.lastWorkerResult ? S.lastWorkerResult.eliteSucc : 0,
        };
        S.liveProvenance = {
          source: 'in-browser-cem',
          opt: 'cem',
          seed: 7,
          iters: m.total,
          eliteSuccessRate: S.lastWorkerResult.eliteSucc,
        };
        S.trained = buildWeightsJSON({ source: 'in-browser-cem', seed: 7, iters: S.lastWorkerResult.iter, eliteSuccessRate: S.lastWorkerResult.eliteSucc });
        S.ctlNote = weightSummary(S.trained);
        paintController();
        $('bApply').disabled = false;
      }
      toast(`${m.stopped ? 'TRAINING STOPPED' : 'TRAINING DONE'} - ${m.iters} iterations`);
      $('trainInfo').textContent =
        `${m.iters} iterations this run, ${m.total} total. ` +
        `Click "use result" to snapshot these weights or "save weights" to export JSON.`;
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
  const needsBrain = CONTROLLERS[S.kind].needsBrain;
  $('trainInfo').textContent = needsBrain ? 'compiling brain.json...' : 'building the MLP...';
  S.workerKind = S.kind;
  S.worker.postMessage({
    type: 'init', kind: S.kind, rule: S.env.rule, options: brainOptions(S.trained ?? {}),
    json: needsBrain ? S.raw : null,
    pop: needsBrain ? 32 : 48, seed: 7,
  });
}

// --- weights export & provenance report --------------------------------------

function buildWeightsJSON(overrides = {}) {
  return buildWeightsPayload({
    kind: S.kind,
    brain: S.brain,
    params: overrides.params ?? S.params,
    trained: S.trained,
    rule: S.env.rule,
    liveProvenance: overrides.source ? {
      source: overrides.source,
      opt: overrides.opt ?? 'cem',
      seed: overrides.seed ?? 7,
      iters: overrides.iters ?? 0,
      eliteSuccessRate: overrides.eliteSuccessRate ?? null,
    } : S.liveProvenance,
    dropM2: S.trained?.dropM2 ?? null,
  });
}

function downloadJSON(obj, filename) {
  const blob = new Blob([JSON.stringify(obj, null, 2)], { type: 'application/json' });
  const a = document.createElement('a');
  a.href = URL.createObjectURL(blob);
  a.download = filename;
  a.click();
  setTimeout(() => URL.revokeObjectURL(a.href), 4000);
}

function downloadWeights() {
  const filename = `weights-${S.kind}-${S.env.rule}.json`;
  downloadJSON(buildWeightsJSON(), filename);
  toast(`SAVED ${filename}`);
}

function buildReport() {
  const b = S.brain.brain;          // undefined for MLP controls: no neurons exist
  const tap = b && b.tap;
  const meanAbs = (a) => Array.from(a).reduce((s, v) => s + Math.abs(v), 0) / (a.length || 1);
  const c = CONTROLLERS[S.kind];

  const rep = {
    rule: S.env.rule,
    generated: new Date().toISOString(),
    project: 'ts fly ballin',
    controller: {
      kind: S.kind,
      name: S.brain.name,
      isConnectome: c.isConnectome,
      weightsFile: c.file,
      nParams: S.brain.nParams,
      weightStatus: S.ctlNote,
      note: c.isConnectome
        ? 'MaleCNS v1.0 wiring, pruned to a visuomotor backbone.'
        : 'CONTROL, NOT A CONNECTOME: this control has no authentic MaleCNS wiring '
          + 'provenance. It exists so the connectome arm has something to be compared against.',
    },
    trainedWeights: S.trained,
    session: {
      controller: S.kind, mode: S.mode, episodes: S.ep, scored: S.scored,
      shots: S.shots, successRate: S.ep ? S.scored / S.ep : 0,
    },
  };

  // Connectome provenance only exists when a MaleCNS brain graph is attached.
  if (b) {
    rep.provenance = {
      dataset: 'MaleCNS v1.0',
      paper: 'Berg et al., Cell 189(18), 5504-5526, 2026',
      site: 'https://male-cns.janelia.org/',
      license: 'CC-BY 4.0',
      ...b.meta,
    };
    rep.approximation = 'The 151.9M-edge connectome is pruned to a 3-layer ' +
      'senses -> m1 -> m2 -> motor-domain backbone. The hidden m1->m2 wiring is ' +
      'fixed MaleCNS synapse data; sensory/neuron gains, biases, and motor readout ' +
      'weights are trained. Nothing in a fly connectome encodes shooting a basketball.';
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

  return rep;
}

function downloadReport() {
  downloadJSON(buildReport(), 'fly-hoops-report.json');
}

// --- deterministic capture / test hooks --------------------------------------

function exposeHelpers() {
  S.stepOnce = () => {
    const info = tick();
    const env = S.env;
    return {
      ep: S.ep,
      k: env.k, rule: env.rule, crossing: env.crossing,
      t: env.t,
      holding: env.holding,
      pickup: env.pickup,
      shots: env.shots,
      scored: env.scored,
      swishing: info.swishing,
      holdFrames: S.holdFrames,
      over: info.over,
      trailLen: S.trail.length,
      fly: Array.from(env.fly.p),
      ball: Array.from(env.ball.p),
    };
  };
  S.renderNow = (t) => {
    resize();
    draw(typeof t === 'number' ? t : (S.env ? S.env.t : 0));
  };
  S.resetSeed = (seed) => {
    clearToast();
    S.env = makeEnv(makeRng(seed), S.env.rule);
    doReset();
    draw(0);
  };
  S.setCam = (mode) => {
    setCam(mode);
    draw(S.env ? S.env.t : 0);
  };
  S.selectController = selectController;
  S.buildReport = buildReport;
  S.buildWeightsJSON = buildWeightsJSON;
  S.applyWorkerResult = applyWorkerResult;
  S.clearToast = clearToast;
}

boot().catch(error => {
  $('banner').classList.remove('hide');
  $('banner').textContent = error.message;
});
