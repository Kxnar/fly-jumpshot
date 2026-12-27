// The connectome-constrained controller.
//
// Architecture, bottom up, is MaleCNS v1.0 pruned to the visuomotor backbone
// (see tools/build_brain.py):
//
//   senses -> m1 (sensory-fed interneurons) -> m2 (descending/efferent types)
//          -> motor domains (vnc_motor subclass)
//
// The hidden-layer wiring is real MaleCNS synapse data and is never trained.
// Three constraints carry the biology forward into the read-out:
//
//   * every neuron has a fixed polarity, from its cell type's predicted
//     transmitter (GABA/glutamate), so inhibitory cells invert. Trained gains
//     are strictly positive, so training cannot flip a cell's effective sign;
//   * an actuator may only be driven by m2 types that innervate that actuator's
//     muscle domain in the real connectome -- the wm population is split into
//     three disjoint blocks so pitch, yaw and thrust can differ;
//   * the read-out weights start at the MaleCNS synapse weights and are
//     learned from there.
//
// What is NOT in the connectome: this task. No pruning of MaleCNS contains a
// "shoot" circuit, so the gains and read-out are what CEM searches for.
//
// What is NOT in brain.json either: which of a modality's observables each
// receiving cell prefers. brain.json only says how strongly a modality reaches
// each m1 type. ENCODERS below fills that gap with fixed, untrained tuning.
//
// This module does no I/O. tools/*.mjs read brain.json with fs; the browser
// fetches it. Both then call compileBrain().

import * as C from './config.js';
import { makeRng } from './sim.js';

// m1 -> m2 is 256 x 512 dense, but each m1 node keeps only its strongest
// EDGE_K targets. A stated approximation, and a ~20x forward-pass speedup on
// top of the pruning already done in build_brain.py.
export const EDGE_K = 32;

// How a modality's observables are spread over the m1 types that receive it.
// Every encoder obeys the same support rule: observable j can reach m1 node i
// only through a modality m that j is routed to and that has
// W_sens_m1[i, m] > 0, and the weight's magnitude is at most that entry.
//
//   shared     every observable of a modality gets the same column. This is the
//              old behaviour, kept as an ablation: Ws has rank 8 of 26, so the
//              brain sees dx + dy + dz + ..., never dx.
//   partition  the modality's targets, ranked by weight, are dealt out to its
//              observables in turn. Successive rounds alternate ON and OFF
//              cells. One observable per (cell, modality).
//   tuned      each target has graded tuning over all of the modality's
//              observables, following a cosine basis across the ranked targets.
//
// The tuning is a modelling assumption, not MaleCNS data. None of it is trained.
export const ENCODERS = ['shared', 'partition', 'tuned'];
export const DEFAULT_ENCODER = 'tuned';

// Which m1 types an observable may reach at all.
//
//   modality      only those receiving one of its modalities in MaleCNS. The
//                 connectome constraint, and the default.
//   all-sensory   DIAGNOSTIC, NOT THE CONNECTOME: any m1 type receiving any
//                 sensory input, weighted by its total sensory input. It answers
//                 "is the input anatomy what limits this brain?" and nothing
//                 trained with it may be reported as a connectome result.
export const INPUT_MODES = ['modality', 'all-sensory'];

function tuning(encoder, r, n, q, nq) {
  if (encoder === 'shared') return 1;
  if (encoder === 'partition') return r % nq !== q ? 0 : (Math.floor(r / nq) % 2 ? -1 : 1);
  return Math.cos(Math.PI * (r + 0.5) * (q + 1) / n);
}

// Which MaleCNS sensory modality each simulator observable arrives on. A real
// fly reads the same physical quantity through several organs -- haltere and
// wing hinge both report airspeed -- so an observable may fan out to more than
// one modality. This is the one stage of the input path not taken from the
// dataset: the simulator exposes 26 numbers, not a retina.
//
// The routing decides which MaleCNS weight column each observable inherits.
const ROUTING = {
  visual: [0, 1, 2, 3, 8, 9, 10, 14, 15, 23, 24, 25],
  olfactory: [11, 12, 13],
  chemosensory: [8, 9, 10],
  gustatory: [20, 21, 22],
  thermosensory: [7],
  hygrosensory: [7],
  mechanosensory: [4, 5, 6],
  mechanosensory_tactile: [20, 21, 22],
  mechanosensory_proprioceptive: [4, 5, 6, 16, 17, 18, 19],
  mechanosensory_tbc: [4, 5, 6, 7],
  unknown_sensory: [3, 7, 19, 20, 21, 22],
};

// The sim has 5 actuators; MaleCNS has muscle domains. Wing muscles give three,
// legs give two. Output order matches C.ACT: pitch, yaw, thrust, grab, push.
const ACTUATORS = [
  { name: 'pitch',  domains: ['wm'], block: 0 },
  { name: 'yaw',    domains: ['wm'], block: 1 },
  { name: 'thrust', domains: ['wm'], block: 2 },
  { name: 'grab',   domains: ['fl'], block: null },
  { name: 'push',   domains: ['hl', 'ml'], block: null },
];

// Padé tanh, max abs error ~1e-4 on [-3, 3], saturating outside. The hidden
// layers run 768 of these per control step, so this is the hot path.
function ftanh(x) {
  if (x < -3) return -1;
  if (x > 3) return 1;
  const x2 = x * x;
  return x * (27 + x2) / (27 + 9 * x2);
}

function gauss(rng) {
  const u = Math.max(1e-12, rng());
  return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * rng());
}

// Indices of a source's EDGE_K strongest targets, strongest first. Ties break
// on the target index so the result does not depend on scan order.
function strongestTargets(data, base, n) {
  const idx = [];
  for (let j = 0; j < n; j++) if (data[base + j] > 0) idx.push(j);
  idx.sort((a, b) => (data[base + b] - data[base + a]) || (a - b));
  return idx;
}

// opts.encoder      one of ENCODERS
// opts.inputMode    one of INPUT_MODES
// opts.shuffleSeed  rewire with shuffleBrainRaw(raw, seed) first (the control)
// opts.dropM2       m2 cell types to silence, e.g. ['untyped'] (an ablation)
export function compileBrain(raw, opts = {}) {
  const encoder = opts.encoder ?? DEFAULT_ENCODER;
  if (!ENCODERS.includes(encoder)) throw new Error(`unknown encoder '${encoder}' (expected ${ENCODERS.join(', ')})`);
  const inputMode = opts.inputMode ?? 'modality';
  if (!INPUT_MODES.includes(inputMode)) throw new Error(`unknown input mode '${inputMode}' (expected ${INPUT_MODES.join(', ')})`);
  let shuffle = null;
  if (opts.shuffleSeed !== undefined && opts.shuffleSeed !== null) {
    raw = shuffleBrainRaw(raw, opts.shuffleSeed);
    shuffle = raw.shuffle;
  }
  const channels = raw.channels;
  const nMod = channels.length;
  const k1 = raw.W_sens_m1.shape[0];
  const k2 = raw.W_m1_m2.shape[1];   // W_m1_m2 is [k1, k2], row-major
  const domains = raw.motorDomains;
  const nDom = raw.W_m2_motor.shape[1];

  if (raw.W_sens_m1.shape[1] !== nMod) throw new Error('brain.json: W_sens_m1 width != channels');
  if (raw.W_m1_m2.shape[0] !== k1) throw new Error('brain.json: W_m1_m2 height != k1');
  if (raw.W_m2_motor.shape[0] !== k2) throw new Error('brain.json: W_m2_motor height != k2');
  if (raw.W_m2_motor.shape[1] !== domains.length) throw new Error('brain.json: W_m2_motor width != motorDomains');

  const domCol = new Map(domains.map((d, i) => [d, i]));
  const warnings = [];

  // --- observable -> modality fan-out ---------------------------------------
  // chanObs[j] = every modality that observable j is routed to.
  const chanObs = Array.from({ length: C.OBS }, () => []);
  channels.forEach((c, m) => {
    const idx = (ROUTING[c] ?? []).filter((i) => i >= 0 && i < C.OBS);
    if (idx.length === 0) warnings.push(`no simulator input routed to channel '${c}'`);
    for (const j of idx) chanObs[j].push(m);
  });
  const unrouted = [];
  for (let j = 0; j < C.OBS; j++) if (chanObs[j].length === 0) unrouted.push(j);

  // --- layer 1 input weights -------------------------------------------------
  // W_sens_m1 is [k1 x nMod]: how much of each modality lands on each m1 node.
  // An observable's column must differ from its siblings', or m1 only ever sees
  // their sum. `tuning` supplies the difference; see ENCODERS.
  const Ws = new Float32Array(k1 * C.OBS);
  const spread = (weight, obsOf, fanOut) => {
    const targets = [];
    for (let i = 0; i < k1; i++) if (weight(i) > 0) targets.push(i);
    targets.sort((a, b) => (weight(b) - weight(a)) || (a - b));
    targets.forEach((i, r) => obsOf.forEach((j, q) => {
      Ws[i * C.OBS + j] += weight(i) * tuning(encoder, r, targets.length, q, obsOf.length) / fanOut(j);
    }));
  };
  const allObs = Array.from({ length: C.OBS }, (_, j) => j);
  if (inputMode === 'modality') {
    for (let m = 0; m < nMod; m++) {
      spread((i) => raw.W_sens_m1.data[i * nMod + m],
        allObs.filter((j) => chanObs[j].includes(m)), (j) => Math.sqrt(chanObs[j].length));
    }
  } else {
    const total = Array.from({ length: k1 }, (_, i) => {
      let s = 0;
      for (let m = 0; m < nMod; m++) s += raw.W_sens_m1.data[i * nMod + m];
      return s;
    });
    spread((i) => total[i], allObs, () => 1);
    warnings.push('input mode all-sensory: DIAGNOSTIC ONLY, sensory modalities are NOT respected');
  }
  // The same matrix by row, nonzeros only: what forward() walks.
  const wsPtr = new Int32Array(k1 + 1);
  const wsIdx = [], wsVal = [];
  for (let i = 0; i < k1; i++) {
    for (let j = 0; j < C.OBS; j++) {
      const w = Ws[i * C.OBS + j];
      if (w !== 0) { wsIdx.push(j); wsVal.push(w); }
    }
    wsPtr[i + 1] = wsIdx.length;
  }

  // --- layer 1 -> layer 2, sparsified by out-degree --------------------------
  const WmFull = new Float32Array(raw.W_m1_m2.data.length);
  for (let i = 0; i < WmFull.length; i++) WmFull[i] = raw.W_m1_m2.data[i];

  const edgeJ = new Int32Array(k1 * EDGE_K).fill(-1);
  const edgeW = new Float32Array(k1 * EDGE_K);
  const inDeg = new Int32Array(k2);
  const dropped = new Set(opts.dropM2 ?? []);
  const droppedM2 = new Uint8Array(k2);
  for (let j = 0; j < k2; j++) if (dropped.has(raw.m2[j].type)) droppedM2[j] = 1;
  let liveEdges = 0, keptSum = 0, totalSum = 0;

  for (let i = 0; i < k1; i++) {
    const base = i * k2, out = i * EDGE_K;
    for (let j = 0; j < k2; j++) totalSum += WmFull[base + j];
    const js = strongestTargets(WmFull, base, k2)
      .slice(0, EDGE_K).filter((j) => !dropped.has(raw.m2[j].type));
    js.forEach((j, a) => {
      edgeJ[out + a] = j;
      edgeW[out + a] = WmFull[base + j];
      keptSum += WmFull[base + j];
      inDeg[j]++;
      liveEdges++;
    });
  }
  // Scale so each m2 node's summed input is O(1) regardless of how many m1
  // nodes target it, so pruning density does not itself set the activation scale.
  let meanIn = 0;
  for (let j = 0; j < k2; j++) meanIn += inDeg[j];
  meanIn = meanIn / Math.max(1, k2);
  if (meanIn > 0) {
    const f = 1 / Math.sqrt(meanIn);
    for (let e = 0; e < edgeW.length; e++) edgeW[e] *= f;
  }

  // --- node polarity from the predicted transmitter --------------------------
  const sign1 = new Float32Array(k1);
  const sign2 = new Float32Array(k2);
  for (let i = 0; i < k1; i++) sign1[i] = raw.m1[i].sign < 0 ? -1 : 1;
  for (let j = 0; j < k2; j++) sign2[j] = raw.m2[j].sign < 0 ? -1 : 1;

  // --- motor read-out: which m2 types innervate each actuator ---------------
  const Wo = new Float32Array(raw.W_m2_motor.data.length);
  for (let i = 0; i < Wo.length; i++) Wo[i] = raw.W_m2_motor.data[i];

  const wmCol = domCol.get('wm');
  const wmIdx = [];
  if (wmCol === undefined) warnings.push("motor domain 'wm' absent from brain.json");
  else {
    for (let j = 0; j < k2; j++) if (Wo[j * nDom + wmCol] > 0) wmIdx.push(j);
    wmIdx.sort((a, b) =>
      (sign2[b] - sign2[a]) || (Wo[b * nDom + wmCol] - Wo[a * nDom + wmCol]));
  }
  const wmBlocks = [[], [], []];
  wmIdx.forEach((j, n) => wmBlocks[Math.min(2, Math.floor((n * 3) / Math.max(1, wmIdx.length)))].push(j));

  const acts = ACTUATORS.map((a) => {
    let js;
    if (a.block !== null) {
      js = wmBlocks[a.block].slice();          // disjoint wing blocks
    } else {
      js = [];
      for (let j = 0; j < k2; j++) {
        for (const d of a.domains) {
          const c = domCol.get(d);
          if (c !== undefined && Wo[j * nDom + c] > 0) { js.push(j); break; }
        }
      }
    }
    if (js.length === 0) warnings.push(`no m2 type drives '${a.domains.join('+')}' (${a.name}) -- ${a.name} is bias-only`);
    // wInit is the real MaleCNS synapse weight into this actuator's muscle
    // domain, normalised by its own length. It is where training starts from.
    const wInit = new Float32Array(js.length);
    const inv = 1 / Math.sqrt(Math.max(1, js.length));
    for (let n = 0; n < js.length; n++) {
      let s = 0;
      for (const d of a.domains) {
        const c = domCol.get(d);
        if (c !== undefined) s += Wo[js[n] * nDom + c];
      }
      wInit[n] = s * inv;
    }
    return { name: a.name, domains: a.domains, js: Int32Array.from(js), wInit };
  });

  // The same m1 -> m2 edges by source, as forward() walks them. m2 types that
  // drive no actuator cannot affect behaviour and are only computed for the
  // browser overlay, so edges into drivers come first and the rest can be skipped.
  const isDriver = new Uint8Array(k2);
  for (const a of acts) for (const j of a.js) isDriver[j] = 1;
  const m2Order = Int32Array.from({ length: k2 }, (_, j) => j).sort((a, b) => (isDriver[b] - isDriver[a]) || (a - b));
  const nDrivers = isDriver.reduce((n, v) => n + v, 0);
  const ePtr = new Int32Array(k1 + 1), eMid = new Int32Array(k1);
  const eJ = new Int32Array(liveEdges), eW = new Float64Array(liveEdges);
  for (let i = 0, n = 0; i < k1; i++) {
    for (const pass of [1, 0]) {
      for (let a = 0; a < EDGE_K; a++) {
        const j = edgeJ[i * EDGE_K + a];
        if (j >= 0 && isDriver[j] === pass) { eJ[n] = j; eW[n++] = edgeW[i * EDGE_K + a]; }
      }
      if (pass) eMid[i] = n;
    }
    ePtr[i + 1] = n;
  }

  // --- parameter layout ------------------------------------------------------
  const oObs = 0;                 // per-observable sensory-neuron log-gain
  const oM1b = oObs + C.OBS;
  const oM1g = oM1b + k1;
  const oM2b = oM1g + k1;
  const oM2g = oM2b + k2;
  const oOut = oM2g + k2;         // per-actuator read-out weights
  let oAg = oOut;
  for (const a of acts) oAg += a.js.length;
  const oAb = oAg + C.ACT;
  const nParams = oAb + C.ACT;

  // per-actuator offset into the read-out block
  let acc = oOut;
  for (const a of acts) { a.off = acc; acc += a.js.length; }

  return {
    meta: raw.meta,
    channels, domains, nMod, k1, k2, nDom, nParams,
    oObs, oM1b, oM1g, oM2b, oM2g, oOut, oAg, oAb,
    warnings, unrouted, encoder, inputMode, shuffle, droppedM2,
    chanObs, Ws, wsPtr, wsIdx: Int32Array.from(wsIdx), wsVal: Float64Array.from(wsVal), WmFull,
    ePtr, eMid, eJ, eW, m2Order, nDrivers, edgeK: EDGE_K, edgeJ, edgeW, Wo, sign1, sign2, acts,
    prune: {
      edgeK: EDGE_K,
      liveEdges,
      denseEdges: k1 * k2,
      keptFraction: totalSum > 0 ? keptSum / totalSum : 0,
      meanInDegree: meanIn,
    },
    m1Names: raw.m1.map((n) => n.type),
    m2Names: raw.m2.map((n) => n.type),
    rawClassToChannel: raw.classToChannel,
    // scratch reused across steps
    _s: new Float64Array(C.OBS),
    _h1: new Float64Array(k1),
    _acc: new Float64Array(k2),
    _h2: new Float64Array(k2),
    _z1: new Float64Array(k1),
    _z: new Float64Array(C.ACT),
    _eff: null,
    tap: null,
  };
}

// Record every activation on the way through, for the browser overlay.
export function attachTap(brain) {
  brain.tap = {
    x: new Float32Array(C.OBS),
    h1: new Float32Array(brain.k1),
    h2: new Float32Array(brain.k2),
  };
  return brain.tap;
}

export function initParams(brain, rng) {
  const p = new Float64Array(brain.nParams);
  const { oObs, oM1b, oM1g, oM2b, oM2g, oOut, oAg, oAb, k1, k2, acts } = brain;
  for (let j = 0; j < C.OBS; j++) p[oObs + j] = 0;   // log-gain: 0 -> unit
  for (let i = 0; i < k1; i++) { p[oM1g + i] = 0; p[oM1b + i] = gauss(rng) * 0.2; }
  for (let j = 0; j < k2; j++) { p[oM2g + j] = 0; p[oM2b + j] = gauss(rng) * 0.2; }
  for (const a of acts) for (let n = 0; n < a.js.length; n++) p[a.off + n] = a.wInit[n];
  for (let a = 0; a < C.ACT; a++) { p[oAg + a] = 0; p[oAb + a] = gauss(rng) * 0.2; }
  return p;
}

// Gains are trained in log space and squashed, so they live in (1/3, 3) and are
// 1 at p = 0. The lower bound is what keeps Dale's law: the old form,
// 2 tanh(p) + 1, reached down to -1, and because tanh is odd a negative gain
// turns an excitatory cell into an inhibitory one. The upper bound is what
// stops the search from parking the whole network on the tanh plateau.
const LOG_GAIN_MAX = Math.log(3);
export function gain(p) { return Math.exp(LOG_GAIN_MAX * Math.tanh(p)); }

function makeEffective(brain) {
  let nOut = 0;
  for (const a of brain.acts) nOut += a.js.length;
  return {
    gs: new Float64Array(C.OBS),
    b1: new Float64Array(brain.k1), g1: new Float64Array(brain.k1),
    b2: new Float64Array(brain.k2), g2: new Float64Array(brain.k2),
    w: new Float64Array(nOut), b: new Float64Array(C.ACT),
  };
}

// Everything in forward() that depends on the parameters and not on the
// observation. Constant over an episode, so it is worked out once per policy.
function setEffective(brain, params, e) {
  const { k1, k2, acts, oObs, oM1b, oM1g, oM2b, oM2g, oOut, oAg, oAb } = brain;
  for (let j = 0; j < C.OBS; j++) e.gs[j] = gain(params[oObs + j]);
  for (let i = 0; i < k1; i++) { e.b1[i] = params[oM1b + i]; e.g1[i] = gain(params[oM1g + i]); }
  for (let j = 0; j < k2; j++) { e.b2[j] = params[oM2b + j]; e.g2[j] = gain(params[oM2g + j]); }
  for (let a = 0; a < C.ACT; a++) {
    const A = acts[a], g = gain(params[oAg + a]);
    e.b[a] = g * params[oAb + a];
    for (let n = 0; n < A.js.length; n++) e.w[A.off - oOut + n] = g * params[A.off + n];
  }
  return e;
}

// Everything up to the actuators' summed drive, left in brain._z. The other
// scratch arrays keep the intermediate values that learner() differentiates.
function drive(brain, e, obs) {
  const { k1, k2, wsPtr, wsIdx, wsVal, ePtr, eMid, eJ, eW, m2Order, sign1, sign2, droppedM2, acts, oOut } = brain;
  const s = brain._s, z1 = brain._z1, h1 = brain._h1, acc = brain._acc, h2 = brain._h2;
  const { gs, b1, g1, b2, g2, w, b } = e;

  // Sensory neurons: one saturating response per observable.
  for (let j = 0; j < C.OBS; j++) s[j] = ftanh(gs[j] * obs[j]);

  const full = brain.tap !== null;
  const nM2 = full ? k2 : brain.nDrivers;

  // m1: sensory-fed interneurons, each pushing into its EDGE_K strongest m2 targets.
  acc.fill(0);
  for (let i = 0; i < k1; i++) {
    let z = 0;
    for (let n = wsPtr[i], end = wsPtr[i + 1]; n < end; n++) z += wsVal[n] * s[wsIdx[n]];
    const hi = sign1[i] * ftanh(b1[i] + g1[i] * z);
    z1[i] = z;
    h1[i] = hi;
    for (let o = ePtr[i], end = full ? ePtr[i + 1] : eMid[i]; o < end; o++) acc[eJ[o]] += eW[o] * hi;
  }

  // m2: descending/efferent intermediates (dropped cells are fully silenced).
  for (let q = 0; q < nM2; q++) {
    const j = m2Order[q];
    h2[j] = droppedM2[j] ? 0 : sign2[j] * ftanh(b2[j] + g2[j] * acc[j]);
  }

  // Motor read-out. The driver SET is fixed by the connectome -- an actuator may
  // only be summed over m2 types that innervate its muscle domain -- but the
  // weights themselves are trained, starting from the MaleCNS synapse weights.
  for (let a = 0; a < C.ACT; a++) {
    const js = acts[a].js, off = acts[a].off - oOut;
    let z = b[a];
    for (let n = 0; n < js.length; n++) z += w[off + n] * h2[js[n]];
    brain._z[a] = z;
  }
  if (brain.tap) { brain.tap.x.set(s); brain.tap.h1.set(h1); brain.tap.h2.set(h2); }
  return brain._z;
}

// Drive to command: pitch, yaw and grab (>0 close, <0 release) on [-1, 1];
// thrust and leg push on [0, 1].
export function squash(z, out) {
  for (let a = 0; a < C.ACT; a++) out[a] = a === 2 || a === 4 ? 0.5 + 0.5 * Math.tanh(z[a]) : Math.tanh(z[a]);
  return out;
}

const run = (brain, e, obs, out) => squash(drive(brain, e, obs), out);

// One-off evaluation. Reads `params` afresh on every call.
export function forward(brain, params, obs, out) {
  brain._eff ??= makeEffective(brain);
  return run(brain, setEffective(brain, params, brain._eff), obs, out);
}

// The fast path for rollouts: same arithmetic as forward(), but `params` is read
// once, here. Bind again after changing them.
export function bindParams(brain, params) {
  const e = setEffective(brain, params, makeEffective(brain));
  return (obs, out) => run(brain, e, obs, out);
}

// Derivative of ftanh.
function dftanh(x) {
  if (x < -3 || x > 3) return 0;
  const x2 = x * x, r = (9 - x2) / (9 + 3 * x2);
  return r * r;
}

// Gradients of the actuator drives with respect to the trained parameters, for
// src/ppo.js. The wiring, polarities and driver sets are constants here: there
// is no entry in `params` for them, so no gradient can reach them.
//
//   setParams(p); z = forward(obs); backward(dz); ...repeat...; grad(p, g)
//
// backward() differentiates the most recent forward(). grad() writes the total
// into g and clears it.
export function learner(brain) {
  const { k1, k2, wsPtr, wsIdx, wsVal, ePtr, eMid, eJ, eW, m2Order, nDrivers, sign1, sign2, droppedM2, acts,
          oObs, oM1b, oM1g, oM2b, oM2g, oOut, oAg, oAb } = brain;
  const e = makeEffective(brain), d = makeEffective(brain);
  const dh2 = new Float64Array(k2), ds = new Float64Array(C.OBS);
  const x = new Float64Array(C.OBS);
  const { _z1: z1, _acc: acc, _h2: h2 } = brain;
  return {
    setParams(p) { setEffective(brain, p, e); },
    forward(obs) { x.set(obs); return drive(brain, e, obs); },
    backward(dz) {
      dh2.fill(0); ds.fill(0);
      for (let a = 0; a < C.ACT; a++) {
        const js = acts[a].js, off = acts[a].off - oOut, g = dz[a];
        d.b[a] += g;
        for (let n = 0; n < js.length; n++) {
          d.w[off + n] += g * h2[js[n]];
          dh2[js[n]] += g * e.w[off + n];
        }
      }
      for (let q = 0; q < nDrivers; q++) {      // dh2 becomes d(loss)/d(acc)
        const j = m2Order[q];
        if (droppedM2[j]) { dh2[j] = 0; continue; }
        const g = dh2[j] * sign2[j] * dftanh(e.b2[j] + e.g2[j] * acc[j]);
        d.b2[j] += g; d.g2[j] += g * acc[j];
        dh2[j] = g * e.g2[j];
      }
      for (let i = 0; i < k1; i++) {
        const slope = dftanh(e.b1[i] + e.g1[i] * z1[i]);
        if (slope === 0) continue;
        let g = 0;
        for (let o = ePtr[i], end = eMid[i]; o < end; o++) g += eW[o] * dh2[eJ[o]];
        g *= sign1[i] * slope;
        d.b1[i] += g; d.g1[i] += g * z1[i];
        g *= e.g1[i];
        for (let n = wsPtr[i], end = wsPtr[i + 1]; n < end; n++) ds[wsIdx[n]] += g * wsVal[n];
      }
      for (let j = 0; j < C.OBS; j++) d.gs[j] += ds[j] * dftanh(e.gs[j] * x[j]) * x[j];
    },
    grad(p, g) {
      const dGain = (q) => { const t = Math.tanh(q); return LOG_GAIN_MAX * (1 - t * t) * gain(q); };
      for (let j = 0; j < C.OBS; j++) g[oObs + j] = d.gs[j] * dGain(p[oObs + j]);
      for (let i = 0; i < k1; i++) { g[oM1b + i] = d.b1[i]; g[oM1g + i] = d.g1[i] * dGain(p[oM1g + i]); }
      for (let j = 0; j < k2; j++) { g[oM2b + j] = d.b2[j]; g[oM2g + j] = d.g2[j] * dGain(p[oM2g + j]); }
      for (let a = 0; a < C.ACT; a++) {
        const A = acts[a], k = gain(p[oAg + a]);
        g[oAb + a] = d.b[a] * k;
        let s = d.b[a] * p[oAb + a];
        for (let n = 0; n < A.js.length; n++) {
          const dw = d.w[A.off - oOut + n];
          g[A.off + n] = dw * k;
          s += dw * p[A.off + n];
        }
        g[oAg + a] = s * dGain(p[oAg + a]);
      }
      for (const arr of Object.values(d)) arr.fill(0);
    },
  };
}

export function cloneParams(p) { return Float64Array.from(p); }

// --- the wiring control -----------------------------------------------------

// Maslov-Sneppen rewiring of one bipartite weight matrix, in place. Picks two
// edges (a -> x, weight u) and (b -> y, weight v) in the same `group` and turns
// them into (a -> y, u) and (b -> x, v), unless either already exists. In- and
// out-degrees cannot change; each source keeps its exact list of weights, so a
// target's summed input weight is NOT preserved.
function rewire(data, rows, cols, rng, { byCol = false, group = () => 0, allow = null, sweeps = 20 }) {
  const at = (r, c) => r * cols + c;
  const groups = new Map();
  for (let r = 0; r < rows; r++) {
    for (let c = 0; c < cols; c++) {
      if (!(data[at(r, c)] > 0)) continue;
      const g = group(r, c);
      if (!groups.has(g)) groups.set(g, []);
      groups.get(g).push([r, c]);
    }
  }
  const before = Float64Array.from(data);
  let edges = 0, accepted = 0;
  for (const list of groups.values()) {
    edges += list.length;
    for (let t = 0; t < sweeps * list.length; t++) {
      const e = list[Math.floor(rng() * list.length)];
      const f = list[Math.floor(rng() * list.length)];
      const [r1, c1] = e, [r2, c2] = f;
      if (r1 === r2 || c1 === c2) continue;
      if (data[at(r1, c2)] > 0 || data[at(r2, c1)] > 0) continue;
      if (allow && !allow(r1, c1, r2, c2)) continue;
      const u = data[at(r1, c1)], v = data[at(r2, c2)];
      data[at(r1, c1)] = data[at(r2, c2)] = 0;
      // weights stay with the source: the row, or the column if byCol
      data[at(r1, c2)] = byCol ? v : u;
      data[at(r2, c1)] = byCol ? u : v;
      e[1] = c2; f[1] = c1;
      accepted++;
    }
  }
  let moved = 0;
  for (let i = 0; i < data.length; i++) if (before[i] > 0 && !(data[i] > 0)) moved++;
  return { edges, accepted, movedFraction: edges ? moved / edges : 0 };
}

// Degree- and sign-preserving shuffle of all three MaleCNS matrices: the null
// model for "does this particular wiring matter?". Returns a new raw brain;
// neuron identities, polarities and the matrices' shapes are untouched.
//
//   W_m1_m2    swaps only between m1 types of the same polarity, so every m2
//              type keeps its number of excitatory and of inhibitory inputs. Also
//              only between edges on the same side of the EDGE_K cut, so this
//              holds for the pruned graph the controller runs, not just the raw one.
//   W_sens_m1  every modality keeps its number of targets and its weights; every
//              m1 type keeps its number of modalities.
//   W_m2_motor swaps only between m2 types of the same polarity, and only if the
//              number of types driving hl or ml is unchanged, so each actuator
//              keeps its driver count, excitatory and inhibitory separately.
//
// An m2 type that every m1 type contacts ('untyped' in the shipped brain.json)
// cannot be rewired without duplicating an edge, so it survives any such shuffle.
export function shuffleBrainRaw(raw, seed) {
  const rng = makeRng(seed);
  const copy = (W) => ({ ...W, data: Array.from(W.data) });
  const S = copy(raw.W_sens_m1), M = copy(raw.W_m1_m2), O = copy(raw.W_m2_motor);
  const [k1, k2] = M.shape, nMod = S.shape[1], nDom = O.shape[1];

  // Edges tied in weight with others across the EDGE_K cut have no fixed side,
  // so they stay where they are.
  const cls = new Map();
  let frozen = 0;
  for (let i = 0; i < k1; i++) {
    const js = strongestTargets(M.data, i * k2, k2);
    const w = (a) => M.data[i * k2 + js[a]];
    const tie = js.length > EDGE_K && w(EDGE_K - 1) === w(EDGE_K) ? w(EDGE_K) : NaN;
    js.forEach((j, a) => {
      const f = w(a) === tie;
      if (f) frozen++;
      cls.set(i * k2 + j, f ? `f${i}` : (raw.m1[i].sign < 0 ? '-' : '+') + (a < EDGE_K ? 'kept' : 'cut'));
    });
  }
  const m1m2 = rewire(M.data, k1, k2, rng, { group: (i, j) => cls.get(i * k2 + j) });
  m1m2.frozenTies = frozen;

  // The source here is the modality, i.e. the column.
  const sens = rewire(S.data, k1, nMod, rng, { byCol: true });

  const hl = raw.motorDomains.indexOf('hl'), ml = raw.motorDomains.indexOf('ml');
  const legs = (j, minus, plus) => [hl, ml].some((d) =>
    d >= 0 && d !== minus && (d === plus || O.data[j * nDom + d] > 0)) ? 1 : 0;
  const motor = rewire(O.data, k2, nDom, rng, {
    group: (j) => (raw.m2[j].sign < 0 ? -1 : 1),
    allow: (a, x, b, y) => legs(a, -1, -1) + legs(b, -1, -1) === legs(a, x, y) + legs(b, y, x),
  });

  return { ...raw, W_sens_m1: S, W_m1_m2: M, W_m2_motor: O, shuffle: { seed, m1m2, sens, motor } };
}
