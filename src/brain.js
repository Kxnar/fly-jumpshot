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
//     transmitter (GABA/glutamate), so inhibitory cells invert;
//   * an actuator may only be driven by m2 types that innervate that actuator's
//     muscle domain in the real connectome -- the wm population is split into
//     three disjoint blocks so pitch, yaw and thrust can differ;
//   * the read-out weights start at the MaleCNS synapse weights and are
//     learned from there.
//
// What is NOT in the connectome: this task. No pruning of MaleCNS contains a
// "shoot" circuit, so the gains and read-out are what CEM searches for.
//
// This module does no I/O. tools/*.mjs read brain.json with fs; the browser
// fetches it. Both then call compileBrain().

import * as C from './config.js';

// m1 -> m2 is 256 x 512 dense, but each m1 node keeps only its strongest
// EDGE_K targets. A stated approximation, and a ~20x forward-pass speedup on
// top of the pruning already done in build_brain.py.
export const EDGE_K = 32;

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

export function compileBrain(raw) {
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
  // Give every observable its OWN input unit instead of summing a modality's
  // observables into one scalar first. Summing destroys directions outright --
  // tools/diag_capacity.mjs measures the modality-sum map at rank 8 of 11, with
  // `carrying` aliased against `ball in reach` and `cooldown`, which is exactly
  // the grab/release decision. This is the same MaleCNS weights, just not
  // summed away: observable j inherits modality m's weight, scaled by that
  // modality's fan-out.
  const Ws = new Float32Array(k1 * C.OBS);
  for (let i = 0; i < k1; i++) {
    for (let j = 0; j < C.OBS; j++) {
      const mods = chanObs[j];
      if (!mods.length) continue;
      let s = 0;
      for (const m of mods) s += raw.W_sens_m1.data[i * nMod + m];
      Ws[i * C.OBS + j] = s / Math.sqrt(mods.length);
    }
  }

  // --- layer 1 -> layer 2, sparsified by out-degree --------------------------
  const WmFull = new Float32Array(raw.W_m1_m2.data.length);
  for (let i = 0; i < WmFull.length; i++) WmFull[i] = raw.W_m1_m2.data[i];

  const edgeJ = new Int32Array(k1 * EDGE_K).fill(-1);
  const edgeW = new Float32Array(k1 * EDGE_K);
  const inDeg = new Int32Array(k2);
  const vals = new Float32Array(k2);
  const cand = new Int32Array(k2);
  let liveEdges = 0, keptSum = 0, totalSum = 0;

  for (let i = 0; i < k1; i++) {
    const base = i * k2, out = i * EDGE_K;
    let nz = 0;
    for (let j = 0; j < k2; j++) {
      const v = WmFull[base + j];
      vals[j] = v;
      totalSum += v;
      if (v > 0) { cand[nz++] = j; keptSum += v; }
    }
    const take = Math.min(EDGE_K, nz);
    for (let a = 0; a < take; a++) {
      let best = a;
      for (let b = a + 1; b < nz; b++) if (vals[cand[b]] > vals[cand[best]]) best = b;
      const t = cand[a]; cand[a] = cand[best]; cand[best] = t;
      const j = cand[a];
      edgeJ[out + a] = j;
      edgeW[out + a] = vals[j];
      inDeg[j]++;
      liveEdges++;
    }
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

  // --- parameter layout ------------------------------------------------------
  const oObs = 0;                 // per-observable sensory-neuron gain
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
    warnings, unrouted,
    chanObs, Ws, WmFull, edgeK: EDGE_K, edgeJ, edgeW, Wo, sign1, sign2, acts,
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
    _m: new Float64Array(C.ACT),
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

export function forward(brain, params, obs, out) {
  const { k1, k2, Ws, edgeK, edgeJ, edgeW, sign1, sign2, acts,
          oObs, oM1b, oM1g, oM2b, oM2g, oOut, oAg, oAb } = brain;
  const s = brain._s, h1 = brain._h1, acc = brain._acc, h2 = brain._h2, m = brain._m;

  // Sensory neurons: one saturating response per observable. The gain is
  // parameterised in log space and squashed through tanh so it lives in (-1, 1).
  // Left unbounded, CEM drives the gains up until the whole network sits on the
  // tanh plateau: measured at 47% of m1 and 43% of m2 units above |h| = 0.95,
  // with the actuators collapsing to a near-constant vector.
  for (let j = 0; j < C.OBS; j++) s[j] = ftanh((2 * Math.tanh(params[oObs + j]) + 1) * obs[j]);

  // m1: sensory-fed interneurons
  for (let i = 0; i < k1; i++) {
    let z = 0;
    const base = i * C.OBS;
    for (let j = 0; j < C.OBS; j++) z += Ws[base + j] * s[j];
    h1[i] = sign1[i] * ftanh(params[oM1b + i] + (2 * Math.tanh(params[oM1g + i]) + 1) * z);
  }

  // m2: descending/efferent intermediates. Sparse scatter -- each m1 node pushes
  // into its EDGE_K strongest targets.
  acc.fill(0);
  for (let i = 0; i < k1; i++) {
    const hi = h1[i];
    const o = i * edgeK;
    for (let a = 0; a < edgeK; a++) {
      const j = edgeJ[o + a];
      if (j < 0) break;
      acc[j] += edgeW[o + a] * hi;
    }
  }
  for (let j = 0; j < k2; j++) {
    h2[j] = sign2[j] * ftanh(params[oM2b + j] + (2 * Math.tanh(params[oM2g + j]) + 1) * acc[j]);
  }

  // Motor read-out. The driver SET is fixed by the connectome -- an actuator may
  // only be summed over m2 types that innervate its muscle domain -- but the
  // weights themselves are trained, starting from the MaleCNS synapse weights.
  for (let a = 0; a < C.ACT; a++) {
    const A = acts[a], js = A.js;
    let z = params[oAb + a];
    for (let n = 0; n < js.length; n++) z += params[A.off + n] * h2[js[n]];
    m[a] = (2 * Math.tanh(params[oAg + a]) + 1) * z;
  }

  out[0] = Math.tanh(m[0]);                       // pitch
  out[1] = Math.tanh(m[1]);                       // yaw
  out[2] = 0.5 + 0.5 * Math.tanh(m[2]);           // thrust, read on [0, 1]
  out[3] = Math.tanh(m[3]);                       // grab: >0 close, <0 release
  out[4] = 0.5 + 0.5 * Math.tanh(m[4]);           // leg push, read on [0, 1]
  if (brain.tap) { brain.tap.x.set(s); brain.tap.h1.set(h1); brain.tap.h2.set(h2); }
  return out;
}

export function bindParams(brain, params) {
  return (obs, out) => forward(brain, params, obs, out);
}

export function cloneParams(p) { return Float64Array.from(p); }