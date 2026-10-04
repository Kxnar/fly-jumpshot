// The connectome-constrained controller.
//
// Architecture, bottom up, is MaleCNS v1.0 pruned to the visuomotor backbone
// (see tools/build_brain.py):
//
//   senses -> m1 (sensory-fed interneurons) -> m2 (descending/efferent types)
//          -> motor domains (vnc_motor subclass)
//
// Every weight on those three links is a real MaleCNS synapse count, and every
// node's polarity comes from its cell type's predicted transmitter. The only
// trained quantities are gains and biases -- the wiring is fixed data.
//
// What is NOT in the connectome: this task. No pruning of MaleCNS contains a
// "shoot" circuit, so the gains are what CEM searches for.
//
// This module does no I/O. tools/*.mjs read brain.json with fs and call
// compileBrain(); the browser fetches it and calls the same function.

import * as C from './config.js';

// m1 -> m2 is 256 x 512 dense, but only each m1 node's strongest EDGE_K targets
// are kept. That is a stated approximation, and a ~20x forward-pass speedup on
// top of the pruning already done in build_brain.py.
export const EDGE_K = 32;

// Which MaleCNS sensory modality each simulator observable arrives on. A real
// fly reads the same physical quantity through several organs -- haltere and
// wing hinge both report airspeed -- so an observable may fan out to more than
// one channel. This fan-out is hand-specified: it is the one stage of the
// input path not taken from the dataset, because the simulator exposes 26
// numbers rather than a retina.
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
// legs give two. The wm driver population is split into three disjoint blocks
// (excitatory first, then by descending MaleCNS wm drive) so pitch, yaw and
// thrust can differ without inventing a fourth domain the fly does not have.
// Output order matches C.ACT: pitch, yaw, thrust, grab, push.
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
  const nChan = channels.length;
  const k1 = raw.W_sens_m1.shape[0];
  const k2 = raw.W_m1_m2.shape[1];   // W_m1_m2 is [k1, k2], row-major
  const domains = raw.motorDomains;
  const nDom = raw.W_m2_motor.shape[1];

  if (raw.W_sens_m1.shape[1] !== nChan) throw new Error('brain.json: W_sens_m1 width != channels');
  if (raw.W_m1_m2.shape[0] !== k1) throw new Error('brain.json: W_m1_m2 height != k1');
  if (raw.W_m2_motor.shape[0] !== k2) throw new Error('brain.json: W_m2_motor height != k2');
  if (raw.W_m2_motor.shape[1] !== domains.length) throw new Error('brain.json: W_m2_motor width != motorDomains');

  const domCol = new Map(domains.map((d, i) => [d, i]));
  const warnings = [];

  // --- observation -> sensory channel routing --------------------------------
  const chanObs = channels.map((c) => (ROUTING[c] ?? []).filter((i) => i >= 0 && i < C.OBS));
  channels.forEach((c, i) => { if (chanObs[i].length === 0) warnings.push(`no simulator input routed to channel '${c}'`); });

  // --- layer 1 input weights, normalised by fan-in ---------------------------
  const s1 = Math.sqrt(Math.max(1, nChan));
  const Ws = new Float32Array(k1 * nChan);
  for (let i = 0; i < Ws.length; i++) Ws[i] = raw.W_sens_m1.data[i] / s1;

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
  // nodes happen to target it, otherwise the pruning density would itself
  // decide the activation scale.
  let meanIn = 0;
  for (let j = 0; j < k2; j++) meanIn += inDeg[j];
  meanIn = meanIn / Math.max(1, k2);
  if (meanIn > 0) { const f = 1 / Math.sqrt(meanIn); for (let e = 0; e < edgeW.length; e++) edgeW[e] *= f; }

  // --- node polarity from the predicted transmitter ---------------------------
  const sign1 = new Float32Array(k1);
  const sign2 = new Float32Array(k2);
  for (let i = 0; i < k1; i++) sign1[i] = raw.m1[i].sign < 0 ? -1 : 1;
  for (let j = 0; j < k2; j++) sign2[j] = raw.m2[j].sign < 0 ? -1 : 1;

  // --- motor read-out: which m2 types innervate each actuator ---------------
  const Wo = new Float32Array(raw.W_m2_motor.data.length);
  for (let i = 0; i < Wo.length; i++) Wo[i] = raw.W_m2_motor.data[i];

  const wmCol = domCol.get('wm');
  const wmIdx = [];
  if (wmCol !== undefined) {
    for (let j = 0; j < k2; j++) if (Wo[j * nDom + wmCol] > 0) wmIdx.push(j);
    wmIdx.sort((a, b) =>
      (sign2[b] - sign2[a]) || (Wo[b * nDom + wmCol] - Wo[a * nDom + wmCol]));
  } else warnings.push("motor domain 'wm' absent from brain.json");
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
    // Fold the synapse weights (and the actuator's multiple domains) into one
    // vector, normalised by its own length.
    const w = new Float32Array(js.length);
    const inv = 1 / Math.sqrt(Math.max(1, js.length));
    for (let n = 0; n < js.length; n++) {
      let s = 0;
      for (const d of a.domains) {
        const c = domCol.get(d);
        if (c !== undefined) s += Wo[js[n] * nDom + c];
      }
      w[n] = s * inv;
    }
    return { name: a.name, domains: a.domains, js: Int32Array.from(js), w };
  });

  // --- parameter layout ------------------------------------------------------
  const oObs = 0;            // per-observable sensory-neuron gain
  const oChan = oObs + C.OBS;
  const oM1b = oChan + nChan;
  const oM1g = oM1b + k1;
  const oM2b = oM1g + k1;
  const oM2g = oM2b + k2;
  const oAg = oM2g + k2;
  const oAb = oAg + C.ACT;
  const nParams = oAb + C.ACT;

  return {
    meta: raw.meta,
    channels, domains, nChan, k1, k2, nDom, nParams,
    oObs, oChan, oM1b, oM1g, oM2b, oM2g, oAg, oAb,
    warnings,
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
    // scratch reused across steps
    _x: new Float64Array(nChan),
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
    x: new Float32Array(brain.nChan),
    h1: new Float32Array(brain.k1),
    h2: new Float32Array(brain.k2),
  };
  return brain.tap;
}

export function initParams(brain, rng) {
  const p = new Float64Array(brain.nParams);
  const { oObs, oChan, oM1b, oM1g, oM2b, oM2g, oAg, oAb, k1, k2 } = brain;
  for (let j = 0; j < C.OBS; j++) p[oObs + j] = 1;       // sensory-neuron gain
  for (let c = 0; c < brain.nChan; c++) p[oChan + c] = 1; // channel sensitivity
  for (let i = 0; i < k1; i++) { p[oM1g + i] = 1; p[oM1b + i] = gauss(rng) * 0.2; }
  for (let j = 0; j < k2; j++) { p[oM2g + j] = 1; p[oM2b + j] = gauss(rng) * 0.2; }
  for (let a = 0; a < C.ACT; a++) { p[oAg + a] = 1; p[oAb + a] = gauss(rng) * 0.2; }
  return p;
}

export function forward(brain, params, obs, out) {
  const { nChan, k1, k2, Ws, edgeK, edgeJ, edgeW, sign1, sign2, acts,
          oObs, oChan, oM1b, oM1g, oM2b, oM2g, oAg, oAb } = brain;
  const x = brain._x, s = brain._s, h1 = brain._h1, acc = brain._acc, h2 = brain._h2, m = brain._m;

  // Sensory neurons: each observable gets its own saturating response, then
  // the observables of one MaleCNS modality are summed into that modality's
  // output. The tanh is what matters -- summing the raw observables instead
  // collapses the 26 inputs to 11 scalars through a purely linear map, and the
  // brain cannot recover a direction from a difference of components that
  // share a channel.
  for (let j = 0; j < C.OBS; j++) s[j] = ftanh(params[oObs + j] * obs[j]);

  for (let c = 0; c < nChan; c++) {
    const idx = brain.chanObs[c];
    let sum = 0;
    for (let n = 0; n < idx.length; n++) sum += s[idx[n]];
    x[c] = idx.length ? params[oChan + c] * sum / Math.sqrt(idx.length) : 0;
  }

  // m1: sensory-fed interneurons
  for (let i = 0; i < k1; i++) {
    let z = 0;
    const base = i * nChan;
    for (let c = 0; c < nChan; c++) z += Ws[base + c] * x[c];
    h1[i] = sign1[i] * ftanh(params[oM1b + i] + params[oM1g + i] * z);
  }

  // m2: descending/efferent intermediates. Sparse scatter -- each m1 node
  // pushes into its EDGE_K strongest targets.
  acc.fill(0);
  for (let i = 0; i < k1; i++) {
    const hi = h1[i];
    const out = i * edgeK;
    for (let a = 0; a < edgeK; a++) {
      const j = edgeJ[out + a];
      if (j < 0) break;
      acc[j] += edgeW[out + a] * hi;
    }
  }
  for (let j = 0; j < k2; j++) h2[j] = sign2[j] * ftanh(params[oM2b + j] + params[oM2g + j] * acc[j]);

  // motor read-out, each actuator summed over the m2 types that innervate it
  for (let a = 0; a < C.ACT; a++) {
    const A = acts[a], js = A.js, w = A.w;
    let z = 0;
    for (let n = 0; n < js.length; n++) z += w[n] * h2[js[n]];
    m[a] = params[oAg + a] * (z + params[oAb + a]);
  }

  out[0] = Math.tanh(m[0]);                       // pitch
  out[1] = Math.tanh(m[1]);                       // yaw
  out[2] = 0.5 + 0.5 * Math.tanh(m[2]);           // thrust, read on [0, 1]
  out[3] = Math.tanh(m[3]);                       // grab: >0 close, <0 release
  out[4] = 0.5 + 0.5 * Math.tanh(m[4]);           // leg push, read on [0, 1]
  if (brain.tap) { brain.tap.x.set(x); brain.tap.h1.set(h1); brain.tap.h2.set(h2); }
  return out;
}

export function bindParams(brain, params) {
  return (obs, out) => forward(brain, params, obs, out);
}

export function cloneParams(p) { return Float64Array.from(p); }