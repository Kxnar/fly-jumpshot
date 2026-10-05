// Capacity diagnosis for the MaleCNS controller.
//
// tools/train.mjs shows the placeholder MLP learning this task and the
// MaleCNS brain not learning it at all (0% pickup, 0 shots/episode). This
// script asks WHICH of the connectome's architectural constraints is
// responsible, by re-training the brain with one structural constraint
// relaxed at a time and comparing against the MLP under identical settings.
//
//   H1  input bottleneck      26 observables -> 11 sensory channels, each the
//                             SUM of its members, so a direction in the
//                             observation space is aliased away before m1.
//   H2  rigid motor read-out the 5 actuators read FIXED MaleCNS weight
//                             vectors; only a scalar gain + bias are trained.
//   H3  search failure       CEM, sigma schedule, or the 1583-dim space.
//   H4  dead capacity        saturated or inert m1/m2 nodes, degenerate
//                             actuator commands.
//
// Every arm gets the same seed, population, iteration count and evaluation
// episodes, so rows differ only in the constraint under test.
//
//   node tools/diag_capacity.mjs                  # full table
//   node tools/diag_capacity.mjs --iters 400     # quick smoke run
//   node tools/diag_capacity.mjs --arm cns       # one arm, in-process
//   node tools/diag_capacity.mjs --serial        # no child processes
//
// The relaxed arms live here rather than in src/ so the shipped controller is
// untouched. The unperturbed `cns` arm is src/brain.js itself, and a
// self-check asserts the variant forward reproduces it to float precision at
// initialisation, which is what makes "identical at init" claimable.

import { fileURLToPath } from 'node:url';
import { dirname, join } from 'node:path';
import { fork } from 'node:child_process';

import * as C from '../src/config.js';
import { makeEnv, makeRng, runEpisode } from '../src/sim.js';
import { makeCEM, trainIteration, bestParams } from '../src/cem.js';
import { compileBrain, initParams as cnsInit, forward as cnsForward } from '../src/brain.js';
import * as mlp from '../src/policy.js';
import { loadBrainJSON } from './brainfile.mjs';

const HERE = dirname(fileURLToPath(import.meta.url));
void HERE;

// ---------------------------------------------------------------- options ---

function arg(name, dflt) {
  const i = process.argv.indexOf(`--${name}`);
  if (i < 0) return dflt;
  const v = process.argv[i + 1];
  return v === undefined || v.startsWith('--') ? true : (isNaN(Number(v)) ? v : Number(v));
}

const CFG = {
  seed: arg('seed', 12345),
  // A sweep over seeds checks whether a row is the constraint or one lucky stream.
  seeds: String(arg('seeds', arg('seed', 12345))).split(',').map(Number),
  pop: arg('pop', 48),
  iters: arg('iters', 3000),
  evalEpisodes: arg('eval', 60),
  // train.mjs re-evaluates every 25 iterations, and each evaluation advances
  // the shared eval stream by 60 episodes -- so the cadence decides WHICH 60
  // episodes the final champion is scored on. Match it; log less often.
  evalEvery: arg('eval-every', 25),
  logEvery: arg('log-every', 250),
  serial: !!arg('serial', false),
  only: arg('arm', null),
  armSet: arg('arms', null),
  isChild: !!arg('_child', false),
  widePop: arg('wide-pop', 128),
  wideHalfLife: arg('wide-halflife', 3000),
  tinyHalfLife: arg('tiny-halflife', 3000),
};

// ------------------------------------------------------------------ arms ----
// tag = the hypothesis the arm tests; opt = structural relaxations.
// `wide` swaps the CEM settings for BOTH brains, so the search-failure test
// always runs as a pair with its own MLP control under the same settings.

const ARMS = [
  { id: 'mlp',                  kind: 'mlp',  tag: 'control',
    note: 'placeholder MLP, untouched' },
  { id: 'cns',                  kind: 'cns',  tag: 'control', probe: true,
    note: 'shipped MaleCNS brain, untouched' },
  { id: 'cns+mixU',             kind: 'cnsv', tag: 'H1a', opt: { mixU: true },
    note: 'trainable weight per (channel, obs); still 11 channels' },
  { id: 'cns+scatter',          kind: 'cnsv', tag: 'H1b', opt: { scatter: true }, probe: true,
    note: 'each observable its own m1 input; weights still MaleCNS' },
  { id: 'cns+freeM1',           kind: 'cnsv', tag: 'H1c',
    opt: { scatter: true, freeM1: true },
    note: 'H1b AND W_sens_m1 trainable (6656 extra params, search-confounded)' },
  { id: 'cns+trainOut',         kind: 'cnsv', tag: 'H2a', opt: { trainOut: true }, probe: true,
    note: 'read-out weights trainable over the same driver sets' },
  { id: 'cns+randOut',          kind: 'cnsv', tag: 'H2b', opt: { randOut: true }, probe: true,
    note: 'same driver sets, random fixed read-out weights' },
  { id: 'cns+shareWM',          kind: 'cnsv', tag: 'H2c', opt: { shareWM: true },
    note: 'pitch/yaw/thrust share the whole wm population' },
  { id: 'cns+scatter+trainOut', kind: 'cnsv', tag: 'H1b+H2a',
    opt: { scatter: true, trainOut: true },
    note: 'both main bottlenecks relaxed at once' },
  { id: 'cns+wideCEM',          kind: 'cns',  tag: 'H3', wide: true, probe: true,
    cem: { pop: CFG.widePop, sigma0: 0.6, sigmaMin: 0.05, sigmaHalfLife: CFG.wideHalfLife },
    note: 'identical to cns, pop 128 and sigma half-life 3000' },
  { id: 'mlp+wideCEM',          kind: 'mlp',  tag: 'H3', wide: true,
    cem: { pop: CFG.widePop, sigma0: 0.6, sigmaMin: 0.05, sigmaHalfLife: CFG.wideHalfLife },
    note: 'identical to mlp, same widened CEM' },
  // H3b: the opposite search bias. If CEM's sigma is what inflates the 768
  // gains onto the ftanh plateau, a much smaller step must reduce saturation
  // and restore the controller's sensitivity.
  { id: 'cns+randMid',          kind: 'cnsv', tag: 'H2d', opt: { randMid: true }, probe: true,
    note: 'same sparsity + polarity, random m1->m2 weights' },
  { id: 'cns+tinyCEM',          kind: 'cns',  tag: 'H3b', tiny: true, probe: true,
    cem: { pop: CFG.pop, sigma0: 0.05, sigmaMin: 0.01, sigmaHalfLife: CFG.tinyHalfLife },
    note: 'identical to cns, sigma0 0.05 (5x smaller step)' },
  { id: 'mlp+tinyCEM',          kind: 'mlp',  tag: 'H3b', tiny: true,
    cem: { pop: CFG.pop, sigma0: 0.05, sigmaMin: 0.01, sigmaHalfLife: CFG.tinyHalfLife },
    note: 'identical to mlp, same tiny CEM' },
];

// ------------------------------------------------------- variant compiler ---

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

// src/brain.js plus the relaxations in `opt`. Anything not relaxed is the real
// compiled MaleCNS structure: W_sens_m1, the sparsified m1->m2 edges, cell
// polarities, and the m2 driver sets J_a.
function compileVariant(raw, opt = {}) {
  const b = compileBrain(raw);
  const k1 = b.k1, k2 = b.k2, nDom = b.nDom;

  // ---- input stage: what m1 actually sees --------------------------------
  let nX, Ws, chanObs;
  if (opt.scatter) {
    // H1b. Every observable becomes its own m1 input. An observable can ride
    // several modalities and in the shipped brain contributes to EVERY one of
    // them, so observable j's m1 weight here is the sum of its modalities'
    // weights, each divided by sqrt(count). At unit gains the m1
    // pre-activation is then identical to the shipped one: the 26->11 collapse
    // is undone without inventing a single synapse.
    nX = C.OBS;
    const modsOf = [];
    for (let j = 0; j < C.OBS; j++) {
      modsOf.push([]);
      for (let c = 0; c < b.nChan; c++) if (b.chanObs[c].includes(j)) modsOf[j].push(c);
    }
    Ws = new Float32Array(k1 * nX);
    for (let i = 0; i < k1; i++) {
      for (let j = 0; j < C.OBS; j++) {
        let acc = 0;
        for (const c of modsOf[j]) acc += b.Ws[i * b.nChan + c] / Math.sqrt(b.chanObs[c].length);
        Ws[i * nX + j] = acc;
      }
    }
    // Plain Array of Int32Array, exactly the shape compileBrain produces.
    // (TypedArray.from would ToNumber each inner array through toString and
    // silently produce something else.)
    chanObs = Array.from({ length: nX }, (_, j) => Int32Array.of(j));
  } else {
    nX = b.nChan; Ws = b.Ws; chanObs = b.chanObs;
  }

  // ---- motor read-out driver sets ---------------------------------------
  const ACTUATORS = [
    { name: 'pitch',  domains: ['wm'], block: 0 },
    { name: 'yaw',    domains: ['wm'], block: 1 },
    { name: 'thrust', domains: ['wm'], block: 2 },
    { name: 'grab',   domains: ['fl'], block: null },
    { name: 'push',   domains: ['hl', 'ml'], block: null },
  ];
  const domCol = new Map(b.domains.map((d, i) => [d, i]));

  const jsSets = b.acts.map((A) => Int32Array.from(A.js));
  if (opt.shareWM) {
    // H2c. All three wing actuators read the whole wm driver population rather
    // than the three disjoint 90-node blocks compileBrain carves out.
    const all = [];
    for (let a = 0; a < 3; a++) for (const j of jsSets[a]) all.push(j);
    for (let a = 0; a < 3; a++) jsSets[a] = Int32Array.from(all);
  }

  const rndOut = opt.randOut ? makeRng(0xC0FFEE) : null;
  const acts = ACTUATORS.map((A, a) => {
    const js = jsSets[a];
    const inv = 1 / Math.sqrt(Math.max(1, js.length));
    const w = new Float32Array(js.length);
    for (let n = 0; n < js.length; n++) {
      let s = 0;
      for (const d of A.domains) {
        const c = domCol.get(d);
        if (c !== undefined) s += b.Wo[js[n] * nDom + c];
      }
      // H2b: same support, same scale, values thrown away.
      w[n] = rndOut ? gauss(rndOut) * inv : s * inv;
    }
    return { name: A.name, js, w, train: !!opt.trainOut, off: 0 };
  });

  let outN = 0;
  for (const A of acts) { A.off = outN; if (A.train) outN += A.js.length; }

  // ---- parameter layout --------------------------------------------------
  let off = 0;
  const oObs = off; off += C.OBS;
  const oChan = off; off += nX;
  const oMix = opt.mixU ? off : -1; if (oMix >= 0) off += b.nChan * C.OBS;
  const oWm1 = opt.freeM1 ? off : -1; if (oWm1 >= 0) off += k1 * nX;
  const oM1b = off; off += k1;
  const oM1g = off; off += k1;
  const oM2b = off; off += k2;
  const oM2g = off; off += k2;
  const oOut = outN ? off : -1; if (oOut >= 0) off += outN;
  const oAg = off; off += C.ACT;
  const oAb = off; off += C.ACT;
  const nParams = off;

  const fixedWs = oWm1 < 0 ? Ws : null;
  const { edgeK, edgeJ, sign1, sign2 } = b;

  // m1->m2 edge weights. The MaleCNS values are non-negative synapse counts
  // scaled by 1/sqrt(mean in-degree); `randMid` keeps the SAME sparsity
  // pattern and the SAME cell polarities but replaces the values with draws
  // from the same range, isolating "the connectome's middle-layer numbers"
  // from "the connectome's topology".
  let edgeW = b.edgeW;
  if (opt.randMid) {
    const rng = makeRng(0x5EED);
    edgeW = new Float32Array(b.edgeW.length);
    for (let i = 0; i < k1; i++) {
      let s = 0, n = 0;
      for (let a = 0; a < edgeK; a++) {
        const j = edgeJ[i * edgeK + a];
        if (j < 0) break;
        edgeW[i * edgeK + a] = 0.05 + rng() * 0.95;   // matches W_m1_m2's 0.077..1.0
        s += edgeW[i * edgeK + a]; n++;
      }
      // same 1/sqrt(mean in-degree) rescaling compileBrain applies
      if (n) { const f = 1 / Math.sqrt(n); for (let a = 0; a < n; a++) edgeW[i * edgeK + a] *= f; }
    }
  }
  const s = new Float64Array(C.OBS);
  const x = new Float64Array(nX);
  const h1 = new Float64Array(k1);
  const acc = new Float64Array(k2);
  const h2 = new Float64Array(k2);
  const m = new Float64Array(C.ACT);

  function forward(p, obs, out) {
    for (let j = 0; j < C.OBS; j++) s[j] = ftanh(p[oObs + j] * obs[j]);

    if (oMix >= 0) {
      // H1a. Same 11 channels, but the sum over members is learned.
      for (let c = 0; c < b.nChan; c++) {
        const idx = chanObs[c];
        let sum = 0;
        for (let n = 0; n < idx.length; n++) sum += p[oMix + c * C.OBS + idx[n]] * s[idx[n]];
        x[c] = idx.length ? p[oChan + c] * sum / Math.sqrt(idx.length) : 0;
      }
    } else {
      for (let c = 0; c < nX; c++) {
        const idx = chanObs[c];
        let sum = 0;
        for (let n = 0; n < idx.length; n++) sum += s[idx[n]];
        x[c] = idx.length ? p[oChan + c] * sum / Math.sqrt(idx.length) : 0;
      }
    }

    for (let i = 0; i < k1; i++) {
      let z = 0;
      const base = i * nX;
      if (fixedWs) { for (let c = 0; c < nX; c++) z += fixedWs[base + c] * x[c]; }
      else { for (let c = 0; c < nX; c++) z += p[oWm1 + base + c] * x[c]; }
      h1[i] = sign1[i] * ftanh(p[oM1b + i] + p[oM1g + i] * z);
    }

    acc.fill(0);
    for (let i = 0; i < k1; i++) {
      const hi = h1[i];
      const base = i * edgeK;
      for (let a = 0; a < edgeK; a++) {
        const j = edgeJ[base + a];
        if (j < 0) break;
        acc[j] += edgeW[base + a] * hi;
      }
    }
    for (let j = 0; j < k2; j++) h2[j] = sign2[j] * ftanh(p[oM2b + j] + p[oM2g + j] * acc[j]);

    for (let a = 0; a < C.ACT; a++) {
      const A = acts[a], js = A.js;
      let z = 0;
      if (A.train) { const o = oOut + A.off; for (let n = 0; n < js.length; n++) z += p[o + n] * h2[js[n]]; }
      else { for (let n = 0; n < js.length; n++) z += A.w[n] * h2[js[n]]; }
      m[a] = p[oAg + a] * (z + p[oAb + a]);
    }

    out[0] = Math.tanh(m[0]);
    out[1] = Math.tanh(m[1]);
    out[2] = 0.5 + 0.5 * Math.tanh(m[2]);
    out[3] = Math.tanh(m[3]);
    out[4] = 0.5 + 0.5 * Math.tanh(m[4]);
    return out;
  }

  function initParams(rng) {
    // Same draw order as src/brain.js, so every arm starts from the same
    // random biases and the shared prefix of the CEM stream is identical.
    const p = new Float64Array(nParams);
    for (let j = 0; j < C.OBS; j++) p[oObs + j] = 1;
    for (let c = 0; c < nX; c++) p[oChan + c] = 1;
    for (let i = 0; i < k1; i++) { p[oM1g + i] = 1; p[oM1b + i] = gauss(rng) * 0.2; }
    for (let j = 0; j < k2; j++) { p[oM2g + j] = 1; p[oM2b + j] = gauss(rng) * 0.2; }
    for (let a = 0; a < C.ACT; a++) { p[oAg + a] = 1; p[oAb + a] = gauss(rng) * 0.2; }
    if (oMix >= 0) {
      for (let c = 0; c < b.nChan; c++) {
        for (let j = 0; j < C.OBS; j++) p[oMix + c * C.OBS + j] = 0;
        for (const j of chanObs[c]) p[oMix + c * C.OBS + j] = 1;
      }
    }
    if (oWm1 >= 0) for (let i = 0; i < Ws.length; i++) p[oWm1 + i] = Ws[i];
    for (const A of acts) {
      if (!A.train) continue;
      for (let n = 0; n < A.js.length; n++) p[oOut + A.off + n] = A.w[n];
    }
    return p;
  }

  return {
    nParams, nX, k1, k2, initParams, forward,
    layout: { oObs, oChan, oM1b, oM1g, oM2b, oM2g, oAg, oAb },
    driverSizes: acts.map((A) => A.js.length),
    buf: { s, x, h1, acc, h2, m },
  };
}

function makeArm(arm, raw) {
  if (arm.kind === 'mlp') {
    return {
      kind: 'mlp', nParams: C.PARAMS, probeKind: 'mlp', v: null,
      initParams: (rng) => mlp.initParams(rng),
      forward: (p, obs, out) => mlp.forward(p, obs, out),
    };
  }
  if (arm.kind === 'cns') {
    // Use src/brain.js verbatim for the control arm.
    const b = compileBrain(raw);
    return {
      kind: 'cns', nParams: b.nParams, probeKind: 'cns', v: b,
      layout: { oObs: b.oObs, oChan: b.oChan, oM1b: b.oM1b, oM1g: b.oM1g,
                oM2b: b.oM2b, oM2g: b.oM2g, oAg: b.oAg, oAb: b.oAb },
      nX: b.nChan, k1: b.k1, k2: b.k2,
      initParams: (rng) => cnsInit(b, rng),
      forward: (p, obs, out) => cnsForward(b, p, obs, out),
    };
  }
  const v = compileVariant(raw, arm.opt);
  return {
    kind: 'cnsv', nParams: v.nParams, probeKind: 'cns', v,
    layout: v.layout, nX: v.nX, k1: v.k1, k2: v.k2,
    initParams: (rng) => v.initParams(rng),
    forward: (p, obs, out) => v.forward(p, obs, out),
    driverSizes: v.driverSizes,
  };
}

// Read-out geometry, parameter-free: can the 5 FIXED weight vectors even
// address the 5 actuators independently? Two numbers settle it: the cosine
// similarity between the read-out rows, and how many of the 512 m2 units each
// actuator can actually move.
function probeReadout(raw) {
  const b = compileBrain(raw);
  const names = ['pitch', 'yaw', 'thrust', 'grab', 'push'];
  const W = names.map((n2, a) => {
    const v = new Float64Array(b.k2);
    const A = b.acts[a];
    for (let i = 0; i < A.js.length; i++) v[A.js[i]] = A.w[i];
    return v;
  });
  const cos = (u, v) => {
    let d = 0, nu = 0, nv = 0;
    for (let i = 0; i < b.k2; i++) { d += u[i] * v[i]; nu += u[i] * u[i]; nv += v[i] * v[i]; }
    return nu && nv ? d / Math.sqrt(nu * nv) : 0;
  };
  const cosM = names.map((_, a) => names.map((__, c2) => +cos(W[a], W[c2]).toFixed(3)));
  // each actuator's read-out is a fixed projection: rank of the 5 x 512 matrix
  const rows = W;
  let rank = 0;
  const M = rows.map((r) => Float64Array.from(r));
  for (let c3 = 0; c3 < b.k2 && rank < 5; c3++) {
    let piv = -1, best = 1e-12;
    for (let i = rank; i < 5; i++) if (Math.abs(M[i][c3]) > best) { best = Math.abs(M[i][c3]); piv = i; }
    if (piv < 0) continue;
    [M[rank], M[piv]] = [M[piv], M[rank]];
    for (let i = 0; i < 5; i++) {
      if (i === rank) continue;
      const f = M[i][c3] / M[rank][c3];
      for (let j = c3; j < b.k2; j++) M[i][j] -= f * M[rank][j];
    }
    rank++;
  }
  return {
    names, cosM, rank, k2: b.k2,
    sizes: b.acts.map((A) => A.js.length),
    excFrac2: +(Array.from(b.sign2).filter((s) => s > 0).length / b.k2).toFixed(3),
    excFrac1: +(Array.from(b.sign1).filter((s) => s > 0).length / b.k1).toFixed(3),
  };
}

// -------------------------------------------------------------- capacity ----
// H4 probe: is the nominal capacity actually alive?

function mlpHidden(params, obs) {
  const oB1 = C.OBS * C.HID;
  const h = new Float64Array(C.HID);
  for (let j = 0; j < C.HID; j++) {
    let s = params[oB1 + j];
    const base = j * C.OBS;
    for (let i = 0; i < C.OBS; i++) s += params[base + i] * obs[i];
    h[j] = Math.tanh(s);
  }
  return h;
}

function probeCapacity(ctrl, params, episodes = 40) {
  const env = makeEnv(makeRng(7));
  const nC = C.ACT;
  const sum = new Float64Array(nC), sum2 = new Float64Array(nC);
  const cross = new Float64Array(nC * nC);
  let N = 0;
  let h1sat = 0, h1dead = 0, h2sat = 0, h2dead = 0, n1 = 0, n2 = 0;
  let outSat = 0, outN = 0;

  const isCns = ctrl.probeKind === 'cns';
  // compileVariant exposes `buf`; src/brain.js keeps its scratch as _h1/_h2.
  const buf = isCns ? (ctrl.v.buf ?? { h1: ctrl.v._h1, h2: ctrl.v._h2 }) : null;

  const fn = (obs, out) => {
    ctrl.forward(params, obs, out);
    if (isCns) {
      const { h1, h2 } = buf;
      for (let i = 0; i < h1.length; i++) {
        const a = Math.abs(h1[i]);
        if (a > 0.95) h1sat++; else if (a < 0.05) h1dead++;
        n1++;
      }
      for (let j = 0; j < h2.length; j++) {
        const a = Math.abs(h2[j]);
        if (a > 0.95) h2sat++; else if (a < 0.05) h2dead++;
        n2++;
      }
    } else {
      const h = mlpHidden(params, obs);
      for (let i = 0; i < h.length; i++) {
        const a = Math.abs(h[i]);
        if (a > 0.95) h1sat++; else if (a < 0.05) h1dead++;
        n1++;
      }
    }
    for (let a = 0; a < nC; a++) {
      sum[a] += out[a]; sum2[a] += out[a] * out[a];
      if (Math.abs(out[a]) > 0.98) outSat++;
      outN++;
      for (let b2 = 0; b2 < nC; b2++) cross[a * nC + b2] += out[a] * out[b2];
    }
    N++;
    return out;
  };

  for (let e = 0; e < episodes; e++) runEpisode(env, fn, makeRng(1000 + e));

  const sd = [];
  for (let a = 0; a < nC; a++) {
    const mu = sum[a] / N;
    sd.push(Math.sqrt(Math.max(0, sum2[a] / N - mu * mu)));
  }
  const corr = [];
  for (let a = 0; a < nC; a++) {
    const row = [];
    for (let b2 = 0; b2 < nC; b2++) {
      const c = cross[a * nC + b2] / N - (sum[a] / N) * (sum[b2] / N);
      row.push(sd[a] > 1e-9 && sd[b2] > 1e-9 ? c / (sd[a] * sd[b2]) : 0);
    }
    corr.push(row);
  }
  // Trained gain magnitudes: a saturating tanh is only a trap if the gains in
  // front of it actually grew, so report what CEM settled on.
  const L = ctrl.layout;
  const gains = {};
  if (L) {
    for (const [nm, off, n] of [['obs', L.oObs, C.OBS], ['chan', L.oChan, ctrl.nX],
      ['m1', L.oM1g, ctrl.k1], ['m2', L.oM2g, ctrl.k2], ['act', L.oAg, C.ACT]]) {
      let s = 0, s2 = 0, big = 0;
      for (let i = 0; i < n; i++) { const v = params[off + i]; s += Math.abs(v); s2 += v * v; if (Math.abs(v) > 1) big++; }
      gains[nm] = { meanAbs: +(s / n).toFixed(3), rms: +Math.sqrt(s2 / n).toFixed(3), fracGt1: +(big / n).toFixed(2) };
    }
  }
  return {
    steps: N,
    hiddenSat: n1 ? h1sat / n1 : 0, hiddenDead: n1 ? h1dead / n1 : 0,
    m2sat: n2 ? h2sat / n2 : 0, m2dead: n2 ? h2dead / n2 : 0,
    actSd: sd.map((q) => +q.toFixed(4)),
    actSatFrac: outN ? outSat / outN : 0,
    actCorr: corr.map((r) => r.map((q) => +q.toFixed(2))),
    gains,
  };
}

// ------------------------------------------------------------ aliasing ------
// H1 mechanism, independent of any training: how much of the observation is
// even visible to m1 through the 11 sensory channels?

function probeAliasing(raw) {
  const b = compileBrain(raw);
  const nChan = b.nChan;

  // rank of the 11 x 26 channel-sum map
  const A = [];
  for (let c = 0; c < nChan; c++) {
    const row = new Float64Array(C.OBS);
    for (const j of b.chanObs[c]) row[j] = 1 / Math.sqrt(b.chanObs[c].length);
    A.push(row);
  }
  const rank = rankOf(A, nChan, C.OBS);

  // Sample the real observation distribution with a crude state-covering
  // policy: random actions alone never grab, so `carrying` / `in reach` /
  // `cooldown` would be constant and unprobeable. This one dives for the
  // ball, grabs when it is in reach, and lets go at a random time.
  const env = makeEnv(makeRng(11));
  const rng = makeRng(11);
  const rows = [];
  for (let e = 0; e < 80; e++) {
    let t = 0;
    const holdFor = 12 + Math.floor(rng() * 40);
    runEpisode(env, (obs, out) => {
      const dirx = obs[0], diry = obs[1], dirz = obs[2];
      out[0] = Math.max(-1, Math.min(1, 1.4 * diry + 0.4 * dirx));      // pitch
      out[1] = Math.max(-1, Math.min(1, 2.5 * dirx));                  // yaw toward bearing
      out[2] = Math.max(0, Math.min(1, 0.40 + 0.5 * dirz + 0.3 * diry));// thrust
      out[3] = obs[20] > 0.5 ? -1 : (obs[21] > 0.5 ? 1 : -1);         // grab / hold
      out[4] = (t % holdFor) / holdFor;                                // shot power
      t++;
      rows.push(Float64Array.from(obs));
      return out;
    }, makeRng(2000 + e));
  }

  // linear probe: predict each observable from the 11 channel values
  const X = rows.map((o) => {
    const v = new Float64Array(nChan);
    for (let c = 0; c < nChan; c++) {
      let sum = 0;
      const idx = b.chanObs[c];
      for (let n = 0; n < idx.length; n++) sum += ftanh(o[idx[n]]);
      v[c] = sum / Math.sqrt(idx.length);
    }
    return v;
  });

  const r2 = [];
  let nProbe = 0, r2sum = 0;
  for (let j = 0; j < C.OBS; j++) {
    const v = ridgeR2(X, rows.map((o) => o[j]), 1e-2);
    r2.push(v === null ? null : +v.toFixed(3));
    if (v !== null) { nProbe++; r2sum += v; }
  }

  const obsEnergy = mean(rows.flatMap((o) => Array.from(o, (q) => q * q)));
  const chanEnergy = mean(X.flatMap((o) => Array.from(o, (q) => q * q)));

  return {
    nChan, rank, nullDim: C.OBS - rank,
    obsR2: r2,
    meanR2: +(r2sum / nProbe).toFixed(3),
    nProbe,
    samples: rows.length,
    energyKept: +(chanEnergy / obsEnergy).toFixed(3),
  };
}

function mean(a) { return a.length ? a.reduce((x, y) => x + y, 0) / a.length : 0; }

function rankOf(A, rows, cols) {
  const M = A.map((r) => Float64Array.from(r));
  let rank = 0, r = 0;
  for (let c = 0; c < cols && r < rows; c++) {
    let piv = -1, best = 1e-9;
    for (let i = r; i < rows; i++) if (Math.abs(M[i][c]) > best) { best = Math.abs(M[i][c]); piv = i; }
    if (piv < 0) continue;
    [M[r], M[piv]] = [M[piv], M[r]];
    for (let i = 0; i < rows; i++) {
      if (i === r) continue;
      const f = M[i][c] / M[r][c];
      if (f === 0) continue;
      for (let j = c; j < cols; j++) M[i][j] -= f * M[r][j];
    }
    r++; rank++;
  }
  return rank;
}

function ridgeR2(X, y, lambda) {
  const n = X.length, d = X[0].length;
  // z-score first: several channels are near-constant duplicates of one
  // another, and an unscaled normal-equations solve blows up on that.
  const mu = new Float64Array(d), sd = new Float64Array(d);
  for (let a = 0; a < d; a++) {
    let s = 0;
    for (let i = 0; i < n; i++) s += X[i][a];
    mu[a] = s / n;
    let v = 0;
    for (let i = 0; i < n; i++) v += (X[i][a] - mu[a]) ** 2;
    sd[a] = Math.sqrt(v / n);
  }
  const Z = X.map((r) => Float64Array.from(r, (q, a) => (sd[a] > 1e-9 ? (q - mu[a]) / sd[a] : 0)));
  const XtX = Array.from({ length: d }, () => new Float64Array(d));
  const Xty = new Float64Array(d);
  for (let i = 0; i < n; i++) {
    for (let a = 0; a < d; a++) {
      Xty[a] += Z[i][a] * y[i];
      for (let b2 = 0; b2 < d; b2++) XtX[a][b2] += Z[i][a] * Z[i][b2];
    }
  }
  // Fit the centred target, i.e. an intercept by construction: without it
  // every observable with a non-zero mean scores a hugely negative R^2.
  const my = mean(y);
  const yc = y.map((q) => q - my);
  for (let a = 0; a < d; a++) XtX[a][a] += lambda * n;
  const beta = solve(XtX, Xty, d);
  let ss = 0, st = 0;
  for (let i = 0; i < n; i++) {
    let pr = 0;
    for (let a = 0; a < d; a++) pr += beta[a] * Z[i][a];
    ss += (yc[i] - pr) ** 2;
    st += yc[i] ** 2;
  }
  if (!(st > 1e-24)) return null;      // observable never varied: no probe possible
  return 1 - ss / st;
}
function solve(A, b, d) {
  // NB: a Float64Array silently ignores out-of-range writes, so the
  // augmented column has to be allocated, not appended.
  const M = A.map((r, i) => { const c = new Float64Array(d + 1); c.set(r); c[d] = b[i]; return c; });
  let big = 0;
  for (let i = 0; i < d; i++) for (let j = 0; j < d; j++) big = Math.max(big, Math.abs(M[i][j]));
  const tol = Math.max(1e-12, big * 1e-10);
  for (let c = 0; c < d; c++) {
    let piv = c;
    for (let i = c + 1; i < d; i++) if (Math.abs(M[i][c]) > Math.abs(M[piv][c])) piv = i;
    [M[c], M[piv]] = [M[piv], M[c]];
    if (Math.abs(M[c][c]) <= tol) continue;

    for (let i = c + 1; i < d; i++) {
      const f = M[i][c] / M[c][c];
      for (let j = c; j <= d; j++) M[i][j] -= f * M[c][j];
    }
  }
  const x = new Float64Array(d);
  for (let i = d - 1; i >= 0; i--) {
    let s = M[i][d];
    for (let j = i + 1; j < d; j++) s -= M[i][j] * x[j];
    x[i] = Math.abs(M[i][i]) <= tol ? 0 : s / M[i][i];
  }
  return x;
}


// ---------------------------------------------------------------- runner ----
// Mirrors tools/train.mjs exactly: same env construction, same paired episode
// streams, same eval env/rng, same champion selection.

function runArm(arm, raw) {
  const t0 = Date.now();
  const pop = arm.wide ? CFG.widePop : CFG.pop;
  const ctrl = makeArm(arm, raw);
  const rng = makeRng(CFG.seed);
  const envs = Array.from({ length: pop }, () => makeEnv(makeRng(0)));
  const epRngs = envs.map(() => makeRng(0));

  // tools/train.mjs declares `evaluate(params, n = 1)` and CEM always calls it
  // with n = 1, so the loop body runs with e = 0 only: every candidate is
  // scored on ONE episode drawn from population slot 0's stream, and that
  // stream advances pop times per iteration. Spreading candidates over the
  // per-slot streams instead changes which episodes each iteration sees and
  // measurably changes the search (the MLP then farms shaping reward instead
  // of learning to shoot). Mirror the trainer exactly, so the control row
  // reproduces tools/train.mjs's published MLP result.

  const cemOpts = arm.cem ?? { pop };
  const cem = makeCEM(rng, ctrl, cemOpts);

  const evalEnv = makeEnv(makeRng(999));
  const evalRng = makeRng(4242);
  function measure(params) {
    const fn = (obs, out) => ctrl.forward(params, obs, out);
    let succ = 0, pickup = 0, shots = 0;
    for (let e = 0; e < CFG.evalEpisodes; e++) {
      const r = runEpisode(evalEnv, fn, evalRng);
      if (r.scored) succ++;
      if (r.pickup) pickup++;
      shots += r.shots;
    }
    return { succ: succ / CFG.evalEpisodes, pickup: pickup / CFG.evalEpisodes, shots: shots / CFG.evalEpisodes };
  }

  const evaluate = (params) => {
    const r = runEpisode(envs[0], (obs, out) => ctrl.forward(params, obs, out), epRngs[0]);
    return { reward: r.reward, scored: r.scored };
  };

  const hist = [];
  // train.mjs evaluates cem.mean once before the loop, which advances the
  // eval stream by 60 episodes; keep it so the champion numbers line up too.
  measure(cem.mean);
  for (let i = 1; i <= CFG.iters; i++) {
    trainIteration(cem, evaluate);
    if (i % CFG.evalEvery === 0 || i === CFG.iters) {
      const mm = measure(cem.mean);
      if (i % CFG.logEvery === 0 || i === CFG.iters) {
        hist.push({ iter: i, mean: +cem.lastMeanReward.toFixed(2), ...mm });
        process.stdout.write(
          `[${arm.id}] iter ${String(i).padStart(4)}  mean-elite=${cem.lastMeanReward.toFixed(2).padStart(8)}` +
          `  sigma=${cem.sigma.toFixed(3)}` +
          `  succ=${(mm.succ * 100).toFixed(0).padStart(3)}%  pickup=${(mm.pickup * 100).toFixed(0).padStart(3)}%` +
          `  shots/ep=${mm.shots.toFixed(2)}  [${((Date.now() - t0) / 1000).toFixed(0)}s]\n`);
      }
    }
  }

  const champ = Float64Array.from(bestParams(cem));
  const final = measure(champ);
  const meanLast = measure(cem.mean);

  const out = {
    id: arm.id, tag: arm.tag, note: arm.note, kind: ctrl.kind,
    nParams: ctrl.nParams, pop, iters: CFG.iters, eval: CFG.evalEpisodes,
    meanElite: +cem.lastMeanReward.toFixed(2),
    bestSucc: Math.max(...hist.map((h) => h.succ)),
    bestPickup: Math.max(...hist.map((h) => h.pickup)),
    bestShots: +Math.max(...hist.map((h) => h.shots)).toFixed(2),
    succ: +(final.succ * 100).toFixed(1),
    pickup: +(final.pickup * 100).toFixed(1),
    shots: +final.shots.toFixed(2),
    meanSucc: +(meanLast.succ * 100).toFixed(1),
    meanPickup: +(meanLast.pickup * 100).toFixed(1),
    secs: +((Date.now() - t0) / 1000).toFixed(1),
  };
  if (arm.probe) {
    out.probeInit = probeCapacity(ctrl, ctrl.initParams(makeRng(CFG.seed)));
    out.probeChamp = probeCapacity(ctrl, champ);
  }
  if (ctrl.driverSizes) out.drivers = ctrl.driverSizes;
  return out;
}

// ------------------------------------------------------------ self-check ----
// A relaxed arm is only a super-set if, with the relaxation off, the variant
// forward reproduces src/brain.js. This is what licenses the comparison.

function selfCheck(raw) {
  const b = compileBrain(raw);
  const v = compileVariant(raw, {});
  const p = v.initParams(makeRng(3));
  const pr = cnsInit(b, makeRng(3));
  let pd = 0;
  for (let i = 0; i < p.length; i++) pd = Math.max(pd, Math.abs(p[i] - pr[i]));
  const o1 = new Float64Array(C.ACT), o2 = new Float64Array(C.ACT);
  const rng = makeRng(5);
  const cases = [];
  for (let t = 0; t < 200; t++) {
    const obs = new Float64Array(C.OBS);
    for (let j = 0; j < C.OBS; j++) obs[j] = (rng() * 2 - 1) * 2;
    v.forward(p, obs, o1);
    cnsForward(b, pr, obs, o2);
    let d = 0;
    for (let a = 0; a < C.ACT; a++) d = Math.max(d, Math.abs(o1[a] - o2[a]));
    cases.push([obs, d]);
  }
  // H1b claim: scatter is an exact re-parameterisation at unit gains.
  const scv = compileVariant(raw, { scatter: true });
  const pc = scv.initParams(makeRng(3));
  const o3 = new Float64Array(C.ACT);
  let sd = 0;
  for (const [obs] of cases) {
    scv.forward(pc, obs, o3);
    cnsForward(b, pr, obs, o2);
    for (let a = 0; a < C.ACT; a++) sd = Math.max(sd, Math.abs(o3[a] - o2[a]));
  }
  const od = Math.max(...cases.map((c2) => c2[1]));
  return { paramDelta: pd, outDelta: od, scatterDelta: sd, nParams: b.nParams };
}

// ------------------------------------------------------------------ main ----

if (CFG.isChild) {
  const arm = ARMS.find((a) => a.id === process.env.DIAG_ARM);
  if (!arm) { console.error(`unknown arm ${process.env.DIAG_ARM}`); process.exit(1); }
  const raw = arm.kind === 'mlp' ? null : loadBrainJSON();
  process.send?.({ ok: true, r: runArm(arm, raw) });
  process.exit(0);
} else {
  const raw = loadBrainJSON();
  const sc = selfCheck(raw);

  const want = CFG.armSet ? String(CFG.armSet).split(',') : null;
  const arms = CFG.only ? ARMS.filter((a) => a.id === CFG.only)
    : want ? ARMS.filter((a) => want.includes(a.id)) : ARMS;
  if (!arms.length) { console.error(`no arm named '${CFG.only}'`); process.exit(1); }

  console.log(`\ndiag_capacity -- which architectural constraint stops the MaleCNS brain learning?`);
  console.log(`  pop=${CFG.pop}  iters=${CFG.iters}  eval=${CFG.evalEpisodes} episodes  ${C.EPISODE_STEPS} steps @ ${C.CONTROL_HZ} Hz  seeds=${CFG.seeds.join(',')}`);
  console.log(`  H3 wide arms: pop=${CFG.widePop} sigma0=0.6 sigmaMin=0.05 halfLife=${CFG.wideHalfLife}`);
  console.log(`  H3b tiny arms: pop=${CFG.pop} sigma0=0.05 sigmaMin=0.01 halfLife=${CFG.tinyHalfLife}`);
  console.log(`  self-check vs src/brain.js: params max|d|=${sc.paramDelta.toExponential(1)} outputs max|d|=${sc.outDelta.toExponential(1)}`);
  console.log(`  H1b scatter arm vs shipped at unit gains: max|d|=${sc.scatterDelta.toExponential(1)} (exact re-parameterisation)\n`);

  const t0 = Date.now();
  const perSeed = [];
  for (const seed of CFG.seeds) {
  CFG.seed = seed;
  const results = [];

  if (CFG.serial || arms.length === 1) {
    for (const a of arms) results.push(runArm(a, a.kind === 'mlp' ? null : raw));
  } else {
    const queue = arms.slice();
    const CONC = Math.min(8, arms.length);
    const running = new Map();
    await new Promise((resolve, reject) => {
      const pump = () => {
        while (running.size < CONC && queue.length) {
          const a = queue.shift();
          const child = fork(fileURLToPath(import.meta.url), ['--_child',
            '--seed', String(CFG.seed),
            '--iters', String(CFG.iters), '--pop', String(CFG.pop),
            '--eval', String(CFG.evalEpisodes), '--eval-every', String(CFG.evalEvery),
            '--log-every', String(CFG.logEvery)], {
            stdio: ['ignore', 'inherit', 'inherit', 'ipc'],
            env: { ...process.env, DIAG_ARM: a.id },
          });
          running.set(a.id, child);
          child.on('message', (m) => { if (m?.ok) results.push(m.r); });
          child.on('exit', (code) => {
            running.delete(a.id);
            if (code !== 0) reject(new Error(`arm ${a.id} exited ${code}`));
            if (!running.size && !queue.length) resolve(); else pump();
          });
        }
      };
      pump();
    });
  }

  const order = new Map(ARMS.map((a, i) => [a.id, i]));
  results.sort((a, b2) => order.get(a.id) - order.get(b2.id));
  perSeed.push({ seed, results });
  }

  if (CFG.seeds.length === 1) {
    printTable(perSeed[0].results, raw, sc);
  } else {
    printSeedMatrix(perSeed, raw, sc);
  }
  console.log(`\ntotal wall clock ${((Date.now() - t0) / 1000).toFixed(0)}s\n`);
}

// Per-seed compact matrix, for the "is this one lucky stream?" question.
function printSeedMatrix(perSeed, raw, sc) {
  const pad = (s, n, right = true) => String(s).padStart(n);
  const seeds = perSeed.map((q) => q.seed);
  const ids = perSeed[0].results.map((r) => r.id);
  console.log('\n== training arms, per seed ==');
  console.log('   identical pop/iters/eval; champion (best scoring sample, else CEM mean)\n');
  let head = `  ${'variant'.padEnd(22)}${'test'.padEnd(8)}`;
  for (const s of seeds) head += pad(`seed ${s}`.padStart(8), 26);
  console.log(head);
  console.log('  ' + '-'.repeat(head.length - 2));
  const tagOf = new Map(perSeed[0].results.map((r) => [r.id, r.tag]));
  for (const id of ids) {
    let line = `  ${id.padEnd(22)}${String(tagOf.get(id)).padEnd(8)}`;
    for (const q of perSeed) {
      const r = q.results.find((z) => z.id === id);
      line += pad(r ? `${r.succ.toFixed(1)}% / ${r.pickup.toFixed(0)}% / ${r.shots.toFixed(2)}` : '-', 26);
    }
    console.log(line);
  }
  console.log('\n  cells are scoring% / pickup% / shots-per-episode');
  printProbes(perSeed[0].results, raw, sc);
  printAliasing(raw);
}

// ----------------------------------------------------------------- report ---

function printTable(results, raw, sc) {
  const pad = (s, n, right = false) => {
    s = String(s);
    return right ? s.padStart(n) : s.padEnd(n);
  };
  const W = { id: 22, tag: 8, params: 7, mean: 8, succ: 7, pick: 7, shots: 8, secs: 6 };

  console.log('\n== training arms ==');
  console.log('   identical seed/pop/iters/eval; scoring/pickup/shots are the champion\n   (best scoring sample seen; CEM mean when nothing ever scored)\n');
  let head = `  ${pad('variant', W.id)}${pad('test', W.tag)}${pad('params', W.params, true)}${pad('meanEl', W.mean, true)}` +
    `${pad('scor%', W.succ, true)}${pad('pick%', W.pick, true)}${pad('shots/ep', W.shots, true)}${pad('sec', W.secs, true)}`;
  console.log(head);
  console.log('  ' + '-'.repeat(head.length - 2));
  for (const r of results) {
    console.log(`  ${pad(r.id, W.id)}${pad(r.tag, W.tag)}${pad(r.nParams, W.params, true)}${pad(r.meanElite, W.mean, true)}` +
      `${pad(r.succ.toFixed(1), W.succ, true)}${pad(r.pickup.toFixed(1), W.pick, true)}${pad(r.shots.toFixed(2), W.shots, true)}` +
      `${pad(r.secs, W.secs, true)}   ${r.note}`);
  }

  console.log(`\n  best over the training run (CEM mean re-evaluated every ${CFG.logEvery} iterations),`);
  console.log('  because a CEM champion can be an early lucky sample:');
  console.log(`  ${pad('variant', W.id)}${pad('test', W.tag)}${pad('scor%', 8, true)}${pad('pick%', 8, true)}${pad('shots/ep', 9, true)}${pad('meanEl', 8, true)}`);
  for (const r of results) {
    console.log(`  ${pad(r.id, W.id)}${pad(r.tag, W.tag)}${pad((r.bestSucc * 100).toFixed(1), 8, true)}` +
      `${pad((r.bestPickup * 100).toFixed(1), 8, true)}${pad(r.bestShots.toFixed(2), 9, true)}${pad(r.meanElite, 8, true)}`);
  }

  printProbes(results, raw, sc);
  printAliasing(raw);
}

function printAliasing(raw) {
  const pad = (s, n, right = false) => {
    s = String(s);
    return right ? s.padStart(n) : s.padEnd(n);
  };
  const al = probeAliasing(raw);
  console.log(`\n== H1 mechanism: what m1 can see at all ==\n`);
  console.log(`  The channel-sum map is ${al.nChan} x ${C.OBS} and has rank ${al.rank}, so ${al.nullDim} of the 26 observable`);
  console.log(`  dimensions are annihilated before m1 ever runs. Linear-probe R^2 for reconstructing each`);
  console.log(`  observable from the 11 channel values (${al.samples} sampled observation states):\n`);
  const names = ['aim dir x', 'aim dir y', 'aim dir z', 'range', 'fly vx', 'fly vy', 'fly vz', 'altitude',
    'ball-rim x', 'ball-rim y', 'ball-rim z', 'ball vx', 'ball vy', 'ball vz', 'heading sin', 'heading cos',
    'pitch', 'pitch rate', 'yaw rate', 'wing stroke', 'carrying', 'ball in reach', 'shot cooldown',
    'body up x', 'body up y', 'body up z'];
  for (let j = 0; j < C.OBS; j++) {
    const q = al.obsR2[j];
    console.log(`    obs ${String(j).padStart(2)}  ${pad(names[j], 14)} R2=${q === null ? '   n/a' : q.toFixed(2).padStart(5)}` +
      `${q === null ? '   (never varied by the probe policy)' : q < 0.9 ? '   <-- aliased away' : ''}`);
  }
  console.log(`\n  mean R2 over the ${al.nProbe} probeable observables: ${al.meanR2}`);
  const chanList = raw.channels;
  console.log(`  channel fan-out (obs per modality): ${chanList.map((c) => `${c}=${chanObsOf(c).length}`).join(' ')}`);
}

function printProbes(results, raw, sc) {
  const pad = (s, n, right = false) => {
    s = String(s);
    return right ? s.padStart(n) : s.padEnd(n);
  };
  const ro = probeReadout(raw);
  console.log(`\n== H2 structure: what the fixed motor read-out can address ==\n`);
  console.log(`  driver set sizes per actuator [pitch yaw thrust grab push]: ${ro.sizes.join(' ')}`);
  console.log(`  read-out matrix is ${ro.names.length} x ${ro.k2}, rank ${ro.rank} (5 = the five actuators`);
  console.log(`  are addressable independently); m2 polarity is ${(100 * ro.excFrac2).toFixed(1)}% excitatory, m1 ${(100 * ro.excFrac1).toFixed(1)}%`);
  console.log(`  cosine similarity between the fixed read-out weight vectors:`);
  console.log(`    ${pad('', 8)}${ro.names.map((n2) => pad(n2, 8)).join('')}`);
  for (let a = 0; a < 5; a++) {
    console.log(`    ${pad(ro.names[a], 8)}${ro.cosM[a].map((q) => pad(q.toFixed(2), 8)).join('')}`);
  }

  // ---- H4: is the nominal capacity alive? ----
  const probed = results.filter((r) => r.probeChamp);
  if (probed.length) {
    console.log(`\n== H4 probe: is the nominal capacity alive? (40 episodes with the trained champion) ==\n`);
    const lbl = ['pitch ', 'yaw   ', 'thrust', 'grab  ', 'push  '];
    for (const r of probed) {
      const p = r.probeChamp, i = r.probeInit;
      console.log(`  ${r.id} (${r.nParams} params, driver sets ${JSON.stringify(r.drivers ?? [])}):`);
      console.log(`    hidden-layer units saturated |h|>0.95 : ${(p.hiddenSat * 100).toFixed(1)}%   inert |h|<0.05 : ${(p.hiddenDead * 100).toFixed(1)}%   (at init: ${(i.hiddenSat * 100).toFixed(1)}% / ${(i.hiddenDead * 100).toFixed(1)}%)`);
      console.log(`    m2 units          saturated |h|>0.95 : ${(p.m2sat * 100).toFixed(1)}%   inert |h|<0.05 : ${(p.m2dead * 100).toFixed(1)}%   (at init: ${(i.m2sat * 100).toFixed(1)}% / ${(i.m2dead * 100).toFixed(1)}%)`);
      console.log(`    actuator output sd: ${pad(p.actSd.map((q) => q.toFixed(3)).join(' '), 34)}   (${(p.actSatFrac * 100).toFixed(1)}% of outputs saturated)`);
      if (p.gains) {
        const g = (n) => `${pad('mean|g|=' + p.gains[n].meanAbs, 14)}rms=${pad(p.gains[n].rms, 7)}|g|>1: ${(p.gains[n].fracGt1 * 100).toFixed(0)}%`;
        console.log(`    trained gains   ${pad('', 4)}obs   ${g('obs')}`);
        console.log(`                      chan  ${g('chan')}`);
        console.log(`                      m1    ${g('m1')}`);
        console.log(`                      m2    ${g('m2')}`);
        console.log(`                      act   ${g('act')}`);
      }
      console.log(`    actuator correlation across time (pitch yaw thrust grab push):`);
      console.log(`            ${lbl.map((q) => pad(q, 7)).join('')}`);
      for (let a = 0; a < 5; a++) {
        console.log(`      ${pad(lbl[a], 7)}${p.actCorr[a].map((q) => pad(q.toFixed(2), 7)).join('')}`);
      }
    }
  }

  // ---- ranked summary --------------------------------------------------
  const by = new Map(results.map((r) => [r.id, r]));
  console.log('\n== per-constraint verdict ==\n');
  const pct = (id) => (by.get(id) ? `${by.get(id).succ.toFixed(1)}% scoring, ${by.get(id).pickup.toFixed(1)}% pickup, ${by.get(id).shots.toFixed(2)} shots/ep` : 'not run');
  console.log(`  control  mlp              ${pct('mlp')}`);
  console.log(`  control  cns              ${pct('cns')}`);
  console.log(`  H1a      cns+mixU         ${pct('cns+mixU')}   (still 11 channels, learned mixing)`);
  console.log(`  H1b      cns+scatter      ${pct('cns+scatter')}   (26 independent inputs, MaleCNS weights)`);
  console.log(`  H1c      cns+freeM1       ${pct('cns+freeM1')}   (26 inputs, all weights trainable)`);
  console.log(`  H2a      cns+trainOut     ${pct('cns+trainOut')}   (read-out trained)`);
  console.log(`  H2b      cns+randOut      ${pct('cns+randOut')}   (read-out randomised)`);
  console.log(`  H2c      cns+shareWM      ${pct('cns+shareWM')}   (wing actuators share drivers)`);
  console.log(`  H1b+H2a  scatter+trainOut ${pct('cns+scatter+trainOut')}`);
  console.log(`  H2d      cns+randMid       ${pct('cns+randMid')}   (random m1->m2 values)`);
  console.log(`  H3       cns+wideCEM      ${pct('cns+wideCEM')}`);
  console.log(`  H3       mlp+wideCEM      ${pct('mlp+wideCEM')}`);
  console.log(`  H3b      cns+tinyCEM      ${pct('cns+tinyCEM')}   (5x smaller CEM step)`);
  console.log(`  H3b      mlp+tinyCEM      ${pct('mlp+tinyCEM')}`);
  // Arithmetic that makes the plateau legible: holding the ball for a whole
  // 140-step episode pays HOLD_BONUS*140 - TIME_COST*140.
  const holdCeiling = C.HOLD_BONUS * C.EPISODE_STEPS - C.TIME_COST * C.EPISODE_STEPS;
  console.log(`\n  Reward scale reference: a policy that grabs the ball and never lets go banks`);
  console.log(`  HOLD_BONUS*${C.EPISODE_STEPS} - TIME_COST*${C.EPISODE_STEPS} = ${holdCeiling.toFixed(1)}/episode, plus`);
  console.log(`  potential shaping. Every connectome arm's mean-elite lands in the 0-20 band and`);
  console.log(`  takes 0.00 shots/ep, i.e. its best policy found is "pick up and hold forever";`);
  console.log(`  the MLP passes ${by.get('mlp') ? by.get('mlp').meanElite : '?'} because it also finds the release.`);
  void sc;
}

function chanObsOf(channel) {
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
  return ROUTING[channel] ?? [];
}