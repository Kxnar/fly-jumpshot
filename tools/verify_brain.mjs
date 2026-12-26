// Checks the claims the controller's comments make, against brain.json:
// constraints respected, input not collapsed, shuffle preserving what it says.
//
//   node tools/verify_brain.mjs [--seeds 1,2,3] [--brain-file path]

import assert from 'node:assert/strict';
import * as C from '../src/config.js';
import { makeRng } from '../src/sim.js';
import { compileBrain, shuffleBrainRaw, initParams, forward, bindParams,
         gain, ENCODERS, EDGE_K } from '../src/brain.js';
import { makeBrain } from '../src/factory.js';
import { loadBrainJSON } from './brainfile.mjs';
import { matrixRank, singularValues } from './evalkit.mjs';

const i = process.argv.indexOf('--seeds');
const seeds = (i > 0 ? process.argv[i + 1] : '1,2,3').split(',').map(Number);
const f = process.argv.indexOf('--brain-file');
const raw = loadBrainJSON(f > 0 ? process.argv[f + 1] : undefined);
const frozen = JSON.stringify(raw);
const [k1, k2] = raw.W_m1_m2.shape;
const nMod = raw.channels.length, nDom = raw.motorDomains.length;

function jacobianRank(b, layer) {
  const rng = makeRng(5), p = initParams(b, rng), out = new Float64Array(C.ACT);
  const x = Float64Array.from({ length: C.OBS }, () => rng() - 0.5), h = 1e-3;
  const n = b[layer].length, J = new Float64Array(n * C.OBS);
  for (let j = 0; j < C.OBS; j++) {
    const probe = (d) => { const y = x.slice(); y[j] += d; forward(b, p, y, out); return b[layer].slice(); };
    const up = probe(h), dn = probe(-h);
    for (let r = 0; r < n; r++) J[r * C.OBS + j] = (up[r] - dn[r]) / (2 * h);
  }
  return matrixRank(J, n, C.OBS, 1e-6);
}

function checkConstraints(b, src) {
  // sensory support and magnitude
  for (let r = 0; r < k1; r++) for (let j = 0; j < C.OBS; j++) {
    const w = b.Ws[r * C.OBS + j];
    const allowed = b.chanObs[j].reduce((s, m) => s + src.W_sens_m1.data[r * nMod + m], 0);
    assert.ok(w === 0 || allowed > 0, `Ws[${r},${j}] has no MaleCNS support`);
    assert.ok(Math.abs(w) <= allowed + 1e-6, `Ws[${r},${j}] exceeds its MaleCNS weight`);
  }
  // m1 -> m2 is the brain.json weight times one common scale
  let scale = 0;
  for (let r = 0; r < k1; r++) for (let a = 0; a < EDGE_K; a++) {
    const j = b.edgeJ[r * EDGE_K + a];
    if (j < 0) break;
    const q = b.edgeW[r * EDGE_K + a] / src.W_m1_m2.data[r * k2 + j];
    scale ||= q;
    assert.ok(Math.abs(q / scale - 1) < 1e-5, 'm1->m2 weight is not the MaleCNS weight');
  }
  src.m1.forEach((n, r) => assert.equal(b.sign1[r], n.sign < 0 ? -1 : 1));
  src.m2.forEach((n, r) => assert.equal(b.sign2[r], n.sign < 0 ? -1 : 1));
  const dom = { pitch: ['wm'], yaw: ['wm'], thrust: ['wm'], grab: ['fl'], push: ['hl', 'ml'] };
  for (const a of b.acts) for (const j of a.js) {
    assert.ok(dom[a.name].some((d) => src.W_m2_motor.data[j * nDom + src.motorDomains.indexOf(d)] > 0),
      `${a.name} driven by m2 ${j}, which does not innervate it`);
  }
}

for (const p of [-1e9, -1, 0, 1, 1e9]) assert.ok(gain(p) > 0 && gain(p) <= 3 + 1e-9);

for (const encoder of ENCODERS) {
  const b = compileBrain(raw, { encoder });
  checkConstraints(b, raw);
  const sv = singularValues(b.Ws, k1, C.OBS);
  const r = matrixRank(b.Ws, k1, C.OBS);
  if (encoder !== 'shared') assert.equal(r, C.OBS);
  console.log(`${encoder.padEnd(10)} rank Ws=${r}  d(h1)/d(obs)=${jacobianRank(b, '_h1')}  d(h2)/d(obs)=${jacobianRank(b, '_h2')}` +
              `  singular values ${sv[0].toFixed(2)}..${sv[25].toExponential(1)}`);
}

// forward() and a bound policy must be the same function
{
  const b = compileBrain(raw), rng = makeRng(3), p = initParams(b, rng), fn = bindParams(b, p);
  for (let t = 0; t < 200; t++) {
    const x = Float64Array.from({ length: C.OBS }, () => 2 * rng() - 1);
    assert.deepEqual(fn(x, new Float64Array(C.ACT)), forward(b, p, x, new Float64Array(C.ACT)));
  }
  const pr = b.prune;
  console.log(`forward == bindParams on 200 inputs; ${pr.liveEdges} edges keep ${(100 * pr.keptFraction).toFixed(1)}% of m1->m2 weight`);
}

// analytic gradients against central differences, for the brain and the MLP
for (const kind of ['cns', 'mlp-matched']) {
  const B = makeBrain(kind, raw), rng = makeRng(8), L = B.learner(), p = B.initParams(rng);
  for (let q = 0; q < p.length; q++) p[q] += (rng() - 0.5) * 0.2;
  const x = Float64Array.from({ length: C.OBS }, () => 2 * rng() - 1), dz = Float64Array.from({ length: C.ACT }, () => 2 * rng() - 1);
  const f = () => { L.setParams(p); const z = L.forward(x); let t = 0; for (let a = 0; a < C.ACT; a++) t += z[a] * dz[a]; return t; };
  f(); L.backward(dz);
  const g = new Float64Array(p.length); L.grad(p, g);
  let worst = 0;
  for (let q = 0; q < p.length; q++) {
    const keep = p[q], h = 1e-5;
    p[q] = keep + h; const up = f(); p[q] = keep - h; const dn = f(); p[q] = keep;
    worst = Math.max(worst, Math.abs(g[q] - (up - dn) / (2 * h)));
  }
  assert.ok(worst < 1e-6, `${kind} gradient off by ${worst}`);
  f();
  const a = B.squash(L.forward(x), new Float64Array(C.ACT)), c = B.forward(p, x, new Float64Array(C.ACT));
  assert.deepEqual(a, c);
  console.log(`${kind}: all ${p.length} gradients match finite differences (worst ${worst.toExponential(1)})`);
}

const degree = (W, axis, where = () => true) => {
  const [n, m] = W.shape, d = new Array(axis ? m : n).fill(0);
  for (let r = 0; r < n; r++) for (let c = 0; c < m; c++) if (W.data[r * m + c] > 0 && where(r, c)) d[axis ? c : r]++;
  return d;
};
const sorted = (a) => Array.from(a).filter((v) => v > 0).sort((x, y) => x - y);
const base = compileBrain(raw);
const prunedIn = (b, sign) => {
  const d = new Array(k2).fill(0);
  for (let r = 0; r < k1; r++) for (let a = 0; a < EDGE_K; a++) {
    const j = b.edgeJ[r * EDGE_K + a];
    if (j >= 0 && b.sign1[r] === sign) d[j]++;
  }
  return d;
};
for (const seed of seeds) {
  const sh = shuffleBrainRaw(raw, seed), b = compileBrain(sh);
  for (const k of ['W_sens_m1', 'W_m1_m2', 'W_m2_motor']) {
    assert.deepEqual(degree(sh[k], 0), degree(raw[k], 0), `${k} out-degree`);
    assert.deepEqual(degree(sh[k], 1), degree(raw[k], 1), `${k} in-degree`);
    assert.deepEqual(sorted(sh[k].data), sorted(raw[k].data), `${k} weights`);
  }
  for (const s of [-1, 1]) {
    assert.deepEqual(degree(sh.W_m1_m2, 1, (r) => raw.m1[r].sign === s), degree(raw.W_m1_m2, 1, (r) => raw.m1[r].sign === s));
    assert.deepEqual(prunedIn(b, s), prunedIn(base, s), 'pruned in-degree by polarity');
    b.acts.forEach((a, n) => assert.equal(
      a.js.filter((j) => b.sign2[j] === s).length, base.acts[n].js.filter((j) => base.sign2[j] === s).length,
      `${a.name} drivers of sign ${s}`));
  }
  assert.deepEqual([sh.m1, sh.m2], [raw.m1, raw.m2]);
  assert.equal(b.nParams, base.nParams);
  assert.equal(b.prune.keptFraction.toFixed(9), base.prune.keptFraction.toFixed(9));
  assert.equal(JSON.stringify(shuffleBrainRaw(raw, seed)), JSON.stringify(sh), 'shuffle is deterministic');
  checkConstraints(b, sh);
  const q = sh.shuffle, pc = (x) => `${(100 * x.movedFraction).toFixed(0)}%`;
  console.log(`shuffle ${seed}: all invariants hold; edges moved m1->m2 ${pc(q.m1m2)} (${q.m1m2.frozenTies} tied edges fixed), ` +
              `senses->m1 ${pc(q.sens)}, m2->motor ${pc(q.motor)}; rank Ws=${matrixRank(b.Ws, k1, C.OBS)}`);
}
assert.equal(JSON.stringify(raw), frozen, 'the input brain was modified');
console.log('all checks passed');
