// Replay the five-seed experiment in docs/SCORING.md. No checkpoint selection
// or training takes place here. Every model must pass preflight before testing.
//
// node tools/eval_scoring.mjs --brain-file brain-v2.json --dir out [--json report.json]

import assert from 'node:assert/strict';
import { createHash } from 'node:crypto';
import { readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';
import { parseArgs } from 'node:util';
import { SHOT_BONUS_CAP } from '../src/config.js';
import { makeBrain } from '../src/factory.js';
import { meanCI95, median, bootstrapMeanCI95, exactPairedPermutationTest } from '../src/stats.js';
import { makeRng } from '../src/sim.js';
import { makeAnalyticPolicy } from './analytic_baseline.mjs';
import { BRAIN_PATH } from './brainfile.mjs';
import { assertDisjoint, replay } from './evalkit.mjs';

const { values } = parseArgs({ options: {
  dir: { type: 'string', default: 'results/scoring' },
  'brain-file': { type: 'string', default: BRAIN_PATH },
  json: { type: 'string' },
} });
const seeds = [11, 12, 13, 14, 15];
const arms = ['cns', 'cns-shuffled', 'mlp', 'mlp-matched'];
const test = [610246, 5000];
const validation = [4242, 100], dev = [77777, 200];
const sha256 = (data) => createHash('sha256').update(data).digest('hex');
const data = readFileSync(values['brain-file']);
const brainHash = sha256(data);
assert.equal(brainHash, '3c819e6747ce6a6ec134063bcb0ee8970ece67991cfae92c2661b158a824b5c0',
  'Expected the v2 brain from c5d0e1d. Pass --brain-file with its path.');
const raw = JSON.parse(data);
const search = {
  episodes: 64, epochs: 4, minibatch: 512, lr: 0.003, lrFinal: 0.003 * 0.1,
  criticLr: 0.001, logStd: -0.5, gamma: 0.99, lambda: 0.95, entropy: 0, targetKl: 0.03, iters: 400,
};
const budget = search.episodes * search.iters;
const streams = [validation, dev, [31337, 1000], [888888, 1000], [900001, 10000]];
for (const seed of seeds) {
  // Same start stream as train.mjs. Also exclude the PPO noise stream, with
  // room for initialization plus 10 draws for action noise and 4 for
  // minibatch shuffles per step, even at 140 steps per episode.
  const train = [(Math.imul(seed, 0x9e3779b1) ^ 0x5bd1e995) >>> 0, budget];
  assertDisjoint(train, streams);
  streams.push(train);
  assertDisjoint(test, [[seed, 8_500_000]]);
}
assertDisjoint(test, streams);
assert.equal(SHOT_BONUS_CAP, 1);

function load(kind, seed) {
  const path = join(values.dir, `${kind}-s${seed}.json`);
  const w = JSON.parse(readFileSync(path));
  const brain = makeBrain(kind, raw, { shuffleSeed: seed });
  assert.deepEqual([w.kind, w.seed, w.opt, w.iters, w.episodesRun, w.shotBonusCap],
    [kind, seed, 'ppo', 400, budget, 1], path);
  assert.deepEqual(w.search, search, path);
  assert.deepEqual([w.validation.seed, w.validation.episodes], validation, path);
  assert.deepEqual([w.heldOut.seed, w.heldOut.episodes], dev, path);
  assert.deepEqual(w.curve.map(p => p.iter), Array.from({ length: 20 }, (_, i) => (i + 1) * 20), path);
  assert.equal(w.shuffle?.seed, kind === 'cns-shuffled' ? seed : undefined, path);
  if (brain.brain) {
    assert.deepEqual([w.inputMode, w.encoder, w.wsRank, w.dropM2], ['modality', 'tuned', 26, undefined], path);
  }
  assert.equal(w.nParams, brain.nParams, path);
  assert(w.params.length === brain.nParams && w.params.every(Number.isFinite), path);
  const policy = brain.bindParams(Float64Array.from(w.params));
  const check = replay(policy, validation);
  assert.equal(check.rate, w.validation.scored, path);
  assert(Math.abs(check.meanReturn - w.validation.reward) < 1e-8, path);
  return { kind, seed, policy, params: w.nParams, iter: w.validation.iter,
    trainSeconds: w.trainSeconds, paramsHash: sha256(JSON.stringify(w.params)) };
}

const models = arms.flatMap(kind => seeds.map(seed => load(kind, seed)));
for (const seed of seeds) {
  const brain = makeBrain('cns', raw);
  const policy = brain.bindParams(brain.initParams(makeRng(seed)));
  models.push({ kind: 'untrained', seed, policy, params: brain.nParams });
}
models.push({ kind: 'analytic', seed: null, policy: makeAnalyticPolicy(), params: 0 });

const pct = v => (v * 100).toFixed(2) + '%';
const interval = ci => ci.map(pct).join(' to ');
console.log(`Test stream ${test[0]} · 95% Wilson intervals per start`);
console.log('| Controller | Seed | Makes / starts | Score | 95% CI | Clean / starts | Clean at step end | Mean abs. Δ offset (m) | Release median [min, max] (m) | ≥4 m / makes | Makes / releases | Per release | Pickup | Shots/ep | Kept iter | Train s |');
console.log('|---|' + '---:|'.repeat(15));
const rows = models.map(({ policy, ...model }) => {
  const r = replay(policy, test);
  const d = r.release;
  const cells = [model.kind, model.seed ?? '–', `${r.makes} / ${r.starts}`, pct(r.rate), interval(r.ci95),
    `${r.clean} (${pct(r.cleanRate)})`, r.endClean, r.meanAbsOffsetDelta?.toFixed(3) ?? '–',
    d ? `${d.median.toFixed(3)} [${d.min.toFixed(3)}, ${d.max.toFixed(3)}]` : '–',
    d ? `${d.fromRange}/${r.makes} (${pct(d.shareFromRange)})` : '–',
    r.releases ? `${r.makes} / ${r.releases}` : '–', r.releases ? pct(r.perRelease) : '–',
    pct(r.pickups / r.starts), (r.releases / r.starts).toFixed(3), model.iter ?? '–',
    model.trainSeconds?.toFixed(1) ?? '–'];
  console.log('| ' + cells.join(' | ') + ' |');
  return { ...model, ...r };
});

// Independent units here are training seeds. All models see the same starts.
// Report the untruncated t interval so a wide interval remains visible.
function estimate(xs) {
  const { mean, sd, lo, hi } = meanCI95(xs);
  const boot = bootstrapMeanCI95(xs);
  return { mean, sd, median: median(xs), ci95: [lo, hi], percentile95: [boot.lo, boot.hi] };
}
const rates = kind => rows.filter(r => r.kind === kind).map(r => r.rate);
const summary = Object.fromEntries(arms.map(arm => [arm, estimate(rates(arm))]));
const shuffled = rates('cns-shuffled');
summary.pairedDifference = estimate(rates('cns').map((r, i) => r - shuffled[i]));
console.log('\nMean and 95% t interval over five training seeds. Difference is real minus shuffled.');
for (const [name, r] of Object.entries(summary)) {
  console.log(`${name}: ${pct(r.mean)} (${interval(r.ci95)})`);
}
const paired = exactPairedPermutationTest(rates('cns'), shuffled);
console.log(`Paired two-sided sign-flip test: p=${paired.pValue} (${paired.nPerm} permutations)`);
if (values.json) {
  const report = { node: process.version, brainHash, testSeed: test[0], starts: test[1], seeds, search, rows, summary, paired };
  writeFileSync(values.json, JSON.stringify(report, null, 2) + '\n');
}
