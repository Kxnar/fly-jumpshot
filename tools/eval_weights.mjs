// Score a trained weights file on a fixed set of starts.
//
//   node tools/eval_weights.mjs weights.json [--eval 200] [--eval-seed 77777]
//        [--rule legacy|hoop] [--brain-file brain.json] [--save copy.json] [--allow-locked]
//
// --save writes the file back out with this result as its held-out score.

import { readFileSync, writeFileSync } from 'node:fs';
import { weightsRule } from '../src/rule.js';
import { makeEnv, makeRng, runEpisode } from '../src/sim.js';
import { brainOptions, makeBrain } from '../src/factory.js';
import { loadBrainJSON, brainSha256, BRAIN_PATH } from './brainfile.mjs';
import { checkBanks, assertUnlockedSeed, startSeed, wilson } from './evalkit.mjs';

const opt = (name, dflt) => { const i = process.argv.indexOf(`--${name}`); return i < 0 ? dflt : process.argv[i + 1]; };
const has = (name) => process.argv.includes(`--${name}`);

const weightsPath = process.argv[2];
if (!weightsPath) throw new Error('usage: node tools/eval_weights.mjs <weights.json> [--eval 200] [--eval-seed 77777]');
const w = JSON.parse(readFileSync(weightsPath, 'utf8'));
const n = Number(opt('eval', 200)), seed = Number(opt('eval-seed', 77777));
assertUnlockedSeed(seed, has('allow-locked'));
const rule = weightsRule(w, opt('rule'));

// A replay may intentionally use validation starts, but never save them as held out.
const savePath = opt('save');
const prior = savePath ? [w.trainingStarts, w.validation].filter(Boolean) : [];
checkBanks([...prior.map((b) => [b.seed, b.episodes]), [seed, n]]);

const brainFile = opt('brain-file', BRAIN_PATH);
const needsBrain = w.kind !== 'mlp' && !(w.kind === 'mlp-matched' && Number.isInteger(w.hid));
let rawBrain = null;
let digest = null;
if (needsBrain) {
  digest = brainSha256(brainFile);
  if (w.brainSha256 && w.brainSha256 !== digest) {
    throw new Error(`brain.json SHA-256 mismatch: weights recorded ${w.brainSha256}, ${brainFile} has ${digest}`);
  }
  rawBrain = loadBrainJSON(brainFile);
}

const brain = makeBrain(w.kind, rawBrain, brainOptions(w));
if (brain.nParams !== w.params.length) {
  throw new Error(`weights have ${w.params.length} parameters, this brain takes ${brain.nParams}: wrong --brain-file?`);
}

const fn = brain.bindParams(Float64Array.from(w.params)), env = makeEnv(makeRng(0), rule);
let rewardSum = 0, makes = 0, pickups = 0, shotsSum = 0;
for (let e = 0; e < n; e++) {
  const r = runEpisode(env, fn, makeRng(startSeed(seed, e)));
  rewardSum += r.reward;
  makes += r.scored ? 1 : 0;
  pickups += r.pickup ? 1 : 0;
  shotsSum += r.shots;
}
const h = {
  rule,
  seed,
  episodes: n,
  makes,
  pickups,
  totalShots: shotsSum,
  reward: rewardSum / n,
  scored: makes / n,
  pickup: pickups / n,
  shots: shotsSum / n,
  ci95: wilson(makes, n),
  ...(digest ? { brainSha256: digest } : {}),
};
console.log(`${brain.name} rule=${rule} makes=${h.makes}/${n}\nscored ${(100 * h.scored).toFixed(1)}% [${h.ci95.map((v) => (100 * v).toFixed(1)).join(', ')}]` +
  `  pickup ${(100 * h.pickup).toFixed(1)}%  shots/ep ${h.shots.toFixed(2)}  return ${h.reward.toFixed(1)}  (N=${n}, seed ${seed})`);
if (savePath) {
  writeFileSync(savePath, JSON.stringify({ ...w, rule, heldOut: h, successRate: h.scored, pickupRate: h.pickup, shotsPerEpisode: h.shots }));
}
