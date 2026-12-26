// Score a trained weights file on a fixed set of starts.
//
//   node tools/eval_weights.mjs weights.json [--eval 200] [--eval-seed 77777]
//        [--rule legacy|hoop] [--brain-file brain.json] [--save copy.json]
//
// --save writes the file back out with this result as its held-out score.

import { readFileSync, writeFileSync } from 'node:fs';
import { weightsRule } from '../src/rule.js';
import { makeEnv, makeRng, runEpisode } from '../src/sim.js';
import { brainOptions, makeBrain } from '../src/factory.js';
import { loadBrainJSON, BRAIN_PATH } from './brainfile.mjs';
import { checkBanks, startSeed, wilson } from './evalkit.mjs';

const opt = (name, dflt) => { const i = process.argv.indexOf(`--${name}`); return i < 0 ? dflt : process.argv[i + 1]; };
const w = JSON.parse(readFileSync(process.argv[2]));
const n = Number(opt('eval', 200)), seed = Number(opt('eval-seed', 77777));
const rule = weightsRule(w, opt('rule'));
// A replay may intentionally use validation starts, but never save them as held out.
const prior = opt('save') ? [w.trainingStarts, w.validation].filter(Boolean) : [];
checkBanks([...prior.map(b => [b.seed, b.episodes]), [seed, n]]);
const brain = makeBrain(w.kind, w.kind === 'mlp' ? null : loadBrainJSON(opt('brain-file', BRAIN_PATH)),
  brainOptions(w));
if (brain.nParams !== w.params.length) {
  throw new Error(`weights have ${w.params.length} parameters, this brain takes ${brain.nParams}: wrong --brain-file?`);
}

const fn = brain.bindParams(Float64Array.from(w.params)), env = makeEnv(makeRng(0), rule);
const h = { rule, seed, episodes: n, reward: 0, makes: 0, pickup: 0, shots: 0 };
for (let e = 0; e < n; e++) {
  const r = runEpisode(env, fn, makeRng(startSeed(seed, e)));
  h.reward += r.reward / n; h.makes += Number(r.scored); h.pickup += Number(r.pickup); h.shots += r.shots;
}
h.scored = h.makes / n; h.pickup /= n; h.shots /= n;
h.ci95 = wilson(h.makes, n);
console.log(`${brain.name} rule=${rule} makes=${h.makes}/${n}\nscored ${(100 * h.scored).toFixed(1)}% [${h.ci95.map((v) => (100 * v).toFixed(1)).join(', ')}]` +
  `  pickup ${(100 * h.pickup).toFixed(1)}%  shots/ep ${h.shots.toFixed(2)}  return ${h.reward.toFixed(1)}  (N=${n}, seed ${seed})`);
if (opt('save')) {
  writeFileSync(opt('save'), JSON.stringify({ ...w, rule, heldOut: h, successRate: h.scored, pickupRate: h.pickup, shotsPerEpisode: h.shots }));
}
