// scratch: ms/iteration for each brain, to size the sweep budget.
import * as C from '../src/config.js';
import { makeEnv, makeRng, runEpisode } from '../src/sim.js';
import { makeCEM, trainIteration } from '../src/cem.js';
import { makeBrain } from '../src/factory.js';
import { loadBrainJSON } from './brainfile.mjs';

const kind = process.argv[2] || 'mlp';
const iters = Number(process.argv[3] || 20);
const brain = makeBrain(kind, kind === 'cns' ? loadBrainJSON() : null);
const rng = makeRng(12345);
const envs = Array.from({ length: 48 }, () => makeEnv(makeRng(0)));
const epRngs = envs.map(() => makeRng(0));
const evaluate = (params) => {
  const fn = brain.bindParams(params);
  const r = runEpisode(envs[0], fn, epRngs[0]);
  return { reward: r.reward, scored: r.scored };
};
const cem = makeCEM(rng, brain, { pop: 48 });
const t0 = Date.now();
for (let i = 0; i < iters; i++) trainIteration(cem, evaluate);
const el = (Date.now() - t0) / 1000;
console.log(`${kind}: ${iters} iters in ${el.toFixed(2)}s  -> ${(el / iters * 1000).toFixed(0)} ms/iter  ` +
            `=> 3000 iters = ${(el / iters * 3000 / 60).toFixed(1)} min   lastMeanReward=${cem.lastMeanReward.toFixed(2)}`);
