// Development only. Fit the existing network to an observation-only teacher.
// No expert action, planner, clock or additional input at inference.
import { writeFileSync } from 'node:fs';
import { makeBrain, KINDS } from '../src/factory.js';
import { makeEnv, makeRng, observe, reset, runEpisode, step } from '../src/sim.js';
import { makeAdam } from '../src/ppo.js';
import { ACT, EPISODE_STEPS } from '../src/config.js';
import { loadBrainJSON, brainSha256 } from './brainfile.mjs';
import { checkBanks, startSeed } from './evalkit.mjs';
import { makeAnalyticPolicy } from './analytic_baseline.mjs';

const [kind, seedArg, out, mode = 'clone', offsetArg = '0'] = process.argv.slice(2);
const offset = Number(offsetArg);
if (![0,51200].includes(offset)) throw Error("Invalid demonstration offset");
const seed = Number(seedArg), rule = 'hoop-v2';
if (!KINDS.includes(kind) || ![2,3,4,5,6,7].includes(seed) && !(Number.isInteger(seed) && seed >= 41 && seed <= 50) || !out || !['clone','aggregate'].includes(mode)) {
  throw Error('usage: node tools/imitate.mjs KIND SEED OUTPUT [clone|aggregate]');
}
const graph = loadBrainJSON(), brain = makeBrain(kind, graph, {shuffleSeed: seed});
const teacher = makeAnalyticPolicy({rule}), rng = makeRng(seed);
const params = brain.initParams(rng), learner = brain.learner(), adam = makeAdam(params.length);
const env = makeEnv(makeRng(0),rule), act = new Float64Array(ACT), expert = new Float64Array(ACT);
const examples = [], shots = [];
const base = startSeed((Math.imul(seed, 0x9e3779b1) ^ 0x5bd1e995) >>> 0, offset);
const validation = 4242, episodes = 100, batch = 64, rounds = 12, updates = 250;
checkBanks([[base, 512], [validation, episodes], [4343,500]]);
let starts = 0;
function collect(count, student) {
  for (let i = 0; i < count; i++) {
    reset(env, makeRng(startSeed(base, starts++)));
    for (let k = 0; k < EPISODE_STEPS; k++) {
      const obs = observe(env).slice();
      teacher(obs,expert);
      const release = env.holding && expert[3] < 0;
      const example = {obs, target: expert.slice(), release};
      (release ? shots : examples).push(example);
      if (student) student(obs,act);
      const done = step(env, student ? act : expert);
      if (done || env.shots) break;
    }
  }
}

const dz = new Float64Array(ACT), grad = new Float64Array(params.length);
function update(lr) {
  learner.setParams(params);
  for (let i = 0; i < batch; i++) {
    // One decision per trajectory releases. Sample it explicitly to avoid
    // overwhelming the classifier with "keep holding" labels.
    const pool = i < 8 ? shots : examples;
    const {obs, target, release} = pool[Math.floor(rng()*pool.length)];
    const z = learner.forward(obs);
    brain.squash(z,act);
    for (let a = 0; a < ACT; a++) {
      // Cross-entropy derivative on tanh drives. Map unit-interval
      // actuators to the same coordinates as the signed ones.
      const scale = brain.brain && (a === 2 || a === 4) ? 2 : 1;
      dz[a] = scale * (act[a]-target[a]) / batch;
    }
    if (release) dz[0] = dz[1] = dz[2] = 0;
    else dz[4] = 0;
    learner.backward(dz);
  }
  learner.grad(params,grad);
  adam(params,grad,lr,0.5);
}

const curve = [];
let best;
collect(128, null);
for (let r = 1; r <= rounds; r++) {
  if (mode === 'aggregate' && r > 1) collect(24,brain.bindParams(params));
  for (let i = 0; i < updates; i++) update(0.003 * (1 - 0.9 * ((r-1)*updates+i)/(rounds*updates)));
  const fn = brain.bindParams(params);
  let makes = 0, pickups = 0, releases = 0, reward = 0;
  for (let i = 0; i < episodes; i++) {
    const result = runEpisode(env, fn, makeRng(startSeed(validation,i)));
    makes += +result.scored;
    pickups += +result.pickup;
    releases += result.shots;
    reward += result.reward / episodes;
  }
  const point = {iter:r*updates, makes, pickups, releases, reward};
  console.log(kind, seed, point.iter, makes, pickups, releases, reward.toFixed(1));
  curve.push(point);
  if (!best || makes > best.validation.makes || (makes === best.validation.makes && reward > best.validation.reward)) {
    best = { params:Array.from(params), validation:{rule,seed:validation,episodes,...point} };
  }
}
writeFileSync(out, JSON.stringify({ kind, seed, rule, opt:mode, ...best, curve, trainingStarts:{seed:base,episodes:starts},
  brainSha256:brainSha256(), nParams:params.length, hid:brain.hid, shuffle:brain.brain?.shuffle, encoder:brain.brain?.encoder,
  inputMode:brain.brain?.inputMode, teacher:'analytic', batch, rounds, updates }), {flag:'wx'});
