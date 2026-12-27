// Reproduce selection and deterministic validation makes on the fixed development bank.
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { join } from 'node:path';
import { makeEnv, makeRng, runEpisode } from '../src/sim.js';
import { brainOptions, makeBrain } from '../src/factory.js';
import { loadBrainJSON, brainSha256 } from './brainfile.mjs';
import { checkBanks, startSeed } from './evalkit.mjs';
import { loadSolverStart } from './solver_start.mjs';

const dir = process.argv[2];
const load = name => JSON.parse(readFileSync(join(dir, name + '.json')));
const graph = loadBrainJSON(), hash = brainSha256(), timing = load('timing');
const summary = load('summary');
assert.equal(timing.nice, 19);
assert.equal(summary.length, 18);
const n = timing.iters, validation = 4242, rule = 'hoop-v2';
const env = makeEnv(makeRng(0),rule);
for (const seed of [5,6,7]) for (const arm of ['cns','cns-shuffled','mlp-matched']) {
  const base = (Math.imul(seed, 0x9e3779b1) ^ 0x5bd1e995) >>> 0;
  for (const method of ['C','D']) {
    const w = load(`${method}-${seed}-${arm}`);
    assert.ok(!('heldOut' in w));
    assert.equal(w.kind,arm);
    assert.equal(w.seed,seed);
    assert.equal(w.rule,rule);
    assert.equal(w.brainSha256,hash);
    assert.equal(w.opt,'ppo');
    assert.equal(w.search.iters,n);
    assert.equal(w.search.episodes,32);
    assert.equal(w.search.requireHeight,false);
    assert.equal(w.search.curriculum,0);
    assert.deepEqual(w.trainingStarts, {seed:base,episodes:n*32});
    assert.equal(w.validation.seed,validation);
    assert.equal(w.validation.episodes,100);
    if (arm==='cns-shuffled') assert.equal(w.shuffle.seed,seed);
    const brain = makeBrain(arm,graph,brainOptions(w));
    const candidates = [...w.curve];
    if (method==='D') {
      const init = loadSolverStart(load(`B1-${seed}-${arm}`),brain,hash,seed,validation,100);
      assert.deepEqual(init.trainingStarts,{seed:startSeed(base,51200),episodes:128 + 11*24});
      checkBanks([[base,n*32],[init.trainingStarts.seed,128 + 11*24],[validation,100]]);
      assert.deepEqual(w.solverStart.validation,init.validation);
      candidates.unshift({...init.validation,iter:0});
    } else assert.equal(w.solverStart,undefined);
    const best = candidates.sort((a,b)=>b.makes-a.makes || b.reward-a.reward || a.iter-b.iter)[0];
    // Cold start step 0 is absent from the curve. Check it separately if retained.
    if (method==='D' || w.validation.iter!==0) assert.equal(w.validation.iter,best.iter);
    const fn = brain.bindParams(Float64Array.from(w.params));
    let makes=0, reward=0;
    for (let i=0; i<100; i++) {
      const ep = runEpisode(env,fn,makeRng(startSeed(validation,i)));
      makes += Number(ep.scored);
      reward += ep.reward;
    }
    const row = summary.find(r=>r.method===method && r.arm===arm && r.seed===seed);
    assert.deepEqual(row.validation,w.validation);
    assert.deepEqual(row.curve,w.curve.map(r=>r.makes));
    assert.equal(makes,w.validation.makes);
    assert.equal(reward/100,w.validation.reward);
    console.log(method,arm,seed,makes);
  }
}
