// Recreate the early moments of the archived, unassisted seed 50 run.
// All rates here are for development. Never import the final bank.
import assert from 'node:assert/strict';
import { readFileSync, writeFileSync } from 'node:fs';
import { gunzipSync } from 'node:zlib';
import { join } from 'node:path';
import { makePPO, ppoIteration } from '../src/ppo.js';
import { makeEnv, makeRng, runEpisode } from '../src/sim.js';
import { makeBrain } from '../src/factory.js';
import { loadBrainJSON } from './brainfile.mjs';
import { startSeed } from './evalkit.mjs';

const [mode, dir] = process.argv.slice(2);
const brain = makeBrain('cns', loadBrainJSON());
const rule = 'hoop-v2';
function archived(name) {
  return JSON.parse(gunzipSync(readFileSync('results/confirmation/'+name+'-cns.json.gz')));
}

function measure(params, base, count) {
  const policy = brain.bindParams(params), env = makeEnv(null, rule);
  let makes = 0, pickups = 0, throws = 0;
  for (let i = 0; i < count; i++) {
    const ep = runEpisode(env, policy, makeRng(startSeed(base,i)));
    makes += +ep.scored;
    pickups += +ep.pickup;
    throws += +(ep.shots > 0);
  }
  return { makes, pickups, throws, count };
}

const save = (name, data) => writeFileSync(join(dir, name+'.json'), JSON.stringify(data), {flag:'wx'});
const dev = 2921081792;
if (mode === 'early') {
  const w = archived('C-50');
  const ppo = makePPO(makeRng(w.seed), brain, {...w.search, rule});
  const stages = [];
  for (let i = 0; i <= 180; i++) {
    if (i) ppoIteration(ppo, e => makeRng(startSeed(w.trainingStarts.seed,e)));
    if (i%20) continue;
    const data = measure(ppo.mean,4242,100);
    console.log(i,data);
    if (i) {
      const ref = w.curve[i/20-1];
      assert.equal(data.makes, ref.makes);
      assert.equal(data.pickups, Math.round(100*ref.pickup));
    }
    if ([0,120,140,180].includes(i)) stages.push({iter:i,params:[...ppo.mean],...measure(ppo.mean,dev,500)});
  }
  save('early', stages);
} else if (mode === 'screen') {
  const results = [];
  for (const method of ['C','D']) for (let seed=41; seed<=50; seed++) {
    const name = method+'-'+seed;
    const w = archived(name);
    if (w.validation.makes < 80) continue;
    const stats = measure(w.params,dev,500);
    console.log(name, stats);
    results.push({name,...stats});
  }
  save('screen',results);
} else if (mode === 'polish') {
  // Accept small parameter nudges on paired practice shots. The distance
  // at the descending crossing gives some signal even when both shots miss.
  const trial = Number(process.argv[4]);
  assert.ok([1,2,3].includes(trial));
  const rng = makeRng(47+trial);
  const w = archived('C-50');
  const env = makeEnv(null,rule);
  function loss(params, first) {
    const fn = brain.bindParams(params);
    let total = 0;
    for (let i=first; i<first+32; i++) {
      const r = runEpisode(env,fn,makeRng(startSeed(1908860800,i)));
      const gap = Math.min(env.crossing?.offset ?? env.release?.miss ?? 2, 2);
      total += (r.scored ? 0 : 0.4) + gap*gap;
    }
    return total;
  }
  let params = Float64Array.from(w.params);
  for (let i=0; i<800; i++) {
    const candidate = params.slice();
    const scale = (0.2 + 0.8*rng()) * (1-0.75*i/800);
    if (trial === 1 || rng()<0.25) {
      const j = Math.floor(36*rng());
      candidate[j<26 ? j : brain.brain.oAg+j-26] += (2*rng()-1)*0.035*scale;
    } else {
      const sigma = trial === 2 ? 0.001 : 0.003;
      for (let j=0; j<params.length; j++) candidate[j] += (2*rng()-1)*sigma*scale;
    }
    const first = ((trial-1)*800+i)*32;
    if (loss(candidate,first)<loss(params,first)) params = candidate;
    if ((i+1)%100 === 0) {
      const stats = measure(params,dev,500);
      console.log(trial,i+1,stats);
      save('polish-'+trial+'-'+(i+1),{trial,updates:i+1,params:[...params],...stats});
    }
  }
} else if (mode === 'select') {
  const load = name => JSON.parse(readFileSync(join(dir,name+'.json')));
  const screen = load('screen');
  const best = screen.slice().sort((a,b) => b.makes-a.makes)[0];
  assert.equal(best.name,'C-50');
  const w = archived(best.name);
  const candidates = [{trial:0,updates:0,params:w.params,...best}];
  for (let trial=1; trial<=3; trial++) {
    for (let i=100; i<=800; i+=100) candidates.push(load('polish-'+trial+'-'+i));
  }
  // Stable ordering favours the unchanged parent on ties.
  const winner = candidates.slice().sort((a,b) => b.makes-a.makes)[0];
  const stages = [...load('early'),{iter:w.validation.iter,...winner}];
  save('fly',{kind:'cns',rule,seed:50,brainSha256:w.brainSha256,dev,stages});
  save('selection',{screen,practice:candidates.map(({trial,updates,makes}) => ({trial,updates,makes})),
    selected:{trial:winner.trial,updates:winner.updates,makes:winner.makes}});
} else throw Error('usage: node tools/practice.mjs early|screen|polish|select DIRECTORY [TRIAL]');
