// Default is offline verification. The only bank generation is behind --evaluate-once.
import assert from 'node:assert/strict';
import { createHash } from 'node:crypto';
import { execFileSync } from 'node:child_process';
import { existsSync, readFileSync, writeFileSync } from 'node:fs';
import { gunzipSync } from 'node:zlib';
import { makeBrain, brainOptions } from '../src/factory.js';
import { makeEnv, makeRng, observe, reset, step, runEpisode } from '../src/sim.js';
import { ACT, EPISODE_STEPS } from '../src/config.js';
import { makeAnalyticPolicy } from './analytic_baseline.mjs';
import { loadBrainJSON, brainSha256 } from './brainfile.mjs';
import { report, arms, seeds } from './confirmation_stats.mjs';

const dir = 'results/confirmation';
const read = name => JSON.parse(readFileSync(`${dir}/${name}.json`));
const save = (name,obj) => writeFileSync(`${dir}/${name}.json`,JSON.stringify(obj,null,2)+'\n',{flag:'wx'});
const hash = data => createHash('sha256').update(data).digest('hex');
const manifest = read('manifest');
assert.equal(manifest.graph,brainSha256());
assert.equal(manifest.rule,'hoop-v2');
assert.equal(manifest.bank,1847362051);
assert.equal(manifest.episodes,500);
assert.deepEqual(manifest.methods,manifest.methods.length === 2 ? ['C','D'] : ['C']);
const expected = manifest.methods.flatMap(m=>arms.flatMap(a=>seeds.map(s=>`${m}-${s}-${a}`)));
assert.deepEqual(manifest.checkpoints.map(c=>c.name),expected);
const graph = loadBrainJSON();
const policies = new Map();
for (const {name,sha256} of manifest.checkpoints) {
  const bytes = gunzipSync(readFileSync(`${dir}/${name}.json.gz`));
  assert.equal(hash(bytes),sha256);
  const w = JSON.parse(bytes);
  assert.equal(name,`${w.solverStart ? 'D' : 'C'}-${w.seed}-${w.kind}`);
  assert.equal(w.rule,manifest.rule);
  assert.equal(w.brainSha256,manifest.graph);
  policies.set(name,w);
}

function compile(w) {
  const brain = makeBrain(w.kind,graph,brainOptions(w));
  assert.equal(w.params.length,brain.nParams);
  return [brain,Float64Array.from(w.params)];
}

const audit = arms.map(a=>'C-41-'+a);
function digest(actions) {
  return hash(JSON.stringify(actions.map(x=>Math.round(x*1e8))));
}

function evaluate() {
  const git = (...args) => execFileSync('git',args,{encoding:'utf8'}).trim();
  assert.equal(git('status','--porcelain'),'');
  assert.equal(git('diff',manifest.evaluatorRevision,'--','src','tools','brain.json'),'');
  assert.equal(hash(readFileSync('src/sim.js')),manifest.simulator);
  for (const [file,expectedHash] of Object.entries(manifest.trainingInputs)) {
    assert.equal(hash(readFileSync(file)), expectedHash, file);
  }
  assert.equal(process.version,manifest.node);
  assert.ok(!Object.keys(process.env).some(k=>k.startsWith('FLY_')));
  assert.equal(git('ls-files',dir+'/manifest.json'),dir+'/manifest.json');
  assert.ok(!existsSync(dir+'/outcomes.json') && !existsSync(dir+'/opened.json'));
  const fns = new Map();
  for (const [name,w] of policies) {
    const [brain,p] = compile(w);
    fns.set(name,brain.bindParams(p));
  }
  fns.set('analytic',makeAnalyticPolicy({rule:manifest.rule}));
  save('opened',{frozenRevision:git('rev-parse','HEAD'),manifestHash:hash(readFileSync(dir+'/manifest.json'))});
  const stream = makeRng(manifest.bank);
  const draws = Array.from({length:manifest.episodes},()=>Array.from({length:6},()=>stream()));
  const replay = { starts:draws.slice(0,10), checks:{} };
  const outcomes = {};
  for (const [name,fn] of fns) {
    const env = makeEnv(null,manifest.rule);
    let bits = '';
    if (audit.includes(name)) replay.checks[name] = [];
    for (let i=0; i<draws.length; i++) {
      const record = replay.checks[name] && i<10;
      const actions = [];
      let j = 0;
      const result = runEpisode(env,record ? (obs,a)=>{fn(obs,a); actions.push(...a);} : fn,()=>draws[i][j++]);
      assert.equal(j,6);
      bits += result.scored ? '1' : '0';
      if (record) replay.checks[name].push({steps:env.k, actions:digest(actions)});
    }
    outcomes[name] = bits;
  }
  save('outcomes',outcomes);
  save('replay',replay);
  save('summary',report(outcomes,manifest.methods));
}

// Independent step-by-step path. Use only the saved audit prefix, no RNG.
function replayPrefix(outcomes) {
  const {starts,checks} = read('replay');
  assert.equal(starts.length,10);
  for (const name of audit) {
    const [brain,p] = compile(policies.get(name));
    for (const [i,draws] of starts.entries()) {
      let j=0;
      const env = reset(makeEnv(()=>draws[j++],manifest.rule));
      const act = new Float64Array(ACT), actions = [];
      for (;;) {
        if (env.k < EPISODE_STEPS) {
          brain.forward(p,observe(env),act);
          actions.push(...act);
        }
        if (step(env,act)) break;
      }
      assert.deepEqual({steps:env.k, actions:digest(actions)},checks[name][i]);
      assert.equal(Number(env.scored),Number(outcomes[name][i]));
    }
  }
  console.log('Matched 30 saved trajectories.');
}

const mode = process.argv[2];
if (mode === '--evaluate-once') evaluate();
else if (mode !== undefined && mode !== '--replay-prefix') throw Error('Unknown mode');
const outcomes = read('outcomes');
assert.equal(read('opened').manifestHash, hash(readFileSync(dir+'/manifest.json')));
assert.deepEqual(report(outcomes,manifest.methods), read('summary'));
if (mode === '--replay-prefix') replayPrefix(outcomes);
console.log('Verified',policies.size,'policy hashes and archived counts.');
