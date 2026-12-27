// Default verification is offline, without generating any starts.
import assert from 'node:assert/strict';
import { createHash } from 'node:crypto';
import { existsSync, readFileSync, writeFileSync } from 'node:fs';
import { execFileSync } from 'node:child_process';
import { makeBrain } from '../src/factory.js';
import { makeEnv, makeRng, runEpisode } from '../src/sim.js';
import { loadBrainJSON } from './brainfile.mjs';
import { overlaps, startSeed } from './evalkit.mjs';

const hash = file => createHash('sha256').update(readFileSync(file)).digest('hex');
const read = file => JSON.parse(readFileSync(file));
const manifest = read('results/confirmation/manifest.json');
for (const [file,digest] of Object.entries(manifest.trainingInputs)) assert.equal(hash(file),digest,file);
const file = 'web/fly.json', score = 'results/fly/score.json';
const fly = read(file), winner = fly.stages.at(-1);
assert.equal(fly.brainSha256, manifest.graph);
assert.equal(fly.kind,'cns');
assert.equal(fly.rule,'hoop-v2');
assert.deepEqual(read('results/fly/selection.json').selected,
  {trial:winner.trial,updates:winner.updates,makes:winner.makes});
const brain = makeBrain('cns',loadBrainJSON());
for (const stage of fly.stages) {
  assert.equal(stage.params.length,brain.nParams);
  assert.ok(stage.params.every(Number.isFinite));
}

// Inverse of the reset stream increment modulo 2^32. Positions count
// draws before the next reset. Compare intervals without sampling them.
const pos = seed => Math.imul(seed,3696798301) >>> 0;
assert.equal(pos(0x6d2b79f5),1);
const bank = [2417760064,500];
const prior = [4242,4343,900001,1847362051,77123501,731946217,888888,610246,
  77777,31337,20260904,1044,754982592].map(seed => [seed,10000]);
for (const s of [...Array(51).keys(),12345]) {
  prior.push([(Math.imul(s,0x9e3779b1)^0x5bd1e995)>>>0,1000000]);
}
for (const s of [1,2,3,4,5,6,7,11,12,13,14,15,21,22,23,24,25,41,42,43,44,45,46,47,48,49,50,12345]) {
  prior.push([s,18500000]); // also exclude initialization and PPO noise
}
prior.push([1908860800,3*800*32],[fly.dev,500]);
assert.equal(pos(bank[0]),4289000000);
for (const range of prior) {
  assert.ok(!overlaps(bank,range));
  assert.ok(pos(range[0])+6*range[1] <= pos(bank[0]));
}

if (process.argv[2] === '--score-once') {
  assert.equal(process.version,manifest.node);
  assert.ok(!existsSync(score));
  const git = (...args) => execFileSync('git',args,{encoding:'utf8'}).trim();
  assert.equal(git('status','--porcelain'),'');
  assert.equal(git('ls-files',file),file);
  const selection = git('rev-parse','HEAD');
  const fn = brain.bindParams(winner.params), env = makeEnv(null,fly.rule);
  let outcomes = '';
  for (let i=0; i<bank[1]; i++) {
    const ep = runEpisode(env,fn,makeRng(startSeed(bank[0],i)));
    outcomes += Number(ep.scored);
  }
  writeFileSync(score,JSON.stringify({selection,sha256:hash(file),bank,outcomes,
    makes:outcomes.split('1').length-1},null,2)+'\n',{flag:'wx'});
}
const result = read(score);
assert.equal(result.sha256,hash(file));
assert.deepEqual(result.bank,bank);
assert.match(result.outcomes,/^[01]{500}$/);
assert.equal(result.makes,result.outcomes.split('1').length-1);
console.log('Fly makes',result.makes,'of',bank[1]);
