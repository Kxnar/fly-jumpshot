// No starts are generated here. Only archive complete, selected policies.
import assert from 'node:assert/strict';
import { execFileSync } from 'node:child_process';
import { createHash } from 'node:crypto';
import { readFileSync, writeFileSync, mkdirSync, existsSync } from 'node:fs';
import { gzipSync } from 'node:zlib';
import { arms, seeds } from './confirmation_stats.mjs';
import { checkBanks, startSeed } from './evalkit.mjs';
import { brainSha256 } from './brainfile.mjs';

const dir = 'logs/confirmation', out = 'results/confirmation';
const hash = bytes => createHash('sha256').update(bytes).digest('hex');
const git = (...args) => execFileSync('git', args, {encoding:'utf8'}).trim();
const revision = git('rev-parse','4870e18');
const files = ['src','brain.json','tools/train.mjs','tools/imitate.mjs','tools/solver_start.mjs',
  'tools/analytic_baseline.mjs','tools/brainfile.mjs','tools/evalkit.mjs'];
assert.equal(git('diff',revision,'--',...files),'');
assert.equal(git('status','--porcelain'),'');
assert.ok(existsSync(dir+'/C.complete'));
const done = existsSync(dir+'/D.complete');
assert.notEqual(done,existsSync(dir+'/D.omitted'));
const deadline = Date.parse('2026-12-27T09:00:00Z');
if (done) assert.ok(Number(readFileSync(dir+'/D.complete')) * 1000 <= deadline);
else assert.ok(Date.now() >= deadline);
const methods = done ? ['C','D'] : ['C'];
const graph = brainSha256();
assert.equal(graph,'3c819e6747ce6a6ec134063bcb0ee8970ece67991cfae92c2661b158a824b5c0');
const base = seed => (Math.imul(seed, 0x9e3779b1) ^ 0x5bd1e995) >>> 0;
checkBanks([[1847362051,500],[4242,100],[4343,500],[900001,500],[731946217,500],
  [888888,500],[610246,5000],[77777,500],[31337,200],
  ...[1,2,3,4,5,6,7,11,12,13,14,15,21,22,23,24,25,...seeds].map(s=>[base(s),51616])]);
const manifest = {
  protocol:git('rev-parse','ff30568'), trainingRevision:revision, evaluatorRevision:git('rev-parse','HEAD'),
  trainingInputs: Object.fromEntries(git('ls-files','--',...files).split('\n').map(file=>[file,hash(readFileSync(file))])),
  graph, simulator:hash(readFileSync('src/sim.js')), node:process.version, methods,
  rule:'hoop-v2', bank:1847362051, episodes:500, checkpoints:[],
};
const archives = new Map();
for (const method of methods) for (const arm of arms) for (const seed of seeds) {
  const name = `${method}-${seed}-${arm}`;
  const raw = readFileSync(`${dir}/${name}.json`);
  const w = JSON.parse(raw);
  assert.equal(w.rule, manifest.rule);
  assert.equal(w.kind,arm);
  assert.equal(w.seed,seed);
  assert.equal(w.opt,'ppo');
  assert.equal(w.brainSha256,graph);
  assert.ok(!w.heldOut && w.params.every(Number.isFinite));
  assert.equal(w.params.length,arm === 'mlp-matched' ? 2245 : 2231);
  assert.equal(w.shuffle?.seed, arm === 'cns-shuffled' ? seed : undefined);
  assert.deepEqual(w.trainingStarts,{seed:base(seed),episodes:51200});
  assert.equal(w.validation.seed,4242);
  assert.equal(w.validation.episodes,100);
  assert.equal(w.episodesRun,51200);
  assert.deepEqual(w.search,{requireHeight:false,curriculum:0,episodes:32,epochs:4,minibatch:256,
    lr:0.003,lrFinal:0.003*0.1,criticLr:0.001,logStd:-0.5,gamma:0.99,lambda:0.95,entropy:0,targetKl:0.03,iters:1600});
  assert.equal(w.curve.length,80);
  const candidates = w.curve.slice();
  if (method === 'D') {
    assert.equal(w.solverStart.teacher,'analytic');
    assert.equal(w.solverStart.method,'aggregate');
    assert.deepEqual(w.solverStart.trainingStarts,{seed:startSeed(base(seed),51200),episodes:392});
    candidates.unshift({...w.solverStart.validation,iter:0});
  } else assert.ok(!w.solverStart);
  const best = candidates.sort((a,b)=>b.makes-a.makes || b.reward-a.reward || a.iter-b.iter)[0];
  if (w.validation.iter !== 0 || method === 'D') assert.equal(best.iter,w.validation.iter);
  else assert.ok(w.validation.makes >= best.makes);
  manifest.checkpoints.push({name, sha256:hash(raw), iter:w.validation.iter});
  archives.set(name,gzipSync(raw,{level:9}));
}
mkdirSync(out);
for (const [name,bytes] of archives) writeFileSync(`${out}/${name}.json.gz`,bytes,{flag:'wx'});
writeFileSync(out+'/manifest.json',JSON.stringify(manifest,null,2)+'\n',{flag:'wx'});
console.log('Frozen policies',archives.size);
