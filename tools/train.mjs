// Headless training: proves the controller actually learns to put the ball
// through the hoop, and writes the winner to weights.json for the browser.
//
//   node tools/train.mjs --rule hoop --validation-only --out pilot.json
//   node tools/train.mjs                          # MaleCNS brain, PPO (defaults)
//   node tools/train.mjs --brain cns-shuffled --shuffle-seed 3
//   node tools/train.mjs --brain mlp-matched --seed 2
//   node tools/train.mjs --opt es --pairs 32 --batch 4
//   node tools/train.mjs --brain mlp --opt cem --iters 3000
//   node tools/train.mjs --brain-file path/to/other-brain.json
//   node tools/train.mjs --input-mode all-sensory # diagnostic, breaks the sensory constraint
//
// Three separate sets of starts, fixed for the whole run:
//   training    every episode is new; both halves of an ES pair share theirs
//   validation  --val-seed, picks which checkpoint is kept
//   held out    --eval-seed, scored once at the end and never used for a choice
// The run aborts if the training starts would ever run into the other two.
//
// Exit code 0 only if the final controller scores above --min-succ.

import { readFileSync, writeFileSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
import { basename, dirname, join } from 'node:path';

import { loadSolverStart } from './solver_start.mjs';
import { checkRule } from '../src/rule.js';
import * as C from '../src/config.js';
import { makeEnv, makeRng, runEpisode } from '../src/sim.js';
import { makeCEM, trainIteration, bestParams } from '../src/cem.js';
import { makeES, esIteration } from '../src/es.js';
import { makePPO, ppoIteration } from '../src/ppo.js';
import { makeBrain } from '../src/factory.js';
import { loadBrainJSON, brainSha256, BRAIN_PATH } from './brainfile.mjs';
import { startSeed, checkBanks, assertUnlockedSeed, matrixRank, wilson } from './evalkit.mjs';

const HERE = dirname(fileURLToPath(import.meta.url));

const known = new Set();
function arg(name, dflt) {
  known.add(`--${name}`);
  const i = process.argv.indexOf(`--${name}`);
  if (i < 0) return dflt;
  const v = process.argv[i + 1];
  return v === undefined || v.startsWith('--') ? true : (isNaN(Number(v)) ? v : Number(v));
}

const rule = checkRule(arg('rule', 'legacy'));
const validationOnly = arg('validation-only', false);
if (validationOnly !== false && validationOnly !== true) throw new Error('--validation-only is a flag');
const kind = arg('brain', 'cns');
const opt = arg('opt', 'ppo');
if (!['ppo', 'es', 'cem'].includes(opt)) throw new Error(`unknown --opt '${opt}' (expected ppo, es or cem)`);
const iters = arg('iters', 400);
const seed = arg('seed', 12345);
const solverStart = arg('solver-start');
if (solverStart !== undefined && (opt !== 'ppo' || rule !== 'hoop-v2' || !validationOnly)) {
  throw Error('--solver-start requires validation-only PPO on hoop-v2');
}
const evalEvery = arg('eval-every', 25);
const valEpisodes = arg('val', 100);
const valSeed = arg('val-seed', 4242);
const evalEpisodes = arg('eval', 200);
const evalSeed = arg('eval-seed', 77777);
const allowLocked = arg('allow-locked', false);
assertUnlockedSeed(valSeed, allowLocked);
assertUnlockedSeed(evalSeed, allowLocked);
const minSucc = arg('min-succ', 0.5);
const out = arg('out', join(HERE, '..', rule === 'legacy' ? 'weights.json' : `weights-${rule}.json`));

const brainOpts = {};
if (arg('shuffle-seed') !== undefined) brainOpts.shuffleSeed = arg('shuffle-seed');
if (arg('encoder') !== undefined) brainOpts.encoder = arg('encoder');
if (arg('drop-m2') !== undefined) brainOpts.dropM2 = String(arg('drop-m2')).split(',');
if (arg('input-mode') !== undefined) brainOpts.inputMode = arg('input-mode');
const brainFile = arg('brain-file', BRAIN_PATH);
const brainDigest = kind === 'mlp' ? null : brainSha256(brainFile);
const brain = makeBrain(kind, kind === 'mlp' ? null : loadBrainJSON(brainFile), brainOpts);

const search = opt === 'ppo'
  ? { requireHeight: arg('require-height', false), curriculum: arg('curriculum', 0),
      episodes: arg('episodes', 64), epochs: arg('epochs', 4), minibatch: arg('minibatch', 512), lr: arg('lr', 3e-3),
      lrFinal: arg('lr-final', arg('lr', 3e-3) * 0.1), criticLr: arg('critic-lr', 1e-3), logStd: arg('log-std', -0.5),
      gamma: arg('gamma', 0.99), lambda: arg('lambda', 0.95), entropy: arg('entropy', 0), targetKl: arg('target-kl', 0.03), iters }
  : opt === 'es'
  ? { pairs: arg('pairs', 32), batch: arg('batch', 4), sigma: arg('sigma', 0.05), lr: arg('lr', 0.02),
      lrFinal: arg('lr-final', arg('lr', 0.02)), weightDecay: arg('weight-decay', 0),
      sharedStarts: !!arg('shared-starts', false), iters }
  : { pop: arg('pop', 48), sigma0: arg('sigma0', 0.5), sigmaHalfLife: arg('half-life', 500) };

const unknown = process.argv.slice(2).filter((a) => a.startsWith('--') && !known.has(a));
if (unknown.length) throw new Error(`unknown option(s) for --opt ${opt}: ${unknown.join(' ')}`);

console.log(`rule=${rule}`);
console.log(`brain: ${brain.name}`);
console.log(`       ${brain.summary()}`);
const rank = brain.brain ? matrixRank(brain.brain.Ws, brain.brain.k1, C.OBS) : null;
if (brain.brain) console.log(`       encoder=${brain.brain.encoder}, input=${brain.brain.inputMode}, rank(Ws)=${rank}/${C.OBS}`);
for (const w of brain.warnings) console.warn(`       WARNING: ${w}`);
console.log(`controller params=${brain.nParams}  obs=${C.OBS} act=${C.ACT}  ${opt} ${JSON.stringify(search)}`);
console.log(`episodes=${C.EPISODE_STEPS} steps @ ${C.CONTROL_HZ} Hz  shot-bonus cap=${C.SHOT_BONUS_CAP}\n`);

// Training starts come from their own seed so they do not depend on the brain:
// two arms with the same --seed train on the same starts.
const startBase = (Math.imul(seed, 0x9e3779b1) ^ 0x5bd1e995) >>> 0;
const env = makeEnv(makeRng(0), rule);
const starts = opt === 'ppo' ? iters * search.episodes
  : opt === 'es' ? iters * search.batch * (search.sharedStarts ? 1 : search.pairs)
  : iters * search.pop + Math.floor(iters / 5) * 24; // includes CEM verification upper bound
const banks = [[startBase, Math.max(1, starts)], [valSeed, valEpisodes]];
if (!validationOnly) banks.push([evalSeed, evalEpisodes]);
let initial;
if (solverStart !== undefined) {
  initial = loadSolverStart(JSON.parse(readFileSync(solverStart, 'utf8')), brain, brainDigest, seed, valSeed, valEpisodes);
  banks.push([initial.trainingStarts.seed, initial.trainingStarts.episodes]);
}
checkBanks(banks);

function play(params, base, episodes) {
  const fn = brain.bindParams(params);
  let reward = 0, scored = 0, pickup = 0, shots = 0;
  for (const e of episodes) {
    const r = runEpisode(env, fn, makeRng(startSeed(base, e)));
    reward += r.reward;
    scored += r.scored ? 1 : 0;
    pickup += r.pickup ? 1 : 0;
    shots += r.shots;
  }
  const n = episodes.length;
  return { makes: scored, reward: reward / n, scored: scored / n, pickup: pickup / n, shots: shots / n };
}
const upTo = (n) => Array.from({ length: n }, (_, e) => e);
const show = (r) => `succ=${(r.scored * 100).toFixed(1).padStart(5)}%  pickup=${(r.pickup * 100).toFixed(1).padStart(5)}%` +
                    `  shots/ep=${r.shots.toFixed(2)}  return=${r.reward.toFixed(1)}`;

const rng = makeRng(seed);
const s = { ppo: makePPO, es: makeES, cem: makeCEM }[opt](rng, brain, { ...search, rule });
// Keep the critic and PPO random stream identical to a cold start.
if (initial) s.mean.set(initial.params);
let episodesRun = 0;
let nextStart = 0;
const iterate = {
  ppo: () => { ppoIteration(s, (e) => makeRng(startSeed(startBase, e))); episodesRun = s.episode; },
  es: () => esIteration(s, (p, eps) => { episodesRun += eps.length; return play(p, startBase, eps); }),
  cem: () => trainIteration(s, (p) => { episodesRun++; return play(p, startBase, [nextStart++]); }),
}[opt];

// Selection happens on validation starts only.
let best = null;
function checkpoint(params) {
  const r = play(params, valSeed, upTo(valEpisodes));
  if (!best || r.scored > best.val.scored || (r.scored === best.val.scored && r.reward > best.val.reward)) {
    best = { params: Float64Array.from(params), val: r, iter: s.iter };
  }
  return r;
}

const curve = [];
const t0 = Date.now();
console.log(`iter     0  val ${show(checkpoint(s.mean))}`);
for (let i = 1; i <= iters; i++) {
  iterate();
  if (i % evalEvery === 0 || i === iters) {
    const r = checkpoint(s.mean);
    curve.push({ iter: i, episodes: episodesRun, ...r });
    if (opt === 'ppo') s.lastStd = Array.from(s.logStd, (v) => Math.exp(v).toFixed(2)).join('/');
    console.log(`iter ${String(i).padStart(5)}  train=${s.lastMeanReward.toFixed(1).padStart(6)}  val ${show(r)}` +
                (s.lastStd ? `  std=${s.lastStd} kl=${s.lastKl.toFixed(3)}` : '') + `  [${((Date.now() - t0) / 1000).toFixed(0)}s]`);
  }
}
if (opt === 'cem') checkpoint(bestParams(s));
const trainSeconds = (Date.now() - t0) / 1000;

const final = validationOnly ? null : play(best.params, evalSeed, upTo(evalEpisodes));
const ci = final && wilson(final.makes, evalEpisodes);
console.log(`\ntrained ${iters} iters, ${episodesRun} episodes, ${trainSeconds.toFixed(0)}s; kept iter ${best.iter} (val ${(best.val.scored * 100).toFixed(1)}%)`);
if (final) console.log(`held out: ${show(final)}  95% CI [${ci.map((v) => (v * 100).toFixed(1)).join(', ')}]` +
            `  (N=${evalEpisodes}, seed ${evalSeed})`);

writeFileSync(out, JSON.stringify({
  kind, rule,
  ...(initial ? { solverStart: { teacher: initial.teacher, method: initial.opt,
    validation: initial.validation, trainingStarts: initial.trainingStarts } } : {}),
  trainingStarts: { seed: startBase, episodes: opt === 'cem' ? nextStart : s.episode },
  brainName: brain.name,
  brainSummary: brain.summary(),
  nParams: brain.nParams,
  params: Array.from(best.params),
  ...(final ? {
    successRate: final.scored, pickupRate: final.pickup, shotsPerEpisode: final.shots,
    heldOut: { rule, seed: evalSeed, episodes: evalEpisodes, ...final, ci95: ci },
  } : {}),
  validation: { rule, seed: valSeed, episodes: valEpisodes, iter: best.iter, ...best.val },
  ...(brainDigest ? { brainSha256: brainDigest } : {}),
  opt, search, iters, seed, episodesRun, trainSeconds, curve,
  shotBonusCap: C.SHOT_BONUS_CAP,
  rewardConfig: Object.fromEntries(['SCORE_BONUS', 'SHOT_MIN_DIST', 'SHOT_MISS_SCALE', 'SHOT_BONUS_MAX',
    'SHOT_BONUS_CAP', 'POTENTIAL_K', 'TIME_COST', 'HOLD_BONUS', 'HOLD_RADIUS', 'HOLD_DECAY'].map(key => [key, C[key]])),
  obs: C.OBS, act: C.ACT,
  ...(brain.brain
    ? { hid: brain.brain.k1, k2: brain.brain.k2, encoder: brain.brain.encoder, wsRank: rank,
        inputMode: brain.brain.inputMode, brainFile: basename(brainFile),
        ...(brainOpts.dropM2 ? { dropM2: brainOpts.dropM2 } : {}),
        ...(brain.brain.shuffle ? { shuffle: brain.brain.shuffle } : {}) }
    : { hid: brain.hid }),
}));
console.log(`wrote ${out}`);

if (!final) process.exit(0);
if (final.scored < minSucc) {
  console.error(`FAIL: success rate ${(final.scored * 100).toFixed(1)}% below required ${(minSucc * 100).toFixed(0)}%`);
  process.exit(1);
}
console.log(`OK: ${(final.scored * 100).toFixed(1)}% of episodes score (threshold ${(minSucc * 100).toFixed(0)}%).`);
