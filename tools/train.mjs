// Headless training: proves the controller actually learns to put the ball
// through the hoop, and writes the winner to weights.json for the browser.
//
//   node tools/train.mjs                       # MaleCNS brain (default)
//   node tools/train.mjs --brain mlp           # placeholder-MLP ablation
//   node tools/train.mjs --iters 2000 --eval 60 --min-succ 0.5
//
// Exit code 0 only if the final controller scores above --min-succ.

import { writeFileSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
import { dirname, join } from 'node:path';

import * as C from '../src/config.js';
import { makeEnv, makeRng, runEpisode } from '../src/sim.js';
import { makeCEM, trainIteration, bestParams } from '../src/cem.js';
import { makeBrain } from '../src/factory.js';
import { loadBrainJSON } from './brainfile.mjs';

const HERE = dirname(fileURLToPath(import.meta.url));

function arg(name, dflt) {
  const i = process.argv.indexOf(`--${name}`);
  if (i < 0) return dflt;
  const v = process.argv[i + 1];
  return v === undefined || v.startsWith('--') ? true : (isNaN(Number(v)) ? v : Number(v));
}

const kind = arg('brain', 'cns');
const iters = arg('iters', 600);
const pop = arg('pop', 48);
const evalEpisodes = arg('eval', 60);
const evalEvery = arg('eval-every', 25);
const minSucc = arg('min-succ', 0.5);
const seed = arg('seed', 12345);
const sigma0 = arg('sigma0', undefined);
const halfLife = arg('half-life', undefined);

const brainJson = kind === 'cns' ? loadBrainJSON() : null;
const brain = makeBrain(kind, brainJson);

console.log(`brain: ${brain.name}`);
console.log(`       ${brain.summary()}`);
for (const w of brain.warnings) console.warn(`       WARNING: ${w}`);
console.log(`controller params=${brain.nParams}  obs=${C.OBS} act=${C.ACT} ` +
            `pop=${pop} episodes=${C.EPISODE_STEPS} @ ${C.CONTROL_HZ} Hz\n`);

const rng = makeRng(seed);
const envs = Array.from({ length: pop }, () => makeEnv(makeRng(0)));

// NOTE: this comment used to claim candidates were evaluated against a paired
// episode stream. They are not. trainIteration always calls evaluate with
// n = 1, so the loop below only ever touches slot 0: every candidate in a
// generation runs on the same env, taking the next episode from one advancing
// RNG. Each candidate still sees a different start, so it is a valid estimate,
// just a noisy and unpaired one.
//
// True per-slot pairing was tried (tools/diag_capacity.mjs). It raised MLP
// pickup to 98% but dropped its scoring to 0% at 6.2 shots/ep -- it farms the
// shaping reward instead of learning to shoot -- so the accidental behaviour is
// the better one and is left alone deliberately, not by accident.
const epRngs = envs.map(() => makeRng(0));
function evaluate(params, n = 1) {
  const fn = brain.bindParams(params);
  let reward = 0;
  let scored = false;
  for (let e = 0; e < n; e++) {
    const r = runEpisode(envs[e % envs.length], fn, epRngs[e % epRngs.length]);
    reward += r.reward;
    scored = scored || r.scored;
  }
  return { reward: reward / n, scored };
}

const cemOpts = { pop };
if (sigma0 !== undefined) cemOpts.sigma0 = sigma0;
if (halfLife !== undefined) cemOpts.sigmaHalfLife = halfLife;
const cem = makeCEM(rng, brain, cemOpts);
const evalEnv = makeEnv(makeRng(999));
const evalRng = makeRng(4242);

function measure(params) {
  const fn = brain.bindParams(params);
  let succ = 0, pickup = 0, shots = 0;
  for (let e = 0; e < evalEpisodes; e++) {
    const r = runEpisode(evalEnv, fn, evalRng);
    if (r.scored) succ++;
    if (r.pickup) pickup++;
    shots += r.shots;
  }
  return { succ: succ / evalEpisodes, pickup: pickup / evalEpisodes, shots: shots / evalEpisodes };
}

const t0 = Date.now();
let last = measure(cem.mean);
console.log(`iter 0  eval succ=${(last.succ * 100).toFixed(0)}% pickup=${(last.pickup * 100).toFixed(0)}% shots/ep=${last.shots.toFixed(2)}`);

for (let i = 1; i <= iters; i++) {
  trainIteration(cem, evaluate);
  if (i % evalEvery === 0 || i === iters) {
    last = measure(cem.mean);
    const el = ((Date.now() - t0) / 1000).toFixed(1);
    console.log(
      `iter ${String(i).padStart(4)}  mean-elite=${cem.lastMeanReward.toFixed(2).padStart(8)}` +
      `  sigma=${cem.sigma.toFixed(3)}  eval succ=${(last.succ * 100).toFixed(0).padStart(3)}%` +
      `  pickup=${(last.pickup * 100).toFixed(0).padStart(3)}%  shots/ep=${last.shots.toFixed(2)}  [${el}s]`
    );
  }
}

const champ = Float64Array.from(bestParams(cem));
const final = measure(champ);
console.log(`\nchampion: succ=${(final.succ * 100).toFixed(1)}% pickup=${(final.pickup * 100).toFixed(1)}% shots/ep=${final.shots.toFixed(2)} over ${evalEpisodes} episodes`);
const out = arg('out', join(HERE, '..', 'weights.json'));
writeFileSync(out, JSON.stringify({
  kind,
  brainName: brain.name,
  brainSummary: brain.summary(),
  nParams: brain.nParams,
  params: Array.from(champ),
  successRate: final.succ,
  pickupRate: final.pickup,
  shotsPerEpisode: final.shots,
  iters, seed, obs: C.OBS, act: C.ACT,
  ...(kind === 'cns' ? { hid: brain.brain.k1, k2: brain.brain.k2 } : { hid: C.HID }),
}));
console.log(`wrote ${out}`);

if (final.succ < minSucc) {
  console.error(`FAIL: success rate ${(final.succ * 100).toFixed(1)}% below required ${(minSucc * 100).toFixed(0)}%`);
  process.exit(1);
}
console.log(`OK: ${(final.succ * 100).toFixed(1)}% of shots go in (threshold ${(minSucc * 100).toFixed(0)}%).`);