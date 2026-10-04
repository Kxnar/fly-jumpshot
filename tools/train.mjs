// Headless training: proves the policy actually learns to put the ball through
// the hoop, and writes the winner to weights.json for the browser to load.
//
//   node tools/train.mjs --iters 600 --pop 48
//
// Exit code 0 only if the final policy scores above --min-succ.

import { writeFileSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
import { dirname, join } from 'node:path';

import * as C from '../src/config.js';
import { makeEnv, makeRng, runEpisode } from '../src/sim.js';
import { makeCEM, trainIteration, bestParams } from '../src/cem.js';
import { bindParams } from '../src/policy.js';

const HERE = dirname(fileURLToPath(import.meta.url));

function arg(name, dflt) {
  const i = process.argv.indexOf(`--${name}`);
  return i >= 0 && process.argv[i + 1] ? Number(process.argv[i + 1]) : dflt;
}

const iters = arg('iters', 600);
const pop = arg('pop', 48);
const evalEpisodes = arg('eval', 60);
const evalEvery = arg('eval-every', 25);
const minSucc = arg('min-succ', 0.5);
const seed = arg('seed', 12345);

const rng = makeRng(seed);
const envs = Array.from({ length: pop }, () => makeEnv(makeRng(0)));

// Episode RNG per population slot, so every iteration sees fresh starts but the
// comparison between candidates stays paired.
const epRngs = envs.map(() => makeRng(0));
function evaluate(params, n = 1) {
  const fn = bindParams(params);
  let reward = 0;
  let scored = false;
  for (let e = 0; e < n; e++) {
    const r = runEpisode(envs[e % envs.length], fn, epRngs[e % epRngs.length]);
    reward += r.reward;
    scored = scored || r.scored;
  }
  return { reward: reward / n, scored };
}

const cem = makeCEM(rng, { pop });
const evalEnv = makeEnv(makeRng(999));
const evalRng = makeRng(4242);

function measure(params) {
  const fn = bindParams(params);
  let succ = 0, pickup = 0, shots = 0;
  for (let e = 0; e < evalEpisodes; e++) {
    const r = runEpisode(evalEnv, fn, evalRng);
    if (r.scored) succ++;
    if (r.pickup) pickup++;
    shots += r.shots;
  }
  return {
    succ: succ / evalEpisodes,
    pickup: pickup / evalEpisodes,
    shots: shots / evalEpisodes,
  };
}

const t0 = Date.now();
let last = measure(cem.mean);
console.log(`params=${C.PARAMS} obs=${C.OBS} act=${C.ACT} hid=${C.HID} pop=${pop} episodes=${C.EPISODE_STEPS} @ ${C.CONTROL_HZ} Hz`);
console.log(`iter 0  mean-elite=${cem.lastMeanReward.toFixed(2)}  eval succ=${(last.succ * 100).toFixed(0)}% pickup=${(last.pickup * 100).toFixed(0)}% shots/ep=${last.shots.toFixed(2)}`);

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

const out = join(HERE, '..', 'weights.json');
writeFileSync(out, JSON.stringify({ params: Array.from(champ), successRate: final.succ, pickupRate: final.pickup, iters, seed, obs: C.OBS, act: C.ACT, hid: C.HID }));
console.log(`wrote ${out}`);

if (final.succ < minSucc) {
  console.error(`FAIL: success rate ${(final.succ * 100).toFixed(1)}% below required ${(minSucc * 100).toFixed(0)}%`);
  process.exit(1);
}
console.log(`OK: ${(final.succ * 100).toFixed(1)}% of shots go in (threshold ${(minSucc * 100).toFixed(0)}%).`);