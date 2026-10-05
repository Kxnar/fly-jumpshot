// One arm of tools/sweep_reward.mjs: measures a single reward variant.
// Runs as its own node process so the FLY_* env vars (read once, at module
// load, by src/config.js) are frozen for this arm.
//
//   FLY_HOLD_BONUS=0.12 FLY_HOLD_RADIUS=12 FLY_HOLD_DECAY=0.985 \
//     node tools/sweep_arm.mjs --brain mlp --iters 3000
//
// Prints one line `##RESULT## {json}` for the parent to parse. Writes no
// weights file.

import * as C from '../src/config.js';
import { makeEnv, makeRng, step, reset, runEpisode, shotMiss } from '../src/sim.js';
import { makeCEM, trainIteration, bestParams } from '../src/cem.js';
import { makeBrain } from '../src/factory.js';
import { loadBrainJSON } from './brainfile.mjs';

function arg(name, dflt) {
  const i = process.argv.indexOf(`--${name}`);
  if (i < 0) return dflt;
  const v = process.argv[i + 1];
  return v === undefined || v.startsWith('--') ? true : (isNaN(Number(v)) ? v : Number(v));
}

const variant = arg('variant', 'unnamed');
const kind = arg('brain', '');            // '' => policies only, no training
const iters = Number(arg('iters', 3000));
const pop = Number(arg('pop', 48));
const evalEpisodes = Number(arg('eval', 60));
const seed = Number(arg('seed', 12345));
const policyEpisodes = Number(arg('policy-episodes', 40));
const policySeed = Number(arg('policy-seed', 1234));

const cfg = {
  variant,
  HOLD_BONUS: C.HOLD_BONUS,
  HOLD_RADIUS: C.HOLD_RADIUS,
  HOLD_DECAY: C.HOLD_DECAY,
  POTENTIAL_K: C.POTENTIAL_K,
  TIME_COST: C.TIME_COST,
  SHOT_BONUS_MAX: C.SHOT_BONUS_MAX,
  SCORE_BONUS: C.SCORE_BONUS,
  SHOT_MIN_DIST: C.SHOT_MIN_DIST,
};

// --- reward decomposition ---------------------------------------------------
// src/sim.js is not instrumented, so replicate its two shaping terms exactly
// (same expressions, same argument order) and take the shot/score bonuses as
// the residual. checkAgainstRunEpisode() below is what makes that trustworthy.

function objectiveDist(env, carrying) {
  const f = env.fly.p;
  if (carrying) {
    const h = C.HOOP;
    return Math.hypot(f[0] - h.x, f[1] - h.y, f[2] - h.z);
  }
  const b = env.ball.p;
  return Math.hypot(f[0] - b[0], f[1] - b[1], f[2] - b[2]);
}

function rimDist(env) {
  const h = C.HOOP;
  const f = env.fly.p;
  return Math.hypot(f[0] - h.x, f[1] - h.y, f[2] - h.z);
}

function stipendFor(env, carrying, heldFor) {
  if (!carrying) return 0;
  let hold = C.HOLD_BONUS;
  if (C.HOLD_RADIUS > 0 && rimDist(env) > C.HOLD_RADIUS) hold = 0;
  if (C.HOLD_DECAY !== 1) hold *= Math.pow(C.HOLD_DECAY, heldFor);
  return hold;
}

// Roll out one episode, splitting the return into its parts.
function rollout(env, rng, policy) {
  reset(env, rng);
  const act = new Float64Array(C.ACT);
  let shaping = 0, timeCost = 0, stipend = 0, n = 0, carriedSteps = 0, pickupAt = -1;
  while (n < C.EPISODE_STEPS) {
    policy(env, act);
    const carrying = env.holding;
    const dPrev = objectiveDist(env, carrying);
    const heldFor = env.heldFor;
    const finished = step(env, act);
    n++;
    shaping += C.POTENTIAL_K * (dPrev - objectiveDist(env, carrying));
    timeCost += C.TIME_COST;
    stipend += stipendFor(env, carrying, heldFor);
    if (carrying) carriedSteps++;
    if (pickupAt < 0 && env.holding) pickupAt = n;
    if (finished) break;
  }
  const total = env.reward;
  return {
    total, shaping, timeCost, stipend,
    bonus: total - shaping + timeCost - stipend,
    steps: n, carriedSteps, pickupAt,
    scored: env.scored, pickup: env.pickup, shots: env.shots,
  };
}

function measurePolicy(policy, N) {
  const env = makeEnv(makeRng(1));
  const rng = makeRng(policySeed);
  let scored = 0, pickup = 0, shots = 0, sum = 0, shaping = 0, timeCost = 0, stipend = 0;
  let bonus = 0, carried = 0, steps = 0, pickupAt = 0, nPick = 0;
  for (let e = 0; e < N; e++) {
    const r = rollout(env, rng, policy);
    if (r.scored) scored++;
    if (r.pickup) { pickup++; pickupAt += r.pickupAt; nPick++; }
    shots += r.shots;
    sum += r.total; shaping += r.shaping; timeCost += r.timeCost;
    stipend += r.stipend; bonus += r.bonus;
    carried += r.carriedSteps; steps += r.steps;
  }
  return {
    scored: scored / N, pickup: pickup / N, shots: shots / N,
    ret: sum / N, shaping: shaping / N, timeCost: timeCost / N, stipend: stipend / N,
    bonus: bonus / N, carriedSteps: carried / N, steps: steps / N,
    pickupAt: nPick ? pickupAt / nPick : -1,
  };
}

// The decomposition is only as good as the stepping around it: re-run the same
// policy through src/sim.js's own runEpisode on the same stream and require
// the episode return to agree.
function checkAgainstRunEpisode(policy, N) {
  let worst = 0;
  for (let e = 0; e < N; e++) {
    const s = policySeed + 1000 + e;
    const a = rollout(makeEnv(makeRng(1)), makeRng(s), policy);
    // runEpisode hands the policy an observation, not the env: adapt it.
    const env2 = makeEnv(makeRng(1));
    const adapted = (obs, act) => policy(env2, act);
    const b = runEpisode(env2, adapted, makeRng(s));
    worst = Math.max(worst, Math.abs(a.total - b.reward));
  }
  return worst;
}

// --- scripted policies ------------------------------------------------------
// `script` is copied expression-for-expression from tools/probe_shot.mjs (that
// file runs its own episode loop at import time, so the routine is reproduced
// here rather than imported). The other two are hold variants of it.

const STATION = [0, 4.05, -6.2];   // ~6 m out from the rim, above rim height

function script(env, out) {
  const h = C.HOOP;
  const ball = env.ball.p;
  const horiz = Math.hypot(ball[0] - env.fly.p[0], ball[2] - env.fly.p[2]);

  const targetAlt = !env.holding
    ? (horiz < 3.2 ? C.BALL_R + C.GRAB_DOWN + 0.15 : 3.1)
    : h.y + 0.45;

  const tx = env.holding ? h.x : ball[0];
  const tz = env.holding ? STATION[2] : ball[2];
  const dx = tx - env.fly.p[0];
  const dz = tz - env.fly.p[2];
  const dy = targetAlt - env.fly.p[1];

  let dyaw = Math.atan2(dx, dz) - env.fly.yaw;
  while (dyaw > Math.PI) dyaw -= 2 * Math.PI;
  while (dyaw < -Math.PI) dyaw += 2 * Math.PI;

  const dRim = Math.hypot(env.fly.p[0] - h.x, env.fly.p[2] - h.z);
  const lined = env.holding && dRim < 9.5 && Math.abs(dyaw) < 0.25;
  const wantPitch = lined ? 0.30
    : env.holding ? -0.25
    : Math.max(-0.6, Math.min(0.6, Math.atan2(dy, Math.hypot(dx, dz))));

  out[0] = Math.max(-1, Math.min(1, (wantPitch - env.fly.pitch) * 2.0));
  out[1] = Math.max(-1, Math.min(1, dyaw * 2.0));
  out[2] = Math.max(0, Math.min(1, 0.40 + 0.06 * dy));

  if (!env.holding) {
    const reach = Math.hypot(
      ball[0] - env.fly.p[0],
      ball[1] - (env.fly.p[1] - C.GRAB_DOWN),
      ball[2] - env.fly.p[2],
    );
    out[3] = reach < C.GRAB_RANGE * 0.8 ? 1 : -1;
    out[4] = 1;
  } else {
    out[3] = lined && env.fly.pitch > 0.10 ? -1 : 1;
    out[4] = 1;
  }
}

// The trap's best case: fetch the ball with the same routine, carry it to the
// shooting station (max potential credit, inside any radius gate) and park
// there for the rest of the episode without ever releasing.
function holdForever(env, out) {
  const ball = env.ball.p;
  const horiz = Math.hypot(ball[0] - env.fly.p[0], ball[2] - env.fly.p[2]);

  const targetAlt = !env.holding
    ? (horiz < 3.2 ? C.BALL_R + C.GRAB_DOWN + 0.15 : 3.1)
    : STATION[1];

  const tx = env.holding ? STATION[0] : ball[0];
  const tz = env.holding ? STATION[2] : ball[2];
  const dx = tx - env.fly.p[0];
  const dz = tz - env.fly.p[2];
  const dy = targetAlt - env.fly.p[1];

  let dyaw = Math.atan2(dx, dz) - env.fly.yaw;
  while (dyaw > Math.PI) dyaw -= 2 * Math.PI;
  while (dyaw < -Math.PI) dyaw += 2 * Math.PI;

  const arrived = env.holding && Math.hypot(dx, dz) < 0.8;
  const wantPitch = arrived ? 0.0
    : env.holding ? -0.25
    : Math.max(-0.6, Math.min(0.6, Math.atan2(dy, Math.hypot(dx, dz))));

  out[0] = Math.max(-1, Math.min(1, (wantPitch - env.fly.pitch) * 2.0));
  out[1] = Math.max(-1, Math.min(1, dyaw * 2.0));
  out[2] = Math.max(0, Math.min(1, 0.40 + 0.06 * dy));

  if (!env.holding) {
    const reach = Math.hypot(
      ball[0] - env.fly.p[0],
      ball[1] - (env.fly.p[1] - C.GRAB_DOWN),
      ball[2] - env.fly.p[2],
    );
    out[3] = reach < C.GRAB_RANGE * 0.8 ? 1 : -1;
  } else {
    out[3] = 1;                      // never release
  }
  out[4] = 1;
}

// The naive version: grab the ball and stop dead, wherever that is.
function holdInPlace(env, out) {
  if (!env.holding) { script(env, out); return; }
  const dy = (C.BALL_R + C.GRAB_DOWN + 0.15) - env.fly.p[1];
  out[0] = Math.max(-1, Math.min(1, -env.fly.pitch * 2.0));
  out[1] = 0;
  out[2] = Math.max(0, Math.min(1, 0.40 + 0.06 * dy));
  out[3] = 1;
  out[4] = 1;
}

// --- analytic ceilings ------------------------------------------------------

// Stipend a policy could bank if it somehow held for the whole episode inside
// the radius gate, and that net of the time cost it pays to sit there.
function stipendCeiling(steps) {
  if (C.HOLD_BONUS === 0) return 0;
  if (C.HOLD_DECAY === 1) return C.HOLD_BONUS * steps;
  return C.HOLD_BONUS * (1 - Math.pow(C.HOLD_DECAY, steps)) / (1 - C.HOLD_DECAY);
}

// Best graded release bonus available from the shooting station, and the same
// shot going in (graded bonus + SCORE_BONUS), which ends the episode.
function shotCeiling() {
  const h = C.HOOP;
  const p = [h.x, STATION[1] - C.GRAB_DOWN, STATION[2]];
  let best = 0;
  for (let pi = -0.9; pi <= 1.0; pi += 0.025) {
    for (let j = C.RELEASE_MIN; j <= C.RELEASE_MAX; j += 0.25) {
      const sp = Math.sin(pi), cp = Math.cos(pi);
      const v = [0, sp * j + cp * 0.12 * j, -cp * j + sp * 0.12 * j];
      const m = shotMiss(p, v, [h.x, h.y, h.z]);
      const b = C.SHOT_BONUS_MAX * Math.max(0, 1 - m / C.SHOT_MISS_SCALE);
      if (b > best) best = b;
    }
  }
  return { bonus: best, scored: best + C.SCORE_BONUS };
}

// --- run --------------------------------------------------------------------

const out = { cfg, kind: kind || 'policies-only' };
out.holdForever = measurePolicy(holdForever, policyEpisodes);
out.holdInPlace = measurePolicy(holdInPlace, policyEpisodes);
out.scripted = measurePolicy(script, policyEpisodes);
out.analytic = {
  stipendCeiling: stipendCeiling(C.EPISODE_STEPS),
  stipendCeilingNet: stipendCeiling(C.EPISODE_STEPS) - C.TIME_COST * C.EPISODE_STEPS,
  timeCostFullEpisode: C.TIME_COST * C.EPISODE_STEPS,
  shot: shotCeiling(),
  bestHoldReturn: Math.max(out.holdForever.ret, out.holdInPlace.ret),
  trapMargin: Math.max(out.holdForever.ret, out.holdInPlace.ret) - out.scripted.ret,
  checkRunEpisodeDelta: Math.max(
    checkAgainstRunEpisode(holdForever, 10),
    checkAgainstRunEpisode(holdInPlace, 10),
    checkAgainstRunEpisode(script, 10)),
};

if (kind) {
  const t0 = Date.now();
  const brainJson = kind === 'cns' ? loadBrainJSON() : null;
  const brain = makeBrain(kind, brainJson);
  const rng = makeRng(seed);
  const envs = Array.from({ length: pop }, () => makeEnv(makeRng(0)));
  const epRngs = envs.map(() => makeRng(0));
  // Mirrors tools/train.mjs exactly (including its single-slot evaluate, which
  // is the accidental-but-better behaviour its own comment describes).
  function evaluate(params) {
    const fn = brain.bindParams(params);
    const r = runEpisode(envs[0], fn, epRngs[0]);
    return { reward: r.reward, scored: r.scored };
  }
  const cem = makeCEM(rng, brain, { pop });
  const evalEnv = makeEnv(makeRng(999));
  const evalRng = makeRng(4242);
  function measure(params) {
    const fn = brain.bindParams(params);
    let succ = 0, pickup = 0, shots = 0, ret = 0;
    for (let e = 0; e < evalEpisodes; e++) {
      const r = runEpisode(evalEnv, fn, evalRng);
      if (r.scored) succ++;
      if (r.pickup) pickup++;
      shots += r.shots;
      ret += r.reward;
    }
    return { succ: succ / evalEpisodes, pickup: pickup / evalEpisodes,
             shots: shots / evalEpisodes, ret: ret / evalEpisodes };
  }
  for (let i = 1; i <= iters; i++) trainIteration(cem, evaluate);
  const meanElite = cem.lastMeanReward;
  const champ = Float64Array.from(bestParams(cem));
  const final = measure(champ);
  out.train = {
    brain: brain.name, nParams: brain.nParams, iters, pop, seed, evalEpisodes,
    meanElite, sigma: cem.sigma, everScored: cem.best !== null,
    champSucc: final.succ, champPickup: final.pickup, champShots: final.shots,
    champRet: final.ret,
    seconds: (Date.now() - t0) / 1000,
  };
}

console.log(`##RESULT## ${JSON.stringify(out)}`);