// Is the basket even reachable? Two checks:
//   1. a hand-written policy flies a fixed routine (fetch, carry, aim, release)
//   2. pure geometry: the best shotBonus available from a given release point
//
// If (1) cannot score, no amount of CEM will, and the fault is in the sim or
// the reward rather than in the controller.
//
//   node tools/probe_shot.mjs

import * as C from '../src/config.js';
import { makeEnv, makeRng, step, reset, shotMiss } from '../src/sim.js';

const STATION = [0, 4.05, -6.2];   // ~6 m out from the rim, above rim height

// The hoop sits at -z, so a fly lining up a shot faces yaw = PI. Release
// velocity is f*J + u*0.12J in the BODY frame, so build f and u from that yaw.
function releaseVel(pitch, J) {
  const sp = Math.sin(pitch), cp = Math.cos(pitch);
  const f = [0, sp, -cp];
  const u = [0, cp, sp];
  return [
    f[0] * J + u[0] * 0.12 * J,
    f[1] * J + u[1] * 0.12 * J,
    f[2] * J + u[2] * 0.12 * J,
  ];
}

function bestFrom(p, tgt) {
  let best = 0, pitch = 0, J = 0, miss = Infinity;
  for (let pi = -0.9; pi <= 1.0; pi += 0.025) {
    for (let j = C.RELEASE_MIN; j <= C.RELEASE_MAX; j += 0.25) {
      const v = releaseVel(pi, j);
      const m = shotMiss(p, v, tgt);
      const bonus = C.SHOT_BONUS_MAX * Math.max(0, 1 - m / C.SHOT_MISS_SCALE);
      if (bonus > best) { best = bonus; pitch = pi; J = j; miss = m; }
    }
  }
  return { best, pitch, J, miss };
}

// --- scripted policy ---------------------------------------------------------

function script(env, out) {
  const h = C.HOOP;
  const ball = env.ball.p;
  const horiz = Math.hypot(ball[0] - env.fly.p[0], ball[2] - env.fly.p[2]);

  // altitude setpoint: sink onto the ball once roughly overhead, then hold
  // just above rim height for the shot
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

  // Nose-down flies you forward: thrust acts along the body UP axis, so a
  // nose-up fly decelerates. Transit nose-down, then nose-up at the station to
  // loft the release -- and nose-up also parks it, which is what we want.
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



function runScripted(N, seed = 1234) {
  const env = makeEnv(makeRng(1));
  const act = new Float64Array(C.ACT);
  const rng = makeRng(seed);
  let scored = 0, pickup = 0, shots = 0, ret = 0;
  for (let e = 0; e < N; e++) {
    reset(env, rng);
    for (let n = 0; n < C.EPISODE_STEPS; n++) {
      script(env, act);
      if (step(env, act)) break;
    }
    if (env.scored) scored++;
    if (env.pickup) pickup++;
    shots += env.shots;
    ret += env.reward;
    if (e < 3) {
      console.log(`  ep${e}: scored=${env.scored} pickup=${env.pickup} shots=${env.shots} ` +
        `fly=[${env.fly.p.map((v) => v.toFixed(1))}] ball=[${env.ball.p.map((v) => v.toFixed(1))}] ` +
        `reward=${env.reward.toFixed(1)}`);
    }
  }
  return { scored: scored / N, pickup: pickup / N, shots: shots / N, ret: ret / N };
}

// --- report ------------------------------------------------------------------

const h = C.HOOP;
const tgt = [h.x, h.y, h.z];

console.log('scripted policy, 40 episodes:');
const r = runScripted(40);
console.log(`  scoring ${(r.scored * 100).toFixed(0)}%   pickup ${(r.pickup * 100).toFixed(0)}%   ` +
            `shots/ep ${r.shots.toFixed(2)}   mean return ${r.ret.toFixed(1)}\n`);

console.log(`geometry: best shotBonus available from a release point ${(h.z)} -> rim ${h.z}`);
console.log('  (fly faces yaw=PI at the hoop; release at the grip, 0.42 m below the body)');
for (const alt of [0.42, 1.0]) {
  const row = [];
  for (const dist of [3, 4, 5, 6, 8, 10, 12, 14, 16]) {
    const p = [0, h.y + alt, h.z + dist];
    const g = bestFrom(p, tgt);
    const sup = dist < C.SHOT_MIN_DIST ? '*' : ' ';
    row.push(`${String(dist).padStart(2)}m:${g.best.toFixed(0).padStart(2)}${sup}`);
  }
  console.log(`  release y = rim+${alt.toFixed(2)} m:  ${row.join('  ')}`);
}
console.log(`  * = inside SHOT_MIN_DIST (${C.SHOT_MIN_DIST} m), bonus forced to 0 there\n`);

console.log('detail at 8 m out, release at rim+0.42 m:');
{
  const p = [0, h.y + 0.42, h.z + 8];
  const g = bestFrom(p, tgt);
  console.log(`  best bonus ${g.best.toFixed(1)}  miss ${g.miss.toFixed(2)} m  ` +
              `pitch ${g.pitch.toFixed(2)} rad  J ${g.J.toFixed(1)} m/s`);
}
console.log('\ndetail at 12 m out, release at rim+0.42 m:');
{
  const p = [0, h.y + 0.42, h.z + 12];
  const g = bestFrom(p, tgt);
  console.log(`  best bonus ${g.best.toFixed(1)}  miss ${g.miss.toFixed(2)} m  ` +
              `pitch ${g.pitch.toFixed(2)} rad  J ${g.J.toFixed(1)} m/s`);
}