// Fly + basketball physics, observation encoding and reward.
//
// The fly is a 3-DOF hovering insect: wing stroke amplitude is thrust, and the
// body pitches to redirect that thrust (nose-down = accelerate forward) and
// yaws via left/right stroke asymmetry. Legs grab and release the ball; the
// release impulse is the leg push, so the shot is aimed by where the fly is
// pointing and how hard it pushes.

import * as C from './config.js';

export function makeRng(seed) {
  let a = seed >>> 0;
  return function rng() {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

const dist = (ax, ay, az, bx, by, bz) => Math.hypot(ax - bx, ay - by, az - bz);

// Body frame: yaw rotates the flat heading around +Y, pitch tilts about the
// body's right axis. The basis is orthonormal by construction.
export function bodyAxes(yaw, pitch, out = {}) {
  const sy = Math.sin(yaw), cy = Math.cos(yaw);
  const sp = Math.sin(pitch), cp = Math.cos(pitch);
  out.fx = sy * cp; out.fy = sp; out.fz = cy * cp;   // forward
  out.ux = -sy * sp; out.uy = cp; out.uz = -cy * sp; // up
  return out;
}

export function makeEnv(rng) {
  return {
    rng,
    fly: { p: [0, 0, 0], v: [0, 0, 0], yaw: Math.PI, pitch: 0, yawRate: 0, pitchRate: 0, thrust: 0 },
    ball: { p: [0, 0, 0], v: [0, 0, 0] },
    ballPrevZ: 0,
    holding: false,
    cooldown: 0,
    t: 0,
    k: 0,
    scored: false,
    landed: false,
    landedFor: 0,
    reward: 0,
    shots: 0,
    pickup: false,
    justReleased: false,
    shotBonus: 0,
  };
}

export function reset(env, rng = env.rng) {
  const { fly, ball } = env;
  fly.p[0] = (rng() * 2 - 1) * 1.5;
  fly.p[1] = 3.1 + rng() * 0.7;
  fly.p[2] = 4.0 + rng() * 1.6;
  fly.v[0] = fly.v[1] = fly.v[2] = 0;
  fly.yaw = Math.PI + (rng() * 2 - 1) * 0.25;  // face the hoop, which sits at -z
  fly.pitch = 0;
  fly.yawRate = fly.pitchRate = 0;
  fly.thrust = 0.40;

  ball.p[0] = (rng() * 2 - 1) * 2.6;
  ball.p[1] = C.BALL_R;
  ball.p[2] = 1.2 + rng() * 2.8;
  ball.v[0] = ball.v[1] = ball.v[2] = 0;

  env.ballPrevZ = ball.p[2];
  env.holding = false;
  env.cooldown = 0;
  env.t = 0;
  env.k = 0;
  env.scored = false;
  env.landed = false;
  env.landedFor = 0;
  env.reward = 0;
  env.shots = 0;
  env.pickup = false;
  env.justReleased = false;
  env.shotBonus = 0;
  return env;
}

// --- observation ------------------------------------------------------------

const obsBuf = new Float64Array(C.OBS);
const ax = {};

export function observe(env) {
  const { fly, ball } = env;
  const h = C.HOOP;
  bodyAxes(fly.yaw, fly.pitch, ax);

  // Aim point: the rim while carrying (fly there, aim, let go), the ball while empty.
  const tx = env.holding ? h.x : ball.p[0];
  const ty = env.holding ? h.y : ball.p[1];
  const tz = env.holding ? h.z : ball.p[2];

  let dx = tx - fly.p[0], dy = ty - fly.p[1], dz = tz - fly.p[2];
  const d = Math.hypot(dx, dy, dz) || 1;
  dx /= d; dy /= d; dz /= d;

  let i = 0;
  obsBuf[i++] = dx; obsBuf[i++] = dy; obsBuf[i++] = dz;                 // 0-2  unit vector to aim point
  obsBuf[i++] = d / C.DIST_SCALE;                                        // 3    range to aim point
  obsBuf[i++] = fly.v[0] / 10; obsBuf[i++] = fly.v[1] / 10; obsBuf[i++] = fly.v[2] / 10; // 4-6
  obsBuf[i++] = fly.p[1] / C.DIST_SCALE;                                 // 7    altitude
  obsBuf[i++] = (ball.p[0] - h.x) / C.DIST_SCALE;                        // 8-10 ball offset from rim
  obsBuf[i++] = (ball.p[1] - h.y) / C.DIST_SCALE;
  obsBuf[i++] = (ball.p[2] - h.z) / C.DIST_SCALE;
  obsBuf[i++] = ball.v[0] / 10; obsBuf[i++] = ball.v[1] / 10; obsBuf[i++] = ball.v[2] / 10; // 11-13
  obsBuf[i++] = -Math.sin(fly.yaw);                                      // 14   heading
  obsBuf[i++] = -Math.cos(fly.yaw);
  obsBuf[i++] = Math.sin(fly.pitch);                                     // 16
  obsBuf[i++] = fly.pitchRate / C.PITCH_RATE_MAX;                        // 17
  obsBuf[i++] = fly.yawRate / C.YAW_RATE_MAX;                            // 18
  obsBuf[i++] = fly.thrust;                                              // 19   current wing stroke
  obsBuf[i++] = env.holding ? 1 : 0;                                     // 20   carrying
  obsBuf[i++] = ball.p[1] < C.GRAB_MAX_HEIGHT ? 1 : 0;                  // 21   ball in leg reach
  obsBuf[i++] = env.cooldown > 0 ? 1 : 0;                                // 22   post-shot cooldown
  obsBuf[i++] = ax.ux; obsBuf[i++] = ax.uy; obsBuf[i++] = ax.uz;         // 23-25 body up axis
  return obsBuf;
}

// --- physics ----------------------------------------------------------------

const grip = [0, 0, 0];

function flyStep(env, act, dt) {
  const { fly } = env;
  const thrust = Math.min(1, Math.max(0, act[2]));
  fly.thrust = thrust;

  // Body rates: wing-beat asymmetry drives yaw, abdomen tilt drives pitch.
  const k = Math.min(1, C.ANG_K * dt);
  fly.pitchRate += (act[0] * C.PITCH_RATE_MAX - fly.pitchRate) * k;
  fly.yawRate += (act[1] * C.YAW_RATE_MAX - fly.yawRate) * k;
  fly.pitch = Math.max(-C.PITCH_LIMIT, Math.min(C.PITCH_LIMIT, fly.pitch + fly.pitchRate * dt));
  fly.yaw += fly.yawRate * dt;

  bodyAxes(fly.yaw, fly.pitch, ax);
  const speed = Math.hypot(fly.v[0], fly.v[1], fly.v[2]);
  const drag = C.FLY_LIN_DRAG + C.FLY_QUAD_DRAG * speed;

  for (let j = 0; j < 3; j++) {
    const u = j === 0 ? ax.ux : j === 1 ? ax.uy : ax.uz;
    let a = u * thrust * C.THRUST_MAX - drag * fly.v[j];
    if (j === 1) a -= C.G;
    fly.v[j] += a * dt;
    fly.p[j] += fly.v[j] * dt;
  }
  if (fly.p[1] < C.FLY_FLOOR) {
    fly.p[1] = C.FLY_FLOOR;
    if (fly.v[1] < 0) fly.v[1] = -fly.v[1] * 0.25;
  }
}

function ballStep(env, dt) {
  const { ball } = env;
  const h = C.HOOP;
  const speed = Math.hypot(ball.v[0], ball.v[1], ball.v[2]);
  const drag = C.BALL_DRAG * speed;

  env.ballPrevZ = ball.p[2];
  for (let j = 0; j < 3; j++) {
    ball.v[j] -= drag * ball.v[j] * dt;
    if (j === 1) ball.v[j] -= C.G * dt;
    ball.p[j] += ball.v[j] * dt;
  }

  if (ball.p[1] < C.BALL_R) {
    ball.p[1] = C.BALL_R;
    if (ball.v[1] < 0) ball.v[1] = -ball.v[1] * C.BALL_RESTITUTION;
    ball.v[0] *= C.BALL_FRICTION;
    ball.v[2] *= C.BALL_FRICTION;
  }
  // Ball parked on the deck with nobody shooting it: no shot left to take.
  // The grace period matters because the ball *starts* at rest on the deck.
  if (env.t > C.PICKUP_GRACE) {
    if (ball.p[1] <= C.BALL_R + 1e-3 && Math.hypot(ball.v[0], ball.v[2]) < 0.35) {
      env.landedFor += dt;
      if (env.landedFor > 0.5) env.landed = true;
    } else {
      env.landedFor = 0;
    }
  }

  // Rim-plane crossing: swish if it passes inside the ring.
  if (env.ballPrevZ > h.z && ball.p[2] <= h.z && ball.v[2] < -0.1) {
    const off = Math.hypot(ball.p[0] - h.x, ball.p[1] - h.y);
    if (off < h.r + C.BALL_R * 0.3) env.scored = true;
  }
}

// Closest approach of a ballistic trajectory to a point. Scoring only on the
// rim-plane crossing makes "let go" a pure step function, so this grades the
// release instead: how far would this shot miss if nothing else touched it?
function shotMiss(p, v, tgt) {
  const g = C.G;
  const rx = p[0] - tgt[0], ry = p[1] - tgt[1], rz = p[2] - tgt[2];
  const A = (g * g) / 4;
  const B = -g * v[1];
  const Cc = 2 * (rx * v[0] + ry * v[1] + rz * v[2]) +
             (v[0] * v[0] + v[1] * v[1] + v[2] * v[2] - g * ry);
  const D = rx * rx + ry * ry + rz * rz;

  let best = D;                                   // t = 0
  const disc = 9 * B * B - 32 * A * Cc;          // f'(t) = t (4A t^2 + 3B t + 2C)
  if (disc >= 0) {
    const sq = Math.sqrt(disc);
    for (const t of [(-3 * B + sq) / (8 * A), (-3 * B - sq) / (8 * A)]) {
      if (t <= 0) continue;
      const f = A * t * t * t * t + B * t * t * t + Cc * t * t + D;
      if (f >= 0 && f < best) best = f;
    }
  }
  return Math.sqrt(best);
}

function legStep(env, act) {
  const { fly, ball } = env;
  bodyAxes(fly.yaw, fly.pitch, ax);

  grip[0] = fly.p[0] + ax.fx * C.GRAB_FWD;
  grip[1] = fly.p[1] - C.GRAB_DOWN;
  grip[2] = fly.p[2] + ax.fz * C.GRAB_FWD;

  if (!env.holding) {
    const near = dist(grip[0], grip[1], grip[2], ball.p[0], ball.p[1], ball.p[2]) < C.GRAB_RANGE;
    if (act[3] > 0 && env.cooldown <= 0 && near && ball.p[1] < C.GRAB_MAX_HEIGHT) {
      env.holding = true;
      env.pickup = true;
    }
  } else if (act[3] < 0) {
    const shot = Math.min(1, Math.max(0, act[4]));
    const J = C.RELEASE_MIN + (C.RELEASE_MAX - C.RELEASE_MIN) * shot;
    for (let j = 0; j < 3; j++) {
      const f = j === 0 ? ax.fx : j === 1 ? ax.fy : ax.fz;
      const u = j === 0 ? ax.ux : j === 1 ? ax.uy : ax.uz;
      ball.v[j] = fly.v[j] + f * J + u * 0.12 * J;  // leg push along the body axis, plus lift
      fly.v[j] -= f * J * C.RECOIL;                 // and the fly gets pushed back
    }
    const h = C.HOOP;
    const rimDist = dist(fly.p[0], fly.p[1], fly.p[2], h.x, h.y, h.z);
    const miss = shotMiss(grip, ball.v, [h.x, h.y, h.z]);
    env.shotBonus = rimDist >= C.SHOT_MIN_DIST
      ? C.SHOT_BONUS_MAX * Math.max(0, 1 - miss / C.SHOT_MISS_SCALE)
      : 0;
    env.justReleased = true;
    env.holding = false;
    env.cooldown = C.RELEASE_COOLDOWN;
    env.shots++;
  }

  if (env.holding) {
    ball.p[0] = grip[0]; ball.p[1] = grip[1]; ball.p[2] = grip[2];
    ball.v[0] = fly.v[0]; ball.v[1] = fly.v[1]; ball.v[2] = fly.v[2];
  }
}

function shapeReward(env) {
  const { fly, ball } = env;
  const h = C.HOOP;
  if (env.holding) {
    const rimDist = dist(fly.p[0], fly.p[1], fly.p[2], h.x, h.y, h.z);
    const rx = h.x - fly.p[0], rz = h.z - fly.p[2];
    const rl = Math.hypot(rx, rz) || 1;
    const noseOn = (ax.fx * rx + ax.fz * rz) / rl;   // +1 nose pointed at the rim
    return 1.2 * (1 - Math.min(1, rimDist / 18)) + 1.2 * noseOn;
  }
  const bd = dist(ball.p[0], ball.p[1], ball.p[2], h.x, h.y, h.z);
  let r = 2.5 * (1 - Math.min(1, bd / 16));
  if (bd < 14 && ball.p[1] > 0.6) r += 0.5;           // keep the ball alive and in play
  return r;
}

export function done(env) {
  return env.k >= C.EPISODE_STEPS || env.scored || env.landed ||
         Math.abs(env.ball.p[0]) > C.BOUNDS.x ||
         env.ball.p[2] < C.BOUNDS.zBack || env.ball.p[2] > C.BOUNDS.zFront;
}

// One control step. `act` holds ACT values: pitch, yaw, thrust, grab, shot power,
// each in [-1, 1] except thrust and shot power which are read on [0, 1].
export function step(env, act) {
  if (env.cooldown > 0) env.cooldown = Math.max(0, env.cooldown - C.CONTROL_DT);

  const prevScored = env.scored;
  legStep(env, act);
  for (let s = 0; s < C.SUBSTEPS; s++) flyStep(env, act, C.DT);
  if (!env.holding) ballStep(env, C.DT * C.SUBSTEPS);

  env.t += C.CONTROL_DT;
  env.k++;

  if (env.justReleased) {
    env.reward += env.shotBonus;
    env.justReleased = false;
    env.shotBonus = 0;
  } else if (!prevScored && env.scored) {
    env.reward += C.SCORE_BONUS;
  } else {
    env.reward += shapeReward(env) - 0.02;
  }
  return done(env);
}

export function runEpisode(env, policyFn, rng) {
  reset(env, rng);
  const act = new Float64Array(C.ACT);
  let steps = 0;
  while (steps < C.EPISODE_STEPS) {
    policyFn(observe(env), act);
    if (step(env, act)) break;
    steps++;
  }
  return { reward: env.reward, scored: env.scored, steps, shots: env.shots, pickup: env.pickup };
}