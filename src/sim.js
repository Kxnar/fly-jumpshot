// Fly + basketball physics, observation encoding and reward.
//
// The fly is a 3-DOF hovering insect: wing stroke amplitude is thrust, and the
// body pitches to redirect that thrust (nose-down = accelerate forward) and
// yaws via left/right stroke asymmetry. Legs grab and release the ball; the
// release impulse is the leg push, so the shot is aimed by where the fly is
// pointing and how hard it pushes.

import { checkRule } from './rule.js';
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

export function makeEnv(rng, rule = 'legacy') {
  return {
    rng, rule: checkRule(rule), crossing: null,
    fly: { p: [0, 0, 0], v: [0, 0, 0], yaw: Math.PI, pitch: 0, yawRate: 0, pitchRate: 0, thrust: 0 },
    ball: { p: [0, 0, 0], v: [0, 0, 0] },
    ballPrevZ: 0,
    holding: false, fromBelow: false,
    carryOffset: [0, 0, 0],
    heldFor: 0,
    cooldown: 0,
    t: 0,
    k: 0,
    scored: false,
    landed: false,
    landedFor: 0,
    reward: 0,
    shots: 0, release: null,
    pickup: false,
    justReleased: false,
    shotBonus: 0,
    bestShotBonus: 0,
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

  env.crossing = null;
  env.ballPrevZ = ball.p[2];
  env.holding = false;
  env.fromBelow = false;
  env.carryOffset.fill(0);
  env.heldFor = 0;
  env.cooldown = 0;
  env.t = 0;
  env.k = 0;
  env.scored = false;
  env.landed = false;
  env.landedFor = 0;
  env.reward = 0;
  env.shots = 0;
  env.release = null;
  env.pickup = false;
  env.justReleased = false;
  env.shotBonus = 0;
  env.bestShotBonus = 0;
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
  // A held ball supports the carrier on contact. Integrate the two as
  // a translating pair, without a bounce or any relative angular motion.
  const attached = env.rule === 'hoop-v2' && env.holding;
  const floor = attached ? Math.max(C.FLY_FLOOR, C.BALL_R - env.carryOffset[1]) : C.FLY_FLOOR;
  if (fly.p[1] < floor) {
    fly.p[1] = floor;
    if (fly.v[1] < 0) fly.v[1] = attached ? 0 : -fly.v[1] * 0.25;
  }
  if (attached) {
    const [x, y, z] = env.ball.p;
    for (let j = 0; j < 3; j++) {
      const pos = fly.p[j] + env.carryOffset[j];
      env.ball.p[j] = j === 1 ? Math.max(C.BALL_R, pos) : pos;
      env.ball.v[j] = fly.v[j];
    }
    if (upThroughHoop(x, y, z, env.ball.p)) env.fromBelow = true;
  }
}

// Passing up through the opening cannot set up a basket on the same possession.
export function upThroughHoop(x, y, z, p, h = C.HOOP) {
  if (!(y <= h.y && p[1] > h.y)) return false;
  const t = (h.y - y) / (p[1] - y);
  return Math.hypot(x + t * (p[0] - x) - h.x, z + t * (p[2] - z) - h.z) < h.r;
}

export function downwardCrossing(x, y, z, p, h = C.HOOP) {
  if (!(y > h.y && p[1] <= h.y)) return null;
  const fraction = (y - h.y) / (y - p[1]);
  const cx = x + fraction * (p[0] - x), cz = z + fraction * (p[2] - z);
  return { point: [cx, h.y, cz], offset: Math.hypot(cx - h.x, cz - h.z), fraction };
}

function advanceBall(p, v, dt, floor = -Infinity) {
  let hit = false;
  const speed = Math.hypot(v[0], v[1], v[2]);
  const drag = C.BALL_DRAG * speed;
  for (let j = 0; j < 3; j++) {
    v[j] -= drag * v[j] * dt;
    if (j === 1) v[j] -= C.G * dt;
    const next = p[j] + v[j] * dt;
    if (j === 1 && next < floor) {
      hit = true;
      p[j] = floor;
    } else p[j] = next;
  }
  return hit;
}

// Grade even short releases. Find the closest point on the descending
// segments of the same damped flight the simulator will integrate.
export function hoopMiss(position, velocity, requireHeight = false) {
  const p = position.slice(), v = velocity.slice(), h = C.HOOP;
  let best = Infinity;
  do {
    const x = p[0] - h.x, y = p[1] - h.y, z = p[2] - h.z;
    advanceBall(p, v, C.CONTROL_DT);
    if (v[1] > 0) continue;
    if (requireHeight && !Number.isFinite(best) && y <= 0) return Infinity;
    const dx = v[0] * C.CONTROL_DT, dy = v[1] * C.CONTROL_DT, dz = v[2] * C.CONTROL_DT;
    const dot = x * dx + y * dy + z * dz;
    const t = Math.max(0, Math.min(1, -dot / (dx * dx + dy * dy + dz * dz || 1)));
    best = Math.min(best, Math.hypot(x + t * dx, y + t * dy, z + t * dz));
  } while (p[1] > C.BALL_R || v[1] > 0);
  return best;
}

function ballStep(env, dt) {
  const { ball } = env;
  const h = C.HOOP;
  const x = ball.p[0], y = ball.p[1];
  env.ballPrevZ = ball.p[2];
  const hit = advanceBall(ball.p, ball.v, dt, env.rule === 'hoop-v2' ? C.BALL_R : -Infinity);
  if (env.rule !== 'legacy') {
    if (env.rule === 'hoop-v2' && upThroughHoop(x, y, env.ballPrevZ, ball.p)) env.fromBelow = true;
    env.crossing = downwardCrossing(x, y, env.ballPrevZ, ball.p);
    if (!env.fromBelow && env.crossing && env.crossing.offset < h.r - C.BALL_R) env.scored = true;
  }

  if (hit || ball.p[1] < C.BALL_R) {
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
  if (env.rule === 'legacy' && env.ballPrevZ > h.z && ball.p[2] <= h.z && ball.v[2] < -0.1) {
    const off = Math.hypot(ball.p[0] - h.x, ball.p[1] - h.y);
    if (off < h.r + C.BALL_R * 0.3) env.scored = true;
  }
}

// Closest approach of a ballistic trajectory to a point. Scoring only on the
// rim-plane crossing makes "let go" a pure step function, so this grades the
// release instead: how far would this shot miss if nothing else touched it?
//
// With r = p - tgt and w = (0, -g/2, 0), the squared distance along the arc is
//
//   f(t) = |r + v t + w t^2|^2
//        = (g^2/4) t^4 - g*v1 t^3 + (v.v - g*ry) t^2 + 2(r.v) t + r.r
//
// The linear term 2(r.v)t has to be there. Folding it into the t^2 coefficient
// minimises something that is not the distance to the rim, and when the
// malformed quartic has no positive stationary point it silently returns the
// t = 0 value -- i.e. "your miss equals how far you are from the basket right
// now", which is a constant, not a grading of the release.
//
// A grid scan plus golden-section refinement finds the interior minimum
// without the discriminant test that made the old version fall over.
export function shotMiss(p, v, tgt) {
  const g = C.G;
  const rx = p[0] - tgt[0], ry = p[1] - tgt[1], rz = p[2] - tgt[2];
  const A = (g * g) / 4;
  const B = -g * v[1];
  const C2 = v[0] * v[0] + v[1] * v[1] + v[2] * v[2] - g * ry;
  const C1 = 2 * (rx * v[0] + ry * v[1] + rz * v[2]);
  const D = rx * rx + ry * ry + rz * rz;

  const f = (t) => A * t * t * t * t + B * t * t * t + C2 * t * t + C1 * t + D;

  // stop the arc where it meets the deck
  const disc = v[1] * v[1] + 2 * g * (p[1] - C.BALL_R);
  const tMax = disc <= 0 ? 0 : (v[1] + Math.sqrt(disc)) / g;
  if (!(tMax > 0)) return Math.hypot(rx, ry, rz);

  const N = 96;
  let bt = 0, bf = Infinity;
  for (let i = 0; i <= N; i++) {
    const t = (i / N) * tMax;
    const val = f(t);
    if (val < bf) { bf = val; bt = t; }
  }

  // golden-section refine around the grid minimum
  let lo = Math.max(0, bt - tMax / N);
  let hi = Math.min(tMax, bt + tMax / N);
  const phi = (Math.sqrt(5) - 1) / 2;
  let c = hi - phi * (hi - lo);
  let d = lo + phi * (hi - lo);
  let fc = f(c), fd = f(d);
  for (let k = 0; k < 40; k++) {
    if (fc < fd) { hi = d; d = c; fd = fc; c = hi - phi * (hi - lo); fc = f(c); }
    else { lo = c; c = d; fc = fd; d = lo + phi * (hi - lo); fd = f(d); }
  }
  return Math.sqrt(Math.max(0, Math.min(bf, f((lo + hi) / 2), f(0), f(tMax))));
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
      if (env.rule === 'hoop-v2') {
        env.fromBelow = false;
        // Inelastic catch at the contact point. RECOIL gives the ball/fly
        // mass ratio implied by the existing release impulse.
        for (let j = 0; j < 3; j++) {
          env.carryOffset[j] = ball.p[j] - fly.p[j];
          fly.v[j] = (fly.v[j] + C.RECOIL * ball.v[j]) / (1 + C.RECOIL);
          ball.v[j] = fly.v[j];
        }
      }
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
    const miss = env.rule !== 'legacy' ? hoopMiss(ball.p, ball.v, env.requireHeight) : shotMiss(grip, ball.v, [h.x, h.y, h.z]);
    env.release = { rimDist, speed: Math.hypot(...ball.v), miss };
    if (env.rule === 'hoop-v2') {
      env.release.position = ball.p.slice();
      env.release.velocity = ball.v.slice();
    }
    env.shotBonus = rimDist >= C.SHOT_MIN_DIST
      ? C.SHOT_BONUS_MAX * Math.max(0, 1 - miss / C.SHOT_MISS_SCALE)
      : 0;
    env.justReleased = true;
    env.holding = false;
    env.cooldown = C.RELEASE_COOLDOWN;
    env.shots++;
  }

  if (env.holding && env.rule !== 'hoop-v2') {
    ball.p[0] = grip[0]; ball.p[1] = grip[1]; ball.p[2] = grip[2];
    ball.v[0] = fly.v[0]; ball.v[1] = fly.v[1]; ball.v[2] = fly.v[2];
  }
}

// What the fly is currently trying to close on: the ball while empty-handed,
// the rim once it has the ball. Shaping pays on the *change* in this distance,
// so standing still earns nothing and letting the ball go costs nothing either
// -- the release is paid for separately by the graded shot bonus.
function objectiveDist(env, carrying) {
  const f = env.fly.p;
  if (carrying) {
    const h = C.HOOP;
    return dist(f[0], f[1], f[2], h.x, h.y, h.z);
  }
  const b = env.ball.p;
  return dist(f[0], f[1], f[2], b[0], b[1], b[2]);
}

export function done(env) {
  // No extra decisions after the buzzer. Follow a released ball until
  // it descends through rim height or can no longer reach it.
  const inFlight = env.rule !== 'legacy' && !env.holding && env.shots > 0 &&
    (env.ball.p[1] > C.HOOP.y || env.ball.v[1] > 0);
  return (env.k >= C.EPISODE_STEPS && !inFlight) || env.scored || env.landed ||
         Math.abs(env.ball.p[0]) > C.BOUNDS.x ||
         env.ball.p[2] < C.BOUNDS.zBack || env.ball.p[2] > C.BOUNDS.zFront;
}

// One control step. `act` holds ACT values: pitch, yaw, thrust, grab, shot power,
// each in [-1, 1] except thrust and shot power which are read on [0, 1].
export function step(env, act) {
  if (env.rule !== 'legacy' && env.k >= C.EPISODE_STEPS) {
    ballStep(env, C.CONTROL_DT);
    env.t += C.CONTROL_DT;
    env.k++;
    if (env.scored) env.reward += C.SCORE_BONUS;
    return done(env);
  }
  if (env.cooldown > 0) env.cooldown = Math.max(0, env.cooldown - C.CONTROL_DT);

  // Freeze the objective across the step. Picking the ball up (or letting it
  // go) swaps the target, and without this the potential would teleport and
  // pay out a shaping jump the fly did not earn by moving.
  const carrying = env.holding;
  const dPrev = objectiveDist(env, carrying);

  const prevScored = env.scored;
  env.crossing = null;
  legStep(env, act);
  for (let s = 0; s < C.SUBSTEPS; s++) flyStep(env, act, C.DT);
  if (!env.holding) ballStep(env, C.DT * C.SUBSTEPS);

  env.t += C.CONTROL_DT;
  env.k++;

  // Potential-based shaping: credit for closing on the objective, taken back
  // on retreat, minus a time cost so stalling is never free.
  env.reward += C.POTENTIAL_K * (dPrev - objectiveDist(env, carrying));
  env.reward -= C.TIME_COST;

  // Carrying stipend, paid only where carrying is useful: inside the shooting
  // range of the rim, and fading the longer the ball is held. A flat stipend
  // made "hold it forever" a local optimum worth 14.0 per episode that every
  // connectome variant settled into instead of learning to shoot.
  if (carrying) {
    let hold = C.HOLD_BONUS;
    if (C.HOLD_RADIUS > 0) {
      const h = C.HOOP;
      if (dist(env.fly.p[0], env.fly.p[1], env.fly.p[2], h.x, h.y, h.z) > C.HOLD_RADIUS) hold = 0;
    }
    if (C.HOLD_DECAY !== 1) hold *= Math.pow(C.HOLD_DECAY, env.heldFor);
    env.reward += hold;
    env.heldFor++;
  } else {
    env.heldFor = 0;
  }

  if (env.justReleased) {
    env.reward += C.SHOT_BONUS_CAP
      ? Math.max(0, env.shotBonus - env.bestShotBonus)
      : env.shotBonus;
    env.bestShotBonus = Math.max(env.bestShotBonus, env.shotBonus);
    env.justReleased = false;
    env.shotBonus = 0;
  }
  if (!prevScored && env.scored && (env.rule !== 'legacy' || !carrying)) {
    env.reward += C.SCORE_BONUS;
  }
  return done(env);
}

export function runEpisode(env, policyFn, rng) {
  reset(env, rng);
  const act = new Float64Array(C.ACT);
  let steps = 0;
  for (;;) {
    if (env.k < C.EPISODE_STEPS) policyFn(observe(env), act);
    if (step(env, act)) break;
    steps++;
  }
  return { reward: env.reward, scored: env.scored, steps, shots: env.shots, pickup: env.pickup };
}