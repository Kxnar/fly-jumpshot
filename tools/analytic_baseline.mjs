// Exact damped-ballistic analytic baseline: a non-ML physics ceiling.
//
// Two pieces, both built straight from the equations in src/sim.js:
//
//   1. `rolloutBall` / `solveBallisticRelease` / `solveReleaseImpulse`:
//      a boundary-value solver for the released ball that integrates the
//      simulator's OWN discrete ball update (one semi-implicit Euler step of
//      dt = DT * SUBSTEPS per control step, quadratic drag BALL_DRAG*|v|*v,
//      gravity G, deck bounce) and scores crossings with the simulator's OWN
//      legacy vertical target or descending horizontal hoop rule.
//
//   2. `makeAnalyticPolicy()`: a closed-loop flight + grab + carry + aim +
//      release controller with exactly the `(obs, act) -> void` interface the
//      neural brains use. It reads ONLY the 26 observables in `obs` -- the
//      relative geometry, velocities and attitude are all decodable from them
//      (see `decodeObs`) -- and never touches the env. No oracle state.
//
// CLI:
//   node tools/analytic_baseline.mjs --seed 77777 --episodes 200 [--json out.json]
//
// Eval hygiene: never run this on the locked final seed 900001.

import { writeFileSync } from 'node:fs';
import { pathToFileURL } from 'node:url';

import * as C from '../src/config.js';
import { checkRule } from '../src/rule.js';
import { checkBanks, LOCKED_EVAL_SEEDS } from './evalkit.mjs';
import { upThroughHoop, downwardCrossing, makeEnv, makeRng, reset, observe, step } from '../src/sim.js';

export const BALL_DT = C.DT * C.SUBSTEPS;            // the ball integrates once per control step
export const HOOP_P = Object.freeze([C.HOOP.x, C.HOOP.y, C.HOOP.z]);
export const SCORE_R = C.HOOP.r + C.BALL_R * 0.3;      // the sim's swish radius in the rim plane
export const LOCKED_SEED = 900001;
export const LOCKED_SEEDS = LOCKED_EVAL_SEEDS;
const scoreRadius = rule => rule !== 'legacy' ? C.HOOP.r - C.BALL_R : SCORE_R;
const LIFT = 0.12;                                     // release lift fraction along the body up axis (sim.js)

// --- exact ball forward model -------------------------------------------------

// Integrate a free ball with the simulator's update, starting from the state the
// sim's ballStep would see on the release step. Returns the sim's verdict plus
// continuous diagnostics:
//   scored      the selected rule's verdict
//   offset      interpolated for hoop, end of step for legacy
//   miss        offset of the *interpolated* plane intersection (the geometric miss)
//   cross       interpolated intersection point, or null if it never crossed
//   closest     closest discrete approach to the rim centre (3D), always defined
//   steps       control steps until the crossing (or until it gave up)
export function rolloutBall(p0, v0, opts = {}) {
  const rim = opts.rim ?? HOOP_P;
  const maxSteps = opts.maxSteps ?? C.EPISODE_STEPS;
  const dt = opts.dt ?? BALL_DT;
  const drag = opts.drag ?? C.BALL_DRAG;
  const g = opts.g ?? C.G;
  const rule = checkRule(opts.rule ?? 'legacy');
  const rimR = opts.scoreR ?? scoreRadius(rule);
  const target = { x: rim[0], y: rim[1], z: rim[2], r: C.HOOP.r };
  let fromBelow = false;
  let px = p0[0], py = p0[1], pz = p0[2];
  let vx = v0[0], vy = v0[1], vz = v0[2];
  let closest = Math.hypot(px - rim[0], py - rim[1], pz - rim[2]);
  const res = {
    scored: false, crossed: false, offset: Infinity, miss: Infinity, cross: null,
    closest, steps: maxSteps, vCross: null, apex: py,
  };
  for (let k = 0; k < maxSteps; k++) {
    const prevX = px, prevY = py, prevZ = pz;
    const sp = Math.hypot(vx, vy, vz);
    const d = drag * sp;
    vx -= d * vx * dt;
    vy -= d * vy * dt;
    vy -= g * dt;
    vz -= d * vz * dt;
    px += vx * dt; py += vy * dt; pz += vz * dt;
    if (py < C.BALL_R) {
      py = C.BALL_R;
      if (vy < 0) vy = -vy * C.BALL_RESTITUTION;
      vx *= C.BALL_FRICTION;
      vz *= C.BALL_FRICTION;
    }
    if (py > res.apex) res.apex = py;
    const dd = Math.hypot(px - rim[0], py - rim[1], pz - rim[2]);
    if (dd < closest) closest = dd;
    if (rule !== 'legacy') {
      if (rule === 'hoop-v2' && upThroughHoop(prevX, prevY, prevZ, [px, py, pz], target)) fromBelow = true;
      const crossing = downwardCrossing(prevX, prevY, prevZ, [px, py, pz], target);
      if (crossing) {
        return { ...res, crossed: true, cross: crossing.point, offset: crossing.offset,
          miss: crossing.offset, scored: !fromBelow && crossing.offset < rimR, closest, steps: k + 1, vCross: [vx, vy, vz] };
      }
      if (py <= rim[1] && vy <= 0) { res.steps = k + 1; break; }
    } else if (prevZ > rim[2] && pz <= rim[2]) {
      const f = (prevZ - rim[2]) / (prevZ - pz);
      const cx = prevX + f * (px - prevX), cy = prevY + f * (py - prevY);
      res.crossed = true;
      res.cross = [cx, cy, rim[2]];
      res.miss = Math.hypot(cx - rim[0], cy - rim[1]);
      res.offset = Math.hypot(px - rim[0], py - rim[1]);
      res.vCross = [vx, vy, vz];
      res.scored = vz < -0.1 && res.offset < rimR;
      res.steps = k + 1;
      break;
    }
    // Drag only rescales v, and the deck only rescales vz, so vz never changes
    // sign: once it is moving away from the plane it can never come back.
    if (rule === 'legacy' && pz > rim[2] && vz >= 0) { res.steps = k + 1; break; }
    if (Math.abs(px) > C.BOUNDS.x || pz < C.BOUNDS.zBack || pz > C.BOUNDS.zFront) { res.steps = k + 1; break; }
  }
  res.closest = closest;
  return res;
}

// Smooth scalar the solvers minimise: the interpolated in-plane miss when the
// ball reaches the plane, otherwise a penalty that still grows with how far it
// fell short, so a 1D search has a slope to follow.
function missCost(r) {
  return r.crossed ? r.miss : 10 + r.closest;
}

function dirFrom(elev, az) {
  const ce = Math.cos(elev);
  return [Math.sin(az) * ce, Math.sin(elev), Math.cos(az) * ce];
}

// Damped ballistic boundary-value problem: find the release velocity that puts
// the ball through the rim centre under the simulator's exact discrete drag +
// gravity integration.
//
//   ballPos   release point (the ball's position on the release step)
//   rimPos    target (defaults to the hoop centre)
//   opts.elevation   fix the launch elevation (rad); otherwise the
//                    minimum-speed elevation is found by golden section
//   opts.baseVel     carrier velocity added to the launch (the fly's own v)
//
// Unknowns are (azimuth, speed) at a given elevation; residual is the 2D
// in-plane error of the interpolated crossing. Damped Newton with a
// finite-difference Jacobian; typically converges to < 1e-9 m in 3-6 steps.
export function solveBallisticRelease(ballPos, rimPos = HOOP_P, opts = {}) {
  const base = opts.baseVel ?? [0, 0, 0];
  const rim = rimPos;
  const maxIter = opts.maxIter ?? 40;
  const tol = opts.tol ?? 1e-9;
  const rollOpts = { ...opts, rim };

  const solveAt = (elev) => {
    // initial guess: vacuum, carrier-free speed for this elevation
    const dx = rim[0] - ballPos[0], dz = rim[2] - ballPos[2];
    const R = Math.hypot(dx, dz);
    const dy = rim[1] - ballPos[1];
    const ce = Math.cos(elev);
    const den = 2 * ce * ce * (R * Math.tan(elev) - dy);
    let s = den > 0 ? Math.sqrt((C.G * R * R) / den) : 12;
    let az = Math.atan2(dx, dz);
    s = Math.max(0.5, Math.min(60, s * 1.05));

    const resid = (a, sp) => {
      const dir = dirFrom(elev, a);
      const v = [base[0] + sp * dir[0], base[1] + sp * dir[1], base[2] + sp * dir[2]];
      const r = rolloutBall(ballPos, v, rollOpts);
      if (!r.crossed) return { r, v, e: null };
      const axis = (opts.rule ?? 'legacy') !== 'legacy' ? 2 : 1;
      return { r, v, e: [r.cross[0] - rim[0], r.cross[axis] - rim[axis]] };
    };

    let cur = resid(az, s);
    // bracket: grow the speed until the ball reaches the plane at all
    for (let k = 0; k < 40 && !cur.e; k++) { s *= 1.15; cur = resid(az, s); }
    if (!cur.e) return { ok: false, elev, az, s, cur, iter: 0 };

    let iter = 0;
    for (; iter < maxIter; iter++) {
      const err = Math.hypot(cur.e[0], cur.e[1]);
      if (err < tol) break;
      const ha = 1e-6, hs = 1e-6 * Math.max(1, s);
      const ra = resid(az + ha, s), rs = resid(az, s + hs);
      if (!ra.e || !rs.e) { s *= 1.02; cur = resid(az, s); continue; }
      const J00 = (ra.e[0] - cur.e[0]) / ha, J10 = (ra.e[1] - cur.e[1]) / ha;
      const J01 = (rs.e[0] - cur.e[0]) / hs, J11 = (rs.e[1] - cur.e[1]) / hs;
      const det = J00 * J11 - J01 * J10;
      if (!Number.isFinite(det) || Math.abs(det) < 1e-14) break;
      let da = -(J11 * cur.e[0] - J01 * cur.e[1]) / det;
      let ds = -(-J10 * cur.e[0] + J00 * cur.e[1]) / det;
      // damped step with backtracking on the residual norm
      let lam = 1, next = null;
      for (let b = 0; b < 20; b++) {
        const cand = resid(az + lam * da, Math.max(0.1, s + lam * ds));
        if (cand.e && Math.hypot(cand.e[0], cand.e[1]) < err) { next = cand; break; }
        lam *= 0.5;
      }
      if (!next) break;
      az += lam * da; s = Math.max(0.1, s + lam * ds); cur = next;
    }
    return { ok: true, elev, az, s, cur, iter };
  };

  let best;
  if (opts.elevation !== undefined) {
    best = solveAt(opts.elevation);
  } else {
    // golden section over elevation for the minimum release speed
    let lo = 0.05, hi = 1.40;
    const phi = (Math.sqrt(5) - 1) / 2;
    const cost = (e) => { const r = solveAt(e); return { r, c: r.ok && r.cur.r.miss < 1e-3 ? r.s : Infinity }; };
    let c = hi - phi * (hi - lo), d = lo + phi * (hi - lo);
    let fc = cost(c), fd = cost(d);
    for (let k = 0; k < 30; k++) {
      if (fc.c < fd.c) { hi = d; d = c; fd = fc; c = hi - phi * (hi - lo); fc = cost(c); }
      else { lo = c; c = d; fc = fd; d = lo + phi * (hi - lo); fd = cost(d); }
    }
    best = (fc.c < fd.c ? fc : fd).r;
  }
  const r = best.cur.r;
  return {
    converged: best.ok && r.crossed && r.miss < 1e-6,
    v: best.cur.v,
    speed: best.s,
    elevation: best.elev,
    azimuth: best.az,
    miss: r.miss,
    offset: r.offset,
    scored: r.scored,
    flightSteps: r.steps,
    flightTime: r.steps * (opts.dt ?? BALL_DT),
    iterations: best.iter,
    rollout: r,
  };
}

// --- the sim's release map ---------------------------------------------------

// Ball velocity the sim produces for leg impulse J at the current attitude:
// v_ball = v_fly + J * (f + 0.12 u)   (sim.js legStep)
export function releaseVelocity(flyV, f, u, J, out = [0, 0, 0]) {
  for (let j = 0; j < 3; j++) out[j] = flyV[j] + f[j] * J + u[j] * LIFT * J;
  return out;
}

export const shotFromImpulse = (J) => (J - C.RELEASE_MIN) / (C.RELEASE_MAX - C.RELEASE_MIN);
export const impulseFromShot = (s) => C.RELEASE_MIN + (C.RELEASE_MAX - C.RELEASE_MIN) * Math.min(1, Math.max(0, s));

// With the attitude frozen (it is, on the release step), the only free release
// variable is the leg impulse J in [RELEASE_MIN, RELEASE_MAX]. 1D search: grid
// then golden refinement on the interpolated miss, then the sim's own verdict.
export function solveReleaseImpulse(ballPos, flyV, f, u, opts = {}) {
  const v = [0, 0, 0];
  const evalJ = (J) => rolloutBall(ballPos, releaseVelocity(flyV, f, u, J, v), opts);
  const N = opts.grid ?? 36;
  const lo0 = C.RELEASE_MIN, hi0 = C.RELEASE_MAX;
  let bJ = lo0, bc = Infinity;
  for (let i = 0; i <= N; i++) {
    const J = lo0 + (hi0 - lo0) * (i / N);
    const c = missCost(evalJ(J));
    if (c < bc) { bc = c; bJ = J; }
  }
  const h = (hi0 - lo0) / N;
  let lo = Math.max(lo0, bJ - h), hi = Math.min(hi0, bJ + h);
  const phi = (Math.sqrt(5) - 1) / 2;
  let c = hi - phi * (hi - lo), d = lo + phi * (hi - lo);
  let fc = missCost(evalJ(c)), fd = missCost(evalJ(d));
  for (let k = 0; k < 30; k++) {
    if (fc < fd) { hi = d; d = c; fd = fc; c = hi - phi * (hi - lo); fc = missCost(evalJ(c)); }
    else { lo = c; c = d; fc = fd; d = lo + phi * (hi - lo); fd = missCost(evalJ(d)); }
  }
  let J = (lo + hi) / 2;
  if (missCost(evalJ(J)) > bc) J = bJ;
  const r = evalJ(J);
  return { J, shot: shotFromImpulse(J), v: v.slice(), ...r };
}

// --- obs decoding ---------------------------------------------------------------

// Everything the controller needs is recoverable from the 26 observables:
//   aim unit vector + range (0-3) and the ball-rim offset (8-10) pin down the
//   fly, ball and rim relative to each other; 4-6 is the fly velocity; the
//   heading (14-15), sin(pitch) (16) and body up axis (23-25) give the full
//   body frame, which is exactly the frame legStep releases along.
export function decodeObs(obs) {
  const S = C.DIST_SCALE;
  const holding = obs[20] > 0.5;
  const ball = [HOOP_P[0] + obs[8] * S, HOOP_P[1] + obs[9] * S, HOOP_P[2] + obs[10] * S];
  const aim = holding ? HOOP_P : ball;
  const d = obs[3] * S;
  const fly = [aim[0] - obs[0] * d, aim[1] - obs[1] * d, aim[2] - obs[2] * d];
  const sy = -obs[14], cy = -obs[15], sp = obs[16], cp = obs[24];
  return {
    holding,
    reach: obs[21] > 0.5,
    cooldown: obs[22] > 0.5,
    fly,
    ball,
    flyV: [obs[4] * 10, obs[5] * 10, obs[6] * 10],
    ballV: [obs[11] * 10, obs[12] * 10, obs[13] * 10],
    yaw: Math.atan2(sy, cy),
    pitch: Math.asin(Math.max(-1, Math.min(1, sp))),
    pitchRate: obs[17] * C.PITCH_RATE_MAX,
    yawRate: obs[18] * C.YAW_RATE_MAX,
    thrust: obs[19],
    f: [sy * cp, sp, cy * cp],
    u: [obs[23], obs[24], obs[25]],
    sy, cy, sp, cp,
  };
}

// --- closed-loop controller -------------------------------------------------------

const clamp = (x, a, b) => (x < a ? a : x > b ? b : x);
const wrap = (a) => { while (a > Math.PI) a -= 2 * Math.PI; while (a < -Math.PI) a += 2 * Math.PI; return a; };

export const DEFAULT_GAINS = Object.freeze({
  // approach (empty-handed)
  approachVel: 3.2,     // 1/s: velocity command per metre of error
  approachVmax: 9.0,    // m/s
  approachBrake: 14.0,  // m/s^2 usable braking for the sqrt(2 a d) speed cap
  gripClear: 0.12,      // m the grip point aims above the ball centre
  // carry
  stationDist: 5.4,     // m horizontal from the rim to the shooting station
  shotAlt: 3.75,        // fly altitude for the shot (ball rides 0.42 m lower)
  carryVel: 2.0,
  carryVmax: 8.0,
  carryBrake: 9.0,
  velGain: 5.0,         // 1/s: velocity loop
  amax: 22.0,           // m/s^2 cap on commanded acceleration
  // aim + release
  aimPitch: 0.62,       // rad, nose-up launch attitude
  aimWindow: 2.2,       // m: start aiming this far from the station
  minShotDist: C.SHOT_MIN_DIST + 0.35, // never release inside the dunk radius
  releaseMargin: 0.45,  // m the predicted end-of-step offset must clear SCORE_R by
  // attitude loop
  attK: 9.0,            // 1/s
  attLag: 0.11,         // s, rate lag the attitude loop leads by (1 / ANG_K)
  pitchMax: 1.0,
});

export function makeAnalyticPolicy(gainsIn = {}) {
  const rule = checkRule(gainsIn.rule ?? 'legacy');
  const G = { ...DEFAULT_GAINS, ...gainsIn, rule };
  const stats = { releases: [], lastPlan: null };

  function attitude(s, pitchDes, yawDes, out) {
    const pPred = s.pitch + s.pitchRate * G.attLag;
    const yPred = s.yaw + s.yawRate * G.attLag;
    out[0] = clamp((G.attK * (clamp(pitchDes, -G.pitchMax, G.pitchMax) - pPred)) / C.PITCH_RATE_MAX, -1, 1);
    out[1] = clamp((G.attK * wrap(yawDes - yPred)) / C.YAW_RATE_MAX, -1, 1);
  }

  // Desired acceleration -> (pitch, thrust) for a given heading. Thrust acts
  // along the body up axis u = (-h sin p, cos p), so only the horizontal
  // component along the heading h is reachable; yaw handles the rest.
  function track(s, aDes, yawDes, out) {
    const sp = Math.hypot(s.flyV[0], s.flyV[1], s.flyV[2]);
    const drag = C.FLY_LIN_DRAG + C.FLY_QUAD_DRAG * sp;
    const T = [aDes[0] + drag * s.flyV[0], aDes[1] + C.G + drag * s.flyV[1], aDes[2] + drag * s.flyV[2]];
    const hx = Math.sin(yawDes), hz = Math.cos(yawDes);
    const H = T[0] * hx + T[2] * hz;
    const Ty = Math.max(0.2 * C.G, T[1]);
    const pitchDes = Math.atan2(-H, Ty);
    attitude(s, pitchDes, yawDes, out);
    // thrust: projection of T on the ACTUAL up axis (the attitude lags)
    const proj = T[0] * s.u[0] + T[1] * s.u[1] + T[2] * s.u[2];
    out[2] = clamp(proj / C.THRUST_MAX, 0, 1);
  }

  function velCmd(err, gain, vmax, brake) {
    const n = Math.hypot(err[0], err[1], err[2]);
    if (n < 1e-9) return [0, 0, 0];
    const sp = Math.min(vmax, gain * n, Math.sqrt(2 * brake * n));
    return [err[0] / n * sp, err[1] / n * sp, err[2] / n * sp];
  }

  function accelFor(s, vDes) {
    const a = [0, 1, 2].map((j) => G.velGain * (vDes[j] - s.flyV[j]));
    const ah = Math.hypot(a[0], a[2]);
    if (ah > G.amax) { a[0] *= G.amax / ah; a[2] *= G.amax / ah; }
    a[1] = clamp(a[1], -C.G, G.amax);
    return a;
  }

  function policy(obs, out) {
    const s = decodeObs(obs);
    out[4] = 0;
    if (!s.holding) {
      // --- approach: put the grip point (0.6 m forward, 0.42 m down) on the ball
      out[3] = 1;
      const toBall = [s.ball[0] - s.fly[0], s.ball[2] - s.fly[2]];
      const hd = Math.hypot(toBall[0], toBall[1]);
      const yawDes = hd > 0.9 ? Math.atan2(toBall[0], toBall[1]) : s.yaw;
      const fwd = C.GRAB_FWD * s.cp;
      const tgt = [
        s.ball[0] - Math.sin(s.yaw) * fwd,
        Math.max(C.FLY_FLOOR + 0.05, s.ball[1] + C.GRAB_DOWN + G.gripClear),
        s.ball[2] - Math.cos(s.yaw) * fwd,
      ];
      // a ball in flight (after a miss) is chased where it will be
      const lead = 0.15;
      for (const j of [0, 2]) tgt[j] += s.ballV[j] * lead;
      const err = [tgt[0] - s.fly[0], tgt[1] - s.fly[1], tgt[2] - s.fly[2]];
      const vDes = velCmd(err, G.approachVel, G.approachVmax, G.approachBrake);
      track(s, accelFor(s, vDes), yawDes, out);
      return out;
    }

    // --- carrying
    out[3] = 1;
    const hx = s.fly[0] - HOOP_P[0], hz = s.fly[2] - HOOP_P[2];
    const hDist = Math.hypot(hx, hz) || 1;
    const station = [HOOP_P[0] + (hx / hDist) * G.stationDist, G.shotAlt, HOOP_P[2] + (hz / hDist) * G.stationDist];
    const err = [station[0] - s.fly[0], station[1] - s.fly[1], station[2] - s.fly[2]];
    const rimDist = Math.hypot(s.fly[0] - HOOP_P[0], s.fly[1] - HOOP_P[1], s.fly[2] - HOOP_P[2]);
    const aiming = Math.hypot(err[0], err[2]) < G.aimWindow;

    if (aiming && rimDist >= G.minShotDist) {
      // Release check FIRST, on the exact attitude legStep will use this step.
      const plan = solveReleaseImpulse(s.ball, s.flyV, s.f, s.u, { rule });
      stats.lastPlan = plan;
      if (plan.scored && plan.offset < scoreRadius(rule) - G.releaseMargin && plan.miss < scoreRadius(rule) - G.releaseMargin) {
        out[3] = -1;
        out[4] = plan.shot;
        // keep flying level-ish on the release step
        track(s, accelFor(s, [0, 0, 0]), s.yaw, out);
        out[3] = -1;
        stats.releases.push({ rimDist, J: plan.J, predOffset: plan.offset, predMiss: plan.miss });
        return out;
      }
    }

    if (aiming) {
      // Aim: yaw so the HORIZONTAL ball velocity (fly v + push) points at the
      // rim -- drag never bends the horizontal path, so this is exact in az.
      const bx = HOOP_P[0] - s.ball[0], bz = HOOP_P[2] - s.ball[2];
      const bn = Math.hypot(bx, bz) || 1;
      const k = 7.5;
      const yawDes = Math.atan2((bx / bn) * k - s.flyV[0], (bz / bn) * k - s.flyV[2]);
      attitude(s, G.aimPitch, yawDes, out);
      // altitude hold through the nose-up attitude
      const sp = Math.hypot(s.flyV[0], s.flyV[1], s.flyV[2]);
      const drag = C.FLY_LIN_DRAG + C.FLY_QUAD_DRAG * sp;
      const ay = 6 * (G.shotAlt - s.fly[1]) - 4 * s.flyV[1];
      out[2] = clamp((C.G + ay + drag * s.flyV[1]) / (Math.max(0.3, s.cp) * C.THRUST_MAX), 0, 1);
      return out;
    }

    const toSt = [err[0], err[2]];
    const yawDes = Math.atan2(toSt[0], toSt[1]);
    const vDes = velCmd(err, G.carryVel, G.carryVmax, G.carryBrake);
    track(s, accelFor(s, vDes), yawDes, out);
    return out;
  }

  policy.stats = stats;
  policy.gains = G;
  return policy;
}

// --- evaluation ----------------------------------------------------------------

export function wilson(k, n, z = 1.96) {
  if (n === 0) return [0, 0];
  const p = k / n, z2 = z * z;
  const den = 1 + z2 / n;
  const c = (p + z2 / (2 * n)) / den;
  const h = (z * Math.sqrt((p * (1 - p)) / n + z2 / (4 * n * n))) / den;
  return [Math.max(0, c - h), Math.min(1, c + h)];
}

const mean = (a) => (a.length ? a.reduce((s, x) => s + x, 0) / a.length : NaN);

// Run any obs->act policy on N consecutive starts from makeRng(seed) (the same
// protocol tools/train.mjs uses) and measure every release against the sim.
export function evaluateController(policyFn, { seed = 77777, episodes = 200, rule = policyFn.gains?.rule ?? 'legacy', allowLocked = false } = {}) {
  if (LOCKED_SEEDS.includes(Number(seed)) && !allowLocked) {
    throw new Error(`seed ${seed} is a locked final held-out seed; use a dev seed (77777 / 4242)`);
  }
  checkBanks([[seed, episodes]]);
  if (policyFn.gains?.rule && policyFn.gains.rule !== rule) throw new Error('Analytic rule mismatch');
  const env = makeEnv(makeRng(1), rule);
  const rng = makeRng(seed);
  const act = new Float64Array(C.ACT);
  const h = C.HOOP;
  let scored = 0, pickup = 0, shots = 0, ret = 0, firstShotScored = 0;
  const relDist = [], rimMiss = [], relSpeed = [], perEp = [];
  for (let e = 0; e < episodes; e++) {
    reset(env, rng);
    let pending = null;        // release awaiting its rim-plane crossing
    let epShots = 0, epFirstScored = false;
    for (;;) {
      const wasHolding = env.holding;
      if (env.k < C.EPISODE_STEPS) policyFn(observe(env), act);
      const fin = step(env, act);
      if (wasHolding && !env.holding) {
        relDist.push(env.release.rimDist);
        relSpeed.push(env.release.speed);
        if (pending) rimMiss.push(pending.closest);
        pending = { closest: Infinity, first: epShots === 0 };
        epShots++;
      }
      if (pending && !env.holding) {
        const b = env.ball.p;
        const dd = Math.hypot(b[0] - h.x, b[1] - h.y, b[2] - h.z);
        if (dd < pending.closest) pending.closest = dd;
        if (rule !== 'legacy' ? env.crossing : env.ballPrevZ > h.z && b[2] <= h.z) {
          rimMiss.push(env.crossing?.offset ?? Math.hypot(b[0] - h.x, b[1] - h.y));
          if (pending.first && env.scored) epFirstScored = true;
          pending = null;
        }
      }
      if (fin) break;
    }
    if (pending) rimMiss.push(pending.closest);
    if (env.scored) scored++;
    if (env.pickup) pickup++;
    if (epFirstScored) firstShotScored++;
    shots += env.shots;
    ret += env.reward;
    perEp.push({ scored: env.scored, pickup: env.pickup, shots: env.shots, steps: env.k, reward: env.reward });
  }
  const ci = wilson(scored, episodes);
  return {
    rule, seed, episodes, makes: scored,
    scoringRate: scored / episodes,
    ci95: ci,
    pickupRate: pickup / episodes,
    shotsPerEpisode: shots / episodes,
    firstShotAccuracy: shots ? firstShotScored / Math.max(1, perEp.filter((p) => p.shots > 0).length) : 0,
    meanReturn: ret / episodes,
    meanReleaseDist: mean(relDist),
    minReleaseDist: relDist.length ? Math.min(...relDist) : NaN,
    meanReleaseSpeed: mean(relSpeed),
    meanRimMiss: mean(rimMiss),
    nReleases: relDist.length,
    perEpisode: perEp,
  };
}

// --- CLI -------------------------------------------------------------------------

function argVal(name, dflt) {
  const i = process.argv.indexOf(`--${name}`);
  return i >= 0 && i + 1 < process.argv.length ? process.argv[i + 1] : dflt;
}

function main() {
  const seed = Number(argVal('seed', 77777));
  const episodes = Number(argVal('episodes', 200));
  const jsonPath = argVal('json', null);
  const t0 = performance.now();
  const rule = checkRule(argVal('rule', 'legacy'));
  const policy = makeAnalyticPolicy({ rule });
  const r = evaluateController(policy, { seed, episodes });
  const ms = performance.now() - t0;

  // a solver sanity line: the BVP at a canonical 6 m jump shot
  const demo = solveBallisticRelease([0, C.HOOP.y - 0.3, C.HOOP.z + 6], HOOP_P, { rule });
  const pct = (x) => `${(100 * x).toFixed(1)}%`;
  console.log(`analytic damped-ballistic baseline | rule=${rule} makes=${r.makes}/${episodes} | obs-only controller | seed ${seed} | N=${episodes} | ${(ms / 1000).toFixed(2)} s`);
  console.log(`  scoring        ${pct(r.scoringRate)}  (95% Wilson CI ${pct(r.ci95[0])} - ${pct(r.ci95[1])})`);
  console.log(`  pickup         ${pct(r.pickupRate)}`);
  console.log(`  shots/ep       ${r.shotsPerEpisode.toFixed(2)}   first-shot accuracy ${pct(r.firstShotAccuracy)}`);
  console.log(`  release dist   mean ${r.meanReleaseDist.toFixed(2)} m  (min ${r.minReleaseDist.toFixed(2)} m, SHOT_MIN_DIST ${C.SHOT_MIN_DIST} m)`);
  console.log(`  release speed  mean ${r.meanReleaseSpeed.toFixed(2)} m/s`);
  console.log(`  rim miss       mean ${r.meanRimMiss.toFixed(3)} m in-plane at crossing (swish radius ${scoreRadius(rule).toFixed(3)} m)`);
  console.log(`  mean return    ${r.meanReturn.toFixed(1)}`);
  console.log(`  BVP @6 m: v=[${demo.v.map((x) => x.toFixed(3)).join(', ')}] |v|=${demo.speed.toFixed(3)} m/s ` +
              `elev=${(demo.elevation * 180 / Math.PI).toFixed(1)} deg miss=${demo.miss.toExponential(1)} m ` +
              `iters=${demo.iterations} flight=${demo.flightTime.toFixed(2)} s`);
  if (jsonPath) {
    const { perEpisode, ...summary } = r;
    writeFileSync(jsonPath, JSON.stringify({ tool: 'analytic_baseline', gains: policy.gains, ...summary,
      bvpDemo: { v: demo.v, speed: demo.speed, elevation: demo.elevation, miss: demo.miss, iterations: demo.iterations },
      perEpisode }, null, 2));
    console.log(`  wrote ${jsonPath}`);
  }
}

if (process.argv[1] && import.meta.url === pathToFileURL(process.argv[1]).href) main();
