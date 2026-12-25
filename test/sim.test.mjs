import { describe, it } from 'node:test';
import assert from 'node:assert/strict';

import * as C from '../src/config.js';
import {
  makeRng,
  bodyAxes,
  makeEnv,
  reset,
  observe,
  shotMiss,
  done,
  step,
  runEpisode,
} from '../src/sim.js';

const HOVER_THRUST = C.G / C.THRUST_MAX;

function makeStaticHoverEnv(seed = 1) {
  const env = makeEnv(makeRng(seed));
  reset(env);
  env.fly.p = [0, 3.0, 2.0];
  env.fly.v = [0, 0, 0];
  env.fly.yaw = Math.PI;
  env.fly.pitch = 0;
  env.fly.yawRate = 0;
  env.fly.pitchRate = 0;
  env.fly.thrust = HOVER_THRUST;

  env.ball.p = [0, C.BALL_R, 1.0];
  env.ball.v = [0, 0, 0];
  env.ballPrevZ = env.ball.p[2];
  return env;
}

describe('makeRng', () => {
  it('is deterministic for identical seeds', () => {
    const a = makeRng(42);
    const b = makeRng(42);
    for (let i = 0; i < 100; i++) {
      assert.equal(a(), b());
    }
  });

  it('produces finite values in [0, 1)', () => {
    const rng = makeRng(987654321);
    for (let i = 0; i < 5000; i++) {
      const v = rng();
      assert.ok(Number.isFinite(v), 'value must be finite');
      assert.ok(v >= 0 && v < 1, `expected value in [0, 1), got ${v}`);
    }
  });

  it('diverges for distinct seeds', () => {
    const a = makeRng(1);
    const b = makeRng(2);
    let diffs = 0;
    for (let i = 0; i < 50; i++) {
      if (a() !== b()) diffs++;
    }
    assert.ok(diffs >= 45, `expected distinct sequences, only ${diffs}/50 differed`);
  });
});

describe('bodyAxes', () => {
  it('is orthonormal across a grid of (yaw, pitch) pairs', () => {
    const yaws = [-Math.PI, -2.1, -Math.PI / 2, -0.3, 0, 0.7, Math.PI / 2, Math.PI, 4.5];
    const pitches = [-C.PITCH_LIMIT, -0.8, -0.3, 0, 0.3, 0.8, C.PITCH_LIMIT];
    const out = {};

    for (const yaw of yaws) {
      for (const pitch of pitches) {
        const res = bodyAxes(yaw, pitch, out);
        assert.equal(res, out);
        const fNorm = Math.hypot(out.fx, out.fy, out.fz);
        const uNorm = Math.hypot(out.ux, out.uy, out.uz);
        const dot = out.fx * out.ux + out.fy * out.uy + out.fz * out.uz;

        assert.ok(Math.abs(fNorm - 1) < 1e-12, `|f|=${fNorm} for yaw=${yaw}, pitch=${pitch}`);
        assert.ok(Math.abs(uNorm - 1) < 1e-12, `|u|=${uNorm} for yaw=${yaw}, pitch=${pitch}`);
        assert.ok(Math.abs(dot) < 1e-12, `f.u=${dot} for yaw=${yaw}, pitch=${pitch}`);
      }
    }
  });
});

describe('fly dynamics', () => {
  it('holds altitude at hover equilibrium (pitch=0, thrust=G/THRUST_MAX)', () => {
    const env = makeStaticHoverEnv();
    const y0 = env.fly.p[1];
    const act = [0, 0, HOVER_THRUST, 0, 0];

    for (let k = 0; k < 20; k++) {
      step(env, act);
      assert.ok(Math.abs(env.fly.v[1]) < 1e-12, `vertical velocity drifted: ${env.fly.v[1]}`);
      assert.ok(Math.abs(env.fly.p[1] - y0) < 1e-12, `altitude drifted: ${env.fly.p[1]} vs ${y0}`);
    }
  });

  it('falls under gravity, never penetrates FLY_FLOOR, and bounces with 0.25 restitution', () => {
    // 1) Exact single-step bounce restitution verification
    const env = makeStaticHoverEnv();
    env.fly.p = [0, C.FLY_FLOOR, 2.0];
    env.fly.v = [0, -4.0, 0];
    const act = [0, 0, 0, 0, 0];

    // Replicate 6 physics substeps to check exact 0.25 restitution on floor hit
    let expY = C.FLY_FLOOR;
    let expVy = -4.0;
    for (let s = 0; s < C.SUBSTEPS; s++) {
      const drag = C.FLY_LIN_DRAG + C.FLY_QUAD_DRAG * Math.abs(expVy);
      const ay = -drag * expVy - C.G;
      expVy += ay * C.DT;
      expY += expVy * C.DT;
      if (expY < C.FLY_FLOOR) {
        expY = C.FLY_FLOOR;
        if (expVy < 0) expVy = -expVy * 0.25;
      }
    }

    step(env, act);
    assert.ok(env.fly.v[1] > 0, `expected upward bounce velocity, got ${env.fly.v[1]}`);
    assert.ok(Math.abs(env.fly.v[1] - expVy) < 1e-12, `bounce vy=${env.fly.v[1]} != ${expVy}`);
    assert.ok(Math.abs(env.fly.p[1] - expY) < 1e-12, `bounce y=${env.fly.p[1]} != ${expY}`);

    // 2) Full drop from altitude: reaches floor, rebounds upward, never penetrates FLY_FLOOR
    const dropEnv = makeStaticHoverEnv();
    dropEnv.fly.p = [0, 2.5, 2.0];
    dropEnv.fly.v = [0, 0, 0];
    let hitFloor = false;
    let sawUpwardRebound = false;
    for (let k = 0; k < 40; k++) {
      step(dropEnv, act);
      assert.ok(dropEnv.fly.p[1] >= C.FLY_FLOOR - 1e-15, `penetrated floor: ${dropEnv.fly.p[1]}`);
      if (dropEnv.fly.p[1] <= C.FLY_FLOOR + 0.05 && k > 5) hitFloor = true;
      if (hitFloor && dropEnv.fly.v[1] > 0) sawUpwardRebound = true;
    }
    assert.ok(hitFloor, 'fly should reach the floor under zero thrust');
    assert.ok(sawUpwardRebound, 'fly should bounce upward after hitting the floor');
  });
});

describe('ball dynamics and landed termination', () => {
  it('applies free-fall gravity and quadratic drag accurately', () => {
    const env = makeStaticHoverEnv();
    env.ball.p = [0, 6.0, 0];
    env.ball.v = [8.0, 1.0, -4.0];

    const dt = C.CONTROL_DT;
    const speed = Math.hypot(8.0, 1.0, -4.0);
    const drag = C.BALL_DRAG * speed;
    const expV = [
      8.0 - drag * 8.0 * dt,
      1.0 - drag * 1.0 * dt - C.G * dt,
      -4.0 - drag * (-4.0) * dt,
    ];
    const expP = [
      0 + expV[0] * dt,
      6.0 + expV[1] * dt,
      0 + expV[2] * dt,
    ];

    step(env, [0, 0, HOVER_THRUST, 0, 0]);
    for (let j = 0; j < 3; j++) {
      assert.ok(Math.abs(env.ball.v[j] - expV[j]) < 1e-12);
      assert.ok(Math.abs(env.ball.p[j] - expP[j]) < 1e-12);
    }
  });

  it('bounces off the floor with BALL_RESTITUTION and BALL_FRICTION', () => {
    const env = makeStaticHoverEnv();
    env.ball.p = [0, C.BALL_R + 0.02, 0];
    env.ball.v = [4.0, -5.0, -2.0];

    const dt = C.CONTROL_DT;
    const speed = Math.hypot(4.0, -5.0, -2.0);
    const drag = C.BALL_DRAG * speed;
    const vxPre = 4.0 - drag * 4.0 * dt;
    const vyPre = -5.0 - drag * (-5.0) * dt - C.G * dt;
    const vzPre = -2.0 - drag * (-2.0) * dt;

    step(env, [0, 0, HOVER_THRUST, 0, 0]);

    assert.equal(env.ball.p[1], C.BALL_R);
    assert.ok(Math.abs(env.ball.v[1] - (-vyPre * C.BALL_RESTITUTION)) < 1e-12);
    assert.ok(Math.abs(env.ball.v[0] - vxPre * C.BALL_FRICTION) < 1e-12);
    assert.ok(Math.abs(env.ball.v[2] - vzPre * C.BALL_FRICTION) < 1e-12);
  });

  it('does not trigger landed during PICKUP_GRACE, then triggers after 0.5 s at rest', () => {
    const env = makeStaticHoverEnv();
    const act = [0, 0, HOVER_THRUST, 0, 0];

    // Step through PICKUP_GRACE (1.2 s = 24 control steps)
    const graceSteps = Math.round(C.PICKUP_GRACE / C.CONTROL_DT);
    for (let k = 0; k < graceSteps; k++) {
      step(env, act);
      assert.equal(env.landed, false, `should not land during grace at step ${k + 1}, t=${env.t}`);
      assert.equal(env.landedFor, 0, `landedFor should remain 0 during grace at step ${k + 1}`);
    }

    // Continue resting on the deck past grace: 0.5 s = 10 steps -> strictly > 0.5 triggers on 11th step
    let landedStep = -1;
    for (let k = 1; k <= 20; k++) {
      const isDone = step(env, act);
      if (env.landed) {
        landedStep = k;
        assert.equal(isDone, true);
        break;
      }
    }
    assert.ok(landedStep >= 10 && landedStep <= 12,
      `expected landing ~0.5 s after PICKUP_GRACE, got step +${landedStep} (${(landedStep * C.CONTROL_DT).toFixed(2)} s)`);
  });

  it('resets landedFor if the ball is moving horizontally above 0.35 m/s', () => {
    const env = makeStaticHoverEnv();
    env.t = C.PICKUP_GRACE + 0.1;
    env.landedFor = 0.3;
    env.ball.p = [0, C.BALL_R, 0];
    env.ball.v = [2.0, 0, 0];

    step(env, [0, 0, HOVER_THRUST, 0, 0]);
    assert.equal(env.landedFor, 0);
    assert.equal(env.landed, false);
  });
});

describe('grab and release mechanics', () => {
  function placeFlyAtGrip(env, ballPos) {
    // yaw = Math.PI, pitch = 0 => fx = 0, fy = 0, fz = -1
    // grip = [fly.x, fly.y - GRAB_DOWN, fly.z - GRAB_FWD]
    env.fly.yaw = Math.PI;
    env.fly.pitch = 0;
    env.fly.yawRate = 0;
    env.fly.pitchRate = 0;
    env.fly.v = [0, 0, 0];
    env.fly.p = [ballPos[0], ballPos[1] + C.GRAB_DOWN, ballPos[2] + C.GRAB_FWD];
    env.ball.p = [...ballPos];
    env.ball.v = [0, 0, 0];
  }

  it('refuses grab when act[3] <= 0, outside GRAB_RANGE, ball too high, or cooldown > 0', () => {
    // 1) act[3] <= 0
    {
      const env = makeStaticHoverEnv();
      placeFlyAtGrip(env, [0, C.BALL_R, 0]);
      step(env, [0, 0, HOVER_THRUST, 0, 0]);
      assert.equal(env.holding, false);
      step(env, [0, 0, HOVER_THRUST, -0.5, 0]);
      assert.equal(env.holding, false);
    }
    // 2) outside GRAB_RANGE
    {
      const env = makeStaticHoverEnv();
      placeFlyAtGrip(env, [0, C.BALL_R, 0]);
      env.ball.p[0] += C.GRAB_RANGE + 0.05;
      step(env, [0, 0, HOVER_THRUST, 1, 0]);
      assert.equal(env.holding, false);
    }
    // 3) ball.p[1] >= GRAB_MAX_HEIGHT
    {
      const env = makeStaticHoverEnv();
      placeFlyAtGrip(env, [0, C.GRAB_MAX_HEIGHT, 0]);
      step(env, [0, 0, HOVER_THRUST, 1, 0]);
      assert.equal(env.holding, false);
    }
    // 4) cooldown > 0 (must remain > 0 after CONTROL_DT decrement)
    {
      const env = makeStaticHoverEnv();
      placeFlyAtGrip(env, [0, C.BALL_R, 0]);
      env.cooldown = C.CONTROL_DT + 0.1;
      step(env, [0, 0, HOVER_THRUST, 1, 0]);
      assert.equal(env.holding, false);
    }
  });

  it('grabs cleanly when conditions are met and locks ball to grip point', () => {
    const env = makeStaticHoverEnv();
    const ballPos = [0.2, C.BALL_R, 0.5];
    placeFlyAtGrip(env, ballPos);
    // Offset slightly within GRAB_RANGE so we also verify snapping to grip
    env.ball.p[0] += 0.25;

    step(env, [0, 0, HOVER_THRUST, 1, 0]);
    assert.equal(env.holding, true);
    assert.equal(env.pickup, true);

    const ax = bodyAxes(env.fly.yaw, env.fly.pitch);
    const gripX = env.fly.p[0] + ax.fx * C.GRAB_FWD;
    const gripY = env.fly.p[1] - C.GRAB_DOWN;
    const gripZ = env.fly.p[2] + ax.fz * C.GRAB_FWD;

    assert.ok(Math.abs(env.ball.p[0] - gripX) < 1e-12);
    assert.ok(Math.abs(env.ball.p[1] - gripY) < 1e-12);
    assert.ok(Math.abs(env.ball.p[2] - gripZ) < 1e-12);
  });

  it('releases with leg impulse, applies fly recoil, increments shots, and enforces cooldown', () => {
    const env = makeStaticHoverEnv();
    // High enough that ball stays airborne during the release step
    placeFlyAtGrip(env, [0, 1.5, 0]);
    env.holding = true;
    env.pickup = true;

    const shot = 0.75;
    const J = C.RELEASE_MIN + (C.RELEASE_MAX - C.RELEASE_MIN) * shot;
    const ax = bodyAxes(env.fly.yaw, env.fly.pitch); // f=(0,0,-1), u=(0,1,0)

    // Expected post-impulse velocities right out of legStep
    const ballV0 = [ax.fx * J + ax.ux * 0.12 * J, ax.fy * J + ax.uy * 0.12 * J, ax.fz * J + ax.uz * 0.12 * J];
    const flyV0 = [-ax.fx * J * C.RECOIL, -ax.fy * J * C.RECOIL, -ax.fz * J * C.RECOIL];

    // Propagate ball 1 control step (ballStep)
    const bSpeed = Math.hypot(...ballV0);
    const bDrag = C.BALL_DRAG * bSpeed;
    const expBallV = [
      ballV0[0] - bDrag * ballV0[0] * C.CONTROL_DT,
      ballV0[1] - bDrag * ballV0[1] * C.CONTROL_DT - C.G * C.CONTROL_DT,
      ballV0[2] - bDrag * ballV0[2] * C.CONTROL_DT,
    ];

    // Propagate fly 6 substeps (flyStep at hover thrust, pitch=0)
    const expFlyV = [...flyV0];
    for (let s = 0; s < C.SUBSTEPS; s++) {
      const fSpeed = Math.hypot(...expFlyV);
      const fDrag = C.FLY_LIN_DRAG + C.FLY_QUAD_DRAG * fSpeed;
      for (let j = 0; j < 3; j++) {
        const u = j === 1 ? 1 : 0;
        let a = u * HOVER_THRUST * C.THRUST_MAX - fDrag * expFlyV[j];
        if (j === 1) a -= C.G;
        expFlyV[j] += a * C.DT;
      }
    }

    step(env, [0, 0, HOVER_THRUST, -1, shot]);

    assert.equal(env.holding, false);
    assert.equal(env.shots, 1);
    assert.equal(env.cooldown, C.RELEASE_COOLDOWN);

    // Ball got forward (-z) and upward (+y) impulse
    assert.ok(env.ball.v[2] < -5, `expected strong -z shot velocity, got ${env.ball.v[2]}`);
    assert.ok(env.ball.v[1] > 0, `expected +y lift from 0.12*J, got ${env.ball.v[1]}`);
    for (let j = 0; j < 3; j++) {
      assert.ok(Math.abs(env.ball.v[j] - expBallV[j]) < 1e-12, `ball.v[${j}] mismatch`);
    }

    // Fly recoiled backward (+z)
    assert.ok(env.fly.v[2] > 0, `expected +z recoil on fly, got ${env.fly.v[2]}`);
    for (let j = 0; j < 3; j++) {
      assert.ok(Math.abs(env.fly.v[j] - expFlyV[j]) < 1e-12, `fly.v[${j}] mismatch`);
    }

    // Attempting immediate re-grab right at the grip point must fail during cooldown
    env.ball.p = [env.fly.p[0], env.fly.p[1] - C.GRAB_DOWN, env.fly.p[2] - C.GRAB_FWD];
    env.ball.v = [0, 0, 0];
    step(env, [0, 0, HOVER_THRUST, 1, 0]);
    assert.equal(env.holding, false, 'should not re-grab during release cooldown');
    assert.ok(env.cooldown > 0);
  });
});

describe('rim-plane scoring and dunk suppression', () => {
  const h = C.HOOP;
  const scoreRadius = h.r + C.BALL_R * 0.3;

  function setupCrossingEnv(xOffset, yOffset, zStart, vz) {
    const env = makeStaticHoverEnv();
    env.holding = false;
    // Compensate 1 step of gravity so ball.p[1] lands at h.y + yOffset when crossing
    env.ball.p = [h.x + xOffset, h.y + yOffset + C.G * C.CONTROL_DT * C.CONTROL_DT, zStart];
    env.ball.v = [0, 0, vz];
    env.ballPrevZ = zStart;
    return env;
  }

  it('scores and pays SCORE_BONUS when crossing rim plane from +z inside rim radius', () => {
    // Center swish
    const env = setupCrossingEnv(0, 0, h.z + 0.1, -6.0);
    const rBefore = env.reward;
    const isDone = step(env, [0, 0, HOVER_THRUST, 0, 0]);
    assert.equal(env.scored, true);
    assert.equal(isDone, true);
    assert.ok(env.reward - rBefore > C.SCORE_BONUS - 5,
      `expected SCORE_BONUS (${C.SCORE_BONUS}) in reward delta ${env.reward - rBefore}`);

    // Just inside boundary
    const edgeIn = setupCrossingEnv(scoreRadius - 0.02, 0, h.z + 0.1, -6.0);
    step(edgeIn, [0, 0, HOVER_THRUST, 0, 0]);
    assert.equal(edgeIn.scored, true);
  });

  it('does not score when passing outside rim radius', () => {
    const env = setupCrossingEnv(scoreRadius + 0.02, 0, h.z + 0.1, -6.0);
    step(env, [0, 0, HOVER_THRUST, 0, 0]);
    assert.equal(env.scored, false);
  });

  it('does not score when crossing back-to-front (vz > 0) or too slowly (vz >= -0.1)', () => {
    const backToFront = setupCrossingEnv(0, 0, h.z - 0.1, 6.0);
    step(backToFront, [0, 0, HOVER_THRUST, 0, 0]);
    assert.equal(backToFront.scored, false);

    // Slow crossing: starts 0.001 m in front of rim with vz = -0.05 (crosses h.z, but vz >= -0.1)
    const slow = setupCrossingEnv(0, 0, h.z + 0.001, -0.05);
    step(slow, [0, 0, HOVER_THRUST, 0, 0]);
    assert.ok(slow.ball.p[2] <= h.z, 'sanity check: ball should have crossed h.z');
    assert.equal(slow.scored, false, 'slow crossing with vz >= -0.1 must not score');
  });

  it('suppresses shotBonus inside SHOT_MIN_DIST (dunk) and awards it at >= SHOT_MIN_DIST', () => {
    function measureReleaseShotBonus(flyDistFromHoop) {
      const env = makeStaticHoverEnv();
      env.holding = true;
      env.pickup = true;
      env.fly.yaw = Math.PI;
      env.fly.pitch = 0.25; // aim slightly up toward rim
      env.fly.p = [h.x, h.y - 0.3, h.z + flyDistFromHoop];
      env.fly.v = [0, 0, 0];

      const dPrev = Math.hypot(env.fly.p[0] - h.x, env.fly.p[1] - h.y, env.fly.p[2] - h.z);
      const rBefore = env.reward;
      step(env, [0, 0, HOVER_THRUST, -1, 0.7]);
      const dAfter = Math.hypot(env.fly.p[0] - h.x, env.fly.p[1] - h.y, env.fly.p[2] - h.z);

      // Compute exact non-shotBonus reward contributions for this carrying step
      let hold = C.HOLD_BONUS;
      if (C.HOLD_RADIUS > 0 && dAfter > C.HOLD_RADIUS) hold = 0;
      const nonShot = C.POTENTIAL_K * (dPrev - dAfter) - C.TIME_COST + hold;
      return (env.reward - rBefore) - nonShot;
    }

    const dunkBonus = measureReleaseShotBonus(C.SHOT_MIN_DIST - 1.5);
    assert.ok(Math.abs(dunkBonus) < 1e-12, `expected dunk shotBonus = 0, got ${dunkBonus}`);

    const shotBonus = measureReleaseShotBonus(C.SHOT_MIN_DIST + 1.5);
    assert.ok(shotBonus > 0, `expected positive shotBonus beyond SHOT_MIN_DIST, got ${shotBonus}`);
  });
});

describe('shotMiss', () => {
  it('returns < 1e-4 for exact analytic vacuum ballistic hits', () => {
    const cases = [
      { p: [0, 2.0, 0], tgt: [0, 3.7, -12], T: 1.4 },
      { p: [2.5, 1.5, -2.0], tgt: [0, 3.7, -12], T: 1.1 },
      { p: [-3.0, 4.5, -5.0], tgt: [0, 3.7, -12], T: 0.9 },
      { p: [1.0, 3.0, -7.0], tgt: [0, 3.7, -12], T: 0.6 },
    ];

    for (const { p, tgt, T } of cases) {
      const v = [
        (tgt[0] - p[0]) / T,
        (tgt[1] - p[1] + 0.5 * C.G * T * T) / T,
        (tgt[2] - p[2]) / T,
      ];
      const miss = shotMiss(p, v, tgt);
      assert.ok(miss < 1e-4, `expected near-zero miss for exact hit, got ${miss}`);
    }
  });

  it('matches dense numerical ballistic rollout across diverse trajectories', () => {
    const tgt = [C.HOOP.x, C.HOOP.y, C.HOOP.z];
    const cases = [
      // Near miss high
      { p: [0, 2.5, -2.0], v: [0.3, 6.5, -8.0] },
      // Wide lateral miss
      { p: [2.0, 3.0, -3.0], v: [1.5, 4.0, -7.0] },
      // Hits floor before reaching target z
      { p: [0, 1.0, 2.0], v: [0, 0.5, -6.0] },
      // Shooting downward into the floor immediately
      { p: [0, 0.8, -4.0], v: [0, -5.0, -4.0] },
      // Shooting away from target (minimum at t = 0)
      { p: [0, 2.5, -5.0], v: [0, 2.0, 6.0] },
      // High lob
      { p: [-2.0, 2.0, -1.0], v: [1.2, 11.0, -6.5] },
    ];

    for (const { p, v } of cases) {
      const disc = v[1] * v[1] + 2 * C.G * (p[1] - C.BALL_R);
      const tMax = disc <= 0 ? 0 : (v[1] + Math.sqrt(disc)) / C.G;

      let denseMin = Infinity;
      const samples = 20000;
      for (let i = 0; i <= samples; i++) {
        const t = (i / samples) * tMax;
        const x = p[0] + v[0] * t;
        const y = p[1] + v[1] * t - 0.5 * C.G * t * t;
        const z = p[2] + v[2] * t;
        const d = Math.hypot(x - tgt[0], y - tgt[1], z - tgt[2]);
        if (d < denseMin) denseMin = d;
      }

      const analytical = shotMiss(p, v, tgt);
      assert.ok(Math.abs(analytical - denseMin) < 1e-3,
        `shotMiss=${analytical} vs dense=${denseMin} for p=${p}, v=${v}`);
    }
  });
});

describe('potential-based shaping invariance', () => {
  it('pays exactly -TIME_COST per step when hovering still without holding', () => {
    const env = makeStaticHoverEnv();
    const act = [0, 0, HOVER_THRUST, 0, 0];

    for (let k = 0; k < 10; k++) {
      const r0 = env.reward;
      step(env, act);
      assert.ok(Math.abs((env.reward - r0) - (-C.TIME_COST)) < 1e-12,
        `step ${k}: delta=${env.reward - r0}, expected ${-C.TIME_COST}`);
    }
  });

  it('does not produce a spurious potential teleport jump on the pickup step', () => {
    const env = makeStaticHoverEnv();
    // Place ball right at grip point, far from the hoop so switching objectives
    // naively would cause a huge (~9.0) reward jump.
    const ballPos = [0, C.BALL_R, 2.0];
    env.fly.yaw = Math.PI;
    env.fly.pitch = 0;
    env.fly.p = [ballPos[0], ballPos[1] + C.GRAB_DOWN, ballPos[2] + C.GRAB_FWD];
    env.fly.v = [0, 0, 0];
    env.ball.p = [...ballPos];
    env.ball.v = [0, 0, 0];

    const rBefore = env.reward;
    step(env, [0, 0, HOVER_THRUST, 1, 0]);
    const rDelta = env.reward - rBefore;

    assert.equal(env.holding, true);
    assert.ok(Math.abs(rDelta - (-C.TIME_COST)) < 1e-12,
      `pickup step reward delta=${rDelta}, expected exact ${-C.TIME_COST} (no potential teleport)`);
  });
});

describe('episode termination (done)', () => {
  it('is false right after reset and true on EPISODE_STEPS, scored, landed, and BOUNDS', () => {
    const fresh = makeEnv(makeRng(7));
    reset(fresh);
    assert.equal(done(fresh), false);

    // EPISODE_STEPS
    {
      const env = makeStaticHoverEnv();
      env.k = C.EPISODE_STEPS;
      assert.equal(done(env), true);
    }
    // scored
    {
      const env = makeStaticHoverEnv();
      env.scored = true;
      assert.equal(done(env), true);
    }
    // landed
    {
      const env = makeStaticHoverEnv();
      env.landed = true;
      assert.equal(done(env), true);
    }
    // BOUNDS: +x, -x, zBack, zFront
    for (const [axis, val] of [
      [0, C.BOUNDS.x + 0.1],
      [0, -C.BOUNDS.x - 0.1],
      [2, C.BOUNDS.zBack - 0.1],
      [2, C.BOUNDS.zFront + 0.1],
    ]) {
      const env = makeStaticHoverEnv();
      env.ball.p[axis] = val;
      assert.equal(done(env), true, `expected out-of-bounds for axis ${axis} = ${val}`);
    }
  });
});

describe('observe', () => {
  it('returns length OBS finite values with unit aim vector and consistent flags', () => {
    const env = makeStaticHoverEnv();
    env.holding = false;
    env.cooldown = 0;
    env.ball.p = [1.0, C.BALL_R, -1.0];

    const obs1 = Float64Array.from(observe(env));
    assert.equal(obs1.length, C.OBS);
    for (let i = 0; i < obs1.length; i++) {
      assert.ok(Number.isFinite(obs1[i]), `obs[${i}] not finite: ${obs1[i]}`);
    }
    assert.ok(Math.abs(Math.hypot(obs1[0], obs1[1], obs1[2]) - 1) < 1e-12);
    assert.ok(Math.abs(Math.hypot(obs1[23], obs1[24], obs1[25]) - 1) < 1e-12);
    assert.equal(obs1[20], 0); // not holding
    assert.equal(obs1[21], 1); // ball below GRAB_MAX_HEIGHT
    assert.equal(obs1[22], 0); // no cooldown

    // Flip all three flag states
    env.holding = true;
    env.ball.p[1] = C.GRAB_MAX_HEIGHT + 0.5;
    env.cooldown = 0.2;
    const obs2 = Float64Array.from(observe(env));
    assert.ok(Math.abs(Math.hypot(obs2[0], obs2[1], obs2[2]) - 1) < 1e-12);
    assert.equal(obs2[20], 1);
    assert.equal(obs2[21], 0);
    assert.equal(obs2[22], 1);

    // Verify aim vector points toward HOOP when holding
    const dx = C.HOOP.x - env.fly.p[0];
    const dy = C.HOOP.y - env.fly.p[1];
    const dz = C.HOOP.z - env.fly.p[2];
    const d = Math.hypot(dx, dy, dz);
    assert.ok(Math.abs(obs2[0] - dx / d) < 1e-12);
    assert.ok(Math.abs(obs2[1] - dy / d) < 1e-12);
    assert.ok(Math.abs(obs2[2] - dz / d) < 1e-12);
  });
});

describe('runEpisode', () => {
  it('is bit-for-bit deterministic for identical seeds', () => {
    const policy = (obs, out) => {
      out[0] = Math.tanh(obs[1]);
      out[1] = Math.tanh(obs[0]);
      out[2] = HOVER_THRUST + 0.05 * obs[2];
      out[3] = obs[20] > 0.5 ? -1 : 1;
      out[4] = 0.6;
    };

    const r1 = runEpisode(makeEnv(makeRng(0)), policy, makeRng(1337));
    const r2 = runEpisode(makeEnv(makeRng(0)), policy, makeRng(1337));
    assert.deepEqual(r1, r2);
  });
});
