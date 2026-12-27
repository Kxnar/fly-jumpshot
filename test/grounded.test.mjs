import { test } from 'node:test';
import assert from 'node:assert/strict';
import * as C from '../src/config.js';
import { makeEnv, makeRng, observe, reset, step, bodyAxes } from '../src/sim.js';
import { makeBrain, KINDS } from '../src/factory.js';
import { loadBrainJSON } from '../tools/brainfile.mjs';
import { makeAnalyticPolicy } from '../tools/analytic_baseline.mjs';
import { startSeed } from '../tools/evalkit.mjs';
import { weightsRule } from '../src/rule.js';

const fresh = () => reset(makeEnv(makeRng(0), 'hoop-v2'));
const close = (a, b) => assert.ok(Math.abs(a - b) < 1e-11, `${a} != ${b}`);

test('catch preserves relative position, dissipates energy and rests on the floor', () => {
  const e = fresh();
  e.fly.p = [0, 1, 1];
  e.fly.yaw = Math.PI;
  e.fly.v = [1, -3, 0];
  e.ball.p = [0.2, C.BALL_R, 0.6];
  e.ball.v = [-1, 0, 0];
  const offset = e.ball.p.map((x,j) => x-e.fly.p[j]);
  const energy = () => Math.hypot(...e.fly.v) ** 2 + C.RECOIL * Math.hypot(...e.ball.v) ** 2;
  const before = energy();
  step(e, [0, 0, 0, 1, 0]);
  assert.ok(e.holding && energy() < before);
  assert.equal(e.ball.p[1], C.BALL_R);
  assert.equal(e.ball.v[1], 0);
  for (let j = 0; j < 3; j++) close(e.ball.p[j] - e.fly.p[j], offset[j]);
  assert.throws(() => weightsRule({rule:'hoop'}, e.rule), /requested/);
});

test('release uses current carrier, including after banking and climbing', () => {
  const e = fresh();
  e.fly.p = [0, 0.84, 1];
  e.ball.p = [0, C.BALL_R, 0.4];
  for (let k = 0; k < 10; k++) step(e, [0.3, 0.2, 0.9, 1, 0]);
  assert.ok(e.holding);
  const { fx, fy, fz, ux, uy, uz } = bodyAxes(e.fly.yaw, e.fly.pitch);
  const p = e.ball.p.slice(), v = e.fly.v.slice();
  close(p[1], e.fly.p[1] - C.GRAB_DOWN);
  const launch = v.map((x,j) => x + C.RELEASE_MAX * ([fx,fy,fz][j] + 0.12 * [ux,uy,uz][j]));
  step(e, [0, 0, 0, -1, 1]);
  assert.deepEqual(e.release.position, p);
  launch.forEach((x,j) => close(x,e.release.velocity[j]));
  close(e.release.speed, Math.hypot(...launch));
});

test('floor invariant across random starts, all actor kinds, random actions and analytic flight', () => {
  const graph = loadBrainJSON(), rng = makeRng(8372), e = fresh(), act = new Float64Array(C.ACT);
  // Observe every position write, including all six 120 Hz carry substeps.
  let y = e.ball.p[1];
  Object.defineProperty(e.ball.p, '1', {
    get: () => y,
    set(value) { assert.ok(value >= C.BALL_R); y = value; },
  });
  const controllers = KINDS.map(kind => {
    const b = makeBrain(kind, graph);
    return b.bindParams(b.initParams(rng));
  });
  controllers.push((_, a) => { for (let j = 0; j < a.length; j++) a[j] = rng() * 2 - 1; });
  const analytic = makeAnalyticPolicy({rule: e.rule});
  controllers.push(analytic);
  for (const fn of controllers) {
    for (let i = 0; i < 100; i++) {
      reset(e,makeRng(startSeed(4343,i)));
      // Exercise extended carries even for untrained actors that never approach the ball.
      if (fn !== analytic && i % 2) {
        e.fly.p = [e.ball.p[0], 0.9, e.ball.p[2] + 0.6];
        step(e,[0,0,0,1,0]);
        assert.ok(e.holding);
      }
      for (;;) {
        if (e.k < C.EPISODE_STEPS) fn(observe(e),act);
        if (fn !== analytic && i % 2 && e.k < 25) act[3] = 1;
        const done = step(e,act);
        assert.ok(e.ball.p[1] >= C.BALL_R);
        if (e.holding) {
          assert.deepEqual(e.ball.v,e.fly.v);
          for (let j = 0; j < 3; j++) close(e.ball.p[j] - e.fly.p[j], e.carryOffset[j]);
        }
        if (done) break;
      }
      if (fn === analytic) assert.ok(e.scored);
    }
  }
});

test('ascending through the opening disqualifies the same shot only under hoop-v2', () => {
  for (const rule of ['hoop', 'hoop-v2']) {
    const e = reset(makeEnv(makeRng(0),rule));
    e.ball.p = [0, C.HOOP.y - 0.1, C.HOOP.z];
    e.ball.v = [0, 3, 0];
    e.shots = 1;
    for (let i = 0; i < 30 && !e.crossing; i++) step(e,[0,0,0,0,0]);
    assert.equal(e.crossing.offset,0);
    assert.equal(e.scored,rule === 'hoop');
    reset(e);
    assert.equal(e.fromBelow,false);
  }
});

test('default ballistic solver still targets the archived vertical plane', async () => {
  const { solveBallisticRelease } = await import('../tools/analytic_baseline.mjs');
  const p = [0, C.HOOP.y - 0.3, C.HOOP.z + 6];
  const a = solveBallisticRelease(p);
  assert.ok(a.scored && a.converged);
  assert.deepEqual(a, solveBallisticRelease(p, undefined, {rule:'legacy'}));
});
