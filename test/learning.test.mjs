import { test } from 'node:test';
import assert from 'node:assert/strict';
import { makeEnv, makeRng, reset, hoopMiss } from '../src/sim.js';
import { easePickup } from '../src/ppo.js';
import { HOOP, BALL_R } from '../src/config.js';

test('training-only reach restriction rejects low arcs without changing reachable bonuses', () => {
  const p = [0, BALL_R, HOOP.z + 4];
  assert.equal(hoopMiss(p, [0, 1, -4], true), Infinity);
  assert.ok(hoopMiss(p, [0, 1, -4]) < 6);
  for (const vy of [10, 11, 12]) {
    const v = [0, vy, -4];
    assert.equal(hoopMiss(p, v, true), hoopMiss(p,v));
  }
});

test('curriculum leaves the ball and full-distribution resets unchanged', () => {
  const env = reset(makeEnv(makeRng(1), 'hoop-v2'));
  const before = JSON.stringify(env);
  easePickup(env, 0);
  assert.equal(JSON.stringify(env), before);
  const ball = env.ball.p.slice();
  easePickup(env, 1);
  assert.deepEqual(env.ball.p, ball);
  assert.equal(env.fly.p[0], ball[0]);
  assert.ok(env.fly.p[1] > BALL_R);
  reset(env,makeRng(1));
  assert.equal(JSON.stringify(env), before);
});

test('the proposed bank is protected without generating any episodes', async () => {
  const { assertUnlockedSeed } = await import('../tools/evalkit.mjs');
  const { LOCKED_SEEDS } = await import('../tools/analytic_baseline.mjs');
  assert.ok(LOCKED_SEEDS.includes(1847362051));
  assert.throws(() => assertUnlockedSeed(1847362051), /locked/);
});
