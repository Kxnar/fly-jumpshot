import { test } from 'node:test';
import assert from 'node:assert/strict';
import { BALL_R, HOOP as h, EPISODE_STEPS, SCORE_BONUS } from '../src/config.js';
import { makeEnv, makeRng, step, reset, downwardCrossing, hoopMiss } from '../src/sim.js';
import { weightsRule } from '../src/rule.js';
import { checkBanks, startSeed } from '../tools/evalkit.mjs';
import { evaluateController, makeAnalyticPolicy, solveBallisticRelease } from '../tools/analytic_baseline.mjs';

function shot(x, y, vx, vy, rule = 'hoop') {
  const env = reset(makeEnv(makeRng(42), rule));
  env.ball.p = [x, h.y + y, h.z];
  env.ball.v = [vx, vy, 0];
  env.shots = 1;
  return env;
}
const idle = [0, 0, 0, 0, 0];

test('downward crossing uses both interpolated coordinates and strict clearance', () => {
  const c = downwardCrossing(1, h.y + 1, h.z + 1, [0, h.y - 1, h.z - 1]);
  assert.deepEqual(c.point, [0.5, h.y, h.z]);
  assert.equal(c.offset, 0.5);
  assert.equal(downwardCrossing(0, h.y, h.z, [0, h.y - 1, h.z]), null);
  for (const [x, vx, expected] of [[0, 15, true], [0.8, -15, false],
    [h.r - BALL_R, 0, false], [h.r - BALL_R - 1e-6, 0, true]]) {
    const env = shot(x, 0.02, vx, -4);
    step(env, idle);
    assert.equal(env.scored, expected);
  }
  const env = shot(0.4, 0.02, 0, -4);
  env.ball.p[2] += 0.4;
  step(env, idle);
  assert.equal(env.scored, false);
});

test('rising through legacy target is only a legacy score', () => {
  for (const rule of ['legacy', 'hoop']) {
    const env = shot(0, -0.1, 0, 5, rule);
    env.ball.p[2] += 0.05;
    env.ball.v[2] = -2;
    assert.equal(step(env, idle), rule === 'legacy');
    assert.equal(env.scored, rule === 'legacy');
  }
});

test('shot at buzzer can score on descent without further controls or shaping', () => {
  const env = shot(0, -0.1, 0, 5);
  env.k = EPISODE_STEPS - 1;
  assert.equal(step(env, idle), false);
  const before = env.reward;
  while (!step(env)) assert.ok(env.k < 180);
  assert.equal(env.scored, true);
  assert.equal(env.reward, before + SCORE_BONUS);
  assert.ok(env.ball.v[1] < 0);
  assert.equal(env.crossing.offset, 0);
  reset(env);
  assert.equal(env.crossing, null);
  assert.equal(env.release, null);
});

test('carried ball cannot score, release on crossing step earns score bonus', () => {
  const env = shot(0, 0.01, 0, 0);
  env.holding = true;
  env.fly.p = [0, h.y + 0.43, h.z + 0.6];
  env.fly.v = [0, -1, 0];
  step(env, idle);
  assert.equal(env.scored, false);
  const before = env.reward;
  step(env, [0, 0, 0, -1, 0]);
  assert.equal(env.scored, true);
  assert.ok(env.reward - before > SCORE_BONUS - 1);
});

test('shaping favours descent and analytic approach works without changing starts', () => {
  const p = [0, h.y, h.z];
  assert.ok(hoopMiss(p, [5, 5, 0]) > 1);
  const solution = solveBallisticRelease([0, h.y - 0.3, h.z + 6], p, { rule: 'hoop' });
  assert.ok(solution.scored && solution.rollout.vCross[1] < 0);
  const r = evaluateController(makeAnalyticPolicy({ rule: 'hoop' }), { seed: 4242, episodes: 20 });
  assert.equal(r.makes, 20);
  assert.equal(r.shotsPerEpisode, 1);
});

test('old weights imply legacy, explicit rule conflicts and split overlap fail', () => {
  assert.equal(weightsRule({}), 'legacy');
  assert.equal(weightsRule({ rule: 'hoop' }), 'hoop');
  assert.throws(() => weightsRule({}, 'hoop'), /requested/);
  assert.throws(() => weightsRule({ rule: 'hoop' }, 'legacy'), /requested/);
  assert.throws(() => makeEnv(makeRng(42), 'other'), /Unknown rule/);
  assert.throws(() => checkBanks([[3, 2], [4242, 20], [startSeed(4242, 19), 10]]), /overlap/);
  assert.throws(() => checkBanks([[4, 0]]), /Invalid/);
});

test('development selection uses total makes, then return, then lower rate and requires both seeds', async () => {
  const { selectRate } = await import('../tools/hoop_experiment.mjs');
  const rows = [0.001, 0.003].flatMap(lr => [2, 3].map(seed => ({ lr, seed, makes: 40, reward: 50 })));
  assert.equal(selectRate(rows).lr, 0.001);
  rows[3].reward++;
  assert.equal(selectRate(rows).lr, 0.003);
  rows[1].makes++;
  assert.equal(selectRate(rows).lr, 0.001);
  assert.throws(() => selectRate(rows.slice(1)), /Incomplete/);
  assert.throws(() => selectRate([...rows.slice(1), rows[1]]), /Incomplete/);
});
