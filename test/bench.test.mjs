import assert from 'node:assert/strict';
import { execFileSync } from 'node:child_process';
import { test } from 'node:test';
import { makeEnv, makeRng, runEpisode } from '../src/sim.js';
import { G, THRUST_MAX } from '../src/config.js';

test('rollout throughput includes the terminal step of every episode', () => {
  const env = makeEnv(makeRng(0));
  const rng = makeRng(12345);
  let expected = 0;
  for (let i = 0; i < 2; i++) {
    runEpisode(env, (_, act) => { act[2] = G / THRUST_MAX; }, rng);
    expected += env.k;
  }

  // Give each trial exactly one second without changing the test runner's clock.
  const script = `
    import { performance } from 'node:perf_hooks';
    let now = 0;
    performance.now = () => now += 1000;
    await import('./tools/bench.mjs');
  `;
  const output = execFileSync(process.execPath, [
    '--input-type=module', '-e', script, '--', 'bench', '--json',
    '--trials', '1', '--episodes', '2', '--pop', '8', '--iters', '1',
    '--mlp-forward-calls', '1', '--cns-forward-calls', '1',
  ], { cwd: new URL('../', import.meta.url), encoding: 'utf8' });
  assert.equal(JSON.parse(output).benchmarks.sim_steps_per_sec.median, expected);
});
