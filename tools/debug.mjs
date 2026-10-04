// Debug: where does an episode end, and why?
import * as C from '../src/config.js';
import { makeEnv, makeRng, reset, observe, step, runEpisode } from '../src/sim.js';
import { initParams, bindParams } from '../src/policy.js';

const rng = makeRng(7);
const env = makeEnv(makeRng(11));
const act = new Float64Array(C.ACT);

for (const label of ['random', 'hover']) {
  const params = initParams(makeRng(3));
  const fn = label === 'random'
    ? bindParams(params)
    : (obs, out) => { out.fill(0); out[2] = 0.38; out[3] = 1; };  // hover thrust, legs out

  reset(env, makeRng(5));
  let n = 0;
  const trace = [];
  while (n < C.EPISODE_STEPS) {
    fn(observe(env), act);
    const done = step(env, act);
    if (n < 3 || (done && n > 2)) {
      trace.push(`  t=${env.t.toFixed(2)} fly=[${env.fly.p.map(v => v.toFixed(2))}] ball=[${env.ball.p.map(v => v.toFixed(2))}] hold=${env.holding} landed=${env.landed} scored=${env.scored}`);
    }
    if (done) break;
    n++;
  }
  console.log(`${label}: steps=${n + 1} reward=${env.reward.toFixed(2)} scored=${env.scored} landed=${env.landed} holding=${env.holding} k=${env.k}`);
  console.log(trace.slice(0, 6).join('\n'));
}