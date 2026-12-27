// Simulate a full attempt once. Keep poses and the real activations together
// so both views stay in sync during slow motion and instant replay.
import { ACT, EPISODE_STEPS } from '../src/config.js';
import { makeEnv, makeRng, reset, observe, step } from '../src/sim.js';

export function attempt(brain, params, seed, spot) {
  const env = reset(makeEnv(makeRng(seed),'hoop-v2'));
  if (spot) env.ball.p = spot.slice();
  const policy = brain.bindParams(params);
  const tap = brain.brain.tap;
  const act = new Float64Array(ACT);
  const frames = [];
  function record() {
    const {fly,ball,holding,scored,k,shots} = env;
    frames.push({
      k, shots, made:scored, ball:scored ? env.crossing.point : ball.p.slice(),
      body:{p:fly.p.slice(),yaw:fly.yaw,pitch:fly.pitch,holding},
      signals:[tap.x.slice(),tap.h1.slice(),tap.h2.slice(),act.slice()],
    });
  }
  for (;;) {
    if (env.k < EPISODE_STEPS) policy(observe(env),act);
    else act.fill(0);
    if (!env.k) record();
    const over = step(env,act);
    record();
    if (over) return frames;
  }
}
