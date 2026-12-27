// Replay fixed policies only on the analytic feasibility development starts.
import { readFileSync, readdirSync } from 'node:fs';
import { makeEnv, makeRng, observe, reset, step } from '../src/sim.js';
import { weightsRule } from '../src/rule.js';
import { makeBrain, brainOptions } from '../src/factory.js';
import { BALL_R, EPISODE_STEPS, HOOP, RECOIL, G } from '../src/config.js';
import { loadBrainJSON } from './brainfile.mjs';
import { startSeed } from './evalkit.mjs';

const graph = loadBrainJSON(), episodes = 100;
const dir = 'results/hoop';
const rows = [];
for (const file of readdirSync(dir).filter(name => name.endsWith('-evaluated.json'))) {
  const w = JSON.parse(readFileSync(dir + '/' + file));
  const fn = makeBrain(w.kind, graph, brainOptions(w)).bindParams(Float64Array.from(w.params));
  const env = makeEnv(makeRng(0), weightsRule(w, 'hoop')), act = new Float64Array(5);
  const row = { arm: w.kind, seed: w.seed, pickups: 0, attempts: 0, low: 0, underground: 0, below: 0, makes: 0 };
  const audit = { maxGrabJump: 0, maxGrabEnergyGain: 0, maxFlySpeed: 0, maxBallSpeed: 0, upwardInside: 0, upwardThenMade: 0, sameShot: 0 };
  let height = 0, push = 0, maxY = 0, carry = 0, floor = 0;
  for (let i = 0; i < episodes; i++) {
    reset(env, makeRng(startSeed(4343, i)));
    let first = false, upward = false, fromBelow = false;
    let apex = BALL_R;
    for (;;) {
      if (env.k < EPISODE_STEPS) fn(observe(env), act);
      if (env.holding && env.shots === 0) {
        carry++;
        if (env.fly.p[1] < 0.6) floor++;
        if (act[3] < 0) {
          first = true;
          apex = env.ball.p[1];
          row.attempts++;
          if (apex < 0) row.underground++;
          height += env.fly.p[1];
          push += Math.max(0, act[4]);
          if (env.fly.p[1] < 0.6) row.low++;
        }
      }
      const descending = env.ball.v[1] < 0 && !env.holding;
      const [x, y, z] = env.ball.p;
      const held = env.holding;
      const energy = 0.5 * Math.hypot(...env.ball.v) ** 2 + G * y;
      const oldFlySpeed = Math.hypot(...env.fly.v);
      const end = step(env, act);
      const [bx, by, bz] = env.ball.p;
      if (!held && env.holding) {
        // The archived catch snaps before the fly moves, with unchanged fly velocity.
        audit.maxGrabJump = Math.max(audit.maxGrabJump, Math.hypot(bx-x, by-y, bz-z));
        audit.maxGrabEnergyGain = Math.max(audit.maxGrabEnergyGain,
          RECOIL * (0.5 * oldFlySpeed ** 2 + G * by - energy));
      }
      audit.maxFlySpeed = Math.max(audit.maxFlySpeed, Math.hypot(...env.fly.v));
      audit.maxBallSpeed = Math.max(audit.maxBallSpeed, Math.hypot(...env.ball.v), env.release?.speed ?? 0);
      if (!held && env.holding) fromBelow = false;
      if (y < HOOP.y && by >= HOOP.y) {
        const t = (HOOP.y - y) / (by - y);
        if (Math.hypot(x + (bx-x)*t - HOOP.x, z + (bz-z)*t - HOOP.z) < HOOP.r) {
          upward = fromBelow = true;
          audit.upwardInside++;
        }
      }
      if (first) {
        if (!env.holding) apex = Math.max(apex, env.ball.p[1]);
        if (end || env.holding || (descending && env.ball.p[1] <= BALL_R)) {
          maxY += apex;
          if (apex <= HOOP.y) row.below++;
          first = false;
        }
      }
      if (end) break;
    }
    if (fromBelow && env.scored) audit.sameShot++;
    if (upward && env.scored) audit.upwardThenMade++;
    row.pickups += +env.pickup;
    row.makes += +env.scored;
  }
  const avg = (n, d = row.attempts) => d ? +(n / d).toFixed(3) : null;
  rows.push({ ...row, audit, floorFraction: avg(floor, carry), meanY: avg(height), push: avg(push), apex: avg(maxY) });
}
console.log(JSON.stringify({development: 4343, episodes, rows}, null, 2));
