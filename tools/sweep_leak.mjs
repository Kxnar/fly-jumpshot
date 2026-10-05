// scratch: find where the reward decomposition stops matching sim.js
import * as C from '../src/config.js';
import { makeEnv, makeRng, step, reset } from '../src/sim.js';

function objectiveDist(env, carrying) {
  const f = env.fly.p;
  if (carrying) { const h = C.HOOP; return Math.hypot(f[0]-h.x, f[1]-h.y, f[2]-h.z); }
  const b = env.ball.p;
  return Math.hypot(f[0]-b[0], f[1]-b[1], f[2]-b[2]);
}

const act = new Float64Array(C.ACT);
function holdForever(env, out) {
  const ball = env.ball.p;
  const horiz = Math.hypot(ball[0]-env.fly.p[0], ball[2]-env.fly.p[2]);
  const targetAlt = !env.holding ? (horiz < 3.2 ? C.BALL_R+C.GRAB_DOWN+0.15 : 3.1) : 4.05;
  const tx = env.holding ? 0 : ball[0];
  const tz = env.holding ? -6.2 : ball[2];
  const dx = tx-env.fly.p[0], dz = tz-env.fly.p[2], dy = targetAlt-env.fly.p[1];
  let dyaw = Math.atan2(dx,dz)-env.fly.yaw;
  while (dyaw > Math.PI) dyaw -= 2*Math.PI;
  while (dyaw < -Math.PI) dyaw += 2*Math.PI;
  const arrived = env.holding && Math.hypot(dx,dz) < 0.8;
  const wantPitch = arrived ? 0.0 : env.holding ? -0.25
    : Math.max(-0.6, Math.min(0.6, Math.atan2(dy, Math.hypot(dx,dz))));
  out[0] = Math.max(-1, Math.min(1, (wantPitch-env.fly.pitch)*2.0));
  out[1] = Math.max(-1, Math.min(1, dyaw*2.0));
  out[2] = Math.max(0, Math.min(1, 0.40+0.06*dy));
  if (!env.holding) {
    const reach = Math.hypot(ball[0]-env.fly.p[0], ball[1]-(env.fly.p[1]-C.GRAB_DOWN), ball[2]-env.fly.p[2]);
    out[3] = reach < C.GRAB_RANGE*0.8 ? 1 : -1;
  } else out[3] = 1;
  out[4] = 1;
}

const env = makeEnv(makeRng(1));
const rng = makeRng(1234);
let totalLeak = 0, shown = 0;
for (let e = 0; e < 40; e++) {
  reset(env, rng);
  let prevReward = 0, leak = 0;
  for (let n = 0; n < C.EPISODE_STEPS; n++) {
    holdForever(env, act);
    const carrying = env.holding;
    const dPrev = objectiveDist(env, carrying);
    const done = step(env, act);
    const mine = C.POTENTIAL_K * (dPrev - objectiveDist(env, carrying)) - C.TIME_COST;
    const simDelta = env.reward - prevReward;
    prevReward = env.reward;
    leak += simDelta - mine;
    if (Math.abs(simDelta - mine) > 1e-9 && shown < 10) {
      shown++;
      console.log(`ep${e} step ${n}: carrying=${carrying} heldFor=${env.heldFor} simDelta=${simDelta.toFixed(4)} mine=${mine.toFixed(4)} ` +
                  `scored=${env.scored} shots=${env.shots} landed=${env.landed} justRel=${env.justReleased}`);
    }
    if (done) break;
  }
  totalLeak += leak;
  if (Math.abs(leak) > 1e-9) {
    console.log(`ep${e}: LEAK ${leak.toFixed(4)} total=${env.reward.toFixed(3)} pickup=${env.pickup} scored=${env.scored} shots=${env.shots} steps=${env.k}`);
  }
}
console.log(`total leak over 40 episodes: ${totalLeak.toFixed(4)}`);