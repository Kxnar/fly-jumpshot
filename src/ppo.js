// Proximal policy optimisation (Schulman et al., 2017) over a controller's
// parameters.
//
// ES and CEM only see one number per episode. Here every control step is graded,
// so "you let go of the ball too early" is not averaged together with "your
// approach was good".
//
// While training, Gaussian noise is added to the actuator drives, before they are
// squashed into commands. The controller that is evaluated and shipped has no
// noise. The value network only exists during training; it is the same size for
// every controller, and also sees the clock, because episodes have a fixed end.

import * as C from './config.js';
import { makeEnv, observe, reset, step } from './sim.js';

function gauss(rng) {
  const u = Math.max(1e-12, rng());
  return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * rng());
}

export function makeAdam(n) {
  const m = new Float64Array(n), v = new Float64Array(n);
  let t = 0;
  // Descends, after scaling g down to at most `maxNorm`.
  return (p, g, lr, maxNorm) => {
    let norm = 0;
    for (let i = 0; i < n; i++) norm += g[i] * g[i];
    const scale = Math.min(1, maxNorm / (Math.sqrt(norm) + 1e-12));
    t++;
    const c1 = 1 - Math.pow(0.9, t), c2 = 1 - Math.pow(0.999, t);
    for (let i = 0; i < n; i++) {
      const x = g[i] * scale;
      m[i] = 0.9 * m[i] + 0.1 * x;
      v[i] = 0.999 * v[i] + 0.001 * x * x;
      p[i] -= lr * (m[i] / c1) / (Math.sqrt(v[i] / c2) + 1e-8);
    }
  };
}

const VIN = C.OBS + 1;

// Two-layer tanh value network, one scalar out.
function makeCritic(rng, hid) {
  const oB1 = VIN * hid, oW2 = oB1 + hid, oB2 = oW2 + hid, n = oB2 + 1;
  const p = new Float64Array(n), g = new Float64Array(n), y = new Float64Array(hid);
  for (let i = 0; i < oB1; i++) p[i] = gauss(rng) / Math.sqrt(VIN);
  let x = null;
  return {
    p, g, adam: makeAdam(n),
    forward(input) {
      x = input;
      let out = p[oB2];
      for (let j = 0; j < hid; j++) {
        let s = p[oB1 + j];
        for (let i = 0; i < VIN; i++) s += p[j * VIN + i] * x[i];
        y[j] = Math.tanh(s);
        out += p[oW2 + j] * y[j];
      }
      return out;
    },
    backward(d) {
      g[oB2] += d;
      for (let j = 0; j < hid; j++) {
        g[oW2 + j] += d * y[j];
        const q = d * p[oW2 + j] * (1 - y[j] * y[j]);
        g[oB1 + j] += q;
        for (let i = 0; i < VIN; i++) g[j * VIN + i] += q * x[i];
      }
    },
  };
}

export function makePPO(rng, brain, opts = {}) {
  const episodes = opts.episodes ?? 64;
  const cap = episodes * C.EPISODE_STEPS;
  const env = makeEnv(rng, opts.rule);
  const curriculum = opts.curriculum ?? 0;
  if ((opts.requireHeight || curriculum) && env.rule !== 'hoop-v2') throw Error('Training interventions require hoop-v2');
  if (!Number.isInteger(curriculum) || curriculum < 0) throw Error('Invalid curriculum duration');
  env.requireHeight = !!opts.requireHeight;
  return {
    rng, brain,
    nParams: brain.nParams,
    mean: brain.initParams(rng),
    logStd: new Float64Array(C.ACT).fill(opts.logStd ?? -0.5),
    learner: brain.learner(),
    critic: makeCritic(rng, opts.criticHidden ?? 64),
    adam: makeAdam(brain.nParams),
    adamStd: makeAdam(C.ACT),
    env, curriculum,
    episodes,                             // per iteration, each from a new start
    epochs: opts.epochs ?? 4,
    minibatch: opts.minibatch ?? 512,
    lr: opts.lr ?? 1e-3,
    lrFinal: opts.lrFinal ?? (opts.lr ?? 1e-3) * 0.1,  // reached linearly at `iters`
    criticLr: opts.criticLr ?? 1e-3,
    iters: opts.iters ?? 500,
    gamma: opts.gamma ?? 0.99,
    lambda: opts.lambda ?? 0.95,
    clip: opts.clip ?? 0.2,
    targetKl: opts.targetKl ?? 0.03,
    entropy: opts.entropy ?? 0,
    rewardScale: opts.rewardScale ?? 0.05,
    iter: 0,
    episode: 0,                           // next unused training episode number
    lastMeanReward: 0,
    lastSuccess: 0,
    lastKl: 0,
    buf: {
      x: new Float64Array(cap * VIN), a: new Float64Array(cap * C.ACT),
      logp: new Float64Array(cap), v: new Float64Array(cap), r: new Float64Array(cap),
      end: new Uint8Array(cap), adv: new Float64Array(cap), ret: new Float64Array(cap),
    },
  };
}

// Ease pickup without changing the RNG stream or providing expert actions.
// Keep the ball on the floor, leaving the goal and full carry distance fixed.
export function easePickup(env, fraction) {
  const {fly, ball} = env;
  fly.p[0] += fraction * (ball.p[0] - fly.p[0]);
  fly.p[1] += fraction * (C.BALL_R + C.GRAB_DOWN + 0.25 - fly.p[1]);
  fly.p[2] += fraction * (ball.p[2] + C.GRAB_FWD - fly.p[2]);
  fly.yaw += fraction * (Math.atan2(C.HOOP.x - fly.p[0], C.HOOP.z - fly.p[2]) +
    (fly.p[0] > 0 ? 2 * Math.PI : 0) - fly.yaw);
}

// startRng(episode) -> the random stream that episode's start is drawn from.
export function ppoIteration(ppo, startRng) {
  const { rng, brain, learner, critic, env, buf, logStd, mean, gamma, lambda, clip } = ppo;
  const A = C.ACT;
  const noisy = new Float64Array(A), act = new Float64Array(A), std = new Float64Array(A);
  let n = 0, total = 0, scored = 0;

  // --- roll out ---
  learner.setParams(mean);
  for (let k = 0; k < A; k++) std[k] = Math.exp(logStd[k]);
  for (let e = 0; e < ppo.episodes; e++) {
    reset(env, startRng(ppo.episode++));
    if (ppo.iter < ppo.curriculum) easePickup(env, 1 - ppo.iter / ppo.curriculum);
    for (let over = false; !over; n++) {
      const x = buf.x.subarray(n * VIN, (n + 1) * VIN);
      x.set(observe(env));
      x[C.OBS] = env.k / C.EPISODE_STEPS;
      const z = learner.forward(x.subarray(0, C.OBS));
      let lp = 0;
      for (let k = 0; k < A; k++) {
        const g = gauss(rng);
        noisy[k] = z[k] + std[k] * g;
        lp -= 0.5 * g * g + logStd[k];
      }
      buf.a.set(noisy, n * A);
      buf.logp[n] = lp;
      buf.v[n] = critic.forward(x);
      const before = env.reward;
      over = step(env, brain.squash(noisy, act));
      while (!over && env.k >= C.EPISODE_STEPS) over = step(env);
      buf.r[n] = (env.reward - before) * ppo.rewardScale;
      buf.end[n] = over ? 1 : 0;
    }
    total += env.reward;
    scored += env.scored ? 1 : 0;
  }

  // --- generalised advantage estimates ---
  let run = 0;
  for (let t = n - 1; t >= 0; t--) {
    const next = buf.end[t] ? 0 : buf.v[t + 1];
    if (buf.end[t]) run = 0;
    run = buf.r[t] + gamma * next - buf.v[t] + gamma * lambda * run;
    buf.adv[t] = run;
    buf.ret[t] = run + buf.v[t];
  }
  let mu = 0, sd = 0;
  for (let t = 0; t < n; t++) mu += buf.adv[t] / n;
  for (let t = 0; t < n; t++) sd += (buf.adv[t] - mu) ** 2 / n;
  sd = Math.sqrt(sd) + 1e-8;

  // --- update ---
  const order = Array.from({ length: n }, (_, t) => t);
  const g = new Float64Array(ppo.nParams), gStd = new Float64Array(A), dz = new Float64Array(A);
  const frac = Math.min(1, ppo.iter / ppo.iters);
  const lr = ppo.lr + (ppo.lrFinal - ppo.lr) * frac;
  let kl = 0;
  for (let epoch = 0; epoch < ppo.epochs; epoch++) {
    for (let i = n - 1; i > 0; i--) {
      const j = Math.floor(rng() * (i + 1));
      const t = order[i]; order[i] = order[j]; order[j] = t;
    }
    kl = 0;
    for (let at = 0; at < n; at += ppo.minibatch) {
      const end = Math.min(n, at + ppo.minibatch), size = end - at;
      learner.setParams(mean);
      gStd.fill(-ppo.entropy);
      for (let i = at; i < end; i++) {
        const t = order[i], x = buf.x.subarray(t * VIN, (t + 1) * VIN);
        const z = learner.forward(x.subarray(0, C.OBS));
        let lp = 0;
        for (let k = 0; k < A; k++) {
          const q = (buf.a[t * A + k] - z[k]) * Math.exp(-logStd[k]);
          lp -= 0.5 * q * q + logStd[k];
        }
        const logRatio = lp - buf.logp[t], ratio = Math.exp(logRatio);
        kl += (ratio - 1 - logRatio) / n;
        const adv = (buf.adv[t] - mu) / sd;
        // The clipped objective is flat, so has no gradient, past the clip.
        if (!(adv > 0 ? ratio > 1 + clip : ratio < 1 - clip)) {
          for (let k = 0; k < A; k++) {
            const q = (buf.a[t * A + k] - z[k]) * Math.exp(-logStd[k]);
            dz[k] = -adv * ratio * q * Math.exp(-logStd[k]) / size;
            gStd[k] -= adv * ratio * (q * q - 1) / size;
          }
          learner.backward(dz);
        }
        critic.backward((critic.forward(x) - buf.ret[t]) / size);
      }
      learner.grad(mean, g);
      ppo.adam(mean, g, lr, 0.5);
      ppo.adamStd(logStd, gStd, lr, 0.5);
      critic.adam(critic.p, critic.g, ppo.criticLr, 0.5);
      critic.g.fill(0);
    }
    if (kl > ppo.targetKl) break;
  }

  ppo.iter++;
  ppo.lastKl = kl;
  ppo.lastMeanReward = total / ppo.episodes;
  ppo.lastSuccess = scored / ppo.episodes;
  return ppo;
}
