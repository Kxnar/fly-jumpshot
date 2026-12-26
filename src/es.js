// Evolution strategies with antithetic sampling, common random numbers and Adam
// (Salimans et al., 2017).
//
// CEM keeps the best few of a population and averages them. In a couple of
// thousand dimensions that throws away most of what the population measured. ES
// uses every sample: each perturbation is tried in both directions on the same
// starts, and the difference in return is a directional derivative.
//
// Knows nothing about controllers or the simulator: `evaluate` scores a
// parameter vector on a list of episode numbers.

function gauss(rng) {
  const u = Math.max(1e-12, rng());
  return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * rng());
}

export function makeES(rng, brain, opts = {}) {
  const n = brain.nParams;
  return {
    rng,
    nParams: n,
    mean: brain.initParams(rng),
    m: new Float64Array(n),
    v: new Float64Array(n),
    pairs: opts.pairs ?? 32,        // antithetic pairs per iteration
    batch: opts.batch ?? 4,         // starts per pair, the same ones for + and -
    sharedStarts: opts.sharedStarts ?? false,  // one set of starts for all pairs
    sigma: opts.sigma ?? 0.05,
    lr: opts.lr ?? 0.02,
    lrFinal: opts.lrFinal ?? opts.lr ?? 0.02,  // reached linearly at iteration `iters`
    iters: opts.iters ?? 1000,
    beta1: 0.9, beta2: 0.999,
    weightDecay: opts.weightDecay ?? 0,
    iter: 0,
    episode: 0,                     // next unused training episode number
    lastMeanReward: 0,
    lastSuccess: 0,
  };
}

// Ranks scaled to [-0.5, 0.5], so one freak return cannot dominate a step.
export function centeredRanks(x) {
  const order = Array.from(x, (_, i) => i).sort((a, b) => x[a] - x[b]);
  const r = new Float64Array(x.length);
  for (let i = 0; i < order.length;) {
    let j = i;
    while (j < order.length && x[order[j]] === x[order[i]]) j++;
    for (let k = i; k < j; k++) r[order[k]] = (i + j - 1) / 2 / (x.length - 1) - 0.5;
    i = j;
  }
  return r;
}

// evaluate(params, episodes) -> { reward, scored }, both averaged over `episodes`.
export function esIteration(es, evaluate) {
  const { nParams: n, pairs, batch, sigma, mean, rng } = es;
  const noise = [];
  const returns = new Float64Array(2 * pairs);
  const p = new Float64Array(n);
  let reward = 0, scored = 0;

  const starts = () => Array.from({ length: batch }, () => es.episode++);
  const shared = es.sharedStarts ? starts() : null;
  for (let k = 0; k < pairs; k++) {
    const eps = new Float64Array(n);
    for (let i = 0; i < n; i++) eps[i] = gauss(rng);
    noise.push(eps);
    const episodes = shared ?? starts();
    for (const side of [0, 1]) {
      const s = side ? -sigma : sigma;
      for (let i = 0; i < n; i++) p[i] = mean[i] + s * eps[i];
      const r = evaluate(p, episodes);
      returns[2 * k + side] = r.reward;
      reward += r.reward / (2 * pairs);
      scored += r.scored / (2 * pairs);
    }
  }

  const u = centeredRanks(returns);
  const grad = new Float64Array(n);
  for (let k = 0; k < pairs; k++) {
    const d = (u[2 * k] - u[2 * k + 1]) / (2 * pairs * sigma);
    const eps = noise[k];
    for (let i = 0; i < n; i++) grad[i] += d * eps[i];
  }

  es.iter++;
  const { m, v, beta1, beta2 } = es;
  const lr = es.lr + (es.lrFinal - es.lr) * Math.min(1, es.iter / es.iters);
  const c1 = 1 - Math.pow(beta1, es.iter), c2 = 1 - Math.pow(beta2, es.iter);
  for (let i = 0; i < n; i++) {
    m[i] = beta1 * m[i] + (1 - beta1) * grad[i];
    v[i] = beta2 * v[i] + (1 - beta2) * grad[i] * grad[i];
    mean[i] += lr * ((m[i] / c1) / (Math.sqrt(v[i] / c2) + 1e-8) - es.weightDecay * mean[i]);
  }
  es.lastMeanReward = reward;
  es.lastSuccess = scored;
  return es;
}
