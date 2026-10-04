// Cross-entropy method (evolution strategies) over a controller's parameters.
// Gradient-free on purpose: it trains in seconds inside a browser worker and
// needs no autodiff stack, which is the same practical constraint that shapes
// connectome-constrained embodied models.
//
// The brain supplies initParams and nParams, so one loop trains both the
// MaleCNS brain and the placeholder MLP.

import * as C from './config.js';

function gauss(rng) {
  const u = Math.max(1e-12, rng());
  return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * rng());
}

export function makeCEM(rng, brain, opts = {}) {
  return {
    rng,
    brain,
    nParams: opts.nParams ?? brain.nParams,
    mean: brain.initParams(rng),
    best: null,
    sigma0: opts.sigma0 ?? 0.5,
    sigma: opts.sigma0 ?? 0.5,
    sigmaMin: opts.sigmaMin ?? 0.04,
    sigmaHalfLife: opts.sigmaHalfLife ?? 500,   // iterations for the search width to halve
    pop: opts.pop ?? 48,
    eliteFrac: opts.eliteFrac ?? 0.2,
    smooth: opts.smooth ?? 0.25,
    iter: 0,
    lastMeanReward: 0,
    lastBestReward: -Infinity,
    lastSuccess: 0,
    history: [],
  };
}

export function sampleParams(cem) {
  const p = new Float64Array(cem.nParams);
  const s = cem.sigma;
  for (let i = 0; i < p.length; i++) p[i] = cem.mean[i] + s * gauss(cem.rng);
  return p;
}

// evaluate(params) -> { reward, scored }
export function trainIteration(cem, evaluate) {
  const elite = Math.max(2, Math.round(cem.pop * cem.eliteFrac));
  const results = [];

  for (let k = 0; k < cem.pop; k++) {
    const params = sampleParams(cem);
    const r = evaluate(params);
    results.push({ params, reward: r.reward, scored: r.scored });
  }

  results.sort((a, b) => b.reward - a.reward);
  const newMean = new Float64Array(cem.nParams);
  for (let e = 0; e < elite; e++) {
    const p = results[e].params;
    for (let i = 0; i < cem.nParams; i++) newMean[i] += p[i];
  }
  for (let i = 0; i < cem.nParams; i++) newMean[i] /= elite;

  const keep = 1 - cem.smooth;
  for (let i = 0; i < cem.nParams; i++) {
    cem.mean[i] = cem.smooth * cem.mean[i] + keep * newMean[i];
  }
  cem.iter++;
  cem.sigma = Math.max(cem.sigmaMin, cem.sigma0 * Math.pow(0.5, cem.iter / cem.sigmaHalfLife));

  const top = results.slice(0, elite);
  cem.lastMeanReward = top.reduce((s, r) => s + r.reward, 0) / elite;
  cem.lastBestReward = results[0].reward;
  cem.lastSuccess = top.reduce((s, r) => s + (r.scored ? 1 : 0), 0) / elite;
  cem.best = results[0].scored ? results[0].params : cem.best;
  cem.history.push({ iter: cem.iter, mean: cem.lastMeanReward, best: cem.lastBestReward, succ: cem.lastSuccess });
  if (cem.history.length > 5000) cem.history.shift();
  return cem;
}

// Best policy we have seen so far: any scored sample, else the current mean.
export function bestParams(cem) {
  return cem.best ?? cem.mean;
}