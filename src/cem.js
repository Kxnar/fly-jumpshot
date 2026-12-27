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
    best: null,          // champion, see verifyBest
    bestReward: -Infinity,
    bestEpisodes: 0,     // how many episodes bestReward averages over
    verifyEvery: opts.verifyEvery ?? 5,        // iterations between challenges
    verifyEpisodes: opts.verifyEpisodes ?? 8,  // episodes each side gets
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

function average(evaluate, params, n) {
  let s = 0;
  for (let i = 0; i < n; i++) s += evaluate(params).reward;
  return s / n;
}

// Decide who is champion on fresh episodes, never on the one that got a sample
// noticed: with 48 candidates and one start each, the top reward is mostly luck.
// The sitting champion is re-tested too and keeps a running average, so a lucky
// first verification wears off instead of locking everyone else out.
function verifyBest(cem, evaluate, challengers) {
  const n = cem.verifyEpisodes;
  if (cem.best) {
    const r = average(evaluate, cem.best, n);
    cem.bestReward = (cem.bestReward * cem.bestEpisodes + r * n) / (cem.bestEpisodes + n);
    cem.bestEpisodes += n;
  }
  for (const params of challengers) {
    const r = average(evaluate, params, n);
    if (r > cem.bestReward) {
      cem.best = Float64Array.from(params);
      cem.bestReward = r;
      cem.bestEpisodes = n;
    }
  }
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
  if (cem.iter % cem.verifyEvery === 0) verifyBest(cem, evaluate, [cem.mean, results[0].params]);
  cem.history.push({ iter: cem.iter, mean: cem.lastMeanReward, best: cem.lastBestReward, succ: cem.lastSuccess });
  if (cem.history.length > 5000) cem.history.shift();
  return cem;
}

// Best policy verified so far, else the current mean.
export function bestParams(cem) {
  return cem.best ?? cem.mean;
}