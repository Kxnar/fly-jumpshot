import assert from 'node:assert/strict';
import { exactPairedPermutationTest, meanCI95 } from '../src/stats.js';

export const arms = ['cns','cns-shuffled','mlp-matched'];
export const seeds = Array.from({length:10}, (_,i) => 41+i);

// Invert the upper binomial tail and use symmetry for the upper endpoint.
export function exact95(k, n) {
  assert.ok(Number.isInteger(n) && n > 0 && Number.isInteger(k) && k >= 0 && k <= n);
  function lower(x) {
    if (x === 0) return 0;
    let lo = 0, hi = 1;
    for (let step = 0; step < 60; step++) {
      const p = (lo + hi) / 2;
      let tail = 0, choose = 1;
      for (let i = 0; i <= n; i++) {
        if (i >= x) tail += choose * p ** i * (1-p) ** (n-i);
        choose *= (n-i)/(i+1);
      }
      if (tail < 0.025) lo = p;
      else hi = p;
    }
    return (lo + hi) / 2;
  }
  return [lower(k), 1-lower(n-k)];
}

export function report(results, methods) {
  assert.deepEqual(methods, methods.length === 2 ? ['C','D'] : ['C']);
  const scores = {};
  for (const method of methods) {
    scores[method] = {};
    for (const arm of arms) {
      const makes = seeds.map(seed => {
        const mask = results[`${method}-${seed}-${arm}`];
        assert.match(mask, /^[01]{500}$/);
        return mask.split('1').length - 1;
      });
      scores[method][arm] = {
        makes,
        meanPercent: makes.reduce((a,b)=>a+b,0) / 50,
        qualified: makes.filter(k => k >= 400).length,
      };
    }
  }
  assert.equal(Object.keys(results).length, methods.length * 30 + 1);
  assert.match(results.analytic, /^[01]{500}$/);
  const real = scores.C.cns.makes, shuffled = scores.C['cns-shuffled'].makes;
  const primary = scores.C['mlp-matched'];
  const ordered = seeds.map((seed,i) => ({seed, makes: primary.makes[i]}))
    .sort((a,b) => a.makes-b.makes || a.seed-b.seed);
  return {
    seeds, scores, analytic: results.analytic.split('1').length - 1,
    primaryCI95: exact95(primary.qualified,10),
    wiring: {
      signFlipMakes: exactPairedPermutationTest(real, shuffled),
      pairedPoints: meanCI95(real.map((x,i) => (x-shuffled[i])/5)),
    },
    demoSeed: ordered[4].seed,
  };
}
