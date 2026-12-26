import { describe, it } from 'node:test';
import assert from 'node:assert/strict';

import {
  normalCdf, normalQuantile, tCrit95, mean, sampleStd, median, iqr,
  wilsonCI95, meanCI95, bootstrapMeanCI95, exactPairedPermutationTest,
  wilcoxonSignedRankTest, mcnemarExactTest, pairedEffectSize, holmBonferroni,
} from '../src/stats.js';

describe('normalCdf and normalQuantile', () => {
  it('invert each other accurately across standard quantiles', () => {
    for (const p of [0.001, 0.025, 0.1, 0.5, 0.9, 0.975, 0.999]) {
      const z = normalQuantile(p);
      assert.ok(Math.abs(normalCdf(z) - p) < 1e-6, `failed round-trip at p=${p}`);
    }
    assert.ok(Math.abs(normalQuantile(0.975) - 1.9599639845) < 1e-6);
    assert.ok(Math.abs(normalCdf(0) - 0.5) < 1e-7);
  });
});

describe('descriptive stats and Wilson CI', () => {
  it('computes mean, sampleStd, median, iqr', () => {
    const xs = [10, 12, 14, 16, 18];
    assert.equal(mean(xs), 14);
    assert.ok(Math.abs(sampleStd(xs) - Math.sqrt(10)) < 1e-12);
    assert.equal(median(xs), 14);
    assert.equal(iqr(xs), 4);
    assert.equal(median([1, 2, 3, 4]), 2.5);
  });

  it('computes exact Wilson 95% CI including extreme 0/n and n/n cases', () => {
    const w = wilsonCI95(289, 500);
    assert.ok(Math.abs(w.p - 0.578) < 1e-12);
    assert.ok(Math.abs(w.lo - 0.5342769779) < 1e-5);
    assert.ok(Math.abs(w.hi - 0.6205336250) < 1e-5);

    const w0 = wilsonCI95(0, 200);
    assert.equal(w0.p, 0);
    assert.equal(w0.lo, 0);
    assert.ok(w0.hi > 0.015 && w0.hi < 0.022);

    const w1 = wilsonCI95(200, 200);
    assert.equal(w1.p, 1);
    assert.equal(w1.hi, 1);
    assert.ok(w1.lo > 0.978 && w1.lo < 0.985);
  });
});

describe('Student-t CI and bootstrap CI', () => {
  it('computes Student-t 95% CI with exact df=4 critical value and Cornish-Fisher df>30', () => {
    const ci = meanCI95([10, 12, 14, 16, 18]);
    const expectedHalf = tCrit95(4) * Math.sqrt(10) / Math.sqrt(5);
    assert.ok(Math.abs((ci.hi - ci.mean) - expectedHalf) < 1e-12);
    assert.ok(Math.abs(tCrit95(100) - 1.984) < 0.002);
  });

  it('bootstrapMeanCI95 is deterministic and contains sample mean', () => {
    const xs = [0.92, 0.95, 0.96, 0.97, 0.98, 0.985, 0.99, 0.99, 0.995, 1.0];
    const a = bootstrapMeanCI95(xs, { nBoot: 2000, seed: 42 });
    const b = bootstrapMeanCI95(xs, { nBoot: 2000, seed: 42 });
    assert.deepEqual(a, b);
    assert.ok(a.lo < a.mean && a.mean < a.hi);
    assert.ok(a.bcaLo <= a.mean && a.mean <= a.bcaHi);
    const flat = bootstrapMeanCI95([5, 5, 5, 5]);
    assert.equal(flat.lo, 5);
    assert.equal(flat.bcaHi, 5);
  });
});

describe('paired hypothesis tests and multiple comparisons', () => {
  it('exactPairedPermutationTest matches exact 2/2^K and 1.0 analytical values', () => {
    const a = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10];
    const b = [0, 0, 0, 0, 0, 0, 0, 0, 0, 0];
    const r = exactPairedPermutationTest(a, b);
    assert.equal(r.exact, true);
    assert.equal(r.nPerm, 1024);
    assert.ok(Math.abs(r.pValue - 2 / 1024) < 1e-12);

    const sym = exactPairedPermutationTest([1, -1, 2, -2], [0, 0, 0, 0]);
    assert.equal(sym.pValue, 1);
  });

  it('wilcoxonSignedRankTest matches exact 2/2^m and handles zeros and ties', () => {
    const r = wilcoxonSignedRankTest([1, 2, 3, 4, 5, 6], [0, 0, 0, 0, 0, 0]);
    assert.equal(r.exact, true);
    assert.equal(r.nNonZero, 6);
    assert.equal(r.wPlus, 21);
    assert.equal(r.wMinus, 0);
    assert.ok(Math.abs(r.pValue - 2 / 64) < 1e-12);

    const withZeros = wilcoxonSignedRankTest([0.5, 0.5, 0.6], [0.5, 0.5, 0.5]);
    assert.equal(withZeros.nNonZero, 1);
    assert.equal(withZeros.pValue, 1);
  });

  it('mcnemarExactTest matches exact two-sided binomial probability', () => {
    // b=10, c=0 -> 2 * (1/2)^10 = 2/1024
    const r = mcnemarExactTest(10, 0);
    assert.ok(Math.abs(r.pValue - 2 / 1024) < 1e-12);
    // b=5, c=5 -> p = 1.0
    assert.equal(mcnemarExactTest(5, 5).pValue, 1);
    // b=0, c=0 -> p = 1.0
    assert.equal(mcnemarExactTest(0, 0).pValue, 1);
  });

  it('pairedEffectSize and holmBonferroni match analytical formulas', () => {
    const eff = pairedEffectSize([2, 4, 6, 8], [1, 2, 3, 4]); // diffs = [1,2,3,4], mean=2.5, sd=sqrt(5/3)
    assert.ok(Math.abs(eff.meanDiff - 2.5) < 1e-12);
    assert.ok(Math.abs(eff.cohenDz - 2.5 / Math.sqrt(5 / 3)) < 1e-12);
    assert.ok(eff.hedgesGz < eff.cohenDz && eff.hedgesGz > 0);

    const hb = holmBonferroni([0.01, 0.04, 0.03]);
    assert.ok(Math.abs(hb[0] - 0.03) < 1e-12);
    assert.ok(Math.abs(hb[2] - 0.06) < 1e-12);
    assert.ok(Math.abs(hb[1] - 0.06) < 1e-12);
  });
});
