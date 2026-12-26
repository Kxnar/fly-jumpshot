import { describe, it } from 'node:test';
import assert from 'node:assert/strict';

import { compileBrain } from '../src/brain.js';
import { loadBrainJSON } from '../tools/brainfile.mjs';
import {
  mulberry32, shuffleBipartiteMatrix, shuffleBrainRaw, verifyShuffleInvariants,
} from '../src/shuffle.js';

const raw = loadBrainJSON();

describe('shuffleBipartiteMatrix primitive', () => {
  it('preserves row/col degrees, strengths, and weight multiset', () => {
    const rows = 6, cols = 8;
    const data = new Float64Array(rows * cols);
    const rng = mulberry32(42);
    for (let i = 0; i < rows; i++) {
      for (let j = 0; j < cols; j++) {
        if ((i + j) % 2 === 0 || (i * 3 + j) % 5 === 0) data[i * cols + j] = 0.1 + rng();
      }
    }
    const orig = Float64Array.from(data);
    const res = shuffleBipartiteMatrix(data, rows, cols, mulberry32(99), { swapFactor: 30 });
    const out = res.matrix;
    assert.ok(res.stats.swapsAccepted > 0);
    assert.ok(res.stats.edgeOverlapFrac < 1);
    for (let i = 0; i < rows; i++) {
      let d0 = 0, d1 = 0, s0 = 0, s1 = 0;
      for (let j = 0; j < cols; j++) {
        const a = orig[i * cols + j], b = out[i * cols + j];
        if (a > 0) { d0++; s0 += a; }
        if (b > 0) { d1++; s1 += b; }
      }
      assert.equal(d0, d1);
      assert.ok(Math.abs(s0 - s1) < 1e-10);
    }
    for (let j = 0; j < cols; j++) {
      let c0 = 0, c1 = 0;
      for (let i = 0; i < rows; i++) {
        if (orig[i * cols + j] > 0) c0++;
        if (out[i * cols + j] > 0) c1++;
      }
      assert.equal(c0, c1);
    }
  });
});

describe('shuffleBrainRaw on shipped brain.json', () => {
  it('preserves all exact invariants and compiled controller structure in full mode', () => {
    const shuf = shuffleBrainRaw(raw, 1001, { mode: 'full' });
    const ver = verifyShuffleInvariants(raw, shuf, { mode: 'full', compile: compileBrain });
    assert.equal(ver.ok, true, ver.checks.filter((c) => !c.ok).map((c) => `${c.name}: ${c.detail}`).join('; '));
    assert.equal(ver.metrics.maxSignDiff, 0);
    assert.equal(ver.metrics.nParams.orig, ver.metrics.nParams.shuffled);
    assert.ok(ver.metrics.matrices.W_m1_m2.edgeOverlapFrac < 0.5);
  });

  it('leaves W_sens_m1 and W_m2_motor untouched in internal-only mode', () => {
    const shuf = shuffleBrainRaw(raw, 1001, { mode: 'internal-only' });
    const ver = verifyShuffleInvariants(raw, shuf, { mode: 'internal-only', compile: compileBrain });
    assert.equal(ver.ok, true, ver.checks.filter((c) => !c.ok).map((c) => `${c.name}: ${c.detail}`).join('; '));
    assert.equal(ver.metrics.matrices.W_sens_m1.edgeOverlapFrac, 1);
    assert.equal(ver.metrics.matrices.W_m2_motor.edgeOverlapFrac, 1);
    assert.ok(ver.metrics.matrices.W_m1_m2.edgeOverlapFrac < 0.5);
  });

  it('is deterministic for identical seeds and diverges across distinct seeds', () => {
    const a = shuffleBrainRaw(raw, 2026, { mode: 'full' });
    const b = shuffleBrainRaw(raw, 2026, { mode: 'full' });
    const c = shuffleBrainRaw(raw, 2027, { mode: 'full' });
    assert.deepEqual(a.W_m1_m2.data, b.W_m1_m2.data);
    assert.notDeepEqual(a.W_m1_m2.data, c.W_m1_m2.data);
  });

  it('detects corrupted polarity or tampered edges in verifyShuffleInvariants', () => {
    const shuf = shuffleBrainRaw(raw, 1001, { mode: 'full' });
    shuf.m1[0] = { ...shuf.m1[0], sign: -shuf.m1[0].sign };
    const ver = verifyShuffleInvariants(raw, shuf, { mode: 'full' });
    assert.equal(ver.ok, false);
  });
});
