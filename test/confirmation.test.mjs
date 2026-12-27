import assert from 'node:assert/strict';
import { test } from 'node:test';
import { exact95, report, arms, seeds } from '../tools/confirmation_stats.mjs';

test('exact two-sided binomial limits including extremes', () => {
  assert.equal(exact95(0,10)[0],0);
  assert.equal(exact95(10,10)[1],1);
  assert.ok(Math.abs(exact95(10,10)[0] - 0.025**0.1) < 1e-12);
  const [lo, hi] = exact95(8,10);
  assert.ok(Math.abs(lo-0.4439045377)<1e-9 && Math.abs(hi-0.9747892737)<1e-9);
});

test('all paired cells required, threshold inclusive, median tie broken by seed', () => {
  const results = {analytic:'1'.repeat(500)};
  for (const a of arms) for (const s of seeds) {
    const k = a === 'cns' ? 390 : 400;
    results[`C-${s}-${a}`] = '1'.repeat(k).padEnd(500,'0');
  }
  const r = report(results,['C']);
  assert.equal(r.demoSeed,45);
  assert.equal(r.scores.C['mlp-matched'].qualified,10);
  assert.equal(r.wiring.signFlipMakes.pValue,2/1024);
  assert.equal(r.wiring.pairedPoints.mean,-2);
  delete results['C-45-cns'];
  assert.throws(()=>report(results,['C']));
});
