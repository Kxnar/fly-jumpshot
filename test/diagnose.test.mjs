import { describe, it } from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';

import * as C from '../src/config.js';
import { makeBrain } from '../src/factory.js';
import { loadBrainJSON } from '../tools/brainfile.mjs';
import {
  INPUT_GROUPS, LOCKED_SEED, bindLesioned, verifyLesionFidelity,
  evaluatePolicyDetailed, compareLesion, runLesionStudy, formatMarkdownComparison,
} from '../tools/diagnose_policy.mjs';

const raw = loadBrainJSON();
const wCns = JSON.parse(readFileSync(new URL('../weights.json', import.meta.url), 'utf8'));

describe('diagnose_policy lesion primitives', () => {
  it('INPUT_GROUPS partitions all 26 observations without duplicates or gaps', () => {
    const seen = new Set();
    for (const g of INPUT_GROUPS) {
      for (const idx of g.indices) {
        assert.ok(idx >= 0 && idx < C.OBS);
        assert.equal(seen.has(idx), false, `duplicate obs index ${idx}`);
        seen.add(idx);
      }
    }
    assert.equal(seen.size, C.OBS);
  });

  it('unlesioned bindLesioned matches src/brain.js bindParams to < 1e-12', () => {
    const ctrl = makeBrain('cns', raw);
    const diff = verifyLesionFidelity(ctrl, Float64Array.from(wCns.params));
    assert.ok(diff < 1e-12, `expected < 1e-12 got ${diff}`);
  });

  it('silencing all m1 neurons zeroes hidden drive and collapses scoring', () => {
    const ctrl = makeBrain('cns', raw);
    const params = Float64Array.from(wCns.params);
    const base = evaluatePolicyDetailed(bindLesioned(ctrl.brain, params), { seed: 77777, episodes: 20 });
    const dead = evaluatePolicyDetailed(
      bindLesioned(ctrl.brain, params, { silenceM1: new Uint8Array(ctrl.brain.k1).fill(1) }),
      { seed: 77777, episodes: 20 },
    );
    assert.ok(base.makes >= 15, `expected trained connectome to score on smoke check, got ${base.makes}/20`);
    assert.equal(dead.makes, 0);
    const cmp = compareLesion(base, dead);
    assert.equal(cmp.deltaMakes, -base.makes);
    assert.ok(cmp.mcnemar.pValue < 1e-3);
  });

  it('refuses locked evaluation seeds 900001 and 731946217 unless allowLocked is true', () => {
    const ctrl = makeBrain('cns', raw);
    const fn = bindLesioned(ctrl.brain, Float64Array.from(wCns.params));
    assert.throws(() => evaluatePolicyDetailed(fn, { seed: LOCKED_SEED, episodes: 5 }), /locked/i);
    assert.throws(() => evaluatePolicyDetailed(fn, { seed: 731946217, episodes: 5 }), /locked/i);
  });

  it('runLesionStudy works under --rule hoop on weights-hoop-pilot.json', () => {
    const rep = runLesionStudy(new URL('../weights-hoop-pilot.json', import.meta.url).pathname, {
      rule: 'hoop', seed: 4242, episodes: 10, randomDraws: 1, m2TopK: 2, allM1: false,
    });
    assert.equal(rep.rule, 'hoop');
    assert.equal(rep.episodes, 10);
    assert.ok(rep.baseline.makes >= 5, `expected hoop pilot to score on validation smoke check, got ${rep.baseline.makes}/10`);
    assert.equal(rep.baseline.cleanMakes, rep.baseline.makes);
    const md = formatMarkdownComparison(rep, null);
    assert.ok(md.includes('hoop rule'));
    assert.ok(md.includes('visual_projection'));
  });

  it('runLesionStudy quick smoke run produces valid structured report and markdown', () => {
    const rep = runLesionStudy(new URL('../weights.json', import.meta.url).pathname, {
      seed: 77777, episodes: 10, randomDraws: 1, m2TopK: 3, allM1: false,
    });
    assert.equal(rep.episodes, 10);
    assert.equal(rep.inputGroups.length, INPUT_GROUPS.length + 6);
    assert.ok(rep.m1Superclasses.length >= 3);
    assert.ok(rep.baseline.cleanMakes <= rep.baseline.makes);
    assert.ok(rep.baseline.meanReleaseDist > 0);
    const md = formatMarkdownComparison(rep, null);
    assert.ok(md.includes('Causal Lesion Study'));
    assert.ok(md.includes('Input-Group Silencing'));
  });

  it('cns-shuffled lesion study uses post-shuffle W_sens_m1 visual weights', () => {
    const shufRep = runLesionStudy(new URL('../weights-shuffled.json', import.meta.url).pathname, {
      seed: 77777, episodes: 5, randomDraws: 0, m2TopK: 2, allM1: false,
    });
    const visCol = raw.channels.indexOf('visual');
    const nMod = raw.channels.length;
    const differsFromRaw = shufRep.m1SingleTop20.some((row) =>
      Math.abs(row.visualWeight - raw.W_sens_m1.data[row.index * nMod + visCol]) > 1e-9);
    assert.equal(differsFromRaw, true, 'shuffled visualWeight should reflect shuffled W_sens_m1, not raw');
  });
});
