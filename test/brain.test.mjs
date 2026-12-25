import { describe, it } from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { dirname, join } from 'node:path';
import { fileURLToPath } from 'node:url';

import * as C from '../src/config.js';
import { makeEnv, makeRng, reset, observe, runEpisode } from '../src/sim.js';
import { compileBrain, attachTap, initParams as cnsInitParams, forward as cnsForward, cloneParams as cnsClone } from '../src/brain.js';
import * as mlp from '../src/policy.js';
import { makeBrain } from '../src/factory.js';
import { makeCEM, trainIteration, bestParams } from '../src/cem.js';

const ROOT = join(dirname(fileURLToPath(import.meta.url)), '..');
const rawBrain = JSON.parse(readFileSync(join(ROOT, 'brain.json'), 'utf8'));

describe('brain.json artifact', () => {
  it('contains MaleCNS v1.0 citation and CC-BY 4.0 license metadata', () => {
    assert.ok(rawBrain.meta && typeof rawBrain.meta === 'object');
    assert.match(String(rawBrain.meta.license), /CC-BY\s*4\.0/i);
    assert.match(String(rawBrain.meta.source), /MaleCNS\s*v1\.0/i);
  });

  it('has consistent matrix shapes and non-empty required motor domains', () => {
    const k1 = rawBrain.m1.length;
    const k2 = rawBrain.m2.length;
    const nMod = rawBrain.channels.length;
    const nDom = rawBrain.motorDomains.length;

    assert.ok(k1 > 0 && k2 > 0 && nMod > 0 && nDom > 0);
    assert.deepEqual(rawBrain.W_sens_m1.shape, [k1, nMod]);
    assert.equal(rawBrain.W_sens_m1.data.length, k1 * nMod);
    assert.deepEqual(rawBrain.W_m1_m2.shape, [k1, k2]);
    assert.equal(rawBrain.W_m1_m2.data.length, k1 * k2);
    assert.deepEqual(rawBrain.W_m2_motor.shape, [k2, nDom]);
    assert.equal(rawBrain.W_m2_motor.data.length, k2 * nDom);

    for (const dom of ['wm', 'fl', 'hl', 'ml']) {
      const col = rawBrain.motorDomains.indexOf(dom);
      assert.ok(col >= 0, `expected motor domain '${dom}' in brain.json`);
      let count = 0;
      for (let j = 0; j < k2; j++) {
        if (rawBrain.W_m2_motor.data[j * nDom + col] > 0) count++;
      }
      assert.ok(count > 0, `motor domain '${dom}' has no positive m2->motor weights`);
    }
  });
});

describe('compileBrain', () => {
  const brain = compileBrain(rawBrain);

  it('compiles with zero warnings and valid structural invariants', () => {
    assert.deepEqual(brain.warnings, []);
    assert.ok(brain.nParams > 0);
    assert.ok(brain.prune.liveEdges > 0 && brain.prune.liveEdges <= brain.prune.denseEdges);
    assert.ok(brain.prune.keptFraction > 0 && brain.prune.keptFraction <= 1);
  });

  it('produces valid sign1 and sign2 arrays in {-1, +1}', () => {
    assert.equal(brain.sign1.length, brain.k1);
    assert.equal(brain.sign2.length, brain.k2);
    for (const s of brain.sign1) assert.ok(s === -1 || s === 1, `invalid sign1: ${s}`);
    for (const s of brain.sign2) assert.ok(s === -1 || s === 1, `invalid sign2: ${s}`);
  });

  it('assigns valid driver indices in [0, k2) and disjoint wm sets for pitch/yaw/thrust', () => {
    assert.equal(brain.acts.length, C.ACT);
    for (const act of brain.acts) {
      assert.ok(act.js.length > 0, `actuator ${act.name} has no drivers`);
      for (const j of act.js) {
        assert.ok(Number.isInteger(j) && j >= 0 && j < brain.k2,
          `driver index ${j} out of [0, ${brain.k2}) for ${act.name}`);
      }
    }

    const byName = Object.fromEntries(brain.acts.map((a) => [a.name, new Set(a.js)]));
    const wmActs = ['pitch', 'yaw', 'thrust'];
    for (let i = 0; i < wmActs.length; i++) {
      for (let j = i + 1; j < wmActs.length; j++) {
        const a = byName[wmActs[i]];
        const b = byName[wmActs[j]];
        for (const idx of a) {
          assert.equal(b.has(idx), false,
            `wm driver ${idx} shared between ${wmActs[i]} and ${wmActs[j]}`);
        }
      }
    }
  });
});

describe('forward pass and attachTap', () => {
  it('cns forward produces bounded, finite, deterministic outputs', () => {
    const brain = compileBrain(rawBrain);
    const params = cnsInitParams(brain, makeRng(101));
    assert.equal(params.length, brain.nParams);
    for (const v of params) assert.ok(Number.isFinite(v));

    const env = makeEnv(makeRng(7));
    reset(env);
    const obsCases = [
      Float64Array.from(observe(env)),
      new Float64Array(C.OBS),
      Float64Array.from({ length: C.OBS }, (_, i) => (i % 2 === 0 ? 50 : -50)),
    ];

    const outA = new Float64Array(C.ACT);
    const outB = new Float64Array(C.ACT);
    for (const obs of obsCases) {
      cnsForward(brain, params, obs, outA);
      cnsForward(brain, params, obs, outB);
      assert.deepEqual(outA, outB);

      for (let k = 0; k < C.ACT; k++) assert.ok(Number.isFinite(outA[k]));
      assert.ok(outA[0] >= -1 && outA[0] <= 1, `pitch out of [-1, 1]: ${outA[0]}`);
      assert.ok(outA[1] >= -1 && outA[1] <= 1, `yaw out of [-1, 1]: ${outA[1]}`);
      assert.ok(outA[2] >= 0 && outA[2] <= 1, `thrust out of [0, 1]: ${outA[2]}`);
      assert.ok(outA[3] >= -1 && outA[3] <= 1, `grab out of [-1, 1]: ${outA[3]}`);
      assert.ok(outA[4] >= 0 && outA[4] <= 1, `push out of [0, 1]: ${outA[4]}`);
    }

    const cloned = cnsClone(params);
    assert.deepEqual(cloned, params);
    cloned[0] += 1;
    assert.notEqual(cloned[0], params[0]);
  });

  it('mlp forward produces bounded, finite, deterministic outputs', () => {
    const params = mlp.initParams(makeRng(202));
    assert.equal(params.length, C.PARAMS);
    const obs = Float64Array.from({ length: C.OBS }, (_, i) => Math.sin(i + 1));

    const outA = new Float64Array(C.ACT);
    const outB = new Float64Array(C.ACT);
    mlp.forward(params, obs, outA);
    mlp.forward(params, obs, outB);
    assert.deepEqual(outA, outB);
    for (let k = 0; k < C.ACT; k++) {
      assert.ok(Number.isFinite(outA[k]) && outA[k] >= -1 && outA[k] <= 1);
    }

    const cloned = mlp.cloneParams(params);
    assert.deepEqual(cloned, params);
    cloned[0] += 1;
    assert.notEqual(cloned[0], params[0]);
  });

  it('attachTap populates tap.x, tap.h1, tap.h2 with expected shapes and finite values', () => {
    const brain = compileBrain(rawBrain);
    const tap = attachTap(brain);
    assert.equal(brain.tap, tap);
    assert.equal(tap.x.length, C.OBS);
    assert.equal(tap.h1.length, brain.k1);
    assert.equal(tap.h2.length, brain.k2);

    const params = cnsInitParams(brain, makeRng(303));
    const env = makeEnv(makeRng(12));
    reset(env);
    cnsForward(brain, params, observe(env), new Float64Array(C.ACT));

    let anyNonZeroX = false, anyNonZeroH1 = false, anyNonZeroH2 = false;
    for (const v of tap.x) { assert.ok(Number.isFinite(v) && v >= -1 && v <= 1); if (v !== 0) anyNonZeroX = true; }
    for (const v of tap.h1) { assert.ok(Number.isFinite(v) && v >= -1 && v <= 1); if (v !== 0) anyNonZeroH1 = true; }
    for (const v of tap.h2) { assert.ok(Number.isFinite(v) && v >= -1 && v <= 1); if (v !== 0) anyNonZeroH2 = true; }

    assert.ok(anyNonZeroX && anyNonZeroH1 && anyNonZeroH2, 'expected non-trivial tap activations');
  });
});

describe('makeBrain factory', () => {
  it('constructs valid mlp and cns controllers and rejects invalid inputs', () => {
    const m = makeBrain('mlp');
    assert.equal(m.kind, 'mlp');
    assert.equal(m.nParams, C.PARAMS);
    assert.deepEqual(m.warnings, []);
    assert.equal(m.initParams(makeRng(1)).length, m.nParams);
    assert.ok(typeof m.summary() === 'string' && m.summary().length > 0);

    const c = makeBrain('cns', rawBrain);
    assert.equal(c.kind, 'cns');
    assert.ok(c.nParams > 0);
    assert.deepEqual(c.warnings, []);
    assert.equal(c.initParams(makeRng(1)).length, c.nParams);
    assert.equal(typeof c.attachTap, 'function');
    assert.ok(typeof c.summary() === 'string' && c.summary().length > 0);

    assert.throws(() => makeBrain('cns'), /brain\.json/i);
    assert.throws(() => makeBrain('unknown-kind'), /unknown brain kind/i);
  });
});

describe('makeCEM and trainIteration', () => {
  it('advances iter, decays sigma, and returns finite bestParams', () => {
    for (const kind of ['mlp', 'cns']) {
      const brain = makeBrain(kind, kind === 'cns' ? rawBrain : null);
      const cem = makeCEM(makeRng(55), brain, { pop: 6, sigma0: 0.4, sigmaMin: 0.05, sigmaHalfLife: 10 });
      const env = makeEnv(makeRng(0));
      const epRng = makeRng(77);

      const evaluate = (params) => {
        const r = runEpisode(env, brain.bindParams(params), epRng);
        return { reward: r.reward, scored: r.scored };
      };

      let prevSigma = cem.sigma;
      for (let i = 1; i <= 3; i++) {
        trainIteration(cem, evaluate);
        assert.equal(cem.iter, i);
        assert.ok(cem.sigma < prevSigma, `expected sigma to decay on iter ${i}`);
        assert.ok(cem.sigma >= cem.sigmaMin);
        prevSigma = cem.sigma;
      }

      assert.equal(cem.history.length, 3);
      const best = bestParams(cem);
      assert.equal(best.length, brain.nParams);
      for (const v of best) assert.ok(Number.isFinite(v));
    }
  });
});

describe('shipped weights-mlp-control.json', () => {
  it('loads with 773 params and scores > 25% on a deterministic 20-episode check', () => {
    const data = JSON.parse(readFileSync(join(ROOT, 'weights-mlp-control.json'), 'utf8'));
    assert.equal(data.kind, 'mlp');
    assert.equal(data.nParams, 773);
    assert.equal(data.params.length, 773);

    const brain = makeBrain('mlp');
    const fn = brain.bindParams(Float64Array.from(data.params));
    const env = makeEnv(makeRng(999));
    const rng = makeRng(4242);

    let scored = 0;
    const episodes = 20;
    for (let e = 0; e < episodes; e++) {
      if (runEpisode(env, fn, rng).scored) scored++;
    }
    const rate = scored / episodes;
    assert.ok(rate > 0.25, `expected shipped MLP to score > 25%, got ${(rate * 100).toFixed(1)}% (${scored}/${episodes})`);
  });
});
