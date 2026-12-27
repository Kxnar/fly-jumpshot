import { describe, it } from 'node:test';
import assert from 'node:assert/strict';
import { execFileSync, spawnSync } from 'node:child_process';
import { mkdtempSync, readFileSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';

import * as C from '../src/config.js';
import { compileBrain, bindParams, learner } from '../src/brain.js';
import { makeBrain } from '../src/factory.js';
import { makeRng } from '../src/sim.js';
import { loadBrainJSON } from '../tools/brainfile.mjs';
import { assertDisjoint } from '../tools/evalkit.mjs';
import { simulateSeed } from '../tools/capture_demo.mjs';
import { makeAnalyticPolicy, evaluateController } from '../tools/analytic_baseline.mjs';

const REPO = new URL('..', import.meta.url).pathname;
const raw = loadBrainJSON();
const wCns = JSON.parse(readFileSync(join(REPO, 'weights.json'), 'utf8'));

describe('Review Section 7 regression tests (Bugs 1-8)', () => {
  it('Bug 1a: assertDisjoint rejects identical or overlapping validation/eval banks', () => {
    const trainBase = (Math.imul(1, 0x9e3779b1) ^ 0x5bd1e995) >>> 0;
    assert.throws(
      () => assertDisjoint([trainBase, 100], [[4242, 100], [4242, 100]]),
      /overlap/i,
      'must reject identical validation and eval seeds',
    );
    // Shifted overlap: eval starts at episode 50 of validation stream
    const shifted = (4242 + Math.imul(50 * 6, 0x6d2b79f5)) >>> 0;
    assert.throws(
      () => assertDisjoint([trainBase, 100], [[4242, 100], [shifted, 50]]),
      /overlap/i,
      'must reject shifted overlapping validation and eval banks',
    );
  });

  it('Bug 1b: eval_weights refuses locked evaluation seeds 900001 and 731946217 without --allow-locked', () => {
    for (const locked of ['900001', '731946217']) {
      const res = spawnSync(
        process.execPath,
        [join(REPO, 'tools/eval_weights.mjs'), join(REPO, 'weights.json'), '--eval', '5', '--eval-seed', locked],
        { encoding: 'utf8' },
      );
      assert.notEqual(res.status, 0, `eval_weights should exit non-zero on locked seed ${locked}`);
      assert.match(res.stderr + res.stdout, new RegExp(`${locked}|locked`, 'i'));
    }
  });

  it('Bug 2: exp_scoring rejects unknown wrapper options and exits non-zero when a child fails', () => {
    const dir = mkdtempSync(join(tmpdir(), 'fly-exp-bug2-'));
    try {
      // Unknown option before -- must fail rather than be silently ignored
      const badOpt = spawnSync(
        process.execPath,
        [join(REPO, 'tools/exp_scoring.mjs'), '--dir', dir, '--iters', '5', '--summary'],
        { encoding: 'utf8' },
      );
      assert.notEqual(badOpt.status, 0, 'unknown option before -- must fail');

      // Invalid optimizer passed to child must exit non-zero
      const badChild = spawnSync(
        process.execPath,
        [join(REPO, 'tools/exp_scoring.mjs'), '--dir', dir, '--jobs', '1', '--seeds', '1', '--arms', 'cns', '--', '--opt', 'invalid'],
        { encoding: 'utf8' },
      );
      assert.notEqual(badChild.status, 0, 'failed child run must cause non-zero exit code');
    } finally {
      rmSync(dir, { recursive: true, force: true });
    }
  });

  it('Bug 3: browser provenance clears old checkpoint scores on worker progress and describes trained readouts accurately', async () => {
    const appSrc = readFileSync(join(REPO, 'web/app.js'), 'utf8');
    assert.equal(
      appSrc.includes('only gains and biases are trained'),
      false,
      'web/app.js must not falsely claim only gains and biases are trained',
    );
    // Verify dedicated provenance helper prevents stale score attribution
    const mod = await import('../web/provenance.js');
    const oldTrained = {
      kind: 'cns', successRate: 0.986, pickupRate: 0.986, shotsPerEpisode: 0.99,
      iters: 400, seed: 1, heldOut: { seed: 888888, scored: 0.986 },
    };
    const fakeBrain = { kind: 'cns', name: 'MaleCNS', summary: () => 'sum', nParams: 4, brain: { k1: 2, k2: 2 } };
    // Live worker weights without apply must NOT inherit oldTrained metrics or seed 1
    const exported = mod.buildWeightsPayload({
      kind: 'cns',
      brain: fakeBrain,
      params: [1, 2, 3, 4],
      trained: null,
      liveProvenance: { source: 'in-browser-cem', opt: 'cem', seed: 7, iters: 15, eliteSuccessRate: 0.25 },
    });
    assert.equal('successRate' in exported, false);
    assert.equal('pickupRate' in exported, false);
    assert.equal('shotsPerEpisode' in exported, false);
    assert.equal(exported.seed, 7);
    assert.equal(exported.iters, 15);
    assert.equal(exported.eliteSuccessRate, 0.25);
    assert.equal('heldOut' in exported, false);

    // Passing stale oldTrained alongside a new worker apply must still leave unevaluated metrics absent
    const applied = mod.buildWorkerAppliedPayload({
      kind: 'cns',
      brain: fakeBrain,
      params: [1, 2, 3, 4],
      workerResult: { kind: 'cns', params: [1, 2, 3, 4], iter: 20, eliteSucc: 0.3, seed: 7 },
      previousTrained: oldTrained,
    });
    assert.equal('successRate' in applied, false);
    assert.equal(applied.seed, 7);
    assert.equal(applied.iters, 20);
    assert.equal(applied.eliteSuccessRate, 0.3);
    assert.equal('heldOut' in applied, false);
  });

  it('Bug 4: release distance is measured immediately before step(), not after movement', () => {
    const brain = makeBrain('cns', raw);
    const shot = simulateSeed(brain, Float64Array.from(wCns.params), 1025);
    assert.equal(shot.scored, true);
    // Reviewer verified seed 1025 fly-to-rim pre-release distance = 5.298 m (post-step was 5.073 m)
    assert.ok(
      Math.abs(shot.releaseDist - 5.298) < 0.01,
      `seed 1025 releaseDist should be ~5.298 m (pre-step), got ${shot.releaseDist.toFixed(4)} m`,
    );

    const an = evaluateController(makeAnalyticPolicy(), { seed: 77777, episodes: 20 });
    // Pre-step analytic release distance on seed 77777 is ~5.98 m (post-step was ~5.78 m)
    assert.ok(
      an.meanReleaseDist > 5.90,
      `analytic meanReleaseDist should be > 5.90 m (pre-step), got ${an.meanReleaseDist.toFixed(4)} m`,
    );
  });

  it('Bug 5: tools/audit_brain.py build_ws defaults to tuned encoder matching JS compileBrain (rank 26, not 8)', () => {
    const py = spawnSync(
      'python3',
      ['-B', '-c', `
import json, inspect, tools.audit_brain as a
sig = inspect.signature(a.build_ws)
assert 'encoder' in sig.parameters, f'build_ws missing encoder param: {sig}'
assert sig.parameters['encoder'].default == 'tuned', f'default encoder should be tuned, got {sig.parameters["encoder"].default}'
raw = json.load(open('brain.json'))
Wsm = a.reshape_2d(raw['W_sens_m1'])
Ws_tuned = a.build_ws(Wsm, raw['channels'], encoder='tuned')
Ws_shared = a.build_ws(Wsm, raw['channels'], encoder='shared')
# Convert to plain lists so this check works with or without numpy
to_flat = lambda M: [float(x) for row in (M.tolist() if hasattr(M, 'tolist') else M) for x in row]
print(json.dumps({'tuned': to_flat(Ws_tuned), 'shared': to_flat(Ws_shared)}))
`],
      { cwd: REPO, encoding: 'utf8' },
    );
    assert.equal(py.status, 0, `audit_brain.py check failed: ${py.stderr}`);
    const out = JSON.parse(py.stdout);
    const jsTuned = compileBrain(raw, { encoder: 'tuned' });
    const jsShared = compileBrain(raw, { encoder: 'shared' });
    assert.equal(out.tuned.length, jsTuned.Ws.length);
    let maxDiffTuned = 0, maxDiffShared = 0;
    for (let i = 0; i < jsTuned.Ws.length; i++) {
      maxDiffTuned = Math.max(maxDiffTuned, Math.abs(out.tuned[i] - jsTuned.Ws[i]));
      maxDiffShared = Math.max(maxDiffShared, Math.abs(out.shared[i] - jsShared.Ws[i]));
    }
    assert.ok(maxDiffTuned < 1e-5, `Python tuned Ws differs from JS by ${maxDiffTuned}`);
    assert.ok(maxDiffShared < 1e-5, `Python shared Ws differs from JS by ${maxDiffShared}`);
  });

  it('Bug 6: mlp-matched can be instantiated and selected via web/capture without throwing', () => {
    const wMm = JSON.parse(readFileSync(join(REPO, 'weights-mlp-matched-lr001.json'), 'utf8'));
    // Must succeed when hid metadata is supplied even if raw brain JSON is null
    const bFromMeta = makeBrain('mlp-matched', null, { hid: wMm.hid });
    assert.equal(bFromMeta.nParams, wMm.params.length);

    // web/app.js and tools/capture_demo.mjs must supply brain.json for mlp-matched
    const appSrc = readFileSync(join(REPO, 'web/app.js'), 'utf8');
    assert.match(appSrc, /'mlp-matched'\s*:\s*\{[^}]*needsBrain:\s*true/);
    const capSrc = readFileSync(join(REPO, 'tools/capture_demo.mjs'), 'utf8');
    assert.match(capSrc, /'mlp-matched'/);
  });

  it('Bug 7: --drop-m2 silences the cell activation and gradient, not just incoming edges', () => {
    const base = compileBrain(raw);
    const j = base.acts[0].js[0];
    const droppedType = raw.m2[j].type;
    const dropped = compileBrain(raw, { dropM2: [droppedType] });
    const params = Float64Array.from(wCns.params);

    const fn = bindParams(dropped, params);
    fn(new Float64Array(C.OBS), new Float64Array(C.ACT));
    assert.equal(dropped._h2[j], 0, `dropped m2 cell ${droppedType} must have zero activation, got ${dropped._h2[j]}`);

    // Gradient w.r.t. dropped cell's bias and gain must be exactly 0
    const lrn = learner(dropped);
    lrn.setParams(params);
    const obs = Float64Array.from({ length: C.OBS }, (_, i) => Math.sin(i + 1) * 0.5);
    lrn.forward(obs);
    lrn.backward(Float64Array.from([1, -0.5, 0.7, -0.3, 0.9]));
    const g = new Float64Array(dropped.nParams);
    lrn.grad(params, g);
    assert.equal(g[dropped.oM2b + j], 0, 'dropped m2 bias gradient must be 0');
    assert.equal(g[dropped.oM2g + j], 0, 'dropped m2 gain gradient must be 0');
  });

  it('Bug 8: eval_weights divides integer counts once (no 1/N floating-point drift)', () => {
    const dir = mkdtempSync(join(tmpdir(), 'fly-eval-bug8-'));
    try {
      const outPath = join(dir, 'eval.json');
      execFileSync(
        process.execPath,
        [join(REPO, 'tools/eval_weights.mjs'), join(REPO, 'weights.json'),
          '--eval', '200', '--eval-seed', '77777', '--save', outPath],
        { encoding: 'utf8' },
      );
      const saved = JSON.parse(readFileSync(outPath, 'utf8'));
      // 197/200 must equal exact 0.985, not 0.9850000000000008
      const exact = Math.round(saved.heldOut.scored * 200) / 200;
      assert.equal(saved.heldOut.scored, exact, `expected exact ${exact}, got ${saved.heldOut.scored}`);
      assert.equal(Number.isInteger(saved.heldOut.makes), true, 'saved heldOut must record integer makes');
    } finally {
      rmSync(dir, { recursive: true, force: true });
    }
  });
});
