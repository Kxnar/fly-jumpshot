import { describe, it, before, after } from 'node:test';
import assert from 'node:assert/strict';

import {
  REPO_ROOT,
  findChromium,
  startStaticServer,
  launchHeadlessChrome,
} from '../tools/capture_demo.mjs';

const CHROMIUM = findChromium();

describe('browser E2E (headless Chromium)', () => {
  if (!CHROMIUM) {
    it('skips cleanly when headless Chromium is not installed', (t) => {
      t.skip('headless Chromium not found under ~/.cache/ms-playwright/');
    });
    return;
  }

  let srv = null;
  let browser = null;

  before(async () => {
    srv = await startStaticServer(REPO_ROOT);
    browser = await launchHeadlessChrome({ width: 960, height: 540 });
    const url = `${srv.baseUrl}/?controller=cns&rule=legacy&cam=chase&seed=1044&manual=1`;
    await browser.cdp.send('Page.navigate', { url });
    await browser.cdp.waitForCondition('window.__fly && window.__fly.ready === true', { timeoutMs: 20000 });
  });

  after(async () => {
    if (browser) await browser.cleanup();
    if (srv) await srv.close();
  });

  it('loads with 0 console errors and 0 uncaught page errors', () => {
    assert.deepEqual(browser.consoleErrors, []);
    assert.deepEqual(browser.pageErrors, []);
  });

  it('displays ts fly ballin title and MaleCNS v1.0 CC-BY 4.0 provenance footer', async () => {
    const meta = await browser.cdp.evalValue(`({
      title: document.title,
      h1: document.querySelector('aside h1')?.textContent || '',
      footer: document.getElementById('provenanceFooter')?.innerText || '',
    })`);
    assert.match(meta.title, /ts fly ballin/);
    assert.match(meta.h1, /ts fly ballin/);
    assert.match(meta.footer, /MaleCNS v1\.0/);
    assert.match(meta.footer, /Training adjusts gains, biases and motor readout weights/);
    assert.doesNotMatch(meta.footer, /only the gains/i);
    assert.match(meta.footer, /CC-BY 4\.0/);
    assert.match(meta.footer, /Berg et al\./);
  });

  it('renders real non-background geometry on the 3D canvas (>0.3% pixels, >20 distinct colors)', async () => {
    await browser.cdp.evalValue('window.__fly.setCam("broadcast"); window.__fly.renderNow(0);');
    const stats = await browser.cdp.evalValue(`(() => {
      const c = document.getElementById('view');
      const g = c.getContext('2d');
      const w = c.width, h = c.height;
      const data = g.getImageData(0, 0, w, h).data;
      let nonBg = 0;
      const colors = new Set();
      for (let y = 0; y < h; y++) {
        const frac = y / Math.max(1, h - 1);
        const bgR = 11 + (5 - 11) * frac;
        const bgG = 18 + (8 - 18) * frac;
        const bgB = 32 + (15 - 32) * frac;
        for (let x = 0; x < w; x++) {
          const i = (y * w + x) * 4;
          const r = data[i], gr = data[i + 1], b = data[i + 2];
          const diff = Math.abs(r - bgR) + Math.abs(gr - bgG) + Math.abs(b - bgB);
          if (diff > 20) {
            nonBg++;
            colors.add((r << 16) | (gr << 8) | b);
          }
        }
      }
      return { w, h, total: w * h, nonBg, ratio: nonBg / (w * h), distinctColors: colors.size };
    })()`);

    assert.ok(stats.w > 100 && stats.h > 100, `unexpected canvas dimensions ${stats.w}x${stats.h}`);
    assert.ok(stats.ratio > 0.003, `expected >0.3% non-background pixels, got ${(stats.ratio * 100).toFixed(3)}%`);
    assert.ok(stats.distinctColors > 20, `expected >20 distinct colors, got ${stats.distinctColors}`);
  });

  it('initializes window.__fly and switches controllers (cns -> mlp -> cns) cleanly', async () => {
    const s0 = await browser.cdp.evalValue(`({
      ready: window.__fly.ready,
      kind: window.__fly.kind,
      nParams: window.__fly.brain.nParams,
      paramsLen: window.__fly.params.length,
    })`);
    assert.equal(s0.ready, true);
    assert.equal(s0.kind, 'cns');
    assert.equal(s0.paramsLen, s0.nParams);

    await browser.cdp.evalValue(`document.getElementById('cMlp').click()`);
    const sMlp = await browser.cdp.evalValue(`({
      kind: window.__fly.kind,
      nParams: window.__fly.brain.nParams,
      paramsLen: window.__fly.params.length,
      pressed: document.getElementById('cMlp').getAttribute('aria-pressed'),
    })`);
    assert.equal(sMlp.kind, 'mlp');
    assert.equal(sMlp.nParams, 773);
    assert.equal(sMlp.paramsLen, 773);
    assert.equal(sMlp.pressed, 'true');

    await browser.cdp.evalValue(`document.getElementById('cCns').click()`);
    const sCns = await browser.cdp.evalValue(`({
      kind: window.__fly.kind,
      nParams: window.__fly.brain.nParams,
      paramsLen: window.__fly.params.length,
      pressed: document.getElementById('cCns').getAttribute('aria-pressed'),
    })`);
    assert.equal(sCns.kind, 'cns');
    assert.equal(sCns.paramsLen, sCns.nParams);
    assert.equal(sCns.pressed, 'true');

    assert.deepEqual(browser.consoleErrors, []);
    assert.deepEqual(browser.pageErrors, []);
  });

  it('supports deterministic manual=1 stepping, advances episodes, and camera cycling changes canvas output', async () => {
    await browser.cdp.evalValue(`document.getElementById('cMlp').click(); window.__fly.resetSeed(1044);`);

    // Step deterministically through an episode and confirm it scores and increments ep.
    const stepSummary = await browser.cdp.evalValue(`(() => {
      let sawScore = false;
      for (let i = 0; i < 150; i++) {
        const st = window.__fly.stepOnce();
        if (st.scored) sawScore = true;
        if (window.__fly.ep >= 1 && st.holdFrames === 0) break;
      }
      window.__fly.renderNow(1.0);
      return { ep: window.__fly.ep, scored: window.__fly.scored, sawScore };
    })()`);
    assert.ok(stepSummary.ep >= 1, `expected ep >= 1, got ${stepSummary.ep}`);
    assert.equal(stepSummary.sawScore, true, 'expected deterministic seed 1044 MLP episode to score');

    // Cycle chase -> sideline -> broadcast via #bCam button and confirm distinct canvas renders.
    await browser.cdp.evalValue(`window.__fly.setCam('chase'); window.__fly.renderNow(0.5);`);
    const hashCanvas = `(() => {
      const c = document.getElementById('view');
      const d = c.getContext('2d').getImageData(0, 0, c.width, c.height).data;
      let h = 2166136261 >>> 0;
      for (let i = 0; i < d.length; i += 16) {
        h ^= d[i] ^ (d[i + 1] << 8) ^ (d[i + 2] << 16);
        h = Math.imul(h, 16777619) >>> 0;
      }
      return { cam: document.getElementById('bCam').textContent, hash: h };
    })()`;

    const cam0 = await browser.cdp.evalValue(hashCanvas);
    assert.equal(cam0.cam, 'camera: chase');

    await browser.cdp.evalValue(`document.getElementById('bCam').click()`);
    const cam1 = await browser.cdp.evalValue(hashCanvas);
    assert.equal(cam1.cam, 'camera: sideline');

    await browser.cdp.evalValue(`document.getElementById('bCam').click()`);
    const cam2 = await browser.cdp.evalValue(hashCanvas);
    assert.equal(cam2.cam, 'camera: broadcast');

    assert.notEqual(cam0.hash, cam1.hash, 'chase and sideline cameras should produce different frames');
    assert.notEqual(cam1.hash, cam2.hash, 'sideline and broadcast cameras should produce different frames');
    assert.notEqual(cam0.hash, cam2.hash, 'chase and broadcast cameras should produce different frames');
  });

  it('runs in-browser training worker (mTrain -> bGo -> progress -> bStop -> bApply) and updates S.params', async () => {
    await browser.cdp.evalValue(`document.getElementById('cCns').click()`);
    const beforeParams = await browser.cdp.evalValue('Array.from(window.__fly.params)');

    await browser.cdp.evalValue(`document.getElementById('mTrain').click()`);
    await browser.cdp.waitForCondition('window.__fly.workerReady === true', { timeoutMs: 15000 });

    await browser.cdp.evalValue(`(() => {
      const sl = document.getElementById('trIters');
      sl.value = '100';
      document.getElementById('bGo').click();
    })()`);

    await browser.cdp.waitForCondition('document.getElementById("bApply").disabled === false', { timeoutMs: 15000 });
    await browser.cdp.evalValue(`document.getElementById('bStop').click()`);
    await browser.cdp.waitForCondition('document.getElementById("bGo").disabled === false', { timeoutMs: 15000 });

    const applied = await browser.cdp.evalValue(`(() => {
      document.getElementById('bApply').click();
      const exported = window.__fly.buildWeightsJSON();
      return {
        params: Array.from(window.__fly.params),
        trainedSource: window.__fly.trained?.source || null,
        storedSource: window.__fly.weights[window.__fly.kind]?.source || null,
        rule: exported.rule, seed: exported.seed,
        evaluated: 'successRate' in exported || 'heldOut' in exported || 'validation' in exported,
        exportedLen: exported.params.length,
        expectedLen: window.__fly.brain.nParams,
      };
    })()`);

    assert.equal(applied.rule, 'legacy');
    assert.equal(applied.seed, 7);
    assert.equal(applied.evaluated, false);
    assert.equal(applied.trainedSource, 'in-browser-cem');
    assert.equal(applied.storedSource, 'in-browser-cem');
    assert.equal(applied.exportedLen, applied.expectedLen);
    assert.equal(applied.params.length, beforeParams.length);

    let maxDiff = 0;
    for (let i = 0; i < beforeParams.length; i++) {
      maxDiff = Math.max(maxDiff, Math.abs(applied.params[i] - beforeParams[i]));
    }
    assert.ok(maxDiff > 1e-6, `expected S.params to change after training + bApply, maxDiff=${maxDiff}`);

    // Switch back to watch brain cleanly.
    await browser.cdp.evalValue(`document.getElementById('mBrain').click()`);
    assert.deepEqual(browser.consoleErrors, []);
    assert.deepEqual(browser.pageErrors, []);
  });

  it('generates valid provenance reports with CC-BY 4.0 for cns and CONTROL, NOT A CONNECTOME for mlp', async () => {
    await browser.cdp.evalValue(`document.getElementById('cCns').click()`);
    const cnsRaw = await browser.cdp.evalValue('JSON.stringify(window.__fly.buildReport())');
    const cnsRep = JSON.parse(cnsRaw);
    assert.equal(cnsRep.controller.kind, 'cns');
    assert.equal(cnsRep.controller.isConnectome, true);
    assert.equal(cnsRep.provenance.dataset, 'MaleCNS v1.0');
    assert.equal(cnsRep.provenance.license, 'CC-BY 4.0');
    assert.match(cnsRaw, /CC-BY 4\.0/);

    await browser.cdp.evalValue(`document.getElementById('cMlp').click()`);
    const mlpRaw = await browser.cdp.evalValue('JSON.stringify(window.__fly.buildReport())');
    const mlpRep = JSON.parse(mlpRaw);
    assert.equal(mlpRep.controller.kind, 'mlp');
    assert.equal(mlpRep.controller.isConnectome, false);
    assert.equal(mlpRep.provenance, undefined);
    assert.match(mlpRep.controller.note, /CONTROL, NOT A CONNECTOME/);

    assert.deepEqual(browser.consoleErrors, []);
    assert.deepEqual(browser.pageErrors, []);
  });

  it('opens the median PPO MLP on the corrected rule and reproduces the demo', async () => {
    const { cdp } = browser;
    await cdp.send('Page.navigate', { url: `${srv.baseUrl}/?manual=1` });
    await cdp.waitForCondition("window.__fly?.ready && window.__fly.env.rule === 'hoop-v2'");
    const demo = await cdp.evalValue(`(() => {
      const s = window.__fly;
      let frame;
      for (let i=0; i<140; i++) {
        frame = s.stepOnce();
        if (frame.over) break;
      }
      return [s.kind, s.trained.seed, frame.k, frame.scored];
    })()`);
    assert.deepEqual(demo,['mlp-matched',41,61,true]);
  });

  it('labels the original pilot and reproduces its first validation make', async () => {
    const { cdp } = browser;
    await cdp.send('Page.navigate', { url: `${srv.baseUrl}/?rule=hoop&manual=1&seed=4242` });
    await cdp.waitForCondition("window.__fly?.ready && window.__fly.env.rule === 'hoop'");
    const result = await cdp.evalValue(`(() => {
      const s = window.__fly;
      let frame;
      for (let i = 0; i < 140; i++) {
        frame = s.stepOnce();
        if (frame.over) break;
      }
      return { frame, validation: s.trained.validation, vy: s.env.ball.v[1] };
    })()`);
    assert.match(await cdp.evalValue("document.getElementById('hudSub').innerText"), /Validation pilot/);
    assert.equal(result.validation.makes, 89);
    assert.equal(result.frame.k, 76);
    assert.ok(result.frame.scored && result.vy < 0);
    assert.ok(Math.abs(result.frame.crossing.offset - 0.0480326) < 1e-6);
  });

  it('shows the interpolated hoop score and keeps the rule on reset and export', async () => {
    const { cdp } = browser;
    await cdp.send('Page.navigate', { url: `${srv.baseUrl}/?rule=hoop&manual=1&controller=mlp-matched` });
    await cdp.waitForCondition("window.__fly?.ready && window.__fly.kind === 'mlp-matched'");
    const result = await cdp.evalValue(`(() => {
      const s = window.__fly;
      s.resetSeed(4242);
      s.env.ball.p = [0, 3.72, -12];
      s.env.ball.v = [15, -4, 0];
      s.env.shots = 1;
      const score = s.stepOnce();
      s.renderNow();
      const hold = s.stepOnce();
      return { score, hold, end: s.trail.at(-1), label: document.getElementById('hudRule').textContent,
        kind: s.kind, rule: s.buildWeightsJSON().rule, report: s.buildReport().rule };
    })()`);
    assert.equal(result.kind, 'mlp-matched');
    assert.equal(result.rule, 'hoop');
    assert.equal(result.report, 'hoop');
    assert.match(result.label, /downward.*0.53/);
    assert.ok(result.score.scored && result.score.ball[0] > 0.53);
    assert.deepEqual(result.hold.ball, result.score.ball);
    assert.deepEqual(result.end, result.score.crossing.point);
    assert.ok(result.score.crossing.offset < 0.53);
  });

  it('refuses explicitly mismatched browser weights', async () => {
    const { cdp } = browser;
    await cdp.send('Page.navigate', { url: `${srv.baseUrl}/?rule=hoop&weights=/weights.json&manual=1` });
    await cdp.waitForCondition("document.getElementById('banner')?.textContent.includes('Weights use rule')");
    assert.equal(await cdp.evalValue('window.__fly.ready'), false);
  });
});
