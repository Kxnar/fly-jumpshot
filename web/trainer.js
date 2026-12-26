// In-browser CEM trainer. Module worker so the render loop keeps its frame
// rate while this runs.
//
// It trains whichever controller the page has selected (the MaleCNS backbone
// or the placeholder MLP control) - `init` carries the kind, and everything
// below goes through that brain's initParams/bindParams, so the parameter
// space follows the selection.
//
// Nothing here touches a GPU: CEM is gradient-free. The fixed MaleCNS wiring
// (256 x 512 sparse) is the bulk of the FLOPs and is the same in every
// candidate.

import { makeEnv, makeRng, runEpisode } from '../src/sim.js';
import { makeCEM, trainIteration, bestParams } from '../src/cem.js';
import { makeBrain } from '../src/factory.js';

let brain = null;
let stopping = false;
let cem = null;
let envs = null;
let epRngs = null;

function evaluate(params, n = 1) {
  const fn = brain.bindParams(params);
  let reward = 0, scored = false;
  for (let e = 0; e < n; e++) {
    const r = runEpisode(envs[e % envs.length], fn, epRngs[e % epRngs.length]);
    reward += r.reward;
    scored = scored || r.scored;
  }
  return { reward: reward / n, scored };
}

self.onmessage = async (ev) => {
  try {
    const msg = ev.data;

    if (msg.type === 'init') {
      brain = makeBrain(msg.kind ?? 'cns', msg.json ?? null, msg.options ?? {});
      const rng = makeRng(msg.seed ?? 1);
      const pop = msg.pop ?? 32;
      envs = Array.from({ length: pop }, () => makeEnv(makeRng(0), msg.rule));
      epRngs = envs.map(() => makeRng(0));
      cem = makeCEM(rng, brain, { pop });
      self.postMessage({ type: 'ready', nParams: brain.nParams, pop, summary: brain.summary() });
      return;
    }

    if (msg.type === 'train') {
      if (!cem) { self.postMessage({ type: 'error', message: 'train before init' }); return; }
      const target = msg.iters;
      const chunk = msg.chunk ?? 10;
      stopping = false;
      const runStart = cem.iter;
      for (let done = 0; done < target && !stopping; done += chunk) {
        const n = Math.min(chunk, target - done);
        for (let i = 0; i < n; i++) trainIteration(cem, evaluate);
        self.postMessage({
          type: 'progress',
          runIter: done + n,          // progress through THIS run
          iter: cem.iter,             // cumulative across runs
          max: target,
          mean: cem.lastMeanReward,
          best: cem.lastBestReward,
          sigma: cem.sigma,
          eliteSucc: cem.lastSuccess,
          params: Array.from(bestParams(cem)),
        });
        // Yield so queued messages (notably 'stop') are actually delivered: the
        // training loop below is a tight synchronous block otherwise.
        await new Promise((r) => setTimeout(r, 0));
      }
      self.postMessage({
        type: 'done', stopped: stopping, iters: cem.iter - runStart,
        total: cem.iter, params: Array.from(bestParams(cem)),
      });
      return;
    }

    if (msg.type === 'stop') { stopping = true; return; }
  } catch (err) {
    self.postMessage({ type: 'error', message: err && err.message ? err.message : String(err) });
  }
};

self.onerror = (e) => {
  self.postMessage({ type: 'error', message: String(e && e.message ? e.message : e) });
};
