// Brain selection: the connectome brain (default) or one of its controls.
//
//   cns           the MaleCNS brain
//   cns-shuffled  the same brain with its wiring rewired at random, keeping every
//                 degree, polarity and driver count (shuffleBrainRaw in brain.js)
//   mlp-matched   a tanh MLP with as many trained parameters as `cns`
//   mlp           the original 773-parameter placeholder MLP
//
// The controls are here so "the connectome architecture is what makes this
// work" is something the numbers can answer rather than something we assert.
// None of them is the shipped controller.
//
// This module does no I/O: callers pass the parsed brain.json. tools/brainfile.mjs
// reads it with fs; the browser fetches it.

import * as C from './config.js';
import { compileBrain, initParams as cnsInit, bindParams as cnsBind,
         forward as cnsForward, attachTap,
         learner as cnsLearner, squash as cnsSquash } from './brain.js';
import * as mlp from './policy.js';

export const KINDS = ['cns', 'cns-shuffled', 'mlp-matched', 'mlp'];

function makeMlp(kind, name, hid) {
  const nParams = mlp.paramCount(hid);
  return {
    kind, name, nParams, hid,
    warnings: [],
    initParams: (rng) => mlp.initParams(rng, hid),
    bindParams: (p) => mlp.bindParams(p),
    forward: (p, obs, out) => mlp.forward(p, obs, out),
    learner: () => mlp.learner(hid),
    squash: mlp.squash,
    summary: () => `${nParams} params: ${C.OBS}x${hid}x${C.ACT} tanh MLP`,
  };
}

// opts.shuffleSeed picks the rewiring for 'cns-shuffled' (default 1). Any other
// opts go to compileBrain.
export function makeBrain(kind, brainJson, opts = {}) {
  if (!KINDS.includes(kind)) throw new Error(`unknown brain kind '${kind}' (expected ${KINDS.join(', ')})`);
  if (kind === 'mlp') return makeMlp(kind, 'placeholder MLP (NOT the connectome)', C.HID);
  if (kind === 'mlp-matched' && !brainJson && Number.isInteger(opts.hid) && opts.hid > 0) {
    return makeMlp(kind, 'parameter-matched MLP (NOT the connectome)', opts.hid);
  }
  if (!brainJson) throw new Error(`makeBrain('${kind}') needs the parsed brain.json`);

  const shuffled = kind === 'cns-shuffled';
  const brain = compileBrain(brainJson, { ...opts, shuffleSeed: shuffled ? (opts.shuffleSeed ?? 1) : null });
  if (kind === 'mlp-matched') {
    return makeMlp(kind, 'parameter-matched MLP (NOT the connectome)', mlp.matchHidden(brain.nParams));
  }

  let name = shuffled
    ? `MaleCNS v1.0 backbone, wiring SHUFFLED (seed ${brain.shuffle.seed})`
    : 'MaleCNS v1.0 visuomotor backbone';
  if (brain.inputMode !== 'modality') name += ` [DIAGNOSTIC: input mode ${brain.inputMode}, not a connectome result]`;
  return {
    kind,
    name,
    brain,
    nParams: brain.nParams,
    warnings: brain.warnings,
    initParams: (rng) => cnsInit(brain, rng),
    bindParams: (p) => cnsBind(brain, p),
    forward: (p, obs, out) => cnsForward(brain, p, obs, out),
    learner: () => cnsLearner(brain),
    squash: cnsSquash,
    attachTap: () => attachTap(brain),
    summary() {
      const pr = brain.prune;
      const nExc = Array.from(brain.sign1).filter((s) => s > 0).length;
      return [
        `${brain.nParams} trained params over FIXED ${shuffled ? 'SHUFFLED' : 'MaleCNS'} wiring`,
        `${brain.k1} m1 relays (${nExc} excitatory), ${brain.k2} m2 descending`,
        `${pr.liveEdges}/${pr.denseEdges} m1->m2 edges kept, ${(100 * pr.keptFraction).toFixed(1)}% of synapse weight`,
        `${brain.channels.length} sensory modalities -> [${brain.domains.join(' ')}]`,
      ].join(' | ');
    },
  };
}

// Reconstruct the training configuration in every replay path.
export function brainOptions(w) {
  return {
    encoder: w?.encoder,
    inputMode: w?.inputMode,
    dropM2: w?.dropM2,
    shuffleSeed: w?.shuffle?.seed,
    hid: w?.hid,
  };
}
