// Brain selection: the connectome brain (default) or the placeholder MLP.
//
// The MLP is kept only as an ablation baseline for `tools/train.mjs --brain
// mlp`, so "the connectome architecture is what makes this work" is something
// the numbers can answer rather than something we assert. It is not the
// shipped controller.
//
// This module does no I/O: callers pass the parsed brain.json. tools/brainfile.mjs
// reads it with fs; the browser fetches it.

import * as C from './config.js';
import { compileBrain, initParams as cnsInit, bindParams as cnsBind,
         forward as cnsForward, attachTap } from './brain.js';
import * as mlp from './policy.js';

export function makeBrain(kind, brainJson) {
  if (kind === 'mlp') {
    return {
      kind: 'mlp',
      name: 'placeholder MLP (NOT the connectome)',
      nParams: C.PARAMS,
      warnings: [],
      initParams: (rng) => mlp.initParams(rng),
      bindParams: (p) => mlp.bindParams(p),
      forward: (p, obs, out) => mlp.forward(p, obs, out),
      summary: () => `${C.PARAMS} params: ${C.OBS}x${C.HID}x${C.ACT} tanh MLP`,
    };
  }
  if (kind !== 'cns') throw new Error(`unknown brain kind '${kind}' (expected 'cns' or 'mlp')`);
  if (!brainJson) throw new Error("makeBrain('cns') needs the parsed brain.json");

  const brain = compileBrain(brainJson);
  return {
    kind: 'cns',
    name: 'MaleCNS v1.0 visuomotor backbone',
    brain,
    nParams: brain.nParams,
    warnings: brain.warnings,
    initParams: (rng) => cnsInit(brain, rng),
    bindParams: (p) => cnsBind(brain, p),
    forward: (p, obs, out) => cnsForward(brain, p, obs, out),
    attachTap: () => attachTap(brain),
    summary() {
      const pr = brain.prune;
      const nExc = Array.from(brain.sign1).filter((s) => s > 0).length;
      return [
        `${brain.nParams} trained params over FIXED MaleCNS wiring`,
        `${brain.k1} m1 relays (${nExc} excitatory), ${brain.k2} m2 descending`,
        `${pr.liveEdges}/${pr.denseEdges} m1->m2 edges kept, ${(100 * pr.keptFraction).toFixed(1)}% of synapse weight`,
        `${brain.channels.length} sensory modalities -> [${brain.domains.join(' ')}]`,
      ].join(' | ');
    },
  };
}