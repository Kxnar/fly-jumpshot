// Provenance helpers for browser weight export and in-browser CEM apply.
// Ensures live or newly-applied worker weights never inherit stale metrics,
// seeds, or held-out scores from a previously loaded checkpoint.

import * as C from '../src/config.js';

export function buildWeightsPayload({
  kind,
  brain,
  params,
  trained = null,
  liveProvenance = null,
  rule = null,
  dropM2 = null,
} = {}) {
  const b = brain && brain.brain ? brain.brain : null;
  const vec = Array.from(params || []);

  if (liveProvenance) {
    return {
      kind,
      ...(rule ? { rule } : {}),
      brainName: brain ? brain.name : kind,
      brainSummary: brain && typeof brain.summary === 'function' ? brain.summary() : '',
      nParams: brain ? brain.nParams : vec.length,
      params: vec,
      successRate: null,
      pickupRate: null,
      shotsPerEpisode: null,
      heldOut: null,
      validation: null,
      eliteSuccessRate: liveProvenance.eliteSuccessRate ?? null,
      opt: liveProvenance.opt ?? 'cem',
      iters: liveProvenance.iters ?? 0,
      seed: liveProvenance.seed ?? 7,
      source: liveProvenance.source ?? 'in-browser-cem',
      obs: C.OBS,
      act: C.ACT,
      ...(b
        ? {
            hid: b.k1,
            k2: b.k2,
            encoder: b.encoder,
            inputMode: b.inputMode,
            ...(b.shuffle ? { shuffle: b.shuffle } : {}),
            ...(dropM2 ? { dropM2 } : {}),
          }
        : { hid: brain?.hid ?? C.HID }),
    };
  }

  const base = trained && typeof trained === 'object' ? trained : {};
  return {
    ...base,
    kind,
    ...(rule ? { rule } : (base.rule ? { rule: base.rule } : {})),
    brainName: brain ? brain.name : (base.brainName ?? kind),
    brainSummary: brain && typeof brain.summary === 'function' ? brain.summary() : (base.brainSummary ?? ''),
    nParams: brain ? brain.nParams : vec.length,
    params: vec,
    successRate: base.successRate ?? null,
    pickupRate: base.pickupRate ?? null,
    shotsPerEpisode: base.shotsPerEpisode ?? null,
    heldOut: base.heldOut ?? null,
    iters: base.iters ?? 0,
    seed: base.seed ?? null,
    obs: C.OBS,
    act: C.ACT,
    ...(b
      ? {
          hid: b.k1,
          k2: b.k2,
          encoder: b.encoder,
          inputMode: b.inputMode,
          ...(b.shuffle ? { shuffle: b.shuffle } : {}),
          ...(dropM2 || base.dropM2 ? { dropM2: dropM2 || base.dropM2 } : {}),
        }
      : { hid: brain?.hid ?? base.hid ?? C.HID }),
  };
}

export function buildWorkerAppliedPayload({
  kind,
  brain,
  params,
  workerResult,
  rule = null,
  dropM2 = null,
} = {}) {
  return buildWeightsPayload({
    kind,
    brain,
    params: params ?? workerResult?.params ?? [],
    trained: null,
    rule,
    dropM2,
    liveProvenance: {
      source: 'in-browser-cem',
      opt: 'cem',
      seed: workerResult?.seed ?? 7,
      iters: workerResult?.iter ?? 0,
      eliteSuccessRate: workerResult?.eliteSucc ?? null,
    },
  });
}
