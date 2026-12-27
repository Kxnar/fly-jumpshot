import { weightsRule } from '../src/rule.js';

// Reject lookalike checkpoints (notably the same-sized shuffled graphs).
export function loadSolverStart(w, brain, graphHash, seed, valSeed, valEpisodes) {
  weightsRule(w, 'hoop-v2');
  if (w.kind !== brain.kind || w.seed !== seed || w.brainSha256 !== graphHash ||
      w.teacher !== 'analytic' || w.opt !== 'aggregate' || w.heldOut ||
      w.validation?.seed !== valSeed || w.validation?.episodes !== valEpisodes ||
      w.encoder !== brain.brain?.encoder || w.inputMode !== brain.brain?.inputMode ||
      w.shuffle?.seed !== brain.brain?.shuffle?.seed || w.dropM2 ||
      !Array.isArray(w.params) || w.params.length !== brain.nParams || !w.params.every(Number.isFinite)) {
    throw Error('Incompatible solver-supervised actor');
  }
  return w;
}
