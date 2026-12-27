// Weights written before the horizontal hoop was introduced used the vertical target.
export function checkRule(rule) {
  if (rule !== 'legacy' && rule !== 'hoop' && rule !== 'hoop-v2') throw new Error(`Unknown rule '${rule}' (expected legacy, hoop or hoop-v2)`);
  return rule;
}

export function weightsRule(weights, requested) {
  const rule = checkRule(weights.rule === undefined ? 'legacy' : weights.rule);
  for (const result of [weights.validation, weights.heldOut]) {
    if (result?.rule !== undefined && result.rule !== rule) {
      throw new Error(`Weights use rule '${rule}', stored result uses '${result.rule}'`);
    }
  }
  if (requested !== undefined && checkRule(requested) !== rule) {
    throw new Error(`Weights use rule '${rule}', requested '${requested}'`);
  }
  return rule;
}
