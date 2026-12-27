// Audit the archived comparison offline. No episode generation or training.
import assert from 'node:assert/strict';
import { createHash } from 'node:crypto';
import { readFileSync } from 'node:fs';
import { mean, sampleStd } from '../src/stats.js';
import { selectRate } from './hoop_experiment.mjs';

const read = name => JSON.parse(readFileSync(new URL(`../results/hoop/${name}.json`, import.meta.url)));
const hash = data => createHash('sha256').update(data).digest('hex');
const manifest = read('manifest'), choices = read('choices'), frozen = read('frozen');
const dev = read('development'), summary = read('summary'), analytic = read('analytic');
assert.equal(hash(readFileSync(new URL('../brain.json', import.meta.url))), manifest.graph);
assert.deepEqual(manifest.final, [21, 22, 23, 24, 25]);
assert.deepEqual(manifest.arms, ['cns', 'cns-shuffled', 'mlp-matched']);
assert.equal(manifest.held, 731946217);
assert.deepEqual(summary.seeds, manifest.final);
assert.equal(summary.starts, 500);
assert.equal(dev.length, 12);
assert.equal(frozen.length, 15);

function checkBank(result, seed, episodes) {
  assert.equal(result.rule, 'hoop');
  assert.equal(result.seed, seed);
  assert.equal(result.episodes, episodes);
  assert.ok(Number.isInteger(result.makes) && result.makes >= 0 && result.makes <= episodes);
}
for (const arm of manifest.arms) {
  const rows = dev.filter(r => r.arm === arm).map(({seed, lr, validation}) => {
    checkBank(validation, manifest.validation, 100);
    return { seed, lr, makes: validation.makes, reward: validation.reward };
  });
  assert.deepEqual(selectRate(rows), choices[arm]);
  const makes = manifest.final.map(seed => {
    const entry = frozen.find(r => r.arm === arm && r.seed === seed);
    const { heldOut, successRate, pickupRate, shotsPerEpisode, ...w } = read(entry.name + '-evaluated');
    // The original evaluator appended these four fields, leaving the frozen object intact.
    assert.equal(hash(JSON.stringify(w)), entry.sha256, entry.name);
    assert.equal(w.kind, arm);
    assert.equal(w.seed, seed);
    assert.equal(w.rule, 'hoop');
    assert.equal(w.search.lr, choices[arm].lr);
    assert.equal(w.episodesRun, 25600);
    if (arm === 'cns-shuffled') assert.equal(w.shuffle.seed, seed);
    checkBank(w.validation, manifest.validation, 100);
    checkBank(heldOut, manifest.held, summary.starts);
    assert.equal(heldOut.makes / summary.starts, heldOut.scored);
    assert.equal(successRate, heldOut.scored);
    assert.equal(pickupRate, heldOut.pickup);
    assert.equal(shotsPerEpisode, heldOut.shots);
    return heldOut.makes;
  });
  assert.deepEqual(makes, summary.makes[arm]);
  const rates = makes.map(n => n / summary.starts);
  assert.deepEqual({mean: mean(rates), sd: sampleStd(rates)}, summary.rates[arm]);
  if (arm !== 'cns') assert.deepEqual(summary.pairedDifferences[arm],
    makes.map((n, i) => (summary.makes.cns[i] - n) / summary.starts));
  console.log(arm, makes.join(' '), (100 * mean(rates)).toFixed(1) + '%');
}
checkBank(analytic, manifest.held, summary.starts);
assert.equal(analytic.perEpisode.length, summary.starts);
assert.equal(analytic.perEpisode.filter(e => e.scored).length, analytic.makes);
assert.equal(analytic.makes, summary.analytic);
console.log('analytic', analytic.makes, '/', summary.starts);
