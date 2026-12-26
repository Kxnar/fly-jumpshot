import { test } from 'node:test';
import assert from 'node:assert/strict';
import { spawnSync } from 'node:child_process';
import { mkdtempSync, readFileSync, rmSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { startSeed } from '../tools/evalkit.mjs';

function run(tool, ...args) {
  return spawnSync(process.execPath, [`tools/${tool}.mjs`, ...args], { encoding: 'utf8' });
}

test('validation-only weights round trip, reject mismatches and protect split identity', (t) => {
  const dir = mkdtempSync(join(tmpdir(), 'fly-test-'));
  t.after(() => rmSync(dir, { recursive: true, force: true }));
  const file = join(dir, 'test.json'), evaluated = join(dir, 'evaluated.json');
  const args = ['--rule', 'hoop', '--brain', 'mlp', '--seed', '7', '--val-seed', '4242',
    '--val', '3', '--iters', '1', '--episodes', '2', '--out', file];
  const train = run('train', ...args, '--validation-only');
  assert.equal(train.status, 0, train.stderr);
  assert.doesNotMatch(train.stdout, /held out/);
  const w = JSON.parse(readFileSync(file));
  assert.equal(w.rule, 'hoop');
  assert.equal(w.validation.rule, 'hoop');
  assert.equal(w.trainingStarts.episodes, 2);
  assert.ok(!('heldOut' in w || 'successRate' in w));
  const replay = run('eval_weights', file, '--eval', '2', '--eval-seed', '4343', '--save', evaluated);
  assert.equal(replay.status, 0, replay.stderr);
  assert.match(replay.stdout, /rule=hoop/);
  const { heldOut } = JSON.parse(readFileSync(evaluated));
  assert.equal(heldOut.rule, 'hoop');
  assert.equal(heldOut.makes, heldOut.scored * 2);
  for (const r of [
    run('eval_weights', file, '--rule', 'legacy'),
    run('eval_weights', 'weights.json', '--rule', 'hoop'),
    run('capture_demo', '--brain', 'mlp', '--weights', file, '--rule', 'legacy', '--out-image', join(dir, 'out.png')),
  ]) {
    assert.notEqual(r.status, 0);
    assert.match(r.stderr, /Weights use rule/);
  }
  const shifted = String(startSeed(4242, 1));
  const overlap = run('train', ...args, '--eval-seed', shifted);
  assert.notEqual(overlap.status, 0);
  assert.doesNotMatch(overlap.stdout, /iter +0 /);
  assert.match(overlap.stderr, /overlap/);
  const save = run('eval_weights', file, '--eval-seed', shifted, '--save', evaluated);
  assert.notEqual(save.status, 0);
  assert.match(save.stderr, /overlap/);
});
