// Fixed comparison in docs/HOOP_PROTOCOL.md. --check performs no rollouts.
import { execFileSync, spawn } from 'node:child_process';
import { createHash } from 'node:crypto';
import { closeSync, mkdirSync, openSync, readFileSync, readdirSync, readlinkSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';
import { setTimeout as delay } from 'node:timers/promises';
import { pathToFileURL } from 'node:url';
import { mean, sampleStd } from '../src/stats.js';
import { checkBanks } from './evalkit.mjs';

const arms = ['cns', 'cns-shuffled', 'mlp-matched'];
const rates = [0.001, 0.003], development = [2, 3], final = [21, 22, 23, 24, 25];
const validation = 4242, held = 731946217;
const dir = 'logs/hoop-comparison';
const jobs = 4;
const read = file => JSON.parse(readFileSync(file));
const save = (name, data) => writeFileSync(join(dir, name + '.json'), JSON.stringify(data, null, 2), { flag: 'wx' });
const git = (...args) => execFileSync('git', ['--no-optional-locks', ...args], { encoding: 'utf8' }).trim();
const stamp = message => console.log(new Date().toISOString(), message);

function preflight() {
  const graph = createHash('sha256').update(readFileSync('brain.json')).digest('hex');
  if (graph !== '3c819e6747ce6a6ec134063bcb0ee8970ece67991cfae92c2661b158a824b5c0') throw Error('Wrong graph');
  if (Object.keys(process.env).some(key => key.startsWith('FLY_'))) throw Error('Remove FLY_ overrides');
  const training = [1, ...development, ...final].map(seed =>
    [(Math.imul(seed, 0x9e3779b1) ^ 0x5bd1e995) >>> 0, 400 * 64]);
  checkBanks([...training, [validation, 100], [4343, 500], [held, 500]]);
  return graph;
}

// Include the parent grid to avoid starting in the gap between two child jobs.
function resources() {
  const other = [];
  for (const pid of readdirSync('/proc').filter(p => /^\d+$/.test(p))) {
    try {
      if (!readFileSync(`/proc/${pid}/comm`, 'utf8').startsWith('node')) continue;
      const script = readFileSync(`/proc/${pid}/cmdline`, 'utf8').split('\0')[1] ?? '';
      if (!/(^|\/)(train|exp_scoring)\.mjs$/.test(script)) continue;
      if ((script + ' ' + readlinkSync(`/proc/${pid}/cwd`)).includes('feat-cns-scoring-pass1')) other.push(pid);
    } catch (err) {
      if (err.code !== 'ENOENT' && err.code !== 'ESRCH') throw err;
    }
  }
  const availableMiB = Math.floor(Number(readFileSync('/proc/meminfo', 'utf8').match(/MemAvailable:\s+(\d+)/)[1]) / 1024);
  return { other, availableMiB };
}

let revision;
async function waitForCapacity() {
  let waiting = false;
  for (;;) {
    const r = resources();
    // Leave 2 GiB available plus 256 MiB per possible worker, even on a simultaneous launch.
    if (!r.other.length && r.availableMiB >= 2048 + 256 * jobs) break;
    if (!waiting) stamp(`Waiting for capacity ${JSON.stringify(r)}`);
    waiting = true;
    await delay(30000);
  }
  if (git('rev-parse', 'HEAD') !== revision || git('status', '--porcelain', '--untracked-files=no')) {
    throw Error('Tracked code changed during the comparison');
  }
}

async function run(name, tool, args) {
  await waitForCapacity();
  const log = openSync(join(dir, name + '.log'), 'wx');
  stamp(`Starting ${name}`);
  try {
    await new Promise((resolve, reject) => {
      const child = spawn(process.execPath, [`tools/${tool}.mjs`, ...args.map(String)], { stdio: ['ignore', log, log] });
      child.once('error', reject);
      child.once('exit', (code, signal) => code === 0 ? resolve() : reject(Error(`${name} failed (${signal ?? code})`)));
    });
  } finally {
    closeSync(log);
  }
  stamp(`Completed ${name}`);
}

function spec(stage, arm, seed, lr) {
  const name = `${stage}-${arm}-s${seed}-lr${lr}`;
  return { name, arm, seed, lr, file: join(dir, name + '.json') };
}

async function trainAll(runs) {
  const queue = runs.slice();
  let failed;
  await Promise.all(Array.from({ length: jobs }, async () => {
    while (queue.length && !failed) {
      const { name, arm, seed, lr, file } = queue.shift();
      try {
        await run(name, 'train', ['--rule', 'hoop', '--validation-only', '--brain', arm, '--seed', seed,
          '--opt', 'ppo', '--lr', lr, '--iters', 400, '--episodes', 64, '--eval-every', 20,
          '--val-seed', validation, '--val', 100, '--out', file,
          ...(arm === 'cns-shuffled' ? ['--shuffle-seed', seed] : [])]);
        const w = read(file), v = w.validation;
        if (w.rule !== 'hoop' || w.kind !== arm || w.seed !== seed || w.search.lr !== lr ||
            w.episodesRun !== 25600 || w.heldOut || w.curve.length !== 20 ||
            v.seed !== validation || v.episodes !== 100 || !Number.isInteger(v.makes) ||
            !Number.isFinite(v.reward) || !w.params.every(Number.isFinite) ||
            (arm === 'cns-shuffled' && w.shuffle.seed !== seed)) throw Error(`Invalid checkpoint ${name}`);
      } catch (err) { failed = err; }
    }
  }));
  if (failed) throw failed;
}

export function selectRate(rows) {
  const totals = rates.map(lr => {
    const subset = rows.filter(row => row.lr === lr);
    if (subset.length !== development.length || !development.every(seed => subset.some(row => row.seed === seed))) {
      throw Error('Incomplete development sweep');
    }
    return { lr, makes: subset.reduce((s, r) => s + r.makes, 0), reward: subset.reduce((s, r) => s + r.reward, 0) };
  });
  totals.sort((a, b) => b.makes - a.makes || b.reward - a.reward || a.lr - b.lr);
  return { lr: totals[0].lr, totals };
}

async function main() {
  const graph = preflight();
  if (process.argv[2] === '--check') {
    console.log({ graph, jobs, ...resources() });
    return;
  }
  if (process.argv[2] !== '--run' || process.argv.length !== 3) throw Error('Use --check or --run');
  if (git('branch', '--show-current') !== 'feat/real-hoop') throw Error('Wrong branch');
  revision = git('rev-parse', 'HEAD');
  await waitForCapacity();
  mkdirSync('logs', { recursive: true });
  mkdirSync(dir);
  save('manifest', { revision, graph, node: process.version, arms, rates, development, final, validation, held });
  const dev = development.flatMap(seed => rates.flatMap(lr => arms.map(arm => spec('dev', arm, seed, lr))));
  await trainAll(dev);
  const choices = {};
  for (const arm of arms) {
    choices[arm] = selectRate(dev.filter(r => r.arm === arm).map(({ file, seed, lr }) => {
      const { makes, reward } = read(file).validation;
      return { seed, lr, makes, reward };
    }));
  }
  save('choices', choices);
  const runs = final.flatMap(seed => arms.map(arm => spec('final', arm, seed, choices[arm].lr)));
  await trainAll(runs);
  save('frozen', runs.map(r => ({ ...r, sha256: createHash('sha256').update(readFileSync(r.file)).digest('hex') })));

  // No evaluation until all model choices are fixed. Evaluate serially and never resume a partial bank.
  const makes = Object.fromEntries(arms.map(arm => [arm, []]));
  for (const { name, file, arm } of runs) {
    const out = join(dir, name + '-evaluated.json');
    await run(name + '-eval', 'eval_weights', [file, '--rule', 'hoop', '--eval-seed', held, '--eval', 500, '--save', out]);
    makes[arm].push(read(out).heldOut.makes);
  }
  const analytic = join(dir, 'analytic.json');
  await run('analytic', 'analytic_baseline', ['--rule', 'hoop', '--seed', held, '--episodes', 500, '--json', analytic]);
  const summary = { seeds: final, starts: 500, analytic: read(analytic).makes, makes, rates: {}, pairedDifferences: {} };
  for (const arm of arms) {
    const scores = makes[arm].map(m => m / 500);
    summary.rates[arm] = { mean: mean(scores), sd: sampleStd(scores) };
    if (arm !== 'cns') summary.pairedDifferences[arm] = makes.cns.map((m, i) => (m - makes[arm][i]) / 500);
  }
  save('summary', summary);
  stamp('Complete');
}

if (process.argv[1] && import.meta.url === pathToFileURL(process.argv[1]).href) await main();
