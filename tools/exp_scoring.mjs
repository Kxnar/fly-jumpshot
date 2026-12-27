// The controlled comparison: every arm, several seeds, same settings, scored on
// the same held-out starts.
//
//   node tools/exp_scoring.mjs --dir out/ [--arms cns,cns-shuffled,mlp-matched,mlp]
//        [--seeds 1,2,3] [--jobs 3] [--summary] [-- any tools/train.mjs options]
//
// Seed s sets the initial parameters, the exploration noise and the training
// starts, and is also the shuffle seed, so each shuffled run is a different
// rewiring. Runs already in --dir are reused only when their metadata matches
// the requested settings; use a new --dir when changing options. --summary
// prints completed cells and exits non-zero if the grid is incomplete.

import { spawn } from 'node:child_process';
import { existsSync, mkdirSync, openSync, readFileSync, closeSync } from 'node:fs';
import { dirname, join } from 'node:path';
import { fileURLToPath } from 'node:url';

const TRAIN = join(dirname(fileURLToPath(import.meta.url)), 'train.mjs');
const cut = process.argv.indexOf('--');
const own = process.argv.slice(2, cut < 0 ? undefined : cut);
const pass = cut < 0 ? [] : process.argv.slice(cut + 1);

const VALUE_OPTS = new Set(['--dir', '--arms', '--seeds', '--jobs']);
const FLAG_OPTS = new Set(['--summary']);
for (let i = 0; i < own.length; i++) {
  const tok = own[i];
  if (VALUE_OPTS.has(tok)) {
    if (i + 1 >= own.length || own[i + 1].startsWith('--')) {
      throw new Error(`option ${tok} requires a value`);
    }
    i++;
  } else if (!FLAG_OPTS.has(tok)) {
    throw new Error(`unknown option '${tok}' before '--' (pass trainer options after '--')`);
  }
}

const opt = (name, dflt) => { const i = own.indexOf(`--${name}`); return i < 0 ? dflt : own[i + 1]; };
const passOpt = (name) => { const i = pass.indexOf(`--${name}`); return i < 0 ? undefined : pass[i + 1]; };

const dir = opt('dir');
if (!dir) throw new Error('--dir is required');
const arms = opt('arms', 'cns,cns-shuffled,mlp-matched,mlp').split(',');
const seeds = opt('seeds', '1,2,3').split(',').map(Number);
if (seeds.some((s) => !Number.isInteger(s))) throw new Error(`invalid --seeds: ${opt('seeds')}`);
const jobs = Number(opt('jobs', 3));
if (!Number.isInteger(jobs) || jobs < 1) throw new Error(`invalid --jobs: ${opt('jobs')}`);
mkdirSync(dir, { recursive: true });

// Seed by seed, so a grid that is cut short still has balanced arms.
const runs = seeds.flatMap((seed) => arms.map((arm) => ({ arm, seed, file: join(dir, `${arm}-s${seed}.json`) })));

function verifyCached(r) {
  const j = JSON.parse(readFileSync(r.file, 'utf8'));
  if (j.kind !== r.arm) throw new Error(`cached ${r.file} has kind=${j.kind}, expected ${r.arm}`);
  if (j.seed !== r.seed) throw new Error(`cached ${r.file} has seed=${j.seed}, expected ${r.seed}`);
  const reqIters = passOpt('iters');
  if (reqIters !== undefined && j.iters !== Number(reqIters)) {
    throw new Error(`cached ${r.file} has iters=${j.iters}, requested ${reqIters}; use a fresh --dir`);
  }
  const reqOpt = passOpt('opt');
  if (reqOpt !== undefined && j.opt !== reqOpt) {
    throw new Error(`cached ${r.file} has opt=${j.opt}, requested ${reqOpt}; use a fresh --dir`);
  }
  const reqLr = passOpt('lr');
  if (reqLr !== undefined && j.search?.lr !== undefined && Math.abs(j.search.lr - Number(reqLr)) > 1e-12) {
    throw new Error(`cached ${r.file} has lr=${j.search.lr}, requested ${reqLr}; use a fresh --dir`);
  }
  const reqRule = passOpt('rule');
  if (reqRule !== undefined && (j.rule ?? 'legacy') !== reqRule) {
    throw new Error(`cached ${r.file} has rule=${j.rule ?? 'legacy'}, requested ${reqRule}; use a fresh --dir`);
  }
  return j;
}

function train({ arm, seed, file }) {
  const args = [TRAIN, '--brain', arm, '--seed', seed, '--min-succ', 0, '--out', file, ...pass];
  if (arm === 'cns-shuffled') args.push('--shuffle-seed', seed);
  const log = openSync(file.replace(/json$/, 'log'), 'w');
  return new Promise((resolve) => {
    spawn(process.execPath, args.map(String), { stdio: ['ignore', log, log] }).on('exit', (code) => {
      closeSync(log);
      console.log(`${code === 0 ? 'done  ' : 'FAILED'} ${arm} seed ${seed}`);
      resolve(code === 0);
    });
  });
}

let failed = 0;
if (!own.includes('--summary')) {
  const queue = [];
  for (const r of runs) {
    if (existsSync(r.file)) verifyCached(r);
    else queue.push(r);
  }
  await Promise.all(Array.from({ length: jobs }, async () => {
    while (queue.length) {
      const ok = await train(queue.shift());
      if (!ok) failed++;
    }
  }));
}

const pc = (v) => `${(100 * v).toFixed(1)}%`.padStart(6);
console.log(`\n${'arm'.padEnd(13)} seed  params  rank  held-out score  95% CI          pickup  shots/ep  episodes  time`);
let missing = 0;
for (const arm of arms) {
  const got = [];
  for (const r of runs.filter((x) => x.arm === arm)) {
    if (!existsSync(r.file)) { missing++; continue; }
    const j = verifyCached(r);
    const h = j.heldOut ?? j.validation;
    got.push(h.scored);
    const ciStr = h.ci95 ? `[${h.ci95.map(pc).join(',')}]` : '   [validation]';
    console.log(`${arm.padEnd(13)} ${String(r.seed).padStart(4)}  ${String(j.nParams).padStart(6)}  ${String(j.wsRank ?? '-').padStart(4)}` +
      `  ${pc(h.scored).padStart(14)}  ${ciStr}  ${pc(h.pickup)}  ${h.shots.toFixed(2).padStart(8)}` +
      `  ${String(j.episodesRun).padStart(8)}  ${j.trainSeconds.toFixed(0)}s`);
  }
  if (got.length) {
    const mean = got.reduce((a, b) => a + b, 0) / got.length;
    console.log(`${arm.padEnd(13)} mean ${pc(mean)} over ${got.length} seed(s), range ${pc(Math.min(...got))} to ${pc(Math.max(...got))}\n`);
  }
}

if (failed > 0 || missing > 0) {
  console.error(`INCOMPLETE GRID: ${failed} failed run(s), ${missing} missing cell(s) out of ${runs.length}`);
  process.exit(1);
}
