// The controlled comparison: every arm, several seeds, same settings, scored on
// the same held-out starts.
//
//   node tools/exp_scoring.mjs --dir out/ [--arms cns,cns-shuffled,mlp-matched,mlp]
//        [--seeds 1,2,3] [--jobs 3] [--summary] [-- any tools/train.mjs options]
//
// Seed s sets the initial parameters, the exploration noise and the training
// starts, and is also the shuffle seed, so each shuffled run is a different
// rewiring. Runs already in --dir are skipped, so an interrupted grid resumes:
// use a new --dir when changing options. --summary only prints what is there.

import { spawn } from 'node:child_process';
import { existsSync, mkdirSync, openSync, readFileSync, closeSync } from 'node:fs';
import { dirname, join } from 'node:path';
import { fileURLToPath } from 'node:url';

const TRAIN = join(dirname(fileURLToPath(import.meta.url)), 'train.mjs');
const cut = process.argv.indexOf('--');
const own = process.argv.slice(2, cut < 0 ? undefined : cut);
const pass = cut < 0 ? [] : process.argv.slice(cut + 1);
const opt = (name, dflt) => { const i = own.indexOf(`--${name}`); return i < 0 ? dflt : own[i + 1]; };

const dir = opt('dir');
if (!dir) throw new Error('--dir is required');
const arms = opt('arms', 'cns,cns-shuffled,mlp-matched,mlp').split(',');
const seeds = opt('seeds', '1,2,3').split(',').map(Number);
const jobs = Number(opt('jobs', 3));
mkdirSync(dir, { recursive: true });

// Seed by seed, so a grid that is cut short still has balanced arms.
const runs = seeds.flatMap((seed) => arms.map((arm) => ({ arm, seed, file: join(dir, `${arm}-s${seed}.json`) })));

function train({ arm, seed, file }) {
  const args = [TRAIN, '--brain', arm, '--seed', seed, '--min-succ', 0, '--out', file, ...pass];
  if (arm === 'cns-shuffled') args.push('--shuffle-seed', seed);
  const log = openSync(file.replace(/json$/, 'log'), 'w');
  return new Promise((resolve) => {
    spawn(process.execPath, args.map(String), { stdio: ['ignore', log, log] }).on('exit', (code) => {
      closeSync(log);
      console.log(`${code === 0 ? 'done  ' : 'FAILED'} ${arm} seed ${seed}`);
      resolve();
    });
  });
}

if (!own.includes('--summary')) {
  const queue = runs.filter((r) => !existsSync(r.file));
  await Promise.all(Array.from({ length: jobs }, async () => { while (queue.length) await train(queue.shift()); }));
}

const pc = (v) => `${(100 * v).toFixed(1)}%`.padStart(6);
console.log(`\n${'arm'.padEnd(13)} seed  params  rank  held-out score  95% CI          pickup  shots/ep  episodes  time`);
for (const arm of arms) {
  const got = [];
  for (const r of runs.filter((x) => x.arm === arm && existsSync(x.file))) {
    const j = JSON.parse(readFileSync(r.file)), h = j.heldOut;
    got.push(h.scored);
    console.log(`${arm.padEnd(13)} ${String(r.seed).padStart(4)}  ${String(j.nParams).padStart(6)}  ${String(j.wsRank ?? '-').padStart(4)}` +
      `  ${pc(h.scored).padStart(14)}  [${h.ci95.map(pc).join(',')}]  ${pc(h.pickup)}  ${h.shots.toFixed(2).padStart(8)}` +
      `  ${String(j.episodesRun).padStart(8)}  ${j.trainSeconds.toFixed(0)}s`);
  }
  if (got.length) {
    const mean = got.reduce((a, b) => a + b, 0) / got.length;
    console.log(`${arm.padEnd(13)} mean ${pc(mean)} over ${got.length} seed(s), range ${pc(Math.min(...got))} to ${pc(Math.max(...got))}\n`);
  }
}
