// Reproducible single-core benchmark harness for physics, forward pass, and CEM.
//
// Usage:
//   node tools/bench.mjs [--json] [--trials 3] [--episodes 500] [--pop 48] [--iters 20]
//   flock "$HOME/.cache/fly-jumpshot-bench.lock" node tools/bench.mjs --json

import os from 'node:os';
import { performance } from 'node:perf_hooks';
import { execFileSync } from 'node:child_process';

import * as C from '../src/config.js';
import { makeEnv, makeRng, reset, observe, runEpisode } from '../src/sim.js';
import { makeCEM, trainIteration } from '../src/cem.js';
import { makeBrain } from '../src/factory.js';
import { loadBrainJSON } from './brainfile.mjs';

function hasFlag(name) {
  return process.argv.includes(`--${name}`);
}

function numArg(name, dflt) {
  const i = process.argv.indexOf(`--${name}`);
  if (i < 0 || i + 1 >= process.argv.length) return dflt;
  const v = Number(process.argv[i + 1]);
  return Number.isFinite(v) && v > 0 ? v : dflt;
}

function gitSha() {
  try {
    return execFileSync('git', ['rev-parse', '--short', 'HEAD'], { encoding: 'utf8', stdio: ['ignore', 'pipe', 'ignore'] }).trim();
  } catch {
    return 'unknown';
  }
}

function summarize(values) {
  const sorted = [...values].sort((a, b) => a - b);
  const mid = Math.floor(sorted.length / 2);
  const median = sorted.length % 2 === 1 ? sorted[mid] : (sorted[mid - 1] + sorted[mid]) / 2;
  return {
    median,
    min: sorted[0],
    max: sorted[sorted.length - 1],
    trials: values,
  };
}

function measureTrials(nTrials, fn, warmupFn = fn) {
  warmupFn(); // JIT warmup
  const values = [];
  for (let t = 0; t < nTrials; t++) values.push(fn(t));
  return summarize(values);
}

const asJson = hasFlag('json');
const trials = numArg('trials', 3);
const simEpisodes = numArg('episodes', 500);
const pop = numArg('pop', 48);
const iters = numArg('iters', 20);
const mlpFwdCalls = numArg('mlp-forward-calls', 50000);
const cnsFwdCalls = numArg('cns-forward-calls', 10000);

const rawBrain = loadBrainJSON();
const mlpBrain = makeBrain('mlp');
const cnsBrain = makeBrain('cns', rawBrain);

// 1) Physics rollout throughput (steps/sec with trivial constant policy)
const constPolicy = (_obs, out) => {
  out[0] = 0;
  out[1] = 0;
  out[2] = C.G / C.THRUST_MAX;
  out[3] = 0;
  out[4] = 0;
};

function runSim(episodes) {
  const env = makeEnv(makeRng(0));
  const rng = makeRng(12345);
  let totalSteps = 0;
  const t0 = performance.now();
  for (let e = 0; e < episodes; e++) {
    runEpisode(env, constPolicy, rng);
    totalSteps += env.k; // Includes the step that ended the episode.
  }
  const sec = (performance.now() - t0) / 1000;
  return totalSteps / sec;
}

const simStepsPerSec = measureTrials(trials, () => runSim(simEpisodes), () => runSim(Math.min(200, simEpisodes)));

// Shared representative observation for forward-pass microbenchmarks
const sampleEnv = makeEnv(makeRng(7));
reset(sampleEnv);
const sampleObs = Float64Array.from(observe(sampleEnv));

// 2) Forward pass throughput (calls/sec)
function benchForward(brain, calls) {
  const params = brain.initParams(makeRng(99));
  const out = new Float64Array(C.ACT);
  const run = (n) => {
    let sink = 0;
    const t0 = performance.now();
    for (let i = 0; i < n; i++) {
      brain.forward(params, sampleObs, out);
      sink += out[0];
    }
    const sec = (performance.now() - t0) / 1000;
    if (!Number.isFinite(sink)) throw new Error('non-finite forward output');
    return n / sec;
  };
  return measureTrials(trials, () => run(calls), () => run(Math.min(2000, calls)));
}

const mlpForwardCallsPerSec = benchForward(mlpBrain, mlpFwdCalls);
const cnsForwardCallsPerSec = benchForward(cnsBrain, cnsFwdCalls);

// 3) CEM iteration timing (ms/iter)
function benchCem(brain) {
  const run = (nIters) => {
    const rng = makeRng(12345);
    const env = makeEnv(makeRng(0));
    const epRng = makeRng(0);
    const evaluate = (params) => {
      const r = runEpisode(env, brain.bindParams(params), epRng);
      return { reward: r.reward, scored: r.scored };
    };
    const cem = makeCEM(rng, brain, { pop });
    const t0 = performance.now();
    for (let i = 0; i < nIters; i++) trainIteration(cem, evaluate);
    const ms = performance.now() - t0;
    return ms / nIters;
  };
  return measureTrials(trials, () => run(iters), () => run(Math.min(2, iters)));
}

const mlpCemMsPerIter = benchCem(mlpBrain);
const cnsCemMsPerIter = benchCem(cnsBrain);

const cpus = os.cpus();
const report = {
  meta: {
    timestamp: new Date().toISOString(),
    gitSha: gitSha(),
    nodeVersion: process.version,
    cpuModel: cpus[0]?.model ?? 'unknown',
    cpuCores: cpus.length,
    trials,
    config: { simEpisodes, pop, iters, mlpFwdCalls, cnsFwdCalls },
  },
  benchmarks: {
    sim_steps_per_sec: simStepsPerSec,
    mlp_forward_calls_per_sec: mlpForwardCallsPerSec,
    mlp_cem_ms_per_iter: mlpCemMsPerIter,
    cns_forward_calls_per_sec: cnsForwardCallsPerSec,
    cns_cem_ms_per_iter: cnsCemMsPerIter,
  },
};

if (asJson) {
  console.log(JSON.stringify(report, null, 2));
} else {
  const fmtRate = (s) => `${Math.round(s.median).toLocaleString('en-US')} (min ${Math.round(s.min).toLocaleString('en-US')}, max ${Math.round(s.max).toLocaleString('en-US')})`;
  const fmtMs = (s) => `${s.median.toFixed(2)} ms/iter (min ${s.min.toFixed(2)}, max ${s.max.toFixed(2)})`;
  console.log(`fly-jumpshot benchmark | node ${report.meta.nodeVersion} | sha ${report.meta.gitSha} | ${report.meta.cpuModel} (${report.meta.cpuCores} cores)`);
  console.log(`trials=${trials}  simEpisodes=${simEpisodes}  cemPop=${pop}  cemIters=${iters}\n`);
  console.log(`  sim rollout:    ${fmtRate(simStepsPerSec)} steps/sec`);
  console.log(`  mlp forward:    ${fmtRate(mlpForwardCallsPerSec)} calls/sec`);
  console.log(`  mlp CEM:        ${fmtMs(mlpCemMsPerIter)}`);
  console.log(`  cns forward:    ${fmtRate(cnsForwardCallsPerSec)} calls/sec`);
  console.log(`  cns CEM:        ${fmtMs(cnsCemMsPerIter)}`);
}
