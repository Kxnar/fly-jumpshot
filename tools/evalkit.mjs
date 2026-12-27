// Shared by the trainer and the checkers: episode numbering, proof that training
// and evaluation starts do not overlap, and a little linear algebra.

import { BALL_R, HOOP, SHOT_MIN_DIST } from '../src/config.js';
import { quantileSorted } from '../src/stats.js';
import { makeEnv, makeRng, runEpisode } from '../src/sim.js';

const STEP = 0x6d2b79f5;      // makeRng's state increment (mulberry32)
const DRAWS = 6;              // random numbers reset() takes per episode

// Seed whose first DRAWS numbers are the e-th episode's worth of makeRng(base),
// so makeRng(startSeed(base, e)) replays start e of that stream on its own.
export const startSeed = (base, e) => (base + Math.imul(e * DRAWS, STEP)) >>> 0;

// Every makeRng seed is a position on one cycle of 2^32 states. Multiplying by
// STEP's inverse turns a seed into that position, which makes "do these streams
// share a random number" an interval check rather than a hope.
let inv = 1;
for (let i = 0; i < 5; i++) inv = Math.imul(inv, 2 - Math.imul(STEP, inv));
const position = (seed) => Math.imul(seed | 0, inv) >>> 0;

export const LOCKED_EVAL_SEEDS = Object.freeze([900001, 731946217, 1847362051]);

export function assertUnlockedSeed(seed, allowLocked = false) {
  if (!allowLocked && LOCKED_EVAL_SEEDS.includes(Number(seed))) {
    throw new Error(`seed ${seed} is a locked final evaluation bank; pass --allow-locked only for the locked final evaluation`);
  }
}

export function overlaps([seedA, nA], [seedB, nB]) {
  const gap = (from, to) => (position(to) - position(from)) >>> 0;
  return gap(seedA, seedB) < nA * DRAWS || gap(seedB, seedA) < nB * DRAWS;
}

export function checkBanks(banks) {
  for (const [seed, n] of banks) {
    if (!Number.isInteger(seed) || seed < 0 || seed > 0xffffffff ||
        !Number.isInteger(n) || n < 1 || n * DRAWS > 2 ** 32) {
      throw new Error(`Invalid start bank: seed ${seed}, size ${n}`);
    }
  }
  for (let i = 0; i < banks.length; i++) {
    for (let j = i + 1; j < banks.length; j++) {
      if (overlaps(banks[i], banks[j])) {
        throw new Error(`start bank (${banks[i][0]}, ${banks[i][1]}) overlaps start bank (${banks[j][0]}, ${banks[j][1]})`);
      }
    }
  }
}

// Each argument is a [seed, episodes] stream. Checks every pair (including
// validation vs evaluation) as well as bank size validity.
export function assertDisjoint(train, held) {
  checkBanks([train, ...held]);
}

// Singular values of a row-major rows x cols matrix, largest first (one-sided Jacobi).
export function singularValues(data, rows, cols) {
  const c = Array.from({ length: cols }, (_, j) => Float64Array.from({ length: rows }, (_, i) => data[i * cols + j]));
  const dot = (a, b) => { let s = 0; for (let i = 0; i < rows; i++) s += a[i] * b[i]; return s; };
  for (let sweep = 0; sweep < 60; sweep++) {
    let off = 0;
    for (let p = 0; p < cols; p++) for (let q = p + 1; q < cols; q++) {
      const a = dot(c[p], c[p]), b = dot(c[q], c[q]), g = dot(c[p], c[q]);
      if (g === 0 || Math.abs(g) <= 1e-15 * Math.sqrt(a * b)) continue;
      off = Math.max(off, Math.abs(g) / Math.sqrt(a * b));
      const z = (b - a) / (2 * g);
      const t = (z >= 0 ? 1 : -1) / (Math.abs(z) + Math.sqrt(1 + z * z));
      const cs = 1 / Math.sqrt(1 + t * t), sn = cs * t;
      for (let i = 0; i < rows; i++) {
        const x = c[p][i], y = c[q][i];
        c[p][i] = cs * x - sn * y; c[q][i] = sn * x + cs * y;
      }
    }
    if (off < 1e-12) break;
  }
  return c.map((x) => Math.sqrt(dot(x, x))).sort((a, b) => b - a);
}

// Weights are float32, so anything below ~1e-6 of the largest is rounding.
export function matrixRank(data, rows, cols, tol = 1e-6) {
  const s = singularValues(data, rows, cols);
  return s.filter((v) => v > tol * s[0]).length;
}

// 95% Wilson score interval for k successes in n.
export function wilson(k, n, z = 1.96) {
  const p = k / n, d = 1 + z * z / n;
  const mid = (p + z * z / (2 * n)) / d;
  const half = z * Math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d;
  return [Math.max(0, mid - half), Math.min(1, mid + half)];
}

// Secondary geometry only. The legacy simulator tests the end point. Interpolate
// x and y to the crossing of the vertical plane z = HOOP.z.
export function offsetsAtRim(before, after) {
  if (!(before[2] > HOOP.z && after[2] <= HOOP.z)) throw new Error('Missing forward crossing');
  const t = (HOOP.z - before[2]) / (after[2] - before[2]);
  const x = before[0] + t * (after[0] - before[0]);
  const y = before[1] + t * (after[1] - before[1]);
  return {
    crossing: Math.hypot(x - HOOP.x, y - HOOP.y),
    end: Math.hypot(after[0] - HOOP.x, after[1] - HOOP.y),
    shift: Math.hypot(after[0] - x, after[1] - y),
  };
}

const distance = (p) => Math.hypot(p[0] - HOOP.x, p[1] - HOOP.y, p[2] - HOOP.z);
function releaseStats(ds) {
  if (!ds.length) return null;
  ds.sort((a, b) => a - b);
  const fromRange = ds.reduce((n, d) => n + Number(d >= SHOT_MIN_DIST), 0);
  return {
    median: quantileSorted(ds, 0.5),
    min: ds[0],
    max: ds.at(-1),
    fromRange,
    shareFromRange: fromRange / ds.length,
  };
}

// Count every start under the legacy vertical-target rule, including failures
// to pick up. Releases can exceed starts.
export function replay(policy, [base, n]) {
  if (!Number.isInteger(base) || !Number.isSafeInteger(n) || n <= 0 || n * DRAWS > 2 ** 32) {
    throw new Error('Expected an integer seed and a positive number of distinct starts');
  }
  const env = makeEnv(makeRng(0), 'legacy');
  const before = new Float64Array(3);
  const flyDistances = [], ballDistances = [];
  let flyDist, ballDist;
  // runEpisode calls the policy immediately before step. The last held
  // state of a made shot is the state on its release step, even after retries.
  function trace(obs, act) {
    before.set(env.ball.p);
    policy(obs, act);
    if (env.holding && act[3] < 0) {
      flyDist = distance(env.fly.p);
      ballDist = distance(before);
    }
  }
  const clearance = HOOP.r - BALL_R;
  let clean = 0, cleanFromRange = 0, endClean = 0, changed = 0;
  let absDelta = 0, maxDelta = 0, shift = 0;
  let makes = 0, releases = 0, pickups = 0, reward = 0;
  for (let e = 0; e < n; e++) {
    flyDist = ballDist = NaN;
    const r = runEpisode(env, trace, makeRng(startSeed(base, e)));
    if (r.scored) {
      if (!r.shots || !Number.isFinite(flyDist)) throw new Error('Score without a release');
      const offsets = offsetsAtRim(before, env.ball.p);
      const delta = Math.abs(offsets.crossing - offsets.end);
      const clear = offsets.crossing < clearance;
      const clearAtEnd = offsets.end < clearance;
      makes++;
      clean += Number(clear);
      cleanFromRange += Number(clear && flyDist >= SHOT_MIN_DIST);
      endClean += Number(clearAtEnd);
      changed += Number(clear !== clearAtEnd);
      absDelta += delta;
      maxDelta = Math.max(maxDelta, delta);
      shift += offsets.shift;
      flyDistances.push(flyDist);
      ballDistances.push(ballDist);
    }
    releases += r.shots;
    pickups += Number(r.pickup);
    reward += r.reward;
  }
  return {
    makes, starts: n, rate: makes / n, ci95: wilson(makes, n), releases,
    perRelease: releases ? makes / releases : null, pickups, meanReturn: reward / n,
    clean, cleanRate: clean / n, cleanCi95: wilson(clean, n), cleanFromRange, endClean, changed,
    meanAbsOffsetDelta: makes ? absDelta / makes : null, maxAbsOffsetDelta: makes ? maxDelta : null,
    meanXYShift: makes ? shift / makes : null,
    release: releaseStats(flyDistances), ballRelease: releaseStats(ballDistances),
  };
}
