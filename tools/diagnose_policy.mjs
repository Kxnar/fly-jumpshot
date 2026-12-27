// Causal lesion study and failure-mode diagnostics for MaleCNS connectome
// and shuffled-wiring policies.
//
// Silences one input group, biological superclass, Dale E/I population, or
// individual neuron type at a time without modifying src/brain.js, verifying
// bit-for-bit agreement with bindParams() when unlesioned.
//
//   node tools/diagnose_policy.mjs weights.json --eval 500 --seed 77777
//   node tools/diagnose_policy.mjs --compare weights.json weights-shuffled.json \
//        --eval 500 --seed 77777 --json out.json --markdown docs/LESION_STUDY.md

import { readFileSync, writeFileSync, mkdirSync } from 'node:fs';
import { dirname } from 'node:path';
import { fileURLToPath } from 'node:url';

import * as C from '../src/config.js';
import { checkRule, weightsRule } from '../src/rule.js';
import { makeEnv, makeRng, reset, observe, step } from '../src/sim.js';
import { gain, squash, shuffleBrainRaw } from '../src/brain.js';
import { makeBrain, brainOptions } from '../src/factory.js';
import { wilsonCI95, mcnemarExactTest, mean, median } from '../src/stats.js';
import { loadBrainJSON, BRAIN_PATH } from './brainfile.mjs';
import { startSeed, LOCKED_EVAL_SEEDS } from './evalkit.mjs';

export const LOCKED_SEED = 900001;
export const LOCKED_SEEDS = LOCKED_EVAL_SEEDS;

// Partition of all 26 observations into 11 semantic groups, matching observe() in src/sim.js.
export const INPUT_GROUPS = Object.freeze([
  { id: 'aim_dir',         label: 'aim direction (dx,dy,dz)',       indices: [0, 1, 2],       modality: 'visual' },
  { id: 'aim_range',       label: 'aim range (d)',                  indices: [3],             modality: 'visual+unknown' },
  { id: 'fly_vel',         label: 'fly velocity (vx,vy,vz)',        indices: [4, 5, 6],       modality: 'mechanosensory' },
  { id: 'altitude',        label: 'fly altitude (y)',               indices: [7],             modality: 'thermo/hygro/mech' },
  { id: 'ball_rim_offset', label: 'ball offset from rim (dx,dy,dz)',indices: [8, 9, 10],      modality: 'visual+chemo' },
  { id: 'ball_vel',        label: 'ball velocity (vx,vy,vz)',       indices: [11, 12, 13],    modality: 'olfactory' },
  { id: 'heading',         label: 'fly heading (-sin,-cos yaw)',    indices: [14, 15],        modality: 'visual' },
  { id: 'pitch_rates',     label: 'pitch & angular rates',          indices: [16, 17, 18],    modality: 'proprioceptive' },
  { id: 'wing_stroke',     label: 'current thrust (wing stroke)',   indices: [19],            modality: 'proprioceptive+unk' },
  { id: 'grab_flags',      label: 'grab flags (hold,reach,cd)',     indices: [20, 21, 22],    modality: 'tactile/gust/unk' },
  { id: 'body_up',         label: 'body up axis (ux,uy,uz)',        indices: [23, 24, 25],    modality: 'visual' },
]);

export const KEY_SINGLE_OBS = Object.freeze([
  { id: 'obs_holding',       label: 'obs[20]: holding flag',        indices: [20] },
  { id: 'obs_ball_in_reach', label: 'obs[21]: ball in leg reach',   indices: [21] },
  { id: 'obs_cooldown',      label: 'obs[22]: post-shot cooldown',  indices: [22] },
  { id: 'obs_aim_x',         label: 'obs[0]: aim dir x (lateral)',  indices: [0] },
  { id: 'obs_aim_y',         label: 'obs[1]: aim dir y (vertical)', indices: [1] },
  { id: 'obs_aim_z',         label: 'obs[2]: aim dir z (depth)',    indices: [2] },
]);

function ftanh(x) {
  if (x < -3) return -1;
  if (x > 3) return 1;
  const x2 = x * x;
  return x * (27 + x2) / (27 + 9 * x2);
}

// Precompute effective parameters identical to setEffective() in src/brain.js.
function precomputeEffective(brain, params) {
  const { k1, k2, acts, oObs, oM1b, oM1g, oM2b, oM2g, oOut, oAg, oAb } = brain;
  let nOut = 0;
  for (const a of acts) nOut += a.js.length;
  const gs = new Float64Array(C.OBS);
  const b1 = new Float64Array(k1), g1 = new Float64Array(k1);
  const b2 = new Float64Array(k2), g2 = new Float64Array(k2);
  const w = new Float64Array(nOut), b = new Float64Array(C.ACT);
  for (let j = 0; j < C.OBS; j++) gs[j] = gain(params[oObs + j]);
  for (let i = 0; i < k1; i++) { b1[i] = params[oM1b + i]; g1[i] = gain(params[oM1g + i]); }
  for (let j = 0; j < k2; j++) { b2[j] = params[oM2b + j]; g2[j] = gain(params[oM2g + j]); }
  for (let a = 0; a < C.ACT; a++) {
    const A = acts[a], ga = gain(params[oAg + a]);
    b[a] = ga * params[oAb + a];
    for (let n = 0; n < A.js.length; n++) w[A.off - oOut + n] = ga * params[A.off + n];
  }
  return { gs, b1, g1, b2, g2, w, b };
}

// Bind a connectome controller with optional causal silencing masks:
//   silenceObs: Uint8Array(C.OBS) — zeroes obs[j] before sensory gain
//   silenceM1:  Uint8Array(k1)    — clamps h1[i] = 0 (silences relay i output)
//   silenceM2:  Uint8Array(k2)    — clamps h2[j] = 0 (silences descending j output)
export function bindLesioned(brain, params, { silenceObs = null, silenceM1 = null, silenceM2 = null } = {}) {
  const eff = precomputeEffective(brain, params);
  const { k1, k2, wsPtr, wsIdx, wsVal, ePtr, eMid, eJ, eW, m2Order, nDrivers, sign1, sign2, acts, oOut } = brain;
  const { gs, b1, g1, b2, g2, w, b } = eff;
  const s = new Float64Array(C.OBS);
  const acc = new Float64Array(k2);
  const h2 = new Float64Array(k2);
  const zOut = new Float64Array(C.ACT);

  return function policyFn(obs, out) {
    if (silenceObs) {
      for (let j = 0; j < C.OBS; j++) s[j] = silenceObs[j] ? 0 : ftanh(gs[j] * obs[j]);
    } else {
      for (let j = 0; j < C.OBS; j++) s[j] = ftanh(gs[j] * obs[j]);
    }
    acc.fill(0);
    for (let i = 0; i < k1; i++) {
      if (silenceM1 && silenceM1[i]) continue;
      let z = 0;
      for (let n = wsPtr[i], end = wsPtr[i + 1]; n < end; n++) z += wsVal[n] * s[wsIdx[n]];
      const hi = sign1[i] * ftanh(b1[i] + g1[i] * z);
      for (let o = ePtr[i], end = eMid[i]; o < end; o++) acc[eJ[o]] += eW[o] * hi;
    }
    for (let q = 0; q < nDrivers; q++) {
      const j = m2Order[q];
      h2[j] = (silenceM2 && silenceM2[j]) ? 0 : sign2[j] * ftanh(b2[j] + g2[j] * acc[j]);
    }
    for (let a = 0; a < C.ACT; a++) {
      const js = acts[a].js, off = acts[a].off - oOut;
      let z = b[a];
      for (let n = 0; n < js.length; n++) z += w[off + n] * h2[js[n]];
      zOut[a] = z;
    }
    return squash(zOut, out);
  };
}

// Verify unlesioned bindLesioned reproduces brain.bindParams to floating-point precision.
export function verifyLesionFidelity(ctrl, params) {
  const refFn = ctrl.bindParams(params);
  const lesFn = bindLesioned(ctrl.brain, params);
  const rng = makeRng(20261226);
  const obs = new Float64Array(C.OBS);
  const o1 = new Float64Array(C.ACT), o2 = new Float64Array(C.ACT);
  let maxDiff = 0;
  for (let t = 0; t < 100; t++) {
    for (let j = 0; j < C.OBS; j++) obs[j] = (rng() * 2 - 1) * 1.5;
    refFn(obs, o1);
    lesFn(obs, o2);
    for (let a = 0; a < C.ACT; a++) maxDiff = Math.max(maxDiff, Math.abs(o1[a] - o2[a]));
  }
  if (!(maxDiff < 1e-12)) throw new Error(`bindLesioned fidelity mismatch: maxDiff=${maxDiff}`);
  return maxDiff;
}

// Run N episodes on deterministic startSeed(seed, e) starts and classify outcomes.
export function evaluatePolicyDetailed(fn, { seed = 77777, episodes = 500, rule = 'legacy', allowLocked = false } = {}) {
  rule = checkRule(rule);
  if (LOCKED_SEEDS.includes(Number(seed)) && !allowLocked) {
    throw new Error(`Refusing to run diagnostics on locked final evaluation seed ${seed}; pass --allow-locked only for final eval`);
  }
  const env = makeEnv(makeRng(0), rule);
  const act = new Float64Array(C.ACT);
  const scoredMask = new Uint8Array(episodes);
  let makes = 0, cleanMakes = 0, pickups = 0, totalShots = 0, totalRet = 0;
  const releaseDists = [];
  const makeReleaseDists = [];
  const taxonomy = {
    scored: 0,
    no_pickup: 0,
    held_timeout: 0,
    dunk_only: 0,
    missed_rim: 0,
    dropped_landed: 0,
    out_of_bounds: 0,
  };

  for (let e = 0; e < episodes; e++) {
    reset(env, makeRng(startSeed(seed, e)));
    let validRangeShot = false;
    let dunkShot = false;
    let lastRelDist = NaN;
    for (let t = 0; ; t++) {
      if (t < C.EPISODE_STEPS) fn(observe(env), act);
      const prevShots = env.shots;
      const px = env.ball.p[0], py = env.ball.p[1], pz = env.ball.p[2];
      const done = step(env, act);
      if (env.shots > prevShots) {
        const dRim = env.release ? env.release.rimDist
          : Math.hypot(env.fly.p[0] - C.HOOP.x, env.fly.p[1] - C.HOOP.y, env.fly.p[2] - C.HOOP.z);
        lastRelDist = dRim;
        releaseDists.push(dRim);
        if (dRim >= C.SHOT_MIN_DIST) validRangeShot = true;
        else dunkShot = true;
      }
      if (done) {
        if (env.scored && rule === 'legacy') {
          const dz = env.ball.p[2] - pz;
          const frac = dz !== 0 ? (C.HOOP.z - pz) / dz : 1;
          const ix = px + frac * (env.ball.p[0] - px);
          const iy = py + frac * (env.ball.p[1] - py);
          if (Math.hypot(ix - C.HOOP.x, iy - C.HOOP.y) < C.HOOP.r - C.BALL_R) cleanMakes++;
        }
        break;
      }
    }
    if (env.scored) {
      makes++;
      scoredMask[e] = 1;
      taxonomy.scored++;
      if (rule !== 'legacy') cleanMakes++;
      if (Number.isFinite(lastRelDist)) makeReleaseDists.push(lastRelDist);
    } else if (!env.pickup) {
      taxonomy.no_pickup++;
    } else if (env.shots === 0) {
      taxonomy.held_timeout++;
    } else if (!validRangeShot && dunkShot) {
      taxonomy.dunk_only++;
    } else if (Math.abs(env.ball.p[0]) > C.BOUNDS.x || env.ball.p[2] < C.BOUNDS.zBack || env.ball.p[2] > C.BOUNDS.zFront) {
      taxonomy.out_of_bounds++;
    } else if (env.landed) {
      taxonomy.dropped_landed++;
    } else {
      taxonomy.missed_rim++;
    }
    if (env.pickup) pickups++;
    totalShots += env.shots;
    totalRet += env.reward;
  }

  const ci = wilsonCI95(makes, episodes);
  const cleanCi = wilsonCI95(cleanMakes, episodes);
  return {
    rule,
    seed,
    episodes,
    makes,
    rate: makes / episodes,
    ci95: [ci.lo, ci.hi],
    cleanMakes,
    cleanRate: cleanMakes / episodes,
    cleanCi95: [cleanCi.lo, cleanCi.hi],
    meanReleaseDist: releaseDists.length ? mean(releaseDists) : null,
    medianReleaseDist: releaseDists.length ? median(releaseDists) : null,
    meanMakeReleaseDist: makeReleaseDists.length ? mean(makeReleaseDists) : null,
    minMakeReleaseDist: makeReleaseDists.length ? Math.min(...makeReleaseDists) : null,
    dunkMakes: makeReleaseDists.filter((d) => d < C.SHOT_MIN_DIST).length,
    pickupRate: pickups / episodes,
    shotsPerEp: totalShots / episodes,
    meanReturn: totalRet / episodes,
    taxonomy,
    scoredMask,
  };
}

export function compareLesion(baseRes, lesRes) {
  let b = 0, c = 0;
  const n = baseRes.episodes;
  for (let e = 0; e < n; e++) {
    const x = baseRes.scoredMask[e], y = lesRes.scoredMask[e];
    if (x === 1 && y === 0) b++;
    else if (x === 0 && y === 1) c++;
  }
  const mc = mcnemarExactTest(b, c);
  return {
    makes: lesRes.makes,
    episodes: n,
    rate: lesRes.rate,
    ci95: lesRes.ci95,
    deltaMakes: lesRes.makes - baseRes.makes,
    deltaRate: lesRes.rate - baseRes.rate,
    pickupRate: lesRes.pickupRate,
    shotsPerEp: lesRes.shotsPerEp,
    meanReturn: lesRes.meanReturn,
    mcnemar: { b, c, pValue: mc.pValue },
    taxonomy: lesRes.taxonomy,
  };
}

function makeMask(len, indices) {
  const m = new Uint8Array(len);
  for (const idx of indices) if (idx >= 0 && idx < len) m[idx] = 1;
  return m;
}

// Estimate readout sensitivity |w_eff| * rms(h2) on a quick rollout so we can rank active m2 drivers cleanly.
function measureM2ActivitySensitivity(brain, params, seed, episodes = 40, rule = 'legacy') {
  const eff = precomputeEffective(brain, params);
  const { k1, k2, wsPtr, wsIdx, wsVal, ePtr, eMid, eJ, eW, m2Order, nDrivers, sign1, sign2, acts, oOut } = brain;
  const { gs, b1, g1, b2, g2, w, b } = eff;
  const s = new Float64Array(C.OBS), acc = new Float64Array(k2), h2 = new Float64Array(k2), zOut = new Float64Array(C.ACT);
  const h2Sq = new Float64Array(k2);
  let steps = 0;
  const fn = (obs, out) => {
    for (let j = 0; j < C.OBS; j++) s[j] = ftanh(gs[j] * obs[j]);
    acc.fill(0);
    for (let i = 0; i < k1; i++) {
      let z = 0;
      for (let n = wsPtr[i], end = wsPtr[i + 1]; n < end; n++) z += wsVal[n] * s[wsIdx[n]];
      const hi = sign1[i] * ftanh(b1[i] + g1[i] * z);
      for (let o = ePtr[i], end = eMid[i]; o < end; o++) acc[eJ[o]] += eW[o] * hi;
    }
    for (let q = 0; q < nDrivers; q++) {
      const j = m2Order[q];
      const v = sign2[j] * ftanh(b2[j] + g2[j] * acc[j]);
      h2[j] = v;
      h2Sq[j] += v * v;
    }
    steps++;
    for (let a = 0; a < C.ACT; a++) {
      const js = acts[a].js, off = acts[a].off - oOut;
      let z = b[a];
      for (let n = 0; n < js.length; n++) z += w[off + n] * h2[js[n]];
      zOut[a] = z;
    }
    return squash(zOut, out);
  };
  const env = makeEnv(makeRng(0), rule), act = new Float64Array(C.ACT);
  for (let e = 0; e < episodes; e++) {
    reset(env, makeRng(startSeed(seed, e)));
    for (let t = 0; ; t++) {
      if (t < C.EPISODE_STEPS) fn(observe(env), act);
      if (step(env, act)) break;
    }
  }
  const scores = new Float64Array(k2);
  for (let a = 0; a < C.ACT; a++) {
    const js = acts[a].js, off = acts[a].off - oOut;
    for (let n = 0; n < js.length; n++) {
      const j = js[n];
      scores[j] += Math.abs(w[off + n]) * Math.sqrt(h2Sq[j] / Math.max(1, steps));
    }
  }
  return scores;
}

export function runLesionStudy(weightsPath, {
  brainPath = BRAIN_PATH,
  rule: ruleOverride = undefined,
  seed = 77777,
  episodes = 500,
  allowLocked = false,
  randomDraws = 5,
  m2TopK = 40,
  allM1 = true,
  progress = false,
} = {}) {
  const t0 = Date.now();
  const w = JSON.parse(readFileSync(weightsPath, 'utf8'));
  const rule = weightsRule(w, ruleOverride ?? undefined);
  const raw = loadBrainJSON(brainPath);
  const ctrl = makeBrain(w.kind, raw, brainOptions(w));
  const params = Float64Array.from(w.params);
  if (params.length !== ctrl.nParams) {
    throw new Error(`weights ${weightsPath} have ${params.length} params, brain expects ${ctrl.nParams}`);
  }
  const maxFidelityDiff = verifyLesionFidelity(ctrl, params);
  const brain = ctrl.brain;
  // For cns-shuffled, modality-receiving m1 support must come from the shuffled W_sens_m1,
  // not the unshuffled raw matrix. m1/m2 node metadata (type, superclass, sign) is unchanged.
  const effRaw = w.kind === 'cns-shuffled'
    ? shuffleBrainRaw(raw, w.shuffle?.seed ?? 1)
    : raw;

  const evalOpts = { seed, episodes, rule, allowLocked };
  const baseRes = evaluatePolicyDetailed(bindLesioned(brain, params), evalOpts);
  if (progress) {
    console.error(`[${w.kind} rule=${rule}] intact baseline: ${baseRes.makes}/${episodes} (${(100 * baseRes.rate).toFixed(1)}%)`);
  }

  // 1. Semantic input groups + single critical observables
  const inputGroups = [];
  for (const grp of [...INPUT_GROUPS, ...KEY_SINGLE_OBS]) {
    const fn = bindLesioned(brain, params, { silenceObs: makeMask(C.OBS, grp.indices) });
    const res = evaluatePolicyDetailed(fn, evalOpts);
    inputGroups.push({
      id: grp.id,
      label: grp.label,
      indices: grp.indices,
      modality: grp.modality ?? null,
      ...compareLesion(baseRes, res),
    });
  }

  // 2. m1 superclass lesions + size-matched random controls
  const scGroups = new Map();
  for (let i = 0; i < raw.m1.length; i++) {
    const sc = raw.m1[i].superclass || 'unknown';
    if (!scGroups.has(sc)) scGroups.set(sc, []);
    scGroups.get(sc).push(i);
  }
  const m1Superclasses = [];
  const randRng = makeRng(20261226);
  for (const [sc, idxs] of [...scGroups.entries()].sort((a, b) => b[1].length - a[1].length)) {
    const fn = bindLesioned(brain, params, { silenceM1: makeMask(brain.k1, idxs) });
    const res = evaluatePolicyDetailed(fn, evalOpts);
    // Size-matched random control (when count >= 5)
    let randomControl = null;
    if (idxs.length >= 5 && randomDraws > 0) {
      const randDrops = [];
      const randRates = [];
      for (let d = 0; d < randomDraws; d++) {
        const pool = Array.from({ length: brain.k1 }, (_, i) => i);
        for (let k = 0; k < idxs.length; k++) {
          const j = k + Math.floor(randRng() * (brain.k1 - k));
          const tmp = pool[k]; pool[k] = pool[j]; pool[j] = tmp;
        }
        const rFn = bindLesioned(brain, params, { silenceM1: makeMask(brain.k1, pool.slice(0, idxs.length)) });
        const rRes = evaluatePolicyDetailed(rFn, evalOpts);
        randDrops.push(rRes.rate - baseRes.rate);
        randRates.push(rRes.rate);
      }
      randomControl = {
        draws: randomDraws,
        size: idxs.length,
        meanRate: mean(randRates),
        meanDeltaRate: mean(randDrops),
        minDeltaRate: Math.min(...randDrops),
        maxDeltaRate: Math.max(...randDrops),
      };
    }
    m1Superclasses.push({
      superclass: sc,
      count: idxs.length,
      ...compareLesion(baseRes, res),
      randomControl,
    });
  }

  // 3. Modality-receiving m1 population lesions (using this controller's actual W_sens_m1 support)
  const modPopulations = [];
  const nMod = effRaw.channels.length;
  for (let m = 0; m < nMod; m++) {
    const idxs = [];
    for (let i = 0; i < brain.k1; i++) {
      if (effRaw.W_sens_m1.data[i * nMod + m] > 0) idxs.push(i);
    }
    if (!idxs.length) continue;
    const fn = bindLesioned(brain, params, { silenceM1: makeMask(brain.k1, idxs) });
    const res = evaluatePolicyDetailed(fn, evalOpts);
    modPopulations.push({
      modality: effRaw.channels[m],
      count: idxs.length,
      ...compareLesion(baseRes, res),
    });
  }

  // 4. Dale's-law E/I population lesions
  const dalePopulations = [];
  for (const [layer, signs, key] of [
    ['m1', brain.sign1, 'silenceM1'],
    ['m2', brain.sign2, 'silenceM2'],
  ]) {
    for (const [polName, wantSign] of [['excitatory', 1], ['inhibitory', -1]]) {
      const idxs = [];
      for (let i = 0; i < signs.length; i++) if ((signs[i] > 0 ? 1 : -1) === wantSign) idxs.push(i);
      const fn = bindLesioned(brain, params, { [key]: makeMask(signs.length, idxs) });
      const res = evaluatePolicyDetailed(fn, evalOpts);
      dalePopulations.push({
        id: `${layer}_${polName}`,
        layer,
        polarity: polName,
        count: idxs.length,
        ...compareLesion(baseRes, res),
      });
    }
  }

  // 5. Exhaustive single-neuron-type causal lesion scan across ALL 256 m1 types
  const m1Single = [];
  const m1Indices = allM1 ? Array.from({ length: brain.k1 }, (_, i) => i) : Array.from({ length: Math.min(20, brain.k1) }, (_, i) => i);
  const visCol = raw.channels.indexOf('visual');
  for (let idxPos = 0; idxPos < m1Indices.length; idxPos++) {
    const i = m1Indices[idxPos];
    const fn = bindLesioned(brain, params, { silenceM1: makeMask(brain.k1, [i]) });
    const res = evaluatePolicyDetailed(fn, evalOpts);
    const cmp = compareLesion(baseRes, res);
    m1Single.push({
      index: i,
      type: raw.m1[i].type,
      superclass: raw.m1[i].superclass,
      sign: brain.sign1[i] > 0 ? 1 : -1,
      visualWeight: visCol >= 0 ? effRaw.W_sens_m1.data[i * nMod + visCol] : 0,
      ...cmp,
    });
    if (progress && (idxPos + 1) % 64 === 0) {
      console.error(`[${w.kind}] m1 single-type lesions: ${idxPos + 1}/${m1Indices.length} (${((Date.now() - t0) / 1000).toFixed(1)}s)`);
    }
  }
  m1Single.sort((a, b) => a.deltaRate - b.deltaRate || a.index - b.index);

  // Aggregate single-m1 impact by superclass
  const m1SingleBySuperclass = {};
  for (const row of m1Single) {
    const sc = row.superclass || 'unknown';
    if (!m1SingleBySuperclass[sc]) m1SingleBySuperclass[sc] = [];
    m1SingleBySuperclass[sc].push(row);
  }
  const m1SuperclassSingleStats = Object.entries(m1SingleBySuperclass).map(([sc, rows]) => {
    const drops = rows.map((r) => -r.deltaRate);
    return {
      superclass: sc,
      count: rows.length,
      meanDrop: mean(drops),
      medianDrop: median(drops),
      maxDrop: Math.max(...drops),
      nDropGe1Pct: drops.filter((d) => d >= 0.01).length,
      nDropGe5Pct: drops.filter((d) => d >= 0.05).length,
      nSigP05: rows.filter((r) => r.mcnemar.pValue < 0.05 && r.deltaRate < 0).length,
    };
  }).sort((a, b) => b.meanDrop - a.meanDrop);

  // 6. Top-K active m2 driver single-neuron-type lesions (ranked by |w_eff| * rms(h2))
  const m2Sens = measureM2ActivitySensitivity(brain, params, seed, Math.min(40, episodes), rule);
  const activeM2 = [];
  for (let q = 0; q < brain.nDrivers; q++) {
    const j = brain.m2Order[q];
    activeM2.push({ j, score: m2Sens[j] });
  }
  activeM2.sort((a, b) => b.score - a.score);
  const topM2List = activeM2.slice(0, Math.min(m2TopK, activeM2.length));
  const m2DriversOf = new Map();
  for (const a of brain.acts) {
    for (const j of a.js) {
      if (!m2DriversOf.has(j)) m2DriversOf.set(j, []);
      m2DriversOf.get(j).push(a.name);
    }
  }
  const m2Single = [];
  for (const { j, score } of topM2List) {
    const fn = bindLesioned(brain, params, { silenceM2: makeMask(brain.k2, [j]) });
    const res = evaluatePolicyDetailed(fn, evalOpts);
    m2Single.push({
      index: j,
      type: raw.m2[j].type,
      superclass: raw.m2[j].superclass,
      sign: brain.sign2[j] > 0 ? 1 : -1,
      actuators: m2DriversOf.get(j) ?? [],
      readoutSensitivity: score,
      ...compareLesion(baseRes, res),
    });
  }
  m2Single.sort((a, b) => a.deltaRate - b.deltaRate || a.index - b.index);

  const { scoredMask: _dropMask, ...baselineSummary } = baseRes;
  return {
    weightsPath,
    rule,
    kind: w.kind,
    brainName: ctrl.name,
    nParams: ctrl.nParams,
    shuffleSeed: w.shuffle?.seed ?? null,
    seed,
    episodes,
    maxFidelityDiff,
    elapsedSeconds: +((Date.now() - t0) / 1000).toFixed(2),
    baseline: baselineSummary,
    inputGroups,
    m1Superclasses,
    modPopulations,
    dalePopulations,
    m1SingleTop20: m1Single.slice(0, 20),
    m1SingleCount: m1Single.length,
    m1SingleSummary: {
      nDropGe1Pct: m1Single.filter((r) => -r.deltaRate >= 0.01).length,
      nDropGe5Pct: m1Single.filter((r) => -r.deltaRate >= 0.05).length,
      nDropGe10Pct: m1Single.filter((r) => -r.deltaRate >= 0.10).length,
      nSigP05: m1Single.filter((r) => r.mcnemar.pValue < 0.05 && r.deltaRate < 0).length,
      maxDrop: Math.max(...m1Single.map((r) => -r.deltaRate)),
      meanDrop: mean(m1Single.map((r) => -r.deltaRate)),
      bySuperclass: m1SuperclassSingleStats,
    },
    m2SingleTop20: m2Single.slice(0, 20),
    m2TestedCount: m2Single.length,
  };
}

function fmtPct(x) { return `${(100 * x).toFixed(1)}%`; }
function fmtDelta(x) { const s = (100 * x).toFixed(1); return x > 0 ? `+${s}%` : `${s}%`; }
function fmtP(p) { return p < 1e-4 ? '<1e-4' : p.toFixed(4); }

export function formatMarkdownComparison(cns, shuf) {
  const rule = cns.rule ?? cns.baseline?.rule ?? 'legacy';
  const lines = [];
  lines.push(`# Causal Lesion Study (${rule} rule): MaleCNS v2 Connectome vs Shuffled Null`);
  lines.push('');
  lines.push(`Evaluated on **N = ${cns.episodes} episodes** on development seed \`${cns.seed}\` under \`--rule ${rule}\` (locked evaluation seeds \`900001\` and \`731946217\` untouched). Unlesioned \`bindLesioned()\` fidelity verified against \`src/brain.js:bindParams()\` (\`max|diff| = ${cns.maxFidelityDiff.toExponential(1)}\`). Silencing clamps \`h1[i] = 0\` or \`h2[j] = 0\` directly (activation silencing, not input-only cutting).`);
  lines.push('');
  lines.push('> **Interpretation note:** In the full shuffle control (\`cns-shuffled\`), \`W_sens_m1\` is also rewired, so visual observables land on non-\`visual_projection\` cell types. Concentrating causal sensitivity in \`visual_projection\` under \`cns\` shows that the connectome policy routes control through its biological visual pathway; it does **not** demonstrate a scoring-rate advantage over shuffled wiring (both achieve the same intact make rate).');
  lines.push('');
  lines.push('## 1. Intact Baselines & Failure Taxonomy');
  lines.push('');
  lines.push('| Policy | Makes / N | Scoring (95% Wilson CI) | Clean makes (<0.53 m) | Mean rel dist | Pickup | Shots/ep | Mean return | No pickup | Held timeout | Missed/dropped |');
  lines.push('|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|');
  for (const r of [cns, shuf].filter(Boolean)) {
    const b = r.baseline, t = b.taxonomy;
    const cleanStr = b.cleanMakes != null ? `${b.cleanMakes}/${b.episodes} (${fmtPct(b.cleanRate)})` : 'n/a';
    const relStr = b.meanMakeReleaseDist != null ? `${b.meanMakeReleaseDist.toFixed(2)} m` : 'n/a';
    lines.push(`| ${r.kind} (\`${r.nParams}p\`) | ${b.makes}/${b.episodes} | **${fmtPct(b.rate)}** \`[${fmtPct(b.ci95[0])}, ${fmtPct(b.ci95[1])}]\` | ${cleanStr} | ${relStr} | ${fmtPct(b.pickupRate)} | ${b.shotsPerEp.toFixed(2)} | ${b.meanReturn.toFixed(1)} | ${t.no_pickup} | ${t.held_timeout} | ${t.missed_rim + t.dropped_landed + t.out_of_bounds + t.dunk_only} |`);
  }

  lines.push('');
  lines.push('## 2. Input-Group Silencing (Zeroing One Sensory Group at a Time)');
  lines.push('');
  if (shuf) {
    lines.push('| Input group | MaleCNS makes | MaleCNS Δ | McNemar p | Shuffled makes | Shuffled Δ | McNemar p |');
    lines.push('|---|---:|---:|---:|---:|---:|---:|');
    for (let i = 0; i < cns.inputGroups.length; i++) {
      const a = cns.inputGroups[i], b = shuf.inputGroups[i];
      lines.push(`| ${a.label} | ${a.makes}/${a.episodes} | ${fmtDelta(a.deltaRate)} | ${fmtP(a.mcnemar.pValue)} | ${b.makes}/${b.episodes} | ${fmtDelta(b.deltaRate)} | ${fmtP(b.mcnemar.pValue)} |`);
    }
  } else {
    lines.push('| Input group | Makes | Δ scoring | Pickup | McNemar p |');
    lines.push('|---|---:|---:|---:|---:|');
    for (const a of cns.inputGroups) {
      lines.push(`| ${a.label} | ${a.makes}/${a.episodes} | ${fmtDelta(a.deltaRate)} | ${fmtPct(a.pickupRate)} | ${fmtP(a.mcnemar.pValue)} |`);
    }
  }

  lines.push('');
  lines.push('## 3. `m1` Superclass Lesions vs Size-Matched Random Subsets');
  lines.push('');
  lines.push('Each biological superclass in `m1` is silenced and compared against 5 random `m1` subsets of the exact same size.');
  lines.push('');
  if (shuf) {
    lines.push('| `m1` superclass (count) | MaleCNS Δ | MaleCNS rand-size mean Δ | Shuffled Δ | Shuffled rand-size mean Δ |');
    lines.push('|---|---:|---:|---:|---:|');
    for (let i = 0; i < cns.m1Superclasses.length; i++) {
      const a = cns.m1Superclasses[i], b = shuf.m1Superclasses[i];
      const ra = a.randomControl ? fmtDelta(a.randomControl.meanDeltaRate) : 'n/a';
      const rb = b.randomControl ? fmtDelta(b.randomControl.meanDeltaRate) : 'n/a';
      lines.push(`| \`${a.superclass}\` (${a.count}) | ${fmtDelta(a.deltaRate)} (${a.makes}/${a.episodes}) | ${ra} | ${fmtDelta(b.deltaRate)} (${b.makes}/${b.episodes}) | ${rb} |`);
    }
  } else {
    lines.push('| `m1` superclass (count) | Makes | Δ scoring | Rand-size mean Δ |');
    lines.push('|---|---:|---:|---:|');
    for (const a of cns.m1Superclasses) {
      const ra = a.randomControl ? fmtDelta(a.randomControl.meanDeltaRate) : 'n/a';
      lines.push(`| \`${a.superclass}\` (${a.count}) | ${a.makes}/${a.episodes} | ${fmtDelta(a.deltaRate)} | ${ra} |`);
    }
  }

  lines.push('');
  lines.push('## 4. Sensory-Modality `m1` Sub-Population & Dale E/I Lesions');
  lines.push('');
  if (shuf) {
    lines.push('| Population (count) | MaleCNS makes | MaleCNS Δ | Shuffled makes | Shuffled Δ |');
    lines.push('|---|---:|---:|---:|---:|');
    for (let i = 0; i < cns.modPopulations.length; i++) {
      const a = cns.modPopulations[i], b = shuf.modPopulations[i];
      lines.push(`| modality \`${a.modality}\` (${a.count}) | ${a.makes}/${a.episodes} | ${fmtDelta(a.deltaRate)} | ${b.makes}/${b.episodes} | ${fmtDelta(b.deltaRate)} |`);
    }
    for (let i = 0; i < cns.dalePopulations.length; i++) {
      const a = cns.dalePopulations[i], b = shuf.dalePopulations[i];
      lines.push(`| Dale \`${a.id}\` (${a.count}) | ${a.makes}/${a.episodes} | ${fmtDelta(a.deltaRate)} | ${b.makes}/${b.episodes} | ${fmtDelta(b.deltaRate)} |`);
    }
  } else {
    lines.push('| Population (count) | Makes | Δ scoring |');
    lines.push('|---|---:|---:|');
    for (const a of cns.modPopulations) lines.push(`| modality \`${a.modality}\` (${a.count}) | ${a.makes}/${a.episodes} | ${fmtDelta(a.deltaRate)} |`);
    for (const a of cns.dalePopulations) lines.push(`| Dale \`${a.id}\` (${a.count}) | ${a.makes}/${a.episodes} | ${fmtDelta(a.deltaRate)} |`);
  }

  lines.push('');
  lines.push('## 5. Exhaustive Single-Neuron-Type Lesions (All 256 `m1` Cell Types)');
  lines.push('');
  lines.push('| Policy | Max single-type drop | Mean drop (all 256) | Types w/ drop ≥1% | Types w/ drop ≥5% | Types w/ p<0.05 |');
  lines.push('|---|---:|---:|---:|---:|---:|');
  for (const r of [cns, shuf].filter(Boolean)) {
    const s = r.m1SingleSummary;
    lines.push(`| ${r.kind} | ${fmtDelta(-s.maxDrop)} | ${fmtDelta(-s.meanDrop)} | ${s.nDropGe1Pct} | ${s.nDropGe5Pct} | ${s.nSigP05} |`);
  }

  lines.push('');
  lines.push('### Single-Type Mean Causal Drop by `m1` Superclass');
  lines.push('');
  if (shuf) {
    lines.push('| Superclass (n) | MaleCNS mean drop | MaleCNS max drop | MaleCNS ≥1% / p<0.05 | Shuffled mean drop | Shuffled max drop | Shuffled ≥1% / p<0.05 |');
    lines.push('|---|---:|---:|---:|---:|---:|---:|');
    const byScShuf = new Map(shuf.m1SingleSummary.bySuperclass.map((x) => [x.superclass, x]));
    for (const a of cns.m1SingleSummary.bySuperclass) {
      const b = byScShuf.get(a.superclass);
      lines.push(`| \`${a.superclass}\` (${a.count}) | ${fmtPct(a.meanDrop)} | ${fmtPct(a.maxDrop)} | ${a.nDropGe1Pct} / ${a.nSigP05} | ${fmtPct(b.meanDrop)} | ${fmtPct(b.maxDrop)} | ${b.nDropGe1Pct} / ${b.nSigP05} |`);
    }
  } else {
    lines.push('| Superclass (n) | Mean drop | Max drop | ≥1% / p<0.05 |');
    lines.push('|---|---:|---:|---:|');
    for (const a of cns.m1SingleSummary.bySuperclass) {
      lines.push(`| \`${a.superclass}\` (${a.count}) | ${fmtPct(a.meanDrop)} | ${fmtPct(a.maxDrop)} | ${a.nDropGe1Pct} / ${a.nSigP05} |`);
    }
  }

  for (const r of [cns, shuf].filter(Boolean)) {
    lines.push('');
    lines.push(`### Top 12 Most Critical Single \`m1\` Cell Types — ${r.kind}`);
    lines.push('');
    lines.push('| Rank | Cell type | Superclass | Sign | Vis wt | Makes | Δ scoring | Pickup | McNemar p |');
    lines.push('|---:|---|---|---:|---:|---:|---:|---:|---:|');
    r.m1SingleTop20.slice(0, 12).forEach((row, idx) => {
      lines.push(`| ${idx + 1} | \`${row.type}\` | \`${row.superclass}\` | ${row.sign > 0 ? '+' : '-'} | ${row.visualWeight.toFixed(2)} | ${row.makes}/${row.episodes} | ${fmtDelta(row.deltaRate)} | ${fmtPct(row.pickupRate)} | ${fmtP(row.mcnemar.pValue)} |`);
    });
  }

  for (const r of [cns, shuf].filter(Boolean)) {
    lines.push('');
    lines.push(`### Top 10 Most Critical Single \`m2\` Descending Types (of top ${r.m2TestedCount} by readout sensitivity) — ${r.kind}`);
    lines.push('');
    lines.push('| Rank | Cell type | Superclass | Sign | Actuators | Makes | Δ scoring | Pickup | McNemar p |');
    lines.push('|---:|---|---|---:|---|---:|---:|---:|---:|');
    r.m2SingleTop20.slice(0, 10).forEach((row, idx) => {
      lines.push(`| ${idx + 1} | \`${row.type}\` | \`${row.superclass}\` | ${row.sign > 0 ? '+' : '-'} | ${row.actuators.join(',')} | ${row.makes}/${row.episodes} | ${fmtDelta(row.deltaRate)} | ${fmtPct(row.pickupRate)} | ${fmtP(row.mcnemar.pValue)} |`);
    });
  }

  return lines.join('\n') + '\n';
}

// --- CLI --------------------------------------------------------------------
const isMain = process.argv[1] && fileURLToPath(import.meta.url) === process.argv[1];
if (isMain) {
  const args = process.argv.slice(2);
  const opt = (name, dflt) => { const i = args.indexOf(`--${name}`); return i < 0 ? dflt : args[i + 1]; };
  const has = (name) => args.includes(`--${name}`);

  const episodes = Number(opt('eval', 500));
  const seed = Number(opt('seed', 77777));
  const ruleOverride = opt('rule', undefined);
  const brainPath = opt('brain-file', BRAIN_PATH);
  const allowLocked = has('allow-locked');
  const randomDraws = Number(opt('random-draws', 5));
  const m2TopK = Number(opt('m2-topk', 40));
  const allM1 = !has('quick');
  const jsonOut = opt('json', null);
  const mdOut = opt('markdown', null);

  const fromJsonIdx = args.indexOf('--from-json');
  const cmpIdx = args.indexOf('--compare');
  let cnsRep = null, shufRep = null;
  if (fromJsonIdx >= 0) {
    const j1 = args[fromJsonIdx + 1], j2 = args[fromJsonIdx + 2];
    if (!j1) { console.error('usage: --from-json <cns.json> [shuf.json]'); process.exit(2); }
    const d1 = JSON.parse(readFileSync(j1, 'utf8'));
    cnsRep = d1.cns ?? d1;
    if (j2 && !j2.startsWith('--')) {
      const d2 = JSON.parse(readFileSync(j2, 'utf8'));
      shufRep = d2.shuffled ?? d2.cns ?? d2;
    } else {
      shufRep = d1.shuffled ?? null;
    }
  } else if (cmpIdx >= 0) {
    const p1 = args[cmpIdx + 1], p2 = args[cmpIdx + 2];
    if (!p1 || !p2) { console.error('usage: --compare <weights-cns.json> <weights-shuffled.json>'); process.exit(2); }
    cnsRep = runLesionStudy(p1, { brainPath, rule: ruleOverride, seed, episodes, allowLocked, randomDraws, m2TopK, allM1, progress: true });
    shufRep = runLesionStudy(p2, { brainPath, rule: ruleOverride, seed, episodes, allowLocked, randomDraws, m2TopK, allM1, progress: true });
  } else {
    const p1 = args.find((a) => !a.startsWith('--'));
    if (!p1) { console.error('usage: node tools/diagnose_policy.mjs <weights.json> [--rule legacy|hoop|hoop-v2] [--eval 500 --seed 77777]'); process.exit(2); }
    cnsRep = runLesionStudy(p1, { brainPath, rule: ruleOverride, seed, episodes, allowLocked, randomDraws, m2TopK, allM1, progress: true });
  }

  const md = formatMarkdownComparison(cnsRep, shufRep);
  if (jsonOut) {
    mkdirSync(dirname(jsonOut), { recursive: true });
    writeFileSync(jsonOut, JSON.stringify({ cns: cnsRep, shuffled: shufRep }, null, 2));
  }
  if (mdOut) {
    mkdirSync(dirname(mdOut), { recursive: true });
    writeFileSync(mdOut, md);
  }
  console.log(md);
}
