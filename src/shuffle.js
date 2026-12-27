// Degree-, sign- and strength-preserving connectome nulls (Maslov-Sneppen).
//
// The null model for "does this particular MaleCNS wiring matter?". It keeps
// every quantity a reviewer could argue is "just" a statistic of the graph and
// destroys only *which* neuron talks to *which*:
//
//   swap (u1, v1, w1), (u2, v2, w2)  ->  (u1, v2, w1), (u2, v1, w2)
//
// rejected when u1 === u2, v1 === v2, (u1, v2) in E or (u2, v1) in E. Weights
// travel with their source row, so every swap preserves EXACTLY:
//   * each row's out-degree and each column's in-degree,
//   * each row's multiset of outgoing weights (hence its out-strength),
//   * the global weight multiset.
//
// On a parsed brain*.json (`{ shape: [rows, cols], data: flat row-major }` for
// W_sens_m1 [k1 x nMod], W_m1_m2 [k1 x k2], W_m2_motor [k2 x nDom]) we add
// constraints so the null also preserves what src/brain.js actually USES:
//
//   W_m1_m2    swaps only between edges of the same class (sign(m1), kept-by-
//              top-EDGE_K): every m2 keeps its exact excitatory AND inhibitory
//              input counts on the dense graph AND on the pruned graph the
//              controller runs. Edges tied in weight across the EDGE_K cut are
//              frozen, and a guard replicating compileBrain's selection-sort
//              tie-break rejects any swap that would change which tied edge is
//              kept -- exact under both the current (selection-sort) and the
//              stable (weight, index) tie-break conventions.
//   W_sens_m1  swaps only between m1 of the same sign: every m1 keeps its
//              modality count and its input strength; every modality keeps its
//              excitatory and inhibitory fan-out.
//   W_m2_motor swaps only between m2 of the same sign, and only if the number
//              of m2 driving an actuator's domain UNION (push = hl u ml) is
//              unchanged. Every domain keeps its driver count (wm/fl/hl/ml/...)
//              split by sign, |hl u ml| is exact, so nParams and every
//              actuator's excitatory/inhibitory driver count are identical.
//
// Neuron identities, polarities (Dale's law sign1/sign2), shapes and all
// non-matrix metadata are untouched. This module does no I/O.
//
// Note on uniformity: proposals are symmetric (e1 uniform over swappable edges,
// e2 uniform within e1's class; classes are a function of (row, weight) and are
// invariant under swaps) and every acceptance rule is a predicate on the state
// that both endpoints of a swap satisfy, so the chain's stationary distribution
// is uniform over the constrained graphs reachable by swaps.

import { EDGE_K } from './brain.js';

// ---------------------------------------------------------------------------
// deterministic PRNG

export function mulberry32(seed) {
  let a = seed >>> 0;
  return function rng() {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

// Independent 32-bit stream per (seed, label), so e.g. W_m1_m2 gets the SAME
// shuffle in 'full' and 'internal-only' mode for the same seed (nested nulls).
export function deriveSeed(seed, label) {
  let h = 0x811c9dc5 ^ (seed >>> 0);
  h = Math.imul(h ^ Math.floor(seed / 4294967296), 0x01000193) >>> 0;
  for (let i = 0; i < label.length; i++) h = Math.imul(h ^ label.charCodeAt(i), 0x01000193) >>> 0;
  // final avalanche (murmur3 fmix32)
  h ^= h >>> 16; h = Math.imul(h, 0x85ebca6b) >>> 0;
  h ^= h >>> 13; h = Math.imul(h, 0xc2b2ae35) >>> 0;
  h ^= h >>> 16;
  return h >>> 0;
}

const isMat = (m) => m && typeof m === 'object' && Array.isArray(m.shape) && m.data && m.data.length !== undefined;

// ---------------------------------------------------------------------------
// generic constrained bipartite Maslov-Sneppen shuffle
//
// mat      flat row-major data (array / typed array) or { shape, data }
// opts.swapFactor   attempted swaps = swapFactor * |E|           (default 20)
// opts.edgeClass    (row, col, w) -> integer class, or null = frozen edge.
//                   Must depend only on (row, w): swaps keep both.  (default 0)
// opts.colGroups    [[col, ...], ...] column unions whose number of covering
//                   rows ("rows with >= 1 edge into the group") is preserved
// opts.rowStratum   per-row label; a swap that moves group coverage between
//                   two rows requires equal labels (default: same class implies it)
// opts.postSwapCheck(state, u1, u2) -> bool; called with the swap applied,
//                   returning false reverts it (used for the top-K tie guard)
// Returns { matrix, stats } with matrix in the same container as `mat`.
export function shuffleBipartiteMatrix(mat, rows, cols, rng, opts = {}) {
  const src = isMat(mat) ? mat.data : mat;
  if (isMat(mat) && (mat.shape[0] !== rows || mat.shape[1] !== cols)) {
    throw new Error(`shuffleBipartiteMatrix: shape [${mat.shape}] != [${rows}, ${cols}]`);
  }
  if (src.length !== rows * cols) throw new Error(`shuffleBipartiteMatrix: data length ${src.length} != ${rows}*${cols}`);
  if (typeof rng !== 'function') throw new Error('shuffleBipartiteMatrix: rng must be a function');
  const swapFactor = opts.swapFactor ?? 20;
  const edgeClass = opts.edgeClass ?? (() => 0);
  const colGroups = (opts.colGroups ?? []).filter((g) => g.length > 0);
  const rowStratum = opts.rowStratum ?? null;

  // edge list
  const eu = [], ev = [], ew = [];
  for (let r = 0; r < rows; r++) {
    for (let c = 0; c < cols; c++) {
      const w = src[r * cols + c];
      if (w < 0) throw new Error(`shuffleBipartiteMatrix: negative weight at (${r}, ${c}); polarity belongs on the neuron`);
      if (w > 0) { eu.push(r); ev.push(c); ew.push(w); }
    }
  }
  const E = eu.length;
  const edgeAt = new Int32Array(rows * cols).fill(-1);
  for (let e = 0; e < E; e++) edgeAt[eu[e] * cols + ev[e]] = e;
  const origCol = Int32Array.from(ev);

  // classes
  const cls = new Int32Array(E);
  const byClass = new Map();
  let frozen = 0;
  for (let e = 0; e < E; e++) {
    const k = edgeClass(eu[e], ev[e], ew[e]);
    if (k === null || k === undefined) { cls[e] = -1; frozen++; continue; }
    if (!Number.isInteger(k) || k < 0) throw new Error('shuffleBipartiteMatrix: edgeClass must return a non-negative integer or null');
    cls[e] = k;
    if (!byClass.has(k)) byClass.set(k, []);
    byClass.get(k).push(e);
  }
  const swappable = [];
  for (const list of byClass.values()) for (const e of list) swappable.push(e);
  const classList = new Map([...byClass].map(([k, l]) => [k, Int32Array.from(l)]));

  // expected overlap with the original under a configuration-model
  // approximation of the constrained null: frozen edges always overlap; a
  // class-c edge (u, v) survives with p ~= min(1, d_c(u) d_c(v) / E_c).
  let expected = frozen;
  for (const list of classList.values()) {
    const du = new Map(), dv = new Map();
    for (const e of list) { du.set(eu[e], (du.get(eu[e]) ?? 0) + 1); dv.set(ev[e], (dv.get(ev[e]) ?? 0) + 1); }
    for (const e of list) expected += Math.min(1, (du.get(eu[e]) * dv.get(ev[e])) / list.length);
  }

  // group coverage bookkeeping: gCnt[g][r] = edges of row r into group g
  const colInGroup = colGroups.map((g) => { const s = new Uint8Array(cols); for (const c of g) s[c] = 1; return s; });
  const gCnt = colGroups.map(() => new Int32Array(rows));
  for (let e = 0; e < E; e++) for (let g = 0; g < colGroups.length; g++) if (colInGroup[g][ev[e]]) gCnt[g][eu[e]]++;

  const state = { rows, cols, eu, ev, ew, edgeAt, E };
  const attempts = Math.round(swapFactor * E);
  let accepted = 0, rejCollision = 0, rejGroup = 0, rejGuard = 0;
  const nSw = swappable.length;

  for (let t = 0; t < attempts && nSw > 1; t++) {
    const e1 = swappable[Math.floor(rng() * nSw)];
    const list = classList.get(cls[e1]);
    const e2 = list[Math.floor(rng() * list.length)];
    const u1 = eu[e1], v1 = ev[e1], u2 = eu[e2], v2 = ev[e2];
    if (u1 === u2 || v1 === v2 || edgeAt[u1 * cols + v2] >= 0 || edgeAt[u2 * cols + v1] >= 0) { rejCollision++; continue; }

    // group coverage: u1 loses v1 / gains v2, u2 loses v2 / gains v1
    let groupOk = true;
    for (let g = 0; g < colGroups.length && groupOk; g++) {
      const inG = colInGroup[g];
      const d = inG[v2] - inG[v1];
      if (d === 0) continue;
      const a0 = gCnt[g][u1] > 0 ? 1 : 0, a1 = gCnt[g][u1] + d > 0 ? 1 : 0;
      const b0 = gCnt[g][u2] > 0 ? 1 : 0, b1 = gCnt[g][u2] - d > 0 ? 1 : 0;
      const da = a1 - a0, db = b1 - b0;
      if (da + db !== 0) groupOk = false;
      else if (da !== 0 && rowStratum && rowStratum[u1] !== rowStratum[u2]) groupOk = false;
    }
    if (!groupOk) { rejGroup++; continue; }

    // apply
    edgeAt[u1 * cols + v1] = -1; edgeAt[u2 * cols + v2] = -1;
    edgeAt[u1 * cols + v2] = e1; edgeAt[u2 * cols + v1] = e2;
    ev[e1] = v2; ev[e2] = v1;
    if (opts.postSwapCheck && !opts.postSwapCheck(state, u1, u2)) {
      edgeAt[u1 * cols + v2] = -1; edgeAt[u2 * cols + v1] = -1;
      edgeAt[u1 * cols + v1] = e1; edgeAt[u2 * cols + v2] = e2;
      ev[e1] = v1; ev[e2] = v2;
      rejGuard++;
      continue;
    }
    for (let g = 0; g < colGroups.length; g++) {
      const inG = colInGroup[g];
      const d = inG[v2] - inG[v1];
      gCnt[g][u1] += d; gCnt[g][u2] -= d;
    }
    accepted++;
  }

  const data = new Array(rows * cols).fill(0);
  let overlap = 0;
  for (let e = 0; e < E; e++) {
    data[eu[e] * cols + ev[e]] = ew[e];
    if (ev[e] === origCol[e]) overlap++;
  }
  // a swapped edge may land back on an originally occupied (row, col) pair
  // held by a different edge of the same row only if the row's columns
  // coincide; count overlap on the (row, col) support, which is what matters.
  let supportOverlap = 0;
  for (let i = 0; i < data.length; i++) if (data[i] > 0 && src[i] > 0) supportOverlap++;

  const stats = {
    edges: E,
    swappableEdges: nSw,
    frozenEdges: frozen,
    classes: classList.size,
    swapFactor,
    swapsAttempted: nSw > 1 ? attempts : 0,
    swapsAccepted: accepted,
    acceptanceRate: nSw > 1 && attempts > 0 ? accepted / attempts : 0,
    rejectedCollision: rejCollision,
    rejectedGroup: rejGroup,
    rejectedGuard: rejGuard,
    edgeOverlapFrac: E ? supportOverlap / E : 0,
    edgeIdentityStayFrac: E ? overlap / E : 0,
    expectedRandomOverlap: E ? expected / E : 0,
  };
  const matrix = isMat(mat) ? { ...mat, shape: [rows, cols], data } : data;
  return { matrix, stats };
}

// ---------------------------------------------------------------------------
// top-EDGE_K bookkeeping for W_m1_m2 (float32, exactly as compileBrain sees it)

// Per row: positive float32 weights sorted descending, the cut value t, the
// number L of strictly-greater (always kept) edges and whether ties straddle.
function topKRowInfo(data, i, k2, K) {
  const vals = [];
  for (let j = 0; j < k2; j++) { const v = Math.fround(data[i * k2 + j]); if (v > 0) vals.push(v); }
  vals.sort((a, b) => b - a);
  if (vals.length <= K) return { nz: vals.length, straddle: false, t: -Infinity, L: vals.length };
  const t = vals[K - 1];
  const straddle = vals[K] === t;
  let L = 0;
  while (L < vals.length && vals[L] > t) L++;
  return { nz: vals.length, straddle, t, L };
}

// Exact replica of compileBrain's selection sort (src/brain.js): returns the
// set of kept column indices of row i. Used by tests to prove the replica.
export function selectionSortKept(rowVals, K) {
  const cand = [];
  for (let j = 0; j < rowVals.length; j++) if (rowVals[j] > 0) cand.push(j);
  const take = Math.min(K, cand.length);
  for (let a = 0; a < take; a++) {
    let best = a;
    for (let b = a + 1; b < cand.length; b++) if (rowVals[cand[b]] > rowVals[cand[best]]) best = b;
    const t = cand[a]; cand[a] = cand[best]; cand[best] = t;
  }
  return cand.slice(0, take).sort((x, y) => x - y);
}

// Stable convention (weight desc, column asc), as on feat/cns-scoring-pass1.
export function stableSortKept(rowVals, K) {
  const idx = [];
  for (let j = 0; j < rowVals.length; j++) if (rowVals[j] > 0) idx.push(j);
  idx.sort((a, b) => (rowVals[b] - rowVals[a]) || (a - b));
  return idx.slice(0, K).sort((x, y) => x - y);
}

// Fast O(cols + K) replica of the selection sort's effect on the tied edges
// of one straddling row, given the live edge state. Phase 1 selects the L
// strictly-greater edges (first occurrence of the max in current order, then a
// swap); phase 2 keeps the K-L tied edges that come first in the order left
// behind, because a phase-2 swap never reorders the remaining tied edges.
function makeTieGuard(info, state0, K) {
  const { cols, eu, ew } = state0;
  const pos = new Int32Array(state0.E);
  const rowPlan = new Map();
  // bigs per straddling row, sorted by value desc
  const bigs = new Map(), tied = new Map();
  for (let e = 0; e < state0.E; e++) {
    const I = info[eu[e]];
    if (!I.straddle) continue;
    const v = Math.fround(ew[e]);
    const m = v > I.t ? bigs : (v === I.t ? tied : null);
    if (!m) continue;
    if (!m.has(eu[e])) m.set(eu[e], []);
    m.get(eu[e]).push(e);
  }
  for (const [i, list] of bigs) list.sort((a, b) => Math.fround(ew[b]) - Math.fround(ew[a]));

  function keptTied(state, i) {
    const arr = [];
    const base = i * cols;
    for (let c = 0; c < cols; c++) { const e = state.edgeAt[base + c]; if (e >= 0) { pos[e] = arr.length; arr.push(e); } }
    const B = bigs.get(i) ?? [];
    const sel = new Uint8Array(B.length);
    let p = 0;
    for (let a = 0; a < B.length; a++) {
      while (sel[p]) p++;
      const v = Math.fround(ew[B[p]]);
      let best = -1, bestPos = Infinity;
      for (let q = p; q < B.length && Math.fround(ew[B[q]]) === v; q++) {
        if (!sel[q] && pos[B[q]] < bestPos) { bestPos = pos[B[q]]; best = q; }
      }
      sel[best] = 1;
      const eb = B[best], ea = arr[a];
      arr[a] = eb; arr[bestPos] = ea; pos[eb] = a; pos[ea] = bestPos;
    }
    const T = (tied.get(i) ?? []).slice().sort((x, y) => pos[x] - pos[y]);
    return T.slice(0, K - B.length);
  }

  const orig = new Map();
  for (const i of tied.keys()) {
    const set = new Set(keptTied(state0, i));
    orig.set(i, set);
    rowPlan.set(i, true);
  }
  const ok = (state, i) => {
    if (!rowPlan.has(i)) return true;
    const want = orig.get(i);
    const got = keptTied(state, i);
    for (const e of got) if (!want.has(e)) return false;
    return true;
  };
  return { check: (state, u1, u2) => ok(state, u1) && ok(state, u2), orig };
}

// ---------------------------------------------------------------------------
// brain-level null

export const ACTUATOR_DOMAIN_GROUPS = [['wm'], ['fl'], ['hl', 'ml']];
export const SHUFFLE_MODES = ['full', 'internal-only'];
const signOf = (n) => (n.sign < 0 ? -1 : 1);

function shuffleM1M2(raw, seed, o) {
  const M = raw.W_m1_m2;
  const [k1, k2] = M.shape;
  const K = o.edgeK;
  const sign1 = raw.m1.map(signOf);
  const info = Array.from({ length: k1 }, (_, i) => topKRowInfo(M.data, i, k2, K));
  const edgeClass = (r, c, w) => {
    const I = info[r];
    const v = Math.fround(w);
    let kept = 1;
    if (o.preserveTopK && I.nz > K) {
      if (I.straddle && v === I.t) return null;          // tied across the cut: frozen
      kept = v >= I.t ? 1 : 0;
    }
    const s = o.groupBySign && sign1[r] < 0 ? 1 : 0;
    return s * 2 + kept;
  };
  // the guard needs the initial edge state; build it lazily on first call
  let guard = null;
  const postSwapCheck = o.preserveTopK && o.tieGuard
    ? (state, u1, u2) => {
      if (!guard) throw new Error('tie guard not initialised');
      return guard.check(state, u1, u2);
    }
    : undefined;
  // initialise the guard from the unshuffled state
  if (postSwapCheck) {
    const eu = [], ew = [];
    const edgeAt = new Int32Array(k1 * k2).fill(-1);
    for (let r = 0; r < k1; r++) for (let c = 0; c < k2; c++) {
      const w = M.data[r * k2 + c];
      if (w > 0) { edgeAt[r * k2 + c] = eu.length; eu.push(r); ew.push(w); }
    }
    guard = makeTieGuard(info, { cols: k2, eu, ew, edgeAt, E: eu.length }, K);
  }
  const res = shuffleBipartiteMatrix(M, k1, k2, mulberry32(deriveSeed(seed, 'W_m1_m2')), {
    swapFactor: o.swapFactor, edgeClass, postSwapCheck,
  });
  res.stats.straddlingRows = info.filter((I) => I.straddle).length;
  res.stats.edgeK = K;
  let saturated = 0;
  for (let j = 0; j < k2; j++) { let d = 0; for (let i = 0; i < k1; i++) if (M.data[i * k2 + j] > 0) d++; if (d === k1) saturated++; }
  res.stats.saturatedColumns = saturated;   // contacted by every m1: unrewirable
  return res;
}

function shuffleSens(raw, seed, o) {
  const S = raw.W_sens_m1;
  const [k1, nMod] = S.shape;
  const sign1 = raw.m1.map(signOf);
  return shuffleBipartiteMatrix(S, k1, nMod, mulberry32(deriveSeed(seed, 'W_sens_m1')), {
    swapFactor: o.swapFactor,
    edgeClass: (r) => (o.groupBySign && sign1[r] < 0 ? 1 : 0),
  });
}

function shuffleMotor(raw, seed, o) {
  const W = raw.W_m2_motor;
  const [k2, nDom] = W.shape;
  const sign2 = raw.m2.map(signOf);
  const colGroups = o.preserveActuatorUnion
    ? o.actuatorDomainGroups
      .map((g) => g.map((d) => raw.motorDomains.indexOf(d)).filter((c) => c >= 0))
      .filter((g) => g.length > 1)
    : [];
  return shuffleBipartiteMatrix(W, k2, nDom, mulberry32(deriveSeed(seed, 'W_m2_motor')), {
    swapFactor: o.swapFactor,
    edgeClass: (r) => (o.groupBySign && sign2[r] < 0 ? 1 : 0),
    colGroups,
    rowStratum: sign2,
  });
}

// raw    parsed brain*.json (not mutated)
// seed   integer shuffle seed
// opts.mode       'full' (default): W_sens_m1, W_m1_m2 and W_m2_motor;
//                 'internal-only': W_m1_m2 only, periphery kept real
// opts.swapFactor attempted swaps per edge (default 20)
// opts.edgeK, opts.groupBySign, opts.preserveTopK, opts.tieGuard,
// opts.preserveActuatorUnion, opts.actuatorDomainGroups -- see header
export function shuffleBrainRaw(raw, seed, opts = {}) {
  if (!Number.isInteger(seed)) throw new Error(`shuffleBrainRaw: seed must be an integer (got ${seed})`);
  const o = {
    mode: opts.mode ?? 'full',
    swapFactor: opts.swapFactor ?? 20,
    edgeK: opts.edgeK ?? EDGE_K,
    groupBySign: opts.groupBySign ?? true,
    preserveTopK: opts.preserveTopK ?? true,
    tieGuard: opts.tieGuard ?? true,
    preserveActuatorUnion: opts.preserveActuatorUnion ?? true,
    actuatorDomainGroups: opts.actuatorDomainGroups ?? ACTUATOR_DOMAIN_GROUPS,
  };
  if (!SHUFFLE_MODES.includes(o.mode)) throw new Error(`shuffleBrainRaw: unknown mode '${o.mode}' (expected ${SHUFFLE_MODES.join(', ')})`);
  for (const k of ['W_sens_m1', 'W_m1_m2', 'W_m2_motor']) if (!isMat(raw[k])) throw new Error(`shuffleBrainRaw: raw.${k} must be { shape, data }`);
  if (raw.m1.length !== raw.W_m1_m2.shape[0] || raw.m2.length !== raw.W_m1_m2.shape[1]) throw new Error('shuffleBrainRaw: m1/m2 lengths disagree with W_m1_m2');

  const out = structuredClone(raw);
  const matrices = {};
  const m = shuffleM1M2(raw, seed, o);
  out.W_m1_m2 = m.matrix; matrices.W_m1_m2 = m.stats;
  if (o.mode === 'full') {
    const s = shuffleSens(raw, seed, o);
    out.W_sens_m1 = s.matrix; matrices.W_sens_m1 = s.stats;
    const w = shuffleMotor(raw, seed, o);
    out.W_m2_motor = w.matrix; matrices.W_m2_motor = w.stats;
  }
  out.meta = { ...(out.meta ?? {}) };
  out.meta.shuffled = {
    mode: o.mode,
    seed,
    method: 'Maslov-Sneppen bipartite edge swaps, weights follow source row',
    swapFactor: o.swapFactor,
    edgeK: o.edgeK,
    groupBySign: o.groupBySign,
    preserveTopK: o.preserveTopK,
    tieGuard: o.tieGuard,
    preserveActuatorUnion: o.preserveActuatorUnion,
    actuatorDomainGroups: o.actuatorDomainGroups,
    matrices,
  };
  return out;
}

// ---------------------------------------------------------------------------
// invariant verifier

function degrees(M) {
  const [r, c] = M.shape;
  const row = new Int32Array(r), col = new Int32Array(c);
  for (let i = 0; i < r; i++) for (let j = 0; j < c; j++) if (M.data[i * c + j] > 0) { row[i]++; col[j]++; }
  return { row, col };
}
function colDegBySign(M, rowSign) {
  const [r, c] = M.shape;
  const pos = new Int32Array(c), neg = new Int32Array(c);
  for (let i = 0; i < r; i++) for (let j = 0; j < c; j++) if (M.data[i * c + j] > 0) (rowSign[i] < 0 ? neg : pos)[j]++;
  return { pos, neg };
}
const eqArr = (a, b) => a.length === b.length && a.every((x, i) => x === b[i]);
function rowMultisetDiff(A, B) {
  const [r, c] = A.shape;
  let maxW = 0, maxS = 0;
  for (let i = 0; i < r; i++) {
    const a = [], b = [];
    let sa = 0, sb = 0;
    for (let j = 0; j < c; j++) {
      const x = A.data[i * c + j], y = B.data[i * c + j];
      if (x > 0) { a.push(x); sa += x; }
      if (y > 0) { b.push(y); sb += y; }
    }
    if (a.length !== b.length) return { maxWeightDiff: Infinity, maxRowStrengthDiff: Infinity };
    a.sort((p, q) => p - q); b.sort((p, q) => p - q);
    for (let k = 0; k < a.length; k++) maxW = Math.max(maxW, Math.abs(a[k] - b[k]));
    maxS = Math.max(maxS, Math.abs(sa - sb));
  }
  return { maxWeightDiff: maxW, maxRowStrengthDiff: maxS };
}
function globalMultisetDiff(A, B) {
  const a = Array.from(A.data).filter((x) => x > 0).sort((p, q) => p - q);
  const b = Array.from(B.data).filter((x) => x > 0).sort((p, q) => p - q);
  if (a.length !== b.length) return Infinity;
  let m = 0;
  for (let k = 0; k < a.length; k++) m = Math.max(m, Math.abs(a[k] - b[k]));
  return m;
}
function supportOverlap(A, B) {
  let n = 0, both = 0;
  for (let i = 0; i < A.data.length; i++) if (A.data[i] > 0) { n++; if (B.data[i] > 0) both++; }
  return n ? both / n : 0;
}
// per-m2 kept excitatory / inhibitory in-degree on the top-K pruned graph
function prunedInDegBySign(raw, K, picker) {
  const M = raw.W_m1_m2;
  const [k1, k2] = M.shape;
  const pos = new Int32Array(k2), neg = new Int32Array(k2);
  const row = new Float32Array(k2);
  for (let i = 0; i < k1; i++) {
    for (let j = 0; j < k2; j++) row[j] = M.data[i * k2 + j];
    for (const j of picker(row, K)) (raw.m1[i].sign < 0 ? neg : pos)[j]++;
  }
  return { pos, neg };
}

// opts.compile   compileBrain (optional; enables compiled-controller checks)
// opts.mode      expected mode (default: shufRaw.meta.shuffled.mode)
// opts.overlapTol  allowed excess of observed over expected overlap (0.10)
// opts.throw     throw an Error listing failed checks
export function verifyShuffleInvariants(origRaw, shufRaw, opts = {}) {
  const checks = [];
  const metrics = { matrices: {} };
  const add = (name, ok, detail = '') => { checks.push({ name, ok: !!ok, detail: String(detail) }); };
  const sm = shufRaw.meta?.shuffled ?? {};
  const mode = opts.mode ?? sm.mode ?? 'full';
  const K = opts.edgeK ?? sm.edgeK ?? EDGE_K;
  const tol = opts.overlapTol ?? 0.10;
  const shuffledNames = mode === 'full' ? ['W_sens_m1', 'W_m1_m2', 'W_m2_motor'] : ['W_m1_m2'];
  const fixedNames = ['W_sens_m1', 'W_m1_m2', 'W_m2_motor'].filter((n) => !shuffledNames.includes(n));

  // structure and identities
  add('channels identical', JSON.stringify(origRaw.channels) === JSON.stringify(shufRaw.channels));
  add('motorDomains identical', JSON.stringify(origRaw.motorDomains) === JSON.stringify(shufRaw.motorDomains));
  add('m1/m2 neuron identities identical',
    origRaw.m1.length === shufRaw.m1.length && origRaw.m2.length === shufRaw.m2.length &&
    origRaw.m1.every((n, i) => n.type === shufRaw.m1[i].type) && origRaw.m2.every((n, i) => n.type === shufRaw.m2[i].type));
  const s1o = origRaw.m1.map(signOf), s1s = shufRaw.m1.map(signOf);
  const s2o = origRaw.m2.map(signOf), s2s = shufRaw.m2.map(signOf);
  let maxSignDiff = 0;
  s1o.forEach((s, i) => { maxSignDiff = Math.max(maxSignDiff, Math.abs(s - s1s[i])); });
  s2o.forEach((s, i) => { maxSignDiff = Math.max(maxSignDiff, Math.abs(s - s2s[i])); });
  metrics.maxSignDiff = maxSignDiff;
  add('Dale signs sign1/sign2 identical', maxSignDiff === 0, `maxSignDiff=${maxSignDiff}`);

  for (const name of ['W_sens_m1', 'W_m1_m2', 'W_m2_motor']) {
    const A = origRaw[name], B = shufRaw[name];
    add(`${name} shape identical`, eqArr(A.shape, B.shape) && A.data.length === B.data.length, `${A.shape} vs ${B.shape}`);
    if (!eqArr(A.shape, B.shape)) continue;
    const dA = degrees(A), dB = degrees(B);
    add(`${name} row out-degree identical`, eqArr(dA.row, dB.row));
    add(`${name} column in-degree identical`, eqArr(dA.col, dB.col));
    const rm = rowMultisetDiff(A, B);
    const gm = globalMultisetDiff(A, B);
    add(`${name} per-row weight multiset identical`, rm.maxWeightDiff < 1e-6, `maxWeightDiff=${rm.maxWeightDiff}`);
    add(`${name} row out-strength identical`, rm.maxRowStrengthDiff < 1e-5, `maxRowStrengthDiff=${rm.maxRowStrengthDiff}`);
    add(`${name} global weight multiset identical`, gm < 1e-6, `maxWeightDiff=${gm}`);
    const rowSign = name === 'W_m2_motor' ? s2o : s1o;
    const eA = colDegBySign(A, rowSign), eB = colDegBySign(B, rowSign);
    if (sm.groupBySign !== false) {
      add(`${name} column excitatory/inhibitory in-degree identical`, eqArr(eA.pos, eB.pos) && eqArr(eA.neg, eB.neg));
    }
    const ov = supportOverlap(A, B);
    const st = sm.matrices?.[name];
    metrics.matrices[name] = {
      edges: dA.row.reduce((s, x) => s + x, 0),
      edgeOverlapFrac: ov,
      expectedRandomOverlap: st?.expectedRandomOverlap ?? null,
      acceptanceRate: st?.acceptanceRate ?? null,
      swapsAccepted: st?.swapsAccepted ?? null,
      frozenEdges: st?.frozenEdges ?? null,
      maxWeightDiff: Math.max(rm.maxWeightDiff, gm),
      maxRowStrengthDiff: rm.maxRowStrengthDiff,
    };
    if (fixedNames.includes(name)) {
      add(`${name} untouched (mode=${mode})`, A.data.every((x, i) => x === B.data[i]));
    } else {
      add(`${name} genuinely rewired (overlap < 1)`, ov < 1, `overlap=${ov.toFixed(4)}`);
      if (st && Number.isFinite(st.expectedRandomOverlap)) {
        add(`${name} overlap near random expectation`, ov <= st.expectedRandomOverlap + tol,
          `overlap=${ov.toFixed(4)} expected~${st.expectedRandomOverlap.toFixed(4)} tol=${tol}`);
      }
    }
  }

  // pruned (top-K) graph, under both tie-break conventions
  for (const [label, picker] of [['selection-sort', selectionSortKept], ['stable', stableSortKept]]) {
    const a = prunedInDegBySign(origRaw, K, picker), b = prunedInDegBySign(shufRaw, K, picker);
    add(`W_m1_m2 top-${K} pruned E/I in-degree per m2 identical (${label} tie-break)`, eqArr(a.pos, b.pos) && eqArr(a.neg, b.neg));
  }

  // motor domain driver counts, per sign, and actuator unions
  const W0 = origRaw.W_m2_motor, W1 = shufRaw.W_m2_motor, nDom = W0.shape[1];
  const groups = (sm.actuatorDomainGroups ?? ACTUATOR_DOMAIN_GROUPS).concat(origRaw.motorDomains.map((d) => [d]));
  const drivers = {};
  let driversOk = true;
  for (const g of groups) {
    const cs = g.map((d) => origRaw.motorDomains.indexOf(d)).filter((c) => c >= 0);
    if (!cs.length) continue;
    const count = (W) => { const r = { exc: 0, inh: 0 }; for (let j = 0; j < W.shape[0]; j++) if (cs.some((c) => W.data[j * nDom + c] > 0)) r[s2o[j] < 0 ? 'inh' : 'exc']++; return r; };
    const a = count(W0), b = count(W1);
    drivers[g.join('|')] = { orig: a, shuffled: b };
    if (a.exc !== b.exc || a.inh !== b.inh) driversOk = false;
  }
  metrics.drivers = drivers;
  add('motor domain + actuator-union driver counts identical (by sign)', driversOk,
    Object.entries(drivers).map(([k, v]) => `${k}:${v.orig.exc + v.orig.inh}->${v.shuffled.exc + v.shuffled.inh}`).join(' '));

  // the compiled controller itself
  if (opts.compile) {
    const bo = opts.compile(origRaw), bs = opts.compile(shufRaw);
    metrics.nParams = { orig: bo.nParams, shuffled: bs.nParams };
    add('compiled nParams identical', bo.nParams === bs.nParams, `${bo.nParams} vs ${bs.nParams}`);
    if (bo.prune && bs.prune) {
      add('compiled liveEdges identical', bo.prune.liveEdges === bs.prune.liveEdges, `${bo.prune.liveEdges} vs ${bs.prune.liveEdges}`);
      add('compiled meanInDegree identical', Math.abs(bo.prune.meanInDegree - bs.prune.meanInDegree) < 1e-12);
      add('compiled keptFraction identical', Math.abs(bo.prune.keptFraction - bs.prune.keptFraction) < 1e-6,
        `${bo.prune.keptFraction} vs ${bs.prune.keptFraction}`);
    }
    if (bo.edgeJ && bs.edgeJ && bo.sign1) {
      const inDeg = (b) => { const p = new Int32Array(b.k2), n = new Int32Array(b.k2); for (let i = 0; i < b.k1; i++) for (let a = 0; a < b.edgeK; a++) { const j = b.edgeJ[i * b.edgeK + a]; if (j < 0) break; (b.sign1[i] < 0 ? n : p)[j]++; } return { p, n }; };
      const x = inDeg(bo), y = inDeg(bs);
      add('compiled pruned E/I in-degree per m2 identical', eqArr(x.p, y.p) && eqArr(x.n, y.n));
    }
    if (bo.acts && bs.acts) {
      const sig = (b) => b.acts.map((A) => { let e = 0, i = 0; for (const j of A.js) (b.sign2[j] < 0 ? i++ : e++); return `${A.name}:${e}+${i}`; }).join(' ');
      metrics.actuators = { orig: sig(bo), shuffled: sig(bs) };
      add('compiled actuator driver counts identical (exc+inh)', sig(bo) === sig(bs), `${sig(bo)} | ${sig(bs)}`);
    }
  }

  const ok = checks.every((c) => c.ok);
  if (!ok && opts.throw) {
    throw new Error('shuffle invariants violated:\n' + checks.filter((c) => !c.ok).map((c) => `  - ${c.name} ${c.detail}`).join('\n'));
  }
  return { ok, checks, metrics };
}
