// Zero-dependency pure-JS statistical engine for multi-seed controller evaluation.
// Supports Wilson binomial CIs, Student-t and BCa/percentile bootstrap CIs across
// training seeds, exact 2^K paired sign-flip permutation tests, Wilcoxon signed-rank
// tests, exact McNemar paired binary tests, paired Cohen's d_z / Hedges' g_z,
// and Holm-Bonferroni multiple-comparison adjustment.

const Z_975 = 1.959963984540054;

// Exact two-sided Student-t 95% critical values (alpha = 0.05) for df = 1..30.
const T_975 = {
  1: 12.706204736432095, 2: 4.302652729911275, 3: 3.182446305284263,
  4: 2.7764451051977987, 5: 2.5705818366147395, 6: 2.4469118487916806,
  7: 2.3646242510102993, 8: 2.3060041350333704, 9: 2.2621571627409915,
  10: 2.2281388519649385, 11: 2.200985160082949, 12: 2.1788128296634177,
  13: 2.1603686564610127, 14: 2.1447866879169273, 15: 2.131449545559323,
  16: 2.1199052992210112, 17: 2.1098155778331806, 18: 2.10092204024096,
  19: 2.093024054408263, 20: 2.0859634472658364, 21: 2.079613844727662,
  22: 2.0738730679040147, 23: 2.0686576104190406, 24: 2.0638985616280205,
  25: 2.059538552753294, 26: 2.055529438642871, 27: 2.0518305164802833,
  28: 2.048407141795244, 29: 2.045229642132703, 30: 2.0422724563012373,
};

function mulberry32(seed) {
  let a = seed >>> 0;
  return function rng() {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = Math.imul(a ^ (a >>> 15), a | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

// Standard normal CDF (Abramowitz & Stegun 7.1.26, max abs error < 1.5e-7).
export function normalCdf(x) {
  const sign = x < 0 ? -1 : 1;
  const ax = Math.abs(x) / Math.SQRT2;
  const t = 1 / (1 + 0.3275911 * ax);
  const poly = t * (0.254829592 + t * (-0.284496736 + t * (1.421413741 + t * (-1.453152027 + t * 1.061405429))));
  const erf = 1 - poly * Math.exp(-ax * ax);
  return 0.5 * (1 + sign * erf);
}

// Inverse standard normal CDF (Acklam rational approximation, max rel error < 1.15e-9).
export function normalQuantile(p) {
  if (!(p > 0 && p < 1)) {
    if (p === 0) return -Infinity;
    if (p === 1) return Infinity;
    return NaN;
  }
  const a = [-3.969683028665376e1, 2.209460984245205e2, -2.759285104469687e2,
    1.383577518672690e2, -3.066479806614716e1, 2.506628277459239e0];
  const b = [-5.447609879822406e1, 1.615858368580409e2, -1.556989798598866e2,
    6.680131188771972e1, -1.328068155288572e1];
  const c = [-7.784894002430293e-3, -3.223964580411365e-1, -2.400758277161838e0,
    -2.549732539343734e0, 4.374664141464968e0, 2.938163982698783e0];
  const d = [7.784695709041462e-3, 3.224671290700398e-1, 2.445134137142996e0, 3.754408661907416e0];
  const pLow = 0.02425;
  const pHigh = 1 - pLow;
  let q, r;
  if (p < pLow) {
    q = Math.sqrt(-2 * Math.log(p));
    return (((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) /
           ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1);
  }
  if (p <= pHigh) {
    q = p - 0.5;
    r = q * q;
    return (((((a[0] * r + a[1]) * r + a[2]) * r + a[3]) * r + a[4]) * r + a[5]) * q /
           (((((b[0] * r + b[1]) * r + b[2]) * r + b[3]) * r + b[4]) * r + 1);
  }
  q = Math.sqrt(-2 * Math.log(1 - p));
  return -(((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) /
          ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1);
}

export function tCrit95(df) {
  if (df <= 0) return NaN;
  if (T_975[df]) return T_975[df];
  const z = Z_975;
  return z + (z ** 3 + z) / (4 * df) + (5 * z ** 5 + 16 * z ** 3 + 3 * z) / (96 * df * df);
}

export function mean(xs) {
  if (!xs.length) return NaN;
  let s = 0;
  for (let i = 0; i < xs.length; i++) s += xs[i];
  return s / xs.length;
}

export function sampleStd(xs) {
  if (xs.length < 2) return 0;
  const mu = mean(xs);
  let s2 = 0;
  for (let i = 0; i < xs.length; i++) {
    const d = xs[i] - mu;
    s2 += d * d;
  }
  return Math.sqrt(s2 / (xs.length - 1));
}

export function quantileSorted(sorted, q) {
  const n = sorted.length;
  if (!n) return NaN;
  if (q <= 0) return sorted[0];
  if (q >= 1) return sorted[n - 1];
  const pos = q * (n - 1);
  const lo = Math.floor(pos);
  const hi = Math.ceil(pos);
  return lo === hi ? sorted[lo] : sorted[lo] + (pos - lo) * (sorted[hi] - sorted[lo]);
}

export function median(xs) {
  if (!xs.length) return NaN;
  const sorted = Array.from(xs).sort((a, b) => a - b);
  return quantileSorted(sorted, 0.5);
}

export function iqr(xs) {
  if (!xs.length) return NaN;
  const sorted = Array.from(xs).sort((a, b) => a - b);
  return quantileSorted(sorted, 0.75) - quantileSorted(sorted, 0.25);
}

// Wilson score 95% confidence interval for binomial proportion k / n.
export function wilsonCI95(k, n, z = Z_975) {
  if (n <= 0) return { p: NaN, lo: NaN, hi: NaN, k, n };
  const p = k / n;
  const z2 = z * z;
  const denom = 1 + z2 / n;
  const center = (p + z2 / (2 * n)) / denom;
  const half = (z / denom) * Math.sqrt((p * (1 - p)) / n + z2 / (4 * n * n));
  return { p, lo: Math.max(0, center - half), hi: Math.min(1, center + half), k, n };
}

// Student-t 95% CI for mean across independent seeds.
export function meanCI95(xs) {
  const n = xs.length;
  const mu = mean(xs);
  if (n < 2) return { mean: mu, sd: 0, se: 0, lo: mu, hi: mu, n };
  const sd = sampleStd(xs);
  const se = sd / Math.sqrt(n);
  const half = tCrit95(n - 1) * se;
  return { mean: mu, sd, se, lo: mu - half, hi: mu + half, n };
}

// Deterministic percentile & BCa bootstrap 95% CI for the mean.
export function bootstrapMeanCI95(xs, opts = {}) {
  const nBoot = opts.nBoot ?? 10000;
  const seed = opts.seed ?? 20261225;
  const alpha = opts.alpha ?? 0.05;
  const n = xs.length;
  if (n === 0) return { mean: NaN, lo: NaN, hi: NaN, bcaLo: NaN, bcaHi: NaN, n: 0 };
  const obs = mean(xs);
  if (n === 1 || sampleStd(xs) === 0) {
    return { mean: obs, lo: obs, hi: obs, bcaLo: obs, bcaHi: obs, n };
  }
  const rng = mulberry32(seed);
  const boots = new Float64Array(nBoot);
  let lessCount = 0;
  for (let b = 0; b < nBoot; b++) {
    let s = 0;
    for (let i = 0; i < n; i++) s += xs[Math.floor(rng() * n)];
    const m = s / n;
    boots[b] = m;
    if (m < obs) lessCount++;
  }
  boots.sort();
  const lo = quantileSorted(boots, alpha / 2);
  const hi = quantileSorted(boots, 1 - alpha / 2);

  // BCa correction: jackknife acceleration a and bias z0.
  const jack = new Float64Array(n);
  const total = obs * n;
  for (let i = 0; i < n; i++) jack[i] = (total - xs[i]) / (n - 1);
  const jackMean = mean(jack);
  let num = 0;
  let den = 0;
  for (let i = 0; i < n; i++) {
    const d = jackMean - jack[i];
    num += d * d * d;
    den += d * d;
  }
  const acc = den > 0 ? num / (6 * Math.pow(den, 1.5)) : 0;
  const prop = Math.min(1 - 1 / (2 * nBoot), Math.max(1 / (2 * nBoot), lessCount / nBoot));
  const z0 = normalQuantile(prop);
  const zLo = normalQuantile(alpha / 2);
  const zHi = normalQuantile(1 - alpha / 2);
  const adj = (z) => {
    const denom = 1 - acc * (z0 + z);
    if (Math.abs(denom) < 1e-12) return z < 0 ? alpha / 2 : 1 - alpha / 2;
    return normalCdf(z0 + (z0 + z) / denom);
  };
  const bcaLo = quantileSorted(boots, Math.max(0, Math.min(1, adj(zLo))));
  const bcaHi = quantileSorted(boots, Math.max(0, Math.min(1, adj(zHi))));
  return { mean: obs, lo, hi, bcaLo, bcaHi, n };
}

// Exact two-sided paired sign-flip permutation test on d_i = x_i - y_i.
// Enumerates all 2^K sign patterns for K <= 20; seeded Monte Carlo otherwise.
export function exactPairedPermutationTest(xs, ys, opts = {}) {
  if (xs.length !== ys.length) throw new Error('paired arrays must have equal length');
  const k = xs.length;
  if (k === 0) return { meanDiff: NaN, pValue: NaN, nPerm: 0, exact: true };
  const diffs = new Float64Array(k);
  for (let i = 0; i < k; i++) diffs[i] = xs[i] - ys[i];
  const obsMean = mean(diffs);
  const absObs = Math.abs(obsMean);
  if (absObs <= 1e-15) return { meanDiff: 0, pValue: 1, nPerm: k <= 20 ? (1 << k) : (opts.nPerm ?? 100000), exact: k <= 20 };

  if (k <= 20) {
    const total = 1 << k;
    let extreme = 0;
    for (let mask = 0; mask < total; mask++) {
      let s = 0;
      for (let i = 0; i < k; i++) s += ((mask >> i) & 1) ? diffs[i] : -diffs[i];
      if (Math.abs(s / k) >= absObs - 1e-12) extreme++;
    }
    return { meanDiff: obsMean, pValue: extreme / total, nPerm: total, exact: true };
  }
  const nPerm = opts.nPerm ?? 100000;
  const rng = mulberry32(opts.seed ?? 20261226);
  let extreme = 1; // +1 for observed pattern
  for (let p = 0; p < nPerm; p++) {
    let s = 0;
    for (let i = 0; i < k; i++) s += rng() < 0.5 ? diffs[i] : -diffs[i];
    if (Math.abs(s / k) >= absObs - 1e-12) extreme++;
  }
  return { meanDiff: obsMean, pValue: extreme / (nPerm + 1), nPerm, exact: false };
}

// Two-sided Wilcoxon signed-rank test on paired differences d_i = x_i - y_i.
// Drops zero differences (standard Pratt/Wilcoxon convention), assigns average
// midranks to ties, and computes exact 2^m p-value when m <= 20.
export function wilcoxonSignedRankTest(xs, ys) {
  if (xs.length !== ys.length) throw new Error('paired arrays must have equal length');
  const nz = [];
  for (let i = 0; i < xs.length; i++) {
    const d = xs[i] - ys[i];
    if (Math.abs(d) > 1e-15) nz.push({ abs: Math.abs(d), sign: d > 0 ? 1 : -1 });
  }
  const m = nz.length;
  if (m === 0) return { wPlus: 0, wMinus: 0, stat: 0, nNonZero: 0, pValue: 1, exact: true };

  nz.sort((a, b) => a.abs - b.abs);
  const ranks = new Float64Array(m);
  let tieCorrection = 0;
  for (let i = 0; i < m;) {
    let j = i + 1;
    while (j < m && Math.abs(nz[j].abs - nz[i].abs) <= 1e-15) j++;
    const avgRank = 0.5 * ((i + 1) + j);
    for (let t = i; t < j; t++) ranks[t] = avgRank;
    const g = j - i;
    if (g > 1) tieCorrection += g * (g * g - 1);
    i = j;
  }

  let wPlus = 0;
  let wMinus = 0;
  for (let i = 0; i < m; i++) {
    if (nz[i].sign > 0) wPlus += ranks[i];
    else wMinus += ranks[i];
  }
  const stat = Math.min(wPlus, wMinus);

  if (m <= 20) {
    const total = 1 << m;
    const rankSum = (m * (m + 1)) / 2;
    const obsDist = Math.abs(wPlus - rankSum / 2);
    let extreme = 0;
    for (let mask = 0; mask < total; mask++) {
      let s = 0;
      for (let i = 0; i < m; i++) if ((mask >> i) & 1) s += ranks[i];
      if (Math.abs(s - rankSum / 2) >= obsDist - 1e-12) extreme++;
    }
    return { wPlus, wMinus, stat, nNonZero: m, pValue: extreme / total, exact: true };
  }

  const mu = (m * (m + 1)) / 4;
  const variance = (m * (m + 1) * (2 * m + 1) - tieCorrection / 2) / 24;
  if (variance <= 0) return { wPlus, wMinus, stat, nNonZero: m, pValue: 1, exact: false };
  const z = (Math.abs(wPlus - mu) - 0.5) / Math.sqrt(variance);
  const pValue = Math.min(1, 2 * (1 - normalCdf(Math.max(0, z))));
  return { wPlus, wMinus, stat, nNonZero: m, pValue, exact: false };
}

function logFact(n) {
  let s = 0;
  for (let i = 2; i <= n; i++) s += Math.log(i);
  return s;
}

// Exact two-sided McNemar test for paired binary episode outcomes:
// b = episodes where A scores & B misses; c = episodes where A misses & B scores.
export function mcnemarExactTest(b, c) {
  if (b < 0 || c < 0 || !Number.isInteger(b) || !Number.isInteger(c)) {
    throw new Error('mcnemarExactTest requires non-negative integers b, c');
  }
  const n = b + c;
  if (n === 0) return { b, c, n: 0, pValue: 1 };
  const k = Math.min(b, c);
  const logN = logFact(n);
  const log2n = n * Math.LN2;
  let tail = 0;
  for (let i = 0; i <= k; i++) {
    tail += Math.exp(logN - logFact(i) - logFact(n - i) - log2n);
  }
  return { b, c, n, pValue: Math.min(1, 2 * tail) };
}

// Paired standardized effect size: mean difference, Cohen's d_z, and Hedges' g_z.
export function pairedEffectSize(xs, ys) {
  if (xs.length !== ys.length) throw new Error('paired arrays must have equal length');
  const n = xs.length;
  if (n < 2) return { meanDiff: n === 1 ? xs[0] - ys[0] : NaN, sdDiff: 0, cohenDz: NaN, hedgesGz: NaN, n };
  const diffs = xs.map((x, i) => x - ys[i]);
  const meanDiff = mean(diffs);
  const sdDiff = sampleStd(diffs);
  const cohenDz = sdDiff > 0 ? meanDiff / sdDiff : (meanDiff === 0 ? 0 : Math.sign(meanDiff) * Infinity);
  const df = n - 1;
  const j = 1 - 3 / (4 * df - 1); // Hedges' small-sample bias correction
  const hedgesGz = Number.isFinite(cohenDz) ? cohenDz * j : cohenDz;
  return { meanDiff, sdDiff, cohenDz, hedgesGz, n };
}

// Holm-Bonferroni step-down adjusted p-values.
export function holmBonferroni(pValues) {
  const m = pValues.length;
  const order = pValues.map((p, i) => ({ p, i })).sort((a, b) => a.p - b.p);
  const adj = new Array(m);
  let runMax = 0;
  for (let rank = 0; rank < m; rank++) {
    const val = Math.min(1, order[rank].p * (m - rank));
    runMax = Math.max(runMax, val);
    adj[order[rank].i] = runMax;
  }
  return adj;
}
