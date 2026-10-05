// Reward-shaping sweep: does closing the "grab the ball and hold it forever"
// trap let the MaleCNS backbone learn to shoot, without breaking the MLP
// control or the hand-written scripted policy?
//
//   node tools/sweep_reward.mjs                      # full sweep (~5 min)
//   node tools/sweep_reward.mjs --iters 200          # quicker, noisier
//   node tools/sweep_reward.mjs --only default,hold0,k1.2
//
// src/config.js reads HOLD_BONUS / HOLD_RADIUS / HOLD_DECAY / POTENTIAL_K
// from FLY_* at module load, and ES module constants are frozen per process,
// so each variant runs as its own child node process (tools/sweep_arm.mjs)
// with its own FLY_* env. Arms run concurrently, capped at --jobs.
//
// Every arm reports, for the SAME reward variant:
//   * the analytic stipend ceiling (hold for the whole episode, inside the
//     radius gate) net of the time cost
//   * measured return of "grab and hold forever" (two ways: carry to the rim
//     and park, or grab and stop dead)
//   * the hand-written scripted policy from tools/probe_shot.mjs
//   * a 3000-iteration CEM run of the MLP control and of the connectome
//     backbone, evaluated the way tools/train.mjs evaluates
//
// Exits 0 if the sweep completed.

import { spawn } from 'node:child_process';
import { fileURLToPath } from 'node:url';
import { dirname, join } from 'node:path';

const HERE = dirname(fileURLToPath(import.meta.url));

function arg(name, dflt) {
  const i = process.argv.indexOf(`--${name}`);
  if (i < 0) return dflt;
  const v = process.argv[i + 1];
  return v === undefined || v.startsWith('--') ? true : (isNaN(Number(v)) ? v : Number(v));
}

const ITERS = Number(arg('iters', 3000));
const POP = Number(arg('pop', 48));
const SEED = Number(arg('seed', 12345));
const EVAL = Number(arg('eval', 60));
const POLICY_EPISODES = Number(arg('policy-episodes', 40));
const BRAINS = String(arg('brains', 'cns,mlp')).split(',').filter(Boolean);
const JOBS = Number(arg('jobs', 14));
const OUT = arg('json', null);
const ONLY = arg('only', null);

// name -> FLY_* overrides. `null` means "leave at the config.js default".
const VARIANTS = [
  { name: 'default',            note: 'current config.js defaults',              env: {} },
  { name: 'hold0',              note: 'no stipend at all',                        env: { FLY_HOLD_BONUS: 0 } },
  { name: 'flat-r0-d1',         note: 'old flat stipend: trap should reappear',   env: { FLY_HOLD_RADIUS: 0, FLY_HOLD_DECAY: 1 } },
  { name: 'radius6',            note: 'stipend only very close to the rim',       env: { FLY_HOLD_RADIUS: 6 } },
  { name: 'radius9',            note: 'stipend only inside the shooting range',   env: { FLY_HOLD_RADIUS: 9 } },
  { name: 'radius20',           note: 'stipend almost everywhere',                env: { FLY_HOLD_RADIUS: 20 } },
  { name: 'decay1.0',           note: 'radius gate but no decay',                 env: { FLY_HOLD_DECAY: 1.0 } },
  { name: 'decay0.99',          note: 'slower decay',                             env: { FLY_HOLD_DECAY: 0.99 } },
  { name: 'decay0.97',          note: 'faster decay',                             env: { FLY_HOLD_DECAY: 0.97 } },
  { name: 'b0.05-r9-d0.98',     note: 'small, close-in, short-lived stipend',     env: { FLY_HOLD_BONUS: 0.05, FLY_HOLD_RADIUS: 9, FLY_HOLD_DECAY: 0.98 } },
  { name: 'b0.24-r9-d0.97',     note: 'big stipend but it dies fast',             env: { FLY_HOLD_BONUS: 0.24, FLY_HOLD_RADIUS: 9, FLY_HOLD_DECAY: 0.97 } },
  { name: 'potential1.2',       note: 'stronger shaping credit',                  env: { FLY_POTENTIAL_K: 1.2 } },
  { name: 'potential0.3',       note: 'weaker shaping credit',                    env: { FLY_POTENTIAL_K: 0.3 } },
].filter((v) => !ONLY || String(ONLY).split(',').includes(v.name));

// --- child processes --------------------------------------------------------

function runArm(variant, kind) {
  return new Promise((resolve) => {
    const env = { ...process.env, ...variant.env };
    const args = [
      join(HERE, 'sweep_arm.mjs'),
      '--variant', variant.name,
      '--brain', kind,
      '--iters', String(ITERS),
      '--pop', String(POP),
      '--seed', String(SEED),
      '--eval', String(EVAL),
      '--policy-episodes', String(POLICY_EPISODES),
    ];
    const p = spawn(process.execPath, args, { cwd: join(HERE, '..'), env });
    let out = '', err = '';
    p.stdout.on('data', (d) => { out += d; });
    p.stderr.on('data', (d) => { err += d; });
    p.on('close', (code) => {
      const line = out.split('\n').find((l) => l.startsWith('##RESULT## '));
      if (code !== 0 || !line) {
        resolve({ variant: variant.name, kind, error: `exit ${code}: ${err.trim().split('\n').slice(-3).join(' | ')}` });
        return;
      }
      try {
        resolve(JSON.parse(line.slice('##RESULT## '.length)));
      } catch (e) {
        resolve({ variant: variant.name, kind, error: `unparseable result: ${e.message}` });
      }
    });
  });
}

async function pool(tasks, limit) {
  const results = new Array(tasks.length);
  let next = 0;
  const worker = async () => {
    while (next < tasks.length) {
      const i = next++;
      results[i] = await tasks[i]();
    }
  };
  await Promise.all(Array.from({ length: Math.min(limit, tasks.length) }, worker));
  return results;
}

// --- reporting --------------------------------------------------------------

const n2 = (x, w = 6) => (x === null || x === undefined || Number.isNaN(x) ? 'FAIL'.padStart(w)
                                                                        : x.toFixed(2).padStart(w));
const pct = (x) => (x === null || x === undefined || Number.isNaN(x) ? 'FAIL' : (x * 100).toFixed(1).padStart(5));

function controllerTable(rows, title) {
  console.log(`\n${title}`);
  console.log('  ' + 'variant'.padEnd(17) + '  scoring%  pickup%  shots/ep  mean-elite   eval-ret');
  for (const r of rows) {
    const t = r.train;
    if (!t) { console.log('  ' + r.cfg.variant.padEnd(17) + '  FAILED'); continue; }
    console.log('  ' + r.cfg.variant.padEnd(17) +
      pct(t.champSucc) + '   ' + pct(t.champPickup) + '   ' +
      n2(t.champShots, 6) + '    ' + n2(t.meanElite, 9) + '   ' + n2(t.champRet, 7));
  }
}

console.log(`reward sweep: ${VARIANTS.length} variants x ${BRAINS.length} controllers (${BRAINS.join('+')})`);
console.log(`  CEM: iters=${ITERS} pop=${POP} seed=${SEED} eval-episodes=${EVAL} sigma0=0.5 sigmaMin=0.04 halfLife=500`);
console.log(`  policies: ${POLICY_EPISODES} episodes, seed 1234, identical to tools/probe_shot.mjs`);
console.log(`  jobs: ${JOBS}`);

const t0 = Date.now();
// CNS arms dominate the runtime, so queue them first: with --jobs at or above
// the CNS count they all train at once and the MLP arms fill in behind them.
const cnsTasks = BRAINS.includes('cns') ? VARIANTS.map((v) => () => runArm(v, 'cns')) : [];
const mlpTasks = BRAINS.includes('mlp') ? VARIANTS.map((v) => () => runArm(v, 'mlp')) : [];
const cnsResults = await pool(cnsTasks, JOBS);
const mlpResults = await pool(mlpTasks, JOBS);
const elapsed = (Date.now() - t0) / 1000;

const byVariant = new Map();
for (const r of [...mlpResults, ...cnsResults]) {
  if (!byVariant.has(r.variant ?? r.cfg?.variant)) byVariant.set(r.variant ?? r.cfg?.variant, {});
  byVariant.get(r.variant ?? r.cfg?.variant)[r.kind] = r;
}
const rows = VARIANTS.map((v) => byVariant.get(v.name) ?? { cfg: { variant: v.name }, error: 'no result' });
// Both controllers measure the same scripted/hold policies, so read them off
// whichever controller ran (--brains can skip one).
const pol = (r) => r.mlp ?? r.cns;

const failures = [...mlpResults, ...cnsResults].filter((r) => r.error);
const all = rows.flatMap((r) => [r.mlp, r.cns]).filter(Boolean);

console.log(`\nswept in ${elapsed.toFixed(0)}s` + (failures.length ? `  (${failures.length} arm(s) FAILED)` : ''));
for (const f of failures) console.log(`  FAILED ${f.variant} [${f.kind}]: ${f.error}`);

console.log('\n=== the trap: what "grab it and hold forever" is worth ===');
console.log('  ceiling = stipend for the whole episode inside the radius gate, net of the time cost');
console.log('  holdForever = fetch, carry to the station, park there, never release');
console.log('  scripted    = tools/probe_shot.mjs (fly to the rim and shoot)');
console.log('  margin      = holdForever - scripted; NEGATIVE means holding loses to shooting\n');
console.log('  ' + 'variant'.padEnd(17) + '  bonus radius decay   K  |  ceiling  holdForever  holdInPlace   scripted    margin  shot');
for (const r of rows) {
  const p = pol(r);
  if (!p) { console.log('  ' + (r.cfg.variant).padEnd(17) + '  FAILED'); continue; }
  const c = p.cfg, a = p.analytic;
  console.log('  ' + c.variant.padEnd(17) +
    '  ' + c.HOLD_BONUS.toFixed(2).padStart(5) + ' ' + c.HOLD_RADIUS.toFixed(0).padStart(6) + ' ' +
    c.HOLD_DECAY.toFixed(3).padStart(5) + ' ' + c.POTENTIAL_K.toFixed(2).padStart(4) + '  |' +
    n2(a.stipendCeilingNet, 8) + n2(p.holdForever.ret, 12) + n2(p.holdInPlace.ret, 13) +
    n2(p.scripted.ret, 11) + n2(a.trapMargin, 9) + n2(a.shot.scored, 6));
}
console.log('\n  per-variant script health (scoring% / pickup% / shots-ep) and hold return split:');
for (const r of rows) {
  const p = pol(r);
  if (!p) continue;
  const s = p.scripted, h = p.holdForever;
  console.log('  ' + p.cfg.variant.padEnd(17) + ' |' +
    pct(s.scored) + pct(s.pickup) + '  ' + n2(s.shots, 5) + n2(s.ret, 6) + '  |' +
    n2(h.shaping, 8) + n2(h.timeCost, 6) + n2(h.stipend, 6) + n2(h.ret, 6));
}

controllerTable(rows.map((r) => r.mlp).filter(Boolean), '=== MLP control (placeholder tanh net, the ablation baseline) ===');
controllerTable(rows.map((r) => r.cns).filter(Boolean), '=== MaleCNS connectome backbone ===');

const worstDelta = Math.max(...all.map((r) => r.analytic.checkRunEpisodeDelta));
console.log(`\nharness check: max |rollout return - runEpisode return| over 10 episodes x 3 policies x ${rows.length} variants = ${worstDelta}`);

// --- recommendation ---------------------------------------------------------
//
// Two gates, then a ranking. Gate 1: holding the ball must lose to flying to
// the rim and shooting. Gate 2: the MLP control must not collapse -- the point
// is to stop the backbone farming the stipend without breaking a controller
// that demonstrably works, so a variant whose MLP scores less than half the
// best MLP score in the sweep is disqualified even if it closes the trap.
// Ranking: backbone first (it is what we are trying to fix), then the MLP
// control. With the backbone tied at zero everywhere, the ranking degrades to
// the MLP column, and the script says so rather than pretending otherwise.

const se = (p, n = EVAL) => Math.sqrt(Math.max(1e-9, p * (1 - p)) / n) * 100;
const good = rows.filter((r) => r.mlp && r.cns);
if (good.length === 0) {
  console.log('\n=== recommendation ===\nneeds both controllers (--brains cns,mlp) to rank; rerun with both.');
  if (OUT) {
    const { writeFileSync } = await import('node:fs');
    writeFileSync(String(OUT), JSON.stringify({ iters: ITERS, pop: POP, seed: SEED, eval: EVAL, rows }, null, 1));
    console.log(`\nwrote raw results to ${OUT}`);
  }
  process.exit(failures.length ? 1 : 0);
}
const bestMlpSucc = Math.max(...good.map((r) => r.mlp.train.champSucc));
const closed = good.filter((r) => r.mlp.analytic.trapMargin < 0);
const survivors = closed.filter((r) => r.mlp.train.champSucc >= 0.5 * bestMlpSucc);
// Ranking, and the parsimony rule. Only the backbone can justify changing the
// reward away from the current defaults, so a challenger has to strictly beat
// the defaults ON THE BACKBONE and still pass both gates. Everything else --
// deeper trap closure, a better MLP number -- is a tiebreak among challengers
// and, failing that, a reason to keep what is already there.
const ranked = survivors.slice().sort((a, b) =>
  (b.cns.train.champShots - a.cns.train.champShots) ||
  (b.cns.train.champSucc - a.cns.train.champSucc) ||
  (a.mlp.analytic.trapMargin - b.mlp.analytic.trapMargin) ||
  (b.mlp.train.champSucc - a.mlp.train.champSucc));

const baseline = survivors.find((r) => r.cns.cfg.variant === 'default');
const beatsBackbone = (a, b) => a.cns.train.champShots > b.cns.train.champShots ||
                                a.cns.train.champSucc > b.cns.train.champSucc;
const challengers = baseline ? ranked.filter((r) => r !== baseline && beatsBackbone(r, baseline)) : ranked;
const pick = challengers.length ? challengers[0] : baseline;

// The script is a fixed function of env state and the reward never enters it,
// so its behaviour must be identical across variants; its return moves only
// with the stipend. Check that rather than assume it.
const scriptScored = good.map((r) => r.mlp.scripted.scored);
const scriptInvariant = Math.max(...scriptScored) - Math.min(...scriptScored) < 1e-9;

console.log('\n=== recommendation ===');
console.log(`variants run: ${good.length}/${VARIANTS.length}`);
console.log(`  scripted policy behaviour ${scriptInvariant ? 'identical across all variants' : 'VARIES across variants'} ` +
            `(scoring ${(Math.min(...scriptScored) * 100).toFixed(1)}-${(Math.max(...scriptScored) * 100).toFixed(1)}%, ` +
            `pickup ${(good[0].mlp.scripted.pickup * 100).toFixed(1)}%, shots/ep ${good[0].mlp.scripted.shots.toFixed(2)}); ` +
            'its return moves only with the stipend, so it cannot be "broken" by a reward change');
console.log(`  trap closed (holdForever < scripted): ${closed.length}/${good.length}`);
console.log(`  ...and MLP control still scoring (>= ${(0.5 * bestMlpSucc * 100).toFixed(0)}%, half the best ` +
            `${(bestMlpSucc * 100).toFixed(1)}%): ${survivors.length}  ` +
            `[disqualified: ${closed.filter((r) => !survivors.includes(r)).map((r) => r.cns.cfg.variant).join(' ') || 'none'}]`);
if (ranked.length === 0) {
  console.log('\nNO VARIANT QUALIFIES.');
} else {
  console.log(`  challengers that strictly beat the current defaults ON THE BACKBONE: ${challengers.length ? challengers.map((r) => r.cns.cfg.variant).join(' ') : 'none'}`);
  if (!pick) {
    console.log('\nRECOMMENDATION: none. The current defaults did not pass the gates, so there is');
    console.log('no safe setting to fall back to.');
  } else {
    const w = pick;
    const c = w.cns.cfg;
    const isBaseline = pick === baseline;
    console.log(`\nrecommended: ${isBaseline ? 'KEEP THE CURRENT DEFAULTS (' + c.variant + ')' : c.variant}`);
    console.log(`  FLY_HOLD_BONUS=${c.HOLD_BONUS} FLY_HOLD_RADIUS=${c.HOLD_RADIUS} FLY_HOLD_DECAY=${c.HOLD_DECAY} FLY_POTENTIAL_K=${c.POTENTIAL_K}`);
    console.log(`  trap: holdForever ${w.mlp.holdForever.ret.toFixed(2)} vs scripted ${w.mlp.scripted.ret.toFixed(2)} ` +
                `(margin ${w.mlp.analytic.trapMargin.toFixed(2)}); stipend ceiling ${w.mlp.analytic.stipendCeilingNet.toFixed(2)} ` +
                `vs a made shot ${w.mlp.analytic.shot.scored.toFixed(2)}`);
    console.log(`  cns: scoring ${(w.cns.train.champSucc * 100).toFixed(1)}% pickup ${(w.cns.train.champPickup * 100).toFixed(1)}% ` +
                `shots/ep ${w.cns.train.champShots.toFixed(2)} mean-elite ${w.cns.train.meanElite.toFixed(2)}`);
    console.log(`  mlp: scoring ${(w.mlp.train.champSucc * 100).toFixed(1)}% +/- ${se(w.mlp.train.champSucc).toFixed(1)} (1 s.e., n=${EVAL}) ` +
                `pickup ${(w.mlp.train.champPickup * 100).toFixed(1)}% shots/ep ${w.mlp.train.champShots.toFixed(2)} ` +
                `mean-elite ${w.mlp.train.meanElite.toFixed(2)}`);
    if (isBaseline) {
      console.log('  why: it already closes the trap and keeps the MLP control scoring; no variant');
      console.log('  beat it on the backbone, so changing the reward is not justified by this data.');
      const tighter = survivors.filter((r) => r !== baseline)
        .sort((a, b) => a.mlp.analytic.trapMargin - b.mlp.analytic.trapMargin)
        .filter((r, i, arr) => i < 3);
      if (tighter.length) {
        console.log('  closest alternatives if the backbone ever does need a tighter gate:');
        for (const r of tighter) {
          console.log(`    ${r.cns.cfg.variant.padEnd(17)} margin ${n2(r.mlp.analytic.trapMargin, 6).trim()} ` +
                      `ceiling ${n2(r.mlp.analytic.stipendCeilingNet, 6).trim()} ` +
                      `mlp scoring ${pct(r.mlp.train.champSucc).trim()}%`);
        }
      }
    }
  }
}
if (OUT) {
  const { writeFileSync } = await import('node:fs');
  writeFileSync(String(OUT), JSON.stringify({ iters: ITERS, pop: POP, seed: SEED, eval: EVAL, rows }, null, 1));
  console.log(`\nwrote raw results to ${OUT}`);
}

process.exit(failures.length ? 1 : 0);