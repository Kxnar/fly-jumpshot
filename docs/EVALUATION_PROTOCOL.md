# Pre-Registered Evaluation Protocol

Status: **LOCKED** prior to multi-seed evaluation on held-out `seed 900001`.

## 1. Research Question
Does real MaleCNS v1.0 *Drosophila* visuomotor connectome wiring improve basketball-shooting control over (a) degree-, polarity-, pruned-cut-, and driver-count-preserving shuffled wiring, and (b) parameter-matched and compact MLPs, under identical unmodified physics and strictly held-out evaluation starts?

Both positive and negative outcomes are reported verbatim with confidence intervals and hypothesis tests.

## 2. Task & Reward Invariance
- **Physics & Hoop (`src/sim.js`, `src/config.js`):** Unmodified relative to `main` (`ebe9688`): 120 Hz physics / 20 Hz control, 140 steps (7.0 s), rim at `(0, 3.70, -12.0)` radius `0.95`, `BALL_R = 0.42`, `SHOT_MIN_DIST = 4.0`, original spawn distributions and rim-plane scoring condition.
- **Training-only reward cap:** `FLY_SHOT_BONUS_CAP=1` caps per-episode `shotBonus` payout to the running maximum (`max(0, sb - bestShotBonus)`) during training to prevent multi-tap farming; evaluation reports pure `env.scored` (makes / attempts) on unmodified physics.

## 3. Experimental Arms
All learned arms use identical observations (`OBS = 26`), action spaces (`ACT = 5`), episode budgets, and checkpoint selection rule (best internal validation checkpoint on `seed 4242`, `N = 100`, never peeking at held-out starts).

| Arm | Description | Fixed Structure | Trainable Params |
|---|---|---|---|
| `cns` | Clean MaleCNS v1.0 backbone (`brain.json`, v2: 0 untyped, 3-hop optic-lobe visual propagation) | Fixed `W_m1_m2` (top-32, 6,686 edges), fixed Dale signs `sign1`/`sign2`, fixed MaleCNS muscle-domain driver sets, modality-constrained rank-26 sensory RF | `2,231` |
| `cns-shuffled` | Degree+sign+driver-preserving null (`src/brain.js:shuffleBrainRaw` / `src/shuffle.js`) | Exact same layer sizes, in/out degrees, weight multisets, Dale signs, pruned top-32 E/I in-degrees, and actuator driver counts (`hl ∪ ml` preserved); independent shuffle seed per training seed | `2,231` |
| `mlp-matched` | Dense `26 x 70 x 5` `tanh` MLP | Unconstrained dense weights | `2,245` |
| `mlp` | Original `26 x 24 x 5` `tanh` MLP baseline | Unconstrained dense weights | `773` |
| `analytic` | Pure-physics damped-ballistic BVP solver (`tools/analytic_baseline.mjs`, obs-only) | Closed-form physics | `0` |
| `cns-untrained` | Untrained `cns` initial parameters | Random initial gains/biases | `2,231` |

*(If learning rate differs between connectome and dense MLPs — e.g. `lr = 3e-3` vs `lr = 1e-3` — report the matched-LR table and any per-arm best-dev-LR table separately, with LR chosen strictly on dev seeds.)*

## 4. Strict Seed Separation
- **Development / tuning starts:** `seed 4242` (internal validation), `seed 77777`, `seed 31337`, `seed 888888`.
- **Final locked held-out evaluation bank:** `N_eval = 500` deterministic starts generated via `startSeed(900001, e)` (`tools/evalkit.mjs`) for `e = 0..499`. Seed `900001` is NEVER touched during training, validation, or hyperparameter selection.
- **Training seeds:** `K >= 5` independent seeds (`1..K`), paired across arms (`cns`, `cns-shuffled` with `shuffleSeed = seed`, `mlp-matched`, `mlp`).

## 5. Statistical Analysis (`src/stats.js`)
1. **Primary endpoint:** Per-seed held-out scoring rate `S_{arm, s} = makes / 500` on `seed 900001`.
2. **Secondary endpoints:** Pickup rate, shots/episode, mean episode return, learning curve (validation scoring vs episodes).
3. **Across-seed uncertainty:** Mean, SD, median, Student-t 95% CI (`meanCI95`), and BCa/percentile bootstrap 95% CI (`bootstrapMeanCI95`, 10,000 resamples). Per-seed precision via Wilson 95% CI (`wilsonCI95`).
4. **Primary pairwise tests (`alpha = 0.05`, two-sided, Holm-Bonferroni corrected across the 2 primary comparisons `cns vs cns-shuffled` and `cns vs mlp-matched`):**
   - Exact paired sign-flip permutation test (`exactPairedPermutationTest`, `2^K` permutations)
   - Exact Wilcoxon signed-rank test (`wilcoxonSignedRankTest`)
   - Paired Hedges' `g_z` (`pairedEffectSize`)
   - Supplementary within-seed paired episode McNemar test (`mcnemarExactTest`).
