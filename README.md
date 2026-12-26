# ts fly ballin

A simulated fruit fly learns to grab a basketball and shoot it through a horizontal hoop using a feed-forward policy constrained by a pruned, cell-type-level graph from the **MaleCNS v1.0** male *Drosophila* connectome, with engineered sensory tuning and learned motor readouts.

**Current status:** A controller built on fixed fly wiring can learn both the new horizontal-hoop task (89/100 on one development validation run) and the earlier vertical-target task, but training is unreliable across seeds and **the biological wiring shows no scoring advantage**. In a five-seed evaluation under the earlier vertical-target rule (seeds 11–15, 5,000 held-out starts per seed = 25,000 starts per arm, [docs/SCORING.md](docs/SCORING.md)), the MaleCNS connectome averaged **13,757/25,000 (55.03%, 95% seed bootstrap 17.09%–92.96%)** because **two of five connectome seeds learned nothing useful (0/5,000 each)**; **shuffled wiring did at least as well at 19,690/25,000 (78.76%)**, and a parameter-matched MLP scored **24,831/25,000 (99.32%)**. The earlier 493/500, 494/500, and 496/500 figures were single training runs (`seed 1`), not the typical connectome outcome. The pre-registered five-seed horizontal-hoop comparison on locked bank `731946217` ([docs/HOOP_PROTOCOL.md](docs/HOOP_PROTOCOL.md)) is running now and its headline waits for that result.

```
26 obs ──▶ modality-constrained receptive fields (rank 26/26)
       ──▶ 256 m1 relays (61 visual_projection, 101 cb_intrinsic, 93 AN, 1 vis_cent)
       ──▶ 512 m2 descending neurons (480 DN, 26 vnc_eff, 5 eff_asc, 1 eff_desc)
       ──▶ 5 actuators via MaleCNS muscle domains (wm -> pitch/yaw/thrust, fl -> grab, hl+ml -> push)
```

Fixed from MaleCNS v1.0: `W_m1_m2` synapse weights (top-32 per `m1`, 6,686 edges keeping 71.4% of log-compressed weight and 95.4% of raw synapses between the selected layers), inferred cell-type polarities (`sign1`, `sign2`), sensory modality support (`W_sens_m1 > 0`), and motor driver sets. Trained (2,231 stored actor parameters, of which 1,952 reach an output and change from initialization): positive log-gains (`exp(log(3) * tanh(p))` in `(1/3, 3)`, preserving the explicit polarity signs on the fixed hidden connections), per-node biases, and 659 readout weights over the fixed driver sets. The readout weights are unrestricted in sign, so readouts can reverse an `m2` cell's effective influence separately per actuator.

---

## Horizontal hoop (`--rule hoop`, main task)

Under `--rule hoop`, a free ball must descend through the drawn horizontal ring at `y = 3.70 m` (`x = 0, z = -12.0 m`). The simulator interpolates `x` and `z` across the downward crossing of `y = 3.70 m` and requires the centre offset to be strictly below `HOOP.r - BALL_R = 0.95 - 0.42 = 0.53 m` (whole ball inside the ring at the crossing instant). There are no physical rim or backboard collisions. The 4 m release threshold affects shaping only.

All controllers keep the same 26 observations, 5 commands, start distribution, and flight/ball physics. The release shaping bonus measures closest approach during descent using simulated drag and the actual ball position at release; a make on the release step earns the score bonus, and after 140 decisions a pending flight finishes descending without further actions or shaping. `FLY_SHOT_BONUS_CAP=1` is reward-only and enabled by default throughout.

![Horizontal hoop pilot on validation start 4242](docs/hoop-pilot.png)

### Preliminary development results (five-seed held-out comparison pending)

| Controller | Params | Split | Makes / N | Notes |
|---|---:|---|---:|---|
| **MaleCNS v2 pilot** (`weights-hoop-pilot.json`) | 2,231 | **One-seed validation** (`seed 1`, `val 4242`, iter 320/400) | **89 / 100 (89.0%)** | **Validation only — same 100 starts selected the checkpoint; NOT a held-out result.** |
| Analytic damped-ballistic baseline (`tools/analytic_baseline.mjs --rule hoop`) | 0 | Development (`seed 4343`) | **500 / 500 (100.0%)** | Pure-physics obs-only BVP solver; 1.00 shot/ep (`100/100` on `4242`). |
| Five-seed comparison (`cns`, `cns-shuffled`, `mlp-matched`) | 2,231–2,245 | Locked held-out (`seed 731946217`, `N = 500`, seeds `21–25`) | *Pending* | Protocol locked in [docs/HOOP_PROTOCOL.md](docs/HOOP_PROTOCOL.md); headline waits for `logs/hoop-comparison/summary.json`. |

Run `npm run serve` and open `http://127.0.0.1:8080/` to watch the horizontal-hoop pilot (select **legacy target** in the UI to replay the earlier vertical-target controllers).

```bash
node tools/analytic_baseline.mjs --rule hoop --seed 4343 --episodes 500
node tools/train.mjs --rule hoop --brain cns --seed 1 --iters 400 --lr 0.003 --eval-every 20 --val-seed 4242 --val 100 --validation-only --out /tmp/pilot.json
node tools/capture_demo.mjs --rule hoop --brain cns --seed 4242 --out-image /tmp/shot-hoop.png
```

Once the five-seed hoop checkpoints are written, the causal lesion comparison between connectome and shuffled wiring runs directly under the horizontal hoop rule:

```bash
node tools/diagnose_policy.mjs --rule hoop --compare <cns-hoop.json> <shuf-hoop.json> --eval 500 --seed 4343 --markdown docs/LESION_STUDY_HOOP.md
```

---

## Earlier experiment: legacy vertical target (`--rule legacy`)

The earlier `main` simulator checked a vertical target plane (`z = -12.0 m`, `v.z < -0.1`, end-of-step offset `< 1.076 m`) while the browser drew an illustrative horizontal ring. That rule is preserved under `--rule legacy` (and inferred automatically for untagged weight files).

### Five-seed comparison (`seeds 11–15`, 5,000 held-out starts per seed on `seed 610246`)

Full report, per-seed tables, and exact retraining/replay commands are in [docs/SCORING.md](docs/SCORING.md), [docs/SCORING_RUNS.md](docs/SCORING_RUNS.md), and [results/scoring/report.json](results/scoring/report.json) (all four arms trained with identical PPO settings: 400 iters × 64 eps, `lr 0.003→0.0003`, `FLY_SHOT_BONUS_CAP=1`; locked seeds `900001` and `731946217` untouched).

- **Two of five MaleCNS seeds (`12` and `15`) learned nothing useful (`0/5,000` each)**, while seeds `11`, `13`, and `14` scored `85.46%`, `97.40%`, and `92.28%`.
- **Shuffled wiring did at least as well** (`78.76%` vs `55.03%`; paired real minus shuffled mean difference **−23.73 percentage points**, 95% t-CI `−76.83 to +29.37`, exact two-sided sign-flip `p = 0.125`; 1 of 5 shuffled seeds failed).
- **Matched MLP scored 99.32% across all five seeds** (0 failed seeds).

| Controller | Params | Makes / starts (`seed 610246`) | Mean score | 95% seed bootstrap | Clean makes / starts (`<0.53 m` at plane) | Makes / releases | Failed seeds (`0%`) |
|---|---:|---:|---:|---:|---:|---:|---:|
| **MaleCNS v2 connectome** | 2,231 | **13,757 / 25,000** | **55.03%** | `17.09% to 92.96%` | 10,559 (42.24%) | 13,757 / 36,632 | **2 / 5** (`12, 15`) |
| **Shuffled MaleCNS v2 null** | 2,231 | **19,690 / 25,000** | **78.76%** | `39.29% to 99.16%` | 17,270 (69.08%) | 19,690 / 32,067 | 1 / 5 (`15`) |
| Plain MLP (`26x24x5`) | 773 | 16,923 / 25,000 | 67.69% | `27.87% to 99.57%` | 13,917 (55.67%) | 16,923 / 28,419 | 1 / 5 (`12`) |
| Matched MLP (`26x70x5`) | 2,245 | **24,831 / 25,000** | **99.32%** | `98.91% to 99.70%` | 21,298 (85.19%) | 24,831 / 24,892 | 0 / 5 |
| Untrained MaleCNS v2 init | 2,231 | 0 / 25,000 | 0.00% | — | 0 (0.00%) | No releases | 5 / 5 |
| Analytic damped-ballistic baseline | 0 | 5,000 / 5,000 | 100.00% | — | 4,531 (90.62%) | 5,000 / 5,000 | — |

**Why seeds 12 and 15 failed (`>98%` pickup, `0%` score; diagnosed on dev seed `77777`):** Both policies converged into a floor-skimming reward-shaping local optimum (`maxValScore = 0%` across all 400 iterations). They fly down to `flyY = 0.19 m` (`FLY_FLOOR`), grab the ball, carry it at floor level under or past the hoop (`flyZ = -10.95 m` / `-12.65 m` vs rim `-12.0 m`, where the `3.51 m` vertical gap plus `~1.8 m` lateral offset already clears `SHOT_MIN_DIST = 4.0 m`), and release with minimal leg push (`act[4] = 0.16` / `0.08`, vs `0.81` on working seed 13). The resulting flat ground pass (`vy = 1.22–1.27 m/s`, crossing `~3.24 m` below the rim) still earns `~10` partial `shotBonus` (`return ≈ 24`) with zero early landings. Failed `cns-shuffled-s15` and `mlp-s12` hit the same local optimum.

*Retraining and replay:* The 20 per-seed checkpoint JSONs (~789 KB total, unused by the viewer or tests) are omitted from git; retrain into a fresh directory and reproduce `results/scoring/report.json` with:

```bash
D="$HOME/.cache/fly-jumpshot/five-seeds"
FLY_SHOT_BONUS_CAP=1 nice -n 8 node tools/exp_scoring.mjs --dir "$D" --seeds 11,12,13,14,15 --jobs 3 -- --rule legacy --opt ppo --iters 400 --lr 0.003 --eval-every 20 --brain-file brain.json --eval-seed 77777 --eval 200
node tools/eval_scoring.mjs --dir "$D" --brain-file brain.json --json "$D/report.json"
```

### Single-run checkpoints shipped for legacy replay (`seed 1`, `seed 888888`, N = 500)

The checked-in legacy weight files (`weights.json`, `weights-shuffled.json`, `weights-mlp-matched-*.json`) are **single training runs (`seed 1`)**, not the five-seed average above (`55.03%` MaleCNS / `78.76%` shuffled / `99.32%` matched MLP).

> After one PPO training run, the MaleCNS-derived controller scored in 493/500 held-out simulator episodes (98.6%, seed 888888). It made 493 releases. The other seven episodes ended without a pickup. The simulator awards a score for crossing a vertical target plane within 1.076 m of centre at the end of the crossing step. At the interpolated plane, 451/493 releases (91.5%, or 90.2% of all starts) met a stricter 0.53 m centre-offset limit for full-ball clearance. The visible horizontal hoop is illustrative. Shuffled wiring scored in 494/500 episodes.

Evaluated deterministically on **N = 500 held-out starts (`seed 888888`)** disjoint from training (`seed 1`), validation (`seed 4242`), and development cross-checks (`seed 77777`, `seed 31337`). Archived illustration on `seed 1025` (`5.30 m` pre-release fly-to-rim distance): [docs/shot-connectome.png](docs/shot-connectome.png) / [docs/shot-connectome.webp](docs/shot-connectome.webp).

| Controller (single training run) | Params | Training setup | Scores / 500 (`seed 888888`) | 95% Wilson CI | Clear / attempts (`<0.53 m`) | Clear / starts | Fly release dist mean `[min, max]` m | Pickup | Shots/ep | Mean return |
|---|---:|---|---:|---|---:|---:|---:|---:|---:|---:|
| Untrained MaleCNS v2 init (`s=1`) | 2,231 | none | **0 / 500 (0.0%)** | `[0.0%, 0.8%]` | — | 0.0% | — | 0.0% | 0.00 | -2.9 |
| **MaleCNS v2 connectome** (`weights.json`, single run) | **2,231** | PPO, 400 iters, `s=1`, `lr 0.003→0.0003` | **493 / 500 (98.6%)** | `[97.1%, 99.3%]` | 451/493 (91.5%) | 90.2% | 4.78 `[3.95, 5.48]` | 98.6% | 0.99 | 103.1 |
| **Shuffled MaleCNS v2 null** (`weights-shuffled.json`, single run) | **2,231** | PPO, 400 iters, `s=1`, `shuf=1`, `lr 0.003→0.0003` | **494 / 500 (98.8%)** | `[97.4%, 99.4%]` | 378/494 (76.5%) | 75.6% | 4.75 `[3.56, 5.24]` | 98.8% | 0.99 | 102.7 |
| Matched MLP (`weights-mlp-matched-lr001.json`, single run, **retrospective**) | 2,245 | PPO, 400 iters, `s=1`, `lr 0.001→0.0001` | **496 / 500 (99.2%)** | `[98.0%, 99.7%]` | 469/496 (94.6%) | 93.8% | 4.98 `[4.01, 5.94]` | 99.2% | 0.99 | 104.9 |
| Matched MLP (`weights-mlp-matched-lr003.json`, single run, common-LR) | 2,245 | PPO, 400 iters, `s=1`, `lr 0.003→0.0003` | **0 / 500 (0.0%)** | `[0.0%, 0.8%]` | 0/1,944 (0.0%) | 0.0% | — | 99.4% | 3.89 | 28.7 |
| Shipped CEM MLP (`weights-mlp-control.json`, single run) | 773 | CEM, 3000 iters, `s=12345` | **315 / 500 (63.0%)** | `[58.7%, 67.1%]` | 265/357 (74.2%) | 53.0% | 4.77 `[4.37, 5.56]` | 73.4% | 0.71 | 70.7 |
| Analytic damped-ballistic baseline (`tools/analytic_baseline.mjs`) | 0 | pure physics BVP solver (`obs` only) | **500 / 500 (100.0%)** | `[99.2%, 100.0%]` | 460/500 (92.0%) | 92.0% | 5.97 `[5.21, 6.51]` | 100.0% | 1.00 | 103.1 |

*Notes:*
- `weights-mlp-matched-lr001.json` was trained during earlier development (`lr 0.001→0.0001`) and evaluated on `seed 888888` retrospectively; both `lr 0.001` and `lr 0.003` matched-MLP checkpoints are committed.
- On development cross-check banks (`seed 77777`, N=500): CNS `489/500` (`448/489` clear), Shuffled `489/500` (`372/491` clear), Matched MLP `.001` `497/500` (`476/497` clear), Matched MLP `.003` `0/500`, CEM MLP `289/500`, Analytic `500/500`. On `seed 31337` (N=200): CNS `197/200`, Shuffled `199/200`, Matched MLP `.001` `198/200`, Matched MLP `.003` `0/200`, CEM MLP `111/200`, Analytic `200/200`.
- **Causal lesion study (legacy rule, `seed 77777`, N=500, [docs/LESION_STUDY.md](docs/LESION_STUDY.md)):** Silencing each of the 256 `m1` cell types individually (clamping activation `h1[i] = 0`) concentrates drop in `visual_projection` for MaleCNS (mean drop `20.8%`, 38/61 types `≥ 1%`, top `LPLC4`/`LC10c-1` `-97.8%`; vs `0.55%` for `ascending_neuron` and `0.16%` for `cb_intrinsic`), whereas in `cns-shuffled` reliance spreads into `ascending_neuron` (`5.56%` mean) and `cb_intrinsic` (`2.01%` mean) because full shuffling also rewires `W_sens_m1` visual columns onto non-visual types. This shows the connectome policy routes control through its visual-projection pathway rather than bypassing it, while make rate itself ties shuffled wiring (`489/500` vs `489/500`).

---

## Why the connectome previously scored 0%

Four bugs accounted for the original 0.0% connectome rate:

1. **Rank-8 sensory aliasing (`src/brain.js`):** Assigning every observable in a modality the same `W_sens_m1` column reduced `Ws` (`256 x 26`) to numerical rank **8/26**, summing `dx + dy + dz - sin(yaw) - cos(yaw) + ux + uy + uz` into one scalar and `holding + in_reach + cooldown` into one scalar before `m1` ran. Giving each observable a fixed cosine receptive field strictly supported on its MaleCNS modality (`W_sens_m1[i, m] > 0`) restores `rank(Ws) = 26/26`.
2. **Untyped mega-node and 1-hop visual truncation (`tools/build_brain.py`):** Replacing null `type` values with `"untyped"` pooled 47,071 bodies into `m2[0] = "untyped"` (57.6% of visual `m1 -> m2` weight), and 1-hop photoreceptor ranking left only 4 `visual_projection` types (`3/89 pitch, 3/90 yaw, 2/90 thrust, 6/201 grab, 8/199 push` real DNs). Excluding untyped bodies and propagating photoreceptor input 3 hops through `ol_intrinsic` activates 61 `visual_projection` types (`LT51`, `LPLC4`, `LPLC2`, `LLPC1`, `LC4`, …) and raises real top-32 visual-to-actuator reach to `67/87 pitch, 60/86 yaw, 48/86 thrust, 98/201 grab, 124/199 push` (`tools/audit_brain.py`).
3. **Optimizer and reward farming (`src/ppo.js`, `src/sim.js`):** Unpaired 1-episode CEM in ~2,230 dimensions stalled; analytic-gradient PPO with GAE (all 2,231 `cns` actor drive gradients verified against finite differences to `3.4e-11` and all 2,245 `mlp-matched` gradients to `4.5e-11` in `tools/verify_brain.mjs`) plus reward-only `FLY_SHOT_BONUS_CAP=1` (enabled by default throughout) solved the task in 25,600 episodes.
4. **Gain sign-flipping and redundant hot-path math (`src/brain.js`):** Replaced `2 * tanh(p) + 1` (which went negative and inverted explicit hidden Dale polarities) with `exp(log(3) * tanh(p))` in `(1/3, 3)`, precomputed effective gains in `bindParams()`, and fixed `prune.keptFraction`.

---

## Training speed (`npm run bench`)

Measured under `flock` on an AMD Ryzen 7 5700U (Node `v26.14.0`, 3 trials, `pop=48`, `iters=20`):

| Metric | Baseline (`85bbfb8`, v1 brain, 4,160 edges) | Current (`feat/scoring-policy`, v2 brain, 6,686 edges) | Speedup |
|---|---:|---:|---:|
| `sim` rollout | 653,858 steps/s | 723,093 steps/s | 1.11× |
| `mlp` forward / CEM | 355,104/s · 15.36 ms/iter | 775,308/s · 7.44 ms/iter | 2.18× / 2.06× |
| `cns` forward / CEM | 19,625/s · 148.18 ms/iter | 42,857/s · 39.91 ms/iter | **2.18× / 3.71×** |

---

## Stated approximations

- **Connectome pruning:** 151.9M MaleCNS edges are collapsed to a 3-layer cell-type backbone (`256 m1 -> 512 m2 -> 8 motor domains`), with 3-hop optic-lobe visual propagation into `W_sens_m1` and top-32 outgoing `m1 -> m2` sparsification.
- **Inferred signs:** Neurotransmitter consensus predictions are mapped to `+1`/`-1` by weighted vote, defaulting to `+1` on ties or missing evidence (7 `m1` and 27 `m2` types defaulted).
- **Sensory mapping:** The simulator provides 26 scalar state observables rather than a retina; mapping observables onto MaleCNS modalities (including ball velocity onto olfaction) and cosine receptive fields within `W_sens_m1 > 0` is hand-specified.
- **Readout weights:** Readout driver *sets* are fixed by MaleCNS muscle innervation (`wm`, `fl`, `hl+ml`), while scalar readout weights start from MaleCNS synapse counts and are trained without a sign constraint.
- **Collision model:** `--rule hoop` tests strict whole-ball clearance (`offset < 0.53 m`) at the interpolated downward crossing of `y = 3.70 m` with no physical rim or backboard collisions.

---

## Quickstart

Zero npm dependencies (pure ES modules on Node 22+; Python 3 with `pyarrow` + `numpy` only if rebuilding `brain.json` from the ~1.1 GB MaleCNS feather files).

```bash
# Run full JS test suite (physics, hoop rule, connectome, stats, shuffle, review regression, browser E2E)
npm test

# Run gradient, rank, and shuffle invariant checks
node tools/verify_brain.mjs

# Run Python connectome builder/auditor tests (works with stdlib python3; skips synthetic pyarrow tests if absent)
python3 -m unittest discover -s test -p 'test_*.py' -v

# Replay legacy vertical-target checkpoints on held-out seed 888888 (N=500)
node tools/eval_weights.mjs weights.json --eval 500 --eval-seed 888888
node tools/eval_weights.mjs weights-shuffled.json --eval 500 --eval-seed 888888
node tools/eval_weights.mjs weights-mlp-matched-lr001.json --eval 500 --eval-seed 888888
node tools/eval_weights.mjs weights-mlp-matched-lr003.json --eval 500 --eval-seed 888888
node tools/eval_weights.mjs weights-mlp-control.json --eval 500 --eval-seed 888888
node tools/analytic_baseline.mjs --episodes 500 --seed 888888

# Benchmark physics, forward pass, and CEM iteration throughput
npm run bench

# Launch browser viewer (horizontal hoop pilot by default; legacy target selectable)
npm run serve   # http://127.0.0.1:8080/
```

---

## Repository layout

```
src/config.js                  world, physics, and reward constants
src/rule.js                    scoring rule validation (hoop | legacy)
src/sim.js                     3-DOF fly dynamics, ball physics, hoop & legacy scoring, reward
src/brain.js                   MaleCNS connectome forward/backward pass, rank-26 sensory RF, wiring shuffle
src/shuffle.js                 standalone constrained Maslov-Sneppen null generator & invariant verifier
src/stats.js                   zero-dep statistical inference (Wilson CI, bootstrap, exact permutation, McNemar)
src/policy.js                  tanh MLP baseline (arbitrary hidden size for parameter matching)
src/factory.js                 controller factory (cns, cns-shuffled, mlp-matched, mlp)
src/ppo.js                     analytic-gradient PPO + GAE trainer
src/es.js / src/cem.js         evolution-strategies and CEM gradient-free trainers
web/ & index.html              browser viewer (3D canvas, chase/sideline/broadcast, keyboard flight, worker trainer)
tools/build_brain.py           MaleCNS v1.0 streaming backbone builder (3-hop visual, untyped excluded)
tools/audit_brain.py           connectome topology, reachability, Dale polarity, and SVD rank auditor
tools/train.mjs                headless trainer with --rule hoop|legacy and --validation-only
tools/eval_weights.mjs         reproducible held-out evaluator for saved weight files
tools/eval_scoring.mjs         five-seed legacy experiment replay & preflight verifier
tools/exp_scoring.mjs          multi-seed comparison runner
tools/hoop_experiment.mjs      gated staged launcher for the horizontal-hoop five-seed comparison
tools/analytic_baseline.mjs    pure-physics damped-ballistic BVP baseline controller (hoop & legacy)
tools/diagnose_policy.mjs      causal lesion study & failure-mode analyzer (hoop & legacy)
tools/capture_demo.mjs         headless Chromium + ffmpeg made-shot screenshot/clip capture
tools/bench.mjs                physics, forward-pass, and CEM throughput benchmark harness
tools/verify_brain.mjs         automated rank, finite-difference gradient, and shuffle invariant checker
docs/HOOP_PROTOCOL.md          locked horizontal-hoop five-seed evaluation protocol (seed 731946217)
docs/SCORING.md                five-seed legacy vertical-target report, diagnosis, and repro commands
docs/SCORING_RUNS.md           per-seed legacy measurements (seeds 11-15 on 5,000-start bank 610246)
docs/EVALUATION_PROTOCOL.md    earlier legacy-rule evaluation protocol (seed 900001)
docs/LESION_STUDY.md           legacy-rule causal lesion comparison (MaleCNS vs shuffled null, N=500)
results/scoring/report.json    machine-readable five-seed legacy report (20 checkpoints omitted; retrain via docs/SCORING.md)
test/                          zero-dependency JS (`node:test`) and Python (`unittest`) test suites
brain.json                     pruned MaleCNS v1.0 backbone (CC-BY 4.0)
weights-hoop-pilot.json        horizontal-hoop MaleCNS pilot (seed 1, 89/100 validation, MIT)
weights.json                   legacy-rule MaleCNS v2 parameters (seed 1, MIT)
weights-shuffled.json          legacy-rule shuffled control parameters (seed 1, MIT)
weights-mlp-matched-lr001.json legacy-rule 2,245-param PPO matched MLP (seed 1, lr 0.001->0.0001, MIT)
weights-mlp-matched-lr003.json legacy-rule 2,245-param PPO matched MLP (seed 1, lr 0.003->0.0003, MIT)
weights-mlp-control.json       legacy-rule 773-param CEM MLP control (seed 12345, MIT)
```

---

## License

Code and trained parameter files (`weights*.json`) are **MIT** — see [LICENSE](LICENSE).

`brain.json` is derived from the **MaleCNS v1.0** connectome and is **not** covered by MIT; it remains under **Creative Commons Attribution 4.0 International (CC-BY 4.0)**:

> Berg, S. et al. *A complete male fruit fly connectome.* **Cell** 189(18), 5504–5526 (2026). Data: <https://male-cns.janelia.org/>
