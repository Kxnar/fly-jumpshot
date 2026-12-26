# ts fly ballin

A simulated fruit fly learns to grab a basketball and shoot it through a target using a feed-forward policy constrained by a pruned, cell-type-level graph from the **MaleCNS v1.0** male *Drosophila* connectome, with engineered sensory tuning and learned motor readouts.

![MaleCNS connectome jump shot](docs/shot-connectome.png)

*(Selected illustration, not a test split: animated broadcast capture of a made shot on `seed 1025` — `5.30 m` fly-to-rim release distance, `0.334 m` rim-plane offset at step end / `0.398 m` interpolated — is at [docs/shot-connectome.webp](docs/shot-connectome.webp).)*

```
26 obs ──▶ modality-constrained receptive fields (rank 26/26)
       ──▶ 256 m1 relays (61 visual_projection, 101 cb_intrinsic, 93 AN, 1 vis_cent)
       ──▶ 512 m2 descending neurons (480 DN, 26 vnc_eff, 5 eff_asc, 1 eff_desc)
       ──▶ 5 actuators via MaleCNS muscle domains (wm -> pitch/yaw/thrust, fl -> grab, hl+ml -> push)
```

Fixed from MaleCNS v1.0: `W_m1_m2` synapse weights (top-32 per `m1`, 6,686 edges keeping 71.4% of log-compressed weight and 95.4% of raw synapses between the selected layers), inferred cell-type polarities (`sign1`, `sign2`), sensory modality support (`W_sens_m1 > 0`), and motor driver sets. Trained (2,231 stored actor parameters, of which 1,952 reach an output and change from initialization): positive log-gains (`exp(log(3) * tanh(p))` in `(1/3, 3)`, preserving the explicit polarity signs on the fixed hidden connections), per-node biases, and 659 readout weights over the fixed driver sets. The readout weights are unrestricted in sign (324 are negative in `weights.json`), so readouts can reverse an `m2` cell's effective influence separately per actuator.

---

## Results

> After one PPO training run, the MaleCNS-derived controller scored in 493/500 held-out simulator episodes (98.6%, seed 888888). It made 493 releases. The other seven episodes ended without a pickup. The simulator awards a score for crossing a vertical target plane within 1.076 m of centre at the end of the crossing step. At the interpolated plane, 451/493 releases (91.5%, or 90.2% of all starts) met a stricter 0.53 m centre-offset limit for full-ball clearance. The visible horizontal hoop is illustrative. Shuffled wiring scored in 494/500 episodes.

All physics constants, hoop coordinates, initial spawns, observations, and the scoring condition in `src/sim.js` are unchanged from `main`. `FLY_SHOT_BONUS_CAP=1` is reward-only, enabled by default throughout, capping repeated per-episode `shotBonus` payouts to the running episode maximum so an optimizer cannot accumulate repeated +40 bonuses via weak tap-and-regrab loops.

Evaluated deterministically on **N = 500 held-out starts (`seed 888888`)** disjoint from training (`seed 1`), validation (`seed 4242`), and development cross-checks (`seed 77777`, `seed 31337`). Locked seed `900001` remains untouched for the pre-registered multi-seed protocol (`docs/EVALUATION_PROTOCOL.md`).

| Controller | Params | Training setup | Scores / 500 (`seed 888888`) | 95% Wilson CI | Clear / attempts (`<0.53 m`) | Clear / starts | Fly release dist mean `[min, max]` m | Pickup | Shots/ep | Mean return |
|---|---:|---|---:|---|---:|---:|---:|---:|---:|---:|
| Untrained MaleCNS v2 init (`s=1`) | 2,231 | none | **0 / 500 (0.0%)** | `[0.0%, 0.8%]` | — | 0.0% | — | 0.0% | 0.00 | -2.9 |
| **MaleCNS v2 connectome** (`weights.json`) | **2,231** | PPO, 400 iters, `s=1`, `lr 0.003→0.0003` | **493 / 500 (98.6%)** | `[97.1%, 99.3%]` | 451/493 (91.5%) | 90.2% | 4.78 `[3.95, 5.48]` | 98.6% | 0.99 | 103.1 |
| **Shuffled MaleCNS v2 null** (`weights-shuffled.json`) | **2,231** | PPO, 400 iters, `s=1`, `shuf=1`, `lr 0.003→0.0003` | **494 / 500 (98.8%)** | `[97.4%, 99.4%]` | 378/494 (76.5%) | 75.6% | 4.75 `[3.56, 5.24]` | 98.8% | 0.99 | 102.7 |
| Matched MLP (`weights-mlp-matched-lr001.json`, **evaluated retrospectively**) | 2,245 | PPO, 400 iters, `s=1`, `lr 0.001→0.0001` | **496 / 500 (99.2%)** | `[98.0%, 99.7%]` | 469/496 (94.6%) | 93.8% | 4.98 `[4.01, 5.94]` | 99.2% | 0.99 | 104.9 |
| Matched MLP (`weights-mlp-matched-lr003.json`, common-LR run) | 2,245 | PPO, 400 iters, `s=1`, `lr 0.003→0.0003` | **0 / 500 (0.0%)** | `[0.0%, 0.8%]` | 0/1,944 (0.0%) | 0.0% | — | 99.4% | 3.89 | 28.7 |
| Shipped CEM MLP (`weights-mlp-control.json`) | 773 | CEM, 3000 iters, `s=12345` | **315 / 500 (63.0%)** | `[58.7%, 67.1%]` | 265/357 (74.2%) | 53.0% | 4.77 `[4.37, 5.56]` | 73.4% | 0.71 | 70.7 |
| Analytic damped-ballistic baseline (`tools/analytic_baseline.mjs`) | 0 | pure physics BVP solver (`obs` only) | **500 / 500 (100.0%)** | `[99.2%, 100.0%]` | 460/500 (92.0%) | 92.0% | 5.97 `[5.21, 6.51]` | 100.0% | 1.00 | 103.1 |

*Notes on the table:*
- `weights-mlp-matched-lr001.json` was trained during earlier development (`lr 0.001 → 0.0001`, before the default changed to `0.003`) and evaluated on `seed 888888` retrospectively; both `lr 0.001 → 0.0001` and `lr 0.003 → 0.0003` checkpoints are committed for transparency.
- Release distances are measured from fly to rim centre immediately before release; across all simulated makes above, the ball centre was at least 4 m from the rim on release (`≥ 4 m` fly-to-rim: 492/493 CNS, 492/494 shuffled, 496/496 matched MLP `0.001`, 315/315 CEM MLP, 500/500 analytic).
- On the two development cross-check banks for the same `seed 1` checkpoints:
  - **`seed 77777` (N = 500):** CNS **489/500 (97.8%)** (`448/489` clear), Shuffled **489/500 (97.8%)** (`372/491` clear), Matched MLP `.001` **497/500 (99.4%)** (`476/497` clear), Matched MLP `.003` **0/500 (0.0%)**, CEM MLP **289/500 (57.8%)**, Analytic **500/500 (100.0%)**.
  - **`seed 31337` (N = 200):** CNS **197/200 (98.5%)** (`177/197` clear), Shuffled **199/200 (99.5%)** (`150/199` clear), Matched MLP `.001` **198/200 (99.0%)** (`190/198` clear), Matched MLP `.003` **0/200 (0.0%)**, CEM MLP **111/200 (55.5%)**, Analytic **200/200 (100.0%)**.

### Does the connectome wiring help?

**A controller built on fixed fly wiring can learn this task, and so far neither shuffled wiring nor an ordinary network of the same size does worse.**

- On `seed 1` (`seed 888888`, N = 500), the MaleCNS v2 connectome (`493/500 = 98.6%`), the degree-, polarity-, pruned-cut-, and driver-count-preserving shuffled null (`494/500 = 98.8%`), and the retrospectively evaluated parameter-matched MLP at `lr 0.001 → 0.0001` (`496/500 = 99.2%`) all score near ceiling. At the common `lr 0.003 → 0.0003`, the single-seed matched MLP failed (`0/500`), whereas on validation (`seed 4242`) during `seed 1` training the shuffled connectome reached 81% vs 51% for real at iteration 140 and the real connectome reached 93% vs 83% for shuffled at iteration 160.
- The exploratory clearance gap on this single pair (`451/493` CNS vs `378/494` shuffled) is from one seed and one shuffle and is not evidence of a general biological advantage. A multi-seed controlled comparison across `cns`, `cns-shuffled`, `mlp-matched`, and `mlp` is needed before drawing conclusions across seeds.

---

## Why the connectome previously scored 0%

Four bugs accounted for the original 0.0% connectome rate:

1. **Rank-8 sensory aliasing (`src/brain.js`):** Assigning every observable in a modality the same `W_sens_m1` column reduced `Ws` (`256 x 26`) to numerical rank **8/26**, summing `dx + dy + dz - sin(yaw) - cos(yaw) + ux + uy + uz` into one scalar and `holding + in_reach + cooldown` into one scalar before `m1` ran. Even exact supervised Adam distillation of the scoring MLP through that rank-8 map scored 0.0%. Fixed by giving each observable a distinct receptive-field pattern strictly supported on its MaleCNS modality (`W_sens_m1[i, m] > 0`), restoring `rank(Ws) = 26/26`.
2. **Untyped mega-node and 1-hop visual truncation (`tools/build_brain.py`):** Replacing null `type` values with `"untyped"` pooled 47,071 bodies into `m2[0] = "untyped"`, which received inputs from 256/256 `m1` relays (57.6% of visual `m1 -> m2` weight). Ranking `m1` by 1-hop photoreceptor input selected 21 early lamina/medulla `ol_intrinsic` cells and only 4 `visual_projection` types, leaving just **3/89 pitch, 3/90 yaw, 2/90 thrust, 6/201 grab, and 8/199 push** real descending neurons receiving visual input. Excluding untyped bodies and propagating photoreceptor input 3 hops through `ol_intrinsic` activates 61 `visual_projection` types (`LT51`, `LPLC4`, `LPLC2`, `LLPC1`, `LC4`, `LC23`, …) and raises real top-32 visual-to-actuator descending reach to **67/87 pitch, 60/86 yaw, 48/86 thrust, 98/201 grab, and 124/199 push** (`tools/audit_brain.py`).
3. **Optimizer and reward farming (`src/ppo.js`, `src/sim.js`):** Unpaired 1-episode CEM in ~2,230 dimensions stalled; analytic-gradient PPO with GAE (`src/ppo.js`; all 2,231 `cns` actor drive gradients verified against finite differences to `3.4e-11` and all 2,245 `mlp-matched` gradients to `4.5e-11` on a random input in `tools/verify_brain.mjs`) plus reward-only `FLY_SHOT_BONUS_CAP=1` (enabled by default throughout) solved the task in 25,600 episodes.
4. **Gain sign-flipping and redundant hot-path math (`src/brain.js`):** Replaced `2 * tanh(p) + 1` (which went negative and inverted explicit hidden Dale polarities) with `exp(log(3) * tanh(p))` in `(1/3, 3)`, precomputed effective gains in `bindParams()`, and fixed `prune.keptFraction` (which previously reported 100.0% instead of the kept top-32 share).

---

## Training speed (`npm run bench`)

Measured under `flock` on an AMD Ryzen 7 5700U (Node `v26.14.0`, 3 trials, `pop=48`, `iters=20`):

| Metric | Baseline (`85bbfb8`, v1 brain, 4,160 edges) | Current (`feat/scoring-policy`, v2 brain, 6,686 edges) | Speedup |
|---|---:|---:|---:|
| `sim` rollout | 653,858 steps/s | 723,093 steps/s | 1.11× |
| `mlp` forward / CEM | 355,104/s · 15.36 ms/iter | 775,308/s · 7.44 ms/iter | 2.18× / 2.06× |
| `cns` forward / CEM | 19,625/s · 148.18 ms/iter | 42,857/s · 39.91 ms/iter | **2.18× / 3.71×** |

---

## Stated approximations & simulator notes

- **Connectome pruning:** 151.9M MaleCNS edges are collapsed to a 3-layer cell-type backbone (`256 m1 -> 512 m2 -> 8 motor domains`), with 3-hop optic-lobe visual propagation into `W_sens_m1` and top-32 outgoing `m1 -> m2` sparsification.
- **Inferred signs:** Neurotransmitter consensus predictions are mapped to `+1`/`-1` by weighted vote, defaulting to `+1` on ties or missing evidence (7 `m1` and 27 `m2` types defaulted).
- **Sensory mapping:** The simulator provides 26 scalar state observables rather than a retina; mapping observables onto MaleCNS modalities (including ball velocity onto olfaction) and cosine receptive fields within `W_sens_m1 > 0` is hand-specified.
- **Readout weights:** Readout driver *sets* are fixed by MaleCNS muscle innervation (`wm`, `fl`, `hl+ml`), while scalar readout weights start from MaleCNS synapse counts and are trained without a sign constraint.
- **Simulator geometry (unchanged from `main`):** The drawn hoop in the browser viewer is horizontal, while `src/sim.js` awards a score when the ball centre crosses the vertical target plane `z = HOOP.z (-12.0)` with `v.z < -0.1` within radius `HOOP.r + 0.3 * BALL_R = 1.076 m` at the end of the crossing step, with no rim or backboard collision and no downward-crossing requirement.

---

## Quickstart

Zero npm dependencies (pure ES modules on Node 22+; Python 3 with `pyarrow` + `numpy` only if rebuilding `brain.json` from the ~1.1 GB MaleCNS feather files).

```bash
# Run full JS test suite (physics, connectome, stats, shuffle, browser E2E if Chromium present)
npm test

# Run gradient, rank, and shuffle invariant checks
node tools/verify_brain.mjs

# Run Python connectome builder/auditor tests (works with stdlib python3; skips synthetic pyarrow tests if absent)
python3 -m unittest discover -s test -p 'test_*.py' -v

# Evaluate shipped checkpoints on held-out seed 888888 (N=500)
node tools/eval_weights.mjs weights.json --eval 500 --eval-seed 888888
node tools/eval_weights.mjs weights-shuffled.json --eval 500 --eval-seed 888888
node tools/eval_weights.mjs weights-mlp-matched-lr001.json --eval 500 --eval-seed 888888
node tools/eval_weights.mjs weights-mlp-matched-lr003.json --eval 500 --eval-seed 888888
node tools/eval_weights.mjs weights-mlp-control.json --eval 500 --eval-seed 888888
node tools/analytic_baseline.mjs --episodes 500 --seed 888888

# Reproduce the single-seed PPO training setup to a new file (does not overwrite weights.json)
node tools/train.mjs --brain cns --iters 400 --seed 1 --lr 0.003 --eval-every 20 --eval-seed 31337 --eval 200 --out /tmp/cns-s1.json

# Run a multi-seed comparison into a fresh output directory (pass trainer flags after --)
node tools/exp_scoring.mjs --dir /tmp/exp-scoring --seeds 1,2,3,4,5 --jobs 2 -- --opt ppo --iters 400 --lr 0.003 --eval-every 20

# Benchmark physics, forward pass, and CEM iteration throughput
npm run bench

# Launch browser viewer (chase / sideline / broadcast cameras, keyboard flight, in-worker training)
npm run serve   # http://127.0.0.1:8080/
```

To rebuild `brain.json` from raw MaleCNS v1.0 feather files (`https://storage.googleapis.com/flyem-male-cns/v1.0/connectome-data/flat-connectome/`):

```bash
python3 tools/build_brain.py --data-dir /path/to/malecns-feather --out brain.json
python3 tools/audit_brain.py brain.json
```

---

## Repository layout

```
src/config.js                  world, physics, and reward constants
src/sim.js                     3-DOF fly dynamics, ball physics, target-plane scoring, reward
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
tools/train.mjs                headless trainer with separate train/validation/held-out streams
tools/eval_weights.mjs         reproducible held-out evaluator for saved weight files
tools/exp_scoring.mjs          multi-seed comparison runner
tools/analytic_baseline.mjs    pure-physics damped-ballistic BVP baseline controller
tools/capture_demo.mjs         headless Chromium + ffmpeg made-shot screenshot/clip capture
tools/bench.mjs                physics, forward-pass, and CEM throughput benchmark harness
tools/verify_brain.mjs         automated rank, finite-difference gradient, and shuffle invariant checker
docs/EVALUATION_PROTOCOL.md    pre-registered multi-seed evaluation protocol (locked seed 900001)
test/                          zero-dependency JS (`node:test`) and Python (`unittest`) test suites
brain.json                     pruned MaleCNS v1.0 backbone (CC-BY 4.0)
weights.json                   trained MaleCNS v2 connectome parameters (seed 1, MIT)
weights-shuffled.json          trained degree+sign+driver-preserving shuffled control parameters (seed 1, MIT)
weights-mlp-matched-lr001.json trained 2,245-param PPO matched MLP parameters (seed 1, lr 0.001->0.0001, MIT)
weights-mlp-matched-lr003.json trained 2,245-param PPO matched MLP parameters (seed 1, lr 0.003->0.0003, MIT)
weights-mlp-control.json       trained 773-param CEM MLP control parameters (seed 12345, MIT)
```

---

## License

Code and trained parameter files (`weights*.json`) are **MIT** — see [LICENSE](LICENSE).

`brain.json` is derived from the **MaleCNS v1.0** connectome and is **not** covered by MIT; it remains under **Creative Commons Attribution 4.0 International (CC-BY 4.0)**:

> Berg, S. et al. *A complete male fruit fly connectome.* **Cell** 189(18), 5504–5526 (2026). Data: <https://male-cns.janelia.org/>
