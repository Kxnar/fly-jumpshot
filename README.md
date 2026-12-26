# ts fly ballin

A simulated fruit fly learns to grab a basketball and shoot it through a hoop using a controller pruned from the **MaleCNS v1.0** male *Drosophila* connectome. Biology supplies the fixed internal wiring, cell polarities, and muscle-domain driver sets; reinforcement learning supplies the basketball.

## Horizontal hoop

The connectome pilot made **89/100 validation shots** on seed 4242. One training run (seed 1) selected iteration 320 of 400. These same starts selected the checkpoint. The analytic controller made **500/500** on development seed 4343. The [five-seed comparison](docs/HOOP_PROTOCOL.md) uses a separate final bank.

![Horizontal hoop pilot on the first validation start](docs/hoop-pilot.png)

Run `npm run serve` and open [the viewer](http://127.0.0.1:8080/) to watch the pilot. Select **legacy target** to replay the old controllers. The pilot weights contain the selected parameters and validation count only, with no held-out result.

Use `--rule hoop` for basketball. A free ball must cross the horizontal ring at y = 3.70 m from above. The simulator interpolates x and z between the two 50 ms samples and requires a centre offset strictly below 0.95 − 0.42 = **0.53 m**. This tests clearance at the crossing only. There are no rim or backboard collisions. The 4 m release threshold affects shaping only.

All controllers keep the same 26 observations, five commands, start distribution and flight physics. The carrying target already gives the rim direction and range. The release bonus now measures closest approach during descent, using the simulated drag and the actual ball position at release. This gives partial credit to shots that fall short. A make on the release step also earns the score bonus. After 140 decisions a pending shot can finish descending without further actions or shaping. No other reward coefficients change.

```sh
node tools/analytic_baseline.mjs --rule hoop --seed 4343 --episodes 500
node tools/train.mjs --rule hoop --brain cns --seed 1 --iters 400 --lr 0.003 --eval-every 20 --val-seed 4242 --val 100 --validation-only --out pilot.json
node tools/capture_demo.mjs --rule hoop --brain cns --seed 4242 --out-image shot.png
node tools/serve.mjs
# Open http://127.0.0.1:8080/?rule=hoop&weights=pilot.json
```

Training and the analytic CLI default to `--rule legacy`. Replay, capture and the viewer infer the rule from the weights. Untagged files use `legacy`. An explicit conflicting rule rejects those weights. The viewer draws the legacy vertical disc or the horizontal hoop and freezes the scoring frame. Without compatible weights you can fly manually or train in the browser. The validation-only trainer never runs a final evaluation.

```
26 obs ──▶ modality-constrained receptive fields (rank 26/26)
       ──▶ 256 m1 relays (61 visual_projection, 101 cb_intrinsic, 93 AN, 1 vis_cent)
       ──▶ 512 m2 descending neurons (480 DN, 26 vnc_eff, 5 eff_asc, 1 eff_desc)
       ──▶ 5 actuators via MaleCNS muscle domains (wm -> pitch/yaw/thrust, fl -> grab, hl+ml -> push)
```

Fixed from MaleCNS v1.0: `W_m1_m2` synapse weights (top-32 per `m1`, 6,686 edges keeping 71.4% of synapse weight), Dale's-law neuron polarities (`sign1`, `sign2`), sensory modality support (`W_sens_m1 > 0`), and motor driver sets. Trained (2,231 scalars): positive log-gains (`exp(log(3) * tanh(p)) in (1/3, 3)` so training cannot invert cell polarity), per-node biases, and readout weights over the fixed driver sets.

---

## Legacy vertical-target results

The following historical scores and [archived clip](docs/shot-connectome.webp) use the legacy vertical target. The old clip drew a horizontal ring even though the simulator checked the vertical plane. The release bonus cap defaults to 1 for both rules in every mode and affects reward only.

Evaluated deterministically on **N = 500 held-out starts (`seed 888888`)** never used in training, validation (`seed 4242`), or development checks (`seed 77777`, `seed 31337`). Locked seed `900001` remains untouched for a future full multi-seed protocol run.

| Controller | Trainable params | Training setup | Held-out makes (`seed 888888`, N=500) | 95% Wilson CI | Pickup | Shots/ep | Mean return |
|---|---:|---|---:|---|---:|---:|---:|
| Untrained MaleCNS v2 init (`s=1`) | 2,231 | none | **0 / 500 (0.0%)** | `[0.0%, 0.8%]` | 0.0% | 0.00 | -2.9 |
| **MaleCNS v2 connectome** (`weights.json`) | **2,231** | PPO, 400 iters, **1 seed (`s=1`)** | **493 / 500 (98.6%)** | `[97.1%, 99.3%]` | 98.6% | 0.99 | 103.1 |
| **Shuffled MaleCNS v2 null** (`weights-shuffled.json`) | **2,231** | PPO, 400 iters, **1 seed (`s=1`, `shuf=1`)** | **494 / 500 (98.8%)** | `[97.4%, 99.4%]` | 98.8% | 0.99 | 102.7 |
| Matched MLP (`26x70x5`, `s=1`) | 2,245 | PPO, 400 iters, **1 seed (`s=1`, `lr=3e-3`)** | **0 / 500 (0.0%)** | `[0.0%, 0.8%]` | 99.4% | 3.89 | 28.7 |
| Shipped MLP control (`weights-mlp-control.json`) | 773 | CEM, 3000 iters, 1 seed (`s=12345`) | **315 / 500 (63.0%)** | `[58.7%, 67.1%]` | 73.4% | 0.71 | 70.7 |
| Analytic damped-ballistic baseline | 0 | pure physics BVP solver (`obs` only) | **500 / 500 (100.0%)** | `[99.2%, 100.0%]` | 100.0% | 1.00 | 103.1 |

Cross-check on additional held-out start sets for the same `seed 1` checkpoints:
- **`seed 77777` (N = 500):** MaleCNS v2 **489/500 (97.8%, CI `[96.1%, 98.8%]`)**, Shuffled MaleCNS v2 **489/500 (97.8%, CI `[96.1%, 98.8%]`)**, Shipped CEM MLP **289/500 (57.8%, CI `[53.4%, 62.1%]`)**, Analytic baseline **500/500 (100.0%)**.
- **`seed 31337` (N = 200):** MaleCNS v2 **197/200 (98.5%, CI `[95.7%, 99.5%]`)**, Shuffled MaleCNS v2 **199/200 (99.5%, CI `[97.2%, 99.9%]`)**, Shipped CEM MLP **111/200 (55.5%, CI `[48.6%, 62.2%]`)**, Analytic baseline **200/200 (100.0%)**.

### Does the connectome wiring help?

**Not on the single completed training seed, and the multi-seed question remains open.**

- On `seed 1`, the real MaleCNS v2 connectome (`493/500 = 98.6%`) and the degree-, polarity-, pruned-cut-, and driver-count-preserving shuffled null (`494/500 = 98.8%`) tie on held-out starts. During training on `seed 1`, the shuffled graph reached 81% validation scoring by iteration 140 versus 51% for the real connectome; spectral analysis of the signed top-32 `W_m1_m2` matrix shows why: biological cell-type modularity gives lower participation ratio (`36.5`, `p95|cos| = 0.362`) than degree-preserving random rewiring (`98.5`, `p95|cos| = 0.126`).
- Because only **one training seed (`seed 1`)** completed for `cns`, `cns-shuffled`, and `mlp-matched` (and `mlp-matched` collapsed on that seed at `lr=3e-3` while the smaller CEM MLP scored `63.0%`), these numbers **do not yet establish a statistically significant multi-seed comparison**. Run `node tools/exp_scoring.mjs` across 5–10 seeds (and sweep `mlp-matched` learning rate on dev seeds) before drawing conclusions on wiring advantage.

---

## Why the connectome previously scored 0%

Four bugs accounted for the original 0.0% connectome rate:

1. **Rank-8 sensory aliasing (`src/brain.js`):** Assigning every observable in a modality the same `W_sens_m1` column reduced `Ws` (`256 x 26`) to numerical rank **8/26**, summing `dx + dy + dz - sin(yaw) - cos(yaw) + ux + uy + uz` into one scalar and `holding + in_reach + cooldown` into one scalar before `m1` ran. Even exact supervised Adam distillation of the scoring MLP through that rank-8 map scored 0.0%. Fixed by giving each observable a distinct receptive-field pattern strictly supported on its MaleCNS modality (`W_sens_m1[i, m] > 0`), restoring `rank(Ws) = 26/26`.
2. **Untyped mega-node and 1-hop visual truncation (`tools/build_brain.py`):** Replacing null `type` values with `"untyped"` pooled 47,071 bodies into `m2[0] = "untyped"`, which received inputs from 256/256 `m1` relays (57.6% of visual `m1 -> m2` weight). Ranking `m1` by 1-hop photoreceptor input selected 21 early lamina/medulla `ol_intrinsic` cells and only 4 `visual_projection` types, leaving just **3/89 pitch, 3/90 yaw, 2/90 thrust, 6/201 grab, and 8/199 push** real descending neurons receiving visual input. Excluding untyped bodies and propagating photoreceptor input 3 hops through `ol_intrinsic` activates 61 `visual_projection` types (`LT51`, `LPLC4`, `LPLC2`, `LLPC1`, `LC4`, `LC23`, …) and raises real top-32 visual-to-actuator descending reach to **67/87 pitch, 60/86 yaw, 48/86 thrust, 98/201 grab, and 124/199 push** (`tools/audit_brain.py`).
3. **Optimizer and reward farming (`src/ppo.js`, `src/sim.js`):** Unpaired 1-episode CEM in ~2,230 dimensions stalled; analytic-gradient PPO with GAE (`src/ppo.js`, verified against finite differences to `5.3e-11` across all parameters) plus `FLY_SHOT_BONUS_CAP=1` solved both connectome and shuffled arms in 25,600 episodes.
4. **Gain sign-flipping and redundant hot-path math (`src/brain.js`):** Replaced `2 * tanh(p) + 1` (which went negative and inverted Dale polarities) with `exp(log(3) * tanh(p)) in (1/3, 3)`, precomputed effective gains in `bindParams()`, and fixed `prune.keptFraction` (which previously reported 100.0% instead of the kept top-32 share).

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
- **Sensory mapping:** The simulator provides 26 scalar state observables rather than a retina; mapping observables onto MaleCNS modalities and receptive-field sub-populations within `W_sens_m1 > 0` is hand-specified.
- **Readout weights:** Readout driver *sets* are fixed by MaleCNS muscle innervation (`wm`, `fl`, `hl+ml`), while scalar readout weights start from MaleCNS synapse counts and are trained.
- **Legacy geometry** Scoring checks crossing the vertical rim plane `z = HOOP.z (-12.0)` with `v.z < -0.1` inside radius `HOOP.r + 0.3 * BALL_R = 1.076 m`, and `src/sim.js` has no backboard collision despite `BOARD_RESTITUTION` being defined in `src/config.js`.

---

## Quickstart

Zero npm dependencies (pure ES modules on Node 22+; Python 3 with `pyarrow` + `numpy` only if rebuilding `brain.json` from the ~1.1 GB MaleCNS feather files).

```bash
# Run full JS test suite (physics, connectome, browser E2E if Chromium present)
npm test

# Run gradient, rank, and shuffle invariant checks
node tools/verify_brain.mjs

# Run Python connectome builder/auditor tests (works with stdlib python3; skips synthetic pyarrow tests if absent)
python3 -m unittest discover -s test -p 'test_*.py' -v

# Evaluate shipped checkpoints on held-out seed 888888 (N=500)
node tools/eval_weights.mjs weights.json --eval 500 --eval-seed 888888
node tools/eval_weights.mjs weights-shuffled.json --eval 500 --eval-seed 888888
node tools/eval_weights.mjs weights-mlp-control.json --eval 500 --eval-seed 888888
node tools/analytic_baseline.mjs --episodes 500 --seed 888888

# Train a legacy checkpoint without overwriting shipped weights
node tools/train.mjs --rule legacy --brain cns --iters 400 --seed 1 --eval-every 20 --out legacy-run.json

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
src/config.js              world, physics, and reward constants
src/sim.js                 3-DOF fly dynamics, ball physics, rim-plane scoring, reward
src/brain.js               MaleCNS connectome forward/backward pass, rank-26 sensory RF, wiring shuffle
src/shuffle.js             standalone constrained Maslov-Sneppen null generator & invariant verifier
src/policy.js              tanh MLP baseline (arbitrary hidden size for parameter matching)
src/factory.js             controller factory (cns, cns-shuffled, mlp-matched, mlp)
src/ppo.js                 analytic-gradient PPO + GAE trainer
src/es.js / src/cem.js     evolution-strategies and CEM gradient-free trainers
web/ & index.html          browser viewer (3D canvas, chase/sideline/broadcast, keyboard flight, worker trainer)
tools/build_brain.py       MaleCNS v1.0 streaming backbone builder (3-hop visual, untyped excluded)
tools/audit_brain.py       connectome topology, reachability, Dale polarity, and SVD rank auditor
tools/train.mjs            headless trainer with separate train/validation/held-out streams
tools/eval_weights.mjs     reproducible held-out evaluator for saved weight files
tools/exp_scoring.mjs      multi-seed comparison runner
tools/analytic_baseline.mjs pure-physics damped-ballistic BVP baseline controller
tools/capture_demo.mjs     headless Chromium + ffmpeg made-shot screenshot/clip capture
tools/bench.mjs            physics, forward-pass, and CEM throughput benchmark harness
tools/verify_brain.mjs     automated rank, finite-difference gradient, and shuffle invariant checker
test/                      zero-dependency JS (`node:test`) and Python (`unittest`) test suites
brain.json                 pruned MaleCNS v1.0 backbone (CC-BY 4.0)
weights.json               trained MaleCNS v2 connectome parameters (seed 1, MIT)
weights-shuffled.json      trained degree+sign+driver-preserving shuffled control parameters (seed 1, MIT)
weights-mlp-control.json   trained 773-param CEM MLP control parameters (seed 12345, MIT)
```

---

## License

Code and trained parameter files (`weights.json`, `weights-shuffled.json`, `weights-mlp-control.json`) are **MIT** — see [LICENSE](LICENSE).

`brain.json` is derived from the **MaleCNS v1.0** connectome and is **not** covered by MIT; it remains under **Creative Commons Attribution 4.0 International (CC-BY 4.0)**:

> Berg, S. et al. *A complete male fruit fly connectome.* **Cell** 189(18), 5504–5526 (2026). Data: <https://male-cns.janelia.org/>
