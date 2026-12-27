# Reproducing the experiments

## Corrected hoop (`--rule hoop-v2`)

Run `npm run serve` with Node 22 or later and open [the viewer](http://127.0.0.1:8080/). No npm install is needed. The demo and the paired controls use PPO seed 41. The browser decompresses their frozen weights with the built-in DecompressionStream API.

Capture requires Chromium and, for animated WebP, ffmpeg at `/usr/bin/ffmpeg`. Set `CHROME_PATH` to your Chromium executable if the Playwright cache is empty.

```sh
CHROME_PATH=/path/to/chromium node tools/capture_demo.mjs --rule hoop-v2 --brain mlp-matched --weights results/confirmation/C-41-mlp-matched.json.gz --cam broadcast --seed 4343 --out-clip shot.webp
node tools/confirmation.mjs
```

The sign audit reads two original MaleCNS v1.0 tables, checks all selected signs and records zero-based graph indices, type IDs and source hashes without changing the graph. With the Python dependencies below, run `python3 tools/sign_defaults.py /path/to/malecns-feather` and compare the result with [the saved record](../results/sign-defaults.json).

## Original horizontal hoop (`--rule hoop`)

Under `--rule hoop`, a free ball must descend through the drawn horizontal ring at `y = 3.70 m` (`x = 0, z = -12.0 m`). The simulator interpolates `x` and `z` across the downward crossing of `y = 3.70 m` and requires the centre offset to be strictly below `HOOP.r - BALL_R = 0.95 - 0.42 = 0.53 m` (whole ball inside the ring at the crossing instant). There are no physical rim or backboard collisions. The 4 m release threshold affects shaping only.

All controllers keep the same 26 observations, 5 commands, start distribution, and flight/ball physics. The release shaping bonus measures closest approach during descent using simulated drag and the actual ball position at release; a make on the release step earns the score bonus, and after 140 decisions a pending flight finishes descending without further actions or shaping. `FLY_SHOT_BONUS_CAP=1` is reward-only and enabled by default throughout.

### Checking the five-run result

`node tools/check_hoop_results.mjs` checks the archived graph and checkpoint hashes, learning-rate choices, per-run counts, means, standard deviations and paired differences without simulating new starts. The [archive guide](../results/hoop/README.md) describes what the check covers.

The original hoop mode shows a separate seed 1 pilot that made 89/100 on the validation starts used to select it. It is excluded from the five-run comparison.

Run `npm run serve` and open `http://127.0.0.1:8080/?rule=hoop` to watch the horizontal-hoop pilot (select **legacy target** in the UI to replay the earlier vertical-target controllers).

```bash
node tools/analytic_baseline.mjs --rule hoop --seed 4343 --episodes 500
node tools/train.mjs --rule hoop --brain cns --seed 1 --iters 400 --lr 0.003 --eval-every 20 --val-seed 4242 --val 100 --validation-only --out /tmp/pilot.json
# Requires Chromium. Set CHROME_PATH if Chromium is outside the Playwright cache.
node tools/capture_demo.mjs --rule hoop --brain cns --seed 4242 --out-image /tmp/shot-hoop.png
```

To compare the first pair of saved checkpoints on development starts, run

```bash
node tools/diagnose_policy.mjs --rule hoop --compare results/hoop/final-cns-s21-lr0.003-evaluated.json results/hoop/final-cns-shuffled-s21-lr0.003-evaluated.json --eval 500 --seed 4343 --markdown docs/LESION_STUDY_HOOP.md
```

## Quickstart

Zero npm dependencies (pure ES modules on Node 22+; Python 3 with `pyarrow` + `numpy` only if rebuilding `brain.json` from the ~1.1 GB MaleCNS feather files).

```bash
# Browser tests skip without Chromium. Set CHROME_PATH=/path/to/chromium if needed.
npm test
CHROME_PATH=/path/to/chromium node --test test/browser.test.mjs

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

# Launch browser viewer (corrected hoop and matched MLP by default; legacy target selectable)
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
docs/HOOP_PROTOCOL.md          prespecified horizontal-hoop comparison (completed)
results/hoop/                  frozen checkpoints, development choices and recorded evaluations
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
