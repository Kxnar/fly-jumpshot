# Five-seed scoring experiment

This is a separate evaluation of the integration branch's PPO recipe. The plan below was fixed while training was running, before evaluating any of these policies on the new starts. The project's reserved stream 900001 stays unused.

## Results

The trained connectome scored on **13,757 of 25,000 starts (55.03%)** across five training seeds. Three policies scored on 85–97% of starts. Two learned to pick up and release the ball but made no baskets. Keeping those failures in the average changes the conclusion one might draw from a single successful run.

Shuffled wiring scored **78.76%**. The real controller trailed on four seeds and tied at zero on one. The paired mean difference was **−23.73 percentage points** (approximate 95% t interval −76.83 to +29.37 points, exact two-sided sign-flip p = 0.125). This experiment shows that the constrained controller can learn the task. It provides no evidence that the biological wiring improves scoring. Five pairs give little precision about training reliability.

| Controller | Makes / starts | Score | 95% t interval | 95% seed bootstrap | Clean / starts | Makes / releases |
|---|---:|---:|---:|---:|---:|---:|
| MaleCNS | 13,757 / 25,000 | 55.03% | −7.57% to 117.62% | 17.09% to 92.96% | 10,559 (42.24%) | 13,757 / 36,632 |
| Shuffled | 19,690 / 25,000 | 78.76% | 24.08% to 133.44% | 39.29% to 99.16% | 17,270 (69.08%) | 19,690 / 32,067 |
| Plain MLP | 16,923 / 25,000 | 67.69% | 10.80% to 124.59% | 27.87% to 99.57% | 13,917 (55.67%) | 16,923 / 28,419 |
| Matched MLP | 24,831 / 25,000 | 99.32% | 98.68% to 99.97% | 98.91% to 99.70% | 21,298 (85.19%) | 24,831 / 24,892 |
| Untrained | 0 / 25,000 | 0.00% | – | – | 0 (0.00%) | No releases |
| Analytic | 5,000 / 5,000 | 100.00% | – | – | 4,531 (90.62%) | 5,000 / 5,000 |

Each learned row reuses the same 5,000 test starts across seeds. Intervals here describe variation over training seeds. The t intervals are untruncated and can exceed the bounds of a probability when runs split between success and failure. The percentile bootstrap also has only five observations to resample. The untrained policies never released the ball. The analytic controller is deterministic and was evaluated once.

**Shot quality.** Of the 13,757 connectome makes, 10,559 (76.75%) were clean at the interpolated crossing. The absolute change in radial offset averaged 4.01 cm. Interpolation changed 927 classifications, reducing the clean count from 10,698 at step end to 10,559. Of the makes, 13,701 (99.59%) came from at least 4 m. A total of 10,538 were both clean and from at least 4 m (42.15% of starts). The simulator counted 36,632 releases including retries, so 37.55% of all releases scored.

[Per-seed measurements](SCORING_RUNS.md) include Wilson intervals, shot geometry, pickup, wall times, the retained iteration, and a development-seed diagnosis of the failed runs (seeds 12 and 15). The [machine-readable report](../results/scoring/report.json) is committed; the 20 per-seed checkpoint files (~789 KB total, unused by the viewer or tests) are omitted from git and can be retrained with the command below.

## Design

- Train all four controllers from scratch on seeds 11 through 15. Keep failures. Each training seed fixes the initial weights, exploration and training starts. Use that same number for the shuffled graph. Compare the trained connectome to its initial parameters on each seed and to the observation-only analytic controller once.
- Use MaleCNS v1.0, extraction v2 from integration commit `c5d0e1d`, SHA-256 `3c819e6747ce6a6ec134063bcb0ee8970ece67991cfae92c2661b158a824b5c0`. Use the strict modality encoder, fixed top-32 interneuron edges, fixed polarities and domain-specific motor drivers. The shuffled arm rewires sensory, interneuron and motor edges with degree, sign, weight and driver-count constraints. Both have 2,231 trained parameters. The dense tanh controls have 24 and 70 hidden units (773 and 2,245 parameters).
- Use the unchanged trainer at `d91a8ad` with Node v26.14.0. All trained arms get 400 PPO iterations of 64 episodes, up to four epochs per iteration, minibatches of 512 and learning rate 0.003 decaying linearly toward 0.0003. Match the episode budget, allowing trajectory lengths, KL early stops and wall times to differ. Keep the highest scoring checkpoint on 100 validation starts (4242), breaking ties by mean reward. Check at initialization and every 20 iterations. The trainer's 200 starts from 77777 are a development check only.
- Use integration physics, observations, spawn distribution and scoring unchanged. The integration reward cap pays improvements in the best release bonus so far in each episode. All arms run with this setting. Only the simulator's `scored` flag counts as a make.
- Evaluate all saved policies deterministically on the same 5,000 starts from a separate stream (610246). The primary denominator is every assigned start, including missed pickups and timeouts. Also count every actual release, including repeated shots, and report makes per release. A policy that never releases has undefined release accuracy. Do not resample or force a release.
- Give 95% Wilson intervals per policy for the probability of scoring from a start. For each trained arm report the mean of the five rates and an approximate 95% Student t interval across training seeds (4 degrees of freedom), conditional on this shared test set. Compare real minus shuffled rates within each seed and give the paired t interval. Five seeds give limited precision, especially if runs split between success and collapse. Do not treat repeated use of the same starts as 25,000 independent draws.

## Reproduce

Use Node v26.14.0 and the committed v2 `brain.json` (SHA-256 `3c819e6747ce6a6ec134063bcb0ee8970ece67991cfae92c2661b158a824b5c0`; `tools/eval_scoring.mjs` checks the digest before replay).

```sh
D="$HOME/.cache/fly-jumpshot/five-seeds"
```

Train all 20 policies from scratch into a fresh directory (pass `--rule legacy` explicitly or omit it since training defaults to `legacy`; the trainer's printed score and each checkpoint's `heldOut` field refer to the 200 development starts on `77777`):

```sh
FLY_SHOT_BONUS_CAP=1 nice -n 8 node tools/exp_scoring.mjs --dir "$D" --seeds 11,12,13,14,15 --jobs 3 -- --rule legacy --opt ppo --iters 400 --lr 0.003 --eval-every 20 --brain-file brain.json --eval-seed 77777 --eval 200
```

Evaluate the retrained policies, untrained initializations, and analytic controller together on the 5,000-start held-out stream `610246`:

```sh
node tools/eval_scoring.mjs --dir "$D" --brain-file brain.json --json "$D/report.json"
```

To check a single saved policy or rerun the graph and gradient checks, use:

```sh
node tools/eval_weights.mjs "$D/cns-s11.json" --rule legacy --brain-file brain.json --eval-seed 610246 --eval 5000
node tools/verify_brain.mjs --brain-file brain.json --seeds 11,12,13,14,15
```

## Diagnosis of failed runs (seeds 12 and 15, development seed 77777)

Replaying the saved `cns-s12` and `cns-s15` checkpoints on 100 development starts (`seed 77777`; neither `610246` nor locked seeds `900001`/`731946217` opened) shows why both policies pick up the ball on >98% of starts yet score 0%:

- **Reward-shaping local optimum (floor-skimming flat pass):** Both seeds learn to fly down to the floor (`flyY = 0.19 m = FLY_FLOOR`), grab the ball (`100/100` pickup on dev `77777`), and carry it at floor level all the way under or past the hoop (`flyZ = -10.95 m` on seed 12, `-12.65 m` on seed 15, vs rim at `z = -12.0 m`). Because the rim is at `y = 3.70 m`, the vertical gap alone (`3.51 m`) plus `~1.8 m` lateral offset already puts the 3D fly-to-rim distance at `4.17–4.19 m >= SHOT_MIN_DIST (4.0 m)`.
- **Collapsed leg push (`act[4]`):** Both release with almost no upward push (`pushAct = 0.16` on seed 12, `0.08` on seed 15, vs `0.81` on working seed 13), producing flat ground-level releases (`vy = 1.22–1.27 m/s` vs `8.39 m/s` on seed 13) that cross the `z = -12.0` plane `3.23–3.24 m` below the rim (`y ≈ 0.46 m`) and `±1.8 m` wide (`mean |r| = 3.72–3.74 m`).
- **Why training stayed trapped (`maxValScore = 0%` across all 400 iterations):** Even though every ball misses by `~3.7 m`, clearing the `4.0 m` threshold pays a guaranteed `~10.1–10.5` partial `shotBonus` per episode (total return `24.1–24.4` with zero early terminations; seed 15 repeatedly re-grabs and nudges the rolling ball `3.28` times/episode to raise its running-maximum bonus). The failed shuffled seed (`cns-shuffled-s15`, `flyY = 0.52 m`, `pushAct = 0.08`, `vy = 0.93 m/s`, return `25.4`) and failed plain MLP seed (`mlp-s12`, `pushAct = -0.88`, `vy = -0.40 m/s`, return `26.7`) are stuck in the exact same low-push plateau. Escaping to the `return ≈ 103` shooting basin requires simultaneously climbing off the floor, stopping around `z ≈ -8.7 m`, pitching up, and firing a strong leg push (`act[4] ≈ 0.8`), which PPO's decaying Gaussian noise fails to bridge once trapped.

## Supplementary checks

The integration branch added a statistical library at `e8cffe8` during training. This experiment uses that library for the planned t intervals. As sensitivity checks, the JSON report also gives medians, percentile intervals from 10,000 bootstrap resamples of the training seeds, and a two-sided sign-flip test of the paired real-minus-shuffled difference. With five pairs there are only 32 sign patterns and the smallest possible two-sided p-value is 0.0625. These checks were added before holdout replay. They do not replace the integration branch's separate locked protocol.

## Shot geometry

Added before opening stream 610246. These are secondary measurements on simulator makes only. They never influence rewards, selection or the main score.

- A clean make requires a center offset strictly below `HOOP.r - BALL_R = 0.53 m` when the center crosses the vertical plane. Interpolate the center's x and y linearly between consecutive positions at the fraction `(HOOP.z - z0) / (z1 - z0)`. This checks clearance at the plane, without modelling continuous ball–ring collisions.
- The simulator instead tests an offset under 1.076 m at the end of the crossing step. To isolate interpolation from the tighter radius, apply 0.53 m at both positions. Report both counts and the mean absolute change in radial offset on makes. The JSON also records the maximum change, mean in-plane displacement and number of makes whose clean classification changed.
- For each make, measure the 3D distance from the fly to the rim center immediately before the last release, as in the simulator's `SHOT_MIN_DIST` test. Report median, minimum, maximum and fraction at least 4 m. The JSON also records the corresponding ball-center distances and the number both clean and released from at least 4 m. Zero makes leave distances and shares undefined.
