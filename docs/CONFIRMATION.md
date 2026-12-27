# Fly Jumpshot confirmation on hoop-v2

**Nine of ten matched MLPs trained by trial and error made at least 400 of 500 shots.** The exact two-sided 95% Clopper–Pearson interval for the fraction of successful training runs is **55.50% to 99.75%**. The mean make rate across all ten runs was **93.30%**. Seed 45 fell below the threshold with 364 makes.

These statistics answer different questions. The interval describes reliability across training seeds conditional on the shared test bank. The mean describes performance across those runs. Testing the same 500 starts ten times does not give 5,000 independent starts.

## Primary method C · PPO alone

Each cell under a seed is a count out of 500. Missed pickups, failures to release and timeouts count as misses. A qualifying training seed made at least 400 shots.

| Network | 41 | 42 | 43 | 44 | 45 | 46 | 47 | 48 | 49 | 50 | Mean | Qualified |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Matched MLP | 489 | 420 | 494 | 496 | 364 | 480 | 495 | 491 | 492 | 444 | 93.30% | 9/10 |
| MaleCNS | 326 | 0 | 301 | 343 | 383 | 28 | 0 | 0 | 319 | 465 | 43.30% | 1/10 |
| Shuffled wiring | 435 | 345 | 407 | 222 | 0 | 405 | 457 | 0 | 0 | 330 | 52.02% | 4/10 |

### Does the fly wiring help?

We found **no evidence of a scoring advantage for MaleCNS wiring in this task, at this budget**. The mean paired difference, MaleCNS minus shuffled, was **−8.72 percentage points** (approximate 95% paired Student t interval **−50.17 to +32.73**, 9 degrees of freedom). The interval leaves room for a substantial difference in either direction.

The ten paired differences in makes were −109, −345, −106, +121, +383, −377, −457, 0, +319 and +135. In the one prespecified two-sided sign-flip test, 668 of all 1,024 sign assignments gave an absolute mean at least as large as the observed 43.6 makes. **p = 0.65234375**. Both networks scored zero on three seeds. The control rewires sensory, intermediate and motor connections, so the comparison concerns the full wiring scheme.

The matched MLP averaged 50.00 percentage points more than MaleCNS. This comparison is descriptive. The MLP has 2,245 trainable parameters and dense connections through 70 hidden units. The MaleCNS actor has 2,231 stored parameters, of which 1,952 affect outputs. The graph fixes its sensory support, hidden connectivity and polarities, and motor driver sets. Similar parameter counts do not imply the same effective capacity or optimization problem.

## Secondary method D · Solver-supervised start, then PPO

The analytic solver provided demonstrations and labelled student trajectories before PPO. During PPO and evaluation, each network acted on its own. These results include solver supervision and are reported separately.

| Network | 41 | 42 | 43 | 44 | 45 | 46 | 47 | 48 | 49 | 50 | Mean | Qualified |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Matched MLP | 476 | 473 | 452 | 488 | 495 | 483 | 462 | 453 | 494 | 476 | 95.04% | 10/10 |
| MaleCNS | 449 | 402 | 40 | 333 | 304 | 433 | 223 | 431 | 319 | 451 | 67.70% | 5/10 |
| Shuffled wiring | 481 | 474 | 419 | 431 | 455 | 426 | 444 | 24 | 291 | 370 | 76.30% | 7/10 |

Both methods completed in full. The fixed analytic controller made **500/500** in one evaluation. It has no training seed.

## What was fixed before testing

The original `hoop` simulator could put the ball below the floor and move it instantly at pickup. The [audit](GROUNDED.md) explains how `hoop-v2` preserves position at pickup, supports the pair on the floor and disallows a basket after an upward passage through the opening. The simulator still checks whole-ball clearance only at the crossing instant. It lacks physical rim and backboard collisions.

There were **63 development runs** before confirmation. [Round one](LEARNING_DEV.md) failed across all 45 runs. [Round two](ROUND_TWO.md) tested 18 more. Only the matched MLP reached 80/100 validation makes on all three seeds for both methods. This informed the choice of primary endpoint.

The [protocol](CONFIRMATION_PROTOCOL.md) was committed before training. Each of the 60 runs used 1,600 PPO iterations of 32 starts. Selection used 100 validation starts from 4242 at initialization and every 20 iterations, breaking ties by mean return and then earliest iteration. C completed first. All D runs finished before the cutoff. The [manifest](../results/confirmation/manifest.json) fixes all 60 checkpoint hashes, source hashes, graph and Node version before the [opening record](../results/confirmation/opened.json). The run materialized one bank of 500 starts from 1847362051 and evaluated each frozen policy and the analytic controller once. The bank is now spent. Seed 900001 remains reserved.

The [demo](hoop-v2.webp) uses training seed 41, the lower median of the ten C matched MLPs by make count (489/500). It shows the first development start from 4343. Its release was 4.23 m from the hoop and the centre crossed 0.201 m from the rim centre. No test episode was used for the clip.

## Check the evidence

- [Per-start outcomes](../results/confirmation/outcomes.json) store one 500-character string per policy, with 1 denoting a make. [Summary](../results/confirmation/summary.json) includes the unrounded estimates and intervals.
- `node tools/confirmation.mjs` decompresses and hashes every archived policy, recounts all outcomes and recomputes the statistics offline. Each `.json.gz` contains a complete retained training checkpoint including its validation curve. The manifest hashes the uncompressed bytes.
- `node tools/confirmation.mjs --replay-prefix` uses the saved first ten reset vectors for C seed 41 in each network. It steps the simulator directly with the unbound forward path and checks decision hashes rounded to eight decimal places, step counts and scores. All 30 trajectories matched under Node v26.14.0. Neither command generates a new bank.
- The original run used local revisions recorded in the manifest. A squash can remove these identifiers from public history. The graph, simulator and training source hashes allow byte-level checks independently of Git history.
