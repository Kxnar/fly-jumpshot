# Held-out runs

Each row uses the same 5,000 starts (seed 610246). The 95% Wilson interval is for simulator makes per start. Clean counts require an interpolated offset below 0.53 m on a made shot. Release distances use the fly position immediately before the scoring release. Dashes denote undefined values. See [design and results](SCORING.md).

| Controller | Seed | Makes / starts | Score | 95% CI | Clean / starts | Release median [min, max] m | ≥4 m / makes |
|---|---:|---:|---:|---:|---:|---:|---:|
| MaleCNS | 11 | 4,273 / 5,000 | 85.46% | 84.46% to 86.41% | 3,210 (64.20%) | 4.580 [3.752, 6.314] | 4,246 / 4,273 (99.37%) |
| MaleCNS | 12 | 0 / 5,000 | 0.00% | 0.00% to 0.08% | 0 (0.00%) | – | – |
| MaleCNS | 13 | 4,870 / 5,000 | 97.40% | 96.92% to 97.81% | 4,033 (80.66%) | 4.831 [4.277, 5.252] | 4,870 / 4,870 (100.00%) |
| MaleCNS | 14 | 4,614 / 5,000 | 92.28% | 91.51% to 92.99% | 3,316 (66.32%) | 4.686 [3.675, 5.693] | 4,585 / 4,614 (99.37%) |
| MaleCNS | 15 | 0 / 5,000 | 0.00% | 0.00% to 0.08% | 0 (0.00%) | – | – |
| Shuffled | 11 | 4,878 / 5,000 | 97.56% | 97.09% to 97.95% | 4,449 (88.98%) | 5.004 [4.225, 6.436] | 4,878 / 4,878 (100.00%) |
| Shuffled | 12 | 4,989 / 5,000 | 99.78% | 99.61% to 99.88% | 4,362 (87.24%) | 6.104 [4.040, 8.066] | 4,989 / 4,989 (100.00%) |
| Shuffled | 13 | 4,948 / 5,000 | 98.96% | 98.64% to 99.21% | 4,502 (90.04%) | 4.794 [3.855, 5.562] | 4,942 / 4,948 (99.88%) |
| Shuffled | 14 | 4,875 / 5,000 | 97.50% | 97.03% to 97.90% | 3,957 (79.14%) | 4.822 [4.327, 5.575] | 4,875 / 4,875 (100.00%) |
| Shuffled | 15 | 0 / 5,000 | 0.00% | 0.00% to 0.08% | 0 (0.00%) | – | – |
| Plain MLP | 11 | 1,993 / 5,000 | 39.86% | 38.51% to 41.22% | 85 (1.70%) | 5.340 [4.702, 6.146] | 1,993 / 1,993 (100.00%) |
| Plain MLP | 12 | 0 / 5,000 | 0.00% | 0.00% to 0.08% | 0 (0.00%) | – | – |
| Plain MLP | 13 | 4,988 / 5,000 | 99.76% | 99.58% to 99.86% | 4,727 (94.54%) | 5.275 [4.166, 6.499] | 4,988 / 4,988 (100.00%) |
| Plain MLP | 14 | 4,967 / 5,000 | 99.34% | 99.07% to 99.53% | 4,457 (89.14%) | 4.915 [3.887, 5.969] | 4,963 / 4,967 (99.92%) |
| Plain MLP | 15 | 4,975 / 5,000 | 99.50% | 99.26% to 99.66% | 4,648 (92.96%) | 4.853 [4.075, 6.275] | 4,975 / 4,975 (100.00%) |
| Matched MLP | 11 | 4,959 / 5,000 | 99.18% | 98.89% to 99.39% | 4,447 (88.94%) | 5.648 [5.005, 7.072] | 4,959 / 4,959 (100.00%) |
| Matched MLP | 12 | 5,000 / 5,000 | 100.00% | 99.92% to 100.00% | 4,342 (86.84%) | 4.924 [4.084, 5.889] | 5,000 / 5,000 (100.00%) |
| Matched MLP | 13 | 4,930 / 5,000 | 98.60% | 98.24% to 98.89% | 4,112 (82.24%) | 5.207 [4.910, 5.796] | 4,930 / 4,930 (100.00%) |
| Matched MLP | 14 | 4,963 / 5,000 | 99.26% | 98.98% to 99.46% | 4,366 (87.32%) | 4.986 [4.003, 6.610] | 4,963 / 4,963 (100.00%) |
| Matched MLP | 15 | 4,979 / 5,000 | 99.58% | 99.36% to 99.73% | 4,031 (80.62%) | 5.264 [4.491, 5.697] | 4,979 / 4,979 (100.00%) |
| Untrained | 11 | 0 / 5,000 | 0.00% | 0.00% to 0.08% | 0 (0.00%) | – | – |
| Untrained | 12 | 0 / 5,000 | 0.00% | 0.00% to 0.08% | 0 (0.00%) | – | – |
| Untrained | 13 | 0 / 5,000 | 0.00% | 0.00% to 0.08% | 0 (0.00%) | – | – |
| Untrained | 14 | 0 / 5,000 | 0.00% | 0.00% to 0.08% | 0 (0.00%) | – | – |
| Untrained | 15 | 0 / 5,000 | 0.00% | 0.00% to 0.08% | 0 (0.00%) | – | – |
| Analytic | – | 5,000 / 5,000 | 100.00% | 99.92% to 100.00% | 4,531 (90.62%) | 6.170 [5.144, 6.553] | 5,000 / 5,000 (100.00%) |

## Interpolation and retries

Both clean counts use the same 0.53 m radius. The change column counts makes that switch classification in either direction. Offset differences are absolute radial differences on makes. Every release counts, including repeat attempts in the same episode. Wall time includes validation and reflects concurrent CPU load.

| Controller | Seed | Clean at step end | Clean at plane | Changed | Mean difference (cm) | Clean ≥4 m | Makes / releases | Pickup | Shots/start | Kept iteration | Training (s) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| MaleCNS | 11 | 3,319 | 3,210 | 403 | 5.66 | 3,195 | 4,273 / 4,448 | 88.98% | 0.890 | 380 | 850.7 |
| MaleCNS | 12 | 0 | 0 | 0 | – | 0 | 0 / 6,045 | 99.78% | 1.209 | 400 | 1256.0 |
| MaleCNS | 13 | 4,182 | 4,033 | 209 | 2.20 | 4,033 | 4,870 / 4,870 | 97.40% | 0.974 | 380 | 487.2 |
| MaleCNS | 14 | 3,197 | 3,316 | 315 | 4.41 | 3,310 | 4,614 / 4,782 | 97.22% | 0.956 | 400 | 406.5 |
| MaleCNS | 15 | 0 | 0 | 0 | – | 0 | 0 / 16,487 | 98.94% | 3.297 | 400 | 619.6 |
| Shuffled | 11 | 4,191 | 4,449 | 302 | 2.80 | 4,449 | 4,878 / 4,881 | 97.62% | 0.976 | 400 | 1014.6 |
| Shuffled | 12 | 4,355 | 4,362 | 47 | 2.93 | 4,362 | 4,989 / 4,993 | 99.86% | 0.999 | 400 | 758.8 |
| Shuffled | 13 | 4,397 | 4,502 | 205 | 4.03 | 4,496 | 4,948 / 4,955 | 99.10% | 0.991 | 380 | 568.6 |
| Shuffled | 14 | 3,544 | 3,957 | 493 | 5.49 | 3,957 | 4,875 / 4,875 | 97.50% | 0.975 | 380 | 431.8 |
| Shuffled | 15 | 0 | 0 | 0 | – | 0 | 0 / 12,363 | 99.92% | 2.473 | 400 | 679.9 |
| Plain MLP | 11 | 49 | 85 | 36 | 5.10 | 85 | 1,993 / 4,989 | 99.74% | 0.998 | 400 | 325.6 |
| Plain MLP | 12 | 0 | 0 | 0 | – | 0 | 0 / 8,499 | 99.66% | 1.700 | 400 | 218.3 |
| Plain MLP | 13 | 4,388 | 4,727 | 339 | 4.13 | 4,727 | 4,988 / 4,988 | 99.76% | 0.998 | 400 | 138.7 |
| Plain MLP | 14 | 3,878 | 4,457 | 617 | 7.89 | 4,457 | 4,967 / 4,967 | 99.34% | 0.993 | 320 | 86.3 |
| Plain MLP | 15 | 4,483 | 4,648 | 185 | 4.21 | 4,648 | 4,975 / 4,976 | 99.52% | 0.995 | 380 | 104.4 |
| Matched MLP | 11 | 4,380 | 4,447 | 87 | 2.57 | 4,447 | 4,959 / 4,967 | 99.34% | 0.993 | 400 | 167.2 |
| Matched MLP | 12 | 4,511 | 4,342 | 179 | 4.05 | 4,342 | 5,000 / 5,000 | 100.00% | 1.000 | 400 | 206.7 |
| Matched MLP | 13 | 4,209 | 4,112 | 161 | 3.31 | 4,112 | 4,930 / 4,975 | 99.50% | 0.995 | 400 | 305.4 |
| Matched MLP | 14 | 4,131 | 4,366 | 253 | 4.07 | 4,366 | 4,963 / 4,963 | 99.26% | 0.993 | 320 | 134.5 |
| Matched MLP | 15 | 3,393 | 4,031 | 652 | 4.67 | 4,031 | 4,979 / 4,987 | 99.74% | 0.997 | 400 | 172.3 |
| Untrained | 11 | 0 | 0 | 0 | – | 0 | No releases | 0.00% | 0.000 | – | – |
| Untrained | 12 | 0 | 0 | 0 | – | 0 | No releases | 0.00% | 0.000 | – | – |
| Untrained | 13 | 0 | 0 | 0 | – | 0 | No releases | 0.00% | 0.000 | – | – |
| Untrained | 14 | 0 | 0 | 0 | – | 0 | No releases | 0.00% | 0.000 | – | – |
| Untrained | 15 | 0 | 0 | 0 | – | 0 | No releases | 0.00% | 0.000 | – | – |
| Analytic | – | 3,362 | 4,531 | 1,169 | 5.75 | 4,531 | 5,000 / 5,000 | 100.00% | 1.000 | – | – |

## Development checks

These are separate from the 5,000-start test. The 20 training runs took about 52 minutes in total with three concurrent workers on the shared laptop. Each controller saw 25,600 training episodes per seed. The graph checks found rank 26 for the sensory matrix and first-layer input Jacobian, up from 8 with the shared encoder. All five shuffled graphs passed degree, polarity, driver-count and weight checks.

The trainer also ran each checkpoint on 200 starts from 77777. The table gives makes per 200 starts. The checkpoint JSON files retain the pickup and shot statistics for those starts.

| Controller | 11 | 12 | 13 | 14 | 15 |
|---|---:|---:|---:|---:|---:|
| MaleCNS | 174 | 0 | 197 | 187 | 0 |
| Shuffled | 196 | 199 | 199 | 193 | 0 |
| Plain MLP | 85 | 0 | 198 | 198 | 199 |
| Matched MLP | 197 | 200 | 198 | 198 | 198 |

On a separate development replay of the earlier seed 1 matched MLP, disabling the running-maximum shot bonus raised mean return from 28.4 to 38.1 on 77777. Both ways it made zero baskets, picked up 197 times and released 775 times in 200 starts. This isolates how repeated taps affect reward for a fixed policy. It does not measure the effect of retraining without the cap.

## Failure diagnosis of seeds 12 and 15 (development seed 77777, N = 100)

Replayed from the saved checkpoints on development seed `77777` (legacy rule; compared against working `cns-s13` and failed `cns-shuffled-s15`):

| Checkpoint | Score / 100 | Pickup | Shots/ep | Fly `y` at release | Fly `z` at release | Fly dist to rim | `push` (`act[4]`) | Ball `vy` at release | Plane crossing `(dx, dy)` | Mean `\|r\|` at plane | Max val return (400 iters) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|
| `cns-s12` | 0 | 100 | 1.31 | 0.19 m | -10.95 m | 4.17 m | 0.16 | 1.22 m/s | `(+1.81, -3.24) m` | 3.72 m | 24.4 |
| `cns-s15` | 0 | 100 | 3.28 | 0.19 m | -12.65 m | 4.19 m | 0.08 | 1.27 m/s | `(-1.86, -3.23) m` | 3.74 m | 24.1 |
| `cns-shuffled-s15` | 0 | 100 | 2.49 | 0.51 m | -11.84 m | 4.26 m | 0.08 | 1.05 m/s | `(+2.12, -3.25) m` | 3.88 m | 25.4 |
| `cns-s13` (working) | 99 | 99 | 0.99 | 0.90 m | -8.74 m | 4.84 m | 0.81 | 8.39 m/s | `(-0.05, +0.07) m` | 0.36 m | 103.2 |

Both failed connectome seeds (and `cns-shuffled-s15` and `mlp-s12`) converged into the same floor-skimming local optimum: carry the ball along the floor (`y = 0.19 m`) to `z ≈ -11` to `-12.6 m` where the vertical gap to the `3.70 m` rim already satisfies `dist >= 4.0 m`, then release with minimal leg push (`act[4] = 0.08–0.16`) to earn ~10 partial `shotBonus` (return `~24`) with zero early landings. Neither seed ever scored on validation (`maxValScore = 0%` across all 400 iterations).
