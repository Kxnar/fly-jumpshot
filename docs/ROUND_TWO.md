# Second development round on hoop-v2

All 45 runs in the [first screen](LEARNING_DEV.md) missed the reliability criterion. Their results stand. This round uses only development starts. No held-out evaluation is planned.

## Diagnosis before training

`node tools/release_diagnosis.mjs logs/reliability/screen` uses the saved A0 and B1 checkpoints and their original 100 starts from 4242. The [full measurements](../results/grounded/release-diagnosis.json) include all 18 validation curves and paired gains and losses. All original make counts reproduced. Each column below pools nine policies on the same 100 starts, for 900 attempts including failed pickups. These are diagnostic interventions, not additional training runs.

| Action replacement | A0 PPO | B1 supervised by solver |
|---|---:|---:|
| None | 118 | 155 |
| Analytic pitch, yaw and thrust | 0 | 282 |
| Release on the first predicted make at the actor's push | 220 | 515 |
| Solve push at the actor's chosen release | 174 | 418 |
| Search timing and push together | 330 | 667 |
| Analytic flight and release decision, actor push and pickup | 0 | 693 |
| Full analytic policy | 900 | 900 |

Timing uses the predicted free trajectory and leaves pickup alone. The push search keeps the original if the solver finds no make. The joint search starts within 10.5 m of the rim. Flight alone changes the states the actor encounters. With A0 it cut pickups from 861 to 559 and lost all 118 original makes. With B1 it rescued 223 misses but lost 96 makes. Timing alone rescued 360 B1 misses and lost none. These interventions interact.

| First-release diagnostic | A0 | B1 |
|---|---:|---:|
| First releases | 860 | 785 |
| Ball never above rim height | 512 | 207 |
| Crossing outside lateral clearance | 117 | 217 |
| Other short / long crossings | 25 / 88 | 53 / 153 |
| Mean launch speed | 8.88 m/s | 11.00 m/s |
| Mean absolute horizontal aiming error | 22.5° | 5.9° |
| Misses rescued by changing speed alone | 115 | 280 |
| Misses rescued by correcting horizontal direction alone | 66 | 96 |

Speed and heading rescues overlap. They are hypothetical first-flight tests, scaling net launch velocity from 25% to 200% in 1% steps or rotating its horizontal component toward the rim at fixed magnitude. The actor cannot necessarily produce these velocities. The lateral test uses distance perpendicular to the initial horizontal line to the rim. In five of nine A0 policies every first release stayed below rim height.

Saturation means absolute signed tanh output at least 0.98 through the first release. For pitch, yaw, thrust, grip and push respectively the proportions were 0.0%, 0.6%, 1.5%, 3.1%, 0.4% in A0 and 1.2%, 0.0%, 0.0%, 91.8%, 7.4% in B1. The grip target is binary, so its saturation alone does not establish a defect. The MLP uses signed outputs with negative push clamped to zero by the simulator. In two A0 MLP runs all 198 first pushes were at or below 1% after clamping. The connectome actors use unit-interval thrust and push. These are existing parameterizations and are unchanged.

A0's last four validation totals were 16, 20, 81 and 69 of 900. Five curves were flat at zero throughout. B1's last four were 41, 60, 100 and 64. Both improved late in aggregate but neither ended in a steady climb. No replay discrepancy or confirmed training bug emerged. Longer training tests whether PPO needs more time. Solver initialization tests whether PPO can refine B1's promising flight and poorly coordinated release.

## Fixed plan

- C uses A0 unchanged except for **1,600 PPO iterations**, five times the budget. D starts from the best B1 solver-supervised actor trained from scratch for that network and seed, then uses the same PPO budget and ordinary reward. No demonstrations during PPO or evaluation. D always counts as solver-supervised, even if PPO improves it.
- Pair seeds **5, 6, 7** across MaleCNS, shuffled wiring (same shuffle seed), and matched MLP. All 18 runs count. Use 32 fresh starts per PPO iteration, four epochs, minibatch 256 and learning rate 0.003 decaying toward 0.0003. Use the same initialization of critic, optimizer and exploration for a seed and architecture. D replaces only the actor. Reserve start indices 51,200–51,615 of each training stream for its 128 teacher and 288 aggregated examples (episodes). PPO uses the same earlier starts in both settings.
- Validate without noise at iteration zero and every 20 PPO iterations on 100 ordinary starts from 4242. Keep most makes, then highest unmodified return, then earliest checkpoint. D's iteration zero is the chosen supervised checkpoint. Report all counts, mean including failures, and number of seeds reaching at least 80/100. A network qualifies only at three of three, separately per setting. A matched MLP success applies only to it.
- Time C MaleCNS seed 5 first without inspecting scores. Use it in the grid if the budget fits. Allow six times its duration for the remaining three waves plus 15 minutes for supervision and overhead. If that exceeds time left until 08:30 UK, reduce the budget for every run, including the timed cell, in proportion to available time rounded down to a multiple of 20 iterations. Archive the blind calibration separately if replaced. No other adaptations or early stopping. Infrastructure interruptions may restart only incomplete cells with identical arguments. Use nice 19, at most six workers, pause for benchmark lock or low memory.

## Results

**Only the matched MLP met the three-of-three criterion**, both with trial-and-error PPO and with a solver-supervised start. This is a second development round after 45 unsuccessful runs. These validation starts selected the checkpoints. The outcome gives no held-out estimate and does not establish reliable learning for the fly wiring.

| Method | Network | Seed 5 | Seed 6 | Seed 7 | Mean | At least 80/100 |
|---|---|---:|---:|---:|---:|---:|
| C · PPO | MaleCNS | 85 | 13 | 73 | 57.0% | 1/3 |
| C · PPO | Shuffled | 68 | 93 | 0 | 53.7% | 1/3 |
| C · PPO | Matched MLP | 99 | 100 | 90 | 96.3% | **3/3** |
| D · Solver-supervised start, then PPO | MaleCNS | 80 | 66 | 95 | 80.3% | 2/3 |
| D · Solver-supervised start, then PPO | Shuffled | 61 | 88 | 87 | 78.7% | 2/3 |
| D · Solver-supervised start, then PPO | Matched MLP | 99 | 100 | 100 | 99.7% | **3/3** |

The MaleCNS average with supervision cleared 80%, but seed 6 made only 66/100. The supervised starts alone made 20, 42, 24 for MaleCNS, 6, 22, 7 for shuffled and 18, 65, 25 for the MLP. PPO improved all nine. The second round used different training seeds from round one, so the changes between rounds cannot be attributed solely to the longer budget.

The first run took 713.8 seconds. The time rule retained 1,600 iterations for all 18 runs, each with 51,200 PPO starts. The full grid finished at 04:41 UK on 27 December 2026, after about 83 minutes including pauses. No seeds or networks were excluded.

**Correction to the planned demonstration count.** The plan reserved 416 starts and incorrectly counted 12 aggregation batches. The unchanged B1 implementation collects labels before blocks 2 through 12, giving 11 × 24 = 264 student episodes plus 128 demonstrations. All nine supervised runs used 392 starts from indices 51,200 through 51,591. The remaining 24 reserved starts went unused. This was a counting error in the written plan. No run was changed or repeated.

[Validation curves and selections](../results/grounded/second-screen.json) record the retained step, first-stage validation for D and every 20-step make count. The [timing decision](../results/grounded/second-timing.json) was made before inspecting scores. `node tools/check_second_screen.mjs logs/second/runs` checks the local checkpoints against the recorded settings and replays the 100 validation starts. All 18 matched in both makes and mean return. The checkpoint files remain local. No final training or held-out evaluation was run.
