# Development screen for hoop-v2

All settings use training seeds 2, 3 and 4, paired across MaleCNS, shuffled (shuffle seed equals training seed) and matched MLP. Keep all nine runs in each setting, including zeros. No early stopping within a setting. An interrupted job can restart from scratch with the identical seed. Score deterministic policies on all 100 starts from 4242. Choose the checkpoint with most makes, then highest unmodified mean return, then earliest iteration. Count seeds reaching at least 80/100 per network and report their mean including failures. Call a setting promising for reliability only if each network has three of three above or at the threshold. This small screen selects a method and cannot establish reliability.

## A. Trial and error

Use PPO throughout, 320 iterations of 32 starts, four epochs, minibatch 256, rate 0.003 decaying to 0.0003 and other defaults. Check every 20 iterations plus initialization. All interventions apply to training only. No analytic actions, hints, demonstrations or extra observations.

1. A0 uses the existing rewards and normal starts.
2. If A0 misses the criterion, A1 changes only the release shaping bonus. Pay none unless the damped arc reaches above rim height.
3. If A1 misses, A2 adds a start curriculum to A1. Begin with the fly close to a floor ball aligned toward the hoop, expand linearly to the full distribution over 160 iterations, then train on ordinary starts. This isolates the start change relative to A1.

Stop after A2 or the first qualifying setting. For the proposal choose a single setting across networks by highest total number of qualifying seeds, then highest mean makes, then earliest setting.

## B. Supervised by a solver

B0 uses 128 analytic demonstrations per seed. Train only the existing actor with Adam for 3,000 updates, batches of 64 with 8 release examples and 56 other examples. Predict the expert's actuator outputs. Ignore push labels except at release and ignore flight commands at release. Use learning rate 0.003 decaying to 0.0003. Check every 250 updates. If B0 misses the same criterion, B1 adds only dataset aggregation. Before each subsequent block of 250 updates add 24 fresh student trajectories labelled by the same expert. Stop after B1. Use the same selection criteria within B as within A. The solver never acts during evaluation.

The two methods use different supervision and budgets. Report them separately. A qualifying A is primary. Otherwise describe any success in B as supervised imitation. No final run is authorized by this development plan.

## Development results

**No setting met the criterion.** All 45 runs finished, with 0/3 seeds reaching 80% for every network in every setting. The columns show makes on the same 100 validation starts, in training seed order 2, 3, 4, followed by the mean including zeros. These starts selected the checkpoints. The [per-run records](../results/grounded/development.json) also give the selected step, pickups, releases, return and checkpoint digest.

| Setting | MaleCNS | Shuffled | Matched MLP |
|---|---|---|---|
| A0 PPO | 37, 0, 10 · 15.7% | 0, 0, 0 · 0% | 26, 45, 0 · 23.7% |
| A1 Require rim height for release bonus | 0, 0, 0 · 0% | 0, 0, 0 · 0% | 0, 63, 0 · 21.0% |
| A2 Also ease pickup starts | 0, 0, 0 · 0% | 0, 0, 0 · 0% | 35, 0, 0 · 11.7% |
| B0 Solver demonstrations | 3, 6, 10 · 6.3% | 6, 2, 1 · 3.0% | 14, 8, 11 · 11.0% |
| B1 Solver demonstrations with aggregation | 2, 31, 8 · 13.7% | 7, 4, 9 · 6.7% | 34, 27, 33 · 31.3% |

In A0 all nine saved policies released at least once. In A1 six of nine made no releases at all despite picking up on at least 99/100 validation starts. A2 reduced that count to three, with only one policy scoring. The height requirement removed useful partial feedback. This screen gives no evidence that it improves reliability. Aggregation improved the average for each network under solver supervision, but the best supervised checkpoint made only 34/100. These budgets do not establish a ceiling on what the networks can learn.

The first A1 process group received SIGTERM after six completed runs. Only the interrupted runs (seed 4, all three arms) were restarted with identical settings. No completed result was replaced. The runs used Node v26.14.0. To reproduce on Linux, choose a new output directory and pass the same lock file used by concurrent benchmarks.

```sh
mkdir -p logs
for method in B A; do
  python3 tools/learning_dev.py logs/screen --lock logs/bench.lock --method "$method"
done
```

## Proposed confirmation, on hold

**Recommendation: leave the fresh bank closed.** Neither method was reliable enough to justify confirmation. If a negative-result replication is wanted, the selection rule picks A0 (118 makes across nine validation runs, versus 63 and 35) and B1 (155 versus 61). Report A0 as trial and error and B1 separately as supervised by an analytic solver. Do not pool them or claim that the teacher was learned from reward.

Use the above budgets unchanged for **10 paired training seeds, 41 through 50**, per network per method. Use each seed as its shuffle seed. Retain every run and freeze all 60 checkpoints, simulator revision, graph hash and selections before evaluating anything. The development runner accepts only development seeds. Any launch requires separate authorization.

Reserve **1847362051** for one common bank of 500 starts, checked by seed interval arithmetic only. Never reuse the earlier test banks. For each network and method report the number of training seeds out of 10 making at least 400/500, the arithmetic mean across all ten rates and all raw counts. Include non-pickups and timeouts in every denominator. Evaluate the unchanged analytic policy once as a feasibility reference. Do not tune or repeat on the bank. Any new method needs a new development plan before confirmation.
