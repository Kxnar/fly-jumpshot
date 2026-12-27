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
