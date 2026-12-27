# Horizontal hoop results

The [protocol](../../docs/HOOP_PROTOCOL.md) was committed in `3970618`. The [manifest](manifest.json) identifies the run at `6f430a7` with Node v26.14.0. Bank 731946217 is now spent. The experiment used the same 500 starts for every policy.

| Controller | Seed 21 | 22 | 23 | 24 | 25 | Mean | Sample SD |
|---|---:|---:|---:|---:|---:|---:|---:|
| MaleCNS | 448 | 301 | 63 | 458 | 0 | **50.8%** | 42.7 pp |
| Shuffled wiring | 425 | 73 | 0 | 392 | 497 | **55.5%** | 44.9 pp |
| Matched MLP | 0 | 0 | 0 | 0 | 467 | **18.7%** | 41.8 pp |

Seed columns give makes out of 500. SD is the sample standard deviation of the five scoring rates in percentage points. The [analytic controller](analytic.json) made 500/500 once. It has no training seed.

The paired differences below subtract the other network's rate from the MaleCNS rate on each training seed, in percentage points.

| Comparison | 21 | 22 | 23 | 24 | 25 | Mean |
|---|---:|---:|---:|---:|---:|---:|
| MaleCNS minus shuffled | +4.6 | +45.6 | +12.6 | +13.2 | −99.4 | −4.68 |
| MaleCNS minus matched MLP | +89.6 | +60.2 | +12.6 | +91.6 | −93.4 | +32.12 |

MaleCNS beat shuffled wiring on four seeds, but the fifth reversed the average. All three networks had runs with no baskets. We found no wiring advantage. Five training seeds cannot rank the networks.

## Audit

Run `node tools/check_hoop_results.mjs` from the project root. It needs only Node and the checked-in files.

- [Development](development.json) records the selected validation checkpoint from each of the twelve runs on training seeds 2 and 3. The same 100 validation starts from 4242 selected checkpoints every 20 iterations. The two rates were 0.001 and 0.003. [All three arms selected 0.003](choices.json) by total validation makes.
- [Frozen hashes](frozen.json) identify the fifteen checkpoints before evaluation. The original launcher wrote paths under `logs/hoop-comparison`. Each corresponding `*-evaluated.json` here contains the entire original checkpoint, including its weights and validation curve, plus four evaluation fields. Removing those fields recovers the exact hashed JSON. Each file's `heldOut` object records the rule, seed, count and denominator.
- [Summary](summary.json) contains the unrounded statistics. The checker recomputes them from recorded counts and checks the analytic episode flags. It validates the archived evidence without replaying the test set. Only the analytic file includes individual episode outcomes.

For a development replay, use `node tools/eval_weights.mjs results/hoop/final-cns-s21-lr0.003-evaluated.json --rule hoop --eval-seed 4343 --eval 100`. This uses different starts from the historical comparison.
