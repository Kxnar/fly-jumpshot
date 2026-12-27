# Earlier experiment — legacy vertical target (`--rule legacy`)

The earlier `main` simulator checked a vertical target plane (`z = -12.0 m`, `v.z < -0.1`, end-of-step offset `< 1.076 m`) while the browser drew an illustrative horizontal ring. That rule is preserved under `--rule legacy` (and inferred automatically for untagged weight files).

### Five-seed comparison (`seeds 11–15`, 5,000 held-out starts per seed on `seed 610246`)

Full report, per-seed tables, and exact retraining/replay commands are in [docs/SCORING.md](SCORING.md), [docs/SCORING_RUNS.md](SCORING_RUNS.md), and [results/scoring/report.json](../results/scoring/report.json) (all four arms trained with identical PPO settings: 400 iters × 64 eps, `lr 0.003→0.0003`, `FLY_SHOT_BONUS_CAP=1`; that experiment used neither the reserved bank nor the horizontal-hoop bank).

- **Two of five MaleCNS seeds (`12` and `15`) learned nothing useful (`0/5,000` each)**, while seeds `11`, `13`, and `14` scored `85.46%`, `97.40%`, and `92.28%`.
- **Shuffled wiring did at least as well** (`78.76%` vs `55.03%`; paired real minus shuffled mean difference **−23.73 percentage points**, 95% t-CI `−76.83 to +29.37`, exact two-sided sign-flip `p = 0.125`; 1 of 5 shuffled seeds failed).
- **Matched MLP scored 99.32% across all five seeds** (0 failed seeds).

| Controller | Params | Makes / starts (`seed 610246`) | Mean score | 95% seed bootstrap | Clean makes / starts (`<0.53 m` at plane) | Makes / releases | Failed seeds (`0%`) |
|---|---:|---:|---:|---:|---:|---:|---:|
| **MaleCNS v2 connectome** | 2,231 | **13,757 / 25,000** | **55.03%** | `17.09% to 92.96%` | 10,559 (42.24%) | 13,757 / 36,632 | **2 / 5** (`12, 15`) |
| **Shuffled MaleCNS v2 null** | 2,231 | **19,690 / 25,000** | **78.76%** | `39.29% to 99.16%` | 17,270 (69.08%) | 19,690 / 32,067 | 1 / 5 (`15`) |
| Plain MLP (`26x24x5`) | 773 | 16,923 / 25,000 | 67.69% | `27.87% to 99.57%` | 13,917 (55.67%) | 16,923 / 28,419 | 1 / 5 (`12`) |
| Matched MLP (`26x70x5`) | 2,245 | **24,831 / 25,000** | **99.32%** | `98.91% to 99.70%` | 21,298 (85.19%) | 24,831 / 24,892 | 0 / 5 |
| Untrained MaleCNS v2 init | 2,231 | 0 / 25,000 | 0.00% | — | 0 (0.00%) | No releases | 5 / 5 |
| Analytic damped-ballistic baseline | 0 | 5,000 / 5,000 | 100.00% | — | 4,531 (90.62%) | 5,000 / 5,000 | — |

**Why seeds 12 and 15 failed (`>98%` pickup, `0%` score; diagnosed on dev seed `77777`):** Both policies converged into a floor-skimming reward-shaping local optimum (`maxValScore = 0%` across all 400 iterations). They fly down to `flyY = 0.19 m` (`FLY_FLOOR`), grab the ball, carry it at floor level under or past the hoop (`flyZ = -10.95 m` / `-12.65 m` vs rim `-12.0 m`, where the `3.51 m` vertical gap plus `~1.8 m` lateral offset already clears `SHOT_MIN_DIST = 4.0 m`), and release with minimal leg push (`act[4] = 0.16` / `0.08`, vs `0.81` on working seed 13). The resulting flat ground pass (`vy = 1.22–1.27 m/s`, crossing `~3.24 m` below the rim) still earns `~10` partial `shotBonus` (`return ≈ 24`) with zero early landings. Failed `cns-shuffled-s15` and `mlp-s12` hit the same local optimum.

*Retraining and replay:* The 20 per-seed checkpoint JSONs (~789 KB total, unused by the viewer or tests) are omitted from git; retrain into a fresh directory and reproduce `results/scoring/report.json` with:

```bash
D="$HOME/.cache/fly-jumpshot/five-seeds"
FLY_SHOT_BONUS_CAP=1 nice -n 8 node tools/exp_scoring.mjs --dir "$D" --seeds 11,12,13,14,15 --jobs 3 -- --rule legacy --opt ppo --iters 400 --lr 0.003 --eval-every 20 --brain-file brain.json --eval-seed 77777 --eval 200
node tools/eval_scoring.mjs --dir "$D" --brain-file brain.json --json "$D/report.json"
```

### Single-run checkpoints shipped for legacy replay (`seed 1`, `seed 888888`, N = 500)

The checked-in legacy weight files (`weights.json`, `weights-shuffled.json`, `weights-mlp-matched-*.json`) are **single training runs (`seed 1`)**, not the five-seed average above (`55.03%` MaleCNS / `78.76%` shuffled / `99.32%` matched MLP).

> After one PPO training run, the MaleCNS-derived controller scored in 493/500 held-out simulator episodes (98.6%, seed 888888). It made 493 releases. The other seven episodes ended without a pickup. The simulator awards a score for crossing a vertical target plane within 1.076 m of centre at the end of the crossing step. At the interpolated plane, 451/493 releases (91.5%, or 90.2% of all starts) met a stricter 0.53 m centre-offset limit for full-ball clearance. The visible horizontal hoop is illustrative. Shuffled wiring scored in 494/500 episodes.

Evaluated deterministically on **N = 500 held-out starts (`seed 888888`)** disjoint from training (`seed 1`), validation (`seed 4242`), and development cross-checks (`seed 77777`, `seed 31337`). Archived illustration on `seed 1025` (`5.30 m` pre-release fly-to-rim distance): [docs/shot-connectome.png](shot-connectome.png) / [docs/shot-connectome.webp](shot-connectome.webp).

| Controller (single training run) | Params | Training setup | Scores / 500 (`seed 888888`) | 95% Wilson CI | Clear / attempts (`<0.53 m`) | Clear / starts | Fly release dist mean `[min, max]` m | Pickup | Shots/ep | Mean return |
|---|---:|---|---:|---|---:|---:|---:|---:|---:|---:|
| Untrained MaleCNS v2 init (`s=1`) | 2,231 | none | **0 / 500 (0.0%)** | `[0.0%, 0.8%]` | — | 0.0% | — | 0.0% | 0.00 | -2.9 |
| **MaleCNS v2 connectome** (`weights.json`, single run) | **2,231** | PPO, 400 iters, `s=1`, `lr 0.003→0.0003` | **493 / 500 (98.6%)** | `[97.1%, 99.3%]` | 451/493 (91.5%) | 90.2% | 4.78 `[3.95, 5.48]` | 98.6% | 0.99 | 103.1 |
| **Shuffled MaleCNS v2 null** (`weights-shuffled.json`, single run) | **2,231** | PPO, 400 iters, `s=1`, `shuf=1`, `lr 0.003→0.0003` | **494 / 500 (98.8%)** | `[97.4%, 99.4%]` | 378/494 (76.5%) | 75.6% | 4.75 `[3.56, 5.24]` | 98.8% | 0.99 | 102.7 |
| Matched MLP (`weights-mlp-matched-lr001.json`, single run, **retrospective**) | 2,245 | PPO, 400 iters, `s=1`, `lr 0.001→0.0001` | **496 / 500 (99.2%)** | `[98.0%, 99.7%]` | 469/496 (94.6%) | 93.8% | 4.98 `[4.01, 5.94]` | 99.2% | 0.99 | 104.9 |
| Matched MLP (`weights-mlp-matched-lr003.json`, single run, common-LR) | 2,245 | PPO, 400 iters, `s=1`, `lr 0.003→0.0003` | **0 / 500 (0.0%)** | `[0.0%, 0.8%]` | 0/1,944 (0.0%) | 0.0% | — | 99.4% | 3.89 | 28.7 |
| Shipped CEM MLP (`weights-mlp-control.json`, single run) | 773 | CEM, 3000 iters, `s=12345` | **315 / 500 (63.0%)** | `[58.7%, 67.1%]` | 265/357 (74.2%) | 53.0% | 4.77 `[4.37, 5.56]` | 73.4% | 0.71 | 70.7 |
| Analytic damped-ballistic baseline (`tools/analytic_baseline.mjs`) | 0 | pure physics BVP solver (`obs` only) | **500 / 500 (100.0%)** | `[99.2%, 100.0%]` | 460/500 (92.0%) | 92.0% | 5.97 `[5.21, 6.51]` | 100.0% | 1.00 | 103.1 |

*Notes:*
- `weights-mlp-matched-lr001.json` was trained during earlier development (`lr 0.001→0.0001`) and evaluated on `seed 888888` retrospectively; both `lr 0.001` and `lr 0.003` matched-MLP checkpoints are committed.
- On development cross-check banks (`seed 77777`, N=500): CNS `489/500` (`448/489` clear), Shuffled `489/500` (`372/491` clear), Matched MLP `.001` `497/500` (`476/497` clear), Matched MLP `.003` `0/500`, CEM MLP `289/500`, Analytic `500/500`. On `seed 31337` (N=200): CNS `197/200`, Shuffled `199/200`, Matched MLP `.001` `198/200`, Matched MLP `.003` `0/200`, CEM MLP `111/200`, Analytic `200/200`.
- **Causal lesion study (legacy rule, `seed 77777`, N=500, [docs/LESION_STUDY.md](LESION_STUDY.md)):** Silencing each of the 256 `m1` cell types individually (clamping activation `h1[i] = 0`) concentrates drop in `visual_projection` for MaleCNS (mean drop `20.8%`, 38/61 types `≥ 1%`, top `LPLC4`/`LC10c-1` `-97.8%`; vs `0.55%` for `ascending_neuron` and `0.16%` for `cb_intrinsic`), whereas in `cns-shuffled` reliance spreads into `ascending_neuron` (`5.56%` mean) and `cb_intrinsic` (`2.01%` mean) because full shuffling also rewires `W_sens_m1` visual columns onto non-visual types. This shows the connectome policy routes control through its visual-projection pathway rather than bypassing it, while make rate itself ties shuffled wiring (`489/500` vs `489/500`).
