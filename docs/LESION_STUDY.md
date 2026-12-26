# Causal Lesion Study (legacy rule): MaleCNS v2 Connectome vs Shuffled Null

Evaluated on **N = 500 episodes** on development seed `77777` under `--rule legacy` (locked evaluation seeds `900001` and `731946217` untouched). Unlesioned `bindLesioned()` fidelity verified against `src/brain.js:bindParams()` (`max|diff| = 0.0e+0`). Silencing clamps `h1[i] = 0` or `h2[j] = 0` directly (activation silencing, not input-only cutting).

> **Interpretation note:** In the full shuffle control (`cns-shuffled`), `W_sens_m1` is also rewired, so visual observables land on non-`visual_projection` cell types. Concentrating causal sensitivity in `visual_projection` under `cns` shows that the connectome policy routes control through its biological visual pathway; it does **not** demonstrate a scoring-rate advantage over shuffled wiring (both achieve the same intact make rate).

## 1. Intact Baselines & Failure Taxonomy

| Policy | Makes / N | Scoring (95% Wilson CI) | Clean makes (<0.53 m) | Mean rel dist | Pickup | Shots/ep | Mean return | No pickup | Held timeout | Missed/dropped |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| cns (`2231p`) | 489/500 | **97.8%** `[96.1%, 98.8%]` | 448/500 (89.6%) | 4.76 m | 97.8% | 0.98 | 102.1 | 11 | 0 | 0 |
| cns-shuffled (`2231p`) | 489/500 | **97.8%** `[96.1%, 98.8%]` | 372/500 (74.4%) | 4.74 m | 98.2% | 0.98 | 101.7 | 9 | 0 | 2 |

## 2. Input-Group Silencing (Zeroing One Sensory Group at a Time)

| Input group | MaleCNS makes | MaleCNS Δ | McNemar p | Shuffled makes | Shuffled Δ | McNemar p |
|---|---:|---:|---:|---:|---:|---:|
| aim direction (dx,dy,dz) | 0/500 | -97.8% | <1e-4 | 0/500 | -97.8% | <1e-4 |
| aim range (d) | 0/500 | -97.8% | <1e-4 | 0/500 | -97.8% | <1e-4 |
| fly velocity (vx,vy,vz) | 353/500 | -27.2% | <1e-4 | 23/500 | -93.2% | <1e-4 |
| fly altitude (y) | 487/500 | -0.4% | 0.6875 | 488/500 | -0.2% | 1.0000 |
| ball offset from rim (dx,dy,dz) | 61/500 | -85.6% | <1e-4 | 197/500 | -58.4% | <1e-4 |
| ball velocity (vx,vy,vz) | 352/500 | -27.4% | <1e-4 | 368/500 | -24.2% | <1e-4 |
| fly heading (-sin,-cos yaw) | 24/500 | -93.0% | <1e-4 | 0/500 | -97.8% | <1e-4 |
| pitch & angular rates | 383/500 | -21.2% | <1e-4 | 479/500 | -2.0% | 0.0309 |
| current thrust (wing stroke) | 484/500 | -1.0% | 0.0625 | 493/500 | +0.8% | 0.2188 |
| grab flags (hold,reach,cd) | 8/500 | -96.2% | <1e-4 | 0/500 | -97.8% | <1e-4 |
| body up axis (ux,uy,uz) | 0/500 | -97.8% | <1e-4 | 60/500 | -85.8% | <1e-4 |
| obs[20]: holding flag | 182/500 | -61.4% | <1e-4 | 0/500 | -97.8% | <1e-4 |
| obs[21]: ball in leg reach | 345/500 | -28.8% | <1e-4 | 395/500 | -18.8% | <1e-4 |
| obs[22]: post-shot cooldown | 489/500 | 0.0% | 1.0000 | 489/500 | 0.0% | 1.0000 |
| obs[0]: aim dir x (lateral) | 116/500 | -74.6% | <1e-4 | 129/500 | -72.0% | <1e-4 |
| obs[1]: aim dir y (vertical) | 0/500 | -97.8% | <1e-4 | 220/500 | -53.8% | <1e-4 |
| obs[2]: aim dir z (depth) | 27/500 | -92.4% | <1e-4 | 0/500 | -97.8% | <1e-4 |

## 3. `m1` Superclass Lesions vs Size-Matched Random Subsets

Each biological superclass in `m1` is silenced and compared against 5 random `m1` subsets of the exact same size.

| `m1` superclass (count) | MaleCNS Δ | MaleCNS rand-size mean Δ | Shuffled Δ | Shuffled rand-size mean Δ |
|---|---:|---:|---:|---:|
| `cb_intrinsic` (101) | -35.8% (310/500) | -97.8% | -97.8% (0/500) | -85.8% |
| `ascending_neuron` (93) | -35.2% (313/500) | -97.8% | -97.8% (0/500) | -97.2% |
| `visual_projection` (61) | -97.8% (0/500) | -97.7% | -68.8% (145/500) | -97.8% |
| `visual_centrifugal` (1) | -18.6% (396/500) | n/a | -0.6% (486/500) | n/a |

## 4. Sensory-Modality `m1` Sub-Population & Dale E/I Lesions

| Population (count) | MaleCNS makes | MaleCNS Δ | Shuffled makes | Shuffled Δ |
|---|---:|---:|---:|---:|
| modality `chemosensory` (37) | 140/500 | -69.8% | 0/500 | -97.8% |
| modality `gustatory` (88) | 415/500 | -14.8% | 0/500 | -97.8% |
| modality `hygrosensory` (36) | 429/500 | -12.0% | 214/500 | -55.0% |
| modality `mechanosensory` (113) | 354/500 | -27.0% | 0/500 | -97.8% |
| modality `mechanosensory_proprioceptive` (102) | 215/500 | -54.8% | 0/500 | -97.8% |
| modality `mechanosensory_tactile` (78) | 463/500 | -5.2% | 140/500 | -69.8% |
| modality `mechanosensory_tbc` (21) | 90/500 | -79.8% | 303/500 | -37.2% |
| modality `olfactory` (42) | 309/500 | -36.0% | 0/500 | -97.8% |
| modality `thermosensory` (31) | 397/500 | -18.4% | 275/500 | -42.8% |
| modality `unknown_sensory` (129) | 0/500 | -97.8% | 0/500 | -97.8% |
| modality `visual` (67) | 0/500 | -97.8% | 0/500 | -97.8% |
| Dale `m1_excitatory` (192) | 0/500 | -97.8% | 0/500 | -97.8% |
| Dale `m1_inhibitory` (64) | 189/500 | -60.0% | 0/500 | -97.8% |
| Dale `m2_excitatory` (433) | 0/500 | -97.8% | 0/500 | -97.8% |
| Dale `m2_inhibitory` (79) | 459/500 | -6.0% | 0/500 | -97.8% |

## 5. Exhaustive Single-Neuron-Type Lesions (All 256 `m1` Cell Types)

| Policy | Max single-type drop | Mean drop (all 256) | Types w/ drop ≥1% | Types w/ drop ≥5% | Types w/ p<0.05 |
|---|---:|---:|---:|---:|---:|
| cns | -97.8% | -5.3% | 55 | 31 | 48 |
| cns-shuffled | -95.8% | -3.4% | 57 | 22 | 38 |

### Single-Type Mean Causal Drop by `m1` Superclass

| Superclass (n) | MaleCNS mean drop | MaleCNS max drop | MaleCNS ≥1% / p<0.05 | Shuffled mean drop | Shuffled max drop | Shuffled ≥1% / p<0.05 |
|---|---:|---:|---:|---:|---:|---:|
| `visual_projection` (61) | 20.8% | 97.8% | 38 / 33 | 2.5% | 71.0% | 6 / 5 |
| `visual_centrifugal` (1) | 18.6% | 18.6% | 1 / 1 | 0.6% | 0.6% | 0 / 0 |
| `ascending_neuron` (93) | 0.5% | 15.8% | 11 / 10 | 5.6% | 95.8% | 34 / 25 |
| `cb_intrinsic` (101) | 0.2% | 8.2% | 5 / 4 | 2.0% | 83.2% | 17 / 8 |

### Top 12 Most Critical Single `m1` Cell Types — cns

| Rank | Cell type | Superclass | Sign | Vis wt | Makes | Δ scoring | Pickup | McNemar p |
|---:|---|---|---:|---:|---:|---:|---:|---:|
| 1 | `LPLC4` | `visual_projection` | + | 0.70 | 0/500 | -97.8% | 53.0% | <1e-4 |
| 2 | `LC10c-1` | `visual_projection` | + | 0.70 | 0/500 | -97.8% | 43.4% | <1e-4 |
| 3 | `LC9` | `visual_projection` | + | 0.52 | 16/500 | -94.6% | 89.2% | <1e-4 |
| 4 | `VS` | `visual_projection` | + | 0.57 | 38/500 | -90.2% | 79.6% | <1e-4 |
| 5 | `VSm` | `visual_projection` | + | 0.41 | 48/500 | -88.2% | 75.4% | <1e-4 |
| 6 | `MeVP9` | `visual_projection` | + | 0.73 | 134/500 | -71.0% | 58.2% | <1e-4 |
| 7 | `LC31a` | `visual_projection` | + | 0.55 | 156/500 | -66.6% | 38.6% | <1e-4 |
| 8 | `LPLC2` | `visual_projection` | + | 0.75 | 189/500 | -60.0% | 56.8% | <1e-4 |
| 9 | `MeVP18` | `visual_projection` | + | 0.43 | 198/500 | -58.2% | 75.2% | <1e-4 |
| 10 | `TmY14` | `visual_projection` | + | 0.85 | 205/500 | -56.8% | 72.6% | <1e-4 |
| 11 | `MeVP59` | `visual_projection` | + | 0.51 | 225/500 | -52.8% | 62.8% | <1e-4 |
| 12 | `LT51` | `visual_projection` | + | 0.56 | 233/500 | -51.2% | 73.8% | <1e-4 |

### Top 12 Most Critical Single `m1` Cell Types — cns-shuffled

| Rank | Cell type | Superclass | Sign | Vis wt | Makes | Δ scoring | Pickup | McNemar p |
|---:|---|---|---:|---:|---:|---:|---:|---:|
| 1 | `AN04B001` | `ascending_neuron` | + | 0.42 | 10/500 | -95.8% | 86.4% | <1e-4 |
| 2 | `AN09B060` | `ascending_neuron` | + | 0.00 | 29/500 | -92.0% | 93.4% | <1e-4 |
| 3 | `AN02A002` | `ascending_neuron` | + | 0.00 | 43/500 | -89.2% | 79.2% | <1e-4 |
| 4 | `AN17A050` | `ascending_neuron` | + | 0.00 | 57/500 | -86.4% | 77.4% | <1e-4 |
| 5 | `CB1094` | `cb_intrinsic` | + | 0.85 | 73/500 | -83.2% | 64.8% | <1e-4 |
| 6 | `CB4176` | `cb_intrinsic` | - | 0.72 | 103/500 | -77.2% | 81.4% | <1e-4 |
| 7 | `VS` | `visual_projection` | + | 0.00 | 134/500 | -71.0% | 61.0% | <1e-4 |
| 8 | `LC4` | `visual_projection` | + | 0.00 | 292/500 | -39.4% | 88.0% | <1e-4 |
| 9 | `LoVP18` | `visual_projection` | + | 0.76 | 322/500 | -33.4% | 88.0% | <1e-4 |
| 10 | `AN17A024` | `ascending_neuron` | + | 0.00 | 385/500 | -20.8% | 88.6% | <1e-4 |
| 11 | `GNG016` | `cb_intrinsic` | + | 0.41 | 392/500 | -19.4% | 94.4% | <1e-4 |
| 12 | `AN05B102c` | `ascending_neuron` | + | 0.67 | 404/500 | -17.0% | 85.8% | <1e-4 |

### Top 10 Most Critical Single `m2` Descending Types (of top 40 by readout sensitivity) — cns

| Rank | Cell type | Superclass | Sign | Actuators | Makes | Δ scoring | Pickup | McNemar p |
|---:|---|---|---:|---|---:|---:|---:|---:|
| 1 | `DNp09` | `descending_neuron` | + | yaw,grab,push | 1/500 | -97.6% | 67.6% | <1e-4 |
| 2 | `DNb03` | `descending_neuron` | + | yaw,push | 132/500 | -71.4% | 66.2% | <1e-4 |
| 3 | `DNbe007` | `descending_neuron` | + | yaw,grab,push | 187/500 | -60.4% | 99.6% | <1e-4 |
| 4 | `DNp16_b` | `descending_neuron` | + | yaw,push | 329/500 | -32.0% | 97.8% | <1e-4 |
| 5 | `DNp64` | `descending_neuron` | + | yaw,push | 442/500 | -9.4% | 89.2% | <1e-4 |
| 6 | `DNa03` | `descending_neuron` | + | yaw | 452/500 | -7.4% | 99.8% | <1e-4 |
| 7 | `DNp16_a` | `descending_neuron` | + | yaw | 455/500 | -6.8% | 97.6% | <1e-4 |
| 8 | `DNp19` | `descending_neuron` | + | pitch,push | 456/500 | -6.6% | 91.2% | <1e-4 |
| 9 | `DNpe004` | `descending_neuron` | + | yaw | 458/500 | -6.2% | 99.4% | <1e-4 |
| 10 | `DNg15` | `descending_neuron` | + | yaw,grab,push | 463/500 | -5.2% | 96.4% | <1e-4 |

### Top 10 Most Critical Single `m2` Descending Types (of top 40 by readout sensitivity) — cns-shuffled

| Rank | Cell type | Superclass | Sign | Actuators | Makes | Δ scoring | Pickup | McNemar p |
|---:|---|---|---:|---|---:|---:|---:|---:|
| 1 | `DNpe002` | `descending_neuron` | + | yaw,push | 339/500 | -30.0% | 92.2% | <1e-4 |
| 2 | `DNg01_b` | `descending_neuron` | + | yaw | 379/500 | -22.0% | 87.8% | <1e-4 |
| 3 | `DNge115` | `descending_neuron` | + | yaw,grab | 399/500 | -18.0% | 90.0% | <1e-4 |
| 4 | `DNge048` | `descending_neuron` | + | yaw,grab,push | 424/500 | -13.0% | 93.2% | <1e-4 |
| 5 | `DNge077` | `descending_neuron` | + | yaw | 430/500 | -11.8% | 88.2% | <1e-4 |
| 6 | `DNp38` | `descending_neuron` | + | yaw | 455/500 | -6.8% | 92.6% | <1e-4 |
| 7 | `DNge091` | `descending_neuron` | + | yaw | 469/500 | -4.0% | 94.6% | <1e-4 |
| 8 | `DNg100` | `descending_neuron` | + | yaw,grab,push | 475/500 | -2.8% | 96.6% | 0.0005 |
| 9 | `DNge063` | `descending_neuron` | - | thrust,push | 477/500 | -2.4% | 95.8% | 0.0169 |
| 10 | `DNb05` | `descending_neuron` | + | yaw,grab,push | 478/500 | -2.2% | 96.6% | 0.0192 |
