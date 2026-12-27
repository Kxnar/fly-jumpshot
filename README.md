# ts fly ballin

A simulated fruit fly learns to pick up a basketball and shoot it through a hoop. Its controller uses a pruned graph of cell types from the MaleCNS v1.0 fruit fly connectome.

![Horizontal hoop pilot on validation start 4242](docs/hoop-pilot.png)

## Results

**We found no scoring advantage for fly wiring.** Training was unreliable for every network. Five seeds are too few to rank them.

Each seed column counts baskets on the same 500 held-out starts, including failed pickups. The standard deviation is in percentage points across training seeds.

| Controller | Seed 21 | 22 | 23 | 24 | 25 | Mean | Sample SD |
|---|---:|---:|---:|---:|---:|---:|---:|
| MaleCNS | 448 | 301 | 63 | 458 | 0 | **50.8%** | 42.7 pp |
| Shuffled wiring | 425 | 73 | 0 | 392 | 497 | **55.5%** | 44.9 pp |
| Matched MLP | 0 | 0 | 0 | 0 | 467 | **18.7%** | 41.8 pp |

**Simulator limitation.** The grip can put the ball below the floor. On 100 development starts from seed 4343, every first release by the seed 24 MaleCNS policy began with the ball centre below ground. The first free step lifts the centre to at least the ball radius. The [physics audit](docs/GROUNDED.md) also found pickup jumps of up to 0.92 m. These results use the original `hoop` rule. Select **hoop v2** for corrected carry physics.

The analytic controller made **500/500** in one evaluation. [Protocol](docs/HOOP_PROTOCOL.md) · [Checkpoints and evidence](results/hoop/)

## Run it

With Node 22 or newer, run `npm run serve` and open [localhost](http://127.0.0.1:8080/). The viewer shows a separate seed 1 pilot that made 89/100 on the validation starts used to select it.

Run `npm test` for the tests or `node tools/check_hoop_results.mjs` to check the archive offline. [Training, replay and project layout](docs/RUNNING.md)

## Network

```
26 obs ──▶ modality-constrained receptive fields (rank 26/26)
       ──▶ 256 m1 relays (61 visual_projection, 101 cb_intrinsic, 93 AN, 1 vis_cent)
       ──▶ 512 m2 descending neurons (480 DN, 26 vnc_eff, 5 eff_asc, 1 eff_desc)
       ──▶ 5 actuators via MaleCNS muscle domains (wm -> pitch/yaw/thrust, fl -> grab, hl+ml -> push)
```

Each first-layer cell type keeps its 32 strongest downstream connections. The resulting 6,686 edges retain 71.4% of log-compressed weight and 95.4% of raw synapses between these layers. The graph fixes hidden connection signs, sensory support and motor driver sets.

Training adjusts positive gains, biases and 659 motor readout weights. Of 2,231 stored parameters, 1,952 reach an output and change from initialization. Gains use `exp(log(3) * tanh(p))` to stay between 1/3 and 3.

## Approximations

- The model reduces 151.9 million connections to three layers of cell types. Visual input propagates through three optic-lobe hops.
- Neurotransmitter votes determine signs. Ties and missing evidence default to positive for 7 first-layer and 27 second-layer types. Motor readouts can change sign.
- The 26 observations replace a retina. Sensory assignments and tuning are hand-designed, including ball velocity on olfactory channels.
- A make requires a downward crossing at 3.70 m with centre offset below 0.53 m. The simulator checks clearance at that instant and omits rim and backboard collisions.

[Earlier vertical-target results](docs/LEGACY.md) · [Why training originally scored zero](docs/TRAINING.md) · [Speed measurements](docs/TRAINING.md#training-speed-npm-run-bench)

## License

Code and trained parameter files (`weights*.json`) are **MIT** — see [LICENSE](LICENSE).

`brain.json` is derived from the **MaleCNS v1.0** connectome and is **not** covered by MIT; it remains under **Creative Commons Attribution 4.0 International (CC-BY 4.0)**:

> Berg, S. et al. *A complete male fruit fly connectome.* **Cell** 189(18), 5504–5526 (2026). Data: <https://male-cns.janelia.org/>
