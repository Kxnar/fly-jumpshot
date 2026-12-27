# Fly Jumpshot

Can a network built from fruit fly wiring learn to shoot a basketball? A simulated fly has to find the ball, pick it up and release it through a horizontal hoop. We compared a controller built from MaleCNS v1.0 wiring with shuffled wiring and a dense neural network of similar size.

![Matched MLP flying to the ball and shooting through the corrected hoop](docs/hoop-v2.webp)

The demo shows the lower-median run of the dense network, training seed 41, on a development start.

## What learned to shoot?

**Nine of ten dense networks trained by trial and error made at least 400 of 500 shots.** One fell short with 364. The exact 95% interval for the fraction of training runs reaching that threshold is 55.5% to 99.7%.

| PPO alone | Mean make rate | Runs at or above 80% | Runs with zero makes |
|---|---:|---:|---:|
| Matched MLP | 93.30% | 9/10 | 0 |
| MaleCNS | 43.30% | 1/10 | 3 |
| Shuffled wiring | 52.02% | 4/10 | 3 |

**We found no scoring advantage for fly wiring in this task, at this budget.** MaleCNS averaged 8.72 percentage points below shuffled wiring. The paired 95% interval ran from −50.17 to +32.73 points (exact sign-flip p = 0.652).

The [full results](docs/CONFIRMATION.md) include every seed and a separate comparison starting from solver supervision. We ran 63 development experiments first. All 45 in [round one](docs/LEARNING_DEV.md) missed the target. [Round two](docs/ROUND_TWO.md) led to the longer training budget.

The earlier [original hoop results](results/hoop/) used a simulator that let the ball go below the floor and jump into the grip. The [corrected simulator](docs/GROUNDED.md) keeps it above the floor. Earlier scores are separate.

## Run it

With Node 22 or newer, run `npm run serve` and open [the viewer](http://127.0.0.1:8080/). It has no npm dependencies. Switch controllers to watch the same training seed with different wiring.

Run `node tools/confirmation.mjs` to check the archive offline. Run `npm test` for the tests. The browser suite and capture tool need Chromium. Set `CHROME_PATH` if it is outside the Playwright cache. [Commands and project layout](docs/RUNNING.md)

## Network

```
26 obs ──▶ modality-constrained receptive fields (rank 26/26)
       ──▶ 256 m1 relays (61 visual_projection, 101 cb_intrinsic, 93 AN, 1 vis_cent)
       ──▶ 512 m2 descending neurons (480 DN, 26 vnc_eff, 5 eff_asc, 1 eff_desc)
       ──▶ 5 actuators via MaleCNS muscle domains (wm -> pitch/yaw/thrust, fl -> grab, hl+ml -> push)
```

Each first-layer cell type keeps up to 32 of its strongest downstream connections. Of 256 types, 83 have fewer than 32. The resulting 6,686 edges retain 71.4% of log-compressed weight and 95.4% of raw synapses between these layers. The graph fixes hidden connection signs, sensory support and motor driver sets.

Training adjusts positive gains, biases and 659 motor readout weights. Of 2,231 stored parameters, 1,952 reach an output and change from initialization. Gains use `exp(log(3) * tanh(p))` to stay between 1/3 and 3.

## Approximations

- The model reduces 151.9 million connections to three layers of cell types. Visual input propagates through three optic-lobe hops.
- Neurotransmitter votes determine signs. Ties and missing evidence default to positive. [Seven first-layer and 27 second-layer types](results/sign-defaults.json) had no usable votes. Motor readouts can change sign.
- The 26 observations replace a retina. Sensory assignments and tuning are hand-designed, including ball velocity on olfactory channels.
- A make requires a downward crossing at 3.70 m with centre offset below 0.53 m. The simulator checks clearance at that instant and omits rim and backboard collisions.

[Earlier vertical-target results](docs/LEGACY.md) · [Why training originally scored zero](docs/TRAINING.md) · [Speed measurements](docs/TRAINING.md#training-speed-npm-run-bench)

## License

Code and trained parameters use the [MIT licence](LICENSE).

`brain.json` is derived from the **MaleCNS v1.0** connectome and retains its **Creative Commons Attribution 4.0 International (CC-BY 4.0)** licence.

> Berg, S. et al. *A complete male fruit fly connectome.* **Cell** 189(18), 5504–5526 (2026). Data: <https://male-cns.janelia.org/>
