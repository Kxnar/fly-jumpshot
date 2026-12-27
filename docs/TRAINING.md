# Why the connectome previously scored 0%

Four bugs accounted for the original 0.0% connectome rate:

1. **Rank-8 sensory aliasing (`src/brain.js`):** Assigning every observable in a modality the same `W_sens_m1` column reduced `Ws` (`256 x 26`) to numerical rank **8/26**, summing `dx + dy + dz - sin(yaw) - cos(yaw) + ux + uy + uz` into one scalar and `holding + in_reach + cooldown` into one scalar before `m1` ran. Giving each observable a fixed cosine receptive field strictly supported on its MaleCNS modality (`W_sens_m1[i, m] > 0`) restores `rank(Ws) = 26/26`.
2. **Untyped mega-node and 1-hop visual truncation (`tools/build_brain.py`):** Replacing null `type` values with `"untyped"` pooled 47,071 bodies into `m2[0] = "untyped"` (57.6% of visual `m1 -> m2` weight), and 1-hop photoreceptor ranking left only 4 `visual_projection` types (`3/89 pitch, 3/90 yaw, 2/90 thrust, 6/201 grab, 8/199 push` real DNs). Excluding untyped bodies and propagating photoreceptor input 3 hops through `ol_intrinsic` activates 61 `visual_projection` types (`LT51`, `LPLC4`, `LPLC2`, `LLPC1`, `LC4`, …) and raises real top-32 visual-to-actuator reach to `67/87 pitch, 60/86 yaw, 48/86 thrust, 98/201 grab, 124/199 push` (`tools/audit_brain.py`).
3. **Optimizer and reward farming (`src/ppo.js`, `src/sim.js`):** Unpaired 1-episode CEM in ~2,230 dimensions stalled; analytic-gradient PPO with GAE (all 2,231 `cns` actor drive gradients verified against finite differences to `3.4e-11` and all 2,245 `mlp-matched` gradients to `4.5e-11` in `tools/verify_brain.mjs`) plus reward-only `FLY_SHOT_BONUS_CAP=1` (enabled by default throughout) solved the task in 25,600 episodes.
4. **Gain sign-flipping and redundant hot-path math (`src/brain.js`):** Replaced `2 * tanh(p) + 1` (which went negative and inverted explicit hidden Dale polarities) with `exp(log(3) * tanh(p))` in `(1/3, 3)`, precomputed effective gains in `bindParams()`, and fixed `prune.keptFraction`.

---

## Training speed (`npm run bench`)

Measured under `flock` on an AMD Ryzen 7 5700U (Node `v26.14.0`, 3 trials, `pop=48`, `iters=20`):

| Metric | Baseline (`85bbfb8`, v1 brain, 4,160 edges) | Current (`feat/scoring-policy`, v2 brain, 6,686 edges) | Speedup |
|---|---:|---:|---:|
| `sim` rollout | 653,858 steps/s | 723,093 steps/s | 1.11× |
| `mlp` forward / CEM | 355,104/s · 15.36 ms/iter | 775,308/s · 7.44 ms/iter | 2.18× / 2.06× |
| `cns` forward / CEM | 19,625/s · 148.18 ms/iter | 42,857/s · 39.91 ms/iter | **2.18× / 3.71×** |

The recorded simulation rates left out the last step of each episode, so both absolute rates are about 3% low for 35-step episodes and the ratio is unchanged if both runs used the same episodes.
