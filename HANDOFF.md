# Handoff: teaching a fly to shoot a basketball (MaleCNS v1.0)

Working dir: `/tmp/fly-hoops`. Date of handoff: 2026-10-04.

## Goal

A simulated fruit fly learns to grab a basketball and shoot it through a hoop.
The controller's architecture must come from the **MaleCNS v1.0** male fly brain
map — not a generic MLP. The skill itself is trained (nothing in the connectome
contains a "shoot" circuit), so: biology supplies the wiring, search supplies
the basketball.

## What the dataset is (confirmed against the user's link)

The user's blog post — https://blog.google/innovation-and-ai/technology/research/male-fruit-fly-brain-map/
(Januszewski & Jain, Google Research, 2026-09-03) — describes **MaleCNS**, the
first complete connectome of a male *Drosophila* CNS. Same dataset, so the
downloads below are the right source.

- Paper: Berg et al., *Cell* 189(18):5504-5526, 2026-09-03 (bioRxiv 2025.10.09.680999)
- Project / data: https://male-cns.janelia.org/ — v1.0 released 2026-06-08, **CC-BY 4.0**
- Partners: HHMI Janelia FlyEM, Univ. of Cambridge Zoology, MRC LMB, Google Research
- Scale: 166,391 proofread neurons, 11,691 cell types, 25.6M edges,
  160 teravoxels at 8x8x8 nm; 94% pre- / 42% post-synaptic completion

Files already on disk (`data/`, from `gs://flyem-male-cns/v1.0/connectome-data/flat-connectome/`):

| file | size | contents |
|---|---|---|
| `connectome-weights.feather` | 1003 MB | 151,856,684 edges: `body_pre, body_post, weight` (synapse counts) |
| `annotations.feather` | 14 MB | 211,577 rows: `bodyId, type, superclass, class, subclass, entryNerve, exitNerve, fruDsx, dimorphism, ...` |
| `neurotransmitters.feather` | 42 MB | per-body `consensus_nt` + `total_nt_predictions` → edge sign |

Download with plain `curl`, no auth:
```
https://storage.googleapis.com/flyem-male-cns/v1.0/connectome-data/flat-connectome/<name>.feather
```

## Annotation facts that drive the design (verified)

- `superclass` (28 values): `descending_neuron` 1314, `ascending_neuron` 1846, `vnc_motor` 708, `ol_intrinsic` 89403, …
- `class` = sensory modality: visual, olfactory, gustatory, mechanosensory_tactile,
  mechanosensory_proprioceptive, unknown_sensory, …
- `subclass` = motor domain, for the 708 `vnc_motor` neurons:
  `fl` 135 (front leg), `hl` 130 (hind leg), `ml` 116 (mid leg), `wm` 67 (wing muscle),
  `ad` 214 (abdomen), `nm` 24, `hm` 16, `xm` 6
- Transmitters: acetylcholine / glutamate excitatory, GABA (and friends) inhibitory

**Mapping to the simulator's 5 actuators** — this is the intended controller I/O:

| sim actuator | real output |
|---|---|
| thrust, pitch, yaw | `wm` wing-motor types (67 neurons) |
| grab, leg-push | `fl` / `hl` / `ml` leg-motor types (381 neurons) |

## Repository state

```
src/config.js   world + controller constants
src/sim.js      fly flight dynamics, ball physics, scoring, reward  (working, needs rebalance)
src/policy.js   773-param tanh MLP — PLACEHOLDER, to be replaced by the connectome brain
src/cem.js      cross-entropy-method / evolution strategies trainer  (works)
tools/train.mjs headless trainer + pass/fail gate; writes weights.json
tools/debug.mjs episode-termination probe
tools/probe_malecns.py  feather schema/summary probe (needs .venv/bin/python)
tools/build_brain.py    MaleCNS -> pruned visuomotor graph (WRITTEN, NEVER RUN)
data/*.feather  MaleCNS v1.0 (see above)
weights.json    placeholder-brain output from the last training run
```

Env: `.venv/bin/python` has **pyarrow 25.0.1 + numpy** (numpy confirmed importable).
Node v26.5.0 for the JS side. `package.json` has `"type": "module"`.

### Verified working

- Fly hovers (thrust 0.40 ≈ 1 g), pitches into forward flight, drag tuned
- Ball physics, backboard bounce, rim-plane scoring, release impulse along body axis + recoil
- CEM trains in seconds: 48 pop x 400 iters ≈ 3.6 s, 800 iters ≈ 10 s
- Pickup behaviour learns: 0% → **92%** episodes by iter 800
- Shots are being taken: 0.0 → 0.9 shots/episode

### Known-broken / unfinished

1. **Scoring rate is still 0%.** Reward structure is the blocker: per-step reward
   for carrying the ball beat every reason to let go of it. Fix is designed but
   half-applied — `config.js` already defines `POTENTIAL_K`, `HOLD_BONUS`,
   `TIME_COST` and `sim.js` does **not** use them yet.
2. **`tools/build_brain.py` has never been run.** It is rewritten and syntactically
   clean, but unverified. It streams the feather file twice and writes `brain.json`.
3. **The controller is still the placeholder MLP.** Nothing from MaleCNS is in the
   loop yet. `src/brain.js` does not exist.
4. **No browser UI.** No `index.html`, renderer, worker, or human controls.
5. `weights.json` on disk is from the placeholder brain — do not trust it.

## Next steps, in order

1. **Run the graph builder** (first unknown — expect a few minutes for 2 passes over 1 GB):
   ```
   .venv/bin/python tools/build_brain.py
   ```
   It writes `brain.json`: 256 sensory-fed relay types (m1) x 512 motor-driving types (m2),
   with `W_sens_m1` (256 x n_sensory_classes), `W_m1_m2` (256 x 512), `W_m2_motor` (512 x 8),
   every entry a log-compressed MaleCNS synapse count, node signs from transmitter
   prediction. **Check the tail of its output**: it prints which motor domains are covered
   and which m2 types drive each one. If `wm` or the leg domains come back empty, the
   node ranking in pass 1 needs adjusting (it ranks by `to_motor`, which currently
   counts weight toward `vnc_motor` + `descending_neuron` types only).
2. **Finish the reward rebalance** in `sim.js` — potential-based shaping so stalling
   earns nothing:
   - objective = ball while empty, rim while carrying; freeze the objective flag across
     the step so the pickup step has no spurious jump
   - `reward += POTENTIAL_K * (distPrev - distNow)` (can be negative)
   - `+ HOLD_BONUS` per step while carrying (so it prefers holding to dropping)
   - `- TIME_COST` per step
   - keep what already works: `shotMiss()`-graded release bonus (`SHOT_BONUS_MAX` 40,
     `SHOT_MISS_SCALE` 6 m, suppressed inside `SHOT_MIN_DIST` 4 m so it can't dunk from
     the cylinder) and `SCORE_BONUS` 60
3. **Write `src/brain.js`** — connectome-constrained controller replacing `src/policy.js`:
   sparse tanh forward over `brain.json`, `sensoryClasses` as the input channels, motor
   domain outputs summed and mapped onto the 5 actuators, node signs applied. Trainable
   parameters should stay small (channel gains + motor-domain gains + per-node biases,
   ~800 params) so CEM still converges in seconds; optionally a few hundred top-edge
   multipliers for capacity. Match the `policyFn(obs, out)` signature in `src/sim.js`
   (`runEpisode` calls it) so `tools/train.mjs` keeps working.
4. **Retrain and gate**: `node tools/train.mjs --iters 2000 --eval 60 --min-succ 0.5`
   exits non-zero below 50%. Do not lower the gate to make it pass — fix the reward or
   the controller instead.
5. **Browser UI** (last): `index.html` + canvas 3D renderer + module worker running the
   same CEM loop with streaming weight updates + keyboard control so a human can fly it.

## Ground rules for the next session

- Do not substitute a generic MLP for the connectome and call it done. That was the
  original mistake this project is being corrected for; be explicit about what is and
  isn't wired in.
- 151M edges cannot train in a browser. Pruning to the visuomotor backbone is a
  deliberate, stated approximation — say so in any summary.
- MaleCNS is male and its dimorphic circuits are courtship/aggression (289 male-specific,
  138 dimorphic types). Nothing in it encodes object manipulation. Basketball is
  learned on top of the architecture.
- No part of this needs the 12.7 GB synapse-point or 6.8 GB partner tables; the
  1.1 GB weight table plus 14 MB annotations plus 42 MB transmitters is enough.