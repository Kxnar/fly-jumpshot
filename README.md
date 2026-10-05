# fly-hoops

A simulated fruit fly learns to grab a basketball and shoot it through a hoop.
The controller's **architecture** is pruned from the **MaleCNS v1.0** male fruit
fly brain connectome. The skill is trained — nothing in a fly brain encodes
shooting a basketball, so biology supplies the wiring and search supplies the
basketball.

```
senses ──▶ 256 m1 interneurons ──▶ 512 m2 descending neurons ──▶ motor domains
          (L1, L2, il3LN6…)       (DNp31, DNa08, DNg82…)         (wm fl hl ml ad…)
   ▲                                                                   │
   │      weights = real MaleCNS synapse counts, fixed                │
   │      polarities = real predicted transmitter, fixed              │
   └──────────────────────── gains + biases only (~1.5k) ──────────────┘
                              trained by CEM
```

---

## What is actually MaleCNS, and what is not

This is the part worth being pedantic about.

**From the dataset (CC-BY 4.0, [male-cns.janelia.org](https://male-cns.janelia.org/)):**

| thing | where it comes from |
|---|---|
| the three weight matrices (`W_sens_m1`, `W_m1_m2`, `W_m2_motor`) | real synapse counts out of `connectome-weights.feather`, log-compressed |
| which cell types are in the hidden layers | ranked by actual incoming/outgoing synapse weight |
| every neuron's polarity | `consensus_nt` from `neurotransmitters.feather` — GABA/glutamate etc. |
| the actuator→muscle mapping | `wm` (wing muscle) for pitch/yaw/thrust, `fl`/`hl`/`ml` (leg) for grab/push |
| which of the 11 sensory modalities a relay hears from | measured, from the `class` column |

**Not from the dataset — stated approximations:**

- **Pruning.** 151.9M edges → a 3-layer backbone. Only 26.0M edges have *both*
  endpoints annotated (MaleCNS annotations cover presynaptic cells well and
  postsynaptic ones poorly: 91.7% vs 20.2% hit rate), and of those we keep the
  edges touching the selected 768 types.
- **Layer count.** The real path is brain → descending → `vnc_intrinsic` →
  `vnc_motor`. We collapse to brain → descending → motor neuron. Note we
  deliberately use *descending neurons* and not `vnc_intrinsic` for m2, even
  though `vnc_intrinsic → vnc_motor` is 155k edges against descending's 17.6k,
  because the brain projects into the VNC through descending neurons.
- **Sensory fan-out.** The simulator exposes 26 numbers, not a retina. The
  mapping of observables onto the 11 MaleCNS modalities (`ROUTING` in
  `src/brain.js`) is hand-specified. It is the one stage of the input path not
  taken from data.
- **Weights are on a per-population basis, not per-synapse.** `h2[j] = Σ_i W[i][j]·h1[i]`
  ignores how many neurons of type `i` there are, so a weight is "how strongly
  type i projects onto type j", not "how many synapses".
- **Sparsification.** m1→m2 is kept at top-32 out-degree per m1 node. The dense
  matrix has 7132 nonzeros and this keeps 4160 of them (100% of the synapse
  *weight*, but 58% of the edges) — some out-degrees reach 191.

**Not in the connectome, and never will be:** the reward, the observation
encoding, the trained gains, and the trained read-out weights. The read-out
*driver sets* are connectome-constrained — an actuator is only ever summed over
m2 types that innervate its muscle domain — but the weights start at the
MaleCNS synapse values and are searched from there, because synapse strength is
not a constant in biology. MaleCNS is a male fly brain; its dimorphic circuits
are courtship and aggression. Object manipulation is learned on top of the
architecture.

---

## Results

Measured with `node tools/train.mjs`, pop 48, seed 12345, 60 evaluation
episodes, 7-second episodes at 20 Hz control.

| controller | trainable | scoring | pickup | shots/ep |
|---|---|---|---|---|
| placeholder MLP (ablation, **not** the connectome) | 773 | **46.7%** | 66.7% | 0.67 |
| MaleCNS backbone | 1583 | **0.0%** | 0.0% | 0.00 |
| hand-written scripted policy (sanity check, not learned) | 0 | 8.0% | 60.0% | 0.60 |

**The connectome backbone does not work, and the placeholder MLP beats it.**

The reward is not the problem. A scripted policy earns 20.6 mean return against
the connectome brain's 0.8, so the objective is informative and the basket is
genuinely reachable — full shot bonus from 4–10 m out at pitch ≈0.23 rad and
near-max leg power (`node tools/probe_shot.mjs`).

### Why it fails

`node tools/diag_capacity.mjs` runs the ablations (~8.5 min, arms in parallel).
Its control arm reproduces `train.mjs` bit-for-bit, including every logged
mean-elite, so the comparison is against the repo's own numbers rather than a
re-tuned baseline.

| variant | params | mean-elite | scoring | pickup |
|---|---|---|---|---|
| mlp (control) | 773 | 113.69 | 46.7% | 70.0% |
| cns (control) | 1583 | 0.67 | 0.0% | 0.0% |
| + random read-out vectors | 1583 | 17.79 | 0.0% | 30.0% |
| + trainable read-out | 2255 | 18.58 | 0.0% | 35.0% |
| + wing actuators share the wm population | 1583 | 19.43 | 0.0% | 30.0% |
| + random m1→m2 weights (mirror control) | 1583 | 0.67 | 0.0% | 0.0% |
| + per-observable inputs (no modality sum) | 1598 | 0.65 | 0.0% | 0.0% |
| + fully trainable m1 input weights | 8254 | 1.65 | 0.0% | 0.0% |
| + wide CEM (pop 128, 6× slower sigma decay) | 1583 | 13.20 | 0.0% | 36.7% |
| mlp + wide CEM | 773 | 113.85 | **76.7%** | 85.0% |

Two findings, both control-validated:

1. **The 0% pickup is the motor read-out.** The only arms that pick the ball up
   are the three that change the output side. `randOut` is the clean one:
   identical parameter count, identical CEM settings, identical everything
   except the five fixed read-out vectors, and pickup goes 0% → 30% (40/45/40%
   across three seeds). The mirror control — randomising m1→m2 weights while
   keeping the read-out — moves the number by exactly nothing. So it is
   specifically the read-out *values*.

2. **No single ablation rescues scoring.** Every connectome arm takes 0.00
   shots/ep in every seed. What they share, and the MLP does not, is that the
   trained actuators go near-constant and lock into a roughly one-dimensional
   subspace (|r| = 0.76–1.00 among yaw/thrust/grab/push). Consequently every
   connectome arm's best policy is "pick up the ball and hold it forever",
   worth `HOLD_BONUS × 140 − TIME_COST × 140 = 14.0` per episode, against the
   MLP's 113.7.

### Two bugs the diagnosis surfaced in our own work

- **The modality-sum input map has rank 8, not 11.** `gustatory` and
  `mechanosensory_tactile` are identical rows; so are `thermosensory` and
  `hygrosensory`; `chemosensory` is a subset of `visual`. That annihilates 18 of
  26 observable directions before m1 runs. Worst is `carrying`, which shares a
  channel sum with `ball in reach` and `cooldown` — the grab/release decision.
  Linear-probe R² for reconstructing each observable from the 11 channel values:
  heading sin 0.18, carrying 0.18, body-up x 0.05, ball-rim y 0.14; recoverable
  are altitude 1.00, fly vy 0.98, ball-rim x 0.95, aim-dir y 0.93. Mean 0.537.
  `src/brain.js` now gives every observable its own input unit instead.
- **Trained gains collapse onto the tanh plateau.** 47% of m1 and 43% of m2
  units above |h| = 0.95 at the champion (0.0% / 0.2% at init), with actuator
  output sd ≈ 0.000–0.001. More search saturates more (wide CEM: 66% / 64%).
  Gains are now parameterised so they cannot run away, though the evidence says
  saturation is a symptom rather than the cause — removing it with a 10× smaller
  CEM step still yields 0 shots.

### Still unsolved

The fixes above are in `src/brain.js` and none of them clear the gate. The
reward has a real local optimum at "hold forever" that every connectome variant
falls into, and relaxing the output freedom buys pickup but never a shot. The
hand-written scripted policy *does* escape it through this same interface,
which argues the architecture is capable and the search is the problem — but
that script was written with task knowledge the search does not have.

Not yet ruled out: forced cell polarity, the top-32 scatter topology itself,
optimiser choice (no gradient method, no per-block sigma, one episode per
candidate), and whether the reward punishes "hold forever" too heavily for a
policy with this little output freedom.

`--brain mlp` exists so this comparison can be re-run rather than taken on
trust. It is a control, not the product.

---

## Quickstart

### Linux / macOS

```bash
# 1. data (~1.1 GB, no auth)
mkdir -p data
for f in annotations connectome-weights neurotransmitters; do
  curl -LO "https://storage.googleapis.com/flyem-male-cns/v1.0/connectome-data/flat-connectome/$f.feather"
done
mv *.feather data/

# 2. python for the graph builder only (pyarrow + numpy)
python3 -m venv .venv
.venv/bin/pip install pyarrow numpy
.venv/bin/python tools/build_brain.py        # ~26 s on 16 cores, ~2 GB RAM

# 3. train (pure Node, no deps)
node tools/train.mjs --iters 3000 --eval 60 --min-succ 0.5

node tools/serve.mjs --port 8080             # then open http://127.0.0.1:8080/
```

`brain.json` is committed (897 KB, a derived artifact of the CC-BY data), so you
can skip steps 1–2 and go straight to the browser. `weights.json` is *not*
committed while the connectome run fails its gate — the page reports the
connectome arm as failed rather than claiming success.

### Windows (PowerShell)

```powershell
# 1. data
New-Item -ItemType Directory -Force data | Out-Null
$base = "https://storage.googleapis.com/flyem-male-cns/v1.0/connectome-data/flat-connectome"
foreach ($f in "annotations","connectome-weights","neurotransmitters") {
  curl.exe -L -o "data/$f.feather" "$base/$f.feather"
}

# 2. graph builder
py -m venv .venv
.\.venv\Scripts\python.exe -m pip install pyarrow numpy
.\.venv\Scripts\python.exe tools\build_brain.py

# 3. train
node tools\train.mjs --iters 3000 --eval 60 --min-succ 0.5

# 4. view
node tools\serve.mjs --port 8080
```

Use PowerShell 7 (`pwsh`) rather than Windows PowerShell 5.1 — the `foreach`
loop syntax above is the same, but PS 7 handles the paths more predictably.
`serve.mjs` binds to `127.0.0.1` by default; pass `--host 0.0.0.0` if you want
to reach it from another machine.

### Does this need the RTX 2080 Super?

No, and using it would not help. Being specific about why, since you offered:

- **The trainer is gradient-free.** CEM is evolution strategies: sample a
  population, keep the elite, refit. There is no backward pass, so there is
  nothing for a GPU's tensor cores to accelerate. 3000 iterations take 41 s on
  one CPU thread.
- **The bulk of the compute is not the thing being optimised.** The fixed
  MaleCNS wiring is 131k edges doing the forward-pass work, and it is *identical
  in every candidate*. Only the ~1.5k gains and biases change. Optimising 1.5k
  scalars is a CPU-shaped problem.
- **The one expensive step is the graph build**, which is pyarrow + numpy over
  the 1.1 GB edge table — memory-bandwidth bound, ~26 s on 16 cores, ~2 GB RAM.
  A GPU does not help a sort-and-bincount over 151M edges.
- **What would actually change the results** is more *trainable* parameters or
  a better observation encoder, not more FLOPS. Both are CPU-side design
  changes.
- If you did want a GPU, the honest version of that project is to abandon CEM
  and backprop through the sparse 131k-edge graph in JAX or PyTorch on CUDA.
  That is a different (and larger) design, and it is not what this repo does.

So: run it on the 2080 Super's host CPU, ignore the GPU. If you want the box
busy, run several seeds in parallel — `--seed 1`, `--seed 2`, … each takes about
40 s and gives you a much better read on run-to-run variance than one long run.

---

## Browser

```bash
node tools/serve.mjs --port 8080     # then open http://127.0.0.1:8080/
```

ES modules need a real origin, so opening `index.html` from the filesystem will
not work.

- **watch brain** — the selected controller plays itself, chase or sideline camera
- **fly it** — you drive it: `W`/`S` pitch, `A`/`D` yaw, `Space` hold/release the
  legs, `Q`/`E` leg push power, `Shift`/`Ctrl` thrust, `R` reset
- **train here** — CEM in a module worker, weights streaming in live so you can
  watch a run improve while it happens

The **controller** selector switches between the MaleCNS backbone and the
placeholder-MLP control without a reload. The control is labelled as a control
everywhere it appears, including in the downloadable provenance report, where it
emits `CONTROL, NOT A CONNECTOME` in place of the MaleCNS provenance block. Since
the backbone does not currently learn, this is the only arm that shows a basket
going in — measured live at ~32% of episodes over a 90-second window, against
46.7% over the 140 episodes `train.mjs` evaluates.

`window.__fly` exposes the live sim state from the browser console.

---

## Layout

```
src/config.js    world + controller constants (single source of truth)
src/sim.js       flight dynamics, ball physics, scoring, reward
src/brain.js     the connectome-constrained forward pass (no I/O)
src/factory.js   picks brain: connectome or MLP ablation
src/cem.js       cross-entropy-method trainer (brain-agnostic)
src/policy.js    the placeholder MLP, kept only as an ablation control
web/             browser app: renderer, keyboard control, CEM worker
tools/build_brain.py    MaleCNS -> pruned visuomotor graph -> brain.json
tools/train.mjs         headless training + pass/fail gate
tools/probe_shot.mjs    is the basket reachable? scripted policy + shot geometry
tools/diag_capacity.mjs ablations for why the backbone underperforms
tools/diagnose.py       connectome structure probes (pyarrow)
tools/serve.mjs         static server for the page
tools/brainfile.mjs     node-only brain.json loader
brain.json                the pruned MaleCNS backbone (derived, committed)
weights-mlp-control.json  MLP control weights, so the page can show a score
docs/                     screenshots of the page
data/                     MaleCNS feather files (gitignored, ~1.1 GB)
```

`src/` does no I/O, so the browser can import it directly. Node-only filesystem
access lives in `tools/`.

---

## Bugs found along the way

Worth recording, because several were silent.

- **`shotMiss` minimized the wrong polynomial.** The squared distance to the
  rim along the ballistic arc has a linear term `2(r·v)t`. The original code
  folded it into the `t²` coefficient, so it was minimizing something that was
  not the distance to the rim. When the malformed quartic had no positive
  stationary point it silently returned the `t = 0` value — i.e. "your miss
  equals how far you are from the basket right now", which is a constant rather
  than a grading of the release. Fixing this moved the MLP from 5% to 46.7%
  scoring on its own.
- **`bodyId` is not dense.** It runs 10001 to 1,571,825,087. Allocating a dense
  lookup over the raw id space needs ~6 GB *per column*; the original builder
  OOM-killed itself on a 14 GB box.
- **`consensus_nt` is `'unclear'` for 91% of bodies.** Scoring that as
  "not excitatory" marked unknown cells as inhibitory.
- **Clipping `searchsorted` output before the range test.** Makes the test
  vacuously true, so out-of-range ids silently aliased onto the last neuron.
- **Wrong endpoint in three of the four edge masks**, which is why the sensory
  layer and the motor read-out both came back empty.
- **Subclass columns indexed by position instead of by name**, so the motor
  read-out picked the wrong 8 of 50 columns and reported "no motor signal".

---

## Citation

MaleCNS v1.0 is **CC-BY 4.0**. Please cite:

> Berg, S. et al. *A complete male fruit fly connectome.* **Cell** 189(18),
> 5504–5526 (2026). bioRxiv 2025.10.09.680999.
> Data: <https://male-cns.janelia.org/>

`brain.json` in this repo is a derived, pruned artifact of that data and is
covered by the same CC-BY 4.0 licence.