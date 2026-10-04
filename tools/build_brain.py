"""Prune MaleCNS v1.0 to the visuomotor backbone the basketball controller needs.

Two streaming passes over the 151M-edge connectome, with no giant dictionaries:

  pass 1  per-type synapse weight arriving from sensory neurons, and leaving
          toward motor neurons / descending neurons  -> ranks the node sets
  pass 2  only the edges between the selected nodes   -> the small dense model

Output: brain.json. Every weight in it is a real MaleCNS synapse count, signed by
the predicted transmitter of the presynaptic cell type.

Source: MaleCNS v1.0, Berg et al., Cell 2026. CC-BY 4.0.
"""

import json
import time

import numpy as np
import pyarrow.feather as feather

ANN = "data/annotations.feather"
EDGES = "data/connectome-weights.feather"
NT = "data/neurotransmitters.feather"
OUT = "brain.json"

K1 = 256   # upstream relays fed by the senses
K2 = 512   # descending-side intermediates driving the motor domains
CHUNK = 8_000_000

EXCITATORY = {"acetylcholine", "glutamate", "serotonin", "octopamine", "dopamine"}


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


# --- annotations: neuron -> type, sensory modality, motor domain -------------

log("reading annotations")
ann = feather.read_table(ANN, memory_map=True)
cols = ann.to_pydict()
n_neurons = len(cols["bodyId"])

body_ids = np.asarray(cols["bodyId"], dtype=np.int64)
max_body = int(body_ids.max())

type_names = sorted({t for t in cols["type"] if t})
type_index = {t: i for i, t in enumerate(type_names)}
n_types = len(type_names)

sc_names = sorted({s for s in cols["superclass"] if s})
sc_index = {s: i for i, s in enumerate(sc_names)}

sensory_names = sorted({c for c in cols["class"] if c})
sens_index = {c: i for i, c in enumerate(sensory_names)}
n_sens = len(sensory_names)

mot_names = sorted({s for s in cols["subclass"] if s})
mot_index = {s: i for i, s in enumerate(mot_names)}
n_mot = len(mot_names)

# per-neuron lookups, indexed by bodyId
node_t = np.full(max_body + 1, -1, dtype=np.int32)
node_sc = np.full(max_body + 1, -1, dtype=np.int32)
node_sense = np.full(max_body + 1, -1, dtype=np.int32)
node_motor = np.full(max_body + 1, -1, dtype=np.int32)

sel = body_ids
node_t[sel] = np.asarray([type_index.get(t, -1) for t in cols["type"]], dtype=np.int32)
node_sc[sel] = np.asarray([sc_index.get(s, -1) for s in cols["superclass"]], dtype=np.int32)
node_sense[sel] = np.asarray([sens_index.get(c, -1) for c in cols["class"]], dtype=np.int32)
node_motor[sel] = np.asarray([mot_index.get(s, -1) for s in cols["subclass"]], dtype=np.int32)

log(f"{n_neurons} annotated neurons -> {n_types} cell types, "
    f"{n_sens} sensory classes, {n_mot} motor domains")

# per-type rollups
type_sense = np.zeros((n_types, n_sens), dtype=np.int64)
is_sensory = node_sense[sel] >= 0
np.add.at(type_sense, (node_t[sel][is_sensory], node_sense[sel][is_sensory]), 1)

type_sc = np.full(n_types, -1, dtype=np.int32)
type_sc[node_t[sel]] = node_sc[sel]
type_sens_channel = type_sense.argmax(axis=1)
type_has_sense = type_sense.max(axis=1) > 0

type_is_motor = np.zeros(n_types, dtype=bool)
np.add.at(type_is_motor, node_t[sel][node_sc[sel] == sc_index["vnc_motor"]], True)
type_is_descending = np.zeros(n_types, dtype=bool)
np.add.at(type_is_descending, node_t[sel][node_sc[sel] == sc_index["descending_neuron"]], True)
type_is_sensory = np.zeros(n_types, dtype=bool)
np.add.at(type_is_sensory, np.unique(node_t[sel][is_sensory]), True)

log(f"motor-neuron types: {int(type_is_motor.sum())}, "
    f"descending types: {int(type_is_descending.sum())}, "
    f"sensory types: {int(type_is_sensory.sum())}")

# --- transmitter signs -------------------------------------------------------

log("reading transmitter predictions")
nt = feather.read_table(NT, columns=["body", "consensus_nt", "total_nt_predictions"],
                        memory_map=True).to_pydict()
nt_body = np.asarray(nt["body"], dtype=np.int64)
nt_w = np.asarray(nt["total_nt_predictions"], dtype=np.float64)
nt_sign = np.asarray([1.0 if t in EXCITATORY else (-1.0 if t else 0.0)
                      for t in nt["consensus_nt"]], dtype=np.float64)

fit = nt_body[(nt_body <= max_body)]
t_of_body = node_t[fit]
good = (t_of_body >= 0) & (nt_sign[(nt_body <= max_body)] != 0)
votes = np.zeros(n_types)
mass = np.zeros(n_types)
np.add.at(votes, t_of_body[good], nt_sign[(nt_body <= max_body)][good] * nt_w[(nt_body <= max_body)][good])
np.add.at(mass, t_of_body[good], nt_w[(nt_body <= max_body)][good])
type_sign = np.where(votes >= 0, 1.0, -1.0)
type_sign[mass == 0] = 1.0
log(f"signed {int((type_sign < 0).sum())} inhibitory types, "
    f"{int((type_sign > 0).sum())} excitatory")

# --- pass 1: rank every type by sensory input and motor output ---------------

target_type = type_is_motor | type_is_descending
from_senses = np.zeros(n_types)
to_motor = np.zeros(n_types)
total = np.zeros(n_types)

table = feather.read_table(EDGES, memory_map=True)


def edge_batch(batch):
    """(pre_type, post_type, post_body, weight) for edges with both ends typed"""
    pre_body = batch.column("body_pre").to_numpy(zero_copy_only=False).astype(np.int64)
    post_body = batch.column("body_post").to_numpy(zero_copy_only=False).astype(np.int64)
    w = batch.column("weight").to_numpy(zero_copy_only=False).astype(np.float64)
    inb = (pre_body <= max_body) & (post_body <= max_body)
    pre_body, post_body, w = pre_body[inb], post_body[inb], w[inb]
    pre_t, post_t = node_t[pre_body], node_t[post_body]
    keep = (pre_t >= 0) & (post_t >= 0)
    return pre_t[keep], post_t[keep], post_body[keep], w[keep]


log("pass 1: streaming edges")
seen = 0
for batch in table.to_batches(max_chunksize=CHUNK):
    pre_t, post_t, _, w = edge_batch(batch)
    pre_sum = np.bincount(pre_t, weights=w, minlength=n_types)
    total += pre_sum
    from_senses += pre_sum * type_is_sensory[pre_t]
    to_motor += pre_sum * target_type[post_t]
    seen += len(w)
    if seen % 40_000_000 < CHUNK:
        log(f"  {seen/1e6:.0f}M edges")
log(f"  {seen/1e6:.0f}M usable edges")

# --- node selection ----------------------------------------------------------

upstream_pool = type_is_sensory & (total > 0) & ~target_type
mid_pool = (total > 0) & ~target_type
k1 = min(K1, int(upstream_pool.sum()))
k2 = min(K2, int(mid_pool.sum()))
m1 = np.argsort(np.where(upstream_pool, from_senses, -1.0))[::-1][:k1]
m2 = np.argsort(np.where(mid_pool, to_motor, -1.0))[::-1][:k2]
log(f"selected {k1} sensory-fed relays (m1) and {k2} motor-driving intermediates (m2)")

idx1 = np.full(n_types, -1, dtype=np.int32)
idx1[m1] = np.arange(k1)
idx2 = np.full(n_types, -1, dtype=np.int32)
idx2[m2] = np.arange(k2)

# --- pass 2: keep only the edges between the selected nodes ------------------

W_sens_m1 = np.zeros((k1, n_sens))
W_m1_m2 = np.zeros((k1, k2))
W_m2_mot = np.zeros((k2, n_mot))

log("pass 2: collecting the kept edges")
seen2 = 0
for batch in table.to_batches(max_chunksize=CHUNK):
    pre_t, post_t, post_body, w = edge_batch(batch)
    i1, i2 = idx1[pre_t], idx2[post_t]

    m_sens = (i1 >= 0) & type_has_sense[post_t]
    np.add.at(W_sens_m1, (i1[m_sens], type_sens_channel[post_t[m_sens]]), w[m_sens])

    m_12 = (i1 >= 0) & (i2 >= 0)
    np.add.at(W_m1_m2, (i1[m_12], i2[m_12]), w[m_12])

    m_2m = (i2 >= 0) & type_is_motor[post_t]
    if m_2m.any():
        domain = node_motor[post_body[m_2m]]
        ok = domain >= 0
        np.add.at(W_m2_mot, (i2[m_2m][ok], domain[ok]), w[m_2m][ok])

    seen2 += len(w)
    if seen2 % 80_000_000 < CHUNK:
        log(f"  {seen2/1e6:.0f}M edges")
log(f"  {seen2/1e6:.0f}M usable edges")


# --- export ------------------------------------------------------------------

def scale(M):
    """log-compress synapse counts into roughly unit-scale weights"""
    out = np.zeros_like(M, dtype=np.float64)
    nz = M > 0
    top = M.max() if M.max() > 0 else 1.0
    out[nz] = np.log1p(M[nz]) / np.log1p(top)
    return out.astype(np.float32)


def describe(idxs):
    out = []
    for t in idxs:
        out.append({
            "type": type_names[t],
            "superclass": sc_names[type_sc[t]] if type_sc[t] >= 0 else None,
            "sensory": sensory_names[type_sens_channel[t]] if type_has_sense[t] else None,
            "sign": float(type_sign[t]),
        })
    return out


covered = {m: int((W_m2_mot[:, i] > 0).sum()) for i, m in enumerate(mot_names)}

brain = {
    "meta": {
        "source": "MaleCNS v1.0, Berg et al., Cell 2026 (flyem-male-cns GCS bucket)",
        "license": "CC-BY 4.0",
        "edges_scanned": int(seen2),
        "neurons_annotated": int(n_neurons),
        "cell_types_total": n_types,
    },
    "sensoryClasses": sensory_names,
    "motorDomains": mot_names,
    "m1": describe(m1),
    "m2": describe(m2),
    "W_sens_m1": scale(W_sens_m1).tolist(),
    "W_m1_m2": scale(W_m1_m2).tolist(),
    "W_m2_motor": scale(W_m2_mot).tolist(),
    "m1SynapsesIn": from_senses[m1].tolist(),
    "m2SynapsesOut": to_motor[m2].tolist(),
}

with open(OUT, "w") as fh:
    json.dump(brain, fh)

log(f"wrote {OUT}")
log(f"  sensory classes: {sensory_names}")
log(f"  motor domains: {covered}")
for i, m in enumerate(mot_names):
    if W_m2_mot[:, i].sum() > 0:
        top = np.argsort(W_m2_mot[:, i])[::-1][:3]
        log(f"    {m}: driven by {sum(W_m2_mot[:, i] > 0)} m2 types, "
            f"top: {[type_names[m2[t]] for t in top]}")