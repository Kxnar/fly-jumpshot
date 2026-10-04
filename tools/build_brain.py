"""Prune MaleCNS v1.0 to the visuomotor backbone the basketball controller needs.

Two streaming passes over the 151M-edge connectome, with no giant dictionaries
and a bounded memory footprint.

  pass 1  per-type synapse weight arriving from sensory neurons, leaving
          toward motor neurons, and -- per annotated class -- which sensory
          modality drives it                -> ranks the node sets
  pass 2  only the edges between the selected nodes   -> the small dense model

Output: brain.json. Every weight in it is a real MaleCNS synapse count, scaled
log-compressedly, with per-node signs from the predicted transmitter of that
cell type.

Source: MaleCNS v1.0, Berg et al., Cell 189(18):5504-5526, 2026. CC-BY 4.0.

Note on ids: bodyId is NOT dense (it runs 10001..1571825087), so every lookup
goes through a sorted-array searchsorted into a dense neuron index. Allocating
a dense array over the raw id space needs ~6 GB *per column* and OOMs.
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
CHUNK = 4_000_000

EXCITATORY = {"acetylcholine", "glutamate", "serotonin", "octopamine", "dopamine"}

# `class` mixes true sensory modalities with plain neuropil labels (CX, MBON,
# ALIN, ...). Only the modalities are inputs; the neuropil labels are kept as
# graph nodes, and pass 1 works out which modality drives each of them.
MODALITIES = {
    "visual", "olfactory", "chemosensory", "gustatory", "thermosensory",
    "hygrosensory", "auditory", "mechanosensory", "mechanosensory_tactile",
    "mechanosensory_proprioceptive", "mechanosensory_tbc", "unknown_sensory",
}

# Motor domains we actually care about, in the order the sim consumes them.
MOTOR_DOMAINS = ["wm", "fl", "hl", "ml", "ad", "nm", "hm", "xm"]

DOWNSTREAM_SC = {
    "descending_neuron", "efferent_descending", "vnc_efferent",
    "cb_efferent", "efferent_ascending",
}


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


# --- annotations: neuron -> type, sensory modality, motor domain -------------

log("reading annotations")
ann = feather.read_table(
    ANN,
    columns=["bodyId", "type", "superclass", "class", "subclass"],
    memory_map=True,
).to_pydict()

body_ids = np.asarray(ann["bodyId"], dtype=np.int64)
n_neurons = len(body_ids)

# dense neuron index: sort once, then searchsorted for every edge endpoint
order = np.argsort(body_ids, kind="stable")
sorted_ids = body_ids[order]

# A handful of bodies have a null annotation. Give each column a sentinel value
# so every lookup index is in range -- a -1 here would silently alias onto the
# last row of every downstream per-type array.
def fill(col, sentinel):
    return [sentinel if not v else v for v in ann[col]]


type_of = fill("type", "untyped")
sc_of = fill("superclass", "unclassified_superclass")
class_of = fill("class", "unclassified_class")
sub_of = fill("subclass", "unclassified_subclass")

type_names = sorted(set(type_of))
type_index = {t: i for i, t in enumerate(type_names)}
n_types = len(type_names)

sc_names = sorted(set(sc_of))
sc_index = {s: i for i, s in enumerate(sc_names)}

class_names = sorted(set(class_of))
class_index = {c: i for i, c in enumerate(class_names)}
n_classes = len(class_names)

mot_names = sorted(set(sub_of))
mot_index = {s: i for i, s in enumerate(mot_names)}
n_mot = len(mot_names)

log(f"{n_neurons} annotated neurons -> {n_types} cell types, "
    f"{n_classes} classes, {n_mot} subclasses")

# per-neuron lookups, indexed by dense neuron id
node_t = np.asarray([type_index[t] for t in type_of], dtype=np.int32)
node_sc = np.asarray([sc_index[s] for s in sc_of], dtype=np.int32)
node_cls = np.asarray([class_index[c] for c in class_of], dtype=np.int32)
node_mot = np.asarray([mot_index[s] for s in sub_of], dtype=np.int32)

# sensory-modality channel per neuron (-1 = not a modality-classed neuron)
chan_names = sorted(MODALITIES & set(class_names))
chan_index = {c: i for i, c in enumerate(chan_names)}
n_chan = len(chan_names)
node_chan = np.asarray([chan_index.get(c, -1) for c in class_of], dtype=np.int32)
has_chan = node_chan >= 0

# per-type rollups
type_is_motor = np.zeros(n_types, dtype=bool)
np.add.at(type_is_motor, node_t[node_sc == sc_index["vnc_motor"]], True)
type_is_down = np.zeros(n_types, dtype=bool)
np.add.at(type_is_down, node_t[np.isin(node_sc, [sc_index[s] for s in DOWNSTREAM_SC])], True)
type_is_prem = np.zeros(n_types, dtype=bool)
np.add.at(type_is_prem, node_t[node_sc == sc_index["vnc_intrinsic"]], True)
type_has_chan = np.zeros(n_types, dtype=bool)
np.add.at(type_has_chan, np.unique(node_t[has_chan]), True)

type_sc = np.full(n_types, -1, dtype=np.int32)
type_sc[node_t] = node_sc



def top_superclasses(idxs, n=5):
    comp = {}
    for t in idxs:
        s = sc_names[type_sc[t]] if type_sc[t] >= 0 else "?"
        comp[s] = comp.get(s, 0) + 1
    return ", ".join(f"{k} {v}" for k, v in sorted(comp.items(), key=lambda kv: -kv[1])[:n])



log(f"channel modalities: {chan_names}")
log(f"motor-neuron types: {int(type_is_motor.sum())}, "
    f"descending/efferent types: {int(type_is_down.sum())}, "
    f"modality-fed types: {int(type_has_chan.sum())}")

# --- transmitter signs -------------------------------------------------------

log("reading transmitter predictions")
nt = feather.read_table(
    NT, columns=["body", "consensus_nt", "total_nt_predictions"], memory_map=True
)
nt_body = np.asarray(nt.column("body").to_numpy(zero_copy_only=False), dtype=np.int64)
nt_w = np.asarray(nt.column("total_nt_predictions").to_numpy(zero_copy_only=False),
                  dtype=np.float64)
nt_label = nt.column("consensus_nt").to_pylist()
nt_is_exc = np.asarray([(t in EXCITATORY) for t in nt_label], dtype=bool)
# 'unclear' (91% of bodies) is *unknown*, not inhibitory. Only bodies with a
# real consensus transmitter and non-zero prediction mass get a vote.
nt_known = np.asarray([(t is not None and t != "unclear") for t in nt_label], dtype=bool)

votes = np.zeros(n_types)
mass = np.zeros(n_types)
B = 1 << 21                       # chunked so the searchsorted stays cache-hot
for lo in range(0, len(nt_body), B):
    hi = min(lo + B, len(nt_body))
    eb, ew = nt_body[lo:hi], nt_w[lo:hi]
    # Do NOT clip before the range test: clipping makes `pos < n` vacuously
    # true and silently aliases out-of-range ids onto the last neuron.
    pos = np.searchsorted(sorted_ids, eb)
    safe = np.minimum(pos, n_neurons - 1)
    ok = (pos < n_neurons) & (sorted_ids[safe] == eb) & nt_known[lo:hi] & (ew > 0)
    t0 = node_t[order[pos[ok]]]
    typed = t0 >= 0                      # some bodies have a null `type`
    tt = t0[typed]
    ew_ok = ew[ok][typed]
    sgn_ok = np.where(nt_is_exc[lo:hi][ok], 1.0, -1.0)[typed]
    votes += np.bincount(tt, weights=sgn_ok * ew_ok, minlength=n_types)
    mass += np.bincount(tt, weights=ew_ok, minlength=n_types)

type_sign = np.where(mass > 0, np.where(votes >= 0, 1.0, -1.0), 1.0)
log(f"signed {int(((type_sign < 0) & (mass > 0)).sum())} inhibitory types, "
    f"{int(((type_sign > 0) & (mass > 0)).sum())} excitatory, "
    f"{int((mass == 0).sum())} unknown (default excitatory)")

# --- edge iteration ----------------------------------------------------------

table = feather.read_table(EDGES, memory_map=True)


def edge_batch(batch):
    """(pre_type, post_type, pre_chan, post_class, post_domain, weight)

    Endpoints are mapped through the sorted bodyId table into dense neuron
    indices; edges with an unannotated endpoint are dropped.
    """
    pre_body = batch.column("body_pre").to_numpy(zero_copy_only=False)
    post_body = batch.column("body_post").to_numpy(zero_copy_only=False)
    w = batch.column("weight").to_numpy(zero_copy_only=False).astype(np.float64)

    pp = np.searchsorted(sorted_ids, pre_body)
    qp = np.searchsorted(sorted_ids, post_body)
    spp = np.minimum(pp, n_neurons - 1)
    sqp = np.minimum(qp, n_neurons - 1)
    ok = (pp < n_neurons) & (qp < n_neurons)
    ok &= (sorted_ids[spp] == pre_body) & (sorted_ids[sqp] == post_body)

    pre_d = order[pp[ok]]
    post_d = order[qp[ok]]
    return (node_t[pre_d], node_t[post_d], node_chan[pre_d],
            node_cls[post_d], node_mot[post_d], w[ok])


# --- pass 1: rank every type by sensory input and motor output ---------------

log("pass 1: streaming edges")
sensory_in = np.zeros(n_types)
motor_out = np.zeros(n_types)
out_total = np.zeros(n_types)
in_total = np.zeros(n_types)
class_inflow = np.zeros((n_classes, n_chan), dtype=np.float64)

seen = 0
last_log = 0
for batch in table.to_batches(max_chunksize=CHUNK):
    pre_t, post_t, pre_ch, post_cl, _, w = edge_batch(batch)
    sensory_in += np.bincount(post_t[pre_ch >= 0], weights=w[pre_ch >= 0], minlength=n_types)
    motor_out += np.bincount(pre_t[type_is_motor[post_t]], weights=w[type_is_motor[post_t]],
                             minlength=n_types)
    out_total += np.bincount(pre_t, weights=w, minlength=n_types)
    in_total += np.bincount(post_t, weights=w, minlength=n_types)
    key = post_cl[pre_ch >= 0] * n_chan + pre_ch[pre_ch >= 0]
    class_inflow += np.bincount(key, weights=w[pre_ch >= 0],
                                minlength=n_classes * n_chan).reshape(n_classes, n_chan)
    seen += len(w)
    if seen - last_log >= 40_000_000:
        last_log = seen
        log(f"  {seen / 1e6:.0f}M edges")
log(f"  {seen / 1e6:.0f}M usable edges of {table.num_rows / 1e6:.0f}M")

# which sensory modality drives each annotated class (argmax of inflow)
class_to_chan = class_inflow.argmax(axis=1).astype(np.int32)
class_chan_mass = class_inflow.max(axis=1)

# --- node selection ----------------------------------------------------------

# m1: INTERneurons receiving sensory input -- the first-order modality cells
# themselves are excluded, otherwise the "senses -> m1" layer would be a
# cell talking to itself. Ranked by incoming synapse weight from sensory types.
m1_pool = (~type_has_chan) & (in_total > 0) & ~type_is_motor & ~type_is_down & ~type_is_prem
# m2: DESCENDING neurons, ranked by how strongly they drive motor neurons. The
# pool deliberately excludes vnc_intrinsic even though vnc_intrinsic ->
# vnc_motor is 155k edges vs 17.6k from descending_neuron: the brain projects
# into the VNC through descending neurons, not straight onto segmental premotor
# cells, so putting intrinsics in m2 leaves 190/256 m1 nodes with no path out.
m2_pool = (out_total > 0) & type_is_down
if int(m2_pool.sum()) < K2:                      # fall back to anything that drives motors
    m2_pool = (out_total > 0) & (motor_out > 0)
k1 = min(K1, int(m1_pool.sum()))
k2 = min(K2, int(m2_pool.sum()))
m1 = np.argsort(np.where(m1_pool, sensory_in, -1.0))[::-1][:k1]
m2 = np.argsort(np.where(m2_pool, motor_out, -1.0))[::-1][:k2]

log(f"selected {k1} sensory-fed relays (m1) and {k2} motor-driving intermediates (m2)")
log(f"  m1 superclasses: {top_superclasses(m1)}")
log(f"  motor_out on selected m2: sum={motor_out[m2].sum():,.0f} "
    f"max={motor_out[m2].max():,.0f} nonzero={(motor_out[m2] > 0).sum()}")
log(f"  dom_names={[d for d in MOTOR_DOMAINS if d in mot_index]} n_mot={n_mot}")
log(f"  m2 superclasses: {top_superclasses(m2)}")

idx1 = np.full(n_types, -1, dtype=np.int32)
idx1[m1] = np.arange(k1)
idx2 = np.full(n_types, -1, dtype=np.int32)
idx2[m2] = np.arange(k2)

# --- pass 2: keep only the edges between the selected nodes ------------------

log("pass 2: collecting the kept edges")
W_sens_m1 = np.zeros(k1 * n_chan, dtype=np.float64)
W_m1_m2 = np.zeros(k1 * k2, dtype=np.float64)
W_m2_mot = np.zeros(k2 * n_mot, dtype=np.float64)

dom_idx = [mot_index[d] for d in MOTOR_DOMAINS if d in mot_index]
dom_names = [MOTOR_DOMAINS[i] for i, d in enumerate(MOTOR_DOMAINS) if d in mot_index]

seen2 = 0
last_log = 0
n_2m = 0
n_motor_post = 0
for batch in table.to_batches(max_chunksize=CHUNK):
    pre_t, post_t, pre_ch, post_cl, post_mot, w = edge_batch(batch)
    i1, i2, i2pre, i1post = idx1[pre_t], idx2[post_t], idx2[pre_t], idx1[post_t]

    # senses -> m1: m1 is the POSTSYNAPTIC type, and the channel is the
    # modality of the sensory cell doing the sending.
    m_s = (i1post >= 0) & (pre_ch >= 0)
    key = i1post[m_s] * n_chan + pre_ch[m_s]
    W_sens_m1 += np.bincount(key, weights=w[m_s], minlength=k1 * n_chan)

    # m1 -> m2
    m_12 = (i1 >= 0) & (i2 >= 0)
    W_m1_m2 += np.bincount(i1[m_12] * k2 + i2[m_12], weights=w[m_12], minlength=k1 * k2)

    # m2 -> motor domains. m2 is the PRESYNAPTIC type here; using the
    # postsynaptic index instead yields an all-zero read-out.
    m_2m = (i2pre >= 0) & type_is_motor[post_t]
    n_motor_post += int(type_is_motor[post_t].sum())
    n_2m += int(m_2m.sum())
    if m_2m.any():
        key = i2pre[m_2m] * n_mot + post_mot[m_2m]
        W_m2_mot += np.bincount(key, weights=w[m_2m], minlength=k2 * n_mot)

    seen2 += len(w)
    if seen2 - last_log >= 40_000_000:
        last_log = seen2
        log(f"  {seen2 / 1e6:.0f}M edges")
log(f"  {seen2 / 1e6:.0f}M usable edges")
log(f"  edges with a motor target: {n_motor_post:,}; from a selected m2: {n_2m:,}")
log(f"  W_m2_mot total weight: {W_m2_mot.sum():,.0f}")

W_sens_m1 = W_sens_m1.reshape(k1, n_chan)
W_m1_m2 = W_m1_m2.reshape(k1, k2)
W_m2_mot = W_m2_mot.reshape(k2, n_mot)
log(f"  W_m1_m2 nonzero={(W_m1_m2 > 0).sum():,} of {k1 * k2:,}; "
    f"m1 rows with output={(W_m1_m2 > 0).any(axis=1).sum()}/{k1}; "
    f"m2 nodes with input={(W_m1_m2 > 0).any(axis=0).sum()}/{k2}")
log(f"  W_sens_m1 nonzero={(W_sens_m1 > 0).sum():,}; "
    f"m1 nodes with sensory input={(W_sens_m1 > 0).any(axis=1).sum()}/{k1}")

# --- export ------------------------------------------------------------------

# Collapse the ~50 subclass columns down to the motor domains that exist and
# carry signal, so the read-out is the five actuators the sim exposes. The
# columns are indexed by the full subclass vocabulary, so these must be
# mot_index lookups, not positions in MOTOR_DOMAINS.
dom_cols = [mot_index[d] for d in dom_names]
W_dom = W_m2_mot[:, dom_cols]
log(f"  motor domain synapse weight: "
    f"{[(d, int(W_dom[:, i].sum())) for i, d in enumerate(dom_names)]}")
kept_domains = dom_names
log(f"motor domains with signal: {kept_domains}")


def scale(M):
    """log-compress synapse counts into roughly unit-scale weights"""
    out = np.zeros_like(M, dtype=np.float64)
    nz = M > 0
    top = M.max() if M.max() > 0 else 1.0
    out[nz] = np.log1p(M[nz]) / np.log1p(top)
    return out.astype(np.float32)


def describe(idxs, score):
    out = []
    for t in idxs:
        out.append({
            "type": type_names[t],
            "superclass": sc_names[type_sc[t]] if type_sc[t] >= 0 else None,
            "sign": float(type_sign[t]),
            "w": float(score[t]),
        })
    return out


S_sens_m1 = scale(W_sens_m1)
S_m1_m2 = scale(W_m1_m2)
S_dom = scale(W_dom)

brain = {
    "meta": {
        "source": "MaleCNS v1.0, Berg et al., Cell 189(18):5504-5526, 2026",
        "url": "https://male-cns.janelia.org/",
        "license": "CC-BY 4.0",
        "edges_scanned": int(seen2),
        "edges_total": int(table.num_rows),
        "neurons_annotated": int(n_neurons),
        "cell_types_total": n_types,
        "k1": k1,
        "k2": k2,
    },
    "channels": chan_names,
    "classToChannel": {class_names[i]: chan_names[c] for i, c in enumerate(class_to_chan)
                       if class_chan_mass[i] > 0},
    "motorDomains": kept_domains,
    "m1": describe(m1, sensory_in),
    "m2": describe(m2, motor_out),
    "W_sens_m1": {"shape": [k1, n_chan], "data": S_sens_m1.ravel().tolist()},
    "W_m1_m2": {"shape": [k1, k2], "data": S_m1_m2.ravel().tolist()},
    "W_m2_motor": {"shape": [k2, len(kept_domains)], "data": S_dom.ravel().tolist()},
    "rawSynapses": {
        "sens_m1": float(W_sens_m1.sum()),
        "m1_m2": float(W_m1_m2.sum()),
        "m2_motor": float(W_dom[:, [dom_names.index(d) for d in kept_domains]].sum()),
    },
}

with open(OUT, "w") as fh:
    json.dump(brain, fh)

log(f"wrote {OUT}")
log(f"  channels: {chan_names}")
log(f"  class -> channel: {json.dumps(brain['classToChannel'])}")
log(f"  m1 nonzero {(S_sens_m1 > 0).sum()} inputs, m1->m2 {(S_m1_m2 > 0).sum()} edges, "
    f"m2->motor {(S_dom > 0).sum()} edges")
for i, d in enumerate(kept_domains):
    top = np.argsort(S_dom[:, i])[::-1][:3]
    log(f"    {d}: driven by {int((S_dom[:, i] > 0).sum())} m2 types, "
        f"top: {[type_names[m2[t]] for t in top]}")
log(f"  top m1: {[type_names[t] for t in m1[:5]]}")
log(f"  top m2: {[type_names[t] for t in m2[:5]]}")