"""Prune MaleCNS v1.0 to the visuomotor backbone the basketball controller needs.

Single-pass streaming extraction over the 151.8M-edge connectome (with optional
second pass only if --k2 exceeds the 514 descending/efferent types), bounded in
memory and CPU threads so it runs cleanly on a 16 GB laptop:

  1. Exclude untyped bodies (default --exclude-untyped) so the 47,071 bodies
     with null `type` are never pooled into a synthetic mega-node.
  2. Propagate visual photoreceptor input through optic-lobe intrinsic neurons
     (`ol_intrinsic`, default 3-hop via --two-hop-visual / --visual-hops 3)
     using normalized visual-input fractions so `visual_projection` neurons
     (LC*, LPLC*, LLPC*, LT*, LoVP*, VS, HS) receive accurate visual drive in
     effective synapse units without double counting.
  3. Select m2 (descending / efferent types driving motor domains) and m1
     (sensory-to-descending relays excluding `ol_intrinsic` when optic-lobe
     propagation is active) via flow-balanced visuomotor path strength
     sqrt(sensory_in * to_m2), ensuring every sensory modality—especially
     segregated visual projection pathways—has strong, distinct paths into m2
     and into all motor domains (wm, fl, hl, ml, ...).
  4. Optional --premotor-coupling adds effective 2-hop premotor pathways
     (descending -> vnc_intrinsic -> vnc_motor) above --premotor-min-syn; by
     default W_m2_motor contains strictly direct monosynaptic m2 -> vnc_motor
     weights to preserve crisp biological muscle-domain specificity.

Output: brain.json (100% schema-compatible with src/brain.js). Every weight is
real MaleCNS synapse data, log-compressed, with per-node signs from consensus
neurotransmitter predictions.

Source: MaleCNS v1.0, Berg et al., Cell 189(18):5504-5526, 2026. CC-BY 4.0.
https://male-cns.janelia.org/

Note on ids: bodyId is NOT dense (it runs 10001..1571825087), so every lookup
goes through a sorted-array searchsorted into a dense neuron index.
"""

import argparse
import collections
import gc
import json
import os
import time

import numpy as np
import pyarrow as pa
import pyarrow.feather as feather

BUILDER_VERSION = "2.0"

EXCITATORY = {"acetylcholine", "glutamate", "serotonin", "octopamine", "dopamine"}

# `class` mixes true sensory modalities with plain neuropil labels (CX, MBON,
# ALIN, ...). Only the modalities are inputs; the neuropil labels are kept as
# graph nodes, and classToChannel records which modality drives each class.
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

SIDE_KEYS = ("L", "R", "M")


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def parse_args():
    p = argparse.ArgumentParser(
        description="Build the pruned MaleCNS v1.0 visuomotor backbone (brain.json)."
    )
    p.add_argument("--data-dir", default="data",
                   help="Directory containing annotations.feather, neurotransmitters.feather, "
                        "and connectome-weights.feather (default: data)")
    p.add_argument("--out", default="brain.json",
                   help="Output JSON path (default: brain.json)")
    p.add_argument("--k1", type=int, default=256,
                   help="Number of upstream sensory-to-descending relay types m1 (default: 256)")
    p.add_argument("--k2", type=int, default=512,
                   help="Number of descending/efferent motor-driving types m2 (default: 512)")
    p.add_argument("--exclude-untyped", action=argparse.BooleanOptionalAction, default=True,
                   help="Drop bodies with null/empty `type` instead of pooling them into a "
                        "synthetic 'untyped' mega-node (default: True)")
    p.add_argument("--two-hop-visual", action=argparse.BooleanOptionalAction, default=True,
                   help="Propagate visual photoreceptor signal through optic-lobe intrinsic "
                        "neurons (ol_intrinsic) onto visual_projection and downstream "
                        "interneurons (default: True)")
    p.add_argument("--visual-hops", type=int, default=3, choices=[1, 2, 3],
                   help="Max visual hops from photoreceptors when --two-hop-visual is active: "
                        "2 = vis->ol_int->m1, 3 = vis->ol_int->ol_int->m1 (default: 3). "
                        "Forced to 1 when --no-two-hop-visual is passed.")
    p.add_argument("--premotor-coupling", action=argparse.BooleanOptionalAction, default=False,
                   help="Add effective 2-hop premotor coupling (m2 -> vnc_intrinsic -> vnc_motor) "
                        "to W_m2_motor in addition to direct monosynaptic m2 -> vnc_motor edges "
                        "(default: False; pure direct synapses)")
    p.add_argument("--premotor-min-syn", type=float, default=5.0,
                   help="Minimum effective 2-hop premotor synapse weight to retain when "
                        "--premotor-coupling is enabled (default: 5.0)")
    p.add_argument("--chunk", type=int, default=2_000_000,
                   help="Rows per streaming chunk over connectome-weights.feather (default: 2000000)")
    p.add_argument("--threads", type=int, default=2,
                   help="PyArrow CPU/IO thread cap for bounded laptop resource usage (default: 2)")
    return p.parse_args()


def scale(M):
    """Log-compress synapse counts into [0, 1] unit-scale float32 weights."""
    out = np.zeros_like(M, dtype=np.float64)
    nz = M > 0
    top = float(M.max()) if M.size and M.max() > 0 else 1.0
    out[nz] = np.log1p(M[nz]) / np.log1p(top)
    return out.astype(np.float32)


def top_superclasses(idxs, type_sc, sc_names, n=6):
    comp = {}
    for t in idxs:
        s = sc_names[type_sc[t]] if type_sc[t] >= 0 else "?"
        comp[s] = comp.get(s, 0) + 1
    return ", ".join(f"{k} {v}" for k, v in sorted(comp.items(), key=lambda kv: -kv[1])[:n])


def select_m1_balanced(sens_eff, elig_mask, to_m2, k1):
    """Select k1 visuomotor relays balancing all sensory modalities without hand-tuned weights.

    Each candidate type t in `elig_mask` is scored for modality c by its
    visuomotor path strength sqrt(sens_eff[t, c] * to_m2[t]). Greedy
    min-coverage selection tracks each modality's cumulative log-normalized
    representation across all selected neurons and picks next from whichever
    modality has the lowest coverage relative to sqrt(total_modality_flow).

    Because multimodal mechanosensory/gustatory interneurons advance several
    overlapping modalities at once, anatomically segregated pathways such as
    visual_projection (LC*, LPLC*, VS, LT*, LoVP*) automatically receive strong
    representation alongside multimodal central-brain and ascending relays.
    """
    n_ch = sens_eff.shape[1]
    if not elig_mask.any():
        return np.array([], dtype=np.int32)

    col_max = np.maximum(sens_eff[elig_mask].max(axis=0), 1.0)
    S_norm = np.log1p(sens_eff) / np.log1p(col_max[None, :])

    queues = []
    mod_flow = np.zeros(n_ch, dtype=np.float64)
    for c in range(n_ch):
        sc_c = np.where(elig_mask & (sens_eff[:, c] > 0),
                        np.sqrt(sens_eff[:, c] * to_m2), -1.0)
        # Deterministic descending order (ties broken by ascending type index)
        cand = np.where(sc_c > 0)[0]
        order_c = cand[np.lexsort((cand, -sc_c[cand]))]
        queues.append(order_c.tolist())
        mod_flow[c] = float(np.sqrt(sens_eff[elig_mask, c] * to_m2[elig_mask]).sum())

    target = np.sqrt(np.maximum(mod_flow, 1e-12))
    target /= max(float(target.mean()), 1e-12)

    ptrs = [0] * n_ch
    cov = np.zeros(n_ch, dtype=np.float64)
    chosen = []
    chosen_set = set()

    while len(chosen) < k1:
        avail = []
        for c in range(n_ch):
            q = queues[c]
            while ptrs[c] < len(q) and q[ptrs[c]] in chosen_set:
                ptrs[c] += 1
            if ptrs[c] < len(q):
                avail.append(c)
        if not avail:
            break
        c_best = min(avail, key=lambda c: (cov[c] / target[c], -mod_flow[c], c))
        t = queues[c_best][ptrs[c_best]]
        ptrs[c_best] += 1
        chosen.append(t)
        chosen_set.add(t)
        cov += S_norm[t]

    # If fewer than k1 had sensory input + m2 output, fill remaining deterministically
    if len(chosen) < k1:
        fallback = np.where(elig_mask)[0]
        score_fb = np.sqrt(np.maximum(sens_eff[fallback].sum(axis=1), 0.0) * to_m2[fallback])
        for t in fallback[np.lexsort((fallback, -score_fb))]:
            if len(chosen) >= k1:
                break
            ti = int(t)
            if ti not in chosen_set:
                chosen.append(ti)
                chosen_set.add(ti)

    m1 = np.array(chosen, dtype=np.int32)
    # Sort selected m1 by descending overall visuomotor path strength for readability
    path_score = np.sqrt(sens_eff[m1].sum(axis=1) * to_m2[m1])
    m1 = m1[np.lexsort((m1, -path_score))]
    return m1


def main():
    args = parse_args()
    pa.set_cpu_count(args.threads)
    pa.set_io_thread_count(args.threads)

    ann_path = os.path.join(args.data_dir, "annotations.feather")
    nt_path = os.path.join(args.data_dir, "neurotransmitters.feather")
    edges_path = os.path.join(args.data_dir, "connectome-weights.feather")

    visual_hops = args.visual_hops if args.two_hop_visual else 1
    t_start = time.time()

    # --- annotations: neuron -> type, sensory modality, motor domain, side ---

    log(f"reading annotations from {ann_path}")
    ann = feather.read_table(
        ann_path,
        columns=["bodyId", "type", "superclass", "class", "subclass", "somaSide"],
        memory_map=True,
    ).to_pydict()

    body_ids = np.asarray(ann["bodyId"], dtype=np.int64)
    n_neurons = len(body_ids)

    # Dense neuron index: sort once, then searchsorted for every edge endpoint
    order = np.argsort(body_ids, kind="stable")
    sorted_ids = body_ids[order]

    raw_types = ann["type"]
    n_untyped_bodies = sum(1 for v in raw_types if not v)

    if args.exclude_untyped:
        type_names = sorted(set(v for v in raw_types if v))
        type_index = {t: i for i, t in enumerate(type_names)}
        node_t = np.asarray([type_index[v] if v else -1 for v in raw_types], dtype=np.int32)
    else:
        filled_types = ["untyped" if not v else v for v in raw_types]
        type_names = sorted(set(filled_types))
        type_index = {t: i for i, t in enumerate(type_names)}
        node_t = np.asarray([type_index[v] for v in filled_types], dtype=np.int32)
        del filled_types
    n_types = len(type_names)

    sc_of = ["unclassified_superclass" if not v else v for v in ann["superclass"]]
    class_of = ["unclassified_class" if not v else v for v in ann["class"]]
    sub_of = ["unclassified_subclass" if not v else v for v in ann["subclass"]]
    side_of = ann["somaSide"]

    sc_names = sorted(set(sc_of))
    sc_index = {s: i for i, s in enumerate(sc_names)}

    class_names = sorted(set(class_of))
    class_index = {c: i for i, c in enumerate(class_names)}
    n_classes = len(class_names)

    mot_names = sorted(set(sub_of))
    mot_index = {s: i for i, s in enumerate(mot_names)}
    n_mot = len(mot_names)

    node_sc = np.asarray([sc_index[s] for s in sc_of], dtype=np.int32)
    node_cls = np.asarray([class_index[c] for c in class_of], dtype=np.int32)
    node_mot = np.asarray([mot_index[s] for s in sub_of], dtype=np.int32)

    side_map = {"L": 0, "R": 1, "M": 2}
    node_side = np.asarray([side_map.get(s, 3) for s in side_of], dtype=np.int8)

    # Sensory-modality channel per neuron (-1 = not a modality-classed neuron)
    chan_names = sorted(MODALITIES & set(class_names))
    chan_index = {c: i for i, c in enumerate(chan_names)}
    n_chan = len(chan_names)
    node_chan = np.asarray([chan_index.get(c, -1) for c in class_of], dtype=np.int32)

    # Majority-vote superclass and per-hemisphere body counts per type
    sc_votes = [collections.Counter() for _ in range(n_types)]
    type_side_counts = np.zeros((n_types, 3), dtype=np.int32)  # L, R, M
    for t, s, sd in zip(node_t, node_sc, node_side):
        if t >= 0:
            sc_votes[t][s] += 1
            if sd < 3:
                type_side_counts[t, sd] += 1
    type_sc = np.asarray(
        [c.most_common(1)[0][0] if c else -1 for c in sc_votes], dtype=np.int32
    )
    del sc_votes, ann, raw_types, sc_of, class_of, sub_of, side_of
    gc.collect()

    # Per-neuron & per-type role masks (only typed bodies when exclude_untyped)
    valid_n = node_t >= 0
    is_mot_n = (node_sc == sc_index["vnc_motor"]) & valid_n
    is_down_n = np.isin(node_sc, [sc_index[s] for s in DOWNSTREAM_SC if s in sc_index]) & valid_n
    is_dn_n = (node_sc == sc_index["descending_neuron"]) & valid_n
    is_vi_n = (node_sc == sc_index["vnc_intrinsic"]) & valid_n
    is_ol_n = (node_sc == sc_index["ol_intrinsic"]) & valid_n
    is_vp_n = (node_sc == sc_index["visual_projection"]) & valid_n

    type_is_motor = np.zeros(n_types, dtype=bool)
    type_is_motor[np.unique(node_t[is_mot_n])] = True
    type_is_down = np.zeros(n_types, dtype=bool)
    type_is_down[np.unique(node_t[is_down_n])] = True
    type_is_prem = np.zeros(n_types, dtype=bool)
    type_is_prem[np.unique(node_t[is_vi_n])] = True
    type_has_chan = np.zeros(n_types, dtype=bool)
    type_has_chan[np.unique(node_t[(node_chan >= 0) & valid_n])] = True

    ol_types = np.unique(node_t[is_ol_n])
    down_types = np.unique(node_t[is_down_n])
    vi_types = np.unique(node_t[is_vi_n])

    ol_idx = np.full(n_types, -1, dtype=np.int32)
    ol_idx[ol_types] = np.arange(len(ol_types), dtype=np.int32)
    down_idx = np.full(n_types, -1, dtype=np.int32)
    down_idx[down_types] = np.arange(len(down_types), dtype=np.int32)
    vi_idx = np.full(n_types, -1, dtype=np.int32)
    vi_idx[vi_types] = np.arange(len(vi_types), dtype=np.int32)

    dom_names = [d for d in MOTOR_DOMAINS if d in mot_index]
    dom_map = np.full(n_mot, -1, dtype=np.int32)
    for di, dname in enumerate(dom_names):
        dom_map[mot_index[dname]] = di
    n_dom = len(dom_names)
    node_dom = dom_map[node_mot]

    log(f"{n_neurons:,} annotated bodies ({n_untyped_bodies:,} untyped; "
        f"exclude_untyped={args.exclude_untyped}) -> {n_types:,} cell types, "
        f"{n_classes} classes, {n_mot} subclasses")
    log(f"channel modalities ({n_chan}): {chan_names}")
    log(f"motor types: {int(type_is_motor.sum())}, descending/efferent types: {len(down_types)}, "
        f"ol_intrinsic types: {len(ol_types)}, vnc_intrinsic types: {len(vi_types)}, "
        f"modality-fed types: {int(type_has_chan.sum())}")

    # --- transmitter signs ---------------------------------------------------

    log(f"reading transmitter predictions from {nt_path}")
    nt = feather.read_table(
        nt_path, columns=["body", "consensus_nt", "total_nt_predictions"], memory_map=True
    )
    nt_body = np.asarray(nt.column("body").to_numpy(zero_copy_only=False), dtype=np.int64)
    nt_w = np.asarray(nt.column("total_nt_predictions").to_numpy(zero_copy_only=False),
                      dtype=np.float64)
    nt_label = nt.column("consensus_nt").to_pylist()
    nt_is_exc = np.asarray([(t in EXCITATORY) for t in nt_label], dtype=bool)
    nt_known = np.asarray([(t is not None and t != "unclear") for t in nt_label], dtype=bool)
    del nt, nt_label

    votes = np.zeros(n_types, dtype=np.float64)
    mass = np.zeros(n_types, dtype=np.float64)
    B = 1 << 21
    for lo in range(0, len(nt_body), B):
        hi = min(lo + B, len(nt_body))
        eb, ew = nt_body[lo:hi], nt_w[lo:hi]
        pos = np.searchsorted(sorted_ids, eb)
        safe = np.minimum(pos, n_neurons - 1)
        ok = (pos < n_neurons) & (sorted_ids[safe] == eb) & nt_known[lo:hi] & (ew > 0)
        t0 = node_t[order[pos[ok]]]
        typed = t0 >= 0
        tt = t0[typed]
        ew_ok = ew[ok][typed]
        sgn_ok = np.where(nt_is_exc[lo:hi][ok], 1.0, -1.0)[typed]
        votes += np.bincount(tt, weights=sgn_ok * ew_ok, minlength=n_types)
        mass += np.bincount(tt, weights=ew_ok, minlength=n_types)

    type_sign = np.where(mass > 0, np.where(votes >= 0, 1.0, -1.0), 1.0)
    log(f"signed {int(((type_sign < 0) & (mass > 0)).sum())} inhibitory types, "
        f"{int(((type_sign > 0) & (mass > 0)).sum())} excitatory, "
        f"{int((mass == 0).sum())} unknown (default excitatory)")
    del nt_body, nt_w, nt_is_exc, nt_known, votes, mass
    gc.collect()

    # --- single-pass streaming over edges ------------------------------------

    table = feather.read_table(edges_path, memory_map=True)
    n_edges_total = table.num_rows
    n_ol, n_down, n_vi = len(ol_types), len(down_types), len(vi_types)

    sens_1hop = np.zeros((n_types, n_chan), dtype=np.float64)
    W_ol_all = np.zeros((n_ol, n_types), dtype=np.float64) if visual_hops > 1 else None
    ol_in_total = np.zeros(n_ol, dtype=np.float64) if visual_hops > 1 else None
    W_all_down = np.zeros((n_types, n_down), dtype=np.float64)
    W_down_dom = np.zeros((n_down, n_dom), dtype=np.float64)
    W_down_vi = np.zeros((n_down, n_vi), dtype=np.float64)
    W_vi_dom = np.zeros((n_vi, n_dom), dtype=np.float64)
    vi_out_total = np.zeros(n_vi, dtype=np.float64)

    motor_out_all = np.zeros(n_types, dtype=np.float64)
    out_total = np.zeros(n_types, dtype=np.float64)
    in_total = np.zeros(n_types, dtype=np.float64)
    class_inflow = np.zeros((n_classes, n_chan), dtype=np.float64)

    # Bilateral summary stats (L/R ipsi vs contra)
    vp_dn_side_w = np.zeros((4, 4), dtype=np.float64)
    dn_mot_side_w = np.zeros((4, 4), dtype=np.float64)

    log(f"pass 1: streaming {n_edges_total:,} edges (chunk={args.chunk:,}, visual_hops={visual_hops})")
    seen_annotated = 0
    seen_typed = 0
    last_log = 0
    t_pass1 = time.time()

    for lo in range(0, n_edges_total, args.chunk):
        sl = table.slice(lo, min(args.chunk, n_edges_total - lo))
        pb = sl.column("body_pre").combine_chunks().to_numpy(zero_copy_only=False)
        qb = sl.column("body_post").combine_chunks().to_numpy(zero_copy_only=False)
        w = sl.column("weight").combine_chunks().to_numpy(zero_copy_only=False).astype(np.float64)

        pp = np.searchsorted(sorted_ids, pb)
        qp = np.searchsorted(sorted_ids, qb)
        spp = np.minimum(pp, n_neurons - 1)
        sqp = np.minimum(qp, n_neurons - 1)
        ok = (pp < n_neurons) & (qp < n_neurons)
        ok &= (sorted_ids[spp] == pb) & (sorted_ids[sqp] == qb)

        pre_d = order[pp[ok]]
        post_d = order[qp[ok]]
        w = w[ok]
        seen_annotated += len(w)

        pre_t = node_t[pre_d]
        post_t = node_t[post_d]
        if args.exclude_untyped:
            typed = (pre_t >= 0) & (post_t >= 0)
            pre_d = pre_d[typed]
            post_d = post_d[typed]
            pre_t = pre_t[typed]
            post_t = post_t[typed]
            w = w[typed]
        seen_typed += len(w)

        out_total += np.bincount(pre_t, weights=w, minlength=n_types)
        in_total += np.bincount(post_t, weights=w, minlength=n_types)

        pre_ch = node_chan[pre_d]
        ms = pre_ch >= 0
        if ms.any():
            sens_1hop += np.bincount(
                post_t[ms] * n_chan + pre_ch[ms], weights=w[ms],
                minlength=n_types * n_chan
            ).reshape(n_types, n_chan)
            post_cl = node_cls[post_d[ms]]
            class_inflow += np.bincount(
                post_cl * n_chan + pre_ch[ms], weights=w[ms],
                minlength=n_classes * n_chan
            ).reshape(n_classes, n_chan)

        # Motor output (for fallback if k2 > n_down)
        m_mot = is_mot_n[post_d]
        if m_mot.any():
            motor_out_all += np.bincount(pre_t[m_mot], weights=w[m_mot], minlength=n_types)

        # Optic lobe intrinsic edges (for 2/3-hop visual propagation)
        if visual_hops > 1:
            oi = ol_idx[pre_t]
            mo = oi >= 0
            if mo.any():
                np.add.at(W_ol_all, (oi[mo], post_t[mo]), w[mo])
            oi_post = ol_idx[post_t]
            mop = oi_post >= 0
            if mop.any():
                ol_in_total += np.bincount(oi_post[mop], weights=w[mop], minlength=n_ol)

        # All typed -> downstream (descending/efferent)
        dj = down_idx[post_t]
        md = dj >= 0
        if md.any():
            np.add.at(W_all_down, (pre_t[md], dj[md]), w[md])

        # Downstream -> motor domains and -> vnc_intrinsic
        di = down_idx[pre_t]
        post_dom = node_dom[post_d]
        mdm = (di >= 0) & m_mot & (post_dom >= 0)
        if mdm.any():
            np.add.at(W_down_dom, (di[mdm], post_dom[mdm]), w[mdm])

        vj = vi_idx[post_t]
        mdv = (di >= 0) & (vj >= 0)
        if mdv.any():
            np.add.at(W_down_vi, (di[mdv], vj[mdv]), w[mdv])

        # vnc_intrinsic -> motor domains
        vi_pre = vi_idx[pre_t]
        mv_pre = vi_pre >= 0
        if mv_pre.any():
            vi_out_total += np.bincount(vi_pre[mv_pre], weights=w[mv_pre], minlength=n_vi)
            mvm = mv_pre & m_mot & (post_dom >= 0)
            if mvm.any():
                np.add.at(W_vi_dom, (vi_pre[mvm], post_dom[mvm]), w[mvm])

        # Bilateral summary stats (VP -> DN and DN -> vnc_motor)
        mvp_dn = is_vp_n[pre_d] & is_dn_n[post_d]
        if mvp_dn.any():
            vp_dn_side_w += np.bincount(
                node_side[pre_d[mvp_dn]] * 4 + node_side[post_d[mvp_dn]],
                weights=w[mvp_dn], minlength=16
            ).reshape(4, 4)
        mdn_m = is_dn_n[pre_d] & m_mot
        if mdn_m.any():
            dn_mot_side_w += np.bincount(
                node_side[pre_d[mdn_m]] * 4 + node_side[post_d[mdn_m]],
                weights=w[mdn_m], minlength=16
            ).reshape(4, 4)

        if lo + args.chunk - last_log >= 40_000_000:
            last_log = lo + args.chunk
            log(f"  {min(lo + args.chunk, n_edges_total) / 1e6:.0f}M / "
                f"{n_edges_total / 1e6:.0f}M raw edges")

    log(f"pass 1 done in {time.time() - t_pass1:.1f}s: "
        f"{seen_typed:,} usable typed edges ({seen_annotated:,} annotated) of {n_edges_total:,}")

    # --- visual multi-hop propagation through optic lobe ---------------------

    sens_eff = sens_1hop.copy()
    vis_c = chan_index.get("visual", -1)
    if visual_hops > 1 and vis_c >= 0:
        vis_1 = sens_1hop[:, vis_c]
        # f1[o] = fraction of ol_intrinsic type o's incoming synapses directly from visual photoreceptors
        f1 = np.where(ol_in_total > 0, vis_1[ol_types] / ol_in_total, 0.0)
        vis_from_ol1 = f1 @ W_ol_all
        if visual_hops == 2:
            sens_eff[:, vis_c] = vis_1 + vis_from_ol1
        else:
            # f2[o] = fraction of ol_intrinsic type o's inputs tracing to photoreceptors in <=2 hops
            # (strictly <= 1 because ol_sensory and ol_intrinsic are disjoint presynaptic sets)
            f2 = np.where(
                ol_in_total > 0,
                np.minimum(ol_in_total, vis_1[ol_types] + vis_from_ol1[ol_types]) / ol_in_total,
                0.0,
            )
            sens_eff[:, vis_c] = vis_1 + f2 @ W_ol_all
        log(f"propagated visual signal ({visual_hops}-hop via {n_ol} ol_intrinsic types): "
            f"nonzero types {int((vis_1 > 0).sum())} -> {int((sens_eff[:, vis_c] > 0).sum())}")
        del W_ol_all, ol_in_total, f1, vis_from_ol1
        gc.collect()

    # --- premotor 2-hop coupling (DN -> vnc_intrinsic -> vnc_motor) ----------

    P_vi_dom = np.where(
        vi_out_total[:, None] > 0,
        W_vi_dom / np.maximum(vi_out_total[:, None], 1.0),
        0.0,
    )
    W_down_dom_2hop = W_down_vi @ P_vi_dom
    del W_down_vi, W_vi_dom, vi_out_total, P_vi_dom
    gc.collect()

    if args.premotor_coupling:
        W_down_dom_eff = W_down_dom + np.where(
            W_down_dom_2hop >= args.premotor_min_syn, W_down_dom_2hop, 0.0
        )
        log(f"premotor coupling ENABLED (min_syn={args.premotor_min_syn}): "
            f"direct syn={W_down_dom.sum():,.0f}, added 2-hop eff-syn="
            f"{(W_down_dom_eff - W_down_dom).sum():,.0f}")
    else:
        W_down_dom_eff = W_down_dom
        log(f"premotor coupling disabled (pure direct DN->motor): "
            f"direct syn={W_down_dom.sum():,.0f} "
            f"(available 2-hop premotor eff-syn={W_down_dom_2hop.sum():,.0f})")

    # --- select m2 (descending/efferent) and m1 (sensory-to-m2 relays) -------

    k2 = min(args.k2, n_down)
    if args.k2 > n_down:
        log(f"note: requested k2={args.k2} exceeds {n_down} descending/efferent types; "
            f"capping k2={k2}")

    # Rank m2 primarily by effective motor-domain output, breaking ties by 2-hop
    # premotor output and total outgoing weight (deterministic tie-break by type id).
    dir_score = W_down_dom_eff.sum(axis=1)
    prem_score = W_down_dom_2hop.sum(axis=1)
    m2_rank_key = dir_score + 1e-4 * prem_score + 1e-8 * out_total[down_types]
    m2_sub = np.lexsort((down_types, -m2_rank_key))[:k2]
    m2 = down_types[m2_sub]

    W_all_m2 = W_all_down[:, m2_sub]
    W_dom = W_down_dom_eff[m2_sub]
    W_dom_direct = W_down_dom[m2_sub]
    W_dom_2hop = W_down_dom_2hop[m2_sub]
    to_m2 = W_all_m2.sum(axis=1)

    # m1 pool: interneurons excluding sensory cells, motor neurons, downstream
    # neurons, vnc_intrinsic, and (when optic-lobe visual propagation is active)
    # ol_intrinsic (which already served as the upstream optic-lobe relay layer).
    elig_m1 = (~type_has_chan) & (~type_is_motor) & (~type_is_down) & (~type_is_prem) & (to_m2 > 0)
    if visual_hops > 1 and "ol_intrinsic" in sc_index:
        elig_m1 &= (type_sc != sc_index["ol_intrinsic"])

    k1 = min(args.k1, int(elig_m1.sum()))
    m1 = select_m1_balanced(sens_eff, elig_m1, to_m2, k1)

    W_sens_m1 = sens_eff[m1]
    W_m1_m2 = W_all_m2[m1]
    del W_all_down, W_all_m2
    gc.collect()

    log(f"selected {k1} sensory-to-descending relays (m1) and {k2} motor-driving types (m2)")
    log(f"  m1 superclasses: {top_superclasses(m1, type_sc, sc_names)}")
    log(f"  m2 superclasses: {top_superclasses(m2, type_sc, sc_names)}")
    log(f"  W_sens_m1 nonzero={int((W_sens_m1 > 0).sum()):,}, "
        f"m1 with sensory input={int((W_sens_m1 > 0).any(axis=1).sum())}/{k1}")
    log(f"  W_m1_m2 nonzero={int((W_m1_m2 > 0).sum()):,} of {k1 * k2:,}; "
        f"m1 with output={int((W_m1_m2 > 0).any(axis=1).sum())}/{k1}; "
        f"m2 with input={int((W_m1_m2 > 0).any(axis=0).sum())}/{k2}")
    log(f"  motor domain synapse weight: "
        f"{[(d, int(round(W_dom[:, i].sum()))) for i, d in enumerate(dom_names)]}")

    # --- export --------------------------------------------------------------

    class_to_chan = class_inflow.argmax(axis=1).astype(np.int32)
    class_chan_mass = class_inflow.max(axis=1)

    S_sens_m1 = scale(W_sens_m1)
    S_m1_m2 = scale(W_m1_m2)
    S_dom = scale(W_dom)

    def sides_dict(t):
        counts = type_side_counts[t]
        out = {}
        for idx, key in enumerate(SIDE_KEYS):
            if counts[idx] > 0:
                out[key] = int(counts[idx])
        return out

    def describe_m1(idxs):
        out = []
        for t in idxs:
            out.append({
                "type": type_names[t],
                "superclass": sc_names[type_sc[t]] if type_sc[t] >= 0 else None,
                "sign": float(type_sign[t]),
                "w": float(sens_eff[t].sum()),
                "to_m2": float(to_m2[t]),
                "sides": sides_dict(t),
            })
        return out

    def describe_m2(idxs, dom_mat):
        out = []
        for row_i, t in enumerate(idxs):
            out.append({
                "type": type_names[t],
                "superclass": sc_names[type_sc[t]] if type_sc[t] >= 0 else None,
                "sign": float(type_sign[t]),
                "w": float(dom_mat[row_i].sum()),
                "sides": sides_dict(t),
            })
        return out

    # Per-modality coverage summary for metadata
    modality_coverage = {}
    for ci, cname in enumerate(chan_names):
        m1_c = np.where(W_sens_m1[:, ci] > 0)[0]
        m2_c = int((W_m1_m2[m1_c, :] > 0).any(axis=0).sum()) if len(m1_c) else 0
        modality_coverage[cname] = {
            "m1_nodes": int(len(m1_c)),
            "m2_reached_dense": m2_c,
            "raw_synapses_in": float(W_sens_m1[:, ci].sum()),
        }

    vp_ipsi = float(vp_dn_side_w[0, 0] + vp_dn_side_w[1, 1])
    vp_contra = float(vp_dn_side_w[0, 1] + vp_dn_side_w[1, 0])
    dm_ipsi = float(dn_mot_side_w[0, 0] + dn_mot_side_w[1, 1])
    dm_contra = float(dn_mot_side_w[0, 1] + dn_mot_side_w[1, 0])

    brain = {
        "meta": {
            "source": "MaleCNS v1.0, Berg et al., Cell 189(18):5504-5526, 2026",
            "url": "https://male-cns.janelia.org/",
            "license": "CC-BY 4.0",
            "builder_version": BUILDER_VERSION,
            "exclude_untyped": bool(args.exclude_untyped),
            "two_hop_visual": bool(args.two_hop_visual),
            "visual_hops": int(visual_hops),
            "premotor_coupling": "direct+2hop_vnc_intrinsic" if args.premotor_coupling else "direct",
            "premotor_min_syn": float(args.premotor_min_syn) if args.premotor_coupling else None,
            "edges_scanned": int(seen_typed),
            "edges_annotated": int(seen_annotated),
            "edges_total": int(n_edges_total),
            "neurons_annotated": int(n_neurons),
            "neurons_untyped_excluded": int(n_untyped_bodies) if args.exclude_untyped else 0,
            "cell_types_total": int(n_types),
            "k1": int(k1),
            "k2": int(k2),
            "modality_coverage": modality_coverage,
            "motor_coupling_summary": {
                "direct_synapses": float(W_dom_direct.sum()),
                "premotor_2hop_eff_synapses": float(W_dom_2hop.sum()),
                "direct_m2_by_domain": {d: int((W_dom_direct[:, i] > 0).sum())
                                        for i, d in enumerate(dom_names)},
                "premotor_2hop_m2_by_domain": {d: int((W_dom_2hop[:, i] > 0).sum())
                                               for i, d in enumerate(dom_names)},
            },
            "bilateral_summary": {
                "vp_to_dn_ipsi_frac": vp_ipsi / max(vp_ipsi + vp_contra, 1.0),
                "dn_to_motor_ipsi_frac": dm_ipsi / max(dm_ipsi + dm_contra, 1.0),
            },
        },
        "channels": chan_names,
        "classToChannel": {
            class_names[i]: chan_names[c]
            for i, c in enumerate(class_to_chan)
            if class_chan_mass[i] > 0
        },
        "motorDomains": dom_names,
        "m1": describe_m1(m1),
        "m2": describe_m2(m2, W_dom),
        "W_sens_m1": {"shape": [int(k1), int(n_chan)], "data": S_sens_m1.ravel().tolist()},
        "W_m1_m2": {"shape": [int(k1), int(k2)], "data": S_m1_m2.ravel().tolist()},
        "W_m2_motor": {"shape": [int(k2), int(n_dom)], "data": S_dom.ravel().tolist()},
        "rawSynapses": {
            "sens_m1": float(W_sens_m1.sum()),
            "m1_m2": float(W_m1_m2.sum()),
            "m2_motor": float(W_dom.sum()),
        },
    }

    out_dir = os.path.dirname(os.path.abspath(args.out))
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    with open(args.out, "w") as fh:
        json.dump(brain, fh)

    log(f"wrote {args.out} in {time.time() - t_start:.1f}s")
    log(f"  m1 nonzero {int((S_sens_m1 > 0).sum())} inputs, "
        f"m1->m2 {int((S_m1_m2 > 0).sum())} edges, "
        f"m2->motor {int((S_dom > 0).sum())} edges")
    for i, d in enumerate(dom_names):
        top = np.argsort(S_dom[:, i])[::-1][:3]
        log(f"    {d}: driven by {int((S_dom[:, i] > 0).sum())} m2 types, "
            f"top: {[type_names[m2[t]] for t in top]}")
    log(f"  top m1: {[type_names[t] for t in m1[:8]]}")
    log(f"  top m2: {[type_names[t] for t in m2[:8]]}")


if __name__ == "__main__":
    main()
