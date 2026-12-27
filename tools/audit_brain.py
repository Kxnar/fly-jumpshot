"""Biological and structural audit comparing one or more MaleCNS brain*.json files.

Reproduces src/brain.js's exact EDGE_K=32 sparsification, nParams count, and
actuator driver partitioning (pitch/yaw/thrust as 3 disjoint wm blocks sorted
by polarity then synapse weight; grab=fl; push=hl+ml) so every reachability and
parameter number matches the runtime connectome controller.

Works with plain Python stdlib; uses numpy when available to compute singular
value spectra, spectral norms, effective ranks, and participation ratios.

Usage:
  python tools/audit_brain.py brain.json /path/to/brain-v2.json
  python tools/audit_brain.py --json summary.json --markdown brain.json brain-v2.json
  python tools/audit_brain.py --json - brain.json
"""

import argparse
import collections
import json
import math
import os
import re
import sys

try:
    import numpy as np
except ImportError:
    np = None

EDGE_K = 32
CORE_MOTOR_DOMAINS = ("wm", "fl", "hl", "ml")
UNTYPED_NAMES = {"untyped", "", None}

# Exact mirror of src/brain.js ROUTING and src/config.js OBS / ACT
ROUTING = {
    "visual": [0, 1, 2, 3, 8, 9, 10, 14, 15, 23, 24, 25],
    "olfactory": [11, 12, 13],
    "chemosensory": [8, 9, 10],
    "gustatory": [20, 21, 22],
    "thermosensory": [7],
    "hygrosensory": [7],
    "mechanosensory": [4, 5, 6],
    "mechanosensory_tactile": [20, 21, 22],
    "mechanosensory_proprioceptive": [4, 5, 6, 16, 17, 18, 19],
    "mechanosensory_tbc": [4, 5, 6, 7],
    "unknown_sensory": [3, 7, 19, 20, 21, 22],
}
OBS_DIM = 26
ACT_DIM = 5
ACTUATOR_NAMES = ("pitch", "yaw", "thrust", "grab", "push")


def reshape_2d(block):
    rows, cols = block["shape"]
    data = block["data"]
    if np is not None:
        return np.asarray(data, dtype=np.float64).reshape(rows, cols)
    return [list(map(float, data[r * cols:(r + 1) * cols])) for r in range(rows)]


def topk_sparsify(W, k=EDGE_K):
    """Mirror src/brain.js top-EDGE_K out-degree pruning per m1 row."""
    if np is not None:
        rows, cols = W.shape
        out = np.zeros_like(W)
        for i in range(rows):
            row = W[i]
            nz = np.where(row > 0)[0]
            if len(nz) > k:
                # Stable tie-break matching src/brain.js selection sort (strict >)
                order = np.argsort(-row[nz], kind="stable")[:k]
                keep = nz[order]
            else:
                keep = nz
            out[i, keep] = row[keep]
        return out
    rows = len(W)
    cols = len(W[0]) if rows else 0
    out = [[0.0] * cols for _ in range(rows)]
    for i in range(rows):
        nz = [(W[i][j], -j, j) for j in range(cols) if W[i][j] > 0]
        nz.sort(reverse=True)
        for val, _, j in nz[:k]:
            out[i][j] = val
    return out


def quantiles_summary(values):
    """Pure-Python linear-interpolated quantiles (min, p25, median, p75, max, mean)."""
    vals = sorted(float(v) for v in values)
    n = len(vals)
    if n == 0:
        return {"min": 0.0, "p25": 0.0, "median": 0.0, "p75": 0.0, "max": 0.0, "mean": 0.0}

    def pct(q):
        pos = q * (n - 1)
        lo = int(math.floor(pos))
        hi = int(math.ceil(pos))
        if lo == hi:
            return vals[lo]
        frac = pos - lo
        return vals[lo] * (1.0 - frac) + vals[hi] * frac

    return {
        "min": vals[0],
        "p25": pct(0.25),
        "median": pct(0.50),
        "p75": pct(0.75),
        "max": vals[-1],
        "mean": sum(vals) / n,
    }


def svd_stats(M):
    """Return spectral metrics dict using numpy SVD if available.

    Metrics:
      - sigma_max: largest singular value (spectral norm ||M||_2)
      - erank: Roy & Vetterli effective rank exp(H(s / sum(s)))
      - erank_sq: squared-SV effective rank exp(H(s^2 / sum(s^2)))
      - participation_ratio: (sum s_i^2)^2 / sum s_i^4
      - top5: top 5 singular values
    """
    if np is None or M is None:
        return {
            "sigma_max": None,
            "erank": None,
            "erank_sq": None,
            "participation_ratio": None,
            "top5": [],
        }
    s = np.linalg.svd(M, compute_uv=False)
    if s.size == 0 or float(s.sum()) <= 0.0:
        return {
            "sigma_max": 0.0,
            "erank": 0.0,
            "erank_sq": 0.0,
            "participation_ratio": 0.0,
            "top5": [0.0] * min(5, int(s.size)),
        }
    p1 = s / float(s.sum())
    p1 = p1[p1 > 0]
    erank = float(np.exp(-np.sum(p1 * np.log(p1))))

    s2 = s * s
    s2_sum = float(s2.sum())
    p2 = s2 / s2_sum
    p2 = p2[p2 > 0]
    erank_sq = float(np.exp(-np.sum(p2 * np.log(p2))))

    s4_sum = float(np.sum(s2 * s2))
    pr = (s2_sum * s2_sum) / s4_sum if s4_sum > 0.0 else 0.0

    return {
        "sigma_max": float(s[0]),
        "erank": erank,
        "erank_sq": erank_sq,
        "participation_ratio": float(pr),
        "top5": [float(v) for v in s[:5]],
    }


def validate_metadata(meta):
    """Verify CC-BY 4.0 MaleCNS v1.0 provenance and attribution metadata."""
    source = str(meta.get("source") or "")
    license_str = str(meta.get("license") or "")
    has_malecns_v1 = bool(re.search(r"MaleCNS\s*v1\.0", source, re.IGNORECASE))
    has_berg_2026 = bool(re.search(r"Berg\s+et\s+al\.", source) and "2026" in source)
    has_cc_by_4 = bool(re.search(r"CC-BY\s*4\.0", license_str, re.IGNORECASE))
    issues = []
    if not has_malecns_v1:
        issues.append("missing 'MaleCNS v1.0' in meta.source")
    if not has_berg_2026:
        issues.append("missing 'Berg et al. ... 2026' citation in meta.source")
    if not has_cc_by_4:
        issues.append("missing 'CC-BY 4.0' in meta.license")
    return {
        "valid": len(issues) == 0,
        "has_malecns_v1": has_malecns_v1,
        "has_berg_2026_citation": has_berg_2026,
        "has_cc_by_4": has_cc_by_4,
        "source": source or None,
        "license": license_str or None,
        "issues": issues,
    }


def build_actuators(m2, W2m, domains):
    """Exact mirror of src/brain.js actuator partitioning."""
    k2 = len(m2)
    dom_col = {d: i for i, d in enumerate(domains)}
    sign2 = [-1.0 if n["sign"] < 0 else 1.0 for n in m2]

    def w2m_val(j, col):
        return float(W2m[j, col]) if np is not None else float(W2m[j][col])

    wm_col = dom_col.get("wm")
    wm_idx = []
    if wm_col is not None:
        wm_idx = [j for j in range(k2) if w2m_val(j, wm_col) > 0]
        # Mirror JS sort: (sign2[b] - sign2[a]) || (Wo[b, wm] - Wo[a, wm])
        wm_idx.sort(key=lambda j: (-sign2[j], -w2m_val(j, wm_col)))
    wm_blocks = [[], [], []]
    n_wm = max(1, len(wm_idx))
    for n, j in enumerate(wm_idx):
        wm_blocks[min(2, (n * 3) // n_wm)].append(j)

    def domain_union(doms):
        js = []
        for j in range(k2):
            for d in doms:
                c = dom_col.get(d)
                if c is not None and w2m_val(j, c) > 0:
                    js.append(j)
                    break
        return js

    return [
        ("pitch", ("wm",), wm_blocks[0]),
        ("yaw", ("wm",), wm_blocks[1]),
        ("thrust", ("wm",), wm_blocks[2]),
        ("grab", ("fl",), domain_union(("fl",))),
        ("push", ("hl", "ml"), domain_union(("hl", "ml"))),
    ]


def compute_nparams(k1, k2, actuators):
    """Exact mirror of src/brain.js compileBrain() nParams calculation."""
    readout_params = sum(len(js) for _, _, js in actuators)
    return OBS_DIM + 2 * k1 + 2 * k2 + readout_params + 2 * ACT_DIM


ENCODERS = ("shared", "partition", "tuned")
DEFAULT_ENCODER = "tuned"


def _tuning(encoder, r, n, q, nq):
    if encoder == "shared":
        return 1.0
    if encoder == "partition":
        if r % nq != q:
            return 0.0
        return -1.0 if ((r // nq) % 2) else 1.0
    return math.cos(math.pi * (r + 0.5) * (q + 1) / n)


def build_ws(Wsm, channels, encoder=DEFAULT_ENCODER):
    """Mirror src/brain.js observable -> modality Ws matrix [k1 x OBS_DIM]."""
    if encoder not in ENCODERS:
        raise ValueError(f"unknown encoder {encoder!r} (expected {ENCODERS})")
    if np is not None and isinstance(Wsm, np.ndarray):
        k1, n_mod = Wsm.shape
        get_w = lambda i, m: float(Wsm[i, m])
    else:
        k1 = len(Wsm)
        n_mod = len(Wsm[0]) if k1 else 0
        get_w = lambda i, m: float(Wsm[i][m])

    chan_obs = [[] for _ in range(OBS_DIM)]
    for m, cname in enumerate(channels):
        for j in ROUTING.get(cname, []):
            if 0 <= j < OBS_DIM:
                chan_obs[j].append(m)

    if np is not None:
        Ws = np.zeros((k1, OBS_DIM), dtype=np.float32)
    else:
        Ws = [[0.0] * OBS_DIM for _ in range(k1)]

    for m in range(n_mod):
        obs_of = [j for j in range(OBS_DIM) if m in chan_obs[j]]
        if not obs_of:
            continue
        targets = [i for i in range(k1) if get_w(i, m) > 0.0]
        targets.sort(key=lambda i: (-get_w(i, m), i))
        n = len(targets)
        nq = len(obs_of)
        for r, i in enumerate(targets):
            w = get_w(i, m)
            for q, j in enumerate(obs_of):
                val = w * _tuning(encoder, r, n, q, nq) / math.sqrt(len(chan_obs[j]))
                if np is not None:
                    Ws[i, j] = np.float32(float(Ws[i, j]) + val)
                else:
                    Ws[i][j] += val
    return Ws


def summarize_sides(nodes):
    """Summarize hemispheric composition from per-node `sides` dicts if present."""
    counts = {"bilateral_LR": 0, "L_only": 0, "R_only": 0, "midline_only": 0, "unannotated": 0}
    has_any = False
    for n in nodes:
        sd = n.get("sides")
        if not isinstance(sd, dict) or not sd:
            counts["unannotated"] += 1
            continue
        has_any = True
        has_l = sd.get("L", 0) > 0
        has_r = sd.get("R", 0) > 0
        has_m = sd.get("M", 0) > 0
        if has_l and has_r:
            counts["bilateral_LR"] += 1
        elif has_l:
            counts["L_only"] += 1
        elif has_r:
            counts["R_only"] += 1
        elif has_m:
            counts["midline_only"] += 1
        else:
            counts["unannotated"] += 1
    return counts if has_any else None


def audit_one(path, encoder=DEFAULT_ENCODER):
    with open(path, encoding="utf-8") as fh:
        raw = json.load(fh)

    meta = raw.get("meta", {})
    channels = raw["channels"]
    domains = raw["motorDomains"]
    m1 = raw["m1"]
    m2 = raw["m2"]
    k1, k2 = len(m1), len(m2)

    Wsm = reshape_2d(raw["W_sens_m1"])
    W12 = reshape_2d(raw["W_m1_m2"])
    W2m = reshape_2d(raw["W_m2_motor"])
    W12_sp = topk_sparsify(W12, EDGE_K)

    # Untyped / unclassified audit
    m1_untyped = [i for i, n in enumerate(m1) if n.get("type") in UNTYPED_NAMES]
    m2_untyped = [j for j in range(k2) if m2[j].get("type") in UNTYPED_NAMES]
    m1_unclass_sc = sum(1 for n in m1 if not n.get("superclass") or "unclassified" in str(n.get("superclass")))
    m2_unclass_sc = sum(1 for n in m2 if not n.get("superclass") or "unclassified" in str(n.get("superclass")))
    real_m2_set = {j for j in range(k2) if j not in m2_untyped}

    # Superclass breakdowns
    m1_sc = collections.Counter(n.get("superclass") or "None" for n in m1)
    m2_sc = collections.Counter(n.get("superclass") or "None" for n in m2)

    # Polarity split (Dale's Law)
    sign1_list = [-1.0 if n["sign"] < 0 else 1.0 for n in m1]
    sign2_list = [-1.0 if n["sign"] < 0 else 1.0 for n in m2]
    m1_exc = sum(1 for s in sign1_list if s > 0)
    m1_inh = k1 - m1_exc
    m2_exc = sum(1 for s in sign2_list if s > 0)
    m2_inh = k2 - m2_exc

    # Helper accessors supporting numpy or pure python
    def mat_val(M, i, j):
        return float(M[i, j]) if np is not None else float(M[i][j])

    def row_pos(M, i):
        if np is not None:
            return np.where(M[i] > 0)[0].tolist()
        return [j for j, v in enumerate(M[i]) if v > 0]

    def col_pos(M, j):
        if np is not None:
            return np.where(M[:, j] > 0)[0].tolist()
        return [i for i in range(len(M)) if M[i][j] > 0]

    # Dense vs top-32 stats, degree distributions, and Dale E/I synapse weight ratios
    if np is not None:
        m1_out_deg_dense = (W12 > 0).sum(axis=1).tolist()
        m1_out_deg_top32 = (W12_sp > 0).sum(axis=1).tolist()
        m2_in_deg_dense = (W12 > 0).sum(axis=0).tolist()
        m2_in_deg_top32 = (W12_sp > 0).sum(axis=0).tolist()
        dense_edges = int((W12 > 0).sum())
        sp_edges = int((W12_sp > 0).sum())
        dense_sum = float(W12.sum())
        sp_sum = float(W12_sp.sum())
        m1_with_out = int((W12 > 0).any(axis=1).sum())
        m2_with_in_dense = int((W12 > 0).any(axis=0).sum())
        m2_with_in_sp = int((W12_sp > 0).any(axis=0).sum())
        s1_arr = np.asarray(sign1_list, dtype=np.float64)
        exc_mask = s1_arr > 0
        exc_w_dense = float(W12[exc_mask].sum())
        inh_w_dense = float(W12[~exc_mask].sum())
        exc_w_sp = float(W12_sp[exc_mask].sum())
        inh_w_sp = float(W12_sp[~exc_mask].sum())
    else:
        m1_out_deg_dense = [sum(1 for j in range(k2) if W12[i][j] > 0) for i in range(k1)]
        m1_out_deg_top32 = [sum(1 for j in range(k2) if W12_sp[i][j] > 0) for i in range(k1)]
        m2_in_deg_dense = [sum(1 for i in range(k1) if W12[i][j] > 0) for j in range(k2)]
        m2_in_deg_top32 = [sum(1 for i in range(k1) if W12_sp[i][j] > 0) for j in range(k2)]
        dense_edges = sum(m1_out_deg_dense)
        sp_edges = sum(m1_out_deg_top32)
        dense_sum = sum(W12[i][j] for i in range(k1) for j in range(k2))
        sp_sum = sum(W12_sp[i][j] for i in range(k1) for j in range(k2))
        m1_with_out = sum(1 for d in m1_out_deg_dense if d > 0)
        m2_with_in_dense = sum(1 for d in m2_in_deg_dense if d > 0)
        m2_with_in_sp = sum(1 for d in m2_in_deg_top32 if d > 0)
        exc_w_dense = sum(W12[i][j] for i in range(k1) if sign1_list[i] > 0 for j in range(k2))
        inh_w_dense = sum(W12[i][j] for i in range(k1) if sign1_list[i] < 0 for j in range(k2))
        exc_w_sp = sum(W12_sp[i][j] for i in range(k1) if sign1_list[i] > 0 for j in range(k2))
        inh_w_sp = sum(W12_sp[i][j] for i in range(k1) if sign1_list[i] < 0 for j in range(k2))

    total_cells = k1 * k2
    dense_density = dense_edges / total_cells if total_cells > 0 else 0.0
    top32_density = sp_edges / total_cells if total_cells > 0 else 0.0
    true_kept_frac = sp_sum / dense_sum if dense_sum > 0 else 0.0

    # Actuators & exact src/brain.js parameter count
    actuators = build_actuators(m2, W2m, domains)
    n_params = compute_nparams(k1, k2, actuators)
    act_real_sets = {name: set(js) & real_m2_set for name, _, js in actuators}
    act_total_counts = {name: len(js) for name, _, js in actuators}
    act_real_counts = {name: len(act_real_sets[name]) for name, _, _ in actuators}

    # Core motor domain m2 set (wm/fl/hl/ml, real non-untyped)
    dom_col = {d: i for i, d in enumerate(domains)}
    core_m2_real = set()
    for d in CORE_MOTOR_DOMAINS:
        if d in dom_col:
            c = dom_col[d]
            for j in real_m2_set:
                if mat_val(W2m, j, c) > 0:
                    core_m2_real.add(j)

    # Per-modality -> m1 -> real m2(actuator) reachability (both top-32 and dense)
    mod_reach = {}
    any_m1_sens = set()
    any_reached_dense = set()
    any_reached_sp = set()
    for ci, cname in enumerate(channels):
        m1_c = col_pos(Wsm, ci)
        any_m1_sens.update(m1_c)
        reached_dense = set()
        reached_sp = set()
        for i in m1_c:
            for j in row_pos(W12, i):
                if j in real_m2_set:
                    reached_dense.add(j)
            for j in row_pos(W12_sp, i):
                if j in real_m2_set:
                    reached_sp.add(j)
        any_reached_dense.update(reached_dense)
        any_reached_sp.update(reached_sp)
        mod_reach[cname] = {
            "m1_count": len(m1_c),
            "m2_real_dense": len(reached_dense),
            "m2_real_top32": len(reached_sp),
            "act_top32": {name: len(reached_sp & act_real_sets[name]) for name, _, _ in actuators},
            "act_dense": {name: len(reached_dense & act_real_sets[name]) for name, _, _ in actuators},
        }

    sensory_any_reach = {
        "m1_count": len(any_m1_sens),
        "m2_real_dense": len(any_reached_dense),
        "m2_real_top32": len(any_reached_sp),
        "act_top32": {name: len(any_reached_sp & act_real_sets[name]) for name, _, _ in actuators},
        "act_dense": {name: len(any_reached_dense & act_real_sets[name]) for name, _, _ in actuators},
    }

    # Visual deep dive
    vis_ci = channels.index("visual") if "visual" in channels else -1
    vis_m1 = col_pos(Wsm, vis_ci) if vis_ci >= 0 else []
    vis_m1_sc = collections.Counter(m1[i].get("superclass") or "None" for i in vis_m1)
    vis_w_total = sum(mat_val(W12, i, j) for i in vis_m1 for j in range(k2))
    vis_w_untyped = sum(mat_val(W12, i, j) for i in vis_m1 for j in m2_untyped)
    vis_w_core_real = sum(mat_val(W12, i, j) for i in vis_m1 for j in core_m2_real)
    vis_w_real_total = vis_w_total - vis_w_untyped

    untyped_m2_details = []
    for j in m2_untyped:
        in_m1 = len(col_pos(W12, j))
        doms_driven = [d for d in domains if mat_val(W2m, j, dom_col[d]) > 0]
        untyped_m2_details.append({
            "index": j,
            "m1_inputs": in_m1,
            "domains_driven": doms_driven,
        })

    # Top visual m1 types by visual input * real m2 output
    vis_top = []
    for i in vis_m1:
        vin = mat_val(Wsm, i, vis_ci)
        vout = sum(mat_val(W12, i, j) for j in real_m2_set)
        vis_top.append((vin * vout, m1[i]["type"], m1[i].get("superclass"), vin, vout))
    vis_top.sort(reverse=True)

    # Effective ranks, participation ratios & singular value spectra
    Ws = build_ws(Wsm, channels, encoder=encoder)
    if np is not None:
        Ws = np.asarray(Ws, dtype=np.float64)
        s1_vec = np.asarray(sign1_list, dtype=np.float64)
        s2_vec = np.asarray(sign2_list, dtype=np.float64)
        W12_signed = s1_vec[:, None] * W12
        W12_sp_signed = s1_vec[:, None] * W12_sp
        W2m_signed = s2_vec[:, None] * W2m
        W_m1_motor_signed = W12_signed @ W2m_signed
        W_m1_motor_top32_signed = W12_sp_signed @ W2m_signed
        W_e2e_signed = Wsm.T @ W_m1_motor_signed
        W_e2e_top32_signed = Wsm.T @ W_m1_motor_top32_signed
        W_obs_motor_top32_signed = Ws.T @ W_m1_motor_top32_signed if Ws is not None else None
    else:
        W_m1_motor_signed = None
        W_m1_motor_top32_signed = None
        W_e2e_signed = None
        W_e2e_top32_signed = None
        W_obs_motor_top32_signed = None

    svd_report = {
        "W_sens_m1": svd_stats(Wsm),
        "Ws_26obs": svd_stats(Ws),
        "W_m1_m2": svd_stats(W12),
        "W_m1_m2_top32": svd_stats(W12_sp),
        "W_m2_motor": svd_stats(W2m),
        "W_m1_motor_signed": svd_stats(W_m1_motor_signed),
        "W_m1_motor_top32_signed": svd_stats(W_m1_motor_top32_signed),
        "W_end_to_end_signed": svd_stats(W_e2e_signed),
        "W_end_to_end_top32_signed": svd_stats(W_e2e_top32_signed),
        "W_obs_motor_top32_signed": svd_stats(W_obs_motor_top32_signed),
    }

    # Dale's Law E/I summary (neurons and W_m1_m2 synapse weights)
    tot_exc_n = m1_exc + m2_exc
    tot_inh_n = m1_inh + m2_inh
    dale_summary = {
        "m1_exc_frac": m1_exc / k1 if k1 > 0 else 0.0,
        "m1_ei_neuron_ratio": (m1_exc / m1_inh) if m1_inh > 0 else None,
        "m2_exc_frac": m2_exc / k2 if k2 > 0 else 0.0,
        "m2_ei_neuron_ratio": (m2_exc / m2_inh) if m2_inh > 0 else None,
        "total_exc_neurons": tot_exc_n,
        "total_inh_neurons": tot_inh_n,
        "total_exc_frac": tot_exc_n / (k1 + k2) if (k1 + k2) > 0 else 0.0,
        "total_ei_neuron_ratio": (tot_exc_n / tot_inh_n) if tot_inh_n > 0 else None,
        "w12_dense_exc_weight": exc_w_dense,
        "w12_dense_inh_weight": inh_w_dense,
        "w12_dense_exc_weight_frac": exc_w_dense / dense_sum if dense_sum > 0 else 0.0,
        "w12_dense_ei_weight_ratio": (exc_w_dense / inh_w_dense) if inh_w_dense > 0 else None,
        "w12_top32_exc_weight": exc_w_sp,
        "w12_top32_inh_weight": inh_w_sp,
        "w12_top32_exc_weight_frac": exc_w_sp / sp_sum if sp_sum > 0 else 0.0,
        "w12_top32_ei_weight_ratio": (exc_w_sp / inh_w_sp) if inh_w_sp > 0 else None,
    }

    # Bilateral / hemispheric metadata summary
    bs = meta.get("bilateral_summary")
    bilateral = {
        "vp_to_dn_ipsi_frac": bs.get("vp_to_dn_ipsi_frac") if isinstance(bs, dict) else None,
        "vp_to_dn_contra_frac": (1.0 - bs["vp_to_dn_ipsi_frac"])
        if isinstance(bs, dict) and bs.get("vp_to_dn_ipsi_frac") is not None else None,
        "dn_to_motor_ipsi_frac": bs.get("dn_to_motor_ipsi_frac") if isinstance(bs, dict) else None,
        "dn_to_motor_contra_frac": (1.0 - bs["dn_to_motor_ipsi_frac"])
        if isinstance(bs, dict) and bs.get("dn_to_motor_ipsi_frac") is not None else None,
        "m1_sides": summarize_sides(m1),
        "m2_sides": summarize_sides(m2),
    }

    # Per-domain m2 counts (real non-untyped)
    dom_m2_real = {
        d: sum(1 for j in real_m2_set if mat_val(W2m, j, dom_col[d]) > 0)
        for d in domains
    }

    return {
        "path": path,
        "name": os.path.basename(path),
        "meta": meta,
        "metadata_check": validate_metadata(meta),
        "k1": k1,
        "k2": k2,
        "nParams": n_params,
        "channels": channels,
        "domains": domains,
        "rawSynapses": raw.get("rawSynapses", {}),
        "m1_untyped": m1_untyped,
        "m2_untyped": m2_untyped,
        "untyped_m2_details": untyped_m2_details,
        "m1_unclass_sc": m1_unclass_sc,
        "m2_unclass_sc": m2_unclass_sc,
        "m1_sc": dict(m1_sc),
        "m2_sc": dict(m2_sc),
        "sign1": {"exc": m1_exc, "inh": m1_inh},
        "sign2": {"exc": m2_exc, "inh": m2_inh},
        "dale": dale_summary,
        "edges": {
            "dense_nnz": dense_edges,
            "top32_nnz": sp_edges,
            "dense_density": dense_density,
            "top32_density": top32_density,
            "true_kept_frac": true_kept_frac,
            "m1_with_out": m1_with_out,
            "m2_with_in_dense": m2_with_in_dense,
            "m2_with_in_top32": m2_with_in_sp,
        },
        "degrees": {
            "m1_out_dense": quantiles_summary(m1_out_deg_dense),
            "m1_out_top32": quantiles_summary(m1_out_deg_top32),
            "m2_in_dense": quantiles_summary(m2_in_deg_dense),
            "m2_in_top32": quantiles_summary(m2_in_deg_top32),
        },
        "visual": {
            "m1_count": len(vis_m1),
            "m1_sc": dict(vis_m1_sc),
            "m2_real_dense": mod_reach["visual"]["m2_real_dense"] if vis_ci >= 0 else 0,
            "m2_real_top32": mod_reach["visual"]["m2_real_top32"] if vis_ci >= 0 else 0,
            "act_dense": mod_reach["visual"]["act_dense"] if vis_ci >= 0 else {a: 0 for a in ACTUATOR_NAMES},
            "act_top32": mod_reach["visual"]["act_top32"] if vis_ci >= 0 else {a: 0 for a in ACTUATOR_NAMES},
            "w_total": vis_w_total,
            "w_untyped_frac": vis_w_untyped / vis_w_total if vis_w_total > 0 else 0.0,
            "w_core_motor_frac_of_total": vis_w_core_real / vis_w_total if vis_w_total > 0 else 0.0,
            "w_core_motor_frac_of_real": vis_w_core_real / vis_w_real_total if vis_w_real_total > 0 else 0.0,
            "top_m1": [(t, sc, round(vin, 3), round(vout, 2)) for _, t, sc, vin, vout in vis_top[:12]],
        },
        "sensory_any_reach": sensory_any_reach,
        "act_total_counts": act_total_counts,
        "act_real_counts": act_real_counts,
        "mod_reach": mod_reach,
        "dom_m2_real": dom_m2_real,
        "bilateral": bilateral,
        "svd": svd_report,
    }


def fmt_pct(x):
    if x is None:
        return "n/a"
    return f"{100.0 * x:.1f}%"


def fmt_num(x, digits=2):
    if x is None:
        return "n/a"
    return f"{x:.{digits}f}"


def fmt_sv(svs):
    return "[" + ", ".join(f"{v:.2f}" for v in svs) + "]"


def fmt_quantiles(q):
    return (
        f"min={q['min']:.0f}, p25={q['p25']:.1f}, med={q['median']:.1f}, "
        f"p75={q['p75']:.1f}, max={q['max']:.0f} (mean={q['mean']:.1f})"
    )


def print_report(reports):
    bar = "=" * 96
    print(bar)
    print("MALECNS CONNECTOME AUDIT: " + "  vs  ".join(r["path"] for r in reports))
    print(bar)

    # 1. Overview & untyped check
    print("\n1. OVERVIEW, METADATA VALIDATION & UNTYPED CHECK")
    for r in reports:
        m = r["meta"]
        mc = r["metadata_check"]
        status = "OK" if mc["valid"] else ("INVALID: " + "; ".join(mc["issues"]))
        print(f"  [{r['name']}] builder={m.get('builder_version', '1.0')} | "
              f"exclude_untyped={m.get('exclude_untyped', False)} | "
              f"visual_hops={m.get('visual_hops', 1)} | "
              f"premotor={m.get('premotor_coupling', 'direct')} | "
              f"k1={r['k1']}, k2={r['k2']}, nParams={r['nParams']:,}")
        print(f"    source : {m.get('source', '?')} ({m.get('license', '?')}) [citation={status}]")
        print(f"    untyped: m1={len(r['m1_untyped'])}, m2={len(r['m2_untyped'])} "
              f"(unclassified superclass: m1={r['m1_unclass_sc']}, m2={r['m2_unclass_sc']})")
        for u in r["untyped_m2_details"]:
            print(f"      WARNING: m2[{u['index']}]='untyped' receives from {u['m1_inputs']}/{r['k1']} m1 nodes, "
                  f"drives domains {u['domains_driven']}")
        print(f"    rawSyn : sens->m1={r['rawSynapses'].get('sens_m1', 0):,.0f}, "
              f"m1->m2={r['rawSynapses'].get('m1_m2', 0):,.0f}, "
              f"m2->motor={r['rawSynapses'].get('m2_motor', 0):,.0f}")

    # 2. Superclass & polarity breakdown
    print("\n2. SUPERCLASS COMPOSITION & DALE POLARITY (EXCITATORY / INHIBITORY)")
    for r in reports:
        m1_str = ", ".join(f"{k}:{v}" for k, v in sorted(r["m1_sc"].items(), key=lambda kv: -kv[1]))
        m2_str = ", ".join(f"{k}:{v}" for k, v in sorted(r["m2_sc"].items(), key=lambda kv: -kv[1]))
        s1, s2, d = r["sign1"], r["sign2"], r["dale"]
        print(f"  [{r['name']}]")
        print(f"    m1 ({r['k1']}): {m1_str}")
        print(f"    m2 ({r['k2']}): {m2_str}")
        print(f"    sign1 : exc={s1['exc']} ({fmt_pct(d['m1_exc_frac'])}), inh={s1['inh']} "
              f"(E:I={fmt_num(d['m1_ei_neuron_ratio'])})")
        print(f"    sign2 : exc={s2['exc']} ({fmt_pct(d['m2_exc_frac'])}), inh={s2['inh']} "
              f"(E:I={fmt_num(d['m2_ei_neuron_ratio'])})")
        print(f"    W_m1_m2 synapse weight E/I : dense={fmt_pct(d['w12_dense_exc_weight_frac'])} exc "
              f"(E:I={fmt_num(d['w12_dense_ei_weight_ratio'])}), "
              f"top-{EDGE_K}={fmt_pct(d['w12_top32_exc_weight_frac'])} exc "
              f"(E:I={fmt_num(d['w12_top32_ei_weight_ratio'])})")

    # 3. Visual pathway deep dive
    print("\n3. VISUAL PATHWAY AUDIT (EXCLUDING ANY 'untyped' NODE)")
    for r in reports:
        v = r["visual"]
        sc_str = ", ".join(f"{k}:{c}" for k, c in sorted(v["m1_sc"].items(), key=lambda kv: -kv[1]))
        print(f"  [{r['name']}]")
        print(f"    visual m1 nodes          : {v['m1_count']} ({sc_str})")
        print(f"    real m2 DNs reached      : {v['m2_real_dense']} dense | {v['m2_real_top32']} top-{EDGE_K}")
        print(f"    visual m1->m2 -> untyped : {fmt_pct(v['w_untyped_frac'])}")
        print(f"    visual m1->m2 -> wm/fl/hl/ml (real): "
              f"{fmt_pct(v['w_core_motor_frac_of_total'])} of total visual weight "
              f"({fmt_pct(v['w_core_motor_frac_of_real'])} of real-m2 visual weight)")
        top_str = ", ".join(f"{t}({sc[:2]})" for t, sc, _, _ in v["top_m1"][:10])
        print(f"    top visual m1 relays     : {top_str}")

    # 4. Modality -> m1 -> real m2(actuator) reachability table (top-32 and dense)
    print(f"\n4. MODALITY -> M1 -> REAL M2(ACTUATOR) REACHABILITY (top-{EDGE_K} pruning, non-untyped)")
    for r in reports:
        ar = r["act_real_counts"]
        at = r["act_total_counts"]
        hdr = "  ".join(f"{a}({ar[a]})".rjust(11) for a in ACTUATOR_NAMES)
        print(f"\n  [{r['name']}] actuator real drivers: "
              + ", ".join(f"{a}={ar[a]}/{at[a]}" for a in ACTUATOR_NAMES))
        print(f"    {'modality':30s} {'m1':>4s} {'m2(d)':>6s} {'m2(32)':>6s}  {hdr}")
        print("    " + "-" * (49 + 13 * len(ACTUATOR_NAMES)))
        for cname in r["channels"]:
            mr = r["mod_reach"][cname]
            mark = "*" if cname == "visual" else " "
            cols = "  ".join(f"{mr['act_top32'][a]:>4d}/{ar[a]:<4d}  " for a in ACTUATOR_NAMES)
            print(f"   {mark}{cname:30s} {mr['m1_count']:4d} {mr['m2_real_dense']:6d} {mr['m2_real_top32']:6d}  {cols}")
        sar = r["sensory_any_reach"]
        cols_any = "  ".join(f"{sar['act_top32'][a]:>4d}/{ar[a]:<4d}  " for a in ACTUATOR_NAMES)
        print("    " + "-" * (49 + 13 * len(ACTUATOR_NAMES)))
        print(f"    {'[any sensory]':30s} {sar['m1_count']:4d} {sar['m2_real_dense']:6d} {sar['m2_real_top32']:6d}  {cols_any}")
        vis_d = r["visual"]["act_dense"]
        print("    visual dense actuator reach : "
              + ", ".join(f"{a}={vis_d[a]}/{ar[a]}" for a in ACTUATOR_NAMES))

    # 5. Edge density, degrees & spectral metrics
    print(f"\n5. GRAPH DENSITY, DEGREE QUANTILES, TOP-{EDGE_K} RETENTION & SPECTRAL RANK (SVD)")
    for r in reports:
        e = r["edges"]
        deg = r["degrees"]
        print(f"  [{r['name']}]")
        print(f"    W_m1_m2 edges : dense={e['dense_nnz']:,} / {r['k1']*r['k2']:,} ({fmt_pct(e['dense_density'])}), "
              f"top-{EDGE_K}={e['top32_nnz']:,} ({fmt_pct(e['top32_density'])}, "
              f"true kept weight={fmt_pct(e['true_kept_frac'])})")
        print(f"    active nodes  : m1 with out={e['m1_with_out']}/{r['k1']}, "
              f"m2 with in={e['m2_with_in_dense']}/{r['k2']} dense / {e['m2_with_in_top32']}/{r['k2']} top-{EDGE_K}")
        print(f"    m1 out-deg    : dense [{fmt_quantiles(deg['m1_out_dense'])}]")
        print(f"                    top32 [{fmt_quantiles(deg['m1_out_top32'])}]")
        print(f"    m2 in-deg     : dense [{fmt_quantiles(deg['m2_in_dense'])}]")
        print(f"                    top32 [{fmt_quantiles(deg['m2_in_top32'])}]")
        for mname in (
            "W_sens_m1",
            "Ws_26obs",
            "W_m1_m2",
            "W_m1_m2_top32",
            "W_m2_motor",
            "W_m1_motor_signed",
            "W_end_to_end_signed",
            "W_end_to_end_top32_signed",
        ):
            st = r["svd"][mname]
            if st["erank"] is not None:
                print(
                    f"    SVD {mname:25s}: s1={st['sigma_max']:6.2f}  "
                    f"erank={st['erank']:6.2f}  erank_sq={st['erank_sq']:6.2f}  "
                    f"PR={st['participation_ratio']:6.2f}  top5={fmt_sv(st['top5'])}"
                )
            else:
                print(f"    SVD {mname:25s}: (install numpy for SVD)")

    # 6. Motor domain coverage & bilateral breakdown
    print("\n6. MOTOR DOMAIN COVERAGE & BILATERAL SUMMARY (REAL NON-UNTYPED M2 DRIVERS)")
    for r in reports:
        dstr = "  ".join(f"{d}:{r['dom_m2_real'][d]}" for d in r["domains"])
        print(f"  [{r['name']}] {dstr}")
        mc = r["meta"].get("motor_coupling_summary")
        if mc:
            print(f"    direct syn={mc['direct_synapses']:,.0f} | "
                  f"2-hop premotor eff-syn={mc['premotor_2hop_eff_synapses']:,.0f}")
            print(f"    direct m2 by domain     : {mc['direct_m2_by_domain']}")
            print(f"    2-hop premotor m2 domain: {mc['premotor_2hop_m2_by_domain']}")
        bil = r["bilateral"]
        if bil["vp_to_dn_ipsi_frac"] is not None:
            print(
                f"    bilateral ipsi/contra   : "
                f"VP->DN {fmt_pct(bil['vp_to_dn_ipsi_frac'])} ipsi / {fmt_pct(bil['vp_to_dn_contra_frac'])} contra, "
                f"DN->motor {fmt_pct(bil['dn_to_motor_ipsi_frac'])} ipsi / {fmt_pct(bil['dn_to_motor_contra_frac'])} contra"
            )
        if bil["m1_sides"] is not None:
            print(f"    m1 somaSide breakdown   : {bil['m1_sides']}")
            print(f"    m2 somaSide breakdown   : {bil['m2_sides']}")

    print("\n" + bar)


def format_markdown(reports):
    """Render concise GitHub-Flavored Markdown comparison tables for all audited connectomes."""
    lines = []

    # Table 1: Overview & parameter count
    lines.append("### 1. Overview & Parameter Budget")
    lines.append("")
    lines.append(
        "| Artifact | Builder | Excl. Untyped | Vis. Hops | Premotor | k1 | k2 | nParams | Untyped (m1/m2) | CC-BY 4.0 Citation |"
    )
    lines.append("| --- | --- | --- | ---: | --- | ---: | ---: | ---: | --- | --- |")
    for r in reports:
        m = r["meta"]
        cit = "OK" if r["metadata_check"]["valid"] else "INVALID"
        lines.append(
            f"| `{r['name']}` | {m.get('builder_version', '1.0')} | "
            f"{'yes' if m.get('exclude_untyped', False) else 'no'} | "
            f"{m.get('visual_hops', 1)} | {m.get('premotor_coupling', 'direct')} | "
            f"{r['k1']} | {r['k2']} | {r['nParams']:,} | "
            f"{len(r['m1_untyped'])}/{len(r['m2_untyped'])} | {cit} |"
        )
    lines.append("")

    # Table 2: Visual pathway & actuator reachability
    lines.append(f"### 2. Visual Pathway & Real-DN Actuator Reachability (top-{EDGE_K} / dense)")
    lines.append("")
    lines.append(
        "| Artifact | Vis m1 | VP m1 | Vis -> Untyped | Vis -> Core Motor | Vis DNs (top-32 / dense) | "
        "Pitch | Yaw | Thrust | Grab | Push |"
    )
    lines.append("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for r in reports:
        v = r["visual"]
        ar = r["act_real_counts"]
        vp_cnt = v["m1_sc"].get("visual_projection", 0)
        act_cells = " | ".join(
            f"{v['act_top32'][a]}/{ar[a]} ({v['act_dense'][a]})" for a in ACTUATOR_NAMES
        )
        lines.append(
            f"| `{r['name']}` | {v['m1_count']} | {vp_cnt} | "
            f"{fmt_pct(v['w_untyped_frac'])} | {fmt_pct(v['w_core_motor_frac_of_total'])} | "
            f"{v['m2_real_top32']} / {v['m2_real_dense']} | {act_cells} |"
        )
    lines.append("")

    # Table 3: Graph density, degree quantiles & Dale's Law E/I ratios
    lines.append(f"### 3. Density, Degree Quantiles & Dale's Law E/I Ratios")
    lines.append("")
    lines.append(
        "| Artifact | Dense NNZ (Density) | Top-32 NNZ (Kept Wt) | m1 Out-Deg Dense (med [p25-p75], max) | "
        "m2 In-Deg Top-32 (med [p25-p75], max) | Neuron E:I (m1 / m2) | W12 Wt E:I (dense / top-32) |"
    )
    lines.append("| --- | ---: | ---: | --- | --- | --- | --- |")
    for r in reports:
        e = r["edges"]
        d = r["dale"]
        m1d = r["degrees"]["m1_out_dense"]
        m2s = r["degrees"]["m2_in_top32"]
        lines.append(
            f"| `{r['name']}` | {e['dense_nnz']:,} ({fmt_pct(e['dense_density'])}) | "
            f"{e['top32_nnz']:,} ({fmt_pct(e['true_kept_frac'])}) | "
            f"{m1d['median']:.1f} [{m1d['p25']:.1f}-{m1d['p75']:.1f}], {m1d['max']:.0f} | "
            f"{m2s['median']:.1f} [{m2s['p25']:.1f}-{m2s['p75']:.1f}], {m2s['max']:.0f} | "
            f"{fmt_num(d['m1_ei_neuron_ratio'])} / {fmt_num(d['m2_ei_neuron_ratio'])} | "
            f"{fmt_num(d['w12_dense_ei_weight_ratio'])} / {fmt_num(d['w12_top32_ei_weight_ratio'])} |"
        )
    lines.append("")

    # Table 4: Spectral norm, effective rank & participation ratio
    lines.append("### 4. Spectral Norm, Effective Rank (erank_sq) & Participation Ratio (PR)")
    lines.append("")
    lines.append(
        "| Artifact | W12 s1 / erank_sq / PR | W12(top32) s1 / erank_sq / PR | "
        "W12*W2m (signed) s1 / erank_sq / PR | End-to-End (signed) s1 / erank_sq / PR | "
        "End-to-End(top32) s1 / erank_sq / PR |"
    )
    lines.append("| --- | --- | --- | --- | --- | --- |")

    def fmt_svd_triple(st):
        if st["sigma_max"] is None:
            return "n/a"
        return f"{st['sigma_max']:.2f} / {st['erank_sq']:.2f} / {st['participation_ratio']:.2f}"

    for r in reports:
        s = r["svd"]
        lines.append(
            f"| `{r['name']}` | {fmt_svd_triple(s['W_m1_m2'])} | "
            f"{fmt_svd_triple(s['W_m1_m2_top32'])} | "
            f"{fmt_svd_triple(s['W_m1_motor_signed'])} | "
            f"{fmt_svd_triple(s['W_end_to_end_signed'])} | "
            f"{fmt_svd_triple(s['W_end_to_end_top32_signed'])} |"
        )
    lines.append("")

    # Table 5: Motor domain real drivers & bilateral ipsi fractions
    lines.append("### 5. Real Non-Untyped Motor Domain Drivers & Bilateral Ipsilateral Fractions")
    lines.append("")
    lines.append("| Artifact | wm | fl | hl | ml | ad | nm | hm | xm | VP->DN ipsi | DN->Motor ipsi |")
    lines.append("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for r in reports:
        dm = r["dom_m2_real"]
        bil = r["bilateral"]
        dom_vals = " | ".join(str(dm.get(d, 0)) for d in ("wm", "fl", "hl", "ml", "ad", "nm", "hm", "xm"))
        lines.append(
            f"| `{r['name']}` | {dom_vals} | "
            f"{fmt_pct(bil['vp_to_dn_ipsi_frac'])} | {fmt_pct(bil['dn_to_motor_ipsi_frac'])} |"
        )

    return "\n".join(lines)


def main():
    p = argparse.ArgumentParser(description="Audit and compare MaleCNS brain*.json files.")
    p.add_argument("files", nargs="+", help="One or more brain*.json files to audit/compare")
    p.add_argument(
        "--json",
        dest="json_path",
        metavar="PATH",
        default=None,
        help="Write machine-readable JSON audit report to PATH (use '-' for stdout)",
    )
    p.add_argument(
        "--encoder",
        choices=ENCODERS,
        default=DEFAULT_ENCODER,
        help="Sensory encoder used to construct Ws_26obs (default: tuned, matching src/brain.js)",
    )
    p.add_argument(
        "--markdown",
        action="store_true",
        help="Emit GitHub-Flavored Markdown comparison tables to stdout",
    )
    args = p.parse_args()

    reports = [audit_one(f, encoder=args.encoder) for f in args.files]

    if args.json_path is not None:
        if args.json_path == "-":
            json.dump(reports, sys.stdout, indent=2)
            print()
        else:
            out_dir = os.path.dirname(os.path.abspath(args.json_path))
            if out_dir:
                os.makedirs(out_dir, exist_ok=True)
            with open(args.json_path, "w", encoding="utf-8") as fh:
                json.dump(reports, fh, indent=2)
                fh.write("\n")

    if args.markdown:
        print(format_markdown(reports))
    elif args.json_path is None:
        print_report(reports)


if __name__ == "__main__":
    main()
