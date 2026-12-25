"""Biological and structural audit comparing one or more MaleCNS brain*.json files.

Reproduces src/brain.js's exact EDGE_K=32 sparsification and actuator driver
partitioning (pitch/yaw/thrust as 3 disjoint wm blocks sorted by polarity then
synapse weight; grab=fl; push=hl+ml) so every reachability number matches the
runtime connectome controller.

Usage:
  python tools/audit_brain.py brain.json /path/to/brain-v2.json
"""

import argparse
import collections
import json
import math
import os
import sys

try:
    import numpy as np
except ImportError:
    np = None

EDGE_K = 32
CORE_MOTOR_DOMAINS = ("wm", "fl", "hl", "ml")
UNTYPED_NAMES = {"untyped", "", None}

# Exact mirror of src/brain.js ROUTING for Ws effective-rank check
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


def svd_stats(M):
    """Return (effective_rank, top5_singular_values) using numpy SVD if available."""
    if np is None:
        return None, []
    s = np.linalg.svd(M, compute_uv=False)
    tot = float(s.sum())
    if tot <= 0:
        return 0.0, [0.0] * min(5, len(s))
    p = s / tot
    p = p[p > 0]
    erank = float(np.exp(-np.sum(p * np.log(p))))
    return erank, [float(v) for v in s[:5]]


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


def build_ws(Wsm, channels):
    """Mirror src/brain.js observable -> modality Ws matrix [k1 x OBS_DIM]."""
    if np is None:
        return None
    k1, n_mod = Wsm.shape
    chan_obs = [[] for _ in range(OBS_DIM)]
    for m, cname in enumerate(channels):
        for j in ROUTING.get(cname, []):
            if 0 <= j < OBS_DIM:
                chan_obs[j].append(m)
    Ws = np.zeros((k1, OBS_DIM), dtype=np.float64)
    for j in range(OBS_DIM):
        mods = chan_obs[j]
        if not mods:
            continue
        Ws[:, j] = Wsm[:, mods].sum(axis=1) / math.sqrt(len(mods))
    return Ws


def audit_one(path):
    with open(path) as fh:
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
    m2_untyped = [j for j, n in enumerate(m2) if n.get("type") in UNTYPED_NAMES]
    m1_unclass_sc = sum(1 for n in m1 if not n.get("superclass") or "unclassified" in str(n.get("superclass")))
    m2_unclass_sc = sum(1 for n in m2 if not n.get("superclass") or "unclassified" in str(n.get("superclass")))
    real_m2_set = {j for j in range(k2) if j not in m2_untyped}

    # Superclass breakdowns
    m1_sc = collections.Counter(n.get("superclass") or "None" for n in m1)
    m2_sc = collections.Counter(n.get("superclass") or "None" for n in m2)

    # Polarity split
    m1_exc = sum(1 for n in m1 if n["sign"] >= 0)
    m1_inh = k1 - m1_exc
    m2_exc = sum(1 for n in m2 if n["sign"] >= 0)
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

    # Dense vs top-32 stats
    if np is not None:
        dense_edges = int((W12 > 0).sum())
        sp_edges = int((W12_sp > 0).sum())
        dense_sum = float(W12.sum())
        sp_sum = float(W12_sp.sum())
        m1_with_out = int((W12 > 0).any(axis=1).sum())
        m2_with_in_dense = int((W12 > 0).any(axis=0).sum())
        m2_with_in_sp = int((W12_sp > 0).any(axis=0).sum())
    else:
        dense_edges = sum(1 for i in range(k1) for j in range(k2) if W12[i][j] > 0)
        sp_edges = sum(1 for i in range(k1) for j in range(k2) if W12_sp[i][j] > 0)
        dense_sum = sum(W12[i][j] for i in range(k1) for j in range(k2))
        sp_sum = sum(W12_sp[i][j] for i in range(k1) for j in range(k2))
        m1_with_out = sum(1 for i in range(k1) if any(W12[i][j] > 0 for j in range(k2)))
        m2_with_in_dense = sum(1 for j in range(k2) if any(W12[i][j] > 0 for i in range(k1)))
        m2_with_in_sp = sum(1 for j in range(k2) if any(W12_sp[i][j] > 0 for i in range(k1)))

    true_kept_frac = sp_sum / dense_sum if dense_sum > 0 else 0.0

    # Actuators
    actuators = build_actuators(m2, W2m, domains)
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
    for ci, cname in enumerate(channels):
        m1_c = col_pos(Wsm, ci)
        reached_dense = set()
        reached_sp = set()
        for i in m1_c:
            for j in row_pos(W12, i):
                if j in real_m2_set:
                    reached_dense.add(j)
            for j in row_pos(W12_sp, i):
                if j in real_m2_set:
                    reached_sp.add(j)
        mod_reach[cname] = {
            "m1_count": len(m1_c),
            "m2_real_dense": len(reached_dense),
            "m2_real_top32": len(reached_sp),
            "act_top32": {name: len(reached_sp & act_real_sets[name]) for name, _, _ in actuators},
            "act_dense": {name: len(reached_dense & act_real_sets[name]) for name, _, _ in actuators},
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

    # Effective ranks & singular values
    er_sm, sv_sm = svd_stats(Wsm)
    er_12, sv_12 = svd_stats(W12)
    er_2m, sv_2m = svd_stats(W2m)
    Ws = build_ws(Wsm, channels)
    er_ws, sv_ws = svd_stats(Ws) if Ws is not None else (None, [])

    # Per-domain m2 counts (real non-untyped)
    dom_m2_real = {
        d: sum(1 for j in real_m2_set if mat_val(W2m, j, dom_col[d]) > 0)
        for d in domains
    }

    return {
        "path": path,
        "name": os.path.basename(path),
        "meta": meta,
        "k1": k1,
        "k2": k2,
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
        "edges": {
            "dense_nnz": dense_edges,
            "top32_nnz": sp_edges,
            "true_kept_frac": true_kept_frac,
            "m1_with_out": m1_with_out,
            "m2_with_in_dense": m2_with_in_dense,
            "m2_with_in_top32": m2_with_in_sp,
        },
        "visual": {
            "m1_count": len(vis_m1),
            "m1_sc": dict(vis_m1_sc),
            "m2_real_dense": mod_reach["visual"]["m2_real_dense"] if vis_ci >= 0 else 0,
            "m2_real_top32": mod_reach["visual"]["m2_real_top32"] if vis_ci >= 0 else 0,
            "w_total": vis_w_total,
            "w_untyped_frac": vis_w_untyped / vis_w_total if vis_w_total > 0 else 0.0,
            "w_core_motor_frac_of_total": vis_w_core_real / vis_w_total if vis_w_total > 0 else 0.0,
            "w_core_motor_frac_of_real": vis_w_core_real / vis_w_real_total if vis_w_real_total > 0 else 0.0,
            "top_m1": [(t, sc, round(vin, 3), round(vout, 2)) for _, t, sc, vin, vout in vis_top[:12]],
        },
        "act_total_counts": act_total_counts,
        "act_real_counts": act_real_counts,
        "mod_reach": mod_reach,
        "dom_m2_real": dom_m2_real,
        "svd": {
            "W_sens_m1": {"erank": er_sm, "top5": sv_sm},
            "Ws_26obs": {"erank": er_ws, "top5": sv_ws},
            "W_m1_m2": {"erank": er_12, "top5": sv_12},
            "W_m2_motor": {"erank": er_2m, "top5": sv_2m},
        },
    }


def fmt_pct(x):
    return f"{100.0 * x:.1f}%"


def fmt_sv(svs):
    return "[" + ", ".join(f"{v:.2f}" for v in svs) + "]"


def print_report(reports):
    bar = "=" * 96
    print(bar)
    print("MALECNS CONNECTOME AUDIT: " + "  vs  ".join(r["path"] for r in reports))
    print(bar)

    # 1. Overview & untyped check
    print("\n1. OVERVIEW & UNTYPED / UNCLASSIFIED CHECK")
    for r in reports:
        m = r["meta"]
        print(f"  [{r['name']}] builder={m.get('builder_version', '1.0')} | "
              f"exclude_untyped={m.get('exclude_untyped', False)} | "
              f"visual_hops={m.get('visual_hops', 1)} | "
              f"premotor={m.get('premotor_coupling', 'direct')} | "
              f"k1={r['k1']}, k2={r['k2']}")
        print(f"    source : {m.get('source', '?')} ({m.get('license', '?')})")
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
        s1, s2 = r["sign1"], r["sign2"]
        print(f"  [{r['name']}]")
        print(f"    m1 ({r['k1']}): {m1_str}")
        print(f"    m2 ({r['k2']}): {m2_str}")
        print(f"    sign1 : exc={s1['exc']} ({fmt_pct(s1['exc']/r['k1'])}), inh={s1['inh']} ({fmt_pct(s1['inh']/r['k1'])})")
        print(f"    sign2 : exc={s2['exc']} ({fmt_pct(s2['exc']/r['k2'])}), inh={s2['inh']} ({fmt_pct(s2['inh']/r['k2'])})")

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

    # 4. Modality -> m1 -> real m2(actuator) reachability table (top-32, exact src/brain.js split)
    print(f"\n4. MODALITY -> M1 -> REAL M2(ACTUATOR) REACHABILITY (top-{EDGE_K} pruning, non-untyped)")
    act_names = ["pitch", "yaw", "thrust", "grab", "push"]
    for r in reports:
        ar = r["act_real_counts"]
        at = r["act_total_counts"]
        hdr = "  ".join(f"{a}({ar[a]})".rjust(11) for a in act_names)
        print(f"\n  [{r['name']}] actuator real drivers: "
              + ", ".join(f"{a}={ar[a]}/{at[a]}" for a in act_names))
        print(f"    {'modality':30s} {'m1':>4s} {'m2(d)':>6s} {'m2(32)':>6s}  {hdr}")
        print("    " + "-" * (49 + 13 * len(act_names)))
        for cname in r["channels"]:
            mr = r["mod_reach"][cname]
            mark = "*" if cname == "visual" else " "
            cols = "  ".join(f"{mr['act_top32'][a]:>4d}/{ar[a]:<4d}  " for a in act_names)
            print(f"   {mark}{cname:30s} {mr['m1_count']:4d} {mr['m2_real_dense']:6d} {mr['m2_real_top32']:6d}  {cols}")

    # 5. Edge pruning & effective rank
    print(f"\n5. GRAPH DENSITY, TOP-{EDGE_K} WEIGHT RETENTION & EFFECTIVE RANK (SVD)")
    for r in reports:
        e = r["edges"]
        print(f"  [{r['name']}]")
        print(f"    W_m1_m2 edges : dense={e['dense_nnz']:,} / {r['k1']*r['k2']:,}, "
              f"top-{EDGE_K}={e['top32_nnz']:,} (true kept weight={fmt_pct(e['true_kept_frac'])})")
        print(f"    active nodes  : m1 with out={e['m1_with_out']}/{r['k1']}, "
              f"m2 with in={e['m2_with_in_dense']}/{r['k2']} dense / {e['m2_with_in_top32']}/{r['k2']} top-{EDGE_K}")
        for mname in ("W_sens_m1", "Ws_26obs", "W_m1_m2", "W_m2_motor"):
            st = r["svd"][mname]
            if st["erank"] is not None:
                print(f"    SVD {mname:10s}: erank={st['erank']:6.2f}  top5={fmt_sv(st['top5'])}")
            else:
                print(f"    SVD {mname:10s}: (install numpy for SVD)")

    # 6. Motor domain coverage
    print("\n6. MOTOR DOMAIN COVERAGE (REAL NON-UNTYPED M2 DRIVERS)")
    for r in reports:
        dstr = "  ".join(f"{d}:{r['dom_m2_real'][d]}" for d in r["domains"])
        print(f"  [{r['name']}] {dstr}")
        mc = r["meta"].get("motor_coupling_summary")
        if mc:
            print(f"    direct syn={mc['direct_synapses']:,.0f} | "
                  f"2-hop premotor eff-syn={mc['premotor_2hop_eff_synapses']:,.0f}")
            print(f"    direct m2 by domain     : {mc['direct_m2_by_domain']}")
            print(f"    2-hop premotor m2 domain: {mc['premotor_2hop_m2_by_domain']}")
        bs = r["meta"].get("bilateral_summary")
        if bs:
            print(f"    bilateral ipsi frac     : VP->DN={fmt_pct(bs['vp_to_dn_ipsi_frac'])}, "
                  f"DN->motor={fmt_pct(bs['dn_to_motor_ipsi_frac'])}")

    print("\n" + bar)


def main():
    p = argparse.ArgumentParser(description="Audit and compare MaleCNS brain*.json files.")
    p.add_argument("files", nargs="+", help="One or more brain*.json files to audit/compare")
    p.add_argument("--json", action="store_true", help="Emit JSON summary instead of text table")
    args = p.parse_args()

    reports = [audit_one(f) for f in args.files]
    if args.json:
        json.dump(reports, sys.stdout, indent=2)
        print()
    else:
        print_report(reports)


if __name__ == "__main__":
    main()
