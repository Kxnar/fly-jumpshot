"""Unit and synthetic-connectome integration tests for MaleCNS builder & auditor.

Runs cleanly under plain system Python 3 (stdlib only) for GitHub Actions CI.
Full end-to-end Feather round-trip tests against tools/build_brain.py run
automatically whenever numpy and pyarrow are available (e.g. in the project
venv) and skip cleanly when those optional dependencies are absent.
"""

import ast
import importlib.util
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TOOLS_DIR = os.path.join(ROOT, "tools")
BUILD_BRAIN_PY = os.path.join(TOOLS_DIR, "build_brain.py")
AUDIT_BRAIN_PY = os.path.join(TOOLS_DIR, "audit_brain.py")
BRAIN_JSON = os.path.join(ROOT, "brain.json")

if TOOLS_DIR not in sys.path:
    sys.path.insert(0, TOOLS_DIR)

import audit_brain  # noqa: E402

try:
    import numpy as np
    import pyarrow as pa
    import pyarrow.feather as feather
    HAS_NUMPY_PYARROW = True
except ImportError:
    np = None
    pa = None
    feather = None
    HAS_NUMPY_PYARROW = False

HAS_NODE = shutil.which("node") is not None


def _load_build_brain_module():
    spec = importlib.util.spec_from_file_location("build_brain", BUILD_BRAIN_PY)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _write_synthetic_dataset(data_dir, ann_rows, nt_rows, edge_rows):
    """Write annotations, neurotransmitters, and connectome-weights Feather files."""
    ann_cols = {
        "bodyId": pa.array([r[0] for r in ann_rows], type=pa.int64()),
        "type": pa.array([r[1] for r in ann_rows], type=pa.string()),
        "superclass": pa.array([r[2] for r in ann_rows], type=pa.string()),
        "class": pa.array([r[3] for r in ann_rows], type=pa.string()),
        "subclass": pa.array([r[4] for r in ann_rows], type=pa.string()),
        "somaSide": pa.array([r[5] for r in ann_rows], type=pa.string()),
    }
    feather.write_feather(pa.table(ann_cols), os.path.join(data_dir, "annotations.feather"))

    nt_cols = {
        "body": pa.array([r[0] for r in nt_rows], type=pa.int64()),
        "consensus_nt": pa.array([r[1] for r in nt_rows], type=pa.string()),
        "total_nt_predictions": pa.array([r[2] for r in nt_rows], type=pa.float64()),
    }
    feather.write_feather(pa.table(nt_cols), os.path.join(data_dir, "neurotransmitters.feather"))

    edge_cols = {
        "body_pre": pa.array([r[0] for r in edge_rows], type=pa.int64()),
        "body_post": pa.array([r[1] for r in edge_rows], type=pa.int64()),
        "weight": pa.array([r[2] for r in edge_rows], type=pa.int64()),
    }
    feather.write_feather(pa.table(edge_cols), os.path.join(data_dir, "connectome-weights.feather"))


def _run_build_brain(data_dir, out_path, extra_args=()):
    cmd = [
        sys.executable,
        BUILD_BRAIN_PY,
        "--data-dir", data_dir,
        "--out", out_path,
        "--threads", "1",
        *extra_args,
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if res.returncode != 0:
        raise AssertionError(
            f"build_brain.py failed (rc={res.returncode})\nSTDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}"
        )
    with open(out_path, "r", encoding="utf-8") as fh:
        raw_bytes = fh.read()
    return json.loads(raw_bytes), raw_bytes, res.stdout


def _make_synthetic_brain_json(
    *,
    channels,
    motor_domains,
    m1,
    m2,
    w_sens_m1,
    w_m1_m2,
    w_m2_motor,
    meta=None,
):
    k1 = len(m1)
    k2 = len(m2)
    n_ch = len(channels)
    n_dom = len(motor_domains)
    return {
        "meta": meta or {
            "source": "MaleCNS v1.0, Berg et al., Cell 189(18):5504-5526, 2026",
            "url": "https://male-cns.janelia.org/",
            "license": "CC-BY 4.0",
            "builder_version": "2.0",
            "exclude_untyped": True,
            "visual_hops": 3,
            "premotor_coupling": "direct",
            "k1": k1,
            "k2": k2,
        },
        "channels": list(channels),
        "classToChannel": {c: c for c in channels},
        "motorDomains": list(motor_domains),
        "m1": m1,
        "m2": m2,
        "W_sens_m1": {"shape": [k1, n_ch], "data": [float(v) for row in w_sens_m1 for v in row]},
        "W_m1_m2": {"shape": [k1, k2], "data": [float(v) for row in w_m1_m2 for v in row]},
        "W_m2_motor": {"shape": [k2, n_dom], "data": [float(v) for row in w_m2_motor for v in row]},
        "rawSynapses": {"sens_m1": 1000.0, "m1_m2": 500.0, "m2_motor": 250.0},
    }


class TestBuildBrainPureStdlib(unittest.TestCase):
    """Pure-stdlib unit tests that always execute in CI without numpy/pyarrow."""

    def test_builder_constants_and_cli_contract(self):
        with open(BUILD_BRAIN_PY, "r", encoding="utf-8") as fh:
            src = fh.read()
        tree = ast.parse(src, filename=BUILD_BRAIN_PY)

        assigns = {}
        for node in tree.body:
            if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
                try:
                    assigns[node.targets[0].id] = ast.literal_eval(node.value)
                except (ValueError, SyntaxError):
                    pass

        self.assertEqual(assigns["BUILDER_VERSION"], "2.0")
        self.assertIn("acetylcholine", assigns["EXCITATORY"])
        self.assertNotIn("gaba", assigns["EXCITATORY"])
        self.assertNotIn("histamine", assigns["EXCITATORY"])
        self.assertIn("visual", assigns["MODALITIES"])
        self.assertEqual(assigns["MOTOR_DOMAINS"][:4], ["wm", "fl", "hl", "ml"])
        self.assertIn("descending_neuron", assigns["DOWNSTREAM_SC"])

        # Verify expected CLI flags exist in parse_args
        for flag in (
            "--data-dir",
            "--out",
            "--k1",
            "--k2",
            "--exclude-untyped",
            "--two-hop-visual",
            "--visual-hops",
            "--premotor-coupling",
            "--premotor-min-syn",
            "--threads",
        ):
            self.assertIn(flag, src, f"Expected CLI flag {flag} in tools/build_brain.py")

    def test_visual_propagation_cyclic_bound_pure_python(self):
        """3-hop optic-lobe recurrence keeps visual fraction f2 <= 1.0 even with strong cycles."""
        # Nodes: 0=L1 (ol), 1=L2 (ol), 2=VP (visual_projection)
        # Photoreceptor input: L1 gets 100, L2 gets 0, VP gets 0
        vis_1 = [100.0, 0.0, 0.0]
        # Cyclic ol_intrinsic weights: L1->L2=50, L2->L1=500, L2->L2=500, L2->VP=40
        W_ol_all = [
            [0.0, 50.0, 0.0],    # L1 -> [L1, L2, VP]
            [500.0, 500.0, 40.0],  # L2 -> [L1, L2, VP]
        ]
        # Total incoming synapses into each ol_intrinsic node (photoreceptor + ol_intrinsic)
        ol_in_total = [100.0 + 500.0, 50.0 + 500.0]

        # Hop 1 -> 2
        f1 = [vis_1[i] / ol_in_total[i] for i in range(2)]
        self.assertTrue(all(0.0 <= x <= 1.0 for x in f1))
        vis_from_ol1 = [
            sum(f1[o] * W_ol_all[o][dst] for o in range(2))
            for dst in range(3)
        ]
        self.assertEqual(vis_from_ol1[2], 0.0, "2-hop must not reach 3-hop VP")

        # Hop 2 -> 3
        f2 = [
            min(ol_in_total[i], vis_1[i] + vis_from_ol1[i]) / ol_in_total[i]
            for i in range(2)
        ]
        self.assertTrue(all(0.0 <= x <= 1.0 for x in f2))
        sens_eff_vp = vis_1[2] + sum(f2[o] * W_ol_all[o][2] for o in range(2))
        self.assertGreater(sens_eff_vp, 0.0)
        self.assertLessEqual(sens_eff_vp, W_ol_all[1][2] + 1e-12)

    def test_flow_balanced_score_prefers_vp_relays_over_dead_ends(self):
        """sqrt(sens_in * to_m2) ranks visual_projection relays above dead-end lamina cells."""
        # Dead-end lamina cell: massive visual input (10000), zero output to m2 (0)
        # Weak lamina cell: massive visual input (10000), tiny output to m2 (0.1)
        # Visual projection relay: moderate visual input (500), strong output to m2 (200)
        dead_end = math.sqrt(10000.0 * 0.0)
        weak_lamina = math.sqrt(10000.0 * 0.1)
        vp_relay = math.sqrt(500.0 * 200.0)
        self.assertEqual(dead_end, 0.0)
        self.assertGreater(vp_relay, weak_lamina)
        self.assertGreater(vp_relay, dead_end)

    def test_dales_law_weighted_vote_and_tiebreak_pure_python(self):
        """Weighted consensus voting: excitatory >= 0 -> +1, inhibitory < 0 -> -1, unknown -> +1."""
        excitatory = {"acetylcholine", "glutamate", "serotonin", "octopamine", "dopamine"}

        def sign_from_votes(predictions):
            votes = 0.0
            mass = 0.0
            for label, weight in predictions:
                if label is None or label == "unclear" or weight <= 0:
                    continue
                sgn = 1.0 if label in excitatory else -1.0
                votes += sgn * weight
                mass += weight
            if mass <= 0:
                return 1.0
            return 1.0 if votes >= 0 else -1.0

        self.assertEqual(sign_from_votes([("acetylcholine", 50.0)]), 1.0)
        self.assertEqual(sign_from_votes([("glutamate", 25.0)]), 1.0)
        self.assertEqual(sign_from_votes([("gaba", 50.0)]), -1.0)
        self.assertEqual(sign_from_votes([("histamine", 10.0)]), -1.0)
        self.assertEqual(sign_from_votes([("gaba", 80.0), ("acetylcholine", 20.0)]), -1.0)
        self.assertEqual(sign_from_votes([("acetylcholine", 50.0), ("gaba", 50.0)]), 1.0)
        self.assertEqual(sign_from_votes([("unclear", 999.0), (None, 50.0)]), 1.0)
        self.assertEqual(sign_from_votes([("unclear", 999.0), ("gaba", 5.0)]), -1.0)


class TestAuditBrainSelfTest(unittest.TestCase):
    """Pure-stdlib self-tests for tools/audit_brain.py on synthetic & shipped graphs."""

    def _build_v1_and_v2_fixtures(self, tmpdir):
        channels = ["mechanosensory", "visual"]
        domains = ["wm", "fl", "hl", "ml"]

        # Synthetic v1-buggy graph: m2[0] is 'untyped' absorbing 80% of visual weight
        v1 = _make_synthetic_brain_json(
            channels=channels,
            motor_domains=domains,
            m1=[
                {"type": "Mi1", "superclass": "ol_intrinsic", "sign": 1.0, "w": 100.0},
                {"type": "M_rel", "superclass": "cb_intrinsic", "sign": -1.0, "w": 80.0},
            ],
            m2=[
                {"type": "untyped", "superclass": "unclassified_superclass", "sign": 1.0, "w": 900.0},
                {"type": "DN_wm_1", "superclass": "descending_neuron", "sign": 1.0, "w": 40.0},
                {"type": "DN_fl_1", "superclass": "descending_neuron", "sign": -1.0, "w": 30.0},
                {"type": "DN_hl_1", "superclass": "descending_neuron", "sign": 1.0, "w": 20.0},
            ],
            w_sens_m1=[
                [0.0, 1.0],  # Mi1: visual only
                [1.0, 0.0],  # M_rel: mechanosensory only
            ],
            w_m1_m2=[
                [0.8, 0.2, 0.0, 0.0],  # Mi1 -> untyped(0.8), DN_wm_1(0.2) => 80% leakage!
                [0.5, 0.4, 0.6, 0.7],
            ],
            w_m2_motor=[
                [1.0, 1.0, 1.0, 1.0],  # untyped drives all domains
                [0.9, 0.0, 0.0, 0.0],
                [0.0, 0.8, 0.0, 0.0],
                [0.0, 0.0, 0.7, 0.0],
            ],
            meta={
                "source": "MaleCNS v1.0, Berg et al., Cell 189(18):5504-5526, 2026",
                "license": "CC-BY 4.0",
                "builder_version": "1.0",
                "exclude_untyped": False,
                "visual_hops": 1,
                "premotor_coupling": "direct",
                "k1": 2,
                "k2": 4,
            },
        )

        # Synthetic v2-clean graph: 0 untyped nodes, 36 real DNs so EDGE_K=32 pruning activates
        k2_v2 = 36
        m2_v2 = []
        w_m2_motor_v2 = []
        for j in range(k2_v2):
            sign = 1.0 if j % 3 != 0 else -1.0
            m2_v2.append({
                "type": f"DN_{j:02d}",
                "superclass": "descending_neuron",
                "sign": sign,
                "w": float(k2_v2 - j),
            })
            # First 12 drive wm, next 12 drive fl, last 12 drive hl/ml
            if j < 12:
                w_m2_motor_v2.append([round(1.0 - 0.05 * j, 4), 0.0, 0.0, 0.0])
            elif j < 24:
                w_m2_motor_v2.append([0.0, round(1.0 - 0.05 * (j - 12), 4), 0.0, 0.0])
            else:
                w_m2_motor_v2.append([0.0, 0.0, round(1.0 - 0.05 * (j - 24), 4), 0.2])

        # Visual m1 connects to all 36 DNs with strictly descending weights (0.99 down to 0.01)
        vis_row = [round(1.0 - (j + 1) * 0.02, 4) for j in range(k2_v2)]
        mech_row = [0.5 if j % 2 == 0 else 0.0 for j in range(k2_v2)]

        v2 = _make_synthetic_brain_json(
            channels=channels,
            motor_domains=domains,
            m1=[
                {"type": "LC4", "superclass": "visual_projection", "sign": 1.0, "w": 200.0},
                {"type": "LPLC2", "superclass": "visual_projection", "sign": -1.0, "w": 150.0},
                {"type": "AN_1", "superclass": "ascending_neuron", "sign": 1.0, "w": 120.0},
            ],
            m2=m2_v2,
            w_sens_m1=[
                [0.0, 1.0],
                [0.0, 0.8],
                [1.0, 0.0],
            ],
            w_m1_m2=[
                vis_row,                             # 36 dense targets -> 32 kept under EDGE_K=32
                [0.4 if j < 6 else 0.0 for j in range(k2_v2)],
                mech_row,
            ],
            w_m2_motor=w_m2_motor_v2,
        )

        v1_path = os.path.join(tmpdir, "v1_buggy.json")
        v2_path = os.path.join(tmpdir, "v2_clean.json")
        with open(v1_path, "w", encoding="utf-8") as fh:
            json.dump(v1, fh)
        with open(v2_path, "w", encoding="utf-8") as fh:
            json.dump(v2, fh)
        return v1_path, v2_path

    def test_v1_vs_v2_untyped_leakage_and_visual_reachability(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            v1_path, v2_path = self._build_v1_and_v2_fixtures(tmpdir)
            r1 = audit_brain.audit_one(v1_path)
            r2 = audit_brain.audit_one(v2_path)

            # v1 assertions
            self.assertEqual(r1["m1_untyped"], [])
            self.assertEqual(r1["m2_untyped"], [0])
            self.assertAlmostEqual(r1["visual"]["w_untyped_frac"], 0.8, places=6)
            self.assertEqual(r1["visual"]["m2_real_dense"], 1)
            self.assertEqual(r1["visual"]["m2_real_top32"], 1)
            self.assertEqual(r1["act_total_counts"]["pitch"], 1)
            self.assertEqual(r1["act_real_counts"]["grab"], 1)
            self.assertEqual(r1["act_total_counts"]["grab"], 2)  # untyped + DN_fl_1

            # v2 assertions
            self.assertEqual(r2["m1_untyped"], [])
            self.assertEqual(r2["m2_untyped"], [])
            self.assertAlmostEqual(r2["visual"]["w_untyped_frac"], 0.0, places=9)
            self.assertEqual(r2["visual"]["m2_real_dense"], 36)
            self.assertEqual(r2["visual"]["m2_real_top32"], 32)
            # Top-32 keeps indices 0..31: all 12 wm (4 pitch, 4 yaw, 4 thrust), all 12 fl (grab), 8 of 12 hl/ml (push)
            vis_act_top32 = r2["mod_reach"]["visual"]["act_top32"]
            self.assertEqual(vis_act_top32["pitch"], 4)
            self.assertEqual(vis_act_top32["yaw"], 4)
            self.assertEqual(vis_act_top32["thrust"], 4)
            self.assertEqual(vis_act_top32["grab"], 12)
            self.assertEqual(vis_act_top32["push"], 8)
            vis_act_dense = r2["mod_reach"]["visual"]["act_dense"]
            self.assertEqual(vis_act_dense["push"], 12)

    def test_topk_sparsify_cap_and_stable_tiebreak(self):
        # 40 columns: columns 0..39 have equal weight 0.5 except col 39 has 0.9
        row = [0.5] * 39 + [0.9]
        W = audit_brain.reshape_2d({"shape": [1, 40], "data": row})
        W_sp = audit_brain.topk_sparsify(W, k=32)
        if np is not None:
            kept = [int(j) for j in np.where(W_sp[0] > 0)[0]]
        else:
            kept = [j for j, v in enumerate(W_sp[0]) if v > 0]
        self.assertEqual(len(kept), 32)
        # Col 39 (0.9) plus first 31 tied columns (0..30) by stable tie-break
        self.assertEqual(kept, list(range(31)) + [39])

    def test_actuator_partitioning_matches_brain_js(self):
        # 6 wm neurons: 3 excitatory (+1) and 3 inhibitory (-1) with distinct weights
        m2 = [
            {"type": "D0", "sign": -1.0},
            {"type": "D1", "sign": 1.0},
            {"type": "D2", "sign": -1.0},
            {"type": "D3", "sign": 1.0},
            {"type": "D4", "sign": 1.0},
            {"type": "D5", "sign": -1.0},
        ]
        # Columns: wm, fl, hl, ml
        w2m_data = [
            0.9, 0.0, 0.0, 0.0,  # D0: inh, wm=0.9
            0.3, 0.5, 0.0, 0.0,  # D1: exc, wm=0.3, fl=0.5
            0.2, 0.0, 0.4, 0.0,  # D2: inh, wm=0.2, hl=0.4
            0.8, 0.0, 0.0, 0.0,  # D3: exc, wm=0.8
            0.6, 0.0, 0.0, 0.7,  # D4: exc, wm=0.6, ml=0.7
            0.5, 0.2, 0.0, 0.0,  # D5: inh, wm=0.5, fl=0.2
        ]
        W2m = audit_brain.reshape_2d({"shape": [6, 4], "data": w2m_data})
        acts = {name: js for name, _, js in audit_brain.build_actuators(m2, W2m, ["wm", "fl", "hl", "ml"])}
        # Sorted wm order: exc desc (D3=0.8, D4=0.6, D1=0.3), then inh desc (D0=0.9, D5=0.5, D2=0.2)
        self.assertEqual(acts["pitch"], [3, 4])
        self.assertEqual(acts["yaw"], [1, 0])
        self.assertEqual(acts["thrust"], [5, 2])
        self.assertEqual(acts["grab"], [1, 5])
        self.assertEqual(acts["push"], [2, 4])

    def test_audit_cli_json_and_markdown_exports(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            v1_path, v2_path = self._build_v1_and_v2_fixtures(tmpdir)

            # 1. --json - writes JSON to stdout
            res_stdout = subprocess.run(
                [sys.executable, AUDIT_BRAIN_PY, "--json", "-", v1_path, v2_path],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(res_stdout.returncode, 0, msg=res_stdout.stderr)
            payload = json.loads(res_stdout.stdout)
            self.assertIsInstance(payload, list)
            self.assertEqual(len(payload), 2)
            for rep in payload:
                for key in (
                    "path", "name", "meta", "metadata_check", "k1", "k2", "nParams",
                    "channels", "domains", "m1_untyped", "m2_untyped", "sign1", "sign2",
                    "dale", "edges", "degrees", "visual", "sensory_any_reach",
                    "act_real_counts", "mod_reach", "dom_m2_real", "bilateral", "svd",
                ):
                    self.assertIn(key, rep)
                self.assertTrue(rep["metadata_check"]["valid"])
                self.assertIn("dense_density", rep["edges"])
                self.assertIn("top32_density", rep["edges"])
                for deg_key in ("m1_out_dense", "m1_out_top32", "m2_in_dense", "m2_in_top32"):
                    for qk in ("min", "p25", "median", "p75", "max", "mean"):
                        self.assertIn(qk, rep["degrees"][deg_key])

            # 2. --json <file> --markdown writes JSON file and prints Markdown tables to stdout
            out_json = os.path.join(tmpdir, "sub", "audit_summary.json")
            res_both = subprocess.run(
                [sys.executable, AUDIT_BRAIN_PY, "--json", out_json, "--markdown", v1_path, v2_path],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(res_both.returncode, 0, msg=res_both.stderr)
            self.assertTrue(os.path.isfile(out_json))
            with open(out_json, "r", encoding="utf-8") as fh:
                file_payload = json.load(fh)
            self.assertEqual(len(file_payload), 2)
            self.assertIn("### 1. Overview & Parameter Budget", res_both.stdout)
            self.assertIn("### 4. Spectral Norm, Effective Rank", res_both.stdout)
            self.assertIn("`v1_buggy.json`", res_both.stdout)
            self.assertIn("`v2_clean.json`", res_both.stdout)

    def test_audit_quantiles_dale_ratios_and_metadata_validation(self):
        q = audit_brain.quantiles_summary([10, 20, 30, 40, 50])
        self.assertEqual(q["min"], 10.0)
        self.assertEqual(q["p25"], 20.0)
        self.assertEqual(q["median"], 30.0)
        self.assertEqual(q["p75"], 40.0)
        self.assertEqual(q["max"], 50.0)
        self.assertEqual(q["mean"], 30.0)

        bad_meta = audit_brain.validate_metadata({"source": "unknown", "license": "MIT"})
        self.assertFalse(bad_meta["valid"])
        self.assertEqual(len(bad_meta["issues"]), 3)

        good_meta = audit_brain.validate_metadata({
            "source": "MaleCNS v1.0, Berg et al., Cell 189(18):5504-5526, 2026",
            "license": "CC-BY 4.0",
        })
        self.assertTrue(good_meta["valid"])
        self.assertEqual(good_meta["issues"], [])

        with tempfile.TemporaryDirectory() as tmpdir:
            v1_path, _ = self._build_v1_and_v2_fixtures(tmpdir)
            r1 = audit_brain.audit_one(v1_path)
            # In v1_buggy: m1[0] is exc (row sum 1.0), m1[1] is inh (row sum 2.2)
            self.assertAlmostEqual(r1["dale"]["w12_dense_exc_weight"], 1.0, places=6)
            self.assertAlmostEqual(r1["dale"]["w12_dense_inh_weight"], 2.2, places=6)
            self.assertAlmostEqual(r1["dale"]["w12_dense_ei_weight_ratio"], 1.0 / 2.2, places=6)
            # Exact nParams formula: 26 + 2*k1 + 2*k2 + sum(act lens) + 2*5
            expected_nparams = 26 + 2 * 2 + 2 * 4 + sum(r1["act_total_counts"].values()) + 10
            self.assertEqual(r1["nParams"], expected_nparams)

    def test_svd_erank_sq_and_participation_ratio_math(self):
        if np is None:
            st = audit_brain.svd_stats(None)
            self.assertIsNone(st["erank_sq"])
            self.assertIsNone(st["participation_ratio"])
            return
        # Diagonal matrix with singular values [2, 2, 0] -> s^2 = [4, 4, 0]
        # p2 = [0.5, 0.5] -> erank_sq = exp(ln 2) = 2.0; PR = (8^2) / (16 + 16) = 2.0
        M = np.diag([2.0, 2.0, 0.0])
        st = audit_brain.svd_stats(M)
        self.assertAlmostEqual(st["sigma_max"], 2.0, places=9)
        self.assertAlmostEqual(st["erank"], 2.0, places=9)
        self.assertAlmostEqual(st["erank_sq"], 2.0, places=9)
        self.assertAlmostEqual(st["participation_ratio"], 2.0, places=9)

    def test_audit_shipped_brain_json(self):
        if not os.path.exists(BRAIN_JSON):
            self.skipTest("brain.json not present")
        rep = audit_brain.audit_one(BRAIN_JSON)
        self.assertEqual(rep["k1"], 256)
        self.assertEqual(rep["k2"], 512)
        self.assertTrue(rep["metadata_check"]["valid"])
        self.assertEqual(rep["m1_untyped"], [])
        self.assertEqual(rep["m2_untyped"], [])
        self.assertGreaterEqual(rep["visual"]["m2_real_top32"], 200)
        if HAS_NODE:
            js_code = (
                "import { readFileSync } from 'node:fs';"
                "import { compileBrain } from './src/brain.js';"
                "const b = compileBrain(JSON.parse(readFileSync('brain.json', 'utf8')));"
                "console.log(b.nParams);"
            )
            res = subprocess.run(
                ["node", "--input-type=module", "-e", js_code],
                cwd=ROOT,
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(res.returncode, 0, msg=res.stderr)
            self.assertEqual(rep["nParams"], int(res.stdout.strip()))


@unittest.skipUnless(HAS_NUMPY_PYARROW, "requires numpy and pyarrow")
class TestBuildBrainSyntheticEndToEnd(unittest.TestCase):
    """End-to-end synthetic Feather tests executing tools/build_brain.py."""

    def test_untyped_exclusion_eliminates_mega_hub(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            # Non-dense bodyIds with null and empty `type` forming a huge mega-hub
            ann_rows = [
                # Sensory
                (10001, "R1", "ol_sensory", "visual", "photoreceptor", "L"),
                (10002, "M_sens", "sensory", "mechanosensory", "bristle", "L"),
                # Optic lobe + VP + CB relays
                (20001, "OL_1", "ol_intrinsic", "OL", "lamina", "L"),
                (20002, "LC4", "visual_projection", "VPN", "LC", "L"),
                (20003, "CB_1", "cb_intrinsic", "CB", "interneuron", "L"),
                # Untyped bodies (null and empty string) forming a massive mega-hub
                (30001, None, "descending_neuron", "DN", "dn_sub", "L"),
                (30002, "", "descending_neuron", "DN", "dn_sub", "R"),
                (30003, None, "cb_intrinsic", "CB", "interneuron", "L"),
                (30004, "", "cb_intrinsic", "CB", "interneuron", "R"),
                # Real typed DNs
                (40001, "DN_wm", "descending_neuron", "DN", "dn_sub", "L"),
                (40002, "DN_fl", "descending_neuron", "DN", "dn_sub", "L"),
                (40003, "DN_hl", "descending_neuron", "DN", "dn_sub", "L"),
                (40004, "DN_ml", "descending_neuron", "DN", "dn_sub", "L"),
                # VNC intrinsic (present in MaleCNS schema) and VNC motor neurons
                (49001, "VI_stub", "vnc_intrinsic", "VI", "vi", "L"),
                (50001, "MN_wm", "vnc_motor", "MN", "wm", "L"),
                (50002, "MN_fl", "vnc_motor", "MN", "fl", "L"),
                (50003, "MN_hl", "vnc_motor", "MN", "hl", "L"),
                (50004, "MN_ml", "vnc_motor", "MN", "ml", "L"),
            ]
            nt_rows = [
                (20002, "acetylcholine", 100.0),
                (20003, "gaba", 100.0),
                (40001, "acetylcholine", 100.0),
                (40002, "gaba", 100.0),
                (40003, "acetylcholine", 100.0),
                (40004, "acetylcholine", 100.0),
            ]
            edge_rows = [
                # Visual pathway: R1 -> OL_1 -> LC4 -> DN_wm/DN_fl
                (10001, 20001, 200),
                (20001, 20002, 150),
                (20002, 40001, 80),
                (20002, 40002, 60),
                # Mechanosensory pathway: M_sens -> CB_1 -> DN_hl/DN_ml
                (10002, 20003, 180),
                (20003, 40003, 70),
                (20003, 40004, 50),
                # Massive untyped mega-hub absorbing visual and projecting to all motors
                (10001, 30003, 5000),
                (20002, 30001, 10000),
                (20003, 30002, 8000),
                (30003, 30001, 9000),
                (30001, 50001, 5000),
                (30001, 50002, 5000),
                (30002, 50003, 5000),
                (30002, 50004, 5000),
                # Real DN -> motor edges
                (40001, 50001, 120),
                (40002, 50002, 110),
                (40003, 50003, 100),
                (40004, 50004, 90),
            ]
            _write_synthetic_dataset(tmpdir, ann_rows, nt_rows, edge_rows)

            out_inc = os.path.join(tmpdir, "with_untyped.json")
            out_exc = os.path.join(tmpdir, "no_untyped.json")

            raw_inc, _, _ = _run_build_brain(
                tmpdir, out_inc, ["--no-exclude-untyped", "--visual-hops", "3", "--k1", "8", "--k2", "8"]
            )
            raw_exc, _, _ = _run_build_brain(
                tmpdir, out_exc, ["--exclude-untyped", "--visual-hops", "3", "--k1", "8", "--k2", "8"]
            )

            rep_inc = audit_brain.audit_one(out_inc)
            rep_exc = audit_brain.audit_one(out_exc)

            # With untyped included: untyped mega-hub contaminates m2 and steals visual weight
            self.assertEqual(len(rep_inc["m2_untyped"]), 1)
            self.assertGreater(rep_inc["visual"]["w_untyped_frac"], 0.3)

            # With untyped excluded: 0 untyped nodes, 0.0% visual weight leakage, typed pathways intact
            self.assertTrue(raw_exc["meta"]["exclude_untyped"])
            self.assertEqual(raw_exc["meta"]["neurons_untyped_excluded"], 4)
            self.assertEqual(rep_exc["m1_untyped"], [])
            self.assertEqual(rep_exc["m2_untyped"], [])
            self.assertEqual(rep_exc["visual"]["w_untyped_frac"], 0.0)
            self.assertGreaterEqual(rep_exc["visual"]["m2_real_dense"], 2)
            m1_types = {n["type"] for n in raw_exc["m1"]}
            self.assertIn("LC4", m1_types)
            self.assertNotIn("untyped", m1_types)
            self.assertNotIn("untyped", {n["type"] for n in raw_exc["m2"]})

    def test_multihop_optic_lobe_propagation_and_cycle_bound(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            ann_rows = [
                # Sensory
                (1001, "R_vis", "ol_sensory", "visual", "photoreceptor", "L"),
                (1002, "M_sens", "sensory", "mechanosensory", "bristle", "L"),
                # Optic lobe intrinsic layers (L1, L2 with strong cycle, plus dead-end L_dead)
                (2001, "OL_L1", "ol_intrinsic", "OL", "lamina", "L"),
                (2002, "OL_L2", "ol_intrinsic", "OL", "medulla", "L"),
                (2003, "OL_dead", "ol_intrinsic", "OL", "lamina", "L"),
                # Visual projection neurons at 2-hop (from L1) and 3-hop (from L2)
                (3001, "VP_2hop", "visual_projection", "VPN", "LC", "L"),
                (3002, "VP_3hop", "visual_projection", "VPN", "LPLC", "L"),
                # Mechanosensory relay
                (3003, "CB_mech", "cb_intrinsic", "CB", "interneuron", "L"),
                # DNs
                (4001, "DN_wm", "descending_neuron", "DN", "dn", "L"),
                (4002, "DN_fl", "descending_neuron", "DN", "dn", "L"),
                # VNC intrinsic (present in MaleCNS schema) and motors
                (4901, "VI_stub", "vnc_intrinsic", "VI", "vi", "L"),
                (5001, "MN_wm", "vnc_motor", "MN", "wm", "L"),
                (5002, "MN_fl", "vnc_motor", "MN", "fl", "L"),
            ]
            nt_rows = [
                (3001, "acetylcholine", 50.0),
                (3002, "acetylcholine", 50.0),
                (3003, "gaba", 50.0),
                (4001, "acetylcholine", 50.0),
                (4002, "acetylcholine", 50.0),
            ]
            vp3_in_from_l2 = 60
            edge_rows = [
                # Photoreceptor -> L1 and dead-end L_dead
                (1001, 2001, 100),
                (1001, 2003, 5000),  # huge visual input into dead-end lamina cell
                # L1 -> L2 + strong cyclic L2 <-> L1 and L2 -> L2 self-loop
                (2001, 2002, 80),
                (2002, 2001, 400),
                (2002, 2002, 400),
                # L1 -> VP_2hop (2 hops), L2 -> VP_3hop (3 hops)
                (2001, 3001, 70),
                (2002, 3002, vp3_in_from_l2),
                # VP relays -> DNs
                (3001, 4001, 90),
                (3002, 4001, 85),
                (3002, 4002, 75),
                # Mechanosensory -> CB_mech -> DN_fl
                (1002, 3003, 120),
                (3003, 4002, 80),
                # DNs -> motors
                (4001, 5001, 150),
                (4002, 5002, 130),
            ]
            _write_synthetic_dataset(tmpdir, ann_rows, nt_rows, edge_rows)

            out_1 = os.path.join(tmpdir, "hop1.json")
            out_2 = os.path.join(tmpdir, "hop2.json")
            out_3 = os.path.join(tmpdir, "hop3.json")

            raw1, _, _ = _run_build_brain(tmpdir, out_1, ["--no-two-hop-visual", "--k1", "8", "--k2", "8"])
            raw2, _, _ = _run_build_brain(tmpdir, out_2, ["--visual-hops", "2", "--k1", "8", "--k2", "8"])
            raw3, _, _ = _run_build_brain(tmpdir, out_3, ["--visual-hops", "3", "--k1", "8", "--k2", "8"])

            def vis_input_map(raw):
                vis_col = raw["channels"].index("visual")
                W = np.asarray(raw["W_sens_m1"]["data"]).reshape(raw["W_sens_m1"]["shape"])
                return {n["type"]: float(W[i, vis_col]) for i, n in enumerate(raw["m1"])}

            # 1-hop misses both visual_projection relays (reproducing the v1 bug!)
            v1_map = vis_input_map(raw1)
            self.assertEqual(v1_map.get("VP_2hop", 0.0), 0.0)
            self.assertEqual(v1_map.get("VP_3hop", 0.0), 0.0)

            # 2-hop activates VP_2hop but still misses 3-hop VP_3hop
            v2_map = vis_input_map(raw2)
            self.assertGreater(v2_map.get("VP_2hop", 0.0), 0.0)
            self.assertEqual(v2_map.get("VP_3hop", 0.0), 0.0)

            # 3-hop activates both VP_2hop and VP_3hop, excludes OL_dead, and bounds cyclic propagation
            v3_map = vis_input_map(raw3)
            self.assertGreater(v3_map.get("VP_2hop", 0.0), 0.0)
            self.assertGreater(v3_map.get("VP_3hop", 0.0), 0.0)
            self.assertNotIn("OL_dead", v3_map)

            # Verify no cyclic double-counting: raw effective visual input into VP_3hop <= vp3_in_from_l2
            vp3_entry = next(n for n in raw3["m1"] if n["type"] == "VP_3hop")
            self.assertGreater(vp3_entry["w"], 0.0)
            self.assertLessEqual(vp3_entry["w"], float(vp3_in_from_l2) + 1e-9)

            # Also verify build_brain.select_m1_balanced picks VP relay over dead-end lamina cell
            bb = _load_build_brain_module()
            sens_eff = np.array([
                [10000.0],  # 0: dead-end lamina (huge sens, 0 to_m2)
                [10000.0],  # 1: weak lamina (huge sens, tiny to_m2)
                [500.0],    # 2: VP relay (moderate sens, strong to_m2)
            ], dtype=np.float64)
            to_m2 = np.array([0.0, 0.1, 200.0], dtype=np.float64)
            elig = np.array([True, True, True], dtype=bool)
            picked = bb.select_m1_balanced(sens_eff, elig, to_m2, k1=1)
            self.assertEqual(picked.tolist(), [2])

    def test_dales_law_polarity_and_tiebreaking(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            ann_rows = [
                # Sensory and schema stub superclasses (ol_intrinsic, vnc_intrinsic)
                (10001, "S_vis", "ol_sensory", "visual", "photoreceptor", "L"),
                (10002, "OL_stub", "ol_intrinsic", "OL", "lamina", "L"),
                (10003, "VI_stub", "vnc_intrinsic", "VI", "vi", "L"),
                # m1 candidates testing every polarity rule (including multi-body types & large bodyIds)
                (500001, "T_ach", "visual_projection", "VPN", "LC", "L"),
                (500002, "T_glu", "visual_projection", "VPN", "LC", "L"),
                (500003, "T_gaba", "visual_projection", "VPN", "LC", "L"),
                (500004, "T_hist", "visual_projection", "VPN", "LC", "L"),
                # Multi-body type: weighted majority gaba (80) vs ach (20) -> -1
                (600001, "T_maj_inh", "visual_projection", "VPN", "LC", "L"),
                (600002, "T_maj_inh", "visual_projection", "VPN", "LC", "R"),
                # Multi-body type: exact tie ach (50) vs gaba (50) -> +1
                (700001, "T_tie_exc", "visual_projection", "VPN", "LC", "L"),
                (700002, "T_tie_exc", "visual_projection", "VPN", "LC", "R"),
                # Unknown/unclear only -> defaults to +1
                (800001, "T_unclear", "visual_projection", "VPN", "LC", "L"),
                # m2 DNs: one exc, one inh (gaba + ignored unclear)
                (900000001, "DN_exc", "descending_neuron", "DN", "dn", "L"),
                (900000002, "DN_inh", "descending_neuron", "DN", "dn", "L"),
                (900000003, "DN_inh", "descending_neuron", "DN", "dn", "R"),
                # Motor
                (950000001, "MN_wm", "vnc_motor", "MN", "wm", "L"),
            ]
            nt_rows = [
                (500001, "acetylcholine", 100.0),
                (500002, "glutamate", 100.0),
                (500003, "gaba", 100.0),
                (500004, "histamine", 100.0),
                (600001, "gaba", 80.0),
                (600002, "acetylcholine", 20.0),
                (700001, "acetylcholine", 50.0),
                (700002, "gaba", 50.0),
                (800001, "unclear", 500.0),
                (900000001, "acetylcholine", 120.0),
                (900000002, "gaba", 40.0),
                (900000003, "unclear", 9999.0),
            ]
            edge_rows = []
            for bid in (500001, 500002, 500003, 500004, 600001, 700001, 800001):
                edge_rows.append((10001, bid, 100))
                edge_rows.append((bid, 900000001, 50))
                edge_rows.append((bid, 900000002, 40))
            edge_rows.append((900000001, 950000001, 100))
            edge_rows.append((900000002, 950000001, 90))
            _write_synthetic_dataset(tmpdir, ann_rows, nt_rows, edge_rows)

            out_path = os.path.join(tmpdir, "dale.json")
            raw, _, _ = _run_build_brain(tmpdir, out_path, ["--no-two-hop-visual", "--k1", "16", "--k2", "16"])

            m1_signs = {n["type"]: n["sign"] for n in raw["m1"]}
            m2_signs = {n["type"]: n["sign"] for n in raw["m2"]}

            self.assertEqual(m1_signs["T_ach"], 1.0)
            self.assertEqual(m1_signs["T_glu"], 1.0)
            self.assertEqual(m1_signs["T_gaba"], -1.0)
            self.assertEqual(m1_signs["T_hist"], -1.0)
            self.assertEqual(m1_signs["T_maj_inh"], -1.0)
            self.assertEqual(m1_signs["T_tie_exc"], 1.0)
            self.assertEqual(m1_signs["T_unclear"], 1.0)
            self.assertEqual(m2_signs["DN_exc"], 1.0)
            self.assertEqual(m2_signs["DN_inh"], -1.0)

            # All stored synapse weights must be unsigned in [0, 1]; signs live on nodes
            for mat_key in ("W_sens_m1", "W_m1_m2", "W_m2_motor"):
                vals = raw[mat_key]["data"]
                self.assertTrue(all(0.0 <= v <= 1.0 for v in vals), f"{mat_key} outside [0, 1]")

    def test_topk_determinism_premotor_and_brain_js_compatibility(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            # Build a complete synthetic connectome covering all 11 routed modalities,
            # 36 DNs (> EDGE_K=32), premotor vnc_intrinsic interneurons, and wm/fl/hl/ml.
            modalities = sorted([
                "visual", "olfactory", "chemosensory", "gustatory",
                "thermosensory", "hygrosensory", "mechanosensory",
                "mechanosensory_tactile", "mechanosensory_proprioceptive",
                "mechanosensory_tbc", "unknown_sensory",
            ])
            ann_rows = []
            nt_rows = []
            edge_rows = []

            # Sensory bodies: 100..110
            for idx, mod in enumerate(modalities):
                bid = 100 + idx
                sc = "ol_sensory" if mod == "visual" else "sensory"
                ann_rows.append((bid, f"S_{mod}", sc, mod, "sens_sub", "L"))

            # Optic lobe intrinsic relay for visual: 200
            ann_rows.append((200, "OL_rel", "ol_intrinsic", "OL", "medulla", "L"))
            edge_rows.append((100 + modalities.index("visual"), 200, 300))

            # 12 m1 candidates: 300..311 (1 per modality + 1 extra visual_projection)
            for idx in range(12):
                bid = 300 + idx
                is_vis = (idx == modalities.index("visual") or idx == 11)
                sc = "visual_projection" if is_vis else "cb_intrinsic"
                ann_rows.append((bid, f"M1_{idx:02d}", sc, "VPN" if is_vis else "CB", "sub", "L"))
                nt_rows.append((bid, "gaba" if idx % 3 == 0 else "acetylcholine", 80.0))
                if is_vis:
                    edge_rows.append((200, bid, 120 + idx * 5))
                else:
                    edge_rows.append((100 + idx, bid, 120 + idx * 5))

            # 36 DNs: 400..435 (last DN 435 connects to wm ONLY via vnc_intrinsic premotor!)
            for j in range(36):
                bid = 400 + j
                ann_rows.append((bid, f"DN_{j:02d}", "descending_neuron", "DN", "dn", "L" if j % 2 == 0 else "R"))
                nt_rows.append((bid, "gaba" if j % 4 == 0 else "acetylcholine", 60.0))

            # vnc_intrinsic premotor interneuron: 500
            ann_rows.append((500, "VI_premotor", "vnc_intrinsic", "VI", "vi", "L"))

            # Motor neurons for wm, fl, hl, ml: 600..603
            domains = ["wm", "fl", "hl", "ml"]
            for di, dom in enumerate(domains):
                ann_rows.append((600 + di, f"MN_{dom}", "vnc_motor", "MN", dom, "L"))

            # Connect M1_00..M1_11 to all 36 DNs (dense out-degree 36 > EDGE_K=32)
            for idx in range(12):
                for j in range(36):
                    edge_rows.append((300 + idx, 400 + j, 5 + ((idx * 7 + j * 11) % 50)))

            # Direct DN -> motor for DN_00..DN_34 across wm, fl, hl, ml
            for j in range(35):
                dom_idx = j % 4
                edge_rows.append((400 + j, 600 + dom_idx, 20 + j))
            # DN_35 has NO direct motor edge, only 2-hop premotor DN_35 -> VI_premotor -> MN_wm
            edge_rows.append((435, 500, 100))
            edge_rows.append((500, 600, 200))

            _write_synthetic_dataset(tmpdir, ann_rows, nt_rows, edge_rows)

            out_a = os.path.join(tmpdir, "run_a.json")
            out_b = os.path.join(tmpdir, "run_b.json")
            out_prem = os.path.join(tmpdir, "run_premotor.json")

            raw_a, bytes_a, _ = _run_build_brain(tmpdir, out_a, ["--k1", "11", "--k2", "36", "--visual-hops", "3"])
            _, bytes_b, _ = _run_build_brain(tmpdir, out_b, ["--k1", "11", "--k2", "36", "--visual-hops", "3"])
            raw_prem, _, _ = _run_build_brain(
                tmpdir, out_prem,
                ["--k1", "11", "--k2", "36", "--visual-hops", "3", "--premotor-coupling", "--premotor-min-syn", "5.0"],
            )

            # Bit-for-bit determinism
            self.assertEqual(bytes_a, bytes_b, "build_brain.py output is not bit-for-bit deterministic")

            # Exact dimensions & schema keys
            self.assertEqual(len(raw_a["m1"]), 11)
            self.assertEqual(len(raw_a["m2"]), 36)
            for key in (
                "meta", "channels", "classToChannel", "motorDomains",
                "m1", "m2", "W_sens_m1", "W_m1_m2", "W_m2_motor", "rawSynapses",
            ):
                self.assertIn(key, raw_a)
            self.assertEqual(raw_a["W_sens_m1"]["shape"], [11, 11])
            self.assertEqual(raw_a["W_m1_m2"]["shape"], [11, 36])
            self.assertEqual(raw_a["W_m2_motor"]["shape"], [36, 4])

            # Top-32 pruning invariant
            W12 = audit_brain.reshape_2d(raw_a["W_m1_m2"])
            W12_sp = audit_brain.topk_sparsify(W12, k=32)
            self.assertTrue(np.all((W12 > 0).sum(axis=1) == 36))
            self.assertTrue(np.all((W12_sp > 0).sum(axis=1) == 32))

            # Premotor coupling adds DN_35 -> wm weight only when enabled
            def dn35_wm_weight(raw):
                wm_col = raw["motorDomains"].index("wm")
                idx35 = [i for i, n in enumerate(raw["m2"]) if n["type"] == "DN_35"][0]
                W2m = np.asarray(raw["W_m2_motor"]["data"]).reshape(raw["W_m2_motor"]["shape"])
                return float(W2m[idx35, wm_col])

            self.assertEqual(dn35_wm_weight(raw_a), 0.0)
            self.assertGreater(dn35_wm_weight(raw_prem), 0.0)
            self.assertEqual(raw_prem["meta"]["premotor_coupling"], "direct+2hop_vnc_intrinsic")

            # Verify direct compatibility with src/brain.js when node is available
            if HAS_NODE:
                js_check = (
                    "import { readFileSync } from 'node:fs';"
                    "import { compileBrain, initParams, forward } from './src/brain.js';"
                    "import * as C from './src/config.js';"
                    "const raw = JSON.parse(readFileSync(process.argv[1], 'utf8'));"
                    "const b = compileBrain(raw);"
                    "if (b.warnings.length) { console.error(b.warnings); process.exit(2); }"
                    "for (let i = 0; i < b.k1; i++) {"
                    "  const exp = raw.m1[i].sign < 0 ? -1 : 1;"
                    "  if (b.sign1[i] !== exp) process.exit(3);"
                    "}"
                    "for (let j = 0; j < b.k2; j++) {"
                    "  const exp = raw.m2[j].sign < 0 ? -1 : 1;"
                    "  if (b.sign2[j] !== exp) process.exit(4);"
                    "}"
                    "let s = 12345; const rng = () => ((s = (s * 16807) % 2147483647) / 2147483647);"
                    "const p = initParams(b, rng);"
                    "const obs = Float64Array.from({ length: C.OBS }, (_, i) => Math.sin(i + 1));"
                    "const out = new Float64Array(C.ACT);"
                    "forward(b, p, obs, out);"
                    "const ok = out.every(Number.isFinite) && out[0]>=-1 && out[0]<=1 && out[1]>=-1 && out[1]<=1"
                    " && out[2]>=0 && out[2]<=1 && out[3]>=-1 && out[3]<=1 && out[4]>=0 && out[4]<=1;"
                    "if (!ok) { console.error(out); process.exit(5); }"
                    "console.log(JSON.stringify({ nParams: b.nParams, liveEdges: b.prune.liveEdges }));"
                )
                for path in (out_a, out_prem):
                    res = subprocess.run(
                        ["node", "--input-type=module", "-e", js_check, path],
                        cwd=ROOT,
                        capture_output=True,
                        text=True,
                        check=False,
                    )
                    self.assertEqual(res.returncode, 0, msg=f"src/brain.js rejected {path}: {res.stderr}")


if __name__ == "__main__":
    unittest.main()
