#!/usr/bin/env python3
"""Unit tests for SOTA AdamOrthogonalSPSA, ActiveMirroredCMAES, and C++ header sync."""
from __future__ import annotations

import math
import random
import tempfile
import unittest
from pathlib import Path

import numpy as np

from tune_eval_match.cmaes_tuner import ActiveMirroredCMAES
from tune_eval_match.header_sync import (
    export_patched_header,
    params_from_header,
    parse_ew_from_header,
)
from tune_eval_match.param_config import BLOCKS, bounds, set_active_block, step_c
from tune_eval_match.sota_spsa import AdamOrthogonalSPSA, stochastic_round_clipped

ROOT = Path(__file__).resolve().parents[1]
V11_LAM80_HDR = ROOT / "cpp_engine" / "src" / "v11_headers" / "hce_params_v11_kb_lam80.h"


class TestHeaderSync(unittest.TestCase):
    def test_parse_and_patch_header_roundtrip(self):
        if not V11_LAM80_HDR.is_file():
            self.skipTest("v11_kb_lam80 header not present")
        ew = parse_ew_from_header(V11_LAM80_HDR)
        self.assertEqual(len(ew), 128)
        p = params_from_header(V11_LAM80_HDR, ["KING_DANGER_THRESHOLD", "KING_DANGER_OUT_MG_NUM", "TEMPO_BONUS"])
        self.assertEqual(len(p), 3)

        with tempfile.TemporaryDirectory() as td:
            out_h = Path(td) / "patched.h"
            updated = {
                "KING_DANGER_THRESHOLD": int(p["KING_DANGER_THRESHOLD"]) + 5,
                "TEMPO_BONUS": int(p["TEMPO_BONUS"]) + 2,
            }
            export_patched_header(V11_LAM80_HDR, updated, out_h, banner_note="unit_test")
            raw = out_h.read_bytes()
            self.assertEqual(raw.count(b"\r\r\n"), 0)
            p2 = params_from_header(out_h, ["KING_DANGER_THRESHOLD", "KING_DANGER_OUT_MG_NUM", "TEMPO_BONUS"])
            self.assertEqual(int(p2["KING_DANGER_THRESHOLD"]), updated["KING_DANGER_THRESHOLD"])
            self.assertEqual(int(p2["TEMPO_BONUS"]), updated["TEMPO_BONUS"])
            self.assertEqual(int(p2["KING_DANGER_OUT_MG_NUM"]), int(p["KING_DANGER_OUT_MG_NUM"]))

    def test_coupled_material_guard(self):
        if not V11_LAM80_HDR.is_file():
            self.skipTest("v11_kb_lam80 header not present")
        with tempfile.TemporaryDirectory() as td:
            with self.assertRaises(ValueError):
                export_patched_header(V11_LAM80_HDR, {"MAT_N_MG": 999}, Path(td) / "bad.h")

    def test_new_dynamic_blocks_clean(self):
        self.assertEqual(len(BLOCKS["king_danger_core"]), 22)
        self.assertGreaterEqual(len(BLOCKS["dynamic_non_ks"]), 45)
        self.assertEqual(
            len(BLOCKS["dynamic_all"]),
            len(BLOCKS["king_danger_core"]) + len(BLOCKS["dynamic_non_ks"]),
        )
        # Ensure zero overlap with static material/passed rank tables
        for k in BLOCKS["dynamic_all"]:
            self.assertFalse(k.startswith("MAT_"))
            self.assertFalse(k.startswith("PASSED_RANK"))


class TestAdamOrthogonalSPSA(unittest.TestCase):
    def test_stochastic_rounding_unbiased(self):
        rng = random.Random(123)
        draws = [stochastic_round_clipped(3.3, 0.0, 10.0, rng) for _ in range(4000)]
        self.assertAlmostEqual(sum(draws) / len(draws), 3.3, delta=0.03)

    def test_orthogonal_probe_basis(self):
        names = [f"p{i}" for i in range(8)]
        opt = AdamOrthogonalSPSA(
            names,
            {n: 50.0 for n in names},
            bounds_map={n: (0.0, 100.0) for n in names},
            c_end_map={n: 4.0 for n in names},
            total_pairs=200,
            ortho_probes=True,
            rng=random.Random(7),
        )
        probes = [opt.sample_pair_probe()["delta"] for _ in range(8)]
        dirs = np.array([[pr[n] for n in names] for pr in probes], dtype=np.float64)
        gram = dirs @ dirs.T
        np.testing.assert_allclose(gram, 8.0 * np.eye(8), atol=1e-10)

    def test_noisy_quadratic_convergence_and_resume(self):
        names = [f"p{i}" for i in range(10)]
        target = np.array([15.0, -12.0, 20.0, -8.0, 10.0, -18.0, 14.0, -16.0, 9.0, -11.0])
        opt = AdamOrthogonalSPSA(
            names,
            {n: 0.0 for n in names},
            bounds_map={n: (-50.0, 50.0) for n in names},
            c_end_map={n: 2.0 for n in names},
            total_pairs=400,
            lr=0.25,
            rng=random.Random(99),
        )
        noise_rng = np.random.default_rng(99)

        def eval_pair(tm, tp):
            vm = np.array([tm[n] for n in names], dtype=np.float64)
            vp = np.array([tp[n] for n in names], dtype=np.float64)
            lm = float(np.sum((vm - target) ** 2))
            lp = float(np.sum((vp - target) ** 2))
            diff = (lm - lp) / 400.0
            p_win = 1.0 / (1.0 + math.exp(-max(-10.0, min(10.0, diff))))
            # Simulate 2-game noisy pair outcome in {0, 0.5, 1.0, 1.5, 2.0}
            s = sum(1.0 if noise_rng.random() < p_win else 0.0 for _ in range(2))
            return s

        init_err = float(np.linalg.norm(target))
        for k in range(1, 201):
            pr = opt.sample_pair_probe(k_pair=k)
            opt.apply_pair_outcome(pr, eval_pair(pr["theta_minus"], pr["theta_plus"]))

        # Round-trip checkpoint
        saved = opt.export_state()
        opt2 = AdamOrthogonalSPSA(
            names,
            {n: 0.0 for n in names},
            bounds_map={n: (-50.0, 50.0) for n in names},
            c_end_map={n: 2.0 for n in names},
            total_pairs=400,
            lr=0.25,
            rng=random.Random(1),
        )
        opt2.restore_state(saved)
        for k in range(201, 401):
            pr = opt2.sample_pair_probe(k_pair=k)
            opt2.apply_pair_outcome(pr, eval_pair(pr["theta_minus"], pr["theta_plus"]))

        final_v = np.array([opt2.theta_ema[n] for n in names])
        final_err = float(np.linalg.norm(final_v - target))
        self.assertLess(final_err, init_err * 0.45)


class TestActiveMirroredCMAES(unittest.TestCase):
    def test_mirrored_and_coupled_valley_convergence(self):
        set_active_block("king_danger_core")
        names = [f"k{i}" for i in range(12)]
        opt = ActiveMirroredCMAES(
            names,
            {n: 0.0 for n in names},
            bounds_map={n: (-40.0, 40.0) for n in names},
            scale_map={n: 2.0 for n in names},
            popsize=14,
            sigma0=1.5,
            seed=42,
        )
        cands0 = opt.ask()
        self.assertEqual(len(cands0), 14)
        for i in range(0, 14, 2):
            np.testing.assert_allclose(cands0[i]["z"], -cands0[i + 1]["z"], atol=1e-12)

        # Coupled rotated ellipsoid target (like KING_DANGER_THRESHOLD x KING_DANGER_OUT_MG_NUM)
        target = np.array([12.0, -10.0, 8.0, -14.0, 6.0, -8.0, 10.0, -6.0, 4.0, -12.0, 9.0, -7.0])
        rng = np.random.default_rng(7)
        Q, _ = np.linalg.qr(rng.standard_normal((12, 12)))
        eig = np.geomspace(1.0, 25.0, 12)
        H = (Q * eig) @ Q.T

        def loss(v):
            d = v - target
            return float(d @ H @ d)

        init_dist = float(np.linalg.norm(target))
        for g in range(35):
            if g == 18:
                # Test checkpoint restore mid-flight
                st = opt.export_state()
                opt2 = ActiveMirroredCMAES(
                    names,
                    {n: 0.0 for n in names},
                    bounds_map={n: (-40.0, 40.0) for n in names},
                    scale_map={n: 2.0 for n in names},
                    popsize=14,
                    sigma0=1.5,
                    seed=1,
                )
                opt2.restore_state(st)
                opt = opt2
            m_vec = np.array([opt.mean_params_int()[n] for n in names], dtype=np.float64)
            lm = loss(m_vec)
            cs = opt.ask()
            scores = []
            for c in cs:
                v = np.array([c["params_int"][n] for n in names], dtype=np.float64)
                diff = (lm - loss(v)) / 2000.0
                p = 1.0 / (1.0 + math.exp(-max(-8.0, min(8.0, diff))))
                # 16 noisy games per candidate
                sc = float(rng.binomial(16, p)) / 16.0
                scores.append(sc)
            info = opt.tell(cs, scores)
            self.assertGreater(info["cond"], 0.99)

        final_v = np.array([opt.mean_params_int()[n] for n in names], dtype=np.float64)
        self.assertLess(float(np.linalg.norm(final_v - target)), init_dist * 0.45)


if __name__ == "__main__":
    unittest.main()
