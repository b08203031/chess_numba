#!/usr/bin/env python3
"""Unit tests for Calibrated Adam-SPSA v2, clean v12 parameter blocks, AR(1) diagnostics, and C++ header sync."""
from __future__ import annotations

import json
import math
import random
import tempfile
import unittest
from pathlib import Path

import numpy as np

from tools.analyze_spsa_log import compute_deep_stats, load_and_clean_log
from tune_eval_match.eval_weights import EVAL_PARAM_INDEX
from tune_eval_match.header_sync import (
    default_cpp_header,
    export_patched_header,
    params_from_header,
    parse_ew_from_header,
)
from tune_eval_match.param_config import BLOCKS
from tune_eval_match.sota_spsa import AdamOrthogonalSPSA, stochastic_round_clipped

ROOT = Path(__file__).resolve().parents[1]
V12_DEFAULT_HDR = default_cpp_header(ROOT)


class TestHeaderSyncAndBlocks(unittest.TestCase):
    def test_parse_and_patch_header_roundtrip(self):
        if not V12_DEFAULT_HDR.is_file():
            self.skipTest("hce_params_redesign.h not present")
        ew = parse_ew_from_header(V12_DEFAULT_HDR)
        self.assertEqual(len(ew), 128)
        p = params_from_header(V12_DEFAULT_HDR, ["KING_DANGER_OFFSET", "KING_DANGER_OUT_MG_NUM", "TEMPO_BONUS"])
        self.assertEqual(len(p), 3)

        with tempfile.TemporaryDirectory() as td:
            out_h = Path(td) / "patched.h"
            updated = {
                "KING_DANGER_OFFSET": int(p["KING_DANGER_OFFSET"]) + 5,
                "TEMPO_BONUS": int(p["TEMPO_BONUS"]) + 2,
            }
            export_patched_header(V12_DEFAULT_HDR, updated, out_h, banner_note="unit_test")
            raw = out_h.read_bytes()
            self.assertEqual(raw.count(b"\r\r\n"), 0)
            p2 = params_from_header(out_h, ["KING_DANGER_OFFSET", "KING_DANGER_OUT_MG_NUM", "TEMPO_BONUS"])
            self.assertEqual(int(p2["KING_DANGER_OFFSET"]), updated["KING_DANGER_OFFSET"])
            self.assertEqual(int(p2["TEMPO_BONUS"]), updated["TEMPO_BONUS"])
            self.assertEqual(int(p2["KING_DANGER_OUT_MG_NUM"]), int(p["KING_DANGER_OUT_MG_NUM"]))

    def test_coupled_material_guard(self):
        if not V12_DEFAULT_HDR.is_file():
            self.skipTest("hce_params_redesign.h not present")
        with tempfile.TemporaryDirectory() as td:
            with self.assertRaises(ValueError):
                export_patched_header(V12_DEFAULT_HDR, {"MAT_N_MG": 999}, Path(td) / "bad.h")

    def test_v12_stage_blocks_clean_and_non_collinear(self):
        stages = (
            "v12_stage1_king_danger",
            "v12_stage2_threats_mg_scales",
            "v12_stage3_threats_eg",
            "v12_stage4_passed_path",
        )
        seen: set[str] = set()
        ew = parse_ew_from_header(V12_DEFAULT_HDR) if V12_DEFAULT_HDR.is_file() else None
        for bname in stages:
            blk = BLOCKS[bname]
            self.assertGreaterEqual(len(blk), 6)
            self.assertLessEqual(len(blk), 18)
            # Zero exact algebraic collinearity inside each stage
            self.assertFalse(
                "SPACE_BONUS_DIVISOR" in blk and "SPACE_SCALE_DIVISOR" in blk,
                f"Collinear space divisors in {bname}",
            )
            self.assertFalse(
                "IMBALANCE_DIVISOR" in blk and ("IMBALANCE_SCALE_MG" in blk or "IMBALANCE_SCALE_EG" in blk),
                f"Collinear imbalance divisor/scale in {bname}",
            )
            self.assertNotIn("PASSED_DYNAMICS_MULT", blk)
            self.assertNotIn("KING_PROX_FRIENDLY_MULT", blk)
            self.assertNotIn("KING_PROX_ENEMY_MULT", blk)
            for pname, (_fb, lo, hi, c, _r) in blk.items():
                self.assertNotIn(pname, seen, f"Duplicate param {pname} across stages")
                seen.add(pname)
                self.assertFalse(pname.startswith("MAT_"))
                self.assertFalse(pname.startswith("PASSED_RANK"))
                self.assertGreater(c, 0)
                if ew is not None:
                    cur = ew[EVAL_PARAM_INDEX[pname]]
                    self.assertGreaterEqual(cur, lo, f"{pname}={cur} < lo={lo}")
                    self.assertLessEqual(cur, hi, f"{pname}={cur} > hi={hi}")
        core8 = BLOCKS["v12_stage1_king_danger_core"]
        self.assertEqual(len(core8), 8)
        self.assertTrue(set(core8.keys()).issubset(set(BLOCKS["v12_stage1_king_danger"].keys())))
        top7 = BLOCKS["v12_s123_top7_polish"]
        self.assertEqual(len(top7), 7)
        s123_union = (
            set(BLOCKS["v12_stage1_king_danger_core"].keys())
            | set(BLOCKS["v12_stage2_threats_mg_scales"].keys())
            | set(BLOCKS["v12_stage3_threats_eg"].keys())
        )
        self.assertTrue(set(top7.keys()).issubset(s123_union))
        for pname, (_fb, lo, hi, c, _r) in top7.items():
            self.assertGreater(c, 0)
            if ew is not None:
                cur = ew[EVAL_PARAM_INDEX[pname]]
                self.assertGreaterEqual(cur, lo, f"{pname}={cur} < lo={lo}")
                self.assertLessEqual(cur, hi, f"{pname}={cur} > hi={hi}")


class TestCalibratedAdamSPSA(unittest.TestCase):
    def test_stochastic_rounding_unbiased(self):
        rng = random.Random(123)
        draws = [stochastic_round_clipped(3.3, 0.0, 10.0, rng) for _ in range(4000)]
        self.assertAlmostEqual(sum(draws) / len(draws), 3.3, delta=0.03)

    def test_rademacher_default_and_robbins_monro_exponent(self):
        names = [f"p{i}" for i in range(6)]
        opt = AdamOrthogonalSPSA(
            names,
            {n: 50.0 for n in names},
            bounds_map={n: (0.0, 100.0) for n in names},
            c_end_map={n: 4.0 for n in names},
            total_pairs=20000,
            rng=random.Random(7),
        )
        self.assertFalse(opt.ortho_probes)
        self.assertGreater(opt.lr_exp, 0.5)
        self.assertAlmostEqual(opt.A_ratio, 0.15, places=6)
        self.assertAlmostEqual(opt.beta2, 0.997, places=6)
        self.assertAlmostEqual(opt.ema_decay, 0.9995, places=6)
        pr = opt.sample_pair_probe()
        for n in names:
            self.assertIn(pr["delta"][n], (-1.0, 1.0))

    def test_optional_orthogonal_probe_basis(self):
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
            ema_decay=0.98,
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
            return sum(1.0 if noise_rng.random() < p_win else 0.0 for _ in range(2))

        init_err = float(np.linalg.norm(target))
        for k in range(1, 201):
            pr = opt.sample_pair_probe(k_pair=k)
            opt.apply_pair_outcome(pr, eval_pair(pr["theta_minus"], pr["theta_plus"]))

        saved = opt.export_state()
        opt2 = AdamOrthogonalSPSA(
            names,
            {n: 0.0 for n in names},
            bounds_map={n: (-50.0, 50.0) for n in names},
            c_end_map={n: 2.0 for n in names},
            total_pairs=400,
            lr=0.25,
            ema_decay=0.98,
            rng=random.Random(1),
        )
        opt2.restore_state(saved)
        for k in range(201, 401):
            pr = opt2.sample_pair_probe(k_pair=k)
            opt2.apply_pair_outcome(pr, eval_pair(pr["theta_minus"], pr["theta_plus"]))

        final_v = np.array([opt2.theta_ema[n] for n in names])
        final_err = float(np.linalg.norm(final_v - target))
        self.assertLess(final_err, init_err * 0.45)

    def test_analyze_spsa_log_ar1_calibration_under_pure_noise(self):
        """Under pure zero-signal noise, AR(1)-corrected Adam Omnibus chi2/dof must stay ~1 (not ~12)."""
        names = list(BLOCKS["v12_stage1_king_danger"].keys())
        init = {n: 100.0 for n in names}
        bmap = {n: (-500.0, 500.0) for n in names}
        cmap = {n: 10.0 for n in names}
        N = 1200
        opt = AdamOrthogonalSPSA(
            names,
            init,
            bounds_map=bmap,
            c_end_map=cmap,
            total_pairs=N,
            lr=0.014,
            beta1=0.85,
            beta2=0.997,
            ema_decay=0.9997,
            rng=random.Random(2026),
        )
        noise_rng = random.Random(777)
        with tempfile.TemporaryDirectory() as td:
            log_path = Path(td) / "spsa_log.jsonl"
            with log_path.open("w", encoding="utf-8", newline="\n") as f:
                start_rec = {
                    "event": "start",
                    "timestamp": 1000.0,
                    "spsa_algo": "adam",
                    "block": "v12_stage1_king_danger",
                    "params": names,
                    "schedule_total_pairs": N,
                    "A": opt.A,
                    "alpha": opt.alpha,
                    "gamma": opt.gamma,
                    "lr": opt.lr,
                    "lr_exp": opt.lr_exp,
                    "beta1": opt.beta1,
                    "beta2": opt.beta2,
                    "ema_decay": opt.ema_decay,
                    "current_params": dict(opt.current_params),
                }
                f.write(json.dumps(start_rec) + "\n")
                for k in range(1, N + 1):
                    pr = opt.sample_pair_probe(k_pair=k)
                    # Pure symmetric random pair outcome in {0.0, 0.5, 1.0, 1.5, 2.0}
                    pts = noise_rng.choice((0.0, 0.5, 1.0, 1.0, 1.0, 1.5, 2.0))
                    rec = opt.apply_pair_outcome(pr, pts)
                    rec["event"] = "iteration"
                    rec["timestamp"] = 1000.0 + float(k)
                    rec["params"] = names
                    rec["spsa_algo"] = "adam"
                    f.write(json.dumps(rec) + "\n")

            cleaned = load_and_clean_log(log_path, warn=False)
            stats = compute_deep_stats(cleaned)
            ratio = float(stats["chi2_ratio"])
            # Without AR(1) correction, beta1=0.85 inflates chi2/dof to ~12.3!
            # With exact AR(1) correction, chi2/dof on 16 dims stays near 1.0 (< 2.5).
            self.assertLess(ratio, 2.5, f"AR(1) calibration failed: chi2/dof={ratio:.2f}")
            self.assertGreater(ratio, 0.25)
            # Also verify cumulative curve & RW1sigma envelope exist and match Adam scale
            self.assertEqual(len(stats["param_rows"]), len(names))
            self.assertGreater(float(stats["rw1s_curve"][-1, 0]), 0.0)
            self.assertEqual(set(stats["ema_params"].keys()), set(names))

    def test_bias_corrected_ema_zero_initial_shrinkage_and_resume(self):
        """Bias-corrected EMA must put 0% weight on theta_0 at t=1 and round-trip cleanly."""
        names = ["a", "b"]
        opt = AdamOrthogonalSPSA(
            names,
            {"a": 100.0, "b": 200.0},
            bounds_map={"a": (0.0, 500.0), "b": (0.0, 500.0)},
            c_end_map={"a": 10.0, "b": 10.0},
            total_pairs=1000,
            ema_decay=0.9995,
            rng=random.Random(11),
        )
        pr = opt.sample_pair_probe(k_pair=1)
        opt.apply_pair_outcome(pr, 2.0)
        # At t=1, theta_ema MUST equal theta_1 exactly (zero shrinkage toward theta_0!)
        for n in names:
            self.assertAlmostEqual(opt.theta_ema[n], opt.theta[n], places=9)

        # Export & restore must preserve ema_accum / ema_weight_sum bit-identically
        st = opt.export_state()
        opt2 = AdamOrthogonalSPSA(
            names,
            {"a": 0.0, "b": 0.0},
            bounds_map={"a": (0.0, 500.0), "b": (0.0, 500.0)},
            c_end_map={"a": 10.0, "b": 10.0},
            total_pairs=1000,
            rng=random.Random(99),
        )
        opt2.restore_state(st)
        pr2_a = opt.sample_pair_probe(k_pair=2)
        pr2_b = opt2.sample_pair_probe(k_pair=2)
        opt.apply_pair_outcome(pr2_a, 0.5)
        opt2.apply_pair_outcome(pr2_b, 0.5)
        for n in names:
            self.assertAlmostEqual(opt.theta_ema[n], opt2.theta_ema[n], places=12)

    def test_summarize_run_ar1_calibration_and_compact_jsonl(self):
        """summarize_run must apply AR(1) LRV correction, anchor fallback to t0, and read compact JSONL."""
        from tune_eval_match.param_config import BLOCKS, get_spec
        from tune_eval_match.spsa_match import DurableJsonlWriter
        from tune_eval_match.summarize_run import summarize
        from tools.analyze_spsa_log import compute_deep_stats, load_and_clean_log

        names = list(BLOCKS["v12_stage1_king_danger"].keys())[:4]
        # Shift t0 away from constants.py default to verify t0 anchor on non-significant params
        t0_map = {n: float(get_spec(n).default) + 11.0 for n in names}
        opt = AdamOrthogonalSPSA(
            names,
            t0_map,
            bounds_map={n: (get_spec(n).minimum, get_spec(n).maximum) for n in names},
            c_end_map={n: get_spec(n).step for n in names},
            total_pairs=600,
            beta1=0.85,
            rng=random.Random(123),
        )
        noise_rng = random.Random(456)
        with tempfile.TemporaryDirectory() as td:
            log_path = Path(td) / "compact_spsa.jsonl"
            writer = DurableJsonlWriter(log_path, force_local_spool=True)
            writer.append({
                "event": "start",
                "timestamp": 1000.0,
                "spsa_algo": "adam",
                "block": "v12_stage1_king_danger",
                "params": names,
                "schedule_total_pairs": 600,
                "A": opt.A,
                "A_ratio": opt.A_ratio,
                "alpha": opt.alpha,
                "gamma": opt.gamma,
                "lr": opt.lr,
                "lr_exp": opt.lr_exp,
                "beta1": opt.beta1,
                "beta2": opt.beta2,
                "ema_decay": opt.ema_decay,
                "current_params": {n: int(round(t0_map[n])) for n in names},
            })
            iters = []
            for k in range(1, 601):
                pr = opt.sample_pair_probe(k_pair=k)
                pts = noise_rng.choice((0.0, 0.5, 1.0, 1.0, 1.0, 1.5, 2.0))
                rec = opt.apply_pair_outcome(pr, pts)
                # Intentionally omit per-row "params" (compact JSONL format)
                rec["event"] = "iteration"
                rec["timestamp"] = 1000.0 + float(k)
                rec["games"] = 2
                writer.append(rec)
                iters.append(rec)
            writer.close()

            # Both analyze_spsa_log and summarize_run must parse compact JSONL seamlessly
            cleaned = load_and_clean_log(log_path, warn=False)
            deep = compute_deep_stats(cleaned)
            self.assertEqual(deep["names"], names)
            self.assertEqual(set(deep["ema_params"].keys()), set(names))

            summ = summarize(iters, z_threshold=3.0, block="v12_stage1_king_danger")
            self.assertTrue(summ["is_adam_spsa"])
            self.assertGreater(summ["ar1_lrv_factor"], 10.0)
            self.assertLess(summ["max_abs_drift_z"], 3.0)
            self.assertEqual(set(summ["ema_params"].keys()), set(names))
            # Non-significant params must fall back to t0 (not constants.py default!)
            for n in names:
                self.assertEqual(summ["latest_significant_params"][n], int(round(t0_map[n])))


if __name__ == "__main__":
    unittest.main()
