import json
import math
import tempfile
import unittest
from pathlib import Path

from tools.analyze_spsa_log import (
    _bh_fdr,
    _json_safe_summary,
    classify_early_stop_verdict,
    compute_deep_stats,
    compute_multirun_consensus,
    format_markdown_report,
    format_text_report,
    generate_charts,
    load_and_clean_log,
    main as analyze_main,
)
from tune_eval_match.param_config import get_spec as get_hce_spec


def _make_iter_record(
    *,
    it: int,
    params: list[str],
    theta: dict[str, float],
    raw_updates: dict[str, float],
    score_plus: float,
    ts: float,
    penta_override: list[int] | None = None,
    total_pairs: int = 1000,
    a_val: float = 1.0,
    c_val: float = 10.0,
) -> dict:
    if penta_override is None:
        p = [0, 0, 0, 0, 0]
        p[min(4, max(0, int(round(score_plus * 4.0))))] = 1
    else:
        p = list(penta_override)
    return {
        "event": "iteration",
        "timestamp": ts,
        "iteration": it,
        "spsa_iteration": it,
        "probe_k": max(1, it - 1),
        "total_pairs": total_pairs,
        "A": 100.0,
        "alpha": 0.602,
        "gamma": 0.101,
        "r_scale": 3.0,
        "params": params,
        "games": 2,
        "match_pairs": 1,
        "nodes": 200000,
        "score_plus": score_plus,
        "signal": score_plus - 0.5,
        "sample_signal": (score_plus - 0.5) * 4.0,
        "theta": dict(theta),
        "raw_updates": dict(raw_updates),
        "applied_updates": dict(raw_updates),
        "a_k": {n: a_val for n in params},
        "c_k": {n: c_val for n in params},
        "match": {
            "games": 2,
            "pairs": 1,
            "elapsed_s": 5.0,
            "worker_id": it % 4,
            "opening_idx": it,
            "penta": p,
        },
    }


class TestAnalyzeSpsaLog(unittest.TestCase):
    def test_fuse_recovery_and_rollback_dedup(self) -> None:
        params = ["SAFE_CHECK_QUEEN", "SPACE_BONUS_DIVISOR"]
        t0 = {"SAFE_CHECK_QUEEN": 356, "SPACE_BONUS_DIVISOR": 15}
        with tempfile.TemporaryDirectory() as tmp:
            log_path = Path(tmp) / "glitched.jsonl"
            start_rec = {
                "event": "start",
                "timestamp": 1000.0,
                "iteration": 0,
                "profile": "hce_core_async",
                "block": "hce_core_async",
                "nodes": 200000,
                "r_scale": 3.0,
                "current_params": t0,
            }
            r1 = _make_iter_record(
                it=1, params=params,
                theta={"SAFE_CHECK_QUEEN": 360.0, "SPACE_BONUS_DIVISOR": 14.5},
                raw_updates={"SAFE_CHECK_QUEEN": 4.0, "SPACE_BONUS_DIVISOR": -0.5},
                score_plus=0.75, ts=1005.0,
            )
            r2_stale = _make_iter_record(
                it=2, params=params,
                theta={"SAFE_CHECK_QUEEN": 999.0, "SPACE_BONUS_DIVISOR": 9.0},
                raw_updates={"SAFE_CHECK_QUEEN": 639.0, "SPACE_BONUS_DIVISOR": -5.5},
                score_plus=1.0, ts=1010.0,
            )
            r2_fresh = _make_iter_record(
                it=2, params=params,
                theta={"SAFE_CHECK_QUEEN": 365.0, "SPACE_BONUS_DIVISOR": 14.0},
                raw_updates={"SAFE_CHECK_QUEEN": 5.0, "SPACE_BONUS_DIVISOR": -0.5},
                score_plus=0.5, ts=1050.0,
            )
            r3 = _make_iter_record(
                it=3, params=params,
                theta={"SAFE_CHECK_QUEEN": 370.0, "SPACE_BONUS_DIVISOR": 13.5},
                raw_updates={"SAFE_CHECK_QUEEN": 5.0, "SPACE_BONUS_DIVISOR": -0.5},
                score_plus=0.75, ts=1055.0,
            )
            # Include: concatenated JSON objects on one line + truncated bad line
            lines = [
                json.dumps(start_rec),
                json.dumps(r1) + json.dumps(r2_stale),
                '{"event": "iteration", "iteration": 99, "broken',
                json.dumps(r2_fresh),
                json.dumps(r3),
            ]
            log_path.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")

            cleaned = load_and_clean_log(log_path, warn=False)
            self.assertEqual(cleaned["raw_iter_count"], 4)
            self.assertEqual(cleaned["dedup_dropped"], 1)
            self.assertEqual(len(cleaned["bad_lines"]), 1)
            self.assertEqual(cleaned["iter_nums"], [1, 2, 3])
            # Kept the LAST occurrence of iter 2 (365.0, not stale 999.0)
            self.assertEqual(cleaned["iters"][1]["theta"]["SAFE_CHECK_QUEEN"], 365.0)

    def test_t0_anchoring_and_penta_pov_repair(self) -> None:
        params = ["SAFE_CHECK_QUEEN", "SPACE_BONUS_DIVISOR"]
        # Deliberately use t0 different from current constants.py defaults
        t0 = {"SAFE_CHECK_QUEEN": 300, "SPACE_BONUS_DIVISOR": 20}
        spec_q = get_hce_spec("SAFE_CHECK_QUEEN")
        with tempfile.TemporaryDirectory() as tmp:
            log_path = Path(tmp) / "t0_penta.jsonl"
            rows = [
                {
                    "event": "start",
                    "timestamp": 1000.0,
                    "iteration": 0,
                    "profile": "hce_core_async",
                    "block": "hce_core_async",
                    "nodes": 200000,
                    "r_scale": 3.0,
                    "current_params": t0,
                }
            ]
            cur_q = float(t0["SAFE_CHECK_QUEEN"])
            cur_s = float(t0["SPACE_BONUS_DIVISOR"])
            for k in range(1, 21):
                cur_q += 2.0
                cur_s -= 0.1
                # Legacy bug: inverted penta ([0,0,0,1,0] vs score_plus=0.25 -> should be [0,1,0,0,0])
                sc = 0.25 if k % 2 == 1 else 0.75
                wrong_idx = 3 if sc == 0.25 else 1
                bad_penta = [0, 0, 0, 0, 0]
                bad_penta[wrong_idx] = 1
                rows.append(
                    _make_iter_record(
                        it=k,
                        params=params,
                        theta={"SAFE_CHECK_QUEEN": cur_q, "SPACE_BONUS_DIVISOR": cur_s},
                        raw_updates={"SAFE_CHECK_QUEEN": 2.0, "SPACE_BONUS_DIVISOR": -0.1},
                        score_plus=sc,
                        ts=1000.0 + k * 5.0,
                        penta_override=bad_penta,
                    )
                )
            log_path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8", newline="\n")

            cleaned = load_and_clean_log(log_path, warn=False)
            info = compute_deep_stats(cleaned)
            by_name = {r["name"]: r for r in info["param_rows"]}

            q_row = by_name["SAFE_CHECK_QUEEN"]
            self.assertEqual(q_row["t0"], 300.0)
            self.assertEqual(q_row["code_default"], float(spec_q.default))
            self.assertAlmostEqual(q_row["delta_t0"], 40.0, places=6)
            expected_pct = 100.0 * 40.0 / float(spec_q.maximum - spec_q.minimum)
            self.assertAlmostEqual(q_row["moved_pct_of_range"], expected_pct, places=6)

            # All 20 inverted pentanomial records should be flagged & repaired to [0, 10, 0, 10, 0]
            self.assertEqual(info["penta_pov_mismatch"], 20)
            self.assertEqual(info["penta"], [0, 10, 0, 10, 0])

    def test_multivariate_bh_fdr_and_half_split(self) -> None:
        # Check BH-FDR monotonicity
        q_vals = _bh_fdr([0.001, 0.04, 0.50, 0.80])
        self.assertAlmostEqual(q_vals[0], 0.004, places=6)
        self.assertAlmostEqual(q_vals[1], 0.08, places=6)
        self.assertTrue(q_vals[0] <= q_vals[1] <= q_vals[2] <= q_vals[3])

        params = ["SAFE_CHECK_QUEEN", "SPACE_BONUS_DIVISOR", "KING_DANGER_THRESHOLD"]
        t0 = {"SAFE_CHECK_QUEEN": 356, "SPACE_BONUS_DIVISOR": 15, "KING_DANGER_THRESHOLD": 66}
        with tempfile.TemporaryDirectory() as tmp:
            log_path = Path(tmp) / "multivar.jsonl"
            rows = [
                {
                    "event": "start",
                    "timestamp": 2000.0,
                    "iteration": 0,
                    "profile": "hce_core_async",
                    "block": "hce_core_async",
                    "nodes": 200000,
                    "r_scale": 3.0,
                    "current_params": t0,
                }
            ]
            th = {k: float(v) for k, v in t0.items()}
            for k in range(1, 41):
                upd = {"SAFE_CHECK_QUEEN": 1.5, "SPACE_BONUS_DIVISOR": -0.2, "KING_DANGER_THRESHOLD": 0.5}
                for p in params:
                    th[p] += upd[p]
                rows.append(
                    _make_iter_record(
                        it=k,
                        params=params,
                        theta=th,
                        raw_updates=upd,
                        score_plus=0.5 + (0.25 if k % 4 == 0 else (-0.25 if k % 4 == 1 else 0.0)),
                        ts=2000.0 + k * 4.0,
                    )
                )
            log_path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8", newline="\n")

            info = compute_deep_stats(load_and_clean_log(log_path, warn=False))
            # Each axis has identical positive/negative steps -> |dz| = sqrt(40), chi2 = 3 * 40 = 120
            self.assertAlmostEqual(info["chi2_stat"], 120.0, places=5)
            self.assertLess(info["chi2_p"], 1e-10)
            self.assertAlmostEqual(info["h1_h2_cos"], 1.0, places=6)
            self.assertEqual(info["n_sign_agree"], 3)
            self.assertEqual(info["n_sign_tested"], 3)

    def test_search_spsa_compatibility_and_cli_charts(self) -> None:
        params = ["NMP_BASE", "RFP_BASE_MULT", "FP_BASE"]
        t0 = {"NMP_BASE": 230, "RFP_BASE_MULT": 150, "FP_BASE": 165}
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            log_path = tmp_dir / "search_spsa.jsonl"
            out_dir = tmp_dir / "report_out"
            rows = [
                {
                    "event": "start",
                    "timestamp": 5000.0,
                    "iteration": 0,
                    "profile": "fishtest_core",
                    "nodes": 80000,
                    "r_scale": 1.5,
                    "current_params": t0,
                }
            ]
            th = {k: float(v) for k, v in t0.items()}
            for k in range(1, 37):
                sign = 1.0 if k % 5 != 0 else -0.5
                upd = {"NMP_BASE": 0.4 * sign, "RFP_BASE_MULT": -0.25 * sign, "FP_BASE": 0.3 * sign}
                for p in params:
                    th[p] += upd[p]
                sc = [0.0, 0.25, 0.5, 0.75, 1.0][k % 5]
                rows.append(
                    _make_iter_record(
                        it=k,
                        params=params,
                        theta=th,
                        raw_updates=upd,
                        score_plus=sc,
                        ts=5000.0 + k * 6.0,
                    )
                )
            log_path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8", newline="\n")

            rc = analyze_main([str(log_path), "--out-dir", str(out_dir), "--dpi", "90"])
            self.assertEqual(rc, 0)

            expected_charts = [
                "01_dashboard_overview.png",
                "02_top_param_trajectories.png",
                "03_all_params_grid.png",
                "04_drift_z_evolution.png",
                "05_half_split_consistency.png",
                "06_schedule_and_budget.png",
                "07_match_telemetry.png",
                "08_param_correlation_heatmap.png",
                "09_start_vs_code_vs_latest.png",
            ]
            for fname in expected_charts:
                fp = out_dir / fname
                self.assertTrue(fp.is_file(), f"Missing chart {fname}")
                self.assertGreater(fp.stat().st_size, 1000)

            for doc in ("spsa_report.txt", "spsa_report.md", "spsa_summary.json", "latest_candidate.json"):
                self.assertTrue((out_dir / doc).is_file(), f"Missing output {doc}")

            summary = json.loads((out_dir / "spsa_summary.json").read_text(encoding="utf-8"))
            self.assertEqual(summary["progress"]["unique_pairs"], 36)
            self.assertEqual(summary["global_tests"]["dof"], 3)
            self.assertTrue(all(r["source"] == "search" for r in summary["params"]))
            self.assertIn("early_stop_verdict", summary)
            self.assertIn("status_banner", summary)
            self.assertEqual(summary["early_stop_verdict"]["code"], "CONTINUE_PROMISING")

    def test_early_stop_verdict_boundaries(self) -> None:
        # STOP_PLATEAU: exact boundary & real ks_danger_v2_n200k profile
        v_stop_exact = classify_early_stop_verdict(
            rw_budget_spent=0.65, chi2_ratio=1.0, sig_z20_count=0, half_split_r=0.10, dof=12
        )
        self.assertEqual(v_stop_exact["code"], "STOP_PLATEAU")
        self.assertEqual(v_stop_exact["level"], "red")
        self.assertTrue(v_stop_exact["should_stop"])

        v_ks = classify_early_stop_verdict(
            rw_budget_spent=0.704, chi2_ratio=0.83, sig_z20_count=0, half_split_r=0.042, dof=12
        )
        self.assertEqual(v_ks["code"], "STOP_PLATEAU")
        self.assertIn("STOP / RED ALERT", v_ks["banner"])

        # WARN_WEAK_SIGNAL: 50%..65% weak, or >=65% with chi2_ratio in (1.0, 1.1] or half_split_r > 0.10
        v_warn_mid = classify_early_stop_verdict(
            rw_budget_spent=0.50, chi2_ratio=1.10, sig_z20_count=0, half_split_r=0.0, dof=12
        )
        self.assertEqual(v_warn_mid["code"], "WARN_WEAK_SIGNAL")
        self.assertEqual(v_warn_mid["level"], "yellow")
        self.assertFalse(v_warn_mid["should_stop"])

        v_warn_late_r = classify_early_stop_verdict(
            rw_budget_spent=0.70, chi2_ratio=0.90, sig_z20_count=0, half_split_r=0.25, dof=12
        )
        self.assertEqual(v_warn_late_r["code"], "WARN_WEAK_SIGNAL")

        v_warn_late_chi = classify_early_stop_verdict(
            rw_budget_spent=0.70, chi2_ratio=1.05, sig_z20_count=0, half_split_r=-0.10, dof=12
        )
        self.assertEqual(v_warn_late_chi["code"], "WARN_WEAK_SIGNAL")

        # CONVERGED_SIGNAL: clear signal at >= 65% RW budget
        v_conv_sig = classify_early_stop_verdict(
            rw_budget_spent=0.70, chi2_ratio=1.20, sig_z20_count=1, half_split_r=0.35, dof=12
        )
        self.assertEqual(v_conv_sig["code"], "CONVERGED_SIGNAL")
        self.assertEqual(v_conv_sig["level"], "green")
        self.assertEqual(v_conv_sig["notes"], [])

        v_conv_chi = classify_early_stop_verdict(
            rw_budget_spent=0.75, chi2_ratio=1.40, sig_z20_count=0, half_split_r=0.30, dof=12
        )
        self.assertEqual(v_conv_chi["code"], "CONVERGED_SIGNAL")

        v_conv_neg_r = classify_early_stop_verdict(
            rw_budget_spent=0.75, chi2_ratio=1.20, sig_z20_count=1, half_split_r=-0.15, dof=12
        )
        self.assertEqual(v_conv_neg_r["code"], "CONVERGED_SIGNAL")
        self.assertTrue(any("half_split_r" in n for n in v_conv_neg_r["notes"]))

        # CONTINUE_PROMISING: early phase or clear signal before 65%
        v_early = classify_early_stop_verdict(
            rw_budget_spent=0.39, chi2_ratio=0.70, sig_z20_count=0, half_split_r=-0.30, dof=12
        )
        self.assertEqual(v_early["code"], "CONTINUE_PROMISING")
        self.assertEqual(v_early["level"], "green")

        v_mid_sig = classify_early_stop_verdict(
            rw_budget_spent=0.55, chi2_ratio=1.35, sig_z20_count=0, half_split_r=0.25, dof=12
        )
        self.assertEqual(v_mid_sig["code"], "CONTINUE_PROMISING")
        self.assertEqual(v_mid_sig["level"], "green")

        # CONTINUE_MONITOR: neutral mid phase / borderline late chi2
        v_mon_mid = classify_early_stop_verdict(
            rw_budget_spent=0.45, chi2_ratio=0.90, sig_z20_count=0, half_split_r=0.0, dof=12
        )
        self.assertEqual(v_mon_mid["code"], "CONTINUE_MONITOR")
        self.assertEqual(v_mon_mid["level"], "blue")

        v_mon_late = classify_early_stop_verdict(
            rw_budget_spent=0.70, chi2_ratio=1.20, sig_z20_count=0, half_split_r=0.15, dof=12
        )
        self.assertEqual(v_mon_late["code"], "CONTINUE_MONITOR")

    def test_end_to_end_plateau_and_signal_reports_and_cell5_exports(self) -> None:
        # Confirm all Cell 5 imported names remain callable
        for fn in (
            _json_safe_summary,
            compute_deep_stats,
            compute_multirun_consensus,
            format_markdown_report,
            format_text_report,
            generate_charts,
            load_and_clean_log,
        ):
            self.assertTrue(callable(fn))

        params = [
            "KING_DANGER_WEAK_SQ",
            "KING_DANGER_ATTACK_ON_KING_SQ",
            "KING_DANGER_UNSAFE_CHECK",
            "KING_DANGER_OUT_MG_NUM",
        ]
        t0 = {
            "KING_DANGER_WEAK_SQ": 136,
            "KING_DANGER_ATTACK_ON_KING_SQ": 51,
            "KING_DANGER_UNSAFE_CHECK": 80,
            "KING_DANGER_OUT_MG_NUM": 120,
        }
        with tempfile.TemporaryDirectory() as tmp:
            log_path = Path(tmp) / "plateau.jsonl"
            rows = [
                {
                    "event": "start",
                    "timestamp": 1000.0,
                    "iteration": 0,
                    "profile": "ks_danger_v2",
                    "block": "ks_danger_v2",
                    "nodes": 200000,
                    "r_scale": 1.8,
                    "current_params": t0,
                }
            ]
            th = {k: float(v) for k, v in t0.items()}
            # Alternating +/- steps give zero net drift_z (chi2_ratio == 0.0, H1/H2 r == 0.0)
            # Omit a_k/c_k so _schedule_rw_variance computes true schedule budget at k=80/100 (>65%)
            for k in range(1, 81):
                sgn = 1.0 if k % 2 == 1 else -1.0
                upd = {p: 0.5 * sgn for p in params}
                for p in params:
                    th[p] += upd[p]
                rec = _make_iter_record(
                    it=k,
                    params=params,
                    theta=th,
                    raw_updates=upd,
                    score_plus=0.5,
                    ts=1000.0 + k * 5.0,
                    total_pairs=100,
                )
                rec.pop("a_k", None)
                rec.pop("c_k", None)
                rows.append(rec)
            log_path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8", newline="\n")

            info = compute_deep_stats(load_and_clean_log(log_path, warn=False))
            self.assertGreaterEqual(info["global_budget_pct"], 65.0)
            self.assertEqual(info["early_stop_verdict"]["code"], "STOP_PLATEAU")
            self.assertTrue(info["early_stop_verdict"]["should_stop"])
            txt = format_text_report(info)
            md = format_markdown_report(info, [])
            js = _json_safe_summary(info)
            self.assertIn("STATUS BANNER", txt)
            self.assertIn("STOP_PLATEAU", txt)
            self.assertIn("> [!CAUTION] **STOP_PLATEAU**", md)
            self.assertEqual(js["early_stop_verdict"]["code"], "STOP_PLATEAU")
            self.assertEqual(js["status_banner"], info["status_banner"])
            self.assertEqual(js["global_tests"]["sig_z20_count"], 0)


if __name__ == "__main__":
    unittest.main()
