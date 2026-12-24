import json
import os
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import mock

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from chess_engine.classical import constants as C
from chess_engine.classical.engine_types import create_default_search_context, reset_search_context
from chess_engine.classical.fen_parser import parse_fen
from chess_engine.classical.search import iterative_deepening_search
from chess_engine.classical.transposition_table import clear_transposition_table
from chess_engine.classical_old.engine_types import (
    create_default_search_context as create_old_search_context,
)
from chess_engine.classical_old.fen_parser import parse_fen as parse_old_fen
from chess_engine.classical_old.search import (
    iterative_deepening_search as old_iterative_deepening_search,
)
from tune_search import search_tuner
from tune_search.search_param_registry import resolve_names
from tune_search.summarize_run import load_iterations, summarize


KIWIPETE = "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1"
STARTPOS = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"


class _SavedCurrentParamsFile:
    """Keep tests from leaving untracked/dirty tune_search/current_params.txt changes."""

    def __init__(self) -> None:
        self.path = ROOT / "tune_search" / "current_params.txt"
        self.existed = False
        self.prev_bytes = b""

    def __enter__(self):
        self.existed = self.path.exists()
        if self.existed:
            self.prev_bytes = self.path.read_bytes()
        return self

    def __exit__(self, exc_type, exc, tb):
        if self.existed:
            self.path.write_bytes(self.prev_bytes)
        elif self.path.exists():
            self.path.unlink()


class TestAsyncSPSAAndRuntimeParity(unittest.TestCase):
    def test_wave5_0_bit_identical_parity(self):
        """Assert classical search self-parity with default tune weights (classical_old stays frozen at Wave 5-0 pre-kingRing fix)."""
        time_cfg = {"optimum_time": 0, "maximum_time": 0}
        for label, fen in (("startpos", STARTPOS), ("kiwipete", KIWIPETE)):
            with self.subTest(position=label):
                pb_1, ob_1, gs_1 = parse_fen(fen)
                pb_2, ob_2, gs_2 = parse_fen(fen)
                ctx_1 = create_default_search_context(tt_mb=2)
                ctx_2 = create_default_search_context(tt_mb=2)
                ctx_2.tune[:] = C.default_search_tune_array()
                self.assertEqual(int(ctx_1.tune.shape[0]), int(C.TUNE_SIZE))
                res_1 = iterative_deepening_search(
                    pb_1, ob_1, gs_1, 7, time_cfg, ctx_1, verbose=False
                )
                res_2 = iterative_deepening_search(
                    pb_2, ob_2, gs_2, 7, time_cfg, ctx_2, verbose=False
                )
                self.assertEqual(
                    (int(res_1[0]), int(res_1[1]), int(res_1[2]), int(res_1[3]), int(res_1[5])),
                    (int(res_2[0]), int(res_2[1]), int(res_2[2]), int(res_2[3]), int(res_2[5])),
                )
                # Ensure classical_old stays intact and callable for frozen baseline comparisons
                pb_o, ob_o, gs_o = parse_old_fen(fen)
                ctx_o = create_old_search_context(tt_mb=1)
                res_o = old_iterative_deepening_search(
                    pb_o, ob_o, gs_o, 4, time_cfg, ctx_o, verbose=False
                )
                self.assertNotEqual(int(res_o[0]), 0)

    def test_runtime_tune_mutation_live_effect(self):
        time_cfg = {"optimum_time": 0, "maximum_time": 0}
        ctx = create_default_search_context(tt_mb=2)

        def _run():
            clear_transposition_table(ctx.transposition_table)
            reset_search_context(ctx, reset_shared=True)
            pb, ob, gs = parse_fen(KIWIPETE)
            res = iterative_deepening_search(pb, ob, gs, 7, time_cfg, ctx, verbose=False)
            return (int(res[0]), int(res[1]), int(res[2]), int(res[3]), int(res[5]))

        base_res = _run()

        ctx.tune[C.TUNE_LMR_BASE_OFFSET] = np.int32(250)
        ctx.tune[C.TUNE_FP_BASE] = np.int32(300)
        ctx.tune[C.TUNE_QS_SEE] = np.int32(-220)
        ctx.tune[C.TUNE_STEP15_TTPV_RED] = np.int32(0)
        ctx.tune[C.TUNE_RFP_MULT] = np.int32(230)
        mutated_res = _run()
        self.assertNotEqual(mutated_res[2] + mutated_res[3], base_res[2] + base_res[3])

        ctx.tune[:] = C.default_search_tune_array()
        restored_res = _run()
        self.assertEqual(restored_res, base_res)

    def test_async_spsa_multithreaded_cli_and_resume(self):
        played_fens: list[str] = []

        def _fake_pool(concurrency, tt_mb=16):
            return [
                (
                    SimpleNamespace(tune=np.zeros(C.TUNE_SIZE, dtype=np.int32)),
                    SimpleNamespace(tune=np.zeros(C.TUNE_SIZE, dtype=np.int32)),
                )
                for _ in range(concurrency)
            ]

        def _fake_play_pair(fen, ctx_minus, ctx_plus, nodes, adjudicate=None):
            played_fens.append(fen)
            # Bias score slightly when LMR_BASE_OFFSET differs so SPSA updates are non-zero.
            if int(ctx_plus.tune[C.TUNE_LMR_BASE_OFFSET]) > int(ctx_minus.tune[C.TUNE_LMR_BASE_OFFSET]):
                return 0.5, 1.5
            return 1.0, 1.0

        with _SavedCurrentParamsFile(), TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            state_path = tmp_dir / "state.json"
            log_path = tmp_dir / "async.jsonl"
            argv_fresh = [
                "search_tuner.py",
                "--async-spsa",
                "--backend", "inprocess",
                "--profile", "fishtest_core",
                "--iter", "12",
                "--schedule-iterations", "24",
                "--nodes", "500",
                "--concurrency", "4",
                "--checkpoint-every", "5",
                "--log-every", "6",
                "--seed", "42",
                "--state", str(state_path),
                "--log", str(log_path),
            ]
            with (
                mock.patch.object(sys, "argv", argv_fresh),
                mock.patch("tune_search.inprocess_match.make_worker_pool", side_effect=_fake_pool),
                mock.patch("tune_search.inprocess_match.warmup_jit", return_value=None),
                mock.patch("tune_search.inprocess_match.play_match_pair", side_effect=_fake_play_pair),
            ):
                search_tuner.main()

            self.assertTrue(state_path.exists())
            iters_1 = load_iterations(log_path)
            self.assertEqual(len(iters_1), 12)
            self.assertEqual({r["probe_k"] for r in iters_1}, set(range(1, 13)))
            opening_ids_1 = [r["match"]["opening_idx"] for r in iters_1]
            self.assertEqual(set(opening_ids_1), set(range(12)))
            summary_1 = summarize(iters_1, tail_fraction=0.5, weight_mode="linear")
            self.assertEqual(summary_1["iterations"], 12)
            self.assertEqual(summary_1["games"], 24)

            state_data = json.loads(state_path.read_text(encoding="utf-8"))
            self.assertTrue(state_data["async_spsa"])
            self.assertEqual(state_data["iteration"], 12)
            self.assertEqual(state_data["spsa_iteration"], 12)

            argv_resume = [
                "search_tuner.py",
                "--async-spsa",
                "--backend", "inprocess",
                "--profile", "fishtest_core",
                "--iter", "6",
                "--nodes", "500",
                "--concurrency", "4",
                "--checkpoint-every", "3",
                "--log-every", "3",
                "--state", str(state_path),
                "--resume",
            ]
            with (
                mock.patch.object(sys, "argv", argv_resume),
                mock.patch("tune_search.inprocess_match.make_worker_pool", side_effect=_fake_pool),
                mock.patch("tune_search.inprocess_match.warmup_jit", return_value=None),
                mock.patch("tune_search.inprocess_match.play_match_pair", side_effect=_fake_play_pair),
            ):
                search_tuner.main()

            iters_2 = load_iterations(log_path)
            self.assertEqual(len(iters_2), 18)
            self.assertEqual({r["probe_k"] for r in iters_2}, set(range(1, 19)))
            opening_ids_2 = [r["match"]["opening_idx"] for r in iters_2]
            self.assertEqual(set(opening_ids_2), set(range(18)))
            self.assertEqual(len(played_fens), 18)
            self.assertEqual(len(set(played_fens)), 18)

    def test_async_spsa_real_nogil_pair_smoke(self):
        param_names = resolve_names(profile="fishtest_core")
        initial = {n: int(getattr(C, n)) for n in param_names}
        optimizer = search_tuner.SPSAOptimizer(
            param_names,
            initial,
            total_batches=4,
            A_ratio=0.1,
            match_games=2,
            scale_mode="integer",
            r_scale=1.0,
        )
        with _SavedCurrentParamsFile(), TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            state_path = tmp_dir / "smoke_state.json"
            log_path = tmp_dir / "smoke.jsonl"
            args = SimpleNamespace(
                async_spsa=True,
                profile="fishtest_core",
                iter=2,
                games=2,
                nodes=500,
                concurrency=2,
                tt_mb=1,
                scale_mode="integer",
                r_scale=1.0,
                checkpoint_every=1,
                log_every=1,
                adjudicate=True,
                openings=str(ROOT / "data" / "openings.epd"),
                openings_limit=20,
            )
            search_tuner._run_async_spsa(
                args,
                optimizer,
                param_names,
                state_path=state_path,
                log_path=log_path,
            )
            iters = load_iterations(log_path)
            self.assertEqual(len(iters), 2)
            self.assertEqual(optimizer.iteration, 2)
            self.assertEqual(optimizer.spsa_iteration, 2)
            self.assertTrue(state_path.exists())

    def test_async_search_cpp_backend_auto_smoke(self):
        cpp_exe = ROOT / "cpp_engine" / ("chess_cpp.exe" if os.name == "nt" else "chess_cpp")
        if not cpp_exe.is_file():
            self.skipTest(f"cpp_engine binary not built: {cpp_exe}")
        with _SavedCurrentParamsFile(), TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            state_path = tmp_dir / "cpp_state.json"
            log_path = tmp_dir / "cpp_async.jsonl"
            argv = [
                "search_tuner.py",
                "--async-spsa",
                "--profile", "fishtest_slim14",
                "--iter", "4",
                "--schedule-iterations", "8",
                "--nodes", "800",
                "--concurrency", "2",
                "--tt-mb", "2",
                "--r-scale", "0.45",
                "--adjudicate",
                "--checkpoint-every", "2",
                "--log-every", "2",
                "--state", str(state_path),
                "--log", str(log_path),
            ]
            with mock.patch.object(sys, "argv", argv):
                search_tuner.main()
            self.assertTrue(state_path.exists())
            iters = load_iterations(log_path)
            self.assertEqual(len(iters), 4)
            self.assertTrue(all(r.get("backend") == "cpp_match_worker" for r in iters))
            self.assertEqual(len(iters[0]["params"]), 14)

    def test_analyze_and_plot_search_spsa_smoke(self):
        from tools.analyze_spsa_log import (
            _json_safe_summary,
            analyze_and_plot,
            format_text_report,
        )

        names = list(resolve_names(profile="fishtest_slim14"))
        initial = {n: int(getattr(C, n)) for n in names}
        optimizer = search_tuner.SPSAOptimizer(
            names,
            initial,
            total_batches=25000,
            A_ratio=0.1,
            match_games=2,
            scale_mode="integer",
            r_scale=0.30,
        )
        with TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            log_path = tmp_dir / "spsa_log.jsonl"
            report_dir = tmp_dir / "report"
            with log_path.open("w", encoding="utf-8", newline="\n") as f:
                f.write(
                    json.dumps(
                        {
                            "event": "start",
                            "timestamp": 1766580000.0,
                            "profile": "fishtest_slim14",
                            "params": names,
                            "start_params": dict(initial),
                            "schedule_iterations": 25000,
                            "r_scale": 0.30,
                            "spsa_a_ratio": 0.1,
                            "nodes": 120000,
                        }
                    )
                    + "\n"
                )
                for it in range(1, 21):
                    probe = optimizer.sample_pair_probe()
                    pts_plus = 1.5 if it % 3 == 0 else (0.5 if it % 3 == 1 else 1.0)
                    penta = (
                        [0, 0, 0, 1, 0]
                        if pts_plus == 1.5
                        else ([0, 1, 0, 0, 0] if pts_plus == 0.5 else [0, 0, 1, 0, 0])
                    )
                    step_rec = optimizer.apply_pair_outcome(
                        probe,
                        pts_plus,
                        match_metadata={"games": 2, "pairs": 1, "penta": penta, "elapsed_s": 4.0},
                    )
                    f.write(
                        json.dumps(
                            {
                                "event": "iteration",
                                "timestamp": 1766580000.0 + it * 4.0,
                                "backend": "cpp_match_worker",
                                "async_spsa": True,
                                "profile": "fishtest_slim14",
                                "params": names,
                                "games": 2,
                                "nodes": 120000,
                                "movetime_ms": 0,
                                "concurrency": 8,
                                **step_rec,
                            }
                        )
                        + "\n"
                    )
            out = analyze_and_plot(log_path, out_dir=report_dir, no_charts=True)
            primary = out["primary"]
            self.assertIn("primary", out)
            for key in ("latest_params", "latest_significant_params", "averaged_params"):
                self.assertIn(key, primary)
            self.assertEqual(len(primary["latest_params"]), 14)
            self.assertTrue((report_dir / "spsa_report.txt").is_file())
            self.assertTrue((report_dir / "spsa_report.md").is_file())
            report_text = format_text_report(primary)
            self.assertIn("LMR_BASE_OFFSET", report_text)
            summary = _json_safe_summary(primary)
            self.assertEqual(len(summary["latest_params"]), 14)


if __name__ == "__main__":
    unittest.main()
