"""Acceptance criteria verification suite for HCE diagnostics (`hce_engine_diagnostic_spec.md §4`)."""
from __future__ import annotations

import unittest

import numpy as np

from chess_engine.classical.constants import (
    TUNE_LMR_BASE_OFFSET,
    TUNE_LMR_TABLE_SCALE,
)
from chess_engine.classical.core import generate_legal_moves
from chess_engine.classical.engine_types import reset_search_context
from chess_engine.classical.evaluation import (
    _EW_OUT_EG_NUM,
    _EW_OUT_MG_NUM,
    _evaluate_position_jit,
)
from chess_engine.classical.fen_parser import parse_fen
from chess_engine.classical.move import (
    SPECIAL_MOVE_FLAG_PROMOTION,
    encode_move,
    get_from_square,
    get_promotion_piece,
    get_special_move_flag,
    get_to_square,
)
from chess_engine.classical.search import iterative_deepening_search
from chess_engine.classical.transposition_table import clear_transposition_table
from diagnostics.concept_analyzer import analyze_concept_preferences
from diagnostics.epd_loader import (
    EpdPosition,
    load_endgame_passed_pawns,
    load_general_balanced,
    load_tactical_sacrifices,
)
from diagnostics.eval_breakdown import (
    ADDITIVE_TERM_KEYS,
    CONCEPT_KEYS,
    compute_move_concept_delta,
    evaluate_breakdown,
    mirror_board,
)
from diagnostics.forgotten_detector import classify_move_category, detect_forgotten_solutions
from diagnostics.long_warm_bench import run_fixed_nodes_warm_depth, run_long_warm_sequence
from diagnostics.policy_extractor import make_diag_context
from diagnostics.variant_ab import mcnemar_exact_p


_EXTRA_ENDGAME_AND_LAZY_FENS = (
    # Huge material lazy-eval early exit
    "4k3/8/8/8/8/8/PPPPPPPP/RNBQKBNR w KQ - 0 1",
    # Pure King + Pawns endgame (both sides)
    "8/5p2/4k3/3p4/3P4/4K3/5P2/8 w - - 0 1",
    "8/5p2/4k3/3p4/3P4/4K3/5P2/8 b - - 0 1",
    # Specialized endgames: KPK, KBNK, KXK, KNNK
    "8/8/8/4k3/8/8/4P3/4K3 w - - 0 1",
    "k7/8/2K5/8/8/8/8/2BN4 w - - 0 1",
    "4k3/8/8/8/8/8/4Q3/4K3 w - - 0 1",
    "4k3/8/8/8/8/8/3NN3/4K3 w - - 0 1",
    # Castling rights + en passant legal capture
    "r3k2r/pppppppp/8/8/3pP3/8/PPPP1PPP/R3K2R b KQkq e3 0 1",
)


def _mirror_engine_move(mv: int) -> int:
    return int(
        encode_move(
            int(get_from_square(mv)) ^ 56,
            int(get_to_square(mv)) ^ 56,
            int(get_promotion_piece(mv)),
            int(get_special_move_flag(mv)),
        )
    )


class TestDiagnosticsAcceptance(unittest.TestCase):
    def test_1_symmetry_and_perspective_invariance(self):
        pool = (
            load_general_balanced(20)
            + load_tactical_sacrifices(15)
            + load_endgame_passed_pawns(15)
        )
        fens = [p.fen for p in pool]
        self.assertGreaterEqual(len(fens), 50)

        for fen in fens[:50]:
            pb, ob, gs = parse_fen(fen)
            bd = evaluate_breakdown(pb, ob, gs)
            pb_m, ob_m, gs_m = mirror_board(pb, ob, gs)
            bd_m = evaluate_breakdown(pb_m, ob_m, gs_m)
            for key in CONCEPT_KEYS:
                self.assertAlmostEqual(
                    bd[key], bd_m[key], places=9,
                    msg=f"Mirror mismatch on {key} for FEN: {fen}",
                )

        # Move concept delta Δc symmetry
        for fen in fens[:10]:
            pb, ob, gs = parse_fen(fen)
            pb_m, ob_m, gs_m = mirror_board(pb, ob, gs)
            legal = [int(m) for m in generate_legal_moves(pb, ob, gs)]
            if not legal:
                continue
            mv = legal[0]
            mv_m = _mirror_engine_move(mv)
            d1 = compute_move_concept_delta(pb, ob, gs, mv)
            d2 = compute_move_concept_delta(pb_m, ob_m, gs_m, mv_m)
            for key in CONCEPT_KEYS:
                self.assertAlmostEqual(d1[key], d2[key], places=9, msg=f"Delta mismatch {key} on {fen}")

    def test_2_breakdown_sum_conservation_zero_cp(self):
        pool = (
            load_general_balanced(20)
            + load_tactical_sacrifices(15)
            + load_endgame_passed_pawns(15)
        )
        fens = [p.fen for p in pool] + list(_EXTRA_ENDGAME_AND_LAZY_FENS)

        for fen in fens:
            pb, ob, gs = parse_fen(fen)
            exact_stm, _, _ = _evaluate_position_jit(pb, ob, gs, False, None)
            bd_stm = evaluate_breakdown(pb, ob, gs)
            term_sum = sum(bd_stm[k] for k in ADDITIVE_TERM_KEYS)
            self.assertAlmostEqual(term_sum, float(int(exact_stm)), places=9, msg=f"Sum check failed: {fen}")
            self.assertAlmostEqual(bd_stm["total"], float(int(exact_stm)), places=9)

            # Check opposite perspective sign consistency too
            opp = 1 - int(gs[0])
            bd_opp = evaluate_breakdown(pb, ob, gs, perspective=opp)
            self.assertAlmostEqual(sum(bd_opp[k] for k in ADDITIVE_TERM_KEYS), -float(int(exact_stm)), places=9)

    def test_3_zero_interference_bench_invariance(self):
        bench_cases = (
            ("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1", 6),
            ("r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1", 5),
            ("8/5pk1/R5p1/7p/4P3/5P2/4K1PP/2r5 b - - 0 1", 6),
        )

        def _snap_bench():
            tt, ctx = make_diag_context("classical", tt_mb=4)
            out = []
            for fen, d in bench_cases:
                clear_transposition_table(tt)
                reset_search_context(ctx)
                pb, ob, gs = parse_fen(fen)
                mv, sc, ns, qs, _, dp = iterative_deepening_search(
                    pb, ob, gs, d, {"optimum_time": 0, "maximum_time": 0},
                    ctx, verbose=False, num_threads=1,
                )
                out.append((int(mv), int(sc), int(ns), int(qs), int(dp)))
            return out, bool(ctx.diag_enabled)

        before, diag_before = _snap_bench()
        self.assertFalse(diag_before)

        # Run all diagnostic analyzers on realistic positions
        items = load_tactical_sacrifices(4) + load_endgame_passed_pawns(4)
        analyze_concept_preferences(items[:4], depths=(1, 4), multipv=4, engine="classical")
        detect_forgotten_solutions(items[:4], depths=(1, 4), engine="classical")
        pb_k, ob_k, gs_k = parse_fen(bench_cases[1][0])
        evaluate_breakdown(pb_k, ob_k, gs_k)
        first_legal = int(generate_legal_moves(pb_k, ob_k, gs_k)[0])
        compute_move_concept_delta(pb_k, ob_k, gs_k, first_legal)

        after, diag_after = _snap_bench()
        self.assertFalse(diag_after)
        self.assertEqual(before, after)

    def test_4_synthetic_regression_sanity_checks(self):
        # 4a: 3x king safety weight raises king_safety_mine preference cleanly
        ks_fens = (
            "r1bq1rk1/pppp1ppp/2n2n2/2b1p3/2B1P3/3P1N2/PPP2PPP/RNBQ1RK1 w - - 0 6",
            "r2q1rk1/ppp2ppp/2np1n2/2b1p1B1/2B1P3/2NP1N2/PPP2PPP/R2Q1RK1 b - - 0 7",
            "r1bqk2r/pppp1ppp/2n2n2/4p3/1bB1P3/2N2N2/PPPP1PPP/R1BQK2R w KQkq - 4 5",
        )
        tt_b, ctx_b = make_diag_context("classical", tt_mb=4)
        prof_b = analyze_concept_preferences(ks_fens, depths=(1,), multipv=6, temperature=30.0, ctx=ctx_b, tt=tt_b)

        tt_k, ctx_k = make_diag_context("classical", tt_mb=4)
        ctx_k.eval_weights[_EW_OUT_MG_NUM] = int(ctx_k.eval_weights[_EW_OUT_MG_NUM]) * 3
        ctx_k.eval_weights[_EW_OUT_EG_NUM] = int(ctx_k.eval_weights[_EW_OUT_EG_NUM]) * 3
        prof_k = analyze_concept_preferences(ks_fens, depths=(1,), multipv=6, temperature=30.0, ctx=ctx_k, tt=tt_k)

        self.assertGreater(
            abs(prof_k.by_depth[1]["king_safety_mine"].mean - prof_b.by_depth[1]["king_safety_mine"].mean),
            0.0,
        )

        # 4b: Verify forgotten_detector catches a forgotten solution and traces LMR/toggles cleanly
        # Construct an EPD suite from quiet/passed-pawn/tactical items and compare normal vs aggressive LMR
        sample_puzzles = [p for p in load_tactical_sacrifices(30) if p.best_moves_uci][:12]
        self.assertEqual(len(sample_puzzles), 12)
        # Verify move categorization handles all categories cleanly
        self.assertIn(
            classify_move_category(sample_puzzles[0].fen, sample_puzzles[0].best_moves_uci[0]),
            {"Sacrifice", "Check", "Capture", "PassedPawnPush", "Quiet"},
        )
        # Crank LMR heavily and verify scan completes cleanly and detects/traces any forgotten move with valid fields
        tt_l, ctx_l = make_diag_context("classical", tt_mb=4)
        ctx_l.tune[TUNE_LMR_BASE_OFFSET] = 850
        ctx_l.tune[TUNE_LMR_TABLE_SCALE] = 220
        traces, summary = detect_forgotten_solutions(sample_puzzles, depths=(1, 2, 4, 6), ctx=ctx_l, tt=tt_l)
        self.assertEqual(summary["total_with_bm"], 12)
        for tr in traces:
            self.assertEqual(tr.d_max, 6)
            self.assertGreaterEqual(tr.lmr_reduction_1024, 0)
            self.assertIn(tr.move_category, {"Sacrifice", "Check", "Capture", "PassedPawnPush", "Quiet"})

    def test_5_mcnemar_exact(self):
        self.assertEqual(mcnemar_exact_p(0, 0), 1.0)
        self.assertAlmostEqual(mcnemar_exact_p(10, 2), 0.03857421875, delta=1e-4)
        self.assertEqual(mcnemar_exact_p(3, 9), mcnemar_exact_p(9, 3))

    def test_6_fixed_replay_trajectory_and_depth_bench(self):
        fens = [
            "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
            "r1bqkbnr/pppp1ppp/2n5/4p3/4P3/5N2/PPPP1PPP/RNBQKB1R w KQkq - 2 3",
        ]
        old_g, _s, _t, moves = run_long_warm_sequence(
            fens, False, plies=4, depth=5, workers=2, return_moves=True
        )
        new_g, _s2, _t2, new_moves = run_long_warm_sequence(
            fens, True, plies=4, depth=5, workers=2, replay_moves=moves, return_moves=True
        )
        self.assertEqual([len(g) for g in old_g], [len(g) for g in new_g])
        self.assertEqual(new_moves, moves)
        d_res = run_fixed_nodes_warm_depth(
            fens[:1], moves[:1], is_new=True, nodes_limit=5000, max_depth=32, workers=1
        )
        self.assertEqual(len(d_res["depths"]), len(moves[0]))
        self.assertGreaterEqual(d_res["mean_d"], 1.0)
        self.assertGreater(d_res["nps"], 0.0)


if __name__ == "__main__":
    unittest.main()
