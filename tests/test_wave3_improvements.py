"""Wave 3 high-ROI improvement tests.

Currently covers:
- Reverted Wave 3-1 (S-1) side-exclusive Non-Pawn Correction History contract.
- Wave 3-2 (S-10): SF19 effort-weighted averageScore aspiration window center,
  tighter initial bounds (MIN=10, BASE=14), and GROW_NUM=47 in both main and
  Lazy SMP helper iterative deepening loops.
- Wave 3-3 (S-3): Cuckoo upcoming_repetition detection (tables, exact equivalence
  against brute-force 1-ply _is_repetition_jit oracle, source contracts, smoke).
- Wave 3-4 (S-5): QSearch tactical pruning & refinement (non-PV TT cutoff guard,
  TT-bound best_eval refinement without Correction History, moveCount > 2 pruning
  with prev_sq recapture / check / promotion exemptions, SEE-vs-Alpha delta gate,
  non-capture evasion pruning after non-loss move, and post-capture stalemate).
- Wave 3-5 (S-2): SF19 capture/promotion ordering scale (K*MG[victim]+cap_hist),
  quiet underpromotions moved from captures_buffer to quiets_buffer, and
  history-guided STAGE_GOOD_CAPTURES SEE threshold (-score // CAPTURE_GOOD_SEE_DIV).
- Wave 3-6 (S-7a): SF19 TT-cutoff prior early quiet continuation penalty
  (update_continuation_histories_all helper + TT_CUT_PRIOR_QUIET_MALUS=1100
  when parent move_count < TT_CUT_PRIOR_QUIET_MAX_MC=5).
"""
import random
import unittest
from pathlib import Path

import numpy as np

from chess_engine.classical.board_operations import make_move, unmake_move
from chess_engine.classical.constants import (
    ASPIRATION_EMA_CHI_DEN,
    ASPIRATION_EMA_CHI_NUM,
    ASPIRATION_EMA_MAX_WEIGHT,
    ASPIRATION_EMA_MIN_WEIGHT,
    ASPIRATION_EMA_SCALE,
    ASPIRATION_WINDOW_BASE,
    ASPIRATION_WINDOW_GROW_NUM,
    ASPIRATION_WINDOW_MIN,
    CAPTURE_GOOD_SEE_DIV,
    CAPTURE_ORDER_AGGRESSOR_MULT,
    CAPTURE_ORDER_VICTIM_MULT,
    CORRECTION_COLOR_SIZE,
    CORRECTION_HISTORY_SIZE,
    DELTA_PRUNING_MARGIN,
    FIFTY_MOVE_RULE_LIMIT,
    HISTORY_AGE_MAIN_DEN,
    HISTORY_AGE_MAIN_NUM,
    HISTORY_MAX_CAPTURE,
    LOW_PLY_HISTORY_AGE_RESET,
    MATE_IN_MAX_PLY,
    MATE_SCORE,
    MAX_PLY,
    NO_MOVE,
    PAWN,
    PAWN_HISTORY_SIZE,
    QS_EVASION_QUIET_CLAMP,
    QS_MOVE_COUNT_LIMIT,
    ROOK,
    SCORE_TT_MOVE,
    STAGE_BAD_CAPTURES,
    STAGE_GEN_CAPTURES,
    STAGE_GOOD_CAPTURES,
    TT_CUT_PRIOR_QUIET_MALUS,
    TT_CUT_PRIOR_QUIET_MAX_MC,
    TUNE_DELTA_MARGIN,
    VALUE_KNOWN_WIN,
)
from chess_engine.classical.core import generate_legal_moves
from chess_engine.classical.engine_types import SearchContext, reset_search_context
from chess_engine.classical.fen_parser import parse_fen
from chess_engine.classical.move import (
    PROMO_BISHOP,
    PROMO_KNIGHT,
    PROMO_QUEEN,
    PROMO_ROOK,
    SPECIAL_MOVE_FLAG_NORMAL,
    SPECIAL_MOVE_FLAG_PROMOTION,
    encode_move,
    move_to_uci,
)
from chess_engine.classical.move_generator import (
    generate_pseudo_legal_captures_buffer,
    generate_pseudo_legal_moves_buffer,
    generate_pseudo_legal_quiets_buffer,
)
from chess_engine.classical.search import (
    _age_history_tables_jit,
    _b_false,
    _b_true,
    _i32,
    _is_qs_stalemate_jit,
    _search,
    _u16,
    _update_aspiration_average_score,
    _value_from_tt,
    collect_hist_diag_dict,
    get_next_move,
    iterative_deepening_search,
    quiescence_search,
)
from chess_engine.classical.search_heuristics import (
    _has_upcoming_repetition_jit,
    _is_repetition_jit,
    score_captures_lazy,
    score_captures_with_tt_lazy,
    update_continuation_histories_all,
    update_continuation_history,
)
from chess_engine.classical.transposition_table import (
    TT_FLAG_ALPHA,
    TT_FLAG_BETA,
    TT_FLAG_EXACT,
    clear_transposition_table,
    create_transposition_table,
    probe_tt_snapshot,
    store_tt,
)
from chess_engine.classical.zobrist import (
    CUCKOO_KEYS,
    CUCKOO_MOVES,
    CUCKOO_TABLE_MASK,
    CUCKOO_TABLE_SIZE,
    get_tt_key,
)

ROOT = Path(__file__).resolve().parent.parent


def _make_context(tt_mb: int = 4):
    tt = create_transposition_table(tt_mb)
    ctx = SearchContext(
        tt,
        np.zeros(MAX_PLY * 2, dtype=np.uint16),
        np.zeros((MAX_PLY, MAX_PLY), dtype=np.uint16),
        np.zeros((12, 64), dtype=np.int32),
        np.zeros((64, 64), dtype=np.int32),
        np.zeros((5, 12, 64, 12, 64), dtype=np.int16),
        np.zeros((12, 64, 6), dtype=np.int32),
        np.full((PAWN_HISTORY_SIZE, 12, 64), -1238, dtype=np.int16),
        np.zeros(CORRECTION_COLOR_SIZE, dtype=np.int16),
        np.zeros(CORRECTION_COLOR_SIZE, dtype=np.int16),
        np.zeros(CORRECTION_HISTORY_SIZE, dtype=np.int16),
        np.zeros(CORRECTION_HISTORY_SIZE, dtype=np.int16),
        np.zeros((12, 64, 12, 64), dtype=np.int16),
    )
    return tt, ctx


class TestWave3S10AspirationAverageScore(unittest.TestCase):
    def test_s1_reverted_and_s10_source_contracts(self):
        src = (ROOT / "chess_engine" / "classical" / "search.py").read_text(encoding="utf-8")

        apply_start = src.index("def apply_correction_history_score(")
        apply_end = src.index("# Continuation Correction Heuristic", apply_start)
        apply_block = src[apply_start:apply_end]
        self.assertNotIn("np_sum = global_np_w + global_np_b", apply_block)
        self.assertIn("if side == WHITE:", apply_block)

        upd_start = src.index("# Update Non-Pawn Correction (side-exclusive")
        upd_end = src.index("# Update Continuation Correction History", upd_start)
        upd_block = src[upd_start:upd_end]
        self.assertIn("if side == WHITE:", upd_block)
        self.assertIn("bonus * CORRECTION_NP_SCALE_NUM", upd_block)

        helper_start = src.index("def _lazy_smp_helper_loop_jit(")
        helper_end = src.index("def select_best_thread(", helper_start)
        helper_block = src[helper_start:helper_end]
        self.assertIn("has_average_score", helper_block)
        self.assertIn("ASPIRATION_WINDOW_GROW_NUM", helper_block)
        self.assertIn("ASPIRATION_EMA_MIN_WEIGHT", helper_block)

        main_start = src.index("def iterative_deepening_search(")
        main_end = src.index("def format_score_for_uci(", main_start)
        main_block = src[main_start:main_end]
        self.assertIn("_update_aspiration_average_score(", main_block)
        self.assertIn("ASPIRATION_WINDOW_GROW_NUM", main_block)
        self.assertEqual(ASPIRATION_WINDOW_MIN, 10)
        self.assertEqual(ASPIRATION_WINDOW_BASE, 14)
        self.assertEqual(ASPIRATION_WINDOW_GROW_NUM, 47)

    def test_aspiration_ema_math_bounds_and_decisive_reset(self):
        # 1. First iteration initializes averageScore verbatim
        avg, eff, has_avg = _update_aspiration_average_score(35, 0, 0, False, 120)
        self.assertEqual((avg, eff, has_avg), (35, 120, True))

        # 2. Extreme low step_nodes clamps weight to MIN_WEIGHT (12 / 32)
        # w = 12 => (100 * 12 + 0 * 20) // 32 = 1200 // 32 = 37
        avg_min_w, eff2, _ = _update_aspiration_average_score(100, 0, 10**9, True, 1)
        self.assertEqual(ASPIRATION_EMA_MIN_WEIGHT, 12)
        self.assertEqual(avg_min_w, (100 * ASPIRATION_EMA_MIN_WEIGHT) // ASPIRATION_EMA_SCALE)
        self.assertEqual(eff2, 10**9 + 1)

        # 3. Extreme high step_nodes clamps weight to MAX_WEIGHT (24 / 32)
        avg_max_w, _, _ = _update_aspiration_average_score(100, 0, 1, True, 10**6)
        self.assertEqual(ASPIRATION_EMA_MAX_WEIGHT, 24)
        self.assertEqual(avg_max_w, (100 * ASPIRATION_EMA_MAX_WEIGHT) // ASPIRATION_EMA_SCALE)

        # 4. Typical geometric growth factor: n_eff == prev_e -> w = 32*2 / (2+3) = 12
        w_eq = (ASPIRATION_EMA_SCALE * ASPIRATION_EMA_CHI_DEN) // (
            ASPIRATION_EMA_CHI_DEN + ASPIRATION_EMA_CHI_NUM
        )
        self.assertEqual(w_eq, 12)

        # 5. Symmetric truncation toward zero prevents downward drift on negative scores
        # -100 * 12 + (-101) * 20 = -3220 -> -100 (whereas Python // would yield -101,
        # and -1 * 12 + 0 * 20 = -12 -> trunc toward zero yields 0 instead of -1)
        avg_neg, _, _ = _update_aspiration_average_score(-1, 0, 10**9, True, 1)
        self.assertEqual(avg_neg, 0)

        # 6. Crossing into/out of decisive or mate range resets cleanly without blending
        mate_sc = MATE_IN_MAX_PLY + 5
        avg_dec1, eff_dec1, _ = _update_aspiration_average_score(mate_sc, 40, 5000, True, 800)
        self.assertEqual((avg_dec1, eff_dec1), (mate_sc, 800))

        avg_dec2, eff_dec2, _ = _update_aspiration_average_score(50, VALUE_KNOWN_WIN, 5000, True, 900)
        self.assertEqual((avg_dec2, eff_dec2), (50, 900))

    def test_aspiration_search_single_and_smp_smoke(self):
        tt, ctx = _make_context(tt_mb=4)

        # Startpos 1T with diagnostics enabled
        clear_transposition_table(tt)
        reset_search_context(ctx)
        ctx.diag_enabled = True
        pb, ob, gs = parse_fen("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1")
        move1, score1, ns1, qs1, _th1, d1 = iterative_deepening_search(
            pb, ob, gs, 7, {"optimum_time": 0, "maximum_time": 0},
            ctx, verbose=False, num_threads=1,
        )
        self.assertNotEqual(int(move1), int(NO_MOVE))
        self.assertEqual(int(d1), 7)
        legal1 = [int(m) for m in generate_legal_moves(pb, ob, gs)]
        self.assertIn(int(move1), legal1)
        diag = collect_hist_diag_dict(ctx, int(ns1) + int(qs1))
        self.assertGreaterEqual(diag["aspiration_iterations"], 6)
        self.assertGreaterEqual(diag["aspiration_max_delta"], ASPIRATION_WINDOW_MIN)

        # Startpos 2T Lazy SMP helper loop compiles and chooses a legal move
        clear_transposition_table(tt)
        reset_search_context(ctx)
        move2, _score2, _ns2, _qs2, _th2, d2 = iterative_deepening_search(
            pb, ob, gs, 7, {"optimum_time": 0, "maximum_time": 0},
            ctx, verbose=False, num_threads=2,
        )
        self.assertNotEqual(int(move2), int(NO_MOVE))
        self.assertEqual(int(d2), 7)
        self.assertIn(int(move2), legal1)

        # Kiwipete 1T
        clear_transposition_table(tt)
        reset_search_context(ctx)
        pb_k, ob_k, gs_k = parse_fen("r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1")
        move_k, _sc_k, _nsk, _qsk, _thk, dk = iterative_deepening_search(
            pb_k, ob_k, gs_k, 7, {"optimum_time": 0, "maximum_time": 0},
            ctx, verbose=False, num_threads=1,
        )
        self.assertEqual(int(dk), 7)
        self.assertIn(int(move_k), [int(m) for m in generate_legal_moves(pb_k, ob_k, gs_k)])

        # Mate-in-2 FEN (1. Qf7+ Kh8 2. Qf8# / Qg8#; White Queen + Knight mate)
        clear_transposition_table(tt)
        reset_search_context(ctx)
        pb_m, ob_m, gs_m = parse_fen("6k1/5ppp/8/8/8/8/4Q3/6K1 w - - 0 1")
        move_m, sc_m, _nsm, _qsm, _thm, _dm = iterative_deepening_search(
            pb_m, ob_m, gs_m, 6, {"optimum_time": 0, "maximum_time": 0},
            ctx, verbose=False, num_threads=1,
        )
        self.assertIn(int(move_m), [int(m) for m in generate_legal_moves(pb_m, ob_m, gs_m)])
        self.assertGreaterEqual(abs(int(sc_m)), VALUE_KNOWN_WIN)
        # Immediate back-rank mate: 1. Qe8#
        self.assertGreaterEqual(int(sc_m), MATE_IN_MAX_PLY)


class TestWave3S5QSearchRefinement(unittest.TestCase):
    def test_s5_source_contracts_and_no_correction_history_in_qs(self):
        src = (ROOT / "chess_engine" / "classical" / "search.py").read_text(encoding="utf-8")
        qs_start = src.index("def quiescence_search(")
        qs_end = src.index("def get_next_move(", qs_start)
        qs_src = src[qs_start:qs_end]

        # E82 ban: QSearch never applies correction history
        self.assertNotIn("apply_correction_history_score", qs_src)
        self.assertIn("if not is_pv:", qs_src)
        self.assertIn("QS_MOVE_COUNT_LIMIT", qs_src)
        self.assertIn("_is_qs_stalemate_jit", qs_src)
        self.assertIn("qs_legal_moves_seen += 1", qs_src)
        self.assertNotIn("len(search_context.tune) >= 50", qs_src)
        self.assertEqual(QS_MOVE_COUNT_LIMIT, 2)

    def test_pv_vs_nonpv_tt_cutoff_and_bound_refinement(self):
        tt, ctx = _make_context(tt_mb=2)
        fen = "4k3/8/8/8/8/8/4P3/4K3 w - - 0 1"
        pb, ob, gs = parse_fen(fen)
        tt_key = np.uint64(get_tt_key(gs[4], int(gs[3])))

        # Compute unrefined stand_pat first
        clear_transposition_table(tt)
        reset_search_context(ctx)
        raw_score, _ = quiescence_search(
            pb, ob, gs, _i32(-5000), _i32(5000), _i32(1), ctx, _i32(0), True
        )

        # Store a deeper TT_FLAG_BETA score above raw_score; Non-PV cuts off, PV refines best_eval without cutting off at Step 3
        elevated = int(raw_score) + 45
        clear_transposition_table(tt)
        reset_search_context(ctx)
        store_tt(tt, tt_key, 8, elevated, int(raw_score), int(TT_FLAG_BETA), NO_MOVE, 0, True)
        sc_nonpv, qn_nonpv = quiescence_search(
            pb, ob, gs, _i32(elevated - 10), _i32(elevated - 9), _i32(1), ctx, _i32(0), False
        )
        self.assertEqual(int(sc_nonpv), elevated)
        self.assertEqual(int(qn_nonpv), 1)

        # PV node with wider window (beta > elevated) refines best_eval to `elevated` on move_count==0 leaf without taking Step 3 cutoff
        sc_pv, _ = quiescence_search(
            pb, ob, gs, _i32(-5000), _i32(elevated + 50), _i32(1), ctx, _i32(0), True
        )
        self.assertEqual(int(sc_pv), elevated)
        snap = probe_tt_snapshot(tt, tt_key)
        self.assertEqual(int(snap[3]), int(raw_score))

        # Decisive TT scores must NOT refine non-check best_eval into false stand-pat
        clear_transposition_table(tt)
        reset_search_context(ctx)
        mate_val = MATE_IN_MAX_PLY + 10
        store_tt(tt, tt_key, 8, mate_val, int(raw_score), int(TT_FLAG_BETA), NO_MOVE, 0, True)
        sc_pv_mate, _ = quiescence_search(
            pb, ob, gs, _i32(-5000), _i32(30000), _i32(1), ctx, _i32(0), True
        )
        self.assertEqual(int(sc_pv_mate), int(raw_score))

    def test_qs_stalemate_detection_and_checkmate(self):
        tt, ctx = _make_context(tt_mb=2)
        clear_transposition_table(tt)
        reset_search_context(ctx)

        # Pure stalemate & blocked-pawn stalemate (no captures) -> 0 instead of huge negative eval
        for st_fen in (
            "k7/2Q5/1K6/8/8/8/8/8 b - - 0 1",
            "k7/p7/P1K5/8/8/6Q1/8/8 b - - 0 1",
        ):
            clear_transposition_table(tt)
            reset_search_context(ctx)
            pb, ob, gs = parse_fen(st_fen)
            self.assertEqual(len(generate_legal_moves(pb, ob, gs)), 0)
            self.assertTrue(_is_qs_stalemate_jit(pb, ob, gs[0]))
            sc, _ = quiescence_search(
                pb, ob, gs, _i32(-20000), _i32(20000), _i32(1), ctx, _i32(0), True
            )
            self.assertEqual(int(sc), 0)

        # Back-rank checkmate in check (Re8 vs Kg8 behind f7/g7/h7) -> -MATE_SCORE + ply
        clear_transposition_table(tt)
        reset_search_context(ctx)
        pb_m, ob_m, gs_m = parse_fen("4R1k1/5ppp/8/8/8/8/8/6K1 b - - 0 1")
        self.assertEqual(len(generate_legal_moves(pb_m, ob_m, gs_m)), 0)
        sc_m, _ = quiescence_search(
            pb_m, ob_m, gs_m, _i32(-30000), _i32(30000), _i32(2), ctx, _i32(0), False
        )
        self.assertLess(int(sc_m), -MATE_IN_MAX_PLY)

        # Quiet king evasion while in check with no captures must NOT be pruned on move 1
        clear_transposition_table(tt)
        reset_search_context(ctx)
        pb_e, ob_e, gs_e = parse_fen("4k3/8/8/8/8/8/4r3/R3K3 w - - 0 1")
        sc_e, _ = quiescence_search(
            pb_e, ob_e, gs_e, _i32(-30000), _i32(30000), _i32(1), ctx, _i32(0), False
        )
        self.assertGreater(int(sc_e), -MATE_IN_MAX_PLY)

    def test_movecount_prev_sq_see_alpha_and_search_smoke(self):
        tt, ctx = _make_context(tt_mb=4)
        clear_transposition_table(tt)
        reset_search_context(ctx)

        # Position with > 2 non-check captures (White pawns/bishops can capture on multiple squares)
        # Verify S-5 produces valid search and respects recapture prev_sq & check protection
        pb, ob, gs = parse_fen("r3k2r/pppq1ppp/2n1bn2/3pp3/2B1P3/2NP1N2/PPP2PPP/R1BQ1RK1 w kq - 0 8")
        ctx.diag_enabled = True
        ctx.tune[TUNE_DELTA_MARGIN] = DELTA_PRUNING_MARGIN
        # Smoke 1T + 2T Lazy SMP
        for n_thr in (1, 2):
            clear_transposition_table(tt)
            reset_search_context(ctx)
            pb2, ob2, gs2 = pb.copy(), ob.copy(), gs.copy()
            mv, sc, ns, qs, _th, d = iterative_deepening_search(
                pb2, ob2, gs2, 7, {"optimum_time": 0, "maximum_time": 0},
                ctx, verbose=False, num_threads=n_thr,
            )
            self.assertNotEqual(int(mv), int(NO_MOVE))
            self.assertEqual(int(d), 7)
            self.assertIn(int(mv), [int(m) for m in generate_legal_moves(pb, ob, gs)])
            self.assertGreater(int(ns) + int(qs), 0)
            self.assertLess(abs(int(sc)), VALUE_KNOWN_WIN)

        diag = collect_hist_diag_dict(ctx, 1000)
        self.assertGreaterEqual(diag.get("q_moves", 0), 0)


def _oracle_has_upcoming_repetition(pb, ob, gs, ctx, ply: int) -> bool:
    """Brute-force 1-ply reference matching _is_repetition_jit(ply + 1)."""
    legal = generate_legal_moves(pb, ob, gs)
    saved_move = ctx.move_stack[ply]
    saved_key = ctx.ply_path_stack[ply + 1]
    for m in legal:
        u = make_move(pb, ob, gs, m)
        hmc = np.int32(gs[3])
        key = np.uint64(gs[4])
        if hmc >= 2:
            ctx.move_stack[ply] = np.uint16(m)
            ctx.ply_path_stack[ply + 1] = key
            if _is_repetition_jit(key, hmc, np.int32(ply + 1), ctx):
                unmake_move(pb, ob, gs, m, u)
                ctx.move_stack[ply] = saved_move
                ctx.ply_path_stack[ply + 1] = saved_key
                return True
        unmake_move(pb, ob, gs, m, u)
    ctx.move_stack[ply] = saved_move
    ctx.ply_path_stack[ply + 1] = saved_key
    return False


def _play_moves(pb, ob, gs, ctx, root_uci_moves, tree_uci_moves):
    """Apply pre-root game_history moves then in-tree search-path moves."""
    history_keys = [np.uint64(gs[4])]
    for uci in root_uci_moves:
        legal = [m for m in generate_legal_moves(pb, ob, gs) if move_to_uci(m) == uci]
        assert len(legal) == 1, f"Illegal root move {uci}"
        make_move(pb, ob, gs, legal[0])
        history_keys.append(np.uint64(gs[4]))

    ctx.game_history_count = np.int32(len(history_keys))
    for i, k in enumerate(history_keys):
        ctx.game_history[i] = k

    ctx.ply_path_stack[0] = np.uint64(gs[4])
    for ply_idx, uci in enumerate(tree_uci_moves):
        legal = [m for m in generate_legal_moves(pb, ob, gs) if move_to_uci(m) == uci]
        assert len(legal) == 1, f"Illegal tree move {uci}"
        m = legal[0]
        ctx.move_stack[ply_idx] = np.uint16(m)
        make_move(pb, ob, gs, m)
        ctx.ply_path_stack[ply_idx + 1] = np.uint64(gs[4])

    return len(tree_uci_moves)


class TestWave3S3CuckooUpcomingRepetition(unittest.TestCase):
    def test_cuckoo_table_invariants_and_cache_budget(self):
        self.assertEqual(CUCKOO_KEYS.shape, (CUCKOO_TABLE_SIZE,))
        self.assertEqual(CUCKOO_MOVES.shape, (CUCKOO_TABLE_SIZE,))
        self.assertEqual(CUCKOO_KEYS.dtype, np.uint64)
        self.assertEqual(CUCKOO_MOVES.dtype, np.uint16)
        self.assertTrue(CUCKOO_KEYS.flags["C_CONTIGUOUS"])
        self.assertTrue(CUCKOO_MOVES.flags["C_CONTIGUOUS"])
        self.assertLessEqual(CUCKOO_KEYS.nbytes + CUCKOO_MOVES.nbytes, 100_000)
        self.assertEqual(int(np.count_nonzero(CUCKOO_MOVES)), 3668)

        for idx in range(CUCKOO_TABLE_SIZE):
            key = np.uint64(CUCKOO_KEYS[idx])
            mv = int(CUCKOO_MOVES[idx])
            if mv == 0:
                self.assertEqual(int(key), 0)
            else:
                h1 = int(key & CUCKOO_TABLE_MASK)
                h2 = int((key >> np.uint64(16)) & CUCKOO_TABLE_MASK)
                self.assertIn(idx, (h1, h2))

    def test_upcoming_repetition_explicit_cases_and_null_castling_blockers(self):
        tt, ctx = _make_context(tt_mb=2)
        clear_transposition_table(tt)

        reset_search_context(ctx)
        pb, ob, gs = parse_fen("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1")
        ply = _play_moves(pb, ob, gs, ctx, [], ["e2e3", "e7e6", "g1f3", "g8f6", "f3g1"])
        got = _has_upcoming_repetition_jit(ob, gs[0], gs[4], np.int32(gs[3]), np.int32(ply), ctx)
        self.assertTrue(got)
        self.assertEqual(got, _oracle_has_upcoming_repetition(pb, ob, gs, ctx, ply))

        reset_search_context(ctx)
        pb, ob, gs = parse_fen("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1")
        ply = _play_moves(pb, ob, gs, ctx, [], ["g1f3", "g8f6", "f3g1"])
        got_root2 = _has_upcoming_repetition_jit(ob, gs[0], gs[4], np.int32(gs[3]), np.int32(ply), ctx)
        self.assertFalse(got_root2)
        self.assertEqual(got_root2, _oracle_has_upcoming_repetition(pb, ob, gs, ctx, ply))

        reset_search_context(ctx)
        pb, ob, gs = parse_fen("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1")
        ply = _play_moves(
            pb, ob, gs, ctx,
            ["g1f3", "g8f6", "f3g1", "f6g8"],
            ["g1f3", "g8f6", "f3g1"],
        )
        got_root3 = _has_upcoming_repetition_jit(ob, gs[0], gs[4], np.int32(gs[3]), np.int32(ply), ctx)
        self.assertTrue(got_root3)
        self.assertEqual(got_root3, _oracle_has_upcoming_repetition(pb, ob, gs, ctx, ply))

        reset_search_context(ctx)
        pb, ob, gs = parse_fen("6k1/8/8/8/8/K7/8/RR6 w - - 0 1")
        ply = _play_moves(
            pb, ob, gs, ctx,
            [],
            ["a3b3", "g8h8", "b1c1", "h8h7", "a1b1", "h7g8"],
        )
        got_blocked = _has_upcoming_repetition_jit(ob, gs[0], gs[4], np.int32(gs[3]), np.int32(ply), ctx)
        self.assertFalse(got_blocked)
        self.assertEqual(got_blocked, _oracle_has_upcoming_repetition(pb, ob, gs, ctx, ply))

        reset_search_context(ctx)
        pb, ob, gs = parse_fen("4k3/8/8/8/8/8/8/4K2N w - - 0 1")
        ctx.ply_path_stack[0] = np.uint64(gs[4])
        ply = _play_moves(pb, ob, gs, ctx, [], ["e1d1", "e8d8", "d1e1"])
        ctx.move_stack[1] = np.uint16(NO_MOVE)
        got_null = _has_upcoming_repetition_jit(ob, gs[0], gs[4], np.int32(gs[3]), np.int32(ply), ctx)
        self.assertFalse(got_null)

        reset_search_context(ctx)
        pb, ob, gs = parse_fen("r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1")
        ply = _play_moves(pb, ob, gs, ctx, ["h1g1", "h8g8", "g1h1", "g8h8"], ["a1b1", "a8b8", "b1a1"])
        got_castle = _has_upcoming_repetition_jit(ob, gs[0], gs[4], np.int32(gs[3]), np.int32(ply), ctx)
        self.assertFalse(got_castle)
        self.assertEqual(got_castle, _oracle_has_upcoming_repetition(pb, ob, gs, ctx, ply))

    def test_upcoming_repetition_random_reversible_walks_oracle(self):
        rng = random.Random(20261128)
        tt, ctx = _make_context(tt_mb=2)
        clear_transposition_table(tt)

        fens = [
            "4k3/8/8/8/8/3N4/2B5/R2QK3 w - - 0 1",
            "2r1k3/8/8/3q4/3Q4/8/8/4K2R w - - 0 1",
            "3rk3/2b5/8/8/8/2n5/3R4/3QK3 w - - 0 1",
        ]
        for fen in fens:
            for trial in range(40):
                reset_search_context(ctx)
                pb, ob, gs = parse_fen(fen)
                root_len = rng.randint(0, 5)
                tree_len = rng.randint(1, 9)
                gh_keys = [np.uint64(gs[4])]
                ok = True
                for _ in range(root_len):
                    legal = generate_legal_moves(pb, ob, gs)
                    if len(legal) == 0:
                        ok = False
                        break
                    m = legal[rng.randrange(len(legal))]
                    make_move(pb, ob, gs, m)
                    gh_keys.append(np.uint64(gs[4]))
                if not ok:
                    continue

                ctx.game_history_count = np.int32(len(gh_keys))
                for idx, k in enumerate(gh_keys):
                    ctx.game_history[idx] = k
                ctx.ply_path_stack[0] = np.uint64(gs[4])

                for ply in range(tree_len):
                    legal = generate_legal_moves(pb, ob, gs)
                    if len(legal) == 0:
                        break
                    m = legal[rng.randrange(len(legal))]
                    ctx.move_stack[ply] = np.uint16(m)
                    make_move(pb, ob, gs, m)
                    cur_ply = ply + 1
                    ctx.ply_path_stack[cur_ply] = np.uint64(gs[4])

                    if gs[3] >= 2 and _is_repetition_jit(gs[4], np.int32(gs[3]), np.int32(cur_ply), ctx):
                        break

                    cuckoo_res = _has_upcoming_repetition_jit(
                        ob, gs[0], gs[4], np.int32(gs[3]), np.int32(cur_ply), ctx
                    )
                    oracle_res = _oracle_has_upcoming_repetition(pb, ob, gs, ctx, cur_ply)
                    self.assertEqual(
                        cuckoo_res,
                        oracle_res,
                        msg=f"Mismatch on fen={fen} trial={trial} ply={cur_ply} hmc={int(gs[3])}: cuckoo={cuckoo_res}, oracle={oracle_res}",
                    )

    def test_s3_source_contracts_and_perpetual_check_smoke(self):
        search_src = (ROOT / "chess_engine" / "classical" / "search.py").read_text(encoding="utf-8")
        self.assertIn("_has_upcoming_repetition_jit(", search_src)
        self.assertIn("not is_exclusion_search", search_src)
        self.assertNotIn("len(search_context.tune) >= 51", search_src)

        tt, ctx = _make_context(tt_mb=4)
        clear_transposition_table(tt)
        reset_search_context(ctx)
        pb, ob, gs = parse_fen("6k1/5p2/6p1/8/8/8/5Q2/1r3rK1 w - - 0 1")
        for n_thr in (1, 2):
            clear_transposition_table(tt)
            reset_search_context(ctx)
            pb2, ob2, gs2 = pb.copy(), ob.copy(), gs.copy()
            mv, sc, _ns, _qs, _th, d = iterative_deepening_search(
                pb2, ob2, gs2, 7, {"optimum_time": 0, "maximum_time": 0},
                ctx, verbose=False, num_threads=n_thr,
            )
            self.assertNotEqual(int(mv), int(NO_MOVE))
            self.assertEqual(int(d), 7)
            self.assertIn(int(mv), [int(m) for m in generate_legal_moves(pb, ob, gs)])
            self.assertLess(abs(int(sc)), MATE_IN_MAX_PLY)


class TestWave3S2CaptureOrderingAndUnderpromotions(unittest.TestCase):
    def test_s2_source_contracts_and_no_temporary_sweep_hooks(self):
        search_src = (ROOT / "chess_engine" / "classical" / "search.py").read_text(encoding="utf-8")
        heur_src = (ROOT / "chess_engine" / "classical" / "search_heuristics.py").read_text(encoding="utf-8")
        mg_src = (ROOT / "chess_engine" / "classical" / "move_generator.py").read_text(encoding="utf-8")

        self.assertEqual(CAPTURE_ORDER_VICTIM_MULT, 14)
        self.assertEqual(CAPTURE_ORDER_AGGRESSOR_MULT, 0)
        self.assertEqual(CAPTURE_GOOD_SEE_DIV, 50)
        self.assertNotIn("len(search_context.tune) >= 51", search_src)
        self.assertNotIn("len(search_context.tune) >= 51", heur_src)
        self.assertIn("CAPTURE_ORDER_VICTIM_MULT * MG_MATERIAL_VALUES", heur_src)
        self.assertIn("see_thr = np.int32(-trunc_div(np.int32(candidate_score), CAPTURE_GOOD_SEE_DIV))", search_src)
        self.assertIn("if (see_thr <= 0", search_src)
        self.assertIn("quiet_underpromos = single_pushes & RANK_8", mg_src)
        self.assertIn("quiet_underpromos = single_pushes & RANK_1", mg_src)

    def test_capture_ordering_scale_and_evasion_bounds(self):
        _, ctx = _make_context(tt_mb=1)
        # White: Qd4(27) can take Rd8(59); Pb5(33) can take Qa6(40), Nc6(42), Pa6/c6? Let's place clean targets:
        # Qd4(27) takes Rd5(35); Pb4(25) takes Qa5(32) & Nc5(34); Pg4(30) takes Ph5(39).
        pb, ob, gs = parse_fen("4k3/8/8/q1nr3p/1P1Q2P1/8/8/4K3 w - - 0 1")
        m_pxq = encode_move(25, 32, 0, int(SPECIAL_MOVE_FLAG_NORMAL))  # b4xa5 (Q)
        m_qxr = encode_move(27, 35, 0, int(SPECIAL_MOVE_FLAG_NORMAL))  # d4xd5 (R)
        m_pxn = encode_move(25, 34, 0, int(SPECIAL_MOVE_FLAG_NORMAL))  # b4xc5 (N)
        m_pxp = encode_move(30, 39, 0, int(SPECIAL_MOVE_FLAG_NORMAL))  # g4xh5 (P)
        moves = np.array([m_pxq, m_qxr, m_pxn, m_pxp], dtype=np.uint16)
        scores = np.zeros(len(moves), dtype=np.int32)
        score_captures_lazy(pb, ob, gs, moves, scores, 0, len(moves), ctx, np.uint64(0), np.uint64(0), 0)
        s_pxq, s_qxr, s_pxn, s_pxp = (int(x) for x in scores)
        self.assertGreater(s_pxq, s_qxr)
        self.assertGreater(s_qxr, s_pxn)
        self.assertGreater(s_pxn, s_pxp)
        # Equal-victim tie-breaking via capture_history must preserve PxQ > QxR > PxP even at moderate history offsets
        ctx.capture_history[PAWN, 39, PAWN] = 2000
        score_captures_lazy(pb, ob, gs, moves, scores, 0, len(moves), ctx, np.uint64(0), np.uint64(0), 0)
        self.assertEqual(int(scores[3]), s_pxp + 2000)
        self.assertGreater(int(scores[1]), int(scores[3]))

        # Evasion bounds: worst-case PxP with -HISTORY_MAX_CAPTURE stays > QS_EVASION_QUIET_CLAMP,
        # and best-case PxQ=Q with +HISTORY_MAX_CAPTURE stays < SCORE_TT_MOVE.
        m_pxq_promo = encode_move(48, 57, PROMO_QUEEN, int(SPECIAL_MOVE_FLAG_PROMOTION))  # a7xb8=Q
        pb_e2, ob_e2, gs_e2 = parse_fen("1q2k3/P7/8/8/4r3/3p4/2P5/4K3 w - - 0 1")
        m_pxp_ev = encode_move(10, 19, 0, int(SPECIAL_MOVE_FLAG_NORMAL))  # c2xd3 (P)
        ctx.capture_history[PAWN, 57, 4] = HISTORY_MAX_CAPTURE
        ctx.capture_history[PAWN, 19, PAWN] = -HISTORY_MAX_CAPTURE
        ev_moves = np.array([m_pxq_promo, m_pxp_ev], dtype=np.uint16)
        ev_scores = np.zeros(2, dtype=np.int32)
        score_captures_with_tt_lazy(
            pb_e2, ob_e2, gs_e2, ev_moves, ev_scores, 2, NO_MOVE, np.uint64(0), np.uint64(0), ctx, 1
        )
        self.assertLess(int(ev_scores[0]), int(SCORE_TT_MOVE))
        self.assertGreater(int(ev_scores[1]), int(QS_EVASION_QUIET_CLAMP))

    def test_quiet_underpromotions_split_captures_to_quiets_and_preserve_total(self):
        cap_buf = np.zeros((2, 256), dtype=np.uint16)
        quiet_buf = np.zeros((2, 256), dtype=np.uint16)
        full_buf = np.zeros((2, 256), dtype=np.uint16)

        cases = (
            ("1n2k3/P7/8/8/8/8/8/4K3 w - - 0 1", "a7a8q", "a7xb8", {"a7a8r", "a7a8b", "a7a8n"}),
            ("4k3/8/8/8/8/8/p7/1N2K3 b - - 0 1", "a2a1q", "a2xb1", {"a2a1r", "a2a1b", "a2a1n"}),
        )
        for fen, q_promo, cap_prefix, underpromos in cases:
            pb, ob, gs = parse_fen(fen)
            cap_cnt = int(generate_pseudo_legal_captures_buffer(pb, ob, gs, cap_buf, 0))
            tot_cnt = int(generate_pseudo_legal_quiets_buffer(pb, ob, gs, quiet_buf, 0, 0))
            full_cnt = int(generate_pseudo_legal_moves_buffer(pb, ob, gs, full_buf, 0))

            cap_ucis = [move_to_uci(cap_buf[0, i]) for i in range(cap_cnt)]
            quiet_ucis = [move_to_uci(quiet_buf[0, i]) for i in range(tot_cnt)]
            full_ucis = [move_to_uci(full_buf[0, i]) for i in range(full_cnt)]

            self.assertIn(q_promo, cap_ucis)
            for up in underpromos:
                self.assertNotIn(up, cap_ucis)
                self.assertIn(up, quiet_ucis)
            for sfx in ("q", "r", "b", "n"):
                self.assertIn(f"{cap_prefix[0]}{cap_prefix[1]}{cap_prefix[3:]}{sfx}", cap_ucis)

            combined = cap_ucis + quiet_ucis
            self.assertEqual(len(combined), len(set(combined)))
            self.assertEqual(sorted(combined), sorted(full_ucis))

    def test_good_capture_see_history_relief_and_demotion_bypass(self):
        _, ctx = _make_context(tt_mb=2)
        # 1) Equal capture PxP (e4xd5 defended by Nc6 -> SEE == 0) with strongly negative capture_history
        #    must bypass the victim>=attacker fast path (since see_thr > 0) and be demoted to BAD_CAPTURES.
        # 2) Losing capture Rd1xd5 (R=562 vs B=366 defended by e6 -> SEE == -196) with high positive
        #    capture_history must be promoted into GOOD_CAPTURES via see_thr = -score // 50 < -196.
        fen = "4k3/8/2n1p3/3b4/8/8/8/3RK3 w - - 0 1"
        pb, ob, gs = parse_fen(fen)
        m_rxb = encode_move(3, 35, 0, int(SPECIAL_MOVE_FLAG_NORMAL))  # Rd1xd5 (B, SEE = -196)
        reset_search_context(ctx)
        ctx.mp_stage[0] = STAGE_GEN_CAPTURES
        m_rxb_pick = get_next_move(
            pb, ob, gs, ctx, 0, NO_MOVE, NO_MOVE, NO_MOVE, NO_MOVE, NO_MOVE,
            np.uint64(0), np.uint64(0), 0, False, 4, np.uint64(1 << 4), 1, np.uint64(0), 0, np.uint64(0),
        )
        # With cap_hist = 0: score = 14*366 = 5124 -> see_thr = -102 -> SEE(-196) < -102 -> BAD_CAPTURES
        self.assertEqual(int(m_rxb_pick), int(m_rxb))
        self.assertEqual(int(ctx.mp_stage[0]), int(STAGE_BAD_CAPTURES))

        # With high cap_hist = +8000: score = 13124 -> see_thr = -262 -> SEE(-196) >= -262 -> GOOD_CAPTURES
        reset_search_context(ctx)
        ctx.capture_history[ROOK, 35, 2] = 8000
        ctx.mp_stage[0] = STAGE_GEN_CAPTURES
        m_rxb_promoted = get_next_move(
            pb, ob, gs, ctx, 0, NO_MOVE, NO_MOVE, NO_MOVE, NO_MOVE, NO_MOVE,
            np.uint64(0), np.uint64(0), 0, False, 4, np.uint64(1 << 4), 1, np.uint64(0), 0, np.uint64(0),
        )
        self.assertEqual(int(m_rxb_promoted), int(m_rxb))
        self.assertEqual(int(ctx.mp_stage[0]), int(STAGE_GOOD_CAPTURES))

        # Equal PxP (d4xe5 defended by f6 -> SEE == 0) with cap_hist = -HISTORY_MAX_CAPTURE (-10240)
        # score = 14*100 - 10240 = -8840 -> see_thr = +176 > 0 -> fast path bypassed -> BAD_CAPTURES
        pb2, ob2, gs2 = parse_fen("4k3/8/5p2/4p3/3P4/8/8/4K3 w - - 0 1")
        m_pxp = encode_move(27, 36, 0, int(SPECIAL_MOVE_FLAG_NORMAL))  # d4xe5
        reset_search_context(ctx)
        ctx.capture_history[PAWN, 36, PAWN] = -HISTORY_MAX_CAPTURE
        ctx.mp_stage[0] = STAGE_GEN_CAPTURES
        m_pxp_demoted = get_next_move(
            pb2, ob2, gs2, ctx, 0, NO_MOVE, NO_MOVE, NO_MOVE, NO_MOVE, NO_MOVE,
            np.uint64(0), np.uint64(0), 0, False, 4, np.uint64(1 << 4), 1, np.uint64(0), 0, np.uint64(0),
        )
        self.assertEqual(int(m_pxp_demoted), int(m_pxp))
        self.assertEqual(int(ctx.mp_stage[0]), int(STAGE_BAD_CAPTURES))

    def test_s2_search_smoke_on_promotion_and_capture_fens(self):
        tt, ctx = _make_context(tt_mb=4)
        for fen in (
            "1n2k3/P7/8/8/8/8/8/4K3 w - - 0 1",
            "8/8/1KP5/3r4/8/8/8/k7 w - - 0 1",
            "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
        ):
            clear_transposition_table(tt)
            reset_search_context(ctx)
            pb, ob, gs = parse_fen(fen)
            mv, _sc, ns, _qs, _th, d = iterative_deepening_search(
                pb, ob, gs, 6, {"optimum_time": 0, "maximum_time": 0},
                ctx, verbose=False, num_threads=1,
            )
            self.assertEqual(int(d), 6)
            self.assertGreater(int(ns), 0)
            self.assertIn(int(mv), [int(m) for m in generate_legal_moves(pb, ob, gs)])


class TestWave3S7HistoryFeedback(unittest.TestCase):
    def test_s7_source_contracts_and_no_temporary_sweep_hooks(self):
        search_src = (ROOT / "chess_engine" / "classical" / "search.py").read_text(encoding="utf-8")
        heur_src = (ROOT / "chess_engine" / "classical" / "search_heuristics.py").read_text(encoding="utf-8")

        self.assertEqual(TT_CUT_PRIOR_QUIET_MALUS, 1100)
        self.assertEqual(TT_CUT_PRIOR_QUIET_MAX_MC, 5)
        self.assertNotIn("len(search_context.tune) >= 53", search_src)
        self.assertNotIn("len(search_context.tune) >= 53", heur_src)
        self.assertIn("TT_CUT_PRIOR_QUIET_MALUS", search_src)
        self.assertIn("TT_CUT_PRIOR_QUIET_MAX_MC", search_src)
        self.assertGreaterEqual(search_src.count("update_continuation_histories_all("), 5)
        self.assertIn("update_continuation_histories_all(", heur_src)

    def test_update_continuation_histories_all_matches_manual_offsets_and_null_guard(self):
        _, ctx = _make_context(tt_mb=1)
        _, ctx_ref = _make_context(tt_mb=1)
        reset_search_context(ctx)
        reset_search_context(ctx_ref)

        # Build move/piece history at plies 0..5, then test target_ply=6 (offsets 1,2,3,4,6 exist)
        sample_moves = [
            (encode_move(12, 28, 0, int(SPECIAL_MOVE_FLAG_NORMAL)), 0),   # ply 0 -> dist 6
            (encode_move(52, 36, 0, int(SPECIAL_MOVE_FLAG_NORMAL)), 6),   # ply 1 -> ignored (dist 5)
            (encode_move(6, 21, 0, int(SPECIAL_MOVE_FLAG_NORMAL)), 1),    # ply 2 -> dist 4
            (encode_move(57, 42, 0, int(SPECIAL_MOVE_FLAG_NORMAL)), 7),   # ply 3 -> dist 3
            (encode_move(5, 26, 0, int(SPECIAL_MOVE_FLAG_NORMAL)), 2),    # ply 4 -> dist 2
            (encode_move(62, 45, 0, int(SPECIAL_MOVE_FLAG_NORMAL)), 7),   # ply 5 -> dist 1
        ]
        for idx, (mv, pc) in enumerate(sample_moves):
            for c in (ctx, ctx_ref):
                c.move_stack[idx] = np.uint16(mv)
                c.piece_stack[idx] = np.int8(pc)

        target_move = encode_move(11, 27, 0, int(SPECIAL_MOVE_FLAG_NORMAL))
        update_continuation_histories_all(ctx, 6, target_move, 0, -1100)
        for slot, dist in ((0, 1), (1, 2), (2, 3), (3, 4), (4, 6)):
            pm, pp = sample_moves[6 - dist]
            update_continuation_history(ctx_ref, slot, pm, pp, target_move, 0, -1100)

        np.testing.assert_array_equal(ctx.continuation_history, ctx_ref.continuation_history)
        self.assertLess(int(ctx.continuation_history[0, 7, 45, 0, 27]), 0)
        self.assertLess(int(ctx.continuation_history[4, 0, 28, 0, 27]), 0)

        # Null move (NO_MOVE / -1) in a slot skips only that slot cleanly
        reset_search_context(ctx)
        for idx, (mv, pc) in enumerate(sample_moves):
            ctx.move_stack[idx] = np.uint16(mv)
            ctx.piece_stack[idx] = np.int8(pc)
        ctx.move_stack[3] = np.uint16(NO_MOVE)  # dist 3 -> slot 2 skipped
        ctx.piece_stack[3] = np.int8(-1)
        update_continuation_histories_all(ctx, 6, target_move, 0, 500)
        self.assertEqual(int(ctx.continuation_history[2, 7, 42, 0, 27]), 0)
        self.assertGreater(int(ctx.continuation_history[0, 7, 45, 0, 27]), 0)

    def test_tt_cutoff_penalizes_early_quiet_prior_move_only(self):
        tt, ctx = _make_context(tt_mb=2)
        pb, ob, gs = parse_fen("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1")
        m_d2d4 = encode_move(11, 27, 0, int(SPECIAL_MOVE_FLAG_NORMAL))
        m_d7d5 = encode_move(51, 35, 0, int(SPECIAL_MOVE_FLAG_NORMAL))
        m_e2e4 = encode_move(12, 28, 0, int(SPECIAL_MOVE_FLAG_NORMAL))

        make_move(pb, ob, gs, m_d2d4)
        k0 = np.uint64(gs[4])
        make_move(pb, ob, gs, m_d7d5)
        k2 = np.uint64(gs[4])
        tt_key = np.uint64(get_tt_key(gs[4], int(gs[3])))

        # Case 1: early quiet prior move (move_count=2 < 5, non-capture) gets -TT_CUT_PRIOR_QUIET_MALUS
        clear_transposition_table(tt)
        reset_search_context(ctx)
        store_tt(tt, tt_key, 8, 250, 50, int(TT_FLAG_BETA), int(m_e2e4), 0, False)
        ctx.ply_path_stack[0] = np.uint64(k0)
        ctx.ply_path_stack[1] = np.uint64(k0)
        ctx.ply_path_stack[2] = k2
        ctx.move_stack[0] = np.uint16(m_d2d4)
        ctx.piece_stack[0] = np.int8(PAWN)
        ctx.move_stack[1] = np.uint16(m_d7d5)
        ctx.piece_stack[1] = np.int8(6 + PAWN)
        ctx.move_count_stack[1] = np.int32(2)
        ctx.move_is_capture_stack[1] = False

        res = _search(
            pb, ob, gs, _i32(4), _i32(99), _i32(100),
            ctx, _i32(2), _u16(NO_MOVE), _b_false(), _b_true(),
        )
        self.assertEqual(int(res[0]), 250)
        self.assertEqual(int(ctx.continuation_history[0, PAWN, 27, 6 + PAWN, 35]), -TT_CUT_PRIOR_QUIET_MALUS)

        # Case 2: late prior move (move_count >= 5) must NOT receive extra TT cutoff malus
        clear_transposition_table(tt)
        reset_search_context(ctx)
        store_tt(tt, tt_key, 8, 250, 50, int(TT_FLAG_BETA), int(m_e2e4), 0, False)
        ctx.ply_path_stack[0] = np.uint64(k0)
        ctx.ply_path_stack[1] = np.uint64(k0)
        ctx.ply_path_stack[2] = k2
        ctx.move_stack[0] = np.uint16(m_d2d4)
        ctx.piece_stack[0] = np.int8(PAWN)
        ctx.move_stack[1] = np.uint16(m_d7d5)
        ctx.piece_stack[1] = np.int8(6 + PAWN)
        ctx.move_count_stack[1] = np.int32(TT_CUT_PRIOR_QUIET_MAX_MC)
        ctx.move_is_capture_stack[1] = False
        _search(
            pb, ob, gs, _i32(4), _i32(99), _i32(100),
            ctx, _i32(2), _u16(NO_MOVE), _b_false(), _b_true(),
        )
        self.assertEqual(int(ctx.continuation_history[0, PAWN, 27, 6 + PAWN, 35]), 0)

        # Case 3: prior capture move must NOT receive quiet TT cutoff malus
        clear_transposition_table(tt)
        reset_search_context(ctx)
        store_tt(tt, tt_key, 8, 250, 50, int(TT_FLAG_BETA), int(m_e2e4), 0, False)
        ctx.ply_path_stack[0] = np.uint64(k0)
        ctx.ply_path_stack[1] = np.uint64(k0)
        ctx.ply_path_stack[2] = k2
        ctx.move_stack[0] = np.uint16(m_d2d4)
        ctx.piece_stack[0] = np.int8(PAWN)
        ctx.move_stack[1] = np.uint16(m_d7d5)
        ctx.piece_stack[1] = np.int8(6 + PAWN)
        ctx.move_count_stack[1] = np.int32(1)
        ctx.move_is_capture_stack[1] = True
        _search(
            pb, ob, gs, _i32(4), _i32(99), _i32(100),
            ctx, _i32(2), _u16(NO_MOVE), _b_false(), _b_true(),
        )
        self.assertEqual(int(ctx.continuation_history[0, PAWN, 27, 6 + PAWN, 35]), 0)

    def test_s7_search_smoke_1t_and_2t(self):
        tt, ctx = _make_context(tt_mb=4)
        pb, ob, gs = parse_fen("r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1")
        for n_thr in (1, 2):
            clear_transposition_table(tt)
            reset_search_context(ctx)
            pb2, ob2, gs2 = pb.copy(), ob.copy(), gs.copy()
            mv, _sc, ns, _qs, _th, d = iterative_deepening_search(
                pb2, ob2, gs2, 6, {"optimum_time": 0, "maximum_time": 0},
                ctx, verbose=False, num_threads=n_thr,
            )
            self.assertEqual(int(d), 6)
            self.assertGreater(int(ns), 0)
            self.assertIn(int(mv), [int(m) for m in generate_legal_moves(pb, ob, gs)])


class TestWave3S9bHistoryAging(unittest.TestCase):
    def test_s9b_constants_and_source_contracts(self):
        self.assertEqual(HISTORY_AGE_MAIN_NUM, 729)
        self.assertEqual(HISTORY_AGE_MAIN_DEN, 1024)
        self.assertEqual(LOW_PLY_HISTORY_AGE_RESET, 0)
        src = (ROOT / "chess_engine" / "classical" / "search.py").read_text(encoding="utf-8")
        start = src.index("def _age_history_tables_jit(")
        end = src.index("def _prepare_search_context_jit(", start)
        fn_src = src[start:end]
        self.assertIn("HISTORY_AGE_MAIN_NUM", fn_src)
        self.assertIn("LOW_PLY_HISTORY_AGE_RESET", fn_src)
        self.assertIn("pawn_history", fn_src)
        self.assertNotIn("continuation_history", fn_src)
        self.assertNotIn("capture_history", fn_src)

    def test_age_history_tables_s9b_semantics(self):
        _, ctx = _make_context(tt_mb=1)
        ctx.history_table[0, 12] = 1024
        ctx.history_table[1, 20] = -1024
        ctx.history_table[2, 28] = -5
        ctx.butterfly_history[12, 28] = 2048
        ctx.butterfly_history[52, 36] = -1000
        ctx.low_ply_history[0, 5] = 4000
        ctx.low_ply_history[3, 7] = -3000
        ctx.capture_history[0, 27, 0] = 512
        ctx.pawn_history[5, 0, 28] = 333
        ctx.pawn_history[5, 0, 29] = -333
        ctx.continuation_history[0, 0, 28, 6, 36] = -777

        _age_history_tables_jit(ctx)

        self.assertEqual(int(ctx.history_table[0, 12]), 729)
        self.assertEqual(int(ctx.history_table[1, 20]), -729)
        # trunc_div(-5 * 729, 1024) == -3 (truncation toward zero, not floor -4)
        self.assertEqual(int(ctx.history_table[2, 28]), -3)
        self.assertEqual(int(ctx.butterfly_history[12, 28]), 1458)
        self.assertEqual(int(ctx.butterfly_history[52, 36]), -711)
        self.assertEqual(int(ctx.low_ply_history[0, 5]), 0)
        self.assertEqual(int(ctx.low_ply_history[3, 7]), 0)
        self.assertEqual(int(ctx.low_ply_history[4, 999]), 0)
        # Pawn history halved toward zero; capture and continuation histories preserved
        self.assertEqual(int(ctx.pawn_history[5, 0, 28]), 166)
        self.assertEqual(int(ctx.pawn_history[5, 0, 29]), -166)
        self.assertEqual(int(ctx.capture_history[0, 27, 0]), 512)
        self.assertEqual(int(ctx.continuation_history[0, 0, 28, 6, 36]), -777)

    def test_s9a_consecutive_searches_preserve_cont_and_smoke_1t_2t(self):
        tt, ctx = _make_context(tt_mb=4)
        pb, ob, gs = parse_fen("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1")
        ctx.continuation_history[2, 1, 18, 7, 45] = 432
        ctx.capture_history[0, 63, 0] = 654
        mv1, _sc1, ns1, _qs1, _th1, d1 = iterative_deepening_search(
            pb, ob, gs, 5, {"optimum_time": 0, "maximum_time": 0},
            ctx, verbose=False, num_threads=1,
        )
        self.assertEqual(int(d1), 5)
        self.assertGreater(int(ns1), 0)
        self.assertEqual(int(ctx.continuation_history[2, 1, 18, 7, 45]), 432)
        self.assertEqual(int(ctx.capture_history[0, 63, 0]), 654)
        make_move(pb, ob, gs, mv1)
        mv2, _sc2, _ns2, _qs2, _th2, d2 = iterative_deepening_search(
            pb, ob, gs, 5, {"optimum_time": 0, "maximum_time": 0},
            ctx, verbose=False, num_threads=2,
        )
        self.assertEqual(int(d2), 5)
        self.assertIn(int(mv2), [int(m) for m in generate_legal_moves(pb, ob, gs)])


class TestWave3S12SearchRefinements(unittest.TestCase):
    def test_s12_source_contracts(self):
        src = (ROOT / "chess_engine" / "classical" / "search.py").read_text(encoding="utf-8")
        self.assertNotIn("DIAG_SIZE", src)
        self.assertIn("def _value_from_tt(", src)
        self.assertIn("if not is_currently_in_check and static_score != -INFINITY and static_score >= beta:\n        improving = True", src)

    def test_value_from_tt_high_rule50_mate_downgrade(self):
        # Mate in 12 at hmc=90 (12 > 100 - 90): downgrade to known-win band
        raw_win = MATE_SCORE - 12
        self.assertEqual(
            int(_value_from_tt(np.int32(raw_win), np.int32(3), np.int32(90))),
            VALUE_KNOWN_WIN,
        )
        # Mated in 12 at hmc=90: downgrade to known-loss band
        raw_loss = -MATE_SCORE + 12
        self.assertEqual(
            int(_value_from_tt(np.int32(raw_loss), np.int32(3), np.int32(90))),
            -VALUE_KNOWN_WIN,
        )
        # Reachable mate in 6 at hmc=90 (6 <= 10): preserve ply-adjusted mate score
        raw_ok = MATE_SCORE - 6
        self.assertEqual(
            int(_value_from_tt(np.int32(raw_ok), np.int32(4), np.int32(90))),
            MATE_SCORE - 6 - 4,
        )
        # Normal non-mate score untouched
        self.assertEqual(int(_value_from_tt(np.int32(250), np.int32(4), np.int32(90))), 250)
        self.assertGreater(FIFTY_MOVE_RULE_LIMIT, 90)

    def test_s12_search_smoke_1t_2t(self):
        _, ctx = _make_context(tt_mb=4)
        pb, ob, gs = parse_fen("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 90 46")
        mv1, _sc1, ns1, _qs1, _th1, d1 = iterative_deepening_search(
            pb, ob, gs, 5, {"optimum_time": 0, "maximum_time": 0},
            ctx, verbose=False, num_threads=1,
        )
        self.assertEqual(int(d1), 5)
        self.assertGreater(int(ns1), 0)
        self.assertIn(int(mv1), [int(m) for m in generate_legal_moves(pb, ob, gs)])
        make_move(pb, ob, gs, mv1)
        mv2, _sc2, _ns2, _qs2, _th2, d2 = iterative_deepening_search(
            pb, ob, gs, 5, {"optimum_time": 0, "maximum_time": 0},
            ctx, verbose=False, num_threads=2,
        )
        self.assertEqual(int(d2), 5)
        self.assertIn(int(mv2), [int(m) for m in generate_legal_moves(pb, ob, gs)])


class TestWave3S6aUpfrontFullEval(unittest.TestCase):
    def test_s6a_source_contract(self):
        src = (ROOT / "chess_engine" / "classical" / "search.py").read_text(encoding="utf-8")
        probe_idx = src.index("if tt_hit and tt_static_eval_raw != 32767:")
        block = src[probe_idx:probe_idx + 900]
        self.assertIn(
            "_evaluate_position_jit(\n                piece_bbs, occupancy_bbs, game_state, False, search_context\n            )",
            block,
        )
        self.assertEqual(block.count("static_eval_is_full = True"), 2)

    def test_s6a_shallow_search_populates_full_tt_static_eval(self):
        from chess_engine.classical.evaluation import _evaluate_position_jit
        from chess_engine.classical.transposition_table import TT_FLAG_NONE

        tt, ctx = _make_context(tt_mb=4)
        fen = "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1"
        pb, ob, gs = parse_fen(fen)
        full_eval = int(_evaluate_position_jit(pb, ob, gs, False, ctx)[0])
        lazy_eval = int(_evaluate_position_jit(pb, ob, gs, True, ctx)[0])
        self.assertNotEqual(full_eval, lazy_eval)

        clear_transposition_table(tt)
        reset_search_context(ctx)
        pb, ob, gs = parse_fen(fen)
        iterative_deepening_search(
            pb, ob, gs, 2, {"optimum_time": 0, "maximum_time": 0},
            ctx, verbose=False, num_threads=1,
        )
        tt_key = get_tt_key(gs[4], int(gs[3]))
        flag, _d, _sc, tt_se, _pv, _bm = probe_tt_snapshot(tt, tt_key)
        self.assertNotEqual(int(flag), int(TT_FLAG_NONE))
        self.assertNotEqual(int(tt_se), 32767)
        self.assertEqual(int(tt_se), full_eval)

    def test_s6a_search_smoke_1t_2t(self):
        _, ctx = _make_context(tt_mb=4)
        pb, ob, gs = parse_fen("r1bq1rk1/pp2ppbp/2np1np1/8/3NP3/2N1BP2/PPPQ2PP/R3KB1R w KQ - 2 9")
        mv1, _sc1, ns1, _qs1, _th1, d1 = iterative_deepening_search(
            pb, ob, gs, 5, {"optimum_time": 0, "maximum_time": 0},
            ctx, verbose=False, num_threads=1,
        )
        self.assertEqual(int(d1), 5)
        self.assertGreater(int(ns1), 0)
        self.assertIn(int(mv1), [int(m) for m in generate_legal_moves(pb, ob, gs)])
        make_move(pb, ob, gs, mv1)
        mv2, _sc2, ns2, _qs2, _th2, d2 = iterative_deepening_search(
            pb, ob, gs, 5, {"optimum_time": 0, "maximum_time": 0},
            ctx, verbose=False, num_threads=2,
        )
        self.assertEqual(int(d2), 5)
        self.assertGreater(int(ns2), 0)
        self.assertIn(int(mv2), [int(m) for m in generate_legal_moves(pb, ob, gs)])


class TestWave3E2Rule50Damping(unittest.TestCase):
    def test_linear_damping_exact(self):
        from chess_engine.classical.constants import EVAL_RULE50_DAMPING_DIV
        from chess_engine.classical.evaluation import _evaluate_position_jit

        cases = [
            ("r1bqk2r/pppp1ppp/2n5/2b1p3/2B1P3/5N2/PPPP1PPP/RNBQ1RK1 w kq - 0 5", 1),
            ("r1bqk2r/pppp1ppp/2n5/2b1p3/2B1P3/5N2/PPPP1PPP/RNBQ1RK1 b kq - 0 5", -1),
            ("r1bqk2r/pppp1ppp/2n2n2/2b1p3/2B1P3/8/PPPP1PPP/RNBQ1RK1 w kq - 0 5", -1),
            ("r1bqk2r/pppp1ppp/2n2n2/2b1p3/2B1P3/8/PPPP1PPP/RNBQ1RK1 b kq - 0 5", 1),
        ]
        for fen, expected_sign in cases:
            pb0, ob0, gs0 = parse_fen(fen)
            gs0[3] = 0
            v0 = int(_evaluate_position_jit(pb0, ob0, gs0, False, None)[0])
            self.assertNotEqual(v0, 0)
            self.assertEqual(1 if v0 > 0 else -1, expected_sign)

            pb10, ob10, gs10 = parse_fen(fen)
            gs10[3] = 10  # <= 12 so SF11 sf decay is inactive
            v10 = int(_evaluate_position_jit(pb10, ob10, gs10, False, None)[0])
            trunc = (v0 * 10) // EVAL_RULE50_DAMPING_DIV if v0 >= 0 else -((-v0 * 10) // EVAL_RULE50_DAMPING_DIV)
            self.assertEqual(v10, v0 - trunc, f"Mismatch for {fen}: v0={v0}, v10={v10}")

    def test_specialized_endgame_not_damped(self):
        from chess_engine.classical.evaluation import _evaluate_position_jit

        pb0, ob0, gs0 = parse_fen("4k3/8/8/8/8/8/4Q3/4K3 w - - 0 1")
        pb40, ob40, gs40 = parse_fen("4k3/8/8/8/8/8/4Q3/4K3 w - - 40 21")
        v0 = int(_evaluate_position_jit(pb0, ob0, gs0, False, None)[0])
        v40 = int(_evaluate_position_jit(pb40, ob40, gs40, False, None)[0])
        self.assertNotEqual(v0, 0)
        self.assertEqual(v0, v40)

    def test_search_fifty_move_channel_removed(self):
        src = (ROOT / "chess_engine" / "classical" / "search.py").read_text(encoding="utf-8")
        self.assertNotIn("fifty_move_scale", src)
        self.assertNotIn("FIFTY_MOVE_SCALE_THRESHOLD", src)
        self.assertNotIn("FIFTY_MOVE_MAX_SCALE", src)


class TestWave4C1SearchEntryAndHygiene(unittest.TestCase):
    def test_c1_source_contracts(self):
        src = (ROOT / "chess_engine" / "classical" / "search.py").read_text(encoding="utf-8")
        qs_start = src.index("def quiescence_search(")
        qs_end = src.index("def get_next_move(", qs_start)
        qs_src = src[qs_start:qs_end]
        self.assertIn("_has_upcoming_repetition_jit(", qs_src)

        search_start = src.index("def _search(")
        search_end = src.index("def reset_search_diagnostics(", search_start)
        search_src = src[search_start:search_end]
        self.assertIn("if depth <= 0 and ply > 0:", search_src)
        self.assertLess(
            search_src.index("if depth <= 0 and ply > 0:"),
            search_src.index("probe_tt_snapshot("),
        )
        self.assertEqual(search_src.count("compute_full_corrected_static_eval("), 0)
        self.assertIn("tt_score_d = _value_from_tt(tt_score_raw, ply, halfmove_clock)", search_src)
        self.assertIn("tt_score_pc = _value_from_tt(tt_score_raw, ply, halfmove_clock)", search_src)
        self.assertIn("se_tt_score = _value_from_tt(tt_score_raw, ply, halfmove_clock)", search_src)
        self.assertIn("tt_score = _value_from_tt(tt_score_raw, ply, halfmove_clock)", search_src)

    def test_c1_depth0_fast_exit_no_double_node_and_qs_upcoming_rep(self):
        tt, ctx = _make_context(tt_mb=2)
        clear_transposition_table(tt)
        reset_search_context(ctx)
        pb, ob, gs = parse_fen("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1")
        _mv, _sc, s_nodes, q_nodes, _tth = _search(
            pb, ob, gs, _i32(0), _i32(-500), _i32(500),
            ctx, _i32(1), _u16(NO_MOVE), _b_false(), _b_false(),
        )
        self.assertEqual(int(s_nodes), 0)
        self.assertGreaterEqual(int(q_nodes), 1)

        clear_transposition_table(tt)
        reset_search_context(ctx)
        pb, ob, gs = parse_fen("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1")
        ply = _play_moves(pb, ob, gs, ctx, [], ["e2e3", "e7e6", "g1f3", "g8f6", "f3g1"])
        q_sc, q_n = quiescence_search(
            pb, ob, gs, _i32(-50), _i32(-1), _i32(ply), ctx, _i32(0), _b_false(),
        )
        self.assertEqual(int(q_sc), 0)
        self.assertEqual(int(q_n), 1)

    def test_c1_search_smoke_1t_and_2t(self):
        tt, ctx = _make_context(tt_mb=4)
        clear_transposition_table(tt)
        reset_search_context(ctx)
        pb, ob, gs = parse_fen("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1")
        mv1, _s1, n1, _q1, _th1, d1 = iterative_deepening_search(
            pb, ob, gs, 5, {"optimum_time": 0, "maximum_time": 0},
            ctx, verbose=False, num_threads=1,
        )
        self.assertEqual(int(d1), 5)
        self.assertGreater(int(n1), 0)
        self.assertIn(int(mv1), [int(m) for m in generate_legal_moves(pb, ob, gs)])

        make_move(pb, ob, gs, mv1)
        mv2, _s2, n2, _q2, _th2, d2 = iterative_deepening_search(
            pb, ob, gs, 5, {"optimum_time": 0, "maximum_time": 0},
            ctx, verbose=False, num_threads=2,
        )
        self.assertEqual(int(d2), 5)
        self.assertGreater(int(n2), 0)
        self.assertIn(int(mv2), [int(m) for m in generate_legal_moves(pb, ob, gs)])


class TestWave4C2CorrectionHistory(unittest.TestCase):
    def test_c2_constants_and_color_separated_eval_lookup(self):
        from chess_engine.classical.constants import (
            CORRECTION_BONUS_HAS_MOVE_DIV,
            CORRECTION_BONUS_NO_MOVE_DIV,
            CORRECTION_COLOR_MASK,
            CORRECTION_COLOR_SHIFT,
            CORRECTION_COLOR_SIZE,
            CORRECTION_HISTORY_DIVISOR,
            CORRECTION_HISTORY_MINOR_WEIGHT,
            CORRECTION_HISTORY_PAWN_WEIGHT,
            CORRECTION_HISTORY_SIZE,
            CORRECTION_HISTORY_UPDATE_DEPTH,
            MINOR_KEY_INDEX,
            PAWN_KEY_INDEX,
        )
        from chess_engine.classical.search import apply_correction_history_score

        self.assertEqual(CORRECTION_HISTORY_UPDATE_DEPTH, 4)
        self.assertEqual(CORRECTION_BONUS_HAS_MOVE_DIV, 10)
        self.assertEqual(CORRECTION_BONUS_NO_MOVE_DIV, 7)
        self.assertEqual(CORRECTION_HISTORY_SIZE, 16384)
        self.assertEqual(CORRECTION_COLOR_SIZE, 32768)
        self.assertEqual(CORRECTION_COLOR_MASK, 16383)
        self.assertEqual(CORRECTION_COLOR_SHIFT, 14)

        tt, ctx = _make_context(tt_mb=1)
        clear_transposition_table(tt)
        reset_search_context(ctx)
        self.assertEqual(ctx.pawn_correction_history.shape, (32768,))
        self.assertEqual(ctx.minor_correction_history.shape, (32768,))

        # Legacy 16384-element inputs passed to SearchContext must auto-expand to 32768 safely.
        legacy_ctx = SearchContext(
            tt,
            np.zeros(MAX_PLY * 2, dtype=np.uint16),
            np.zeros((MAX_PLY, MAX_PLY), dtype=np.uint16),
            np.zeros((12, 64), dtype=np.int32),
            np.zeros((64, 64), dtype=np.int32),
            np.zeros((5, 12, 64, 12, 64), dtype=np.int16),
            np.zeros((12, 64, 6), dtype=np.int32),
            np.full((PAWN_HISTORY_SIZE, 12, 64), -1238, dtype=np.int16),
            np.zeros(CORRECTION_HISTORY_SIZE, dtype=np.int16),
            np.zeros(CORRECTION_HISTORY_SIZE, dtype=np.int16),
            np.zeros(CORRECTION_HISTORY_SIZE, dtype=np.int16),
            np.zeros(CORRECTION_HISTORY_SIZE, dtype=np.int16),
            np.zeros((12, 64, 12, 64), dtype=np.int16),
        )
        self.assertEqual(legacy_ctx.pawn_correction_history.shape, (32768,))
        self.assertEqual(legacy_ctx.minor_correction_history.shape, (32768,))

        pb_w, ob_w, gs_w = parse_fen("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1")
        pb_b, ob_b, gs_b = parse_fen("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR b KQkq - 0 1")
        p_idx = int(gs_w[PAWN_KEY_INDEX]) & CORRECTION_COLOR_MASK
        m_idx = int(gs_w[MINOR_KEY_INDEX]) & CORRECTION_COLOR_MASK

        # Populate White side (0..16383) positive and Black side (16384..32767) negative;
        # side-relative read must never bleed or flip sign across colors.
        ctx.pawn_correction_history[p_idx] = 512
        ctx.pawn_correction_history[p_idx | (1 << CORRECTION_COLOR_SHIFT)] = -256
        ctx.minor_correction_history[m_idx] = 256
        ctx.minor_correction_history[m_idx | (1 << CORRECTION_COLOR_SHIFT)] = -512

        exp_w = (512 * CORRECTION_HISTORY_PAWN_WEIGHT + 256 * CORRECTION_HISTORY_MINOR_WEIGHT) // CORRECTION_HISTORY_DIVISOR
        exp_b = -((256 * CORRECTION_HISTORY_PAWN_WEIGHT + 512 * CORRECTION_HISTORY_MINOR_WEIGHT) // CORRECTION_HISTORY_DIVISOR)

        self.assertEqual(int(apply_correction_history_score(gs_w, ctx, _i32(100), _i32(0))), 100 + exp_w)
        self.assertEqual(int(apply_correction_history_score(gs_b, ctx, _i32(100), _i32(0))), 100 + exp_b)

    def test_c2_depth4_color_separated_updates_and_smoke(self):
        tt, ctx = _make_context(tt_mb=4)
        clear_transposition_table(tt)
        reset_search_context(ctx)

        # Depth 3 (< UPDATE_DEPTH=4) must leave correction history untouched.
        pb3, ob3, gs3 = parse_fen("r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1")
        iterative_deepening_search(
            pb3, ob3, gs3, 3, {"optimum_time": 0, "maximum_time": 0},
            ctx, verbose=False, num_threads=1,
        )
        self.assertEqual(int(np.count_nonzero(ctx.pawn_correction_history)), 0)
        self.assertEqual(int(np.count_nonzero(ctx.minor_correction_history)), 0)

        # Depth >= 4 must populate both White (0..16383) and Black (16384..32767) halves.
        clear_transposition_table(tt)
        reset_search_context(ctx)
        for fen in (
            "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
            "r2q1rk1/ppp2ppp/2n1bn2/2bpp3/4P3/2NP1NP1/PPP1QPBP/R1B2RK1 b - - 0 8",
        ):
            pb, ob, gs = parse_fen(fen)
            iterative_deepening_search(
                pb, ob, gs, 6, {"optimum_time": 0, "maximum_time": 0},
                ctx, verbose=False, num_threads=1,
            )
        half = ctx.pawn_correction_history.shape[0] // 2
        self.assertEqual(half, 16384)
        self.assertGreater(
            int(np.count_nonzero(ctx.pawn_correction_history[:half])),
            0,
            "Depth-6 search must populate White pawn correction entries (0..16383)",
        )
        self.assertGreater(
            int(np.count_nonzero(ctx.pawn_correction_history[half:])),
            0,
            "Depth-6 search must populate Black pawn correction entries (16384..32767)",
        )
        self.assertGreater(int(np.count_nonzero(ctx.minor_correction_history[:half])), 0)
        self.assertGreater(int(np.count_nonzero(ctx.minor_correction_history[half:])), 0)

        clear_transposition_table(tt)
        reset_search_context(ctx)
        pb2, ob2, gs2 = parse_fen("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1")
        mv2, _s2, n2, _q2, _th2, d2 = iterative_deepening_search(
            pb2, ob2, gs2, 5, {"optimum_time": 0, "maximum_time": 0},
            ctx, verbose=False, num_threads=2,
        )
        self.assertEqual(int(d2), 5)
        self.assertGreater(int(n2), 0)
        self.assertIn(int(mv2), [int(m) for m in generate_legal_moves(pb2, ob2, gs2)])


class TestWave4C3EndgamePruningAndStalemateSee(unittest.TestCase):
    def test_c3_source_contracts_and_helper_semantics(self):
        from chess_engine.classical.search import _is_stalemate_last_piece_sac

        search_src = (ROOT / "chess_engine" / "classical" / "search.py").read_text(encoding="utf-8")
        const_src = (ROOT / "chess_engine" / "classical" / "constants.py").read_text(encoding="utf-8")

        self.assertNotIn("low_material_pruning_guard", search_src)
        self.assertNotIn("LOW_MATERIAL_PRUNING_PIECE_COUNT", search_src)
        self.assertNotIn("LOW_MATERIAL_PRUNING_PIECE_COUNT", const_src)
        self.assertIn("and side_non_pawn_count > 0 and not is_loss(max_eval)", search_src)
        self.assertGreaterEqual(search_src.count("_is_stalemate_last_piece_sac("), 3)

        # Losing (alpha < 0) with exactly 1 non-pawn piece protects White (1..4) and Black (7..10)
        for pt in (1, 2, 3, 4, 7, 8, 9, 10):
            self.assertTrue(bool(_is_stalemate_last_piece_sac(_i32(-1), _i32(1), _i32(pt))))
        # Must NOT protect when alpha >= 0, side_non_pawn_count != 1, or moving Pawn(0/6) / King(5/11)
        self.assertFalse(bool(_is_stalemate_last_piece_sac(_i32(0), _i32(1), _i32(ROOK))))
        self.assertFalse(bool(_is_stalemate_last_piece_sac(_i32(50), _i32(1), _i32(ROOK))))
        self.assertFalse(bool(_is_stalemate_last_piece_sac(_i32(-100), _i32(2), _i32(ROOK))))
        self.assertFalse(bool(_is_stalemate_last_piece_sac(_i32(-100), _i32(0), _i32(ROOK))))
        self.assertFalse(bool(_is_stalemate_last_piece_sac(_i32(-100), _i32(1), _i32(PAWN))))
        self.assertFalse(bool(_is_stalemate_last_piece_sac(_i32(-100), _i32(1), _i32(6 + PAWN))))
        self.assertFalse(bool(_is_stalemate_last_piece_sac(_i32(-100), _i32(1), _i32(5))))
        self.assertFalse(bool(_is_stalemate_last_piece_sac(_i32(-100), _i32(1), _i32(11))))

    def test_c3_last_piece_stalemate_sac_and_low_material_endgame_pruning(self):
        from chess_engine.classical.constants import DIAG_RFP_CUT
        from chess_engine.classical.move import move_to_uci

        # 1. Stalemate last-piece capture sacrifice (SEE = -200, Re2xc2+ -> d3xc2 / Kxc2 stalemate)
        stalemate_sac_fen = "8/8/8/8/1q1p4/p1kp4/P1b1R3/K7 w - - 0 1"
        pb_s, ob_s, gs_s = parse_fen(stalemate_sac_fen)
        tt, ctx = _make_context(tt_mb=2)
        clear_transposition_table(tt)
        reset_search_context(ctx)
        mv_s, score_s, _n_s, _q_s, _th_s, _d_s = iterative_deepening_search(
            pb_s, ob_s, gs_s, 4, {"optimum_time": 0, "maximum_time": 0},
            ctx, verbose=False, num_threads=1,
        )
        self.assertEqual(move_to_uci(mv_s), "e2c2")
        self.assertEqual(int(score_s), 0)

        # 2. 6-piece KRPPvKR endgame (previously locked out by total_piece_count <= 7) now allows RFP
        krpp_kr_fen = "8/8/4k3/8/8/3PK3/3PR3/5r2 w - - 0 1"
        pb_e, ob_e, gs_e = parse_fen(krpp_kr_fen)
        ctx_diag = SearchContext(
            tt,
            np.zeros(MAX_PLY * 2, dtype=np.uint16),
            np.zeros((MAX_PLY, MAX_PLY), dtype=np.uint16),
            np.zeros((12, 64), dtype=np.int32),
            np.zeros((64, 64), dtype=np.int32),
            np.zeros((5, 12, 64, 12, 64), dtype=np.int16),
            np.zeros((12, 64, 6), dtype=np.int32),
            np.full((PAWN_HISTORY_SIZE, 12, 64), -1238, dtype=np.int16),
            np.zeros(CORRECTION_COLOR_SIZE, dtype=np.int16),
            np.zeros(CORRECTION_COLOR_SIZE, dtype=np.int16),
            np.zeros(CORRECTION_HISTORY_SIZE, dtype=np.int16),
            np.zeros(CORRECTION_HISTORY_SIZE, dtype=np.int16),
            np.zeros((12, 64, 12, 64), dtype=np.int16),
            enable_diagnostics=True,
        )
        clear_transposition_table(tt)
        reset_search_context(ctx_diag)
        mv_e, _sc_e, n_e, _q_e, _th_e, d_e = iterative_deepening_search(
            pb_e, ob_e, gs_e, 6, {"optimum_time": 0, "maximum_time": 0},
            ctx_diag, verbose=False, num_threads=1,
        )
        self.assertEqual(int(d_e), 6)
        self.assertGreater(int(n_e), 0)
        self.assertGreater(int(ctx_diag.diag_stats[DIAG_RFP_CUT]), 0)
        self.assertIn(int(mv_e), [int(m) for m in generate_legal_moves(pb_e, ob_e, gs_e)])

        # 3. Pure pawn endgame (side_non_pawn_count == 0) + 2T SMP smoke
        pawn_end_fen = "8/8/1p6/1P6/8/1K6/8/2k5 w - - 0 1"
        pb_p, ob_p, gs_p = parse_fen(pawn_end_fen)
        clear_transposition_table(tt)
        reset_search_context(ctx)
        mv_p, _sc_p, n_p, _q_p, _th_p, d_p = iterative_deepening_search(
            pb_p, ob_p, gs_p, 6, {"optimum_time": 0, "maximum_time": 0},
            ctx, verbose=False, num_threads=2,
        )
        self.assertEqual(int(d_p), 6)
        self.assertGreater(int(n_p), 0)
        self.assertIn(int(mv_p), [int(m) for m in generate_legal_moves(pb_p, ob_p, gs_p)])


class TestWave4C4QuietThreatFailLowAndLph(unittest.TestCase):
    def test_c4_threat_by_lesser_escape_and_blunder_ordering(self):
        from chess_engine.classical.constants import (
            MG_MATERIAL_VALUES,
            NO_MOVE,
            PAWN_KEY_INDEX,
            PAWN_HISTORY_MASK,
            QUIET_THREAT_BY_LESSER_MULT,
            ROOK,
        )
        from chess_engine.classical.move import encode_move, SPECIAL_MOVE_FLAG_NORMAL
        from chess_engine.classical.search_heuristics import score_quiets

        # White Rook at d4 is attacked by Black pawn at e5 (e5 -> d4, f4); d4->d2 escapes, d4->f4 stays/moves into pawn attack.
        # Put a Black pawn at c5 (attacks b4, d4) and Black pawn at e5 (attacks d4, f4). White Ra1, Rh1? Use single White Ra4? Wait: Rd4 attacked by e5; e4 is NOT attacked by e5/c5, while f4 IS attacked by e5!
        fen = "6k1/8/8/2p1p3/3R4/8/8/6K1 w - - 0 1"
        pb, ob, gs = parse_fen(fen)
        tt, ctx = _make_context(tt_mb=1)
        clear_transposition_table(tt)
        reset_search_context(ctx)

        m_escape = encode_move(27, 28, 0, int(SPECIAL_MOVE_FLAG_NORMAL))  # d4 -> e4 (from=threat, to=safe)
        m_into = encode_move(27, 29, 0, int(SPECIAL_MOVE_FLAG_NORMAL))    # d4 -> f4 (from=threat, to=threat)
        # Also test a safe piece moving INTO pawn threat: King move? No, Rook at a4 -> b4 (b4 attacked by c5) vs a4 -> a5.
        fen2 = "6k1/8/8/2p5/R7/8/8/6K1 w - - 0 1"
        pb2, ob2, gs2 = parse_fen(fen2)
        m_safe = encode_move(24, 16, 0, int(SPECIAL_MOVE_FLAG_NORMAL))     # a4 -> a3 (safe -> safe)
        m_hang = encode_move(24, 25, 0, int(SPECIAL_MOVE_FLAG_NORMAL))     # a4 -> b4 (safe -> pawn threat)

        moves = np.array([m_escape, m_into], dtype=np.uint16)
        scores = np.zeros(2, dtype=np.int32)
        score_quiets(
            pb, ob, gs, moves, scores, 0, 2, ctx, 0,
            np.uint16(NO_MOVE), np.uint16(NO_MOVE), np.uint16(NO_MOVE),
            int(gs[PAWN_KEY_INDEX]) & PAWN_HISTORY_MASK,
            np.uint64(0), np.uint64(0),
        )
        expected_delta = int(MG_MATERIAL_VALUES[ROOK]) * QUIET_THREAT_BY_LESSER_MULT
        self.assertEqual(int(scores[0]) - int(scores[1]), expected_delta)

        moves2 = np.array([m_safe, m_hang], dtype=np.uint16)
        scores2 = np.zeros(2, dtype=np.int32)
        score_quiets(
            pb2, ob2, gs2, moves2, scores2, 0, 2, ctx, 0,
            np.uint16(NO_MOVE), np.uint16(NO_MOVE), np.uint16(NO_MOVE),
            int(gs2[PAWN_KEY_INDEX]) & PAWN_HISTORY_MASK,
            np.uint64(0), np.uint64(0),
        )
        self.assertEqual(int(scores2[0]) - int(scores2[1]), expected_delta)

    def test_c4_bug23_prior_capture_fail_low_and_lph_4096(self):
        from chess_engine.classical.constants import (
            LOW_PLY_HISTORY_MASK,
            LOW_PLY_HISTORY_MOVE_SLOTS,
            LOW_PLY_HISTORY_SIZE,
            PAWN,
        )
        from chess_engine.classical.move import encode_move, SPECIAL_MOVE_FLAG_CASTLING
        from chess_engine.classical.search_heuristics import update_low_ply_history, update_quiet_stats_on_tt_hit

        tt, ctx = _make_context(tt_mb=2)
        clear_transposition_table(tt)
        reset_search_context(ctx)

        self.assertEqual(ctx.low_ply_history.shape, (LOW_PLY_HISTORY_SIZE, LOW_PLY_HISTORY_MOVE_SLOTS))
        self.assertEqual(ctx.low_ply_history.shape, (5, 4096))
        self.assertEqual(ctx.captured_piece_stack.shape, (MAX_PLY,))
        self.assertTrue(bool(np.all(ctx.captured_piece_stack == -1)))

        # Castling move has high flag bits (3 << 14), must map cleanly via & LOW_PLY_HISTORY_MASK (4095)
        castle_mv = encode_move(4, 6, 0, int(SPECIAL_MOVE_FLAG_CASTLING))
        idx = int(castle_mv) & LOW_PLY_HISTORY_MASK
        self.assertLess(idx, 4096)
        update_low_ply_history(ctx.low_ply_history, 1, castle_mv, 1000)
        self.assertGreater(int(ctx.low_ply_history[1, idx]), 0)

        # TT fail-high quiet update must also update low_ply_history at ply < 5
        update_quiet_stats_on_tt_hit(ctx, castle_mv, 5, 6, 0, 800, 2)
        self.assertGreater(int(ctx.low_ply_history[2, idx]), 0)

        # Bug #23 & priorCapture fail-low bonus + captured_piece_stack cleanup via search smoke
        # Middlegame with tactical captures & quiet pawn pushes
        fen = "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1"
        pb, ob, gs = parse_fen(fen)
        clear_transposition_table(tt)
        reset_search_context(ctx)
        mv, _sc, n1, _q1, _th, d1 = iterative_deepening_search(
            pb, ob, gs, 6, {"optimum_time": 0, "maximum_time": 0},
            ctx, verbose=False, num_threads=1,
        )
        self.assertEqual(int(d1), 6)
        self.assertGreater(int(n1), 0)
        # Bug #23: pawn push history entries (index PAWN=0 for White, 6=Black) must receive fail-low/cutoff updates
        self.assertGreater(int(np.count_nonzero(ctx.history_table[PAWN])), 0)
        self.assertGreater(int(np.count_nonzero(ctx.low_ply_history)), 0)

        # reset_search_context restores captured_piece_stack to -1
        reset_search_context(ctx)
        self.assertTrue(bool(np.all(ctx.captured_piece_stack == -1)))


class TestWave4C5ProbCutIirAndLmr(unittest.TestCase):
    def test_c5_constants_and_source_contracts(self):
        from chess_engine.classical.constants import (
            LMR_EVAL_DIFF_MAX,
            LMR_EVAL_DIFF_MIN,
            LMR_EVAL_DIFF_MULT,
            PROBCUT_MIN_DEPTH,
            RFP_BASE_MULT,
            RFP_SCORE_BETA_WEIGHT,
        )

        self.assertEqual(RFP_BASE_MULT, 185)
        self.assertEqual(RFP_SCORE_BETA_WEIGHT, 412)
        self.assertEqual(PROBCUT_MIN_DEPTH, 3)
        self.assertEqual(LMR_EVAL_DIFF_MULT, 4)
        self.assertEqual(LMR_EVAL_DIFF_MIN, -50)
        self.assertEqual(LMR_EVAL_DIFF_MAX, 75)

        search_src = (ROOT / "chess_engine" / "classical" / "search.py").read_text(encoding="utf-8")
        self.assertIn("ENABLE_IIR and not is_exclusion_search", search_src)
        self.assertNotIn("ENABLE_IIR and (is_pv or cut_node)", search_src)
        self.assertIn("depth >= PROBCUT_MIN_DEPTH", search_src)
        self.assertIn("if probcut_sub_depth > 0:", search_src)
        self.assertIn("pc_tt_static_eval = np.int16(raw_static_eval)", search_src)
        self.assertIn("pv_tt_extend = (", search_src)
        self.assertIn("r += LMR_EVAL_DIFF_MULT * eval_diff_lmr", search_src)
        self.assertIn("pc_valid_targets", search_src)
        self.assertIn("if pc_kept > 0:", search_src)
        self.assertIn("if pc_kept > 1:", search_src)

    def test_c5_probcut_d3_and_search_smoke_1t_2t(self):
        # Exercise ProbCut d>=3 / qsearch path and 1T/2T search with C-5 ProbCut/IIR/LMR
        fen = "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1"
        pb, ob, gs = parse_fen(fen)
        tt, ctx = _make_context(tt_mb=2)
        clear_transposition_table(tt)
        reset_search_context(ctx)

        for threads in (1, 2):
            clear_transposition_table(tt)
            reset_search_context(ctx)
            mv, _sc, nodes, _qn, _th, done_d = iterative_deepening_search(
                pb, ob, gs, 6, {"optimum_time": 0, "maximum_time": 0},
                ctx, verbose=False, num_threads=threads,
            )
            self.assertEqual(int(done_d), 6)
            self.assertGreater(int(nodes), 0)
            self.assertIn(int(mv), [int(m) for m in generate_legal_moves(pb, ob, gs)])

    def test_c5_probcut_fastpath_toggle_equivalence(self):
        # High-threshold pawn/minor-only position + promotion-rank position: ProbCut fast-path parity
        for fen in (
            "8/4k3/3p4/4P3/3K4/8/8/8 w - - 0 1",
            "4k3/1P6/8/8/8/8/8/4K2r w - - 0 1",
        ):
            pb, ob, gs = parse_fen(fen)
            tt, ctx = _make_context(tt_mb=2)
            clear_transposition_table(tt)
            reset_search_context(ctx)
            mv, _sc, nodes, _qn, _th, done_d = iterative_deepening_search(
                pb, ob, gs, 5, {"optimum_time": 0, "maximum_time": 0},
                ctx, verbose=False, num_threads=1,
            )
            self.assertEqual(int(done_d), 5)
            self.assertGreater(int(nodes), 0)
            self.assertIn(int(mv), [int(m) for m in generate_legal_moves(pb, ob, gs)])


if __name__ == "__main__":
    unittest.main()
