import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from chess_engine.classical import constants as C
from chess_engine.classical.board_operations import make_move, unmake_move
from chess_engine.classical.engine_types import create_default_search_context, reset_search_context
from chess_engine.classical.fen_parser import parse_fen
from chess_engine.classical.move import (
    PROMO_KNIGHT,
    SPECIAL_MOVE_FLAG_CASTLING,
    SPECIAL_MOVE_FLAG_PROMOTION,
    get_promotion_piece,
    get_special_move_flag,
    move_to_uci,
)
from chess_engine.classical.move_generator import (
    generate_pseudo_legal_captures_buffer,
    generate_pseudo_legal_quiets_buffer,
    generate_quiet_checks_buffer,
    is_in_check,
)
from chess_engine.classical.search import _i32, quiescence_search
from chess_engine.classical.transposition_table import (
    TT_FLAG_ALPHA,
    TT_FLAG_BETA,
    clear_transposition_table,
    penalize_tt,
    probe_tt_snapshot,
    store_tt,
)
from chess_engine.classical.zobrist import get_tt_key
from chess_engine.classical_old import constants as CO


_REVERTED_WAVE5_3_NAMES = (
    "LMR_TABLE_SCALE_PERCENT",
    "LMR_NOT_IMP_NUM",
    "PRUNING_QUIET_SEE_MARGIN",
    "RAZORING_COEFF",
    "FP_BASE",
    "RFP_BASE_MULT",
    "RFP_SCORE_BETA_WEIGHT",
    "LMP_SCALE_PERCENT",
    "LMR_BASE_OFFSET",
    "LMR_TTPV_DECREASE_BASE",
    "LMR_TTPV_PV_BONUS",
    "LMR_CUTNODE_BONUS",
    "LMR_HISTORY_SCALE",
    "LMR_NO_TTMOVE_BONUS",
    "QS_SEE_THRESHOLD",
    "NMP_BASE",
    "STEP15_TTPV_REDUCTION",
    "LMR_DIVISOR_DEPTH_STEP",
)


class TestWave54QSearchQuietChecks(unittest.TestCase):
    def test_wave5_3_constants_reverted_and_flag_enabled(self):
        self.assertTrue(bool(C.ENABLE_QS_QUIET_CHECKS))
        for name in _REVERTED_WAVE5_3_NAMES:
            self.assertEqual(
                int(getattr(C, name)),
                int(getattr(CO, name)),
                f"{name} was not reverted to Wave 5-0 baseline",
            )

    def test_quiet_checks_generator_matches_oracle(self):
        test_fens = (
            "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
            "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
            "8/2P1k3/8/8/8/8/8/4K3 w - - 0 1",          # knight underpromotion check c7c8n
            "4k3/8/8/8/8/8/4K3/4R3 w - - 0 1",         # king discovered check off e-file
            "7k/8/8/8/8/8/1P6/B3K3 w - - 0 1",         # pawn single/double discovered checks
            "4k3/8/8/8/8/8/4P3/4R2K w - - 0 1",        # pawn on king file does NOT discover check
            "7k/8/8/8/3N4/2B5/1R6/Q3K3 w - - 0 1",     # N/B/R/Q direct checks
            "7k/8/8/4N3/8/8/4R3/4K3 w - - 0 1",        # e5 knight discovered + direct checks
            "4k3/8/8/4B3/8/8/4R3/4K3 w - - 0 1",       # e5 bishop discovered + direct checks
            "4k3/8/8/8/8/1R6/8/B3K3 w - - 0 1",        # b3 rook direct checks
            "4k3/8/8/3P4/8/8/8/4K3 w - - 0 1",         # pawn direct check (invalid here, see below)
            "4K3/8/8/8/8/8/3p4/4k3 b - - 0 1",         # black king & knight/pawn scenarios
            "6k1/5p1p/8/8/8/8/3P4/4K3 w - - 0 1",
            "8/8/4k3/8/3P4/8/8/4K3 w - - 0 1",         # white pawn d4->d5 checks Ke6
            "8/3p4/8/4k3/8/8/8/4K3 b - - 0 1",         # black pawn d7->d6 checks Ke5
            "4k3/2p5/8/8/3P4/8/8/4K3 b - - 0 1",       # double pawn push c7->c5? c5 attacks d4/b4
            "8/2p5/8/8/3k4/8/8/4K3 b - - 0 1",         # black c7c5 checks? White K on e1: check White K on b4
            "8/2p5/8/8/1K6/8/8/4k3 b - - 0 1",         # black c7c5 double pawn push checks Kb4
        )
        # Filter out invalid FENs where side NOT to move is already in check
        buf = np.zeros((4, 256), dtype=np.uint16)
        for fen in test_fens:
            pb, ob, gs = parse_fen(fen)
            if is_in_check(pb, ob, gs):
                continue
            qc_cnt = int(generate_quiet_checks_buffer(pb, ob, gs, buf, 0, 0))
            qc_moves = [int(buf[0, i]) for i in range(qc_cnt)]
            self.assertEqual(len(qc_moves), len(set(qc_moves)), f"Duplicate quiet checks in {fen}")

            cap_cnt = int(generate_pseudo_legal_captures_buffer(pb, ob, gs, buf, 1))
            cap_moves = {int(buf[1, i]) for i in range(cap_cnt)}
            self.assertFalse(set(qc_moves) & cap_moves, f"Overlap with captures in {fen}")

            q_cnt = int(generate_pseudo_legal_quiets_buffer(pb, ob, gs, buf, 2, 0))
            oracle = set()
            for i in range(q_cnt):
                mv = np.uint16(buf[2, i])
                flag = get_special_move_flag(mv)
                if flag == SPECIAL_MOVE_FLAG_CASTLING:
                    continue
                if flag == SPECIAL_MOVE_FLAG_PROMOTION and get_promotion_piece(mv) != PROMO_KNIGHT:
                    continue
                unmake_info = make_move(pb, ob, gs, mv)
                gives_chk = bool(is_in_check(pb, ob, gs))
                unmake_move(pb, ob, gs, mv, unmake_info)
                if gives_chk:
                    oracle.add(int(mv))

            self.assertEqual(
                set(qc_moves),
                oracle,
                f"Quiet check mismatch on {fen}: got={[move_to_uci(np.uint16(m)) for m in qc_moves]} "
                f"expected={[move_to_uci(np.uint16(m)) for m in sorted(oracle)]}",
            )

    def test_tt_depth_minus_one_roundtrip_and_qply_gate(self):
        ctx = create_default_search_context(tt_mb=2)
        tt = ctx.transposition_table
        fen = "6k1/5ppp/8/8/8/8/8/R5K1 w - - 0 1"  # 1. Ra8# quiet checkmate in 1
        pb, ob, gs = parse_fen(fen)
        tt_key = np.uint64(get_tt_key(gs[4], int(gs[3])))

        clear_transposition_table(tt)
        store_tt(tt, tt_key, -1, 42, 42, TT_FLAG_ALPHA, 0, 1, False)
        snap = probe_tt_snapshot(tt, tt_key)
        self.assertEqual(int(snap[0]), int(TT_FLAG_ALPHA))
        self.assertEqual(int(snap[1]), -1)
        self.assertEqual(int(snap[2]), 42)

        penalize_tt(tt, tt_key, 3)
        snap_pen = probe_tt_snapshot(tt, tt_key)
        self.assertEqual(int(snap_pen[1]), -1)

        # At q_ply=0 (non-PV), depth=-1 TT entry must NOT cut off Ra8#
        reset_search_context(ctx, reset_shared=True)
        sc_qp0, _ = quiescence_search(
            pb, ob, gs, _i32(50), _i32(51), _i32(1), ctx, _i32(0), False
        )
        self.assertGreaterEqual(int(sc_qp0), C.MATE_IN_MAX_PLY)

        # At q_ply=1 (non-PV), depth=-1 TT entry with TT_FLAG_ALPHA and score <= alpha CAN cut off
        clear_transposition_table(tt)
        store_tt(tt, tt_key, -1, 42, 42, TT_FLAG_ALPHA, 0, 1, False)
        reset_search_context(ctx, reset_shared=True)
        sc_qp1, qn_qp1 = quiescence_search(
            pb, ob, gs, _i32(50), _i32(51), _i32(1), ctx, _i32(1), False
        )
        self.assertEqual(int(sc_qp1), 42)
        self.assertEqual(int(qn_qp1), 1)

    def test_qsearch_finds_quiet_mate_and_royal_fork_at_qply0_only(self):
        ctx = create_default_search_context(tt_mb=2)
        tt = ctx.transposition_table

        # 1. Quiet checkmate-in-1 (Ra8#)
        mate_fen = "6k1/5ppp/8/8/8/8/8/R5K1 w - - 0 1"
        pb, ob, gs = parse_fen(mate_fen)
        clear_transposition_table(tt)
        reset_search_context(ctx, reset_shared=True)
        sc0, _ = quiescence_search(pb, ob, gs, _i32(-30000), _i32(30000), _i32(1), ctx, _i32(0), True)
        self.assertGreaterEqual(int(sc0), C.MATE_IN_MAX_PLY)

        clear_transposition_table(tt)
        reset_search_context(ctx, reset_shared=True)
        sc1, _ = quiescence_search(pb, ob, gs, _i32(-30000), _i32(30000), _i32(1), ctx, _i32(1), True)
        self.assertLess(int(sc1), 500)

        # 2. Quiet check fork winning undefended Rook: 1. Qe5+ (or Qd4+) forks Kh8 and Ra1
        fork_fen = "7k/5p1p/8/8/8/4Q3/5PPK/r7 w - - 0 1"
        pb_f, ob_f, gs_f = parse_fen(fork_fen)
        clear_transposition_table(tt)
        reset_search_context(ctx, reset_shared=True)
        sc_fork0, _ = quiescence_search(pb_f, ob_f, gs_f, _i32(-30000), _i32(30000), _i32(1), ctx, _i32(0), True)

        clear_transposition_table(tt)
        reset_search_context(ctx, reset_shared=True)
        sc_fork1, _ = quiescence_search(pb_f, ob_f, gs_f, _i32(-30000), _i32(30000), _i32(1), ctx, _i32(1), True)
        self.assertGreater(int(sc_fork0) - int(sc_fork1), 400)

    def test_qsearch_quiet_check_does_not_hallucinate_vs_safe_quiet_evasion(self):
        ctx = create_default_search_context(tt_mb=2)
        # 1. Rd8+ is defended by Ba5; Black has losing capture Qxd8 AND safe quiet escape Kh7
        fen = "6k1/4qpp1/7p/B7/8/8/5PPP/3R2K1 w - - 0 1"
        pb, ob, gs = parse_fen(fen)
        clear_transposition_table(ctx.transposition_table)
        reset_search_context(ctx, reset_shared=True)
        sc, _ = quiescence_search(pb, ob, gs, _i32(-30000), _i32(30000), _i32(1), ctx, _i32(0), True)
        self.assertLess(int(sc), 150)

    def test_classical_disk_cache_has_zero_unresolved_symbols(self):
        cache_dir = ROOT / "chess_engine" / "classical" / "__pycache__"
        nbc_files = sorted(cache_dir.glob("*.nbc"))
        self.assertGreater(len(nbc_files), 0)
        for nbc in nbc_files:
            data = nbc.read_bytes()
            self.assertNotIn(b".numba.unresolved$", data, f"Unresolved symbol in {nbc.name}")


if __name__ == "__main__":
    unittest.main()
