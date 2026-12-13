from __future__ import annotations

from pathlib import Path
import unittest

from chess_engine.classical import constants as C
from chess_engine.classical.engine_types import create_default_search_context
from chess_engine.classical.fen_parser import parse_fen
from chess_engine.classical.move import move_to_uci
from chess_engine.classical.search import iterative_deepening_search
from chess_engine.classical.transposition_table import clear_transposition_table


ROOT = Path(__file__).resolve().parents[1]


class TestSearchWave51RfpNmp(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.ctx = create_default_search_context(tt_mb=16)
        pb, ob, gs = parse_fen("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1")
        iterative_deepening_search(pb, ob, gs, 1, {"optimum_time": 0, "maximum_time": 0}, cls.ctx, verbose=False)

    def test_wave5_1_rfp_and_nmp_constants_and_formulas(self) -> None:
        self.assertEqual(int(C.RFP_MAX_DEPTH), 8)
        self.assertEqual(int(C.NMP_R_BASE), 4)
        self.assertEqual(int(C.NMP_R_DIV), 4)
        self.assertEqual(int(C.NMP_EVAL_MARGIN_MAX), 3)
        self.assertEqual(int(C.NMP_VERIFICATION_DEPTH), 12)

        # RFP margin must remain strictly positive at depth=1 even when improving=True.
        for tt_hit in (True, False):
            rfp_unit = int(C.RFP_BASE_MULT) + (0 if tt_hit else int(C.RFP_NO_TT_PENALTY))
            margin_d1_imp = rfp_unit * 1 - (rfp_unit >> 1)
            margin_d1_non_imp = rfp_unit * 1
            margin_d2_imp = rfp_unit * 2 - (rfp_unit >> 1)
            self.assertGreater(margin_d1_imp, 0)
            self.assertGreater(margin_d1_non_imp, margin_d1_imp)
            self.assertGreater(margin_d2_imp, margin_d1_non_imp)

        # NMP reduction should keep positive reduced search depth by d=8..10 (non-crushing R).
        for depth in (8, 9, 10):
            r_min = int(C.NMP_R_BASE) + depth // int(C.NMP_R_DIV)
            self.assertGreater(depth - r_min, 0)

    def test_pure_pawn_endgame_breakthrough_not_pruned_by_rfp(self) -> None:
        # Classic K+3P vs K+3P breakthrough: 1. g6! wins (promotion line takes 9+ plies).
        fen = "8/5ppp/8/5PPP/8/8/1K6/7k w - - 0 1"
        clear_transposition_table(self.ctx.transposition_table)
        pb, ob, gs = parse_fen(fen)
        move, score, _, _, _, completed_depth = iterative_deepening_search(
            pb, ob, gs, 12, {"optimum_time": 0, "maximum_time": 0}, self.ctx, verbose=False
        )
        self.assertGreaterEqual(int(completed_depth), 12)
        self.assertEqual(move_to_uci(move), "g5g6")
        self.assertGreater(int(score), 200)

    def test_search_sanity_and_zero_unresolved_symbols_in_cache(self) -> None:
        for fen in (
            "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
            "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
        ):
            clear_transposition_table(self.ctx.transposition_table)
            pb, ob, gs = parse_fen(fen)
            move, score, nodes, _, _, completed_depth = iterative_deepening_search(
                pb, ob, gs, 5, {"optimum_time": 0, "maximum_time": 0}, self.ctx, verbose=False
            )
            self.assertNotEqual(int(move), int(C.NO_MOVE))
            self.assertEqual(int(completed_depth), 5)
            self.assertGreater(int(nodes), 0)
            self.assertLess(abs(int(score)), int(C.MATE_SCORE))

        cache_dir = ROOT / "chess_engine/classical/__pycache__"
        nbc_files = list(cache_dir.glob("*.nbc"))
        self.assertGreater(len(nbc_files), 0)
        unresolved = [p.name for p in nbc_files if b".numba.unresolved$" in p.read_bytes()]
        self.assertEqual(unresolved, [])


if __name__ == "__main__":
    unittest.main()
