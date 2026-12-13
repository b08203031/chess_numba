from __future__ import annotations

from pathlib import Path
import unittest

from chess_engine.classical import constants as C
from chess_engine.classical.engine_types import create_default_search_context, reset_search_context
from chess_engine.classical.fen_parser import parse_fen
from chess_engine.classical.move import move_to_uci
from chess_engine.classical.search import iterative_deepening_search
from chess_engine.classical.transposition_table import clear_transposition_table


ROOT = Path(__file__).resolve().parents[1]


class TestSearchWave52Lmr(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.ctx = create_default_search_context(tt_mb=16)
        pb, ob, gs = parse_fen("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1")
        iterative_deepening_search(pb, ob, gs, 1, {"optimum_time": 0, "maximum_time": 0}, cls.ctx, verbose=False)

    def test_wave5_2_lmr_constants_and_pv_protection_contract(self) -> None:
        self.assertEqual(int(C.LMR_TABLE_SCALE_PERCENT), 105)
        self.assertEqual(int(C.LMR_TTPV_INCREASE), 768)
        self.assertEqual(int(C.LMR_TTPV_DECREASE_BASE), 2048)
        self.assertEqual(int(C.LMR_TTPV_PV_BONUS), 1004)
        # Preserve E50/E133/E137 invariants from historical experiments.
        self.assertEqual(int(C.LMR_NOT_IMP_NUM), 205)
        self.assertEqual(int(C.PRUNING_CAPTURE_SEE_MARGIN), -97)

        search_src = (ROOT / "chess_engine/classical/search.py").read_text(encoding="utf-8")
        lmr_start = search_src.index("def _compute_lmr_reduction_jit(")
        lmr_end = search_src.index("def _tt_deep_verify_jit(", lmr_start)
        lmr_body = search_src[lmr_start:lmr_end]
        self.assertIn("search_depth + LMR_D_MAX_EXTRA)) + (1 if is_pv else 0)", lmr_body)

        raw_start = search_src.index("def _search_raw(")
        raw_end = search_src.index("def _search(", raw_start)
        raw_body = search_src[raw_start:raw_end]
        self.assertIn("lmr = max(0, min(lmr, search_depth - 1))", raw_body)

    def test_game4_tactical_refutation_and_search_sanity(self) -> None:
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

        # SF11 Game 4 tactic: 1. Bc6! wins clearly.
        game4_fen = "1k3r2/2p3q1/3p4/1BPP3n/1P2P2P/Q3B2b/2K3p1/5nR1 w - - 2 34"
        clear_transposition_table(self.ctx.transposition_table)
        reset_search_context(self.ctx)
        pb, ob, gs = parse_fen(game4_fen)
        move, score, _, _, _, completed_depth = iterative_deepening_search(
            pb, ob, gs, 15, {"optimum_time": 0, "maximum_time": 0}, self.ctx, verbose=False
        )
        self.assertGreaterEqual(int(completed_depth), 15)
        self.assertEqual(move_to_uci(move), "b5c6")
        self.assertGreater(int(score), 500)

    def test_zero_unresolved_symbols_in_cache(self) -> None:
        cache_dir = ROOT / "chess_engine/classical/__pycache__"
        nbc_files = list(cache_dir.glob("*.nbc"))
        self.assertGreater(len(nbc_files), 0)
        unresolved = [p.name for p in nbc_files if b".numba.unresolved$" in p.read_bytes()]
        self.assertEqual(unresolved, [])


if __name__ == "__main__":
    unittest.main()
