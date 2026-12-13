from __future__ import annotations

import time
import unittest

from chess_engine.classical import constants as C
from chess_engine.classical.engine_types import create_default_search_context
from chess_engine.classical.fen_parser import parse_fen
from chess_engine.classical.search import iterative_deepening_search, quiescence_search
from chess_engine.classical.transposition_table import clear_transposition_table


class TestSearchP0AndQsDepth(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.ctx = create_default_search_context(tt_mb=16)
        pb, ob, gs = parse_fen("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1")
        iterative_deepening_search(pb, ob, gs, 1, {"optimum_time": 0, "maximum_time": 0}, cls.ctx, verbose=False)

    def test_max_quiescence_depth(self) -> None:
        self.assertEqual(int(C.MAX_QUIESCENCE_DEPTH), 32)

    def test_fixed_movetime_uses_full_budget_and_clock_mode_keeps_optimum_stop(self) -> None:
        kiwipete = "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1"

        clear_transposition_table(self.ctx.transposition_table)
        pb, ob, gs = parse_fen(kiwipete)
        t0 = time.perf_counter()
        iterative_deepening_search(
            pb, ob, gs, 64, {"optimum_time": 250, "maximum_time": 250}, self.ctx, verbose=False
        )
        fixed_ms = (time.perf_counter() - t0) * 1000.0
        self.assertGreaterEqual(fixed_ms, 200.0)
        self.assertLess(fixed_ms, 450.0)

        clear_transposition_table(self.ctx.transposition_table)
        pb2, ob2, gs2 = parse_fen(kiwipete)
        t1 = time.perf_counter()
        iterative_deepening_search(
            pb2, ob2, gs2, 64, {"optimum_time": 80, "maximum_time": 320}, self.ctx, verbose=False
        )
        clock_ms = (time.perf_counter() - t1) * 1000.0
        self.assertLess(clock_ms, 220.0)

    def test_qsearch_resolves_capture_chain_beyond_five_plies(self) -> None:
        # 6-capture tension on d5/e4 (more than 5 plies in QSearch).
        fen = "3qr1k1/1pp2ppp/2nb1n2/3p4/3P4/2NB1N2/1PP2PPP/3QR1K1 w - - 0 1"
        clear_transposition_table(self.ctx.transposition_table)
        pb, ob, gs = parse_fen(fen)
        score, q_nodes = quiescence_search(pb, ob, gs, -30000, 30000, 0, self.ctx, 0, True)
        self.assertGreater(int(q_nodes), 0)
        self.assertLess(abs(int(score)), 30000)


if __name__ == "__main__":
    unittest.main()
