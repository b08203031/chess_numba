from __future__ import annotations

import unittest
from pathlib import Path

import chess

from tools import eval_only_match


class TestEvalOnlyMatchOpponents(unittest.TestCase):
    def test_eval_opponent_presets_exist_and_answer_eval(self) -> None:
        start_fen = chess.STARTING_FEN
        after_e4_fen = "rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq - 0 1"
        white_up_q_w = "rnb1kbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"
        white_up_q_b = "rnb1kbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR b KQkq - 0 1"

        for key in ("stash", "ethereal", "weiss"):
            meta = eval_only_match.EVAL_OPPONENTS[key]
            exe_path = Path(str(meta["path"]))
            self.assertTrue(exe_path.exists(), f"Missing eval executable for {key}: {exe_path}")

            client = eval_only_match._ExternalEvalClient(str(exe_path), label=str(meta["label"]))
            try:
                cp_start, terms = client.eval_fen(start_fen, chess.WHITE, parse_terms=False)
                self.assertEqual(terms, {})
                self.assertGreater(cp_start, -100)
                self.assertLess(cp_start, 100)

                cp_e4_b, _ = client.eval_fen(after_e4_fen, chess.BLACK, parse_terms=False)
                # Black to move after 1.e4 -> slightly negative in STM POV.
                self.assertLess(cp_e4_b, 50)

                cp_up_q_w, _ = client.eval_fen(white_up_q_w, chess.WHITE, parse_terms=False)
                cp_up_q_b, _ = client.eval_fen(white_up_q_b, chess.BLACK, parse_terms=False)
                self.assertGreater(cp_up_q_w, 800)
                self.assertLess(cp_up_q_b, -800)

                best_mv, best_sc = eval_only_match._choose_eval_only_move(
                    chess.Board(),
                    eval_only_match._make_sf11_eval_fn(client),
                )
                self.assertIn(best_mv, chess.Board().legal_moves)
                self.assertIsInstance(best_sc, int)
            finally:
                client.close()


if __name__ == "__main__":
    unittest.main()
