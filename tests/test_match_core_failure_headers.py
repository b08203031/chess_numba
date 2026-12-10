import unittest

from types import SimpleNamespace
from unittest import mock
import numpy as np
from tools.match_core import InProcessEngine, SearchLimit, _export_pgn, _set_node_comment, play_game
import chess
import chess.pgn


class _V2CommentNode:
    def __init__(self):
        self.comments = []


class _FailingEngine:
    name = 'Failing'

    def new_game(self, _start_fen):
        return None

    def get_move(self, _limit):
        raise RuntimeError('boom\nwith detail')


class _IdleEngine:
    name = 'Idle'

    def new_game(self, _start_fen):
        return None


class TestMatchCoreFailureHeaders(unittest.TestCase):
    def test_search_failure_records_safe_diagnostic_headers(self):
        result = play_game(
            _FailingEngine(),
            _IdleEngine(),
            SearchLimit(depth=1),
            SearchLimit(depth=1),
            game_number=1,
        )
        self.assertEqual(result.pgn.headers['Termination'], 'engine failure')
        self.assertEqual(result.pgn.headers['Result'], '0-1')
        self.assertEqual(result.pgn.headers['FailurePly'], '1.')
        self.assertEqual(result.pgn.headers['Failure'], 'Failing: RuntimeError: boom with detail')

    def test_set_node_comment_supports_python_chess_v1_and_v2(self):
        v2_node = _V2CommentNode()
        _set_node_comment(v2_node, 'd=12, eval=+0.15, n=1000, t=5ms')
        self.assertEqual(v2_node.comments, ['d=12, eval=+0.15, n=1000, t=5ms'])
        self.assertFalse(hasattr(v2_node, 'comment'))

        game = chess.pgn.Game()
        child = game.add_variation(chess.Move.from_uci('e2e4'))
        _set_node_comment(child, 'd=12, eval=+0.15, n=1000, t=5ms')
        pgn_text = _export_pgn(game)
        self.assertIn('{ d=12, eval=+0.15, n=1000, t=5ms }', pgn_text)

    def test_inprocess_engine_reports_total_nodes_including_qnodes(self):
        fake_ctx = SimpleNamespace(eval_weights=np.zeros(1, dtype=np.int32))
        fake_factory = SimpleNamespace(
            name='Fake',
            threads=1,
            max_ply=64,
            no_move=0,
            constants=SimpleNamespace(),
            parse_fen=lambda _fen: ([], [], [0, 0, 0, 0, 12345]),
            move_to_uci=lambda _mv: 'e2e4',
            search=lambda *a, **kw: (123, 25, 30000, 20000, 100, 14),
            _apply_runtime_search_overrides=lambda _ctx: None,
            _set_namespace_eval_weights=lambda _ctx: None,
        )
        eng = InProcessEngine(fake_factory, fake_ctx)
        with mock.patch('tools.match_core._reset_context'):
            eng.new_game(None)
        move, info = eng.get_move(SearchLimit(nodes=50000))
        self.assertEqual(move.uci(), 'e2e4')
        self.assertIn('n=50000,', info)


if __name__ == '__main__':
    unittest.main()
