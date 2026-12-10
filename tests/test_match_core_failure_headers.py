import unittest

from tools.match_core import SearchLimit, _export_pgn, _set_node_comment, play_game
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


if __name__ == '__main__':
    unittest.main()
