import unittest
import numpy as np

from chess_engine.classical.fen_parser import parse_fen
from chess_engine.classical.bitboard_utils import BB_SQUARES
from chess_engine.classical.evaluation import evaluate_attacks_mobility_threats


class TestPinnedEvalGeometry(unittest.TestCase):
    def test_white_queen_orthogonal_pin_geometry(self):
        # White Ke1 (sq 4), Qe3 (sq 20), Black Re8 (sq 60), Kh8 (sq 63)
        # Queen is strictly pinned on the e-file.
        # Off-ray diagonal attacks on Rank 1 (e.g. c1=sq 2, g1=sq 6) must NOT be present in queen attacks.
        fen = "4r2k/8/8/8/8/4Q3/8/4K3 w - - 0 1"
        piece_bbs, occupancy_bbs, game_state = parse_fen(fen)
        res = evaluate_attacks_mobility_threats(
            piece_bbs, occupancy_bbs, 4, 63, np.uint64(0), np.uint64(0), np.uint8(0)
        )
        white_queen_attacks = res[17]
        pinned_white = res[6]

        self.assertTrue(bool(pinned_white & BB_SQUARES[20]), "White Queen on e3 must be detected as pinned")
        self.assertFalse(bool(white_queen_attacks & BB_SQUARES[2]), "Off-ray attack on c1 must be masked out")
        self.assertFalse(bool(white_queen_attacks & BB_SQUARES[6]), "Off-ray attack on g1 must be masked out")
        self.assertTrue(bool(white_queen_attacks & BB_SQUARES[28]), "Pin-ray attack on e4 must be retained")
        self.assertTrue(bool(white_queen_attacks & BB_SQUARES[12]), "Pin-ray attack on e2 must be retained")

    def test_white_queen_diagonal_pin_geometry(self):
        # White Ke1 (sq 4), Qg3 (sq 22), Black Bh4 (sq 31), Kh8 (sq 63)
        # Queen is strictly pinned on the e1-h4 diagonal (sq 4, 13, 22, 31).
        # Off-ray horizontal attack c3 (sq 18) lies on the other diagonal through e1 and must NOT be present.
        fen = "7k/8/8/8/7b/6Q1/8/4K3 w - - 0 1"
        piece_bbs, occupancy_bbs, game_state = parse_fen(fen)
        res = evaluate_attacks_mobility_threats(
            piece_bbs, occupancy_bbs, 4, 63, np.uint64(0), np.uint64(0), np.uint8(0)
        )
        white_queen_attacks = res[17]
        pinned_white = res[6]

        self.assertTrue(bool(pinned_white & BB_SQUARES[22]), "White Queen on g3 must be detected as pinned")
        self.assertFalse(bool(white_queen_attacks & BB_SQUARES[18]), "Off-ray attack on c3 must be masked out")
        self.assertTrue(bool(white_queen_attacks & BB_SQUARES[31]), "Pin-ray attack on h4 must be retained")
        self.assertTrue(bool(white_queen_attacks & BB_SQUARES[13]), "Pin-ray attack on f2 must be retained")

    def test_black_queen_orthogonal_pin_geometry(self):
        # Black Ke8 (sq 60), Qe6 (sq 44), White Re1 (sq 4), Kh1 (sq 7)
        # Black Queen is strictly pinned on the e-file.
        # Off-ray diagonal attacks on Rank 8 (c8=sq 58, g8=sq 62) must NOT be present in queen attacks.
        fen = "4k3/8/4q3/8/8/8/8/4R2K b - - 0 1"
        piece_bbs, occupancy_bbs, game_state = parse_fen(fen)
        res = evaluate_attacks_mobility_threats(
            piece_bbs, occupancy_bbs, 7, 60, np.uint64(0), np.uint64(0), np.uint8(0)
        )
        black_queen_attacks = res[21]
        pinned_black = res[7]

        self.assertTrue(bool(pinned_black & BB_SQUARES[44]), "Black Queen on e6 must be detected as pinned")
        self.assertFalse(bool(black_queen_attacks & BB_SQUARES[58]), "Off-ray attack on c8 must be masked out")
        self.assertFalse(bool(black_queen_attacks & BB_SQUARES[62]), "Off-ray attack on g8 must be masked out")
        self.assertTrue(bool(black_queen_attacks & BB_SQUARES[52]), "Pin-ray attack on e7 must be retained")
        self.assertTrue(bool(black_queen_attacks & BB_SQUARES[36]), "Pin-ray attack on e5 must be retained")

    def test_black_queen_diagonal_pin_geometry(self):
        # Black Ke8 (sq 60), Qg6 (sq 46), White Bh5 (sq 39), Kh1 (sq 7)
        # Queen is strictly pinned on the e8-h5 diagonal (sq 60, 53, 46, 39).
        # Off-ray horizontal attack c6 (sq 42) lies on the other diagonal through e8 and must NOT be present.
        fen = "4k3/8/6q1/7B/8/8/8/7K b - - 0 1"
        piece_bbs, occupancy_bbs, game_state = parse_fen(fen)
        res = evaluate_attacks_mobility_threats(
            piece_bbs, occupancy_bbs, 7, 60, np.uint64(0), np.uint64(0), np.uint8(0)
        )
        black_queen_attacks = res[21]
        pinned_black = res[7]

        self.assertTrue(bool(pinned_black & BB_SQUARES[46]), "Black Queen on g6 must be detected as pinned")
        self.assertFalse(bool(black_queen_attacks & BB_SQUARES[42]), "Off-ray attack on c6 must be masked out")
        self.assertTrue(bool(black_queen_attacks & BB_SQUARES[39]), "Pin-ray attack on h5 must be retained")
        self.assertTrue(bool(black_queen_attacks & BB_SQUARES[53]), "Pin-ray attack on f7 must be retained")

    def test_a5_discovered_check_and_battery_blockers(self):
        from chess_engine.classical.evaluation import (
            DEFAULT_EVAL_WEIGHTS,
            _evaluate_attacks_mobility_threats_ew,
            _king_blockers_inline,
            evaluate_position,
        )
        from chess_engine.classical.move_generator import get_pinned_pieces
        from tuner.parameters import ParameterManager
        from tuner.tunable_eval import evaluate_position_tunable

        theta0 = ParameterManager().get_initial_theta()
        fens_expected = (
            # Enemy rook d8 + enemy knight d4 shielding White Kd1 (discovered-check blocker on d4=27)
            ("3r2k1/5ppp/8/8/3n4/8/5PPP/3K2NR w - - 0 1", BB_SQUARES[27], np.uint64(0)),
            # Enemy Q(e8)+R(e6) battery + enemy knight e4 shielding White Ke1 (blocker on e4=28)
            ("4q1k1/5ppp/4r3/8/4n3/8/5PPP/3QK1NR w - - 0 1", BB_SQUARES[28], np.uint64(0)),
            # Own knight e4 pinned by Black queen e8 against White Ke1 (equal material, avoids lazy/special exit)
            ("1n2q1k1/5ppp/8/r7/4N3/8/5PPP/3QK1R1 w - - 0 1", BB_SQUARES[28], BB_SQUARES[28]),
        )
        for fen, exp_blk, exp_pin in fens_expected:
            pb, ob, gs = parse_fen(fen)
            wk = int(pb[5]).bit_length() - 1
            blk = _king_blockers_inline(pb[5], wk, ob[2], pb[8], pb[9], pb[10])
            self.assertEqual(np.uint64(blk), np.uint64(exp_blk), fen)
            our_sc, pin_w, _ = evaluate_position(pb, ob, gs, lazy=False)
            self.assertEqual(np.uint64(pin_w), np.uint64(exp_pin), fen)
            self.assertEqual(np.uint64(pin_w), np.uint64(get_pinned_pieces(pb, ob, 0)), fen)
            tun_sc = int(evaluate_position_tunable(pb, ob, gs, theta0, False))
            self.assertEqual(int(our_sc), tun_sc, fen)
            amt = _evaluate_attacks_mobility_threats_ew(pb, ob, wk, int(pb[11]).bit_length() - 1, np.uint64(0), np.uint64(0), np.uint8(gs[1]), DEFAULT_EVAL_WEIGHTS)
            self.assertEqual(len(amt), 31)

    def test_a4_passed_pawn_king_proximity_unclamped_and_max_dist_5(self):
        from chess_engine.classical.constants import (
            KING_PROX_MAX_BONUS,
            KING_PROX_MIN_BONUS,
            KING_PROXIMITY_MAX_DIST,
        )
        from chess_engine.classical.evaluation import (
            DEFAULT_EVAL_WEIGHTS,
            evaluate_passed_pawns,
            evaluate_position,
        )
        from tuner.parameters import ParameterManager
        from tuner.tunable_eval import evaluate_position_tunable

        self.assertEqual(KING_PROXIMITY_MAX_DIST, 5)
        self.assertEqual(KING_PROX_MIN_BONUS, -500)
        self.assertEqual(KING_PROX_MAX_BONUS, 500)

        theta0 = ParameterManager().get_initial_theta()
        # d7 passed pawn (rank 6, w=14), block_sq=d8, friendly king c7 (d_f=1)
        fen_d7 = "7r/2KP4/8/8/8/8/8/R6k w - - 0 1"  # enemy king h1 (cheb=7 -> clamped 5)
        fen_d5 = "7r/2KP4/8/8/8/5k2/8/R7 w - - 0 1"  # enemy king f3 (cheb=5)
        fen_d1 = "7r/2KPk3/8/8/8/8/8/R7 w - - 0 1"  # enemy king e7 (cheb=1)

        eg_vals = []
        for fen in (fen_d7, fen_d5, fen_d1):
            pb, ob, gs = parse_fen(fen)
            wk = int(pb[5]).bit_length() - 1
            bk = int(pb[11]).bit_length() - 1
            _, eg_p, _ = evaluate_passed_pawns(
                pb, ob, np.uint64(0), np.uint64(0),
                np.uint64(pb[0]), np.uint64(0), wk, bk, DEFAULT_EVAL_WEIGHTS,
            )
            eg_vals.append(int(eg_p))
            our_sc = int(evaluate_position(pb, ob, gs, lazy=False)[0])
            tun_sc = int(evaluate_position_tunable(pb, ob, gs, theta0, False))
            self.assertEqual(our_sc, tun_sc, fen)

        eg_far7, eg_far5, eg_near1 = eg_vals
        # KING_PROXIMITY_MAX_DIST == 5 clamps dist 7 and dist 5 identically
        self.assertEqual(eg_far7, eg_far5)
        # Unclamped: prox(5,1) - prox(1,1) = ((5*8//3 - 1) - (1*8//3 - 1)) * 14 = (13 - 2) * 14 = 154
        self.assertEqual(eg_far5 - eg_near1, 154)


if __name__ == "__main__":
    unittest.main()
