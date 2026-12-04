import unittest
import numpy as np

from chess_engine.classical.bitboard_utils import (
    SQUARES_BETWEEN,
    count_bits,
    get_lsb_index,
)
from chess_engine.classical.board_operations import make_move, unmake_move
from chess_engine.classical.constants import (
    BISHOP,
    BLACK,
    EG_MATERIAL_VALUES,
    KING,
    KNIGHT,
    MATERIAL_TABLE_SIZE,
    MG_MATERIAL_VALUES,
    PAWN,
    PSQT_SCORE_INDEX,
    PST_EG,
    PST_MG,
    QUEEN,
    ROOK,
    WHITE,
)
from chess_engine.classical.engine_types import (
    SearchContext,
    create_smp_helper_context,
    reset_search_context,
)
from chess_engine.classical.evaluation import _evaluate_position_jit
from chess_engine.classical.fen_parser import parse_fen
from chess_engine.classical.material import probe_material_table
from chess_engine.classical.move import SPECIAL_MOVE_FLAG_CASTLING, encode_move, move_to_uci
from chess_engine.classical.move_generator import (
    KING_ATTACKS,
    KNIGHT_ATTACKS,
    PAWN_ATTACKS,
    generate_evasion_captures_buffer,
    generate_evasion_quiets_buffer,
    generate_evasions_buffer,
    generate_legal_moves,
    generate_pseudo_legal_captures_buffer,
    generate_pseudo_legal_moves_buffer,
    generate_pseudo_legal_quiets_buffer,
    get_bishop_attacks,
    get_rook_attacks,
    is_move_pseudo_legal,
    is_square_attacked,
)
from chess_engine.classical.search import iterative_deepening_search
from chess_engine.classical.transposition_table import create_transposition_table


def _make_context(tt_mb=1):
    max_ply = 128
    tt = create_transposition_table(tt_mb)
    return SearchContext(
        tt,
        np.zeros(max_ply * 2, dtype=np.uint16),
        np.zeros((max_ply, max_ply), dtype=np.uint16),
        np.zeros((12, 64), dtype=np.int32),
        np.zeros((64, 64), dtype=np.int32),
        np.zeros((5, 12, 64, 12, 64), dtype=np.int16),
        np.zeros((12, 64, 6), dtype=np.int32),
        np.full((8192, 12, 64), -1238, dtype=np.int16),
        np.zeros(16384, dtype=np.int16),
        np.zeros(16384, dtype=np.int16),
        np.zeros(16384, dtype=np.int16),
        np.zeros(16384, dtype=np.int16),
        np.zeros((12, 64, 12, 64), dtype=np.int16),
    )


def _unpack_psqt(packed_u64):
    raw = np.uint64(packed_u64)
    mg = int(np.int32(np.uint32(raw)))
    eg = int(np.int32(np.uint32((raw + np.uint64(0x80000000)) >> np.uint64(32))))
    return mg, eg


def _recompute_psqt_from_bbs(piece_bbs):
    mg = 0
    eg = 0
    for idx in range(12):
        bb = int(piece_bbs[idx])
        is_black = idx >= 6
        ptype = idx - 6 if is_black else idx
        sign = -1 if is_black else 1
        while bb:
            lsb = bb & -bb
            sq = lsb.bit_length() - 1
            pst_sq = sq ^ 56 if is_black else sq
            mg += sign * int(PST_MG[ptype, pst_sq])
            eg += sign * int(PST_EG[ptype, pst_sq])
            bb ^= lsb
    return mg, eg


def _evasion_geometry(piece_bbs, occupancy_bbs, side):
    opp = BLACK if side == WHITE else WHITE
    k_idx = 5 if side == WHITE else 11
    ksq = int(get_lsb_index(piece_bbs[k_idx]))
    off = 6 if opp == BLACK else 0
    occ = occupancy_bbs[2]
    checkers = np.uint64(0)
    checkers |= piece_bbs[off + PAWN] & PAWN_ATTACKS[opp, ksq]
    checkers |= piece_bbs[off + KNIGHT] & KNIGHT_ATTACKS[ksq]
    checkers |= get_bishop_attacks(ksq, occ) & (piece_bbs[off + BISHOP] | piece_bbs[off + QUEEN])
    checkers |= get_rook_attacks(ksq, occ) & (piece_bbs[off + ROOK] | piece_bbs[off + QUEEN])
    checkers |= piece_bbs[off + KING] & KING_ATTACKS[ksq]
    cc = int(count_bits(checkers))
    et = np.uint64(0)
    if cc == 1:
        csq = int(get_lsb_index(checkers))
        et = checkers | SQUARES_BETWEEN[ksq, csq]
    return np.int32(cc), np.uint64(et)


def _filter_legal_oracle(piece_bbs, occupancy_bbs, game_state, candidate_moves):
    side = int(game_state[0])
    opp = BLACK if side == WHITE else WHITE
    k_idx = 5 if side == WHITE else 11
    legal = set()
    for m in candidate_moves:
        ui = make_move(piece_bbs, occupancy_bbs, game_state, np.uint16(m))
        ksq = int(get_lsb_index(piece_bbs[k_idx]))
        if not is_square_attacked(piece_bbs, occupancy_bbs, ksq, opp):
            legal.add(int(m))
        unmake_move(piece_bbs, occupancy_bbs, game_state, np.uint16(m), ui)
    return legal


class TestRouteAT1EvalIncremental(unittest.TestCase):
    def test_incremental_psqt_parity_and_reversibility(self):
        test_positions = [
            # Quiet + captures + castling (Kiwipete)
            ("r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1", None),
            # En passant + Black castling
            ("r3k2r/ppp1p1pp/2n2n2/3pP3/8/8/PPPP1PPP/R3K2R w KQkq d6 0 1", None),
            ("r3k2r/ppp2ppp/2n2n2/3p4/8/8/PPPPPPPP/R3K2R b KQkq - 0 1", None),
            # Promotions (quiet + capture, both colors)
            ("3q1n2/4P3/8/8/8/8/4p3/3Q1N1K w - - 0 1", ["e7e8q", "e7e8r", "e7e8b", "e7e8n", "e7d8q", "e7f8n"]),
            ("3q1n1k/4P3/8/8/8/8/4p3/3Q1N1K b - - 0 1", ["e2e1q", "e2e1r", "e2e1b", "e2e1n", "e2d1q", "e2f1r"]),
        ]
        for fen, required_ucis in test_positions:
            pb, ob, gs = parse_fen(fen)
            self.assertGreater(len(gs), PSQT_SCORE_INDEX)
            init_packed = gs[PSQT_SCORE_INDEX]
            self.assertEqual(_unpack_psqt(init_packed), _recompute_psqt_from_bbs(pb))

            moves = generate_legal_moves(pb, ob, gs)
            uci_map = {move_to_uci(int(m)): int(m) for m in moves}
            if required_ucis is not None:
                for u in required_ucis:
                    self.assertIn(u, uci_map, f"Missing {u} in {fen}")
                to_test = [uci_map[u] for u in required_ucis]
            else:
                to_test = [int(m) for m in moves]

            for m in to_test:
                ui = make_move(pb, ob, gs, np.uint16(m))
                self.assertEqual(
                    _unpack_psqt(gs[PSQT_SCORE_INDEX]),
                    _recompute_psqt_from_bbs(pb),
                    f"PSQT mismatch after {move_to_uci(m)} on {fen}",
                )
                unmake_move(pb, ob, gs, np.uint16(m), ui)
                self.assertEqual(gs[PSQT_SCORE_INDEX], init_packed)

    def test_material_table_hit_miss_ew_sig_and_context_isolation(self):
        ctx = _make_context(1)
        self.assertEqual(len(ctx.material_table), MATERIAL_TABLE_SIZE)
        ew = ctx.eval_weights

        # First probe populates the slot; repeated probe hits with identical result
        r1 = probe_material_table(6, 2, 2, 2, 1, 6, 2, 2, 2, 1, ew, ctx)
        r2 = probe_material_table(6, 2, 2, 2, 1, 6, 2, 2, 2, 1, ew, ctx)
        self.assertEqual(tuple(int(x) for x in r1), tuple(int(x) for x in r2))

        # Live eval_weights mutation changes ew_sig and recomputes mg_val/eg_val
        old_val = int(ew[36])  # EW_MG_MAT[KNIGHT]
        ew[36] = old_val + 15
        try:
            r3 = probe_material_table(6, 2, 2, 2, 1, 6, 2, 2, 2, 1, ew, ctx)
            self.assertNotEqual(tuple(int(x) for x in r3), tuple(int(x) for x in r1))
            pb, ob, gs = parse_fen("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1")
            s_ctx, _, _ = _evaluate_position_jit(pb, ob, gs, False, ctx)
            self.assertIsInstance(int(s_ctx), int)
        finally:
            ew[36] = old_val

        # Helper context owns its own material_table; reset_search_context invalidates keys
        helper = create_smp_helper_context(ctx)
        self.assertIsNot(helper.material_table, ctx.material_table)
        probe_material_table(4, 1, 1, 2, 0, 4, 1, 1, 2, 0, helper.eval_weights, helper)
        reset_search_context(ctx)
        self.assertTrue(np.all(ctx.material_table["key"] == np.uint64(0xFFFFFFFFFFFFFFFF)))
        # Helper remains independent of main context reset
        self.assertTrue(np.any(helper.material_table["key"] != np.uint64(0xFFFFFFFFFFFFFFFF)))


class TestRouteAT2EvasionGenerators(unittest.TestCase):
    IN_CHECK_FENS = [
        ("single_knight_check", "4k3/8/8/8/8/3n4/4Q3/4K3 w - - 0 1"),
        ("double_check", "4k3/8/8/8/1b6/8/4R3/4K1r1 w - - 0 1"),
        ("pinned_defender_in_check", "4k3/8/8/4r3/7q/8/4N3/4K3 w - - 0 1"),
        ("ep_captures_checker", "8/8/8/4k3/2pP4/8/8/4K3 b - d3 0 1"),
        ("ep_blocks_check_ray", "5K2/8/8/3pP3/1b6/8/8/7k w - d6 0 1"),
        ("promo_block_and_capture", "K6r/1P4P1/8/8/8/8/8/7k w - - 0 1"),
        ("double_push_block", "4k3/7q/8/8/8/8/4P3/1K6 w - - 0 1"),
        ("king_capture_undefended", "4k3/8/8/8/8/8/4r3/4K3 w - - 0 1"),
        ("king_capture_defended", "4k3/4r3/8/8/8/8/4r3/4K3 w - - 0 1"),
    ]

    def test_evasion_generators_and_legal_moves_match_oracle(self):
        buf = np.zeros((4, 256), dtype=np.uint16)
        for name, fen in self.IN_CHECK_FENS:
            pb, ob, gs = parse_fen(fen)
            side = int(gs[0])
            opp = BLACK if side == WHITE else WHITE
            ksq = int(get_lsb_index(pb[5 if side == WHITE else 11]))
            self.assertTrue(is_square_attacked(pb, ob, ksq, opp), f"{name} must start in check")
            n_pseudo = generate_pseudo_legal_moves_buffer(pb, ob, gs, buf, 0)
            oracle = _filter_legal_oracle(pb, ob, gs, [int(buf[0, i]) for i in range(n_pseudo)])

            # 1. generate_legal_moves
            legal = [int(m) for m in generate_legal_moves(pb, ob, gs)]
            self.assertEqual(len(legal), len(set(legal)), f"Duplicate legal moves in {name}")
            self.assertEqual(set(legal), oracle, f"generate_legal_moves mismatch in {name}")

            # 2. generate_evasions_buffer
            n_ev = generate_evasions_buffer(pb, ob, gs, buf, 1)
            ev_list = [int(buf[1, i]) for i in range(n_ev)]
            self.assertEqual(len(ev_list), len(set(ev_list)), f"Duplicate evasion moves in {name}")
            self.assertEqual(_filter_legal_oracle(pb, ob, gs, ev_list), oracle, f"evasions mismatch in {name}")

            # 3. generate_evasion_captures_buffer + generate_evasion_quiets_buffer
            cc, et = _evasion_geometry(pb, ob, side)
            n_cap = generate_evasion_captures_buffer(pb, ob, gs, buf, 2, cc, et)
            n_all = generate_evasion_quiets_buffer(pb, ob, gs, buf, 2, n_cap, cc, et)
            caps = [int(buf[2, i]) for i in range(n_cap)]
            quiets = [int(buf[2, i]) for i in range(n_cap, n_all)]
            self.assertTrue(set(caps).isdisjoint(set(quiets)), f"Overlap in {name}")
            self.assertEqual(_filter_legal_oracle(pb, ob, gs, caps + quiets), oracle, f"split mismatch in {name}")

            if name == "double_check":
                self.assertLessEqual(n_ev, 8)
                self.assertLess(n_ev, n_pseudo)


class TestRouteAT3DeferredCastling(unittest.TestCase):
    def test_illegal_castling_rejected_by_legal_search_and_tt_verify(self):
        # 1. Attacked f1 / d1 / g1 / c1 / e1 (White) and attacked f8 / d8 / g8 / c8 (Black)
        cases = [
            ("white_attacked_f1", "4k3/8/8/8/8/5r2/8/R3K2R w KQ - 0 1", "e1g1", "e1c1", True),
            ("white_attacked_d1", "4k3/8/8/8/8/3r4/8/R3K2R w KQ - 0 1", "e1c1", "e1g1", True),
            ("white_attacked_g1", "4k3/8/8/8/8/6r1/8/R3K2R w KQ - 0 1", "e1g1", "e1c1", True),
            ("white_attacked_c1", "4k3/8/8/8/8/2r5/8/R3K2R w KQ - 0 1", "e1c1", "e1g1", True),
            ("white_in_check", "4k3/8/8/8/8/4r3/8/R3K2R w KQ - 0 1", "e1g1", None, False),
            ("white_b1_attacked_allows_ooo", "4k3/8/8/8/8/1r6/8/R3K2R w KQ - 0 1", None, "e1c1", True),
            ("black_attacked_f8", "r3k2r/8/5R2/8/8/8/8/4K3 b kq - 0 1", "e8g8", "e8c8", True),
            ("black_b8_attacked_allows_ooo", "r3k2r/8/1R6/8/8/8/8/4K3 b kq - 0 1", None, "e8c8", True),
        ]
        buf = np.zeros((2, 256), dtype=np.uint16)
        ctx = _make_context(1)

        for name, fen, forbidden_uci, allowed_uci, check_split in cases:
            pb, ob, gs = parse_fen(fen)
            legal_ucis = {move_to_uci(int(m)) for m in generate_legal_moves(pb, ob, gs)}
            if forbidden_uci:
                self.assertNotIn(forbidden_uci, legal_ucis, f"{forbidden_uci} should be illegal in {name}")
                from_sq = (ord(forbidden_uci[0]) - ord('a')) + (int(forbidden_uci[1]) - 1) * 8
                to_sq = (ord(forbidden_uci[2]) - ord('a')) + (int(forbidden_uci[3]) - 1) * 8
                bad_move = np.uint16(encode_move(from_sq, to_sq, 0, SPECIAL_MOVE_FLAG_CASTLING))
                self.assertFalse(is_move_pseudo_legal(pb, ob, gs, bad_move), f"TT verify must reject {forbidden_uci} in {name}")

                # Deferred pseudo-legal emits castling candidates when not checked there,
                # and search must only ever pick a truly legal move.
                reset_search_context(ctx)
                best_m = iterative_deepening_search(
                    pb, ob, gs, 2, {"optimum_time": 0, "maximum_time": 0}, ctx, verbose=False
                )[0]
                self.assertIn(move_to_uci(int(best_m)), legal_ucis, f"Search picked illegal move in {name}")

            if allowed_uci:
                self.assertIn(allowed_uci, legal_ucis, f"{allowed_uci} should be legal in {name}")
                from_sq = (ord(allowed_uci[0]) - ord('a')) + (int(allowed_uci[1]) - 1) * 8
                to_sq = (ord(allowed_uci[2]) - ord('a')) + (int(allowed_uci[3]) - 1) * 8
                ok_move = np.uint16(encode_move(from_sq, to_sq, 0, SPECIAL_MOVE_FLAG_CASTLING))
                self.assertTrue(is_move_pseudo_legal(pb, ob, gs, ok_move), f"TT verify must accept {allowed_uci} in {name}")

            if check_split:
                n_full = generate_pseudo_legal_moves_buffer(pb, ob, gs, buf, 0)
                n_cap = generate_pseudo_legal_captures_buffer(pb, ob, gs, buf, 1)
                n_all = generate_pseudo_legal_quiets_buffer(pb, ob, gs, buf, 1, n_cap)
                full_set = {int(buf[0, i]) for i in range(n_full)}
                split_set = {int(buf[1, i]) for i in range(n_all)}
                self.assertEqual(full_set, split_set, f"full != captures + quiets in {name}")
                self.assertEqual(n_full, n_all, f"count mismatch in {name}")


if __name__ == "__main__":
    unittest.main()
