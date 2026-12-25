"""Comprehensive validation suite for the modernized SCReLU NNUE engine."""

import os
import tempfile
import unittest

import numpy as np

from chess_engine.classical.board_operations import (
    make_move_undo,
    make_null_move_raw,
    unmake_move_undo,
)
from chess_engine.classical.constants import MAX_PLY, VALUE_KNOWN_WIN
from chess_engine.classical.core import generate_legal_moves
from chess_engine.classical.engine_types import (
    RP_NNUE_ACTIVE,
    RP_NNUE_FLAGS,
    bind_network_to_context,
    create_default_search_context,
    reset_search_context,
    set_context_use_nnue,
    undo_entry_dtype,
)
from chess_engine.classical.fen_parser import parse_fen
from chess_engine.classical.move import move_to_uci
from chess_engine.classical.search import iterative_deepening_search
from chess_engine.nnue.evaluation import _evaluate_position_jit, evaluate_position
from chess_engine.nnue.nnue_net import (
    NNUE_FLAG_HORIZONTAL_MIRROR,
    STAGE2_LAYOUT32,
    _call_init_root_sym,
    create_fallback_network,
    create_random_network,
    evaluate_numpy_reference,
    load_nnue_network,
    nnue_forward_raw,
    nnue_init_root_raw,
    nnue_record_move_dirty_raw,
    nnue_record_null_dirty_raw,
    pack_bullet_quantised_bin,
    save_nnue_network,
)

TEST_FENS = [
    "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
    "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR b KQkq - 0 1",
    "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
    "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R b KQkq - 0 1",
    "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",
    "r3k2r/Pppp1ppp/1b3nbN/nP6/BBP1P3/q4N2/Pp1P2PP/R2Q1RK1 w kq - 0 1",
    "rnbq1k1r/pp1Pbppp/2p5/8/2B5/8/PPP1NnPP/RNBQK2R w KQ - 1 8",
    "r4rk1/1pp1qppp/p1np1n2/2b1p1B1/2B1P1b1/P1NP1N2/1PP1QPPP/R4RK1 w - - 0 10",
    "r2q1rk1/ppp2ppp/2n1bn2/2b1p3/2B1P3/2N2N2/PPPP1PPP/R1BQ1RK1 b - - 4 7",
    "6k1/5ppp/8/8/8/8/5PPP/6K1 w - - 0 1",
    "4k3/8/8/8/8/8/4P3/4K3 w - - 0 1",
    "3k4/8/8/8/8/8/4P3/3K4 w - - 0 1",
    "4k3/8/8/8/8/8/4P3/4K3 b - - 0 1",
    "r1bqk2r/pppp1ppp/2n2n2/2b1p3/2B1P3/3P1N2/PPP2PPP/RNBQK2R w KQkq - 0 5",
    "r1bqkbnr/pppp1ppp/2n5/4p3/4P3/5N2/PPPP1PPP/RNBQKB1R w KQkq - 2 3",
    "rn1qkbnr/ppp2ppp/3p4/4p3/2B1P1b1/5N2/PPPP1PPP/RNBQK2R w KQkq - 2 4",
    "2rq1rk1/1b1nbppp/p2ppn2/1p6/3NP3/1BN1B3/PPP1QPPP/2RR2K1 w - - 6 12",
    "r1b2rk1/2q1bppp/p2p1n2/np2p3/3PP3/1BN2N2/PP3PPP/R1BQR1K1 b - - 0 13",
    "8/k7/3p4/p2P1p2/P2P1P2/8/8/K7 w - - 0 1",
    "8/8/4kpp1/3p1b2/p6P/2B5/6P1/6K1 b - - 0 40",
    "rnbqk2r/pppp1ppp/5n2/2b1p3/4P3/2N2N2/PPPP1PPP/R1BQKB1R b KQkq - 3 4",
    "r3r1k1/pp3pbp/1qp3p1/2B5/2BP2b1/Q1n2N2/P4PPP/3R1RK1 w - - 0 17",
    "4rrk1/ppq3pp/2p2n2/3p4/3P4/2NB2Q1/PPP3PP/R4RK1 w - - 2 18",
    "1r3rk1/2p2ppp/p1n5/1p1pP3/3P4/P1P2N2/2Q2PPP/R3R1K1 b - - 0 19",
    "k7/8/8/8/8/8/1Q6/K7 w - - 0 1",
    "7k/8/8/8/8/8/6Q1/7K w - - 0 1",
    "3rk3/8/8/8/8/8/8/3RK3 w - - 0 1",
    "4rk2/8/8/8/8/8/8/4RK2 w - - 0 1",
    "rnbqkb1r/pp1p1ppp/2p2n2/4p3/4P3/2N2N2/PPPP1PPP/R1BQKB1R w KQkq - 0 4",
    "r1bqk2r/pp2bppp/2n1pn2/2pp4/3P4/2PBPN2/PP1N1PPP/R1BQK2R w KQkq - 2 7",
    "r2q1rk1/pp2bppp/2n1bn2/3pp3/8/1P2PN2/PBPPBPPP/RN1Q1RK1 w - - 4 8",
    "3r2k1/1p3ppp/p3p3/3q4/3P4/P3PN2/1P3PPP/2R3K1 b - - 0 22",
]


def _flip_fen_colors(fen: str) -> str:
    """Vertically flip board and swap piece colors & side to move for Negamax symmetry tests."""
    parts = fen.split()
    ranks = parts[0].split("/")
    flipped_ranks = [r.swapcase() for r in reversed(ranks)]
    stm = "b" if parts[1] == "w" else "w"
    return f"{'/'.join(flipped_ranks)} {stm} - - 0 1"


def _eval_with_ctx(p_bbs, o_bbs, g_state, ctx, ply=0, refresh=True):
    pb_p = np.int64(p_bbs.ctypes.data)
    ob_p = np.int64(o_bbs.ctypes.data)
    gs_p = np.int64(g_state.ctypes.data)
    ctx_p = np.int64(ctx.raw_ptrs_addr)
    if refresh:
        nnue_init_root_raw(pb_p, ctx_p)
        return int(nnue_forward_raw(pb_p, ob_p, gs_p, np.int32(0), ctx_p))
    return int(nnue_forward_raw(pb_p, ob_p, gs_p, np.int32(ply), ctx_p))


class TestNNUEValidation(unittest.TestCase):
    def _assert_all_kernels_match(self, net):
        ctx_simd = create_default_search_context(tt_mb=1, net=net, use_simd=True)
        ctx_scalar = create_default_search_context(tt_mb=1, net=net, use_simd=False)
        for fen in TEST_FENS:
            p_bbs, o_bbs, g_state = parse_fen(fen)
            np_cp = evaluate_numpy_reference(p_bbs, int(g_state[0]), net)
            simd_cp = _eval_with_ctx(p_bbs, o_bbs, g_state, ctx_simd, refresh=True)
            scalar_cp = _eval_with_ctx(p_bbs, o_bbs, g_state, ctx_scalar, refresh=True)
            self.assertEqual(np_cp, scalar_cp, f"NumPy vs Scalar mismatch on {fen}")
            self.assertEqual(simd_cp, scalar_cp, f"SIMD vs Scalar mismatch on {fen}")

    def test_stage1_kernel_parity_exact(self):
        net = create_random_network(input_buckets=1, hidden_size=256, output_buckets=8, flags=0, seed=101)
        self._assert_all_kernels_match(net)

    def test_stage2_hm_kernel_parity_exact(self):
        net = create_random_network(
            input_buckets=10,
            hidden_size=512,
            output_buckets=8,
            flags=NNUE_FLAG_HORIZONTAL_MIRROR,
            layout32=STAGE2_LAYOUT32,
            seed=202,
        )
        self._assert_all_kernels_match(net)

    def test_save_load_sha256_and_bullet_packer(self):
        net1 = create_random_network(input_buckets=1, hidden_size=256, output_buckets=8, flags=0, seed=7)
        net2 = create_random_network(
            input_buckets=10,
            hidden_size=512,
            output_buckets=8,
            flags=NNUE_FLAG_HORIZONTAL_MIRROR,
            layout32=STAGE2_LAYOUT32,
            seed=8,
        )
        with tempfile.TemporaryDirectory() as tmp:
            p1 = os.path.join(tmp, "net_s1.nnue")
            save_nnue_network(p1, net1)
            loaded1 = load_nnue_network(p1)
            self.assertEqual(loaded1.sha256, net1.sha256)
            self.assertTrue(np.array_equal(loaded1.l0w, net1.l0w))
            self.assertTrue(np.array_equal(loaded1.l1w, net1.l1w))

            # Tamper detection
            with open(p1, "rb") as f:
                tampered = bytearray(f.read())
            tampered[-1] ^= 0x01
            p_bad = os.path.join(tmp, "bad.nnue")
            with open(p_bad, "wb") as f:
                f.write(tampered)
            with self.assertRaises(ValueError):
                load_nnue_network(p_bad)

            # Raw Bullet quantised.bin packer round-trip (Stage 2)
            raw_bin = os.path.join(tmp, "quantised.bin")
            with open(raw_bin, "wb") as f:
                f.write(np.ascontiguousarray(net2.l0w, dtype="<i2").tobytes())
                f.write(np.ascontiguousarray(net2.l0b, dtype="<i2").tobytes())
                f.write(np.ascontiguousarray(net2.l1w, dtype="<i2").tobytes())
                f.write(np.ascontiguousarray(net2.l1b, dtype="<i2").tobytes())
            p2 = os.path.join(tmp, "net_s2.nnue")
            packed2 = pack_bullet_quantised_bin(
                raw_bin,
                p2,
                input_buckets=10,
                hidden_size=512,
                output_buckets=8,
                flags=NNUE_FLAG_HORIZONTAL_MIRROR,
                layout32=STAGE2_LAYOUT32,
            )
            self.assertEqual(packed2.sha256, net2.sha256)
            self.assertTrue(np.array_equal(load_nnue_network(p2).kb_map64, net2.kb_map64))

    def _run_lazy_sequence(self, net, fen, uci_moves, use_simd=True):
        import numba

        @numba.njit(cache=False)
        def _step_record(pb, ob, gs, mv, undo, ply, ctx_p):
            mpt, cpt = make_move_undo(pb, ob, gs, mv, undo, ply)
            nnue_record_move_dirty_raw(np.int64(gs.ctypes.data), mv, mpt, cpt, ply, ctx_p)

        @numba.njit(cache=False)
        def _null_record(gs, ply, ctx_p):
            make_null_move_raw(np.int64(gs.ctypes.data))
            nnue_record_null_dirty_raw(ply, ctx_p)

        ctx_lazy = create_default_search_context(tt_mb=1, net=net, use_simd=use_simd)
        ctx_ref = create_default_search_context(tt_mb=1, net=net, use_simd=use_simd)
        p_bbs, o_bbs, g_state = parse_fen(fen)
        undo = np.zeros(MAX_PLY + 4, dtype=undo_entry_dtype)
        ctx_p = np.int64(ctx_lazy.raw_ptrs_addr)
        nnue_init_root_raw(np.int64(p_bbs.ctypes.data), ctx_p)

        ply = 0
        for uci in uci_moves:
            if uci == "null":
                s_side, s_ep, s_hm, s_key = g_state[0], g_state[2], g_state[3], g_state[4]
                _null_record(g_state, ply, ctx_p)
                ply += 1
                lazy_cp = _eval_with_ctx(p_bbs, o_bbs, g_state, ctx_lazy, ply=ply, refresh=False)
                ref_cp = _eval_with_ctx(p_bbs, o_bbs, g_state, ctx_ref, refresh=True)
                self.assertEqual(lazy_cp, ref_cp, f"Null move mismatch at ply {ply}")
                g_state[0], g_state[2], g_state[3], g_state[4] = s_side, s_ep, s_hm, s_key
                ply -= 1
                continue

            legal = generate_legal_moves(p_bbs, o_bbs, g_state)
            target = None
            for mv in legal:
                if move_to_uci(mv) == uci:
                    target = mv
                    break
            self.assertIsNotNone(target, f"Move {uci} not legal from {fen}")
            _step_record(p_bbs, o_bbs, g_state, target, undo, ply, ctx_p)
            ply += 1
            # Skip evaluating some plies to explicitly test multi-ply lazy catch-up.
            if ply % 2 == 1:
                continue
            lazy_cp = _eval_with_ctx(p_bbs, o_bbs, g_state, ctx_lazy, ply=ply, refresh=False)
            ref_cp = _eval_with_ctx(p_bbs, o_bbs, g_state, ctx_ref, refresh=True)
            self.assertEqual(lazy_cp, ref_cp, f"Lazy incremental mismatch after {uci} (ply {ply})")
        # Always verify final ply.
        lazy_cp = _eval_with_ctx(p_bbs, o_bbs, g_state, ctx_lazy, ply=ply, refresh=False)
        ref_cp = _eval_with_ctx(p_bbs, o_bbs, g_state, ctx_ref, refresh=True)
        self.assertEqual(lazy_cp, ref_cp, "Final lazy mismatch")

    def test_lazy_incremental_special_moves_stage1_and_stage2(self):
        scenarios = [
            # Castling both sides, captures, null move
            ("r3k2r/pppp1ppp/2n2n2/2b1p3/2B1P3/2N2N2/PPPP1PPP/R1BQK2R w KQkq - 4 4",
             ["e1g1", "e8g8", "null", "c4f7", "f8f7", "d2d3", "d7d6"]),
            # En passant capture + queenside castling + king move crossing d<->e
            ("r3k2r/ppp1pppp/8/3pP3/8/8/PPPP1PPP/R3K2R w KQkq d6 0 1",
             ["e5d6", "e8c8", "e1d1", "c8b8", "d1e1", "d8d6", "e1e2", "b8c8"]),
            # Promotion (queen + knight) and capture-promotion
            ("1n1rk3/P1P5/8/8/8/8/8/4K3 w - - 0 1",
             ["a7b8q", "e8d7", "c7c8n", "d7e8", "e1f1", "e8d7"]),
            # Kiwipete captures, castle, king move
            ("r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
             ["e1g1", "e8g8", "e2a6", "b4c3", "d5e6", "d7e6", "d2c3", "g8h8"]),
        ]
        for net in (
            create_random_network(1, 256, 8, 0, seed=31),
            create_random_network(10, 512, 8, NNUE_FLAG_HORIZONTAL_MIRROR, STAGE2_LAYOUT32, seed=32),
        ):
            for idx, (fen, seq) in enumerate(scenarios):
                self._run_lazy_sequence(net, fen, seq, use_simd=True)
                if idx == 0:
                    self._run_lazy_sequence(net, fen, seq, use_simd=False)

    def test_negamax_color_symmetry(self):
        net = create_random_network(10, 512, 8, NNUE_FLAG_HORIZONTAL_MIRROR, STAGE2_LAYOUT32, seed=99)
        ctx = create_default_search_context(tt_mb=1, net=net, use_simd=True)
        for fen in (
            "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
            "r2q1rk1/ppp2ppp/2n1bn2/2b1p3/2B1P3/2N2N2/PPPP1PPP/R1BQ1RK1 b - - 4 7",
            "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",
        ):
            p1, o1, g1 = parse_fen(fen)
            p2, o2, g2 = parse_fen(_flip_fen_colors(fen))
            s1 = _eval_with_ctx(p1, o1, g1, ctx, refresh=True)
            s2 = _eval_with_ctx(p2, o2, g2, ctx, refresh=True)
            self.assertEqual(s1, s2, f"Color-swap symmetry failed for {fen}")

    def test_endgame_short_circuit_and_rule50_damping(self):
        net = create_fallback_network()
        ctx = create_default_search_context(tt_mb=1, net=net, use_simd=True)
        # KQK must return known-win scale from endgame.py
        p_kqk, o_kqk, g_kqk = parse_fen("7k/8/6K1/8/8/8/8/7Q w - - 0 1")
        sc_kqk, _, _ = _evaluate_position_jit(p_kqk, o_kqk, g_kqk, np.int32(0), ctx)
        self.assertGreaterEqual(abs(int(sc_kqk)), VALUE_KNOWN_WIN)

        # Fallback material network should strictly damp toward 0 with high rule50
        p0, o0, g0 = parse_fen("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1")
        p0[6] &= ~np.uint64(1 << 48)  # remove a7 pawn -> White clearly up a pawn
        o0[1] &= ~np.uint64(1 << 48)
        o0[2] &= ~np.uint64(1 << 48)
        g0[3] = np.uint64(0)
        sc_fresh = int(evaluate_position(p0, o0, g0, ctx=ctx)[0])
        g0[3] = np.uint64(90)
        sc_damp = int(evaluate_position(p0, o0, g0, ctx=ctx)[0])
        self.assertGreater(sc_fresh, 0)
        self.assertGreater(sc_fresh, sc_damp)

    def test_hot_swap_eval_network_and_lazy_smp_search(self):
        net1 = create_fallback_network(hidden_size=256)
        net2 = create_random_network(10, 512, 8, NNUE_FLAG_HORIZONTAL_MIRROR, STAGE2_LAYOUT32, seed=55)
        ctx = create_default_search_context(tt_mb=1, net=net1, use_simd=True)
        p_bbs, o_bbs, g_state = parse_fen("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1")
        bm1, sc1, n1, q1, _, d1 = iterative_deepening_search(
            p_bbs, o_bbs, g_state, 4, {"optimum_time": 0, "maximum_time": 0}, ctx, verbose=False, num_threads=2
        )
        self.assertNotEqual(int(bm1), 0)
        self.assertGreater(int(n1 + q1), 0)
        self.assertGreaterEqual(int(d1), 1)

        # Hot-swap Stage 1 (256) -> Stage 2 (512 hm) in-place with zero JIT recompile.
        bind_network_to_context(ctx, net2, use_simd=True)
        reset_search_context(ctx, reset_shared=True)
        bm2, sc2, n2, q2, _, d2 = iterative_deepening_search(
            p_bbs, o_bbs, g_state, 3, {"optimum_time": 0, "maximum_time": 0}, ctx, verbose=False, num_threads=2
        )
        self.assertNotEqual(int(bm2), 0)
        self.assertGreater(int(n2 + q2), 0)
        self.assertTrue(int(ctx.raw_ptrs[RP_NNUE_FLAGS]) & 1)

    def test_unified_context_hot_switch_hce_and_nnue(self):
        c_ctx = create_default_search_context(tt_mb=1)
        n_ctx = create_default_search_context(tt_mb=1, net=create_fallback_network(), use_simd=True)
        self.assertEqual(int(c_ctx.raw_ptrs[RP_NNUE_ACTIVE]), 0)
        self.assertEqual(int(n_ctx.raw_ptrs[RP_NNUE_ACTIVE]), 1)
        cp, co, cg = parse_fen("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1")

        c_bm, _, cn, cqn, _, _ = iterative_deepening_search(
            cp, co, cg, 3, {"optimum_time": 0, "maximum_time": 0}, c_ctx, verbose=False
        )
        n_bm, _, nn, nqn, _, _ = iterative_deepening_search(
            cp, co, cg, 3, {"optimum_time": 0, "maximum_time": 0}, n_ctx, verbose=False
        )
        self.assertNotEqual(int(c_bm), 0)
        self.assertNotEqual(int(n_bm), 0)
        self.assertGreater(int(cn + cqn), 0)
        self.assertGreater(int(nn + nqn), 0)

        # Hot-toggle NNUE -> HCE -> NNUE on the same SearchContext
        set_context_use_nnue(n_ctx, False)
        self.assertEqual(int(n_ctx.raw_ptrs[RP_NNUE_ACTIVE]), 0)
        reset_search_context(n_ctx)
        h_bm, _, hn, hqn, _, _ = iterative_deepening_search(
            cp, co, cg, 3, {"optimum_time": 0, "maximum_time": 0}, n_ctx, verbose=False
        )
        self.assertNotEqual(int(h_bm), 0)
        self.assertGreater(int(hn + hqn), 0)
        set_context_use_nnue(n_ctx, True)
        self.assertEqual(int(n_ctx.raw_ptrs[RP_NNUE_ACTIVE]), 1)


if __name__ == "__main__":
    unittest.main()
