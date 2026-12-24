"""Read-only hotspot profiler for chess_engine.classical (warm Numba cache).

Measures:
  1. Single-thread search NPS on a diverse 30-FEN suite (opening/middlegame/
     tactical/endgame) at fixed depth (D11, D12) and fixed node budget (200k).
  2. Tight @njit micro-benchmarks over diverse position arrays (and warm/cold
     cache variants) for core hot kernels.
  3. Estimated search time-share (calls/node * ns/call) anchored on observed
     search_nodes, q_nodes, tt_hits, and position move-count census.
  4. Numba cache/signature/table-size audit plus compiled LLVM IR and x86-64
     assembly diagnostics (stack frame, spills, calls, idiv, NRT, pext/popcnt).

Strictly read-only: never modifies chess_engine/.
"""

import argparse
import ast
import json
import os
import re
import sys
import time
from collections import defaultdict

import llvmlite.binding as llvm_binding
import numba
import numpy as np

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

T0_IMPORT = time.perf_counter()
from chess_engine.classical import (  # noqa: E402
    bitboard_utils,
    board_operations,
    endgame,
    engine_types,
    evaluation,
    material,
    move_generator,
    pawns,
    search,
    search_heuristics,
    see,
    transposition_table,
)
from chess_engine.classical.constants import MAX_PLY, NO_MOVE, PAWN_KEY_INDEX  # noqa: E402
from chess_engine.classical.fen_parser import parse_fen  # noqa: E402
from chess_engine.classical.move import get_from_square, get_to_square, get_special_move_flag  # noqa: E402
from chess_engine.classical.transposition_table import (  # noqa: E402
    array_data_ptr,
    clear_transposition_table,
    create_transposition_table,
)
IMPORT_ELAPSED_S = time.perf_counter() - T0_IMPORT


# Diverse 30-FEN benchmark suite across 4 categories.
SUITE_FENS = [
    # --- Opening (8) ---
    ("op_startpos", "opening", "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"),
    ("op_sicilian_najdorf", "opening", "rnbqkb1r/1p2pppp/p2p1n2/8/3NP3/2N5/PPP2PPP/R1BQKB1R w KQkq - 0 6"),
    ("op_ruy_lopez", "opening", "r1bqk2r/2ppbppp/p1n2n2/1p2p3/4P3/1B3N2/PPPP1PPP/RNBQR1K1 w kq - 2 7"),
    ("op_qgd", "opening", "rnbqkb1r/ppp2ppp/4pn2/3p4/2PP4/2N5/PP2PPPP/R1BQKBNR w KQkq - 0 4"),
    ("op_french_winawer", "opening", "rnbqk1nr/pp3ppp/4p3/2pp4/1bPP4/2N5/PP3PPP/R1BQKBNR w KQkq - 1 5"),
    ("op_caro_kann", "opening", "rn1qkbnr/pp2pppp/2p5/3p1b2/3P4/2N2N2/PPP1PPPP/R1BQKB1R w KQkq - 2 5"),
    ("op_kings_indian", "opening", "rnbq1rk1/ppp1ppbp/3p1np1/8/2PPP3/2N2N2/PP3PPP/R1BQKB1R w KQ - 2 6"),
    ("op_english", "opening", "r1bqkb1r/pppp1ppp/2n2n2/4p3/2P5/2N2NP1/PP1PPP1P/R1BQKB1R b KQkq - 2 4"),
    # --- Middlegame (8) ---
    ("mg_kiwipete", "middlegame", "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1"),
    ("mg_pos6", "middlegame", "r4rk1/1pp1qppp/p1np1n2/2b1p1B1/2B1P1b1/P1NP1N2/1PP1QPPP/R4RK1 w - - 0 10"),
    ("mg_iqp", "middlegame", "r2q1rk1/pp2bppp/2n1pn2/8/3P4/2N1BN2/PP3PPP/R2Q1RK1 w - - 0 12"),
    ("mg_sicilian_attack", "middlegame", "r2q1rk1/1b1nbppp/p2ppn2/1p6/3NPP2/1BN5/PPP1Q1PP/R1B2RK1 w - - 2 12"),
    ("mg_carlsbad", "middlegame", "r2q1rk1/pp3ppp/2n1pn2/3p4/3P4/2PB1N2/PP1N1PPP/R2Q1RK1 b - - 2 11"),
    ("mg_closed_kid", "middlegame", "r2q1rk1/1pp2pbp/p1np1np1/3Pp3/2P1P3/2N2N1P/PP3PP1/R1BQKB1R b KQ - 0 10"),
    ("mg_open_rooks", "middlegame", "2r2rk1/pp1qbppp/2n1pn2/3p4/3P4/2NBPN2/PP3PPP/2RR2K1 w - - 4 14"),
    ("mg_opposite_castle", "middlegame", "2kr3r/ppp1qppp/2n1bn2/3pp3/4P3/2NPBN2/PPP1QPPP/2KR3R w - - 2 11"),
    # --- Tactical (8, includes sharp captures, promotions, pins, and checks) ---
    ("tac_pos4", "tactical", "r3k2r/Pppp1ppp/1b3nbN/nP6/BBP1P3/q4N2/Pp1P2PP/R2Q1RK1 w kq - 0 1"),
    ("tac_pos5", "tactical", "rnbq1k1r/pp1Pbppp/2p5/8/2B5/8/PPP1NnPP/RNBQK2R w KQ - 1 8"),
    ("tac_bratko_1", "tactical", "1k1r4/pp1b1R2/3q2pp/4p3/2B5/4Q3/PPP2B2/2K5 b - - 0 1"),
    ("tac_sac_e6", "tactical", "r1bq1rk1/ppp2ppp/2n5/3np3/2B5/5N2/PPPP1PPP/RNBQ1RK1 w - - 0 7"),
    ("tac_check_1", "tactical", "r1b1kb1r/pppp1ppp/2n2n2/4p3/2B1P2q/5N2/PPPP1PPP/RNBQK2R w KQkq - 4 4"),
    ("tac_check_2", "tactical", "r2q1b1r/ppp2kpp/2n1bn2/3pp3/2B1P3/2N2Q2/PPPP1PPP/R1B1K2R b KQ - 3 7"),
    ("tac_check_evasion", "tactical", "r1bqk2r/pppp1Qpp/2n2n2/2b1p3/2B1P3/8/PPPP1PPP/RNB1K1NR b KQkq - 0 4"),
    ("tac_pin_storm", "tactical", "r3r1k1/pp1q1ppp/2pbbn2/8/2BP4/2N1BN2/PP3PPP/R2QR1K1 w - - 4 13"),
    # --- Endgame (6) ---
    ("eg_pos3", "endgame", "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1"),
    ("eg_lucena", "endgame", "1K1k4/1P6/8/8/8/8/r7/2R5 w - - 0 1"),
    ("eg_minor_op", "endgame", "8/5pk1/3p1np1/2pP4/2P1P3/1P4P1/3B1K2/8 w - - 0 35"),
    ("eg_q_endgame", "endgame", "6k1/5p1p/4p1p1/3q4/3P4/4Q3/5PPP/6K1 w - - 0 30"),
    ("eg_double_rook", "endgame", "3r2k1/p4ppp/1p2p3/8/2P5/1P3PP1/P3R1KP/3R4 w - - 0 28"),
    ("eg_kp_race", "endgame", "8/5p2/4pk2/3p3p/3P3P/4PK2/5P2/8 w - - 0 40"),
]

# Dedicated in-check positions for evasion micro-benchmarking.
IN_CHECK_FENS = [
    ("chk_q_f7", "r1bqk2r/pppp1Qpp/2n2n2/2b1p3/2B1P3/8/PPPP1PPP/RNB1K1NR b KQkq - 0 4"),
    ("chk_r_e1", "4k3/8/8/8/8/8/3r4/4K2R w K - 0 1"),
    ("chk_b_b4", "rnbqk1nr/pppp1ppp/8/4p3/1b1PP3/8/PPP2PPP/RNBQKBNR w KQkq - 1 3"),
    ("chk_n_f6", "r1bqkb1r/pppp1ppp/2n2N2/4p3/2B1P3/8/PPPP1PPP/RNBQK1NR b KQkq - 0 4"),
    ("chk_dbl", "r1b1k2r/ppppqppp/8/8/1b2n3/8/PPP2PPP/R1BQK1NR w KQkq - 0 8"),
    ("chk_r_h5", "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1"),
    ("chk_p_g6", "rnbqkbnr/ppppp1p1/6P1/7p/8/8/PPPPPP1P/RNBQKBNR b KQkq - 0 1"),
    ("chk_mid", "r3k2r/p1pp1pb1/bn2pnp1/3PN3/1p2P3/2N2q1p/PPPBBPPP/R3K2R w KQkq - 0 2"),
]


def make_context(tt_mb=64):
    tt = create_transposition_table(tt_mb)
    ctx = engine_types.SearchContext(
        tt,
        np.zeros(MAX_PLY * 2, dtype=np.uint16),
        np.zeros((MAX_PLY, MAX_PLY), dtype=np.uint16),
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
    return tt, ctx


def reset_context(ctx, tt):
    clear_transposition_table(tt)
    ctx.nodes_searched = np.uint64(0)
    ctx.nodes_searched_array.fill(0)
    ctx.stop_flag.fill(False)
    ctx.killer_moves.fill(0)
    ctx.history_table.fill(0)
    ctx.butterfly_history.fill(0)
    ctx.capture_history.fill(0)
    ctx.continuation_history.fill(0)
    ctx.pawn_history.fill(-1238)
    ctx.pawn_dirty.fill(0)
    ctx.pawn_correction_history.fill(0)
    ctx.minor_correction_history.fill(0)
    ctx.non_pawn_correction_history_white.fill(0)
    ctx.non_pawn_correction_history_black.fill(0)
    ctx.continuation_correction_history.fill(0)
    ctx.low_ply_history.fill(0)
    ctx.counter_moves.fill(0)
    ctx.pv_table.fill(0)
    ctx.last_iteration_pv.fill(0)
    ctx.last_iteration_pv_len = np.int32(0)


def reset_context_fast(ctx, tt):
    """Reset context without clearing 64 MB TT when using fixed-node/fresh gen runs."""
    reset_context(ctx, tt)


def pack_positions(fen_items):
    n = len(fen_items)
    pbs = np.zeros((n, 12), dtype=np.uint64)
    obs = np.zeros((n, 3), dtype=np.uint64)
    gss = np.zeros((n, 18), dtype=np.uint64)
    for i, item in enumerate(fen_items):
        fen = item[-1]
        pb, ob, gs = parse_fen(fen)
        pbs[i] = pb
        obs[i] = ob
        gss[i] = gs
    return pbs, obs, gss


@numba.njit(cache=False, boundscheck=False, fastmath=True)
def _expand_sample_positions(pbs_in, obs_in, gss_in, max_per_pos):
    """Expand suite FENs with legal 1-ply children for realistic branchy micro-benchmarks."""
    n_in = pbs_in.shape[0]
    cap = n_in * (1 + max_per_pos)
    pbs_out = np.zeros((cap, 12), dtype=np.uint64)
    obs_out = np.zeros((cap, 3), dtype=np.uint64)
    gss_out = np.zeros((cap, 18), dtype=np.uint64)
    sample_moves = np.zeros((cap, 2), dtype=np.uint16)  # [0]=any legal, [1]=capture/quiet
    moves_buf = np.zeros((2, 256), dtype=np.uint16)
    undo_buf = np.zeros(4, dtype=engine_types.undo_entry_dtype)
    out = 0
    for i in range(n_in):
        pb = pbs_in[i].copy()
        ob = obs_in[i].copy()
        gs = gss_in[i].copy()
        cnt = move_generator.generate_legal_moves_buffer(pb, ob, gs, moves_buf, 0)
        pbs_out[out] = pb
        obs_out[out] = ob
        gss_out[out] = gs
        if cnt > 0:
            sample_moves[out, 0] = moves_buf[0, 0]
            sample_moves[out, 1] = moves_buf[0, cnt // 2]
        out += 1
        take = min(cnt, max_per_pos)
        step = max(1, cnt // max(1, take))
        added = 0
        j = 0
        while j < cnt and added < take:
            mv = moves_buf[0, j]
            board_operations.make_move_undo(pb, ob, gs, mv, undo_buf, 0)
            c2 = move_generator.generate_legal_moves_buffer(pb, ob, gs, moves_buf, 1)
            if c2 > 0:
                pbs_out[out] = pb
                obs_out[out] = ob
                gss_out[out] = gs
                sample_moves[out, 0] = moves_buf[1, 0]
                sample_moves[out, 1] = moves_buf[1, c2 // 2]
                out += 1
                added += 1
            board_operations.unmake_move_undo(pb, ob, gs, mv, undo_buf, 0)
            j += step
    return pbs_out[:out], obs_out[:out], gss_out[:out], sample_moves[:out]


@numba.njit(cache=False, boundscheck=False, fastmath=True)
def _gather_capture_and_quiet_samples(pbs, obs, gss):
    """Build capture moves, quiet moves, and move-count census across positions."""
    n = pbs.shape[0]
    cap_moves = np.zeros(n, dtype=np.uint16)
    cap_pos = np.zeros(n, dtype=np.int64)
    quiet_moves = np.zeros(n, dtype=np.uint16)
    quiet_pos = np.zeros(n, dtype=np.int64)
    moves_buf = np.zeros((1, 256), dtype=np.uint16)
    n_caps_arr = np.zeros(n, dtype=np.int64)
    n_quiets_arr = np.zeros(n, dtype=np.int64)
    n_all_arr = np.zeros(n, dtype=np.int64)
    in_check_arr = np.zeros(n, dtype=np.int64)
    nc = 0
    nq = 0
    for i in range(n):
        pb, ob, gs = pbs[i], obs[i], gss[i]
        ic = move_generator._is_in_check_jit(pb, ob, gs)
        in_check_arr[i] = 1 if ic else 0
        if not ic:
            c_cnt = move_generator.generate_pseudo_legal_captures_buffer(pb, ob, gs, moves_buf, 0)
            n_caps_arr[i] = c_cnt
            if c_cnt > 0 and nc < n:
                cap_moves[nc] = moves_buf[0, 0]
                cap_pos[nc] = i
                nc += 1
            q_end = move_generator.generate_pseudo_legal_quiets_buffer(pb, ob, gs, moves_buf, 0, c_cnt)
            n_quiets_arr[i] = q_end - c_cnt
            n_all_arr[i] = q_end
            if q_end > c_cnt and nq < n:
                quiet_moves[nq] = moves_buf[0, c_cnt + ((q_end - c_cnt) // 2)]
                quiet_pos[nq] = i
                nq += 1
        else:
            ev_cnt = move_generator.generate_evasions_buffer(pb, ob, gs, moves_buf, 0)
            n_all_arr[i] = ev_cnt
    return cap_pos[:nc], cap_moves[:nc], quiet_pos[:nq], quiet_moves[:nq], n_caps_arr, n_quiets_arr, n_all_arr, in_check_arr


# ---------------------------------------------------------------------------
# Tight @njit micro-benchmarks (accumulator returned to prevent DCE)
# ---------------------------------------------------------------------------
@numba.njit(cache=False, boundscheck=False, fastmath=True)
def bench_evaluate_full(pbs, obs, gss, ctx, iters, cold_pawn):
    n = pbs.shape[0]
    ctx_ptr = engine_types.as_ctx_ptr(ctx)
    ptrs = engine_types._ptrs(ctx_ptr)
    pt_p = transposition_table.int_to_ptr(ptrs[engine_types.RP_PAWN_TBL], np.uint64)
    acc = np.int64(0)
    idx = 0
    for _ in range(iters):
        pb, ob, gs = pbs[idx], obs[idx], gss[idx]
        if cold_pawn:
            pk = gs[PAWN_KEY_INDEX]
            pidx = int(pk & np.uint64(0x3FFFF))
            pt_p[pidx * 8] = pk ^ np.uint64(1)
        sc, pw, pb_ = evaluation._evaluate_position_raw(
            array_data_ptr(pb), array_data_ptr(ob), array_data_ptr(gs), False, ctx_ptr
        )
        acc += np.int64(sc) ^ np.int64(pw & np.uint64(0xFF)) ^ np.int64(pb_ & np.uint64(0xFF))
        idx += 1
        if idx == n:
            idx = 0
    return acc


@numba.njit(cache=False, boundscheck=False, fastmath=True)
def bench_evaluate_amt_ks(pbs, obs, gss, ctx, iters):
    n = pbs.shape[0]
    ctx_ptr = engine_types.as_ctx_ptr(ctx)
    ew_ptr = engine_types._ptrs(ctx_ptr)[engine_types.RP_EW]
    wksq = np.zeros(n, dtype=np.int64)
    bksq = np.zeros(n, dtype=np.int64)
    wps = np.zeros(n, dtype=np.uint64)
    bps = np.zeros(n, dtype=np.uint64)
    for i in range(n):
        pb, gs = pbs[i], gss[i]
        wksq[i] = bitboard_utils.get_lsb_index(pb[5]) if pb[5] else 0
        bksq[i] = bitboard_utils.get_lsb_index(pb[11]) if pb[11] else 0
        res = pawns.evaluate_pawn_structure_kings_ptr(
            array_data_ptr(pb), gs[PAWN_KEY_INDEX], np.uint8(gs[1]), wksq[i], bksq[i],
            engine_types._ptrs(ctx_ptr)[engine_types.RP_PAWN_TBL], ew_ptr,
        )
        wps[i], bps[i] = res[8], res[9]
    acc = np.int64(0)
    idx = 0
    for _ in range(iters):
        pb, ob, gs = pbs[idx], obs[idx], gss[idx]
        out = evaluation._evaluate_amt_ks_ptr(
            array_data_ptr(pb), array_data_ptr(ob), wksq[idx], bksq[idx],
            wps[idx], bps[idx], np.uint8(gs[1]),
            np.int32(10), np.int32(10), np.int32(5), np.int32(5), ew_ptr,
        )
        acc += np.int64(out[6] + out[7]) ^ np.int64(out[0] & np.uint64(0xFF))
        idx += 1
        if idx == n:
            idx = 0
    return acc


@numba.njit(cache=False, boundscheck=False, fastmath=True)
def bench_evaluate_amt_only(pbs, obs, gss, ctx, iters):
    n = pbs.shape[0]
    ctx_ptr = engine_types.as_ctx_ptr(ctx)
    ew_ptr = engine_types._ptrs(ctx_ptr)[engine_types.RP_EW]
    wksq = np.zeros(n, dtype=np.int64)
    bksq = np.zeros(n, dtype=np.int64)
    wps = np.zeros(n, dtype=np.uint64)
    bps = np.zeros(n, dtype=np.uint64)
    for i in range(n):
        pb, gs = pbs[i], gss[i]
        wksq[i] = bitboard_utils.get_lsb_index(pb[5]) if pb[5] else 0
        bksq[i] = bitboard_utils.get_lsb_index(pb[11]) if pb[11] else 0
        res = pawns.evaluate_pawn_structure_kings_ptr(
            array_data_ptr(pb), gs[PAWN_KEY_INDEX], np.uint8(gs[1]), wksq[i], bksq[i],
            engine_types._ptrs(ctx_ptr)[engine_types.RP_PAWN_TBL], ew_ptr,
        )
        wps[i], bps[i] = res[8], res[9]
    acc = np.int64(0)
    idx = 0
    for _ in range(iters):
        pb, ob, gs = pbs[idx], obs[idx], gss[idx]
        out = evaluation._evaluate_attacks_mobility_threats_ew_ptr(
            array_data_ptr(pb), array_data_ptr(ob), wksq[idx], bksq[idx],
            wps[idx], bps[idx], np.uint8(gs[1]), ew_ptr,
        )
        acc += np.int64(out[8] + out[9] + out[10] + out[11]) ^ np.int64(out[0] & np.uint64(0xFF))
        idx += 1
        if idx == n:
            idx = 0
    return acc


@numba.njit(cache=False, boundscheck=False, fastmath=True)
def bench_evaluate_passed(pbs, obs, gss, ctx, iters):
    n = pbs.shape[0]
    ctx_ptr = engine_types.as_ctx_ptr(ctx)
    ew_ptr = engine_types._ptrs(ctx_ptr)[engine_types.RP_EW]
    wksq = np.zeros(n, dtype=np.int64)
    bksq = np.zeros(n, dtype=np.int64)
    wp = np.zeros(n, dtype=np.uint64)
    bp = np.zeros(n, dtype=np.uint64)
    wa = np.zeros(n, dtype=np.uint64)
    ba = np.zeros(n, dtype=np.uint64)
    for i in range(n):
        pb, ob, gs = pbs[i], obs[i], gss[i]
        wksq[i] = bitboard_utils.get_lsb_index(pb[5]) if pb[5] else 0
        bksq[i] = bitboard_utils.get_lsb_index(pb[11]) if pb[11] else 0
        # Ensure at least one pawn bit is set if position has passers; else realistic empty check.
        res = pawns.evaluate_pawn_structure_kings_ptr(
            array_data_ptr(pb), gs[PAWN_KEY_INDEX], np.uint8(gs[1]), wksq[i], bksq[i],
            engine_types._ptrs(ctx_ptr)[engine_types.RP_PAWN_TBL], ew_ptr,
        )
        wp[i], bp[i] = res[6], res[7]
        wa[i] = ((pb[0] & pawns.NOT_A_FILE) << np.uint64(7)) | ((pb[0] & pawns.NOT_H_FILE) << np.uint64(9))
        ba[i] = ((pb[6] & pawns.NOT_H_FILE) >> np.uint64(7)) | ((pb[6] & pawns.NOT_A_FILE) >> np.uint64(9))
    acc = np.int64(0)
    idx = 0
    for _ in range(iters):
        pb, ob = pbs[idx], obs[idx]
        mg, eg, cnt = evaluation.evaluate_passed_pawns_ptr(
            array_data_ptr(pb), array_data_ptr(ob), wa[idx], ba[idx],
            wp[idx], bp[idx], wksq[idx], bksq[idx], ew_ptr,
        )
        acc += np.int64(mg + eg + cnt)
        idx += 1
        if idx == n:
            idx = 0
    return acc


@numba.njit(cache=False, boundscheck=False, fastmath=True)
def bench_evaluate_pawns(pbs, gss, ctx, iters, force_miss):
    n = pbs.shape[0]
    ctx_ptr = engine_types.as_ctx_ptr(ctx)
    ptrs = engine_types._ptrs(ctx_ptr)
    pt_ptr = ptrs[engine_types.RP_PAWN_TBL]
    ew_ptr = ptrs[engine_types.RP_EW]
    wksq = np.zeros(n, dtype=np.int64)
    bksq = np.zeros(n, dtype=np.int64)
    for i in range(n):
        pb = pbs[i]
        wksq[i] = bitboard_utils.get_lsb_index(pb[5]) if pb[5] else 0
        bksq[i] = bitboard_utils.get_lsb_index(pb[11]) if pb[11] else 0
        pawns.evaluate_pawn_structure_kings_ptr(
            array_data_ptr(pb), gss[i, PAWN_KEY_INDEX], np.uint8(gss[i, 1]), wksq[i], bksq[i], pt_ptr, ew_ptr
        )
    acc = np.int64(0)
    idx = 0
    for _ in range(iters):
        pb, gs = pbs[idx], gss[idx]
        if force_miss:
            res = pawns._evaluate_pawn_structure_core_ptr(array_data_ptr(pb), np.uint8(gs[1]), ew_ptr)
        else:
            res = pawns.evaluate_pawn_structure_kings_ptr(
                array_data_ptr(pb), gs[PAWN_KEY_INDEX], np.uint8(gs[1]), wksq[idx], bksq[idx], pt_ptr, ew_ptr
            )
        acc += np.int64(res[0] + res[1] + res[2])
        idx += 1
        if idx == n:
            idx = 0
    return acc


@numba.njit(cache=False, boundscheck=False, fastmath=True)
def bench_evaluate_material(pbs, ctx, iters, force_miss):
    n = pbs.shape[0]
    ctx_ptr = engine_types.as_ctx_ptr(ctx)
    ptrs = engine_types._ptrs(ctx_ptr)
    ew_ptr = ptrs[engine_types.RP_EW]
    mt_ptr = ptrs[engine_types.RP_MAT_TBL]
    counts = np.zeros((n, 10), dtype=np.int32)
    for i in range(n):
        pb = pbs[i]
        counts[i, 0] = bitboard_utils.count_bits(pb[0])
        counts[i, 1] = bitboard_utils.count_bits(pb[1])
        counts[i, 2] = bitboard_utils.count_bits(pb[2])
        counts[i, 3] = bitboard_utils.count_bits(pb[3])
        counts[i, 4] = bitboard_utils.count_bits(pb[4])
        counts[i, 5] = bitboard_utils.count_bits(pb[6])
        counts[i, 6] = bitboard_utils.count_bits(pb[7])
        counts[i, 7] = bitboard_utils.count_bits(pb[8])
        counts[i, 8] = bitboard_utils.count_bits(pb[9])
        counts[i, 9] = bitboard_utils.count_bits(pb[10])
        material._probe_material_table_ptr(
            counts[i, 0], counts[i, 1], counts[i, 2], counts[i, 3], counts[i, 4],
            counts[i, 5], counts[i, 6], counts[i, 7], counts[i, 8], counts[i, 9],
            ew_ptr, mt_ptr,
        )
    acc = np.int64(0)
    idx = 0
    for _ in range(iters):
        c = counts[idx]
        if force_miss:
            r = material._fill_material_table_ptr(
                c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7], c[8], c[9],
                ew_ptr, mt_ptr, np.uint64(idx + 1), np.uint64(0), np.int64(idx & 0x1FFF),
            )
        else:
            r = material._probe_material_table_ptr(
                c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7], c[8], c[9], ew_ptr, mt_ptr
            )
        acc += np.int64(r[0] + r[1] + r[3])
        idx += 1
        if idx == n:
            idx = 0
    return acc


@numba.njit(cache=False, boundscheck=False, fastmath=True)
def bench_movegen(pbs, obs, gss, mode, iters):
    # mode: 0=all pseudo, 1=captures, 2=quiets, 3=evasions
    n = pbs.shape[0]
    buf = np.zeros((1, 256), dtype=np.uint16)
    row_ptr = array_data_ptr(buf)
    acc = np.int64(0)
    idx = 0
    for _ in range(iters):
        pb_p, ob_p, gs_p = array_data_ptr(pbs[idx]), array_data_ptr(obs[idx]), array_data_ptr(gss[idx])
        if mode == 0:
            c = move_generator.generate_pseudo_legal_moves_raw(pb_p, ob_p, gs_p, row_ptr)
        elif mode == 1:
            c = move_generator.generate_pseudo_legal_captures_raw(pb_p, ob_p, gs_p, row_ptr)
        elif mode == 2:
            c = move_generator.generate_pseudo_legal_quiets_raw(pb_p, ob_p, gs_p, row_ptr, 0)
        else:
            c = move_generator.generate_evasions_raw(pb_p, ob_p, gs_p, row_ptr)
        acc += c + np.int64(buf[0, 0] if c > 0 else 0)
        idx += 1
        if idx == n:
            idx = 0
    return acc


@numba.njit(cache=False, boundscheck=False, fastmath=True)
def bench_make_unmake(pbs, obs, gss, sample_moves, iters):
    n = pbs.shape[0]
    undo_buf = np.zeros(4, dtype=engine_types.undo_entry_dtype)
    undo_ptr = array_data_ptr(undo_buf)
    acc = np.int64(0)
    idx = 0
    for _ in range(iters):
        pb, ob, gs = pbs[idx], obs[idx], gss[idx]
        mv = sample_moves[idx, 0]
        pb_p, ob_p, gs_p = array_data_ptr(pb), array_data_ptr(ob), array_data_ptr(gs)
        m_pt, c_pt = board_operations.make_move_undo_raw(pb_p, ob_p, gs_p, mv, undo_ptr, 0)
        acc += np.int64(m_pt) + np.int64(c_pt) + np.int64(gs[4] & np.uint64(0xFF))
        board_operations.unmake_move_undo_raw(pb_p, ob_p, gs_p, mv, undo_ptr, 0)
        idx += 1
        if idx == n:
            idx = 0
    return acc


@numba.njit(cache=False, boundscheck=False, fastmath=True)
def bench_see(pbs, obs, gss, cap_pos, cap_moves, iters, use_ge):
    nc = cap_moves.shape[0]
    pinned_w = np.zeros(nc, dtype=np.uint64)
    pinned_b = np.zeros(nc, dtype=np.uint64)
    for k in range(nc):
        i = cap_pos[k]
        pb_p, ob_p = array_data_ptr(pbs[i]), array_data_ptr(obs[i])
        pinned_w[k] = move_generator.get_pinned_pieces_ptr(pb_p, ob_p, 0)
        pinned_b[k] = move_generator.get_pinned_pieces_ptr(pb_p, ob_p, 1)
    acc = np.int64(0)
    idx = 0
    for _ in range(iters):
        i = cap_pos[idx]
        mv = cap_moves[idx]
        pb_p, ob_p = array_data_ptr(pbs[i]), array_data_ptr(obs[i])
        side = np.int64(gss[i, 0])
        fsq, tsq = np.int64(get_from_square(mv)), np.int64(get_to_square(mv))
        if use_ge:
            ok = see._see_ge_core_raw(pb_p, ob_p, side, fsq, tsq, 0, pinned_w[idx], pinned_b[idx], -1, -1, 4)
            acc += 1 if ok else 0
        else:
            val = see._see_core_raw(pb_p, ob_p, side, fsq, tsq, pinned_w[idx], pinned_b[idx], -1, -1, 4)
            acc += np.int64(val)
        idx += 1
        if idx == nc:
            idx = 0
    return acc


@numba.njit(cache=False, boundscheck=False, fastmath=True)
def bench_is_sq_attacked(pbs, obs, gss, iters):
    n = pbs.shape[0]
    ksq = np.zeros(n, dtype=np.int64)
    for i in range(n):
        side = gss[i, 0]
        kbb = pbs[i, 5] if side == 0 else pbs[i, 11]
        ksq[i] = bitboard_utils.get_lsb_index(kbb) if kbb else 0
    acc = np.int64(0)
    idx = 0
    for _ in range(iters):
        pb_p = array_data_ptr(pbs[idx])
        occ = obs[idx, 2]
        opp = np.int64(1 - gss[idx, 0])
        acc += 1 if move_generator.is_square_attacked_with_occ_raw(pb_p, ksq[idx], occ, opp) else 0
        idx += 1
        if idx == n:
            idx = 0
    return acc


@numba.njit(cache=False, boundscheck=False, fastmath=True)
def bench_is_move_pseudo_legal(pbs, obs, gss, sample_moves, iters):
    n = pbs.shape[0]
    acc = np.int64(0)
    idx = 0
    for _ in range(iters):
        ok = move_generator.is_move_pseudo_legal_raw(
            array_data_ptr(pbs[idx]), array_data_ptr(obs[idx]), array_data_ptr(gss[idx]), sample_moves[idx, 0]
        )
        acc += 1 if ok else 0
        idx += 1
        if idx == n:
            idx = 0
    return acc


@numba.njit(cache=False, boundscheck=False, fastmath=True)
def bench_get_pinned(pbs, obs, gss, iters):
    n = pbs.shape[0]
    acc = np.int64(0)
    idx = 0
    for _ in range(iters):
        p = move_generator.get_pinned_pieces_ptr(array_data_ptr(pbs[idx]), array_data_ptr(obs[idx]), np.int64(gss[idx, 0]))
        acc += np.int64(p & np.uint64(0xFF))
        idx += 1
        if idx == n:
            idx = 0
    return acc


@numba.njit(cache=False, boundscheck=False, fastmath=True)
def bench_tt(tt, keys, iters, mode):
    # mode: 0=probe hit (L1/L2 small working set), 1=probe miss, 2=store
    n = keys.shape[0]
    tt_ptr = array_data_ptr(tt)
    tt_len = len(tt)
    if mode == 0 or mode == 2:
        for i in range(n):
            transposition_table.store_tt_raw(
                tt_ptr, tt_len, keys[i], 6, 42, np.int16(30), 1, np.uint16(1234 + i), np.uint8(1), True
            )
    acc = np.int64(0)
    idx = 0
    for _ in range(iters):
        k = keys[idx]
        if mode == 0:
            fl, dp, sc, se, pv, bm = transposition_table.probe_tt_snapshot_raw(tt_ptr, tt_len, k)
            acc += np.int64(fl) + np.int64(sc) + np.int64(bm)
        elif mode == 1:
            fl, dp, sc, se, pv, bm = transposition_table.probe_tt_snapshot_raw(tt_ptr, tt_len, k ^ np.uint64(0x5A5A5A5A5A5A5A5A))
            acc += np.int64(fl) + np.int64(bm)
        else:
            transposition_table.store_tt_raw(
                tt_ptr, tt_len, k, 7, 45, np.int16(32), 1, np.uint16(2000 + idx), np.uint8(1), False
            )
            acc += 1
        idx += 1
        if idx == n:
            idx = 0
    return acc


@numba.njit(cache=False, boundscheck=False, fastmath=True)
def bench_score_quiets(pbs, obs, gss, ctx, iters, ply):
    n = pbs.shape[0]
    ctx_ptr = engine_types.as_ctx_ptr(ctx)
    moves_buf = np.zeros((n, 256), dtype=np.uint16)
    counts = np.zeros(n, dtype=np.int64)
    scores_buf = np.zeros(256, dtype=np.int32)
    scores_ptr = array_data_ptr(scores_buf)
    pkeys = np.zeros(n, dtype=np.uint64)
    pin_w = np.zeros(n, dtype=np.uint64)
    pin_b = np.zeros(n, dtype=np.uint64)
    for i in range(n):
        pb, ob, gs = pbs[i], obs[i], gss[i]
        counts[i] = move_generator.generate_pseudo_legal_quiets_buffer(pb, ob, gs, moves_buf, i, 0)
        pkeys[i] = gs[PAWN_KEY_INDEX] & np.uint64(8191)
        pin_w[i] = move_generator.get_pinned_pieces_ptr(array_data_ptr(pb), array_data_ptr(ob), 0)
        pin_b[i] = move_generator.get_pinned_pieces_ptr(array_data_ptr(pb), array_data_ptr(ob), 1)
    # Seed ss[ply-1] so continuation history pointers are active like in real search.
    ss = engine_types._ctx_ss(engine_types._ptrs(ctx_ptr))
    for p in range(max(1, ply)):
        ss[p]['move'] = np.uint16((12 << 6) | 28)
        ss[p]['piece'] = np.int8(0 if (p & 1) == 0 else 6)
    acc = np.int64(0)
    total_moves = np.int64(0)
    idx = 0
    for _ in range(iters):
        cnt = counts[idx]
        if cnt > 0:
            row_ptr = array_data_ptr(moves_buf) + np.int64(idx) * np.int64(512)
            search_heuristics._score_quiets_raw(
                array_data_ptr(pbs[idx]), array_data_ptr(obs[idx]), array_data_ptr(gss[idx]),
                row_ptr, scores_ptr, 0, cnt, ctx_ptr, np.int64(ply),
                np.uint16(1234), np.uint16(2345), np.uint16(3456), pkeys[idx],
                pin_w[idx], pin_b[idx],
                np.uint64(0), np.uint64(0), np.uint64(0), np.uint64(0), np.uint64(0),
            )
            acc += np.int64(scores_buf[0]) + np.int64(scores_buf[cnt - 1])
            total_moves += cnt
        idx += 1
        if idx == n:
            idx = 0
    return acc, total_moves


@numba.njit(cache=False, boundscheck=False, fastmath=True)
def bench_score_captures(pbs, obs, gss, ctx, iters, qs_mode):
    n = pbs.shape[0]
    ctx_ptr = engine_types.as_ctx_ptr(ctx)
    moves_buf = np.zeros((n, 256), dtype=np.uint16)
    counts = np.zeros(n, dtype=np.int64)
    scores_buf = np.zeros(256, dtype=np.int32)
    scores_ptr = array_data_ptr(scores_buf)
    for i in range(n):
        pb, ob, gs = pbs[i], obs[i], gss[i]
        counts[i] = move_generator.generate_pseudo_legal_captures_buffer(pb, ob, gs, moves_buf, i)
    acc = np.int64(0)
    total_moves = np.int64(0)
    idx = 0
    for _ in range(iters):
        cnt = counts[idx]
        if cnt > 0:
            row_ptr = array_data_ptr(moves_buf) + np.int64(idx) * np.int64(512)
            if qs_mode:
                search_heuristics.score_qs_captures_only_raw(
                    array_data_ptr(pbs[idx]), array_data_ptr(obs[idx]), array_data_ptr(gss[idx]),
                    row_ptr, scores_ptr, cnt, np.uint16(1234), ctx_ptr,
                )
            else:
                search_heuristics.score_captures_lazy_raw(
                    array_data_ptr(pbs[idx]), array_data_ptr(obs[idx]), array_data_ptr(gss[idx]),
                    row_ptr, scores_ptr, 0, cnt, ctx_ptr,
                )
            acc += np.int64(scores_buf[0]) + np.int64(scores_buf[cnt - 1])
            total_moves += cnt
        idx += 1
        if idx == n:
            idx = 0
    return acc, total_moves


@numba.njit(cache=False, boundscheck=False, fastmath=True)
def bench_slider_attacks(obs, iters, rook):
    n = obs.shape[0]
    acc = np.uint64(0)
    idx = 0
    sq = 0
    for _ in range(iters):
        if rook:
            acc ^= move_generator.get_rook_attacks(sq, obs[idx, 2])
        else:
            acc ^= move_generator.get_bishop_attacks(sq, obs[idx, 2])
        sq = (sq + 7) & 63
        idx += 1
        if idx == n:
            idx = 0
    return np.int64(acc & np.uint64(0xFFFF))


@numba.njit(cache=False, boundscheck=False, fastmath=True)
def bench_fast_rep(ctx, gss, iters):
    n = gss.shape[0]
    ctx_ptr = engine_types.as_ctx_ptr(ctx)
    ply_hashes = transposition_table.int_to_ptr(engine_types._ptrs(ctx_ptr)[engine_types.RP_EVAL_SCRATCH], np.uint64)
    for p in range(16):
        ply_hashes[p] = np.uint64(0x1000 + p * 0x11111)
    acc = np.int64(0)
    idx = 0
    for _ in range(iters):
        hit = search._fast_is_repetition_raw(gss[idx, 4], np.int32(12), np.int32(12), ctx_ptr)
        acc += 1 if hit else 0
        idx += 1
        if idx == n:
            idx = 0
    return acc


@numba.njit(cache=False, boundscheck=False, fastmath=True)
def bench_upcoming_rep(obs, gss, ctx, iters):
    n = gss.shape[0]
    ctx_ptr = engine_types.as_ctx_ptr(ctx)
    ss = engine_types._ctx_ss(engine_types._ptrs(ctx_ptr))
    for p in range(12):
        ss[p]['ply_hash'] = np.uint64(0x2000 + p * 0x1234567)
        ss[p]['move'] = np.uint16(100 + p)
    acc = np.int64(0)
    idx = 0
    for _ in range(iters):
        hit = search_heuristics._has_upcoming_repetition_raw(
            array_data_ptr(obs[idx]), gss[idx, 0], gss[idx, 4], np.int32(12), np.int32(10), ctx_ptr
        )
        acc += 1 if hit else 0
        idx += 1
        if idx == n:
            idx = 0
    return acc


@numba.njit(cache=False, boundscheck=False, fastmath=True)
def bench_apply_corr(gss, ctx, iters):
    n = gss.shape[0]
    ctx_ptr = engine_types.as_ctx_ptr(ctx)
    ss = engine_types._ctx_ss(engine_types._ptrs(ctx_ptr))
    for p in range(10):
        ss[p]['move'] = np.uint16((12 << 6) | 28)
        ss[p]['piece'] = np.int8(0 if (p & 1) == 0 else 6)
    acc = np.int64(0)
    idx = 0
    for _ in range(iters):
        acc += np.int64(search._apply_corr_inline_raw(array_data_ptr(gss[idx]), ctx_ptr, np.int32(35), np.int32(8)))
        idx += 1
        if idx == n:
            idx = 0
    return acc


@numba.njit(cache=False, boundscheck=False, fastmath=True)
def bench_opp_check_info(pbs, obs, gss, iters):
    n = pbs.shape[0]
    acc = np.uint64(0)
    idx = 0
    for _ in range(iters):
        side = np.int32(gss[idx, 0])
        out = search._init_opponent_check_info_jit(
            array_data_ptr(pbs[idx]), array_data_ptr(obs[idx]), side, np.int32(1 - side), obs[idx, 2]
        )
        acc ^= out[4] ^ out[5] ^ out[7]
        idx += 1
        if idx == n:
            idx = 0
    return np.int64(acc & np.uint64(0xFFFF))


def run_micro(label, fn, args, iters, repeats=5, per_move=False):
    # Warmup compile + cache
    w = fn(*args)
    times = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        res = fn(*args)
        t1 = time.perf_counter()
        times.append(t1 - t0)
    med_s = float(np.median(times))
    min_s = float(np.min(times))
    ns_per_call = (med_s * 1e9) / iters
    min_ns = (min_s * 1e9) / iters
    extra = {}
    if per_move and isinstance(res, tuple):
        total_moves = int(res[1])
        extra["avg_moves"] = total_moves / max(1, iters)
        extra["ns_per_move"] = (med_s * 1e9) / max(1, total_moves)
        extra["checksum"] = int(res[0])
    else:
        extra["checksum"] = int(res[0] if isinstance(res, tuple) else res)
    return {
        "name": label,
        "iters": iters,
        "median_ns": round(ns_per_call, 2),
        "min_ns": round(min_ns, 2),
        **extra,
    }


def run_search_suite(ctx, tt, depth=None, node_budget=None, runs=1):
    rows = []
    by_cat = defaultdict(lambda: {"time": 0.0, "sn": 0, "qn": 0, "tt": 0, "count": 0})
    time_cfg = {"optimum_time": 0, "maximum_time": 0}
    if node_budget is not None:
        time_cfg["nodes_limit"] = int(node_budget)
    for name, cat, fen in SUITE_FENS:
        pb0, ob0, gs0 = parse_fen(fen)
        best_t = None
        last_rec = None
        for _ in range(runs):
            reset_context(ctx, tt)
            pb, ob, gs = pb0.copy(), ob0.copy(), gs0.copy()
            t0 = time.perf_counter()
            bm, sc, sn, qn, tt_h, last_d = search.iterative_deepening_search(
                pb, ob, gs, depth if depth is not None else 64, time_cfg, ctx, verbose=False
            )
            t1 = time.perf_counter()
            dt = t1 - t0
            tot_n = int(sn) + int(qn)
            nps = tot_n / dt if dt > 0 else 0.0
            if best_t is None or dt < best_t:
                best_t = dt
                last_rec = {
                    "name": name,
                    "cat": cat,
                    "fen": fen,
                    "time_s": round(dt, 5),
                    "search_nodes": int(sn),
                    "q_nodes": int(qn),
                    "total_nodes": tot_n,
                    "tt_hits": int(tt_h),
                    "depth": int(last_d),
                    "score": int(sc),
                    "best_move": int(bm),
                    "nps": round(nps, 0),
                }
        rows.append(last_rec)
        c = by_cat[cat]
        c["time"] += last_rec["time_s"]
        c["sn"] += last_rec["search_nodes"]
        c["qn"] += last_rec["q_nodes"]
        c["tt"] += last_rec["tt_hits"]
        c["count"] += 1
    total_time = sum(r["time_s"] for r in rows)
    total_sn = sum(r["search_nodes"] for r in rows)
    total_qn = sum(r["q_nodes"] for r in rows)
    total_tt = sum(r["tt_hits"] for r in rows)
    total_n = total_sn + total_qn
    return {
        "mode": f"depth_{depth}" if node_budget is None else f"nodes_{node_budget}",
        "total_time_s": round(total_time, 4),
        "total_search_nodes": total_sn,
        "total_q_nodes": total_qn,
        "total_nodes": total_n,
        "total_tt_hits": total_tt,
        "q_node_share": round(total_qn / max(1, total_n), 4),
        "tt_hit_per_snode": round(total_tt / max(1, total_sn), 4),
        "overall_nps": round(total_n / max(1e-9, total_time), 0),
        "median_fen_nps": round(float(np.median([r["nps"] for r in rows])), 0),
        "by_cat": {
            cat: {
                "count": d["count"],
                "time_s": round(d["time"], 4),
                "total_nodes": d["sn"] + d["qn"],
                "q_share": round(d["qn"] / max(1, d["sn"] + d["qn"]), 4),
                "tt_per_snode": round(d["tt"] / max(1, d["sn"]), 4),
                "nps": round((d["sn"] + d["qn"]) / max(1e-9, d["time"]), 0),
            }
            for cat, d in by_cat.items()
        },
        "positions": rows,
    }


def audit_globals_and_cache():
    """Check global ndarray sizes, RO_BLOB usage, dispatcher overloads, and unresolved symbols."""
    modules = {
        "bitboard_utils": bitboard_utils,
        "board_operations": board_operations,
        "endgame": endgame,
        "engine_types": engine_types,
        "evaluation": evaluation,
        "material": material,
        "move_generator": move_generator,
        "pawns": pawns,
        "search": search,
        "search_heuristics": search_heuristics,
        "see": see,
        "transposition_table": transposition_table,
    }
    global_arrays = []
    for mname, mod in modules.items():
        for k, v in vars(mod).items():
            if isinstance(v, np.ndarray) and v.nbytes >= 16384:
                global_arrays.append({
                    "module": mname,
                    "name": k,
                    "shape": list(v.shape),
                    "dtype": str(v.dtype),
                    "nbytes": int(v.nbytes),
                    "c_contig": bool(v.flags["C_CONTIGUOUS"]),
                    "exceeds_1mb": bool(v.nbytes > 1_000_000),
                })
    global_arrays.sort(key=lambda x: -x["nbytes"])

    # Scan AST for cache=False decorators under chess_engine/classical/*.py
    cache_false_locs = []
    classical_dir = os.path.join(REPO_ROOT, "chess_engine", "classical")
    for fname in sorted(os.listdir(classical_dir)):
        if not fname.endswith(".py"):
            continue
        fpath = os.path.join(classical_dir, fname)
        with open(fpath, encoding="utf-8") as f:
            tree = ast.parse(f.read(), filename=fname)
        for node in ast.walk(tree):
            if isinstance(node, ast.FunctionDef):
                for dec in node.decorator_list:
                    if isinstance(dec, ast.Call):
                        for kw in dec.keywords:
                            if kw.arg == "cache" and isinstance(kw.value, ast.Constant) and kw.value.value is False:
                                cache_false_locs.append(f"{fname}:{node.lineno}:{node.name}")

    # Check live dispatcher overload counts and unresolved refs in key functions
    disp_audit = []
    key_disps = [
        ("search._search_raw", search._search_raw),
        ("search._search_preloop_prune_raw", search._search_preloop_prune_raw),
        ("search._search_lmr_research_raw", search._search_lmr_research_raw),
        ("search._search_finalize_node_raw", search._search_finalize_node_raw),
        ("search._quiescence_search_raw", search._quiescence_search_raw),
        ("search._qs_in_check_raw", search._qs_in_check_raw),
        ("search._get_next_move_jit", search._get_next_move_jit),
        ("search._prune_shallow_capture_jit", search._prune_shallow_capture_jit),
        ("search._prune_shallow_quiet_noncheck_jit", search._prune_shallow_quiet_noncheck_jit),
        ("search._compute_lmr_reduction_jit", search._compute_lmr_reduction_jit),
        ("search._try_nmp_raw", search._try_nmp_raw),
        ("search._try_probcut_raw", search._try_probcut_raw),
        ("search._try_singular_ext_raw", search._try_singular_ext_raw),
        ("search._lazy_smp_helper_loop_jit", search._lazy_smp_helper_loop_jit),
        ("evaluation._evaluate_position_raw", evaluation._evaluate_position_raw),
        ("evaluation._evaluate_amt_ks_ptr", evaluation._evaluate_amt_ks_ptr),
        ("evaluation.evaluate_passed_pawns_ptr", evaluation.evaluate_passed_pawns_ptr),
        ("pawns._evaluate_pawn_structure_miss_ptr", pawns._evaluate_pawn_structure_miss_ptr),
        ("material._fill_material_table_ptr", material._fill_material_table_ptr),
        ("move_generator.generate_pseudo_legal_moves_raw", move_generator.generate_pseudo_legal_moves_raw),
        ("move_generator.generate_pseudo_legal_captures_raw", move_generator.generate_pseudo_legal_captures_raw),
        ("move_generator.generate_pseudo_legal_quiets_raw", move_generator.generate_pseudo_legal_quiets_raw),
        ("move_generator.generate_evasions_raw", move_generator.generate_evasions_raw),
        ("move_generator.is_move_pseudo_legal_raw", move_generator.is_move_pseudo_legal_raw),
        ("move_generator.get_pinned_pieces_ptr", move_generator.get_pinned_pieces_ptr),
        ("move_generator.get_rook_attacks", move_generator.get_rook_attacks),
        ("move_generator.get_bishop_attacks", move_generator.get_bishop_attacks),
        ("board_operations.make_move_undo_raw", board_operations.make_move_undo_raw),
        ("board_operations.unmake_move_undo_raw", board_operations.unmake_move_undo_raw),
        ("see._see_core_raw", see._see_core_raw),
        ("see._see_ge_core_raw", see._see_ge_core_raw),
        ("search_heuristics._score_quiets_raw", search_heuristics._score_quiets_raw),
        ("search_heuristics._score_quiet_check_bonus_ptr", search_heuristics._score_quiet_check_bonus_ptr),
        ("transposition_table.store_tt_raw", transposition_table.store_tt_raw),
    ]
    for name, disp in key_disps:
        sigs = list(disp.signatures)
        unresolved = 0
        asm_stats = {}
        if sigs:
            sig = sigs[0]
            cres = disp.overloads[sig]
            try:
                asm_dict = disp.inspect_asm(sig)
                asm = asm_dict if isinstance(asm_dict, str) else ""
            except Exception:
                asm = ""
            try:
                ll_dict = disp.inspect_llvm(sig)
                ll = ll_dict if isinstance(ll_dict, str) else ""
            except Exception:
                ll = ""
            if not asm:
                try:
                    asm = cres.library.get_asm_str() or ""
                except Exception:
                    asm = ""
            if not ll:
                try:
                    ll = cres.library.get_llvm_str() or ""
                except Exception:
                    ll = ""
            # Count unresolved symbols only inside real IR/ASM.
            unresolved = len(re.findall(r"\.numba\.unresolved\$", ll + "\n" + asm))
            asm_lines = [ln for ln in asm.splitlines() if ln.strip() and not ln.strip().startswith((".", "#", ";"))]
            m_sub = re.findall(r"subq\s+\$(\d+),\s+%rsp", asm)
            max_stack = max((int(x) for x in m_sub), default=0)
            asm_stats = {
                "asm_insns": len(asm_lines),
                "max_stack_bytes": max_stack,
                "calls": len(re.findall(r"\bcallq?\b", asm)),
                "idivs": len(re.findall(r"\bidiv[qlbw]?\b", asm)),
                "divs": len(re.findall(r"\bdiv[qlbw]?\b", asm)),
                "pexts": len(re.findall(r"\bpext[ql]?\b", asm)),
                "popcnts": len(re.findall(r"\bpopcnt[ql]?\b", asm)),
                "tzcnts": len(re.findall(r"\b(?:tzcnt|bsf)[ql]?\b", asm)),
                "rsp_mem_ops": len(re.findall(r"\(%rsp\)", asm)),
                "nrt_refs": len(re.findall(r"NRT_MemInfo|NRT_incref|NRT_decref", ll)),
                "llvm_lines": ll.count("\n"),
            }
        disp_audit.append({
            "name": name,
            "n_overloads": len(sigs),
            "unresolved": unresolved,
            "cache_hits": int(disp._cache_hits.get(sigs[0], 0)) if sigs and hasattr(disp, "_cache_hits") else -1,
            "cache_misses": int(disp._cache_misses.get(sigs[0], 0)) if sigs and hasattr(disp, "_cache_misses") else -1,
            **asm_stats,
        })

    # Inspect duplicate _RO_LAYOUT keys in engine_types.py
    seen_ro = defaultdict(int)
    for nm, cap in engine_types._RO_LAYOUT:
        seen_ro[nm] += 1
    dup_ro = {k: v for k, v in seen_ro.items() if v > 1}

    # Check disk .nbc unresolved count directly for search/QS/SMP
    pycache_dir = os.path.join(classical_dir, "__pycache__")
    nb_files = [f for f in os.listdir(pycache_dir) if f.endswith((".nbi", ".nbc"))] if os.path.isdir(pycache_dir) else []
    nb_bytes = sum(os.path.getsize(os.path.join(pycache_dir, f)) for f in nb_files)
    nbc_unresolved = {}
    for f in sorted(nb_files):
        if f.endswith(".nbc") and any(tag in f for tag in ("_search_raw", "_quiescence_search_raw", "_lazy_smp_helper_loop_jit", "_search_preloop_prune_raw")):
            with open(os.path.join(pycache_dir, f), "rb") as fh:
                data = fh.read()
            nbc_unresolved[f] = data.count(b".numba.unresolved$")

    return {
        "cpu_name": bitboard_utils._CPU_NAME,
        "has_fast_bmi2": bool(bitboard_utils.HAS_FAST_BMI2),
        "ro_blob_used": int(engine_types._ro_cur),
        "ro_blob_size": int(engine_types._RO_BLOB_SIZE),
        "ro_layout_dups": dup_ro,
        "pycache_files": len(nb_files),
        "pycache_mib": round(nb_bytes / (1024 * 1024), 2),
        "nbc_unresolved": nbc_unresolved,
        "cache_false_decorators": cache_false_locs,
        "global_arrays_ge_16kb": global_arrays,
        "dispatchers": disp_audit,
    }


def main():
    parser = argparse.ArgumentParser(description="Profile chess_engine.classical hotspots (read-only).")
    parser.add_argument("--depths", type=str, default="11,12", help="Comma-separated search depths.")
    parser.add_argument("--nodes", type=int, default=200000, help="Fixed node budget benchmark.")
    parser.add_argument("--search-runs", type=int, default=1, help="Runs per FEN for search suite.")
    parser.add_argument("--micro-scale", type=float, default=1.0, help="Iteration multiplier for micro-benchmarks.")
    parser.add_argument("--out-json", type=str, default="", help="Optional JSON output path (LF).")
    args = parser.parse_args()

    t_ctx0 = time.perf_counter()
    tt, ctx = make_context(64)
    t_ctx1 = time.perf_counter()
    search.warmup_search_jit(ctx)
    t_warm = time.perf_counter()

    print(f"Import: {IMPORT_ELAPSED_S:.3f}s | Ctx: {t_ctx1 - t_ctx0:.3f}s | Warmup: {t_warm - t_ctx1:.3f}s")
    print(f"CPU: {bitboard_utils._CPU_NAME} | HAS_FAST_BMI2={bitboard_utils.HAS_FAST_BMI2} | Numba={numba.__version__}")

    # 1. Search NPS benchmarks
    search_results = []
    for d_str in args.depths.split(","):
        d_str = d_str.strip()
        if not d_str:
            continue
        d = int(d_str)
        print(f"\nRunning 30-FEN search suite at depth {d}...")
        res = run_search_suite(ctx, tt, depth=d, runs=args.search_runs)
        search_results.append(res)
        print(
            f"  [D{d}] Time={res['total_time_s']:.3f}s | Nodes={res['total_nodes']:,} "
            f"(Q={res['q_node_share']*100:.1f}%) | TT/sn={res['tt_hit_per_snode']:.3f} "
            f"| Overall NPS={int(res['overall_nps']):,} | Median FEN NPS={int(res['median_fen_nps']):,}"
        )
        for cat, cd in res["by_cat"].items():
            print(f"    {cat:<12}: NPS={int(cd['nps']):>8,} | Nodes={cd['total_nodes']:>9,} | Q={cd['q_share']*100:4.1f}% | TT/sn={cd['tt_per_snode']:.3f}")

    if args.nodes > 0:
        print(f"\nRunning 30-FEN search suite at fixed {args.nodes:,} nodes...")
        res_n = run_search_suite(ctx, tt, node_budget=args.nodes, runs=args.search_runs)
        search_results.append(res_n)
        print(
            f"  [N{args.nodes}] Time={res_n['total_time_s']:.3f}s | Nodes={res_n['total_nodes']:,} "
            f"(Q={res_n['q_node_share']*100:.1f}%) | TT/sn={res_n['tt_hit_per_snode']:.3f} "
            f"| Overall NPS={int(res_n['overall_nps']):,} | Median FEN NPS={int(res_n['median_fen_nps']):,}"
        )
        for cat, cd in res_n["by_cat"].items():
            print(f"    {cat:<12}: NPS={int(cd['nps']):>8,} | Nodes={cd['total_nodes']:>9,} | Q={cd['q_share']*100:4.1f}% | TT/sn={cd['tt_per_snode']:.3f}")

    # 2. Build expanded position pool (~250 reachable positions) & in-check pool
    pbs_base, obs_base, gss_base = pack_positions(SUITE_FENS)
    pbs_exp, obs_exp, gss_exp, sm_exp = _expand_sample_positions(pbs_base, obs_base, gss_base, 8)
    cap_pos, cap_moves, q_pos, q_moves, n_caps, n_quiets, n_all, in_chk = _gather_capture_and_quiet_samples(pbs_exp, obs_exp, gss_exp)
    pbs_chk, obs_chk, gss_chk = pack_positions(IN_CHECK_FENS)
    non_chk_mask = in_chk == 0
    avg_caps = float(np.mean(n_caps[non_chk_mask]))
    avg_quiets = float(np.mean(n_quiets[non_chk_mask]))
    avg_all = float(np.mean(n_all))
    print(f"\nExpanded pool: {pbs_exp.shape[0]} positions | avg caps={avg_caps:.2f} | avg quiets={avg_quiets:.2f} | avg all={avg_all:.2f} | cap samples={len(cap_moves)}")

    # Prepare TT keys across expanded pool
    tt_keys = np.ascontiguousarray(gss_exp[:, 4].copy(), dtype=np.uint64)
    sc = args.micro_scale
    reset_context(ctx, tt)
    # Seed histories slightly so quiet scoring sees realistic non-zero lookups
    ctx.history_table[:] = 120
    ctx.butterfly_history[:] = 60
    ctx.continuation_history[:, ::2, ::2, ::2, ::2] = 40
    ctx.pawn_history[:128, :, :] = 30
    ctx.pawn_dirty[:128] = 1

    # 3. Tight @njit micro-benchmarks
    micros = [
        run_micro("evaluate_full (warm pawn)", bench_evaluate_full, (pbs_exp, obs_exp, gss_exp, ctx, int(400_000 * sc), False), int(400_000 * sc)),
        run_micro("evaluate_full (cold pawn)", bench_evaluate_full, (pbs_exp, obs_exp, gss_exp, ctx, int(200_000 * sc), True), int(200_000 * sc)),
        run_micro("evaluate_amt_ks_ptr", bench_evaluate_amt_ks, (pbs_exp, obs_exp, gss_exp, ctx, int(400_000 * sc)), int(400_000 * sc)),
        run_micro("evaluate_attacks_mobility_threats", bench_evaluate_amt_only, (pbs_exp, obs_exp, gss_exp, ctx, int(400_000 * sc)), int(400_000 * sc)),
        run_micro("evaluate_passed_pawns_ptr", bench_evaluate_passed, (pbs_exp, obs_exp, gss_exp, ctx, int(1_000_000 * sc)), int(1_000_000 * sc)),
        run_micro("evaluate_pawns (hit)", bench_evaluate_pawns, (pbs_exp, gss_exp, ctx, int(2_000_000 * sc), False), int(2_000_000 * sc)),
        run_micro("evaluate_pawns (miss/core)", bench_evaluate_pawns, (pbs_exp, gss_exp, ctx, int(400_000 * sc), True), int(400_000 * sc)),
        run_micro("evaluate_material (hit)", bench_evaluate_material, (pbs_exp, ctx, int(2_000_000 * sc), False), int(2_000_000 * sc)),
        run_micro("evaluate_material (miss/fill)", bench_evaluate_material, (pbs_exp, ctx, int(1_000_000 * sc), True), int(1_000_000 * sc)),
        run_micro("gen_pseudo_legal_moves_raw", bench_movegen, (pbs_exp, obs_exp, gss_exp, 0, int(1_000_000 * sc)), int(1_000_000 * sc)),
        run_micro("gen_pseudo_legal_captures_raw", bench_movegen, (pbs_exp, obs_exp, gss_exp, 1, int(1_500_000 * sc)), int(1_500_000 * sc)),
        run_micro("gen_pseudo_legal_quiets_raw", bench_movegen, (pbs_exp, obs_exp, gss_exp, 2, int(1_000_000 * sc)), int(1_000_000 * sc)),
        run_micro("gen_evasions_raw (in-check)", bench_movegen, (pbs_chk, obs_chk, gss_chk, 3, int(1_500_000 * sc)), int(1_500_000 * sc)),
        run_micro("make_move+unmake_move_undo", bench_make_unmake, (pbs_exp, obs_exp, gss_exp, sm_exp, int(2_000_000 * sc)), int(2_000_000 * sc)),
        run_micro("see (_see_core_raw)", bench_see, (pbs_exp, obs_exp, gss_exp, cap_pos, cap_moves, int(1_000_000 * sc), False), int(1_000_000 * sc)),
        run_micro("see_ge (_see_ge_core_raw)", bench_see, (pbs_exp, obs_exp, gss_exp, cap_pos, cap_moves, int(1_500_000 * sc), True), int(1_500_000 * sc)),
        run_micro("is_square_attacked_with_occ", bench_is_sq_attacked, (pbs_exp, obs_exp, gss_exp, int(3_000_000 * sc)), int(3_000_000 * sc)),
        run_micro("is_move_pseudo_legal_raw", bench_is_move_pseudo_legal, (pbs_exp, obs_exp, gss_exp, sm_exp, int(3_000_000 * sc)), int(3_000_000 * sc)),
        run_micro("get_pinned_pieces_ptr", bench_get_pinned, (pbs_exp, obs_exp, gss_exp, int(2_000_000 * sc)), int(2_000_000 * sc)),
        run_micro("probe_tt_snapshot (hit)", bench_tt, (tt, tt_keys, int(4_000_000 * sc), 0), int(4_000_000 * sc)),
        run_micro("probe_tt_snapshot (miss)", bench_tt, (tt, tt_keys, int(4_000_000 * sc), 1), int(4_000_000 * sc)),
        run_micro("store_tt_raw (update)", bench_tt, (tt, tt_keys, int(2_000_000 * sc), 2), int(2_000_000 * sc)),
        run_micro("score_quiets (ply=3, LPH)", bench_score_quiets, (pbs_exp, obs_exp, gss_exp, ctx, int(400_000 * sc), 3), int(400_000 * sc), per_move=True),
        run_micro("score_quiets (ply=8, no LPH)", bench_score_quiets, (pbs_exp, obs_exp, gss_exp, ctx, int(400_000 * sc), 8), int(400_000 * sc), per_move=True),
        run_micro("score_captures_lazy_raw", bench_score_captures, (pbs_exp, obs_exp, gss_exp, ctx, int(1_000_000 * sc), False), int(1_000_000 * sc), per_move=True),
        run_micro("score_qs_captures_only_raw", bench_score_captures, (pbs_exp, obs_exp, gss_exp, ctx, int(1_000_000 * sc), True), int(1_000_000 * sc), per_move=True),
        run_micro("get_rook_attacks (PEXT)", bench_slider_attacks, (obs_exp, int(10_000_000 * sc), True), int(10_000_000 * sc)),
        run_micro("get_bishop_attacks (PEXT)", bench_slider_attacks, (obs_exp, int(10_000_000 * sc), False), int(10_000_000 * sc)),
        run_micro("fast_is_repetition_raw", bench_fast_rep, (ctx, gss_exp, int(5_000_000 * sc)), int(5_000_000 * sc)),
        run_micro("has_upcoming_repetition_raw", bench_upcoming_rep, (obs_exp, gss_exp, ctx, int(2_000_000 * sc)), int(2_000_000 * sc)),
        run_micro("apply_corr_inline_raw", bench_apply_corr, (gss_exp, ctx, int(5_000_000 * sc)), int(5_000_000 * sc)),
        run_micro("init_opponent_check_info", bench_opp_check_info, (pbs_exp, obs_exp, gss_exp, int(2_000_000 * sc)), int(2_000_000 * sc)),
    ]

    print("\n" + "=" * 86)
    print(f"{'Kernel':<38} {'Median ns':>10} {'Min ns':>10} {'Notes':>24}")
    print("-" * 86)
    for m in micros:
        note = ""
        if "ns_per_move" in m:
            note = f"{m['ns_per_move']:.2f} ns/mv ({m['avg_moves']:.1f} mv)"
        print(f"{m['name']:<38} {m['median_ns']:>10.2f} {m['min_ns']:>10.2f} {note:>24}")
    print("=" * 86)

    # 4. Also benchmark 1-position L1-resident evaluate/movegen/TT for reference vs diverse pool
    m_map = {m["name"]: m["median_ns"] for m in micros}
    ref_search = search_results[-1]  # fixed 200k nodes if present, else last depth
    ns_per_node = 1e9 / ref_search["overall_nps"]
    print(f"\nEffective total budget per node ({ref_search['mode']}): {ns_per_node:.1f} ns/node ({int(ref_search['overall_nps']):,} NPS)")

    # Analytical time-share model (explicit assumptions documented in report)
    # Note: pawn cache hit rate in real search is typically ~90-95%; TT probe ~1.0/node;
    # TT static-eval hit saves eval on ~30-45% of non-check nodes; q_share measured directly.
    q_share = ref_search["q_node_share"]
    s_share = 1.0 - q_share
    # Estimate evaluate calls/node:
    # - In search nodes: TT cutoff ~15-25% skips eval; TT static eval hit skips ~25-35%; in-check ~5-8% skips eval
    # - In QS nodes: TT cutoff ~15-25% skips eval; TT static eval hit skips ~20-30%; in-check skips stand-pat
    eval_calls_per_node = 0.55
    pawns_miss_rate = 0.08
    eval_ns_eff = m_map["evaluate_full (warm pawn)"] * (1.0 - pawns_miss_rate) + m_map["evaluate_full (cold pawn)"] * pawns_miss_rate
    share_est = [
        ("evaluate (warm+cold pawn mix)", eval_calls_per_node, eval_ns_eff),
        ("make_move + unmake_move", 0.95, m_map["make_move+unmake_move_undo"]),
        ("gen_captures (main + QS)", s_share * 0.65 + q_share * 0.55, m_map["gen_pseudo_legal_captures_raw"]),
        ("gen_quiets (main nodes)", s_share * 0.45, m_map["gen_pseudo_legal_quiets_raw"]),
        ("gen_evasions (in-check ~5%)", 0.05, m_map["gen_evasions_raw (in-check)"]),
        ("score_quiets (ply>=5 mix)", s_share * 0.42, m_map["score_quiets (ply=8, no LPH)"]),
        ("score_captures (main + QS)", s_share * 0.50 + q_share * 0.40, m_map["score_qs_captures_only_raw"]),
        ("see_ge (cap ordering + pruning + QS)", 1.60, m_map["see_ge (_see_ge_core_raw)"]),
        ("probe_tt_snapshot (L3/RAM ~3x warm)", 1.00, m_map["probe_tt_snapshot (hit)"]),
        ("store_tt_raw (leaf/node store)", 0.70, m_map["store_tt_raw (update)"]),
        ("is_square_attacked (check + legal)", 1.40, m_map["is_square_attacked_with_occ"]),
        ("get_pinned_pieces (main + QS)", 0.80, m_map["get_pinned_pieces_ptr"]),
        ("is_move_pseudo_legal (TT move)", 0.75 * s_share, m_map["is_move_pseudo_legal_raw"]),
        ("has_upcoming_repetition (Cuckoo)", 0.35, m_map["has_upcoming_repetition_raw"]),
        ("fast_is_repetition + apply_corr", 0.95, m_map["fast_is_repetition_raw"] + 0.55 * m_map["apply_corr_inline_raw"]),
        ("init_opponent_check_info", s_share * 0.45, m_map["init_opponent_check_info"]),
    ]
    print(f"\n{'Component (est. model)':<38} {'calls/n':>8} {'ns/call':>8} {'ns/node':>9} {'% total':>8}")
    print("-" * 76)
    sum_ns = 0.0
    share_rows = []
    for label, cpn, npc in share_est:
        ns_n = cpn * npc
        sum_ns += ns_n
        pct = 100.0 * ns_n / ns_per_node
        share_rows.append({"component": label, "calls_per_node": round(cpn, 3), "ns_per_call": round(npc, 2), "ns_per_node": round(ns_n, 1), "pct_of_total": round(pct, 1)})
        print(f"{label:<38} {cpn:>8.2f} {npc:>8.1f} {ns_n:>9.1f} {pct:>7.1f}%")
    print("-" * 76)
    print(f"{'SUM (excl. TT DRAM miss / control)':<38} {'':>8} {'':>8} {sum_ns:>9.1f} {100.0*sum_ns/ns_per_node:>7.1f}%")
    print(f"{'Unexplained (DRAM TT miss, frame, etc)':<38} {'':>8} {'':>8} {ns_per_node - sum_ns:>9.1f} {100.0*(ns_per_node - sum_ns)/ns_per_node:>7.1f}%")

    # 5. Audit globals, cache, overloads, IR/ASM
    audit = audit_globals_and_cache()
    print(f"\nAudit: RO_BLOB={audit['ro_blob_used']:,}/{audit['ro_blob_size']:,} B | dups={audit['ro_layout_dups']} | pycache={audit['pycache_files']} files ({audit['pycache_mib']} MiB)")
    print(f"cache=False decorators: {audit['cache_false_decorators']}")
    print(f"On-disk .nbc unresolved: {audit['nbc_unresolved']}")
    print("Top global ndarrays (>=16KB):")
    for ga in audit["global_arrays_ge_16kb"][:12]:
        print(f"  {ga['module']}.{ga['name']}: {ga['nbytes']:,} B {ga['shape']} {ga['dtype']} c={ga['c_contig']} >1MB={ga['exceeds_1mb']}")
    print("\nDispatcher ASM/LLVM summary:")
    print(f"{'Dispatcher':<46} {'ov':>2} {'unr':>3} {'insns':>6} {'stkB':>5} {'call':>4} {'idiv':>4} {'pext':>4} {'popc':>4} {'nrt':>3} {'rsp':>4}")
    for d in audit["dispatchers"]:
        print(
            f"{d['name']:<46} {d['n_overloads']:>2} {d['unresolved']:>3} "
            f"{d.get('asm_insns', -1):>6} {d.get('max_stack_bytes', -1):>5} "
            f"{d.get('calls', -1):>4} {d.get('idivs', -1):>4} {d.get('pexts', -1):>4} "
            f"{d.get('popcnts', -1):>4} {d.get('nrt_refs', -1):>3} {d.get('rsp_mem_ops', -1):>4}"
        )

    payload = {
        "import_s": round(IMPORT_ELAPSED_S, 4),
        "ctx_s": round(t_ctx1 - t_ctx0, 4),
        "warmup_s": round(t_warm - t_ctx1, 4),
        "numba_version": numba.__version__,
        "numpy_version": np.__version__,
        "expanded_pool_size": int(pbs_exp.shape[0]),
        "avg_caps": round(avg_caps, 2),
        "avg_quiets": round(avg_quiets, 2),
        "avg_all_moves": round(avg_all, 2),
        "search_results": search_results,
        "micro_benchmarks": micros,
        "time_share_estimate": share_rows,
        "audit": audit,
    }
    if args.out_json:
        os.makedirs(os.path.dirname(os.path.abspath(args.out_json)), exist_ok=True)
        with open(args.out_json, "w", encoding="utf-8", newline="\n") as f:
            json.dump(payload, f, indent=2)
            f.write("\n")
        print(f"\nSaved JSON profile to {args.out_json}")


if __name__ == "__main__":
    main()
