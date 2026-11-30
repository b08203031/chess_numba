"""Module 4: Forgotten Solutions detector and RootMoveTrace pruning auditor."""
from __future__ import annotations

import concurrent.futures
import threading
from dataclasses import dataclass
from typing import Iterable, Optional

import chess
import numpy as np

from chess_engine.classical.board_operations import make_move, unmake_move
from chess_engine.classical.constants import (
    BB_SQUARES,
    DIAG_FP_SKIP,
    DIAG_HIST_PRUNE,
    DIAG_LMP_SKIP,
    DIAG_LMR_TRY,
    DIAG_NMP_CUT,
    DIAG_PROBCUT,
    DIAG_RAZOR_CUT,
    DIAG_RFP_CUT,
    DIAG_SEE_CAP_SKIP,
    DIAG_SEE_QUIET_SKIP,
    INFINITY,
    NO_MOVE,
    PAWN,
)
from chess_engine.classical.core import generate_legal_moves
from chess_engine.classical.engine_types import reset_search_context
from chess_engine.classical.fen_parser import parse_fen
from chess_engine.classical.move import (
    SPECIAL_MOVE_FLAG_CASTLING,
    SPECIAL_MOVE_FLAG_EN_PASSANT,
    SPECIAL_MOVE_FLAG_PROMOTION,
    get_from_square,
    get_promotion_piece,
    get_special_move_flag,
    get_to_square,
    move_to_uci,
)
from chess_engine.classical.move_generator import get_pinned_pieces
from chess_engine.classical.search import (
    _b_false,
    _b_true,
    _i32,
    _is_in_check_jit,
    _search,
    _u16,
    collect_hist_diag_dict,
    get_next_move,
    iterative_deepening_search,
)
from chess_engine.classical.search_heuristics import compute_lmr_reduction_1024
from chess_engine.classical.see import _see_ge_jit
from chess_engine.classical.transposition_table import clear_transposition_table, probe_tt_best_move
from diagnostics.epd_loader import EpdPosition
from diagnostics.eval_breakdown import evaluate_breakdown
from diagnostics.policy_extractor import extract_engine_policy, make_diag_context


@dataclass(frozen=True)
class ForgottenSolutionTrace:
    """Audit record when a shallower-found best move drops at deeper depth."""

    epd_id: str
    fen: str
    category: str
    solution_uci: str
    best_shallow_depth: int
    d_max: int
    d_max_best_uci: str
    score_at_shallow: float
    score_at_d_max: float
    winner_score_at_d_max: float
    move_category: str
    move_picker_rank: int
    lmr_reduction_1024: int
    pruned_reasons: tuple[str, ...]
    restored_by_toggles: tuple[str, ...]
    child_diag: dict[str, int]
    determinism_ok: bool = True
    neutral_restored: bool = False


def classify_move_category(fen: str, uci: str) -> str:
    """Classify candidate move into Sacrifice / Check / Capture / PassedPawnPush / Quiet."""
    pb, ob, gs = parse_fen(fen)
    board = chess.Board(fen)
    cm = chess.Move.from_uci(uci)
    stm = int(gs[0])
    opp_occ = int(ob[1] if stm == 0 else ob[0])

    # Find matching engine move
    eng_mv = None
    for m in generate_legal_moves(pb, ob, gs):
        if move_to_uci(int(m)) == uci:
            eng_mv = int(m)
            break
    if eng_mv is None:
        return "Quiet"

    from_sq = int(get_from_square(eng_mv))
    to_sq = int(get_to_square(eng_mv))
    sp_flag = int(get_special_move_flag(eng_mv))
    is_cap = bool(((opp_occ >> to_sq) & 1) or (sp_flag == int(SPECIAL_MOVE_FLAG_EN_PASSANT)))

    # Sacrifice check: negative SEE (< -50 cp) or net material drop on the board
    pw = get_pinned_pieces(pb, ob, 0)
    pb_pin = get_pinned_pieces(pb, ob, 1)
    piece_obj = board.piece_at(cm.from_square)
    is_sac = False
    if piece_obj is not None and sp_flag != int(SPECIAL_MOVE_FLAG_CASTLING):
        att_t = piece_obj.piece_type - 1 + (0 if stm == 0 else 6)
        cap_obj = board.piece_at(cm.to_square)
        vic_t = (cap_obj.piece_type - 1 + (6 if stm == 0 else 0)) if cap_obj else (-2 if sp_flag == int(SPECIAL_MOVE_FLAG_EN_PASSANT) else -1)
        promo_p = int(get_promotion_piece(eng_mv)) + 1 if sp_flag == int(SPECIAL_MOVE_FLAG_PROMOTION) else 0
        if not bool(_see_ge_jit(pb, ob, stm, from_sq, to_sq, -50, pw, pb_pin, att_t, vic_t, promo_p)):
            is_sac = True

    if is_sac:
        return "Sacrifice"
    if board.gives_check(cm):
        return "Check"
    if is_cap:
        return "Capture"

    # Passed pawn push: pawn moving whose new/old rank has no enemy blockers ahead
    if piece_obj is not None and piece_obj.piece_type == chess.PAWN:
        f = chess.square_file(cm.to_square)
        r = chess.square_rank(cm.to_square)
        enemy = chess.BLACK if board.turn == chess.WHITE else chess.WHITE
        ranks_ahead = range(r + 1, 8) if board.turn == chess.WHITE else range(0, r)
        blocked = any(
            board.piece_at(chess.square(af, ar)) == chess.Piece(chess.PAWN, enemy)
            for af in range(max(0, f - 1), min(7, f + 1) + 1)
            for ar in ranks_ahead
        )
        if not blocked:
            return "PassedPawnPush"
        # Also detect pure material drop from static eval delta fallback
        bd_before = evaluate_breakdown(pb, ob, gs, perspective=stm)
        unm = make_move(pb, ob, gs, np.uint16(eng_mv))
        bd_after = evaluate_breakdown(pb, ob, gs, perspective=stm)
        unmake_move(pb, ob, gs, np.uint16(eng_mv), unm)
        if bd_after["material"] - bd_before["material"] < -80.0:
            return "Sacrifice"

    return "Quiet"


def _root_move_picker_rank(pb, ob, gs, ctx, target_uci: str) -> int:
    """Query `get_next_move` in isolation to measure initial root ordering rank (1-based)."""
    ctx_r = ctx
    stm = int(gs[0])
    tt_flag, tt_move_raw = probe_tt_best_move(ctx_r.transposition_table, gs[4])
    tt_move = int(tt_move_raw) if int(tt_flag) != 0 else int(NO_MOVE)
    if tt_move == int(NO_MOVE) and int(ctx_r.last_iteration_pv_len) > 0:
        tt_move = int(ctx_r.last_iteration_pv[0])

    pinned_w = get_pinned_pieces(pb, ob, 0)
    pinned_b = get_pinned_pieces(pb, ob, 1)
    in_check = bool(_is_in_check_jit(pb, ob, gs))
    our_king_bb = pb[5] if stm == 0 else pb[11]
    our_king_sq = int(our_king_bb).bit_length() - 1 if our_king_bb else 0
    opp_side = 1 - stm
    pinned_us = pinned_w if stm == 0 else pinned_b
    pawn_key_idx = int(gs[5]) & 8191
    killer_1 = int(ctx_r.killer_moves[0])
    killer_2 = int(ctx_r.killer_moves[1])

    ctx_r.mp_stage[0] = 0
    ctx_r.mp_current_idx[0] = 0
    ctx_r.mp_captures_end[0] = 0
    ctx_r.mp_quiets_end[0] = 0
    ctx_r.mp_bad_captures_count[0] = 0
    ctx_r.mp_bad_captures_idx[0] = 0

    rank = 0
    for _ in range(256):
        mv = int(
            get_next_move(
                pb, ob, gs, ctx_r, np.int32(0), np.uint16(tt_move), np.uint16(NO_MOVE),
                np.uint16(killer_1), np.uint16(killer_2), np.uint16(NO_MOVE),
                pinned_w, pinned_b, np.int32(pawn_key_idx),
                in_check, np.int8(our_king_sq), np.uint64(our_king_bb),
                np.int8(opp_side), np.uint64(pinned_us), np.int32(0), np.uint64(0),
            )
        )
        if mv == int(NO_MOVE):
            break
        rank += 1
        if move_to_uci(mv) == target_uci:
            return rank
    return -1


def _trace_forgotten_move(
    pos: EpdPosition,
    solution_uci: str,
    shallow_d: int,
    d_max: int,
    d_max_best_uci: str,
    score_shallow: float,
    score_d_max: float,
    winner_score_d_max: float,
    ctx,
    tt,
) -> ForgottenSolutionTrace:
    pb, ob, gs = parse_fen(pos.fen)
    clear_transposition_table(tt)
    reset_search_context(ctx)

    if d_max >= 2:
        iterative_deepening_search(
            pb.copy(), ob.copy(), gs.copy(), d_max - 1,
            {"optimum_time": 0, "maximum_time": 0},
            ctx, verbose=False, num_threads=1,
            game_history_list=[int(gs[4])],
        )

    rank = _root_move_picker_rank(pb, ob, gs, ctx, solution_uci)
    lmr_red = int(compute_lmr_reduction_1024(d_max, max(1, rank), False)) if rank > 1 else 0

    # Child pruning telemetry under `solution_uci` at D_max
    eng_mv = next(int(m) for m in generate_legal_moves(pb, ob, gs) if move_to_uci(int(m)) == solution_uci)
    ctx_diag = make_diag_context(engine="classical", tt_mb=8)[1]
    ctx_diag.diag_enabled = True
    ctx_diag.diag_stats[:] = 0
    if d_max >= 2:
        iterative_deepening_search(
            pb.copy(), ob.copy(), gs.copy(), d_max - 1,
            {"optimum_time": 0, "maximum_time": 0},
            ctx_diag, verbose=False, num_threads=1,
            game_history_list=[int(gs[4])],
        )
    # Clear TT after warmup so child subtree is actually searched with diag_enabled
    clear_transposition_table(ctx_diag.transposition_table)
    ctx_diag.diag_stats[:] = 0

    pb2, ob2, gs2 = parse_fen(pos.fen)
    root_side = int(gs2[0])
    opp_occ_before = int(ob2[1] if root_side == 0 else ob2[0])
    to_sq_mv = int(get_to_square(eng_mv))
    sp_flag_mv = int(get_special_move_flag(eng_mv))
    mv_is_cap = bool(((opp_occ_before >> to_sq_mv) & 1) or (sp_flag_mv == int(SPECIAL_MOVE_FLAG_EN_PASSANT)))

    unm = make_move(pb2, ob2, gs2, np.uint16(eng_mv))
    ctx_diag.ply_path_stack[0] = gs[4]
    ctx_diag.game_history[0] = gs[4]
    ctx_diag.game_history_count = np.int32(1)
    ctx_diag.stop_flag[0] = False
    ctx_diag.end_time = 0.0
    ctx_diag.nodes_searched = np.uint64(0)
    ctx_diag.move_stack[0] = np.uint16(eng_mv)
    ctx_diag.piece_stack[0] = np.int8(unm[0] + (6 if int(gs[0]) == 1 else 0))
    ctx_diag.move_is_capture_stack[0] = mv_is_cap
    ctx_diag.move_count_stack[0] = np.int32(1)
    _search(
        pb2, ob2, gs2, _i32(max(0, d_max - 1)), _i32(-INFINITY), _i32(INFINITY),
        ctx_diag, _i32(1), _u16(NO_MOVE), _b_true(), _b_false(),
    )
    unmake_move(pb2, ob2, gs2, np.uint16(eng_mv), unm)

    reason_map = (
        ("LMR", int(ctx_diag.diag_stats[DIAG_LMR_TRY])),
        ("NMP", int(ctx_diag.diag_stats[DIAG_NMP_CUT])),
        ("RFP", int(ctx_diag.diag_stats[DIAG_RFP_CUT])),
        ("Razoring", int(ctx_diag.diag_stats[DIAG_RAZOR_CUT])),
        ("FP", int(ctx_diag.diag_stats[DIAG_FP_SKIP])),
        ("LMP", int(ctx_diag.diag_stats[DIAG_LMP_SKIP])),
        ("HistPrune", int(ctx_diag.diag_stats[DIAG_HIST_PRUNE])),
        ("SEEQuiet", int(ctx_diag.diag_stats[DIAG_SEE_QUIET_SKIP])),
        ("SEECap", int(ctx_diag.diag_stats[DIAG_SEE_CAP_SKIP])),
        ("ProbCut", int(ctx_diag.diag_stats[DIAG_PROBCUT])),
    )
    pruned_reasons = tuple(f"{name}:{cnt}" for name, cnt in reason_map if cnt > 0)
    child_diag: dict[str, int] = {}
    raw_hist_diag = collect_hist_diag_dict(ctx_diag)
    for k, v in raw_hist_diag.items():
        if isinstance(v, (int, np.integer)) and int(v) > 0:
            child_diag[k] = int(v)
        elif isinstance(v, dict):
            for sk, sv in v.items():
                if isinstance(sv, (int, np.integer)) and int(sv) > 0:
                    child_diag[f"{k}.{sk}"] = int(sv)
    for name, cnt in reason_map:
        if cnt > 0:
            child_diag[f"TRACE_{name}"] = cnt

    # Toggle pruning mechanisms one-by-one to identify which restores solution to Rank 1
    toggle_fields = (
        ("no_lmr", "enable_lmr"),
        ("no_nmp", "enable_nmp"),
        ("no_rfp", "enable_rfp"),
        ("no_razoring", "enable_razoring"),
        ("no_fp", "enable_fp"),
        ("no_lmp", "enable_lmp"),
        ("no_see", "enable_see_pruning"),
    )
    restored: list[str] = []
    tt_t, ctx_t = make_diag_context(engine="classical", tt_mb=8)
    for label, attr in toggle_fields:
        setattr(ctx_t, attr, False)
        pol_t = extract_engine_policy(
            pb, ob, gs, depth=d_max, multipv=3, temperature=50.0,
            ctx=ctx_t, tt=tt_t, engine="classical",
        )
        setattr(ctx_t, attr, True)
        if pol_t.ranked_moves and pol_t.ranked_moves[0][1] == solution_uci:
            restored.append(label)

    # Controls: determinism check on fresh 8 MB ctx + neutral 16 MB TT perturbation check
    tt_det, ctx_det = make_diag_context(engine="classical", tt_mb=8)
    pol_det = extract_engine_policy(
        pb, ob, gs, depth=d_max, multipv=3, temperature=50.0,
        ctx=ctx_det, tt=tt_det, engine="classical",
    )
    determinism_ok = bool(pol_det.ranked_moves and pol_det.ranked_moves[0][1] == d_max_best_uci)

    tt_n, ctx_n = make_diag_context(engine="classical", tt_mb=16)
    pol_n = extract_engine_policy(
        pb, ob, gs, depth=d_max, multipv=3, temperature=50.0,
        ctx=ctx_n, tt=tt_n, engine="classical",
    )
    neutral_restored = bool(pol_n.ranked_moves and pol_n.ranked_moves[0][1] == solution_uci)

    return ForgottenSolutionTrace(
        epd_id=pos.epd_id,
        fen=pos.fen,
        category=pos.category,
        solution_uci=solution_uci,
        best_shallow_depth=shallow_d,
        d_max=d_max,
        d_max_best_uci=d_max_best_uci,
        score_at_shallow=score_shallow,
        score_at_d_max=score_d_max,
        winner_score_at_d_max=winner_score_d_max,
        move_category=classify_move_category(pos.fen, solution_uci),
        move_picker_rank=rank,
        lmr_reduction_1024=lmr_red,
        pruned_reasons=pruned_reasons,
        restored_by_toggles=tuple(restored),
        child_diag=child_diag,
        determinism_ok=determinism_ok,
        neutral_restored=neutral_restored,
    )


def detect_forgotten_solutions(
    positions: Iterable[EpdPosition],
    depths: tuple[int, ...] = (1, 2, 4, 6, 8),
    near_best_cp: float = 15.0,
    engine: str = "classical",
    ctx=None,
    tt=None,
    workers: int = 1,
    min_shallow_depth: int = 2,
) -> tuple[list[ForgottenSolutionTrace], dict[str, int]]:
    """
    Scan EPD positions with known `best_moves_uci` across `depths` and flag any puzzle
    where the ground-truth move held Rank 1 (or within `near_best_cp`) at `d < d_max`
    but dropped out of Rank 1 at `d_max`.
    """
    if len(depths) < 2:
        raise ValueError("Need at least 2 depths to detect forgotten solutions")
    d_max = depths[-1]

    if ctx is None:
        tt, ctx = make_diag_context(engine=engine, tt_mb=8)
    elif tt is None:
        tt = ctx.transposition_table

    bm_positions = [p for p in positions if p.best_moves_uci]
    traces: list[ForgottenSolutionTrace] = []
    summary = {"total_with_bm": len(bm_positions), "solved_at_d_max": 0, "never_solved": 0, "forgotten": 0}
    if not bm_positions:
        return traces, summary

    def _scan_one(pos: EpdPosition, w_ctx, w_tt) -> tuple[str, Optional[ForgottenSolutionTrace]]:
        pb, ob, gs = parse_fen(pos.fen)
        bm_set = set(pos.best_moves_uci)

        shallow_hit: Optional[tuple[int, str, float]] = None
        final_pol = None
        for d in depths:
            pol = extract_engine_policy(
                pb, ob, gs, depth=d, multipv=0, temperature=50.0,
                ctx=w_ctx, tt=w_tt, engine=engine,
            )
            if not pol.ranked_moves:
                break
            best_sc = pol.ranked_moves[0][2]
            if min_shallow_depth <= d < d_max and shallow_hit is None:
                for _mv, uci, sc in pol.ranked_moves:
                    if uci in bm_set and (best_sc - sc) <= near_best_cp:
                        shallow_hit = (d, uci, sc)
                        break
            if d == d_max:
                final_pol = pol

        if final_pol is None or not final_pol.ranked_moves:
            return "skip", None

        top_uci = final_pol.ranked_moves[0][1]
        top_sc = final_pol.ranked_moves[0][2]
        if top_uci in bm_set:
            return "solved", None

        if shallow_hit is None:
            return "never", None

        sh_d, sh_uci, sh_sc = shallow_hit
        sc_dmax = next((sc for _m, uci, sc in final_pol.ranked_moves if uci == sh_uci), top_sc)
        if engine == "classical":
            tr = _trace_forgotten_move(
                pos=pos,
                solution_uci=sh_uci,
                shallow_d=sh_d,
                d_max=d_max,
                d_max_best_uci=top_uci,
                score_shallow=sh_sc,
                score_d_max=sc_dmax,
                winner_score_d_max=top_sc,
                ctx=w_ctx,
                tt=w_tt,
            )
        else:
            tr = ForgottenSolutionTrace(
                epd_id=pos.epd_id,
                fen=pos.fen,
                category=pos.category,
                solution_uci=sh_uci,
                best_shallow_depth=sh_d,
                d_max=d_max,
                d_max_best_uci=top_uci,
                score_at_shallow=sh_sc,
                score_at_d_max=sc_dmax,
                winner_score_at_d_max=top_sc,
                move_category=classify_move_category(pos.fen, sh_uci),
                move_picker_rank=-1,
                lmr_reduction_1024=0,
                pruned_reasons=(),
                restored_by_toggles=(),
                child_diag={},
            )
        return "forgotten", tr

    if workers <= 1 or len(bm_positions) <= 1:
        results = [_scan_one(pos, ctx, tt) for pos in bm_positions]
    else:
        first_res = _scan_one(bm_positions[0], ctx, tt)
        tls = threading.local()

        def _worker(pos: EpdPosition):
            if not hasattr(tls, "ctx"):
                tls.tt, tls.ctx = make_diag_context(engine=engine, tt_mb=8)
            return _scan_one(pos, tls.ctx, tls.tt)

        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
            results = [first_res] + list(ex.map(_worker, bm_positions[1:]))

    for status, tr in results:
        if status == "solved":
            summary["solved_at_d_max"] += 1
        elif status == "never":
            summary["never_solved"] += 1
        elif status == "forgotten" and tr is not None:
            summary["forgotten"] += 1
            traces.append(tr)

    return traces, summary
