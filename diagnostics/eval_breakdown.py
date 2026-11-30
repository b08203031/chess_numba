"""Module 1: Exact HCE concept decomposition and perspective-normalized Δc."""
from __future__ import annotations

import chess
import numpy as np

from chess_engine.classical.bitboard_utils import (
    BISHOP_RAYS,
    BLACK_KING_ZONES,
    FILE_MASKS,
    LINE_BB,
    ROOK_RAYS,
    SQUARES_BETWEEN,
    WHITE_KING_ZONES,
    count_bits,
    get_lsb_index,
)
from chess_engine.classical.board_operations import make_move, unmake_move
from chess_engine.classical.constants import (
    BB_SQUARES,
    BISHOP_MOBILITY_BONUS,
    BISHOP_PAWNS_CENTER_BLOCKED_FACTOR,
    BISHOP_PAWNS_PENALTY,
    BLACK,
    EG_MATERIAL_VALUES,
    EG_SAFETY_SCALE,
    FLANK_ATTACKS,
    KING_ATTACK_WEIGHTS,
    KING_DANGER_OUT_EG_DEN,
    KING_DANGER_OUT_EG_NUM,
    KING_DANGER_OUT_MG_DEN,
    KING_DANGER_OUT_MG_NUM,
    KING_DANGER_THRESHOLD,
    KING_FLANKS,
    KING_PAWN_DIST_PENALTY_EG,
    KING_PAWN_PROXIMITY_FACTOR,
    KING_PROTECTOR,
    KNIGHT_MOBILITY_BONUS,
    LAZY_EVAL_THRESHOLD,
    LONG_DIAGONAL_BISHOP,
    MAX_PHASE,
    MG_MATERIAL_VALUES,
    MINOR_BEHIND_PAWN,
    OUTPOST_BONUS_BISHOP,
    OUTPOST_BONUS_KNIGHT,
    PAWNLESS_FLANK,
    PHASE_MIDGAME,
    PST_EG,
    PST_MG,
    QUEEN_MOBILITY_BONUS,
    REACHABLE_OUTPOST_BONUS,
    ROOK_MOBILITY_BONUS,
    ROOK_ON_QUEEN_FILE,
    SCALE_FACTOR_DRAW,
    SCALE_FACTOR_NORMAL,
    SPACE_BONUS_DIVISOR,
    SPACE_SCALE_DIVISOR,
    SPACE_THRESHOLD,
    TEMPO_BONUS,
    THREAT_BY_KING,
    THREAT_BY_MINOR,
    THREAT_BY_ROOK,
    THREAT_HANGING,
    THREAT_KNIGHT_ON_QUEEN,
    THREAT_PAWN_PUSH,
    THREAT_RESTRICTED_PIECE,
    THREAT_SAFE_PAWN,
    THREAT_SLIDER_ON_QUEEN,
    TRAPPED_ROOK,
    UNSTOPPABLE_PAWN_BONUS,
    VALUE_KNOWN_WIN,
    WEAK_QUEEN,
    WHITE,
)
from chess_engine.classical.endgame import (
    evaluate_special_endgame_with_material,
    get_endgame_scale_factor_with_counts,
)
from chess_engine.classical.evaluation import (
    _DUMMY_EW,
    _EW_EG_SAFE_SCALE,
    _EW_FLANK_ATT_EG,
    _EW_FLANK_ATT_MG,
    _EW_KAW_B,
    _EW_KAW_N,
    _EW_KAW_Q,
    _EW_KAW_R,
    _EW_KD_THR,
    _EW_OUT_EG_NUM,
    _EW_OUT_MG_NUM,
    _EW_PAWNLESS_EG,
    _EW_PAWNLESS_MG,
    _EW_SPACE_BONUS_DIV,
    _EW_SPACE_SCALE_DIV,
    _EW_SPACE_THR,
    _EW_TEMPO,
    _EW_THREAT_BY_KING_EG,
    _EW_THREAT_BY_KING_MG,
    _EW_THREAT_BY_MINOR_BASE,
    _EW_THREAT_BY_ROOK_BASE,
    _EW_THREAT_HANGING_EG,
    _EW_THREAT_HANGING_MG,
    _EW_THREAT_KOQ_EG,
    _EW_THREAT_KOQ_MG,
    _EW_THREAT_PAWN_PUSH_EG,
    _EW_THREAT_PAWN_PUSH_MG,
    _EW_THREAT_RESTRICTED_EG,
    _EW_THREAT_RESTRICTED_MG,
    _EW_THREAT_SAFE_PAWN_EG,
    _EW_THREAT_SAFE_PAWN_MG,
    _EW_THREAT_SOQ_EG,
    _EW_THREAT_SOQ_MG,
    _EW_UNSTOPPABLE_PAWN,
    _compute_initiative,
    _evaluate_king_attackers,
    _evaluate_position_jit,
    _ew_get,
    _material_mg_eg,
    _phase_limits_from_material,
    evaluate_passed_pawns,
)
from chess_engine.classical.fen_parser import parse_fen
from chess_engine.classical.material import _trunc_div, compute_imbalance
from chess_engine.classical.move_generator import (
    KING_ATTACKS,
    KNIGHT_ATTACKS,
    get_bishop_attacks,
    get_pinned_pieces,
    get_queen_attacks,
    get_rook_attacks,
)
from chess_engine.classical.pawns import (
    BLACK_FORWARD_FILE_MASKS,
    BLACK_PASSED_PAWN_MASKS,
    CENTER_FILES,
    CHEBYSHEV_DISTANCE,
    DARK_SQUARES,
    LIGHT_SQUARES,
    MANHATTAN_DISTANCE,
    NOT_A_FILE,
    NOT_H_FILE,
    WHITE_FORWARD_FILE_MASKS,
    WHITE_PASSED_PAWN_MASKS,
    evaluate_pawn_structure,
    evaluate_piece_coordination,
)

CORE_CONCEPT_KEYS: tuple[str, ...] = (
    "material",
    "imbalance",
    "pst",
    "pawns",
    "passed_pawns",
    "mobility",
    "king_safety_mine",
    "king_safety_opp",
    "threats_mine",
    "threats_opp",
    "space",
    "total",
)

ADDITIVE_TERM_KEYS: tuple[str, ...] = (
    "material",
    "imbalance",
    "pst",
    "pawns",
    "passed_pawns",
    "mobility",
    "king_safety_mine",
    "king_safety_opp",
    "threats_mine",
    "threats_opp",
    "space",
    "coordination",
    "outpost",
    "initiative",
    "tempo",
    "special_or_lazy",
    "taper_rounding",
)

CONCEPT_KEYS: tuple[str, ...] = ADDITIVE_TERM_KEYS + ("total",)

_PIECE_FEN_CHARS = ("P", "N", "B", "R", "Q", "K", "p", "n", "b", "r", "q", "k")
_FILE_CHARS = "abcdefgh"


def board_to_fen(piece_bbs, game_state) -> str:
    """Convert engine bitboards and game_state into a valid 6-field FEN string."""
    board_chars = ["1"] * 64
    for p_idx, ch in enumerate(_PIECE_FEN_CHARS):
        bb = int(piece_bbs[p_idx])
        while bb:
            lsb = bb & -bb
            sq = lsb.bit_length() - 1
            board_chars[sq] = ch
            bb ^= lsb

    rows: list[str] = []
    for r in range(7, -1, -1):
        row = ""
        empties = 0
        for f in range(8):
            c = board_chars[r * 8 + f]
            if c == "1":
                empties += 1
            else:
                if empties:
                    row += str(empties)
                    empties = 0
                row += c
        if empties:
            row += str(empties)
        rows.append(row)

    stm = "w" if int(game_state[0]) == WHITE else "b"
    cr_int = int(game_state[1])
    cr = "".join(
        sym for bit, sym in ((1, "K"), (2, "Q"), (4, "k"), (8, "q")) if (cr_int & bit)
    ) or "-"
    ep_sq = int(game_state[2])
    ep = f"{_FILE_CHARS[ep_sq & 7]}{(ep_sq >> 3) + 1}" if 0 <= ep_sq < 64 else "-"
    hmc = int(game_state[3])
    return f"{'/'.join(rows)} {stm} {cr} {ep} {hmc} 1"


def mirror_board(piece_bbs, occupancy_bbs, game_state):
    """Vertically mirror board ranks (0<->7) and swap White/Black colors cleanly."""
    fen = board_to_fen(piece_bbs, game_state)
    mirrored_fen = chess.Board(fen).mirror().fen()
    return parse_fen(mirrored_fen)


def _taper_float(mg_val: float, eg_val: float, phase: int, sf: int) -> float:
    eg_scaled = eg_val * (sf / float(SCALE_FACTOR_NORMAL))
    return (mg_val * phase + eg_scaled * (MAX_PHASE - phase)) / float(MAX_PHASE)


def _taper_int_for_kp(eg_val: float, sf: int) -> float:
    return eg_val * (sf / float(SCALE_FACTOR_NORMAL))


def evaluate_breakdown(
    piece_bbs,
    occupancy_bbs,
    game_state,
    search_context=None,
    perspective: int | None = None,
) -> dict[str, float]:
    """
    Decompose Classical HCE static evaluation into additive centipawn terms
    normalized to `perspective` (`WHITE=0` or `BLACK=1`, defaults to `game_state[0]`).

    Guarantees:
      sum(result[k] for k in ADDITIVE_TERM_KEYS) == result["total"] (0 cp error)
    and exact symmetry under `mirror_board(...)`.
    """
    stm = int(game_state[0])
    persp = stm if perspective is None else int(perspective)
    p_sign = 1.0 if persp == WHITE else -1.0

    ew = search_context.eval_weights if search_context is not None else _DUMMY_EW
    use_ew = search_context is not None

    exact_stm, _, _ = _evaluate_position_jit(piece_bbs, occupancy_bbs, game_state, False, search_context)
    exact_persp = float(int(exact_stm) if stm == persp else -int(exact_stm))

    out: dict[str, float] = {k: 0.0 for k in CONCEPT_KEYS}

    mat_0_mg = int(MG_MATERIAL_VALUES[0])
    mat_0_eg = int(EG_MATERIAL_VALUES[0])
    mat_1_mg, mat_1_eg = (int(x) for x in _material_mg_eg(1, ew, use_ew))
    mat_2_mg, mat_2_eg = (int(x) for x in _material_mg_eg(2, ew, use_ew))
    mat_3_mg, mat_3_eg = (int(x) for x in _material_mg_eg(3, ew, use_ew))
    mat_4_mg, mat_4_eg = (int(x) for x in _material_mg_eg(4, ew, use_ew))

    hit_special, special_score = evaluate_special_endgame_with_material(
        piece_bbs, occupancy_bbs, game_state, np.int32(0),
        np.int32(mat_0_mg), np.int32(mat_1_mg), np.int32(mat_2_mg), np.int32(mat_3_mg), np.int32(mat_4_mg),
        np.int32(mat_0_eg), np.int32(mat_1_eg), np.int32(mat_2_eg), np.int32(mat_3_eg), np.int32(mat_4_eg),
    )
    if hit_special:
        out["special_or_lazy"] = exact_persp
        out["total"] = exact_persp
        return out

    # Multi-pawn pure King+Pawn endgame
    all_non_kp = (
        int(piece_bbs[1]) | int(piece_bbs[2]) | int(piece_bbs[3]) | int(piece_bbs[4])
        | int(piece_bbs[7]) | int(piece_bbs[8]) | int(piece_bbs[9]) | int(piece_bbs[10])
    )
    if all_non_kp == 0:
        castling_rights = np.uint8(game_state[1])
        white_pawns = int(piece_bbs[0])
        black_pawns = int(piece_bbs[6])
        wk_sq = int(get_lsb_index(piece_bbs[5]))
        bk_sq = int(get_lsb_index(piece_bbs[11]))
        all_occ = int(occupancy_bbs[2])
        other_occ_w = all_occ ^ int(piece_bbs[5])
        other_occ_b = all_occ ^ int(piece_bbs[11])

        wp_cnt = 0
        bp_cnt = 0
        eg_mat_wp = 0
        eg_pst_wp = 0
        eg_unstop_wp = 0
        unstop_bonus = int(_ew_get(ew, use_ew, _EW_UNSTOPPABLE_PAWN, UNSTOPPABLE_PAWN_BONUS))

        tmp = white_pawns
        while tmp:
            lsb = tmp & -tmp
            sq = lsb.bit_length() - 1
            wp_cnt += 1
            eg_mat_wp += mat_0_eg
            eg_pst_wp += int(PST_EG[0, sq])
            fwd = int(WHITE_FORWARD_FILE_MASKS[sq])
            if not (int(WHITE_PASSED_PAWN_MASKS[sq]) & black_pawns) and not (fwd & white_pawns):
                r = sq >> 3
                steps = 7 - r
                if r == 1 and not (other_occ_w & (int(BB_SQUARES[sq + 8]) | int(BB_SQUARES[sq + 16]))):
                    steps = 5
                if fwd & int(piece_bbs[5]):
                    steps += 1
                promo_sq = (sq & 7) + 56
                k_dist = int(CHEBYSHEV_DISTANCE[bk_sq, promo_sq])
                if k_dist > steps + (1 if stm == 1 else 0):
                    eg_unstop_wp += unstop_bonus
            tmp ^= lsb

        tmp = black_pawns
        while tmp:
            lsb = tmp & -tmp
            sq = lsb.bit_length() - 1
            bp_cnt += 1
            eg_mat_wp -= mat_0_eg
            eg_pst_wp -= int(PST_EG[0, sq ^ 56])
            fwd = int(BLACK_FORWARD_FILE_MASKS[sq])
            if not (int(BLACK_PASSED_PAWN_MASKS[sq]) & white_pawns) and not (fwd & black_pawns):
                r = sq >> 3
                steps = r
                if r == 6 and not (other_occ_b & (int(BB_SQUARES[sq - 8]) | int(BB_SQUARES[sq - 16]))):
                    steps = 5
                if fwd & int(piece_bbs[11]):
                    steps += 1
                promo_sq = sq & 7
                k_dist = int(CHEBYSHEV_DISTANCE[wk_sq, promo_sq])
                if k_dist > steps + (1 if stm == 0 else 0):
                    eg_unstop_wp -= unstop_bonus
            tmp ^= lsb

        eg_pst_wp += int(PST_EG[5, wk_sq]) - int(PST_EG[5, bk_sq ^ 56])
        res_p = evaluate_pawn_structure(piece_bbs, castling_rights, ew, use_ew)
        eg_pawn_wp = int(res_p[1])
        w_passed, b_passed = res_p[6], res_p[7]
        wpa = ((piece_bbs[0] & NOT_A_FILE) << np.uint64(7)) | ((piece_bbs[0] & NOT_H_FILE) << np.uint64(9))
        bpa = ((piece_bbs[6] & NOT_H_FILE) >> np.uint64(7)) | ((piece_bbs[6] & NOT_A_FILE) >> np.uint64(9))
        _, eg_passed_raw, _ = evaluate_passed_pawns(
            piece_bbs, occupancy_bbs, wpa | KING_ATTACKS[wk_sq], bpa | KING_ATTACKS[bk_sq],
            w_passed, b_passed, np.int8(wk_sq), np.int8(bk_sq), ew, use_ew,
        )
        eg_passed_wp = eg_unstop_wp + int(eg_passed_raw)

        w_prox = 0
        b_prox = 0
        tmp = white_pawns | black_pawns
        while tmp:
            lsb = tmp & -tmp
            sq = lsb.bit_length() - 1
            w_prox -= int(MANHATTAN_DISTANCE[wk_sq, sq]) * int(KING_PAWN_PROXIMITY_FACTOR)
            b_prox -= int(MANHATTAN_DISTANCE[bk_sq, sq]) * int(KING_PAWN_PROXIMITY_FACTOR)
            tmp ^= lsb

        total_kp_raw = eg_mat_wp + eg_pst_wp + eg_pawn_wp + eg_passed_wp + (w_prox - b_prox)
        sf = int(get_endgame_scale_factor_with_counts(
            piece_bbs, occupancy_bbs, game_state, np.int32(0), np.int32(total_kp_raw),
            wp_cnt, 0, 0, 0, 0, bp_cnt, 0, 0, 0, 0, np.int8(wk_sq), np.int8(bk_sq),
        ))
        if sf == SCALE_FACTOR_DRAW:
            out["total"] = exact_persp
            out["taper_rounding"] = exact_persp
            return out

        tempo = int(_ew_get(ew, use_ew, _EW_TEMPO, TEMPO_BONUS))
        out["material"] = p_sign * _taper_int_for_kp(eg_mat_wp, sf)
        out["pst"] = p_sign * _taper_int_for_kp(eg_pst_wp, sf)
        out["pawns"] = p_sign * _taper_int_for_kp(eg_pawn_wp, sf)
        out["passed_pawns"] = p_sign * _taper_int_for_kp(eg_passed_wp, sf)
        if persp == WHITE:
            out["king_safety_mine"] = _taper_int_for_kp(w_prox, sf)
            out["king_safety_opp"] = _taper_int_for_kp(-b_prox, sf)
        else:
            out["king_safety_mine"] = _taper_int_for_kp(b_prox, sf)
            out["king_safety_opp"] = _taper_int_for_kp(-w_prox, sf)
        out["tempo"] = float(tempo if stm == persp else -tempo)
        out["total"] = exact_persp
        other_sum = sum(out[k] for k in ADDITIVE_TERM_KEYS if k != "taper_rounding")
        out["taper_rounding"] = exact_persp - other_sum
        return out

    # --- Standard Path: Material, PST, Phase, Imbalance ---
    white_king_sq = int(get_lsb_index(piece_bbs[5]))
    black_king_sq = int(get_lsb_index(piece_bbs[11]))

    mat_table = (
        (mat_0_mg, mat_0_eg),
        (mat_1_mg, mat_1_eg),
        (mat_2_mg, mat_2_eg),
        (mat_3_mg, mat_3_eg),
        (mat_4_mg, mat_4_eg),
        (int(MG_MATERIAL_VALUES[5]), int(EG_MATERIAL_VALUES[5])),
    )

    mg_mat, eg_mat = 0, 0
    mg_pst, eg_pst = 0, 0
    counts = [0] * 12

    for idx in range(12):
        pt = idx % 6
        is_w = idx < 6
        bb = int(piece_bbs[idx])
        cnt = 0
        while bb:
            lsb = bb & -bb
            sq = lsb.bit_length() - 1
            eff_sq = sq if is_w else (sq ^ 56)
            pst_m = int(PST_MG[pt, eff_sq])
            pst_e = int(PST_EG[pt, eff_sq])
            if is_w:
                mg_pst += pst_m
                eg_pst += pst_e
            else:
                mg_pst -= pst_m
                eg_pst -= pst_e
            cnt += 1
            bb ^= lsb
        counts[idx] = cnt
        mm, me = mat_table[pt]
        if is_w:
            mg_mat += cnt * mm
            eg_mat += cnt * me
        else:
            mg_mat -= cnt * mm
            eg_mat -= cnt * me

    cnt_0, cnt_1, cnt_2, cnt_3, cnt_4, _, cnt_6, cnt_7, cnt_8, cnt_9, cnt_10, _ = counts
    w_npm = cnt_1 * mat_1_mg + cnt_2 * mat_2_mg + cnt_3 * mat_3_mg + cnt_4 * mat_4_mg
    b_npm = cnt_7 * mat_1_mg + cnt_8 * mat_2_mg + cnt_9 * mat_3_mg + cnt_10 * mat_4_mg
    npm = w_npm + b_npm
    mid_lim, end_lim = _phase_limits_from_material(
        np.int32(mat_1_mg), np.int32(mat_2_mg), np.int32(mat_3_mg), np.int32(mat_4_mg)
    )
    npm_clamped = min(max(npm, int(end_lim)), int(mid_lim))
    p_denom = int(mid_lim) - int(end_lim)
    phase = int(PHASE_MIDGAME) if p_denom <= 0 else ((npm_clamped - int(end_lim)) * int(PHASE_MIDGAME)) // p_denom

    mg_imb, eg_imb = compute_imbalance(cnt_0, cnt_1, cnt_2, cnt_3, cnt_4, cnt_6, cnt_7, cnt_8, cnt_9, cnt_10, ew, use_ew)
    mg_imb, eg_imb = int(mg_imb), int(eg_imb)

    castling_rights = np.uint8(game_state[1])
    (
        mg_pawn_s, eg_pawn_s,
        w_mg_shield, w_eg_shield, b_mg_shield, b_eg_shield,
        w_passed, b_passed,
        w_pawn_span, b_pawn_span,
    ) = evaluate_pawn_structure(piece_bbs, castling_rights, ew, use_ew)
    mg_pawn_s, eg_pawn_s = int(mg_pawn_s), int(eg_pawn_s)

    mg_pre_lazy = mg_mat + mg_pst + mg_imb + mg_pawn_s
    eg_pre_lazy = eg_mat + eg_pst + eg_imb + eg_pawn_s
    v_lazy = int(_trunc_div(np.int32(mg_pre_lazy + eg_pre_lazy), np.int32(2)))
    if abs(v_lazy) > int(LAZY_EVAL_THRESHOLD) + npm // 64:
        sf = int(get_endgame_scale_factor_with_counts(
            piece_bbs, occupancy_bbs, game_state, np.int32(phase), np.int32(eg_pre_lazy),
            cnt_0, cnt_1, cnt_2, cnt_3, cnt_4, cnt_6, cnt_7, cnt_8, cnt_9, cnt_10,
            np.int8(white_king_sq), np.int8(black_king_sq),
        ))
        out["material"] = p_sign * _taper_float(mg_mat, eg_mat, phase, sf)
        out["pst"] = p_sign * _taper_float(mg_pst, eg_pst, phase, sf)
        out["imbalance"] = p_sign * _taper_float(mg_imb, eg_imb, phase, sf)
        out["pawns"] = p_sign * _taper_float(mg_pawn_s, eg_pawn_s, phase, sf)
        out["total"] = exact_persp
        other_sum = sum(out[k] for k in ADDITIVE_TERM_KEYS if k != "taper_rounding")
        out["taper_rounding"] = exact_persp - other_sum
        return out

    # --- Full HCE Attacks, Mobility, Outpost, King Safety, Threats ---
    wp_bb, wn_bb, wb_bb, wr_bb, wq_bb, wk_bb, bp_bb, bn_bb, bb_bb, br_bb, bq_bb, bk_bb = [
        np.uint64(x) for x in piece_bbs
    ]
    white_occ, black_occ, all_occ = occupancy_bbs[0], occupancy_bbs[1], occupancy_bbs[2]
    kaw_n = int(_ew_get(ew, use_ew, _EW_KAW_N, KING_ATTACK_WEIGHTS[2]))
    kaw_b = int(_ew_get(ew, use_ew, _EW_KAW_B, KING_ATTACK_WEIGHTS[3]))
    kaw_r = int(_ew_get(ew, use_ew, _EW_KAW_R, KING_ATTACK_WEIGHTS[4]))
    kaw_q = int(_ew_get(ew, use_ew, _EW_KAW_Q, KING_ATTACK_WEIGHTS[5]))

    w_pa_l = (wp_bb & NOT_A_FILE) << np.uint64(7)
    w_pa_r = (wp_bb & NOT_H_FILE) << np.uint64(9)
    white_pawn_attacks = w_pa_l | w_pa_r
    b_pa_l = (bp_bb & NOT_H_FILE) >> np.uint64(7)
    b_pa_r = (bp_bb & NOT_A_FILE) >> np.uint64(9)
    black_pawn_attacks = b_pa_l | b_pa_r

    WHITE_OUTPOST_RANKS = np.uint64(0x0000FFFFFF000000)
    BLACK_OUTPOST_RANKS = np.uint64(0x000000FFFFFF0000)
    white_outposts = WHITE_OUTPOST_RANKS & white_pawn_attacks & ~np.uint64(b_pawn_span)
    black_outposts = BLACK_OUTPOST_RANKS & black_pawn_attacks & ~np.uint64(w_pawn_span)

    bishop_xray_occ = all_occ ^ wq_bb ^ bq_bb
    white_rook_xray_occ = bishop_xray_occ ^ wr_bb
    black_rook_xray_occ = bishop_xray_occ ^ br_bb
    all_pawns = wp_bb | bp_bb
    white_attacks = np.uint64(white_pawn_attacks | KING_ATTACKS[white_king_sq])
    black_attacks = np.uint64(black_pawn_attacks | KING_ATTACKS[black_king_sq])

    LOW_RANKS_WHITE = np.uint64(0x0000000000FFFF00)
    LOW_RANKS_BLACK = np.uint64(0x00FFFF0000000000)
    all_occ_shr8 = all_occ >> np.uint64(8)
    all_occ_shl8 = all_occ << np.uint64(8)
    white_blocked_low = wp_bb & (all_occ_shr8 | LOW_RANKS_WHITE)
    black_blocked_low = bp_bb & (all_occ_shl8 | LOW_RANKS_BLACK)
    pinned_white = np.uint64(get_pinned_pieces(piece_bbs, occupancy_bbs, 0))
    pinned_black = np.uint64(get_pinned_pieces(piece_bbs, occupancy_bbs, 1))
    white_mobility_area = ~(black_pawn_attacks | white_blocked_low | wq_bb | wk_bb | pinned_white)
    black_mobility_area = ~(white_pawn_attacks | black_blocked_low | bq_bb | bk_bb | pinned_black)

    mg_mob, eg_mob, mg_mob_pure = 0, 0, 0
    mg_out, eg_out = 0, 0
    w_n_att = b_n_att = np.uint64(0)
    w_b_att = b_b_att = np.uint64(0)
    w_r_att = b_r_att = np.uint64(0)
    w_q_att = b_q_att = np.uint64(0)

    white_attacks2 = (w_pa_l & w_pa_r) | (KING_ATTACKS[white_king_sq] & white_pawn_attacks)
    black_attacks2 = (b_pa_l & b_pa_r) | (KING_ATTACKS[black_king_sq] & black_pawn_attacks)
    white_double_pawn = w_pa_l & w_pa_r
    black_double_pawn = b_pa_l & b_pa_r
    w_k_adj = KING_ATTACKS[white_king_sq]
    b_k_adj = KING_ATTACKS[black_king_sq]
    w_k_zone = WHITE_KING_ZONES[white_king_sq] & ~white_double_pawn
    b_k_zone = BLACK_KING_ZONES[black_king_sq] & ~black_double_pawn

    w_att_cnt = int(count_bits(w_k_zone & black_pawn_attacks))
    b_att_cnt = int(count_bits(b_k_zone & white_pawn_attacks))
    w_att_w = b_att_w = 0
    w_k_atts = b_k_atts = 0

    pawn_only_occ = wp_bb | bp_bb
    CENTER_SQUARES = np.uint64(0x0000001818000000)
    LONG_DIAGS = np.uint64(0x8142240000244281)
    has_kp = (int(KING_PROTECTOR[0]) != 0) or (int(KING_PROTECTOR[1]) != 0)

    tmp = wn_bb
    while tmp:
        sq = int(get_lsb_index(tmp))
        att = KNIGHT_ATTACKS[sq]
        if pinned_white & BB_SQUARES[sq]:
            att = np.uint64(0)
        white_attacks2 |= white_attacks & att
        white_attacks |= att
        w_n_att |= att
        mv = min(int(count_bits(att & white_mobility_area)), 8)
        mg_mob += int(KNIGHT_MOBILITY_BONUS[mv, 0])
        eg_mob += int(KNIGHT_MOBILITY_BONUS[mv, 1])
        mg_mob_pure += int(KNIGHT_MOBILITY_BONUS[mv, 0])
        if has_kp:
            d = int(CHEBYSHEV_DISTANCE[sq, white_king_sq])
            mg_mob -= int(KING_PROTECTOR[0]) * d
            eg_mob -= int(KING_PROTECTOR[1]) * d
        if sq < 56 and (all_pawns & BB_SQUARES[sq + 8]) != np.uint64(0):
            mg_mob += int(MINOR_BEHIND_PAWN[0])
            eg_mob += int(MINOR_BEHIND_PAWN[1])
        if att & b_k_zone:
            b_att_cnt += 1
            b_att_w += kaw_n
            b_k_atts += int(count_bits(att & b_k_adj))
        if (BB_SQUARES[sq] & white_outposts) != np.uint64(0):
            r = sq // 8
            mg_out += int(OUTPOST_BONUS_KNIGHT[r, 0])
            eg_out += int(OUTPOST_BONUS_KNIGHT[r, 1])
        elif (att & white_outposts & ~white_occ) != np.uint64(0):
            mg_out += int(REACHABLE_OUTPOST_BONUS[0])
            eg_out += int(REACHABLE_OUTPOST_BONUS[1])
        tmp &= tmp - np.uint64(1)

    if wb_bb:
        w_bp_mult = 1 + int(BISHOP_PAWNS_CENTER_BLOCKED_FACTOR) * int(count_bits(wp_bb & all_occ_shr8 & CENTER_FILES))
        tmp = wb_bb
        while tmp:
            sq = int(get_lsb_index(tmp))
            att = np.uint64(get_bishop_attacks(np.int8(sq), bishop_xray_occ))
            sq_bb = BB_SQUARES[sq]
            if pinned_white & sq_bb:
                att &= LINE_BB[white_king_sq, sq]
            white_attacks2 |= white_attacks & att
            white_attacks |= att
            w_b_att |= att
            mv = min(int(count_bits(att & white_mobility_area)), 13)
            mg_mob += int(BISHOP_MOBILITY_BONUS[mv, 0])
            eg_mob += int(BISHOP_MOBILITY_BONUS[mv, 1])
            mg_mob_pure += int(BISHOP_MOBILITY_BONUS[mv, 0])
            if has_kp:
                d = int(CHEBYSHEV_DISTANCE[sq, white_king_sq])
                mg_mob -= int(KING_PROTECTOR[0]) * d
                eg_mob -= int(KING_PROTECTOR[1]) * d
            if sq < 56 and (all_pawns & BB_SQUARES[sq + 8]) != np.uint64(0):
                mg_mob += int(MINOR_BEHIND_PAWN[0])
                eg_mob += int(MINOR_BEHIND_PAWN[1])
            mask = DARK_SQUARES if (sq_bb & DARK_SQUARES) != np.uint64(0) else LIGHT_SQUARES
            scp = int(count_bits(wp_bb & mask))
            mg_mob -= int(BISHOP_PAWNS_PENALTY[0]) * scp * w_bp_mult
            eg_mob -= int(BISHOP_PAWNS_PENALTY[1]) * scp * w_bp_mult
            if att & b_k_zone:
                b_att_cnt += 1
                b_att_w += kaw_b
                b_k_atts += int(count_bits(att & b_k_adj))
            if (sq_bb & white_outposts) != np.uint64(0):
                r = sq >> 3
                mg_out += int(OUTPOST_BONUS_BISHOP[r, 0])
                eg_out += int(OUTPOST_BONUS_BISHOP[r, 1])
            if (sq_bb & LONG_DIAGS) != np.uint64(0):
                bc = np.uint64(get_bishop_attacks(np.int8(sq), pawn_only_occ)) & CENTER_SQUARES
                if bc != np.uint64(0) and (bc & (bc - np.uint64(1))) != np.uint64(0):
                    mg_mob += int(LONG_DIAGONAL_BISHOP[0])
                    eg_mob += int(LONG_DIAGONAL_BISHOP[1])
            tmp &= tmp - np.uint64(1)

    tmp = wr_bb
    while tmp:
        sq = int(get_lsb_index(tmp))
        att = np.uint64(get_rook_attacks(np.int8(sq), white_rook_xray_occ))
        sq_bb = BB_SQUARES[sq]
        if pinned_white & sq_bb:
            att &= LINE_BB[white_king_sq, sq]
        white_attacks2 |= white_attacks & att
        white_attacks |= att
        w_r_att |= att
        mv = min(int(count_bits(att & white_mobility_area)), 14)
        mg_mob += int(ROOK_MOBILITY_BONUS[mv, 0])
        eg_mob += int(ROOK_MOBILITY_BONUS[mv, 1])
        mg_mob_pure += int(ROOK_MOBILITY_BONUS[mv, 0])
        rf = sq % 8
        if mv <= 3 and (wp_bb & FILE_MASKS[rf]) != np.uint64(0):
            kf = white_king_sq % 8
            if (kf < 4) == (rf < kf):
                tf = 1 if (int(castling_rights) & 3) != 0 else 2
                mg_mob -= int(TRAPPED_ROOK[0]) * tf
                eg_mob -= int(TRAPPED_ROOK[1]) * tf
        if (wq_bb | bq_bb) & FILE_MASKS[rf]:
            mg_mob += int(ROOK_ON_QUEEN_FILE[0])
            eg_mob += int(ROOK_ON_QUEEN_FILE[1])
        if att & b_k_zone:
            b_att_cnt += 1
            b_att_w += kaw_r
            b_k_atts += int(count_bits(att & b_k_adj))
        tmp &= tmp - np.uint64(1)

    tmp = wq_bb
    while tmp:
        sq = int(get_lsb_index(tmp))
        att = np.uint64(get_queen_attacks(np.int8(sq), all_occ))
        sq_bb = BB_SQUARES[sq]
        if pinned_white & sq_bb:
            att &= LINE_BB[white_king_sq, sq]
        white_attacks2 |= white_attacks & att
        white_attacks |= att
        w_q_att |= att
        mv = min(int(count_bits(att & white_mobility_area)), 27)
        mg_mob += int(QUEEN_MOBILITY_BONUS[mv, 0])
        eg_mob += int(QUEEN_MOBILITY_BONUS[mv, 1])
        mg_mob_pure += int(QUEEN_MOBILITY_BONUS[mv, 0])
        if att & b_k_zone:
            b_att_cnt += 1
            b_att_w += kaw_q
            b_k_atts += int(count_bits(att & b_k_adj))
        snipers = (ROOK_RAYS[sq] & br_bb) | (BISHOP_RAYS[sq] & bb_bb)
        if snipers:
            occ_s = all_occ ^ snipers
            ts = snipers
            weak_q = False
            while ts and not weak_q:
                ssq = int(get_lsb_index(ts))
                bb_bet = SQUARES_BETWEEN[sq, ssq] & occ_s
                if bb_bet != np.uint64(0) and (bb_bet & (bb_bet - np.uint64(1))) == np.uint64(0):
                    weak_q = True
                ts &= ts - np.uint64(1)
            if weak_q:
                mg_mob -= int(WEAK_QUEEN[0])
                eg_mob -= int(WEAK_QUEEN[1])
        tmp &= tmp - np.uint64(1)

    tmp = bn_bb
    while tmp:
        sq = int(get_lsb_index(tmp))
        att = KNIGHT_ATTACKS[sq]
        if pinned_black & BB_SQUARES[sq]:
            att = np.uint64(0)
        black_attacks2 |= black_attacks & att
        black_attacks |= att
        b_n_att |= att
        mv = min(int(count_bits(att & black_mobility_area)), 8)
        mg_mob -= int(KNIGHT_MOBILITY_BONUS[mv, 0])
        eg_mob -= int(KNIGHT_MOBILITY_BONUS[mv, 1])
        mg_mob_pure -= int(KNIGHT_MOBILITY_BONUS[mv, 0])
        if has_kp:
            d = int(CHEBYSHEV_DISTANCE[sq, black_king_sq])
            mg_mob += int(KING_PROTECTOR[0]) * d
            eg_mob += int(KING_PROTECTOR[1]) * d
        if sq >= 8 and (all_pawns & BB_SQUARES[sq - 8]) != np.uint64(0):
            mg_mob -= int(MINOR_BEHIND_PAWN[0])
            eg_mob -= int(MINOR_BEHIND_PAWN[1])
        if att & w_k_zone:
            w_att_cnt += 1
            w_att_w += kaw_n
            w_k_atts += int(count_bits(att & w_k_adj))
        if (BB_SQUARES[sq] & black_outposts) != np.uint64(0):
            rr = 7 - (sq // 8)
            mg_out -= int(OUTPOST_BONUS_KNIGHT[rr, 0])
            eg_out -= int(OUTPOST_BONUS_KNIGHT[rr, 1])
        elif (att & black_outposts & ~black_occ) != np.uint64(0):
            mg_out -= int(REACHABLE_OUTPOST_BONUS[0])
            eg_out -= int(REACHABLE_OUTPOST_BONUS[1])
        tmp &= tmp - np.uint64(1)

    if bb_bb:
        b_bp_mult = 1 + int(BISHOP_PAWNS_CENTER_BLOCKED_FACTOR) * int(count_bits(bp_bb & all_occ_shl8 & CENTER_FILES))
        tmp = bb_bb
        while tmp:
            sq = int(get_lsb_index(tmp))
            att = np.uint64(get_bishop_attacks(np.int8(sq), bishop_xray_occ))
            sq_bb = BB_SQUARES[sq]
            if pinned_black & sq_bb:
                att &= LINE_BB[black_king_sq, sq]
            black_attacks2 |= black_attacks & att
            black_attacks |= att
            b_b_att |= att
            mv = min(int(count_bits(att & black_mobility_area)), 13)
            mg_mob -= int(BISHOP_MOBILITY_BONUS[mv, 0])
            eg_mob -= int(BISHOP_MOBILITY_BONUS[mv, 1])
            mg_mob_pure -= int(BISHOP_MOBILITY_BONUS[mv, 0])
            if has_kp:
                d = int(CHEBYSHEV_DISTANCE[sq, black_king_sq])
                mg_mob += int(KING_PROTECTOR[0]) * d
                eg_mob += int(KING_PROTECTOR[1]) * d
            if sq >= 8 and (all_pawns & BB_SQUARES[sq - 8]) != np.uint64(0):
                mg_mob -= int(MINOR_BEHIND_PAWN[0])
                eg_mob -= int(MINOR_BEHIND_PAWN[1])
            mask = DARK_SQUARES if (sq_bb & DARK_SQUARES) != np.uint64(0) else LIGHT_SQUARES
            scp = int(count_bits(bp_bb & mask))
            mg_mob += int(BISHOP_PAWNS_PENALTY[0]) * scp * b_bp_mult
            eg_mob += int(BISHOP_PAWNS_PENALTY[1]) * scp * b_bp_mult
            if att & w_k_zone:
                w_att_cnt += 1
                w_att_w += kaw_b
                w_k_atts += int(count_bits(att & w_k_adj))
            if (sq_bb & black_outposts) != np.uint64(0):
                rr = 7 - (sq >> 3)
                mg_out -= int(OUTPOST_BONUS_BISHOP[rr, 0])
                eg_out -= int(OUTPOST_BONUS_BISHOP[rr, 1])
            if (sq_bb & LONG_DIAGS) != np.uint64(0):
                bc = np.uint64(get_bishop_attacks(np.int8(sq), pawn_only_occ)) & CENTER_SQUARES
                if bc != np.uint64(0) and (bc & (bc - np.uint64(1))) != np.uint64(0):
                    mg_mob -= int(LONG_DIAGONAL_BISHOP[0])
                    eg_mob -= int(LONG_DIAGONAL_BISHOP[1])
            tmp &= tmp - np.uint64(1)

    tmp = br_bb
    while tmp:
        sq = int(get_lsb_index(tmp))
        att = np.uint64(get_rook_attacks(np.int8(sq), black_rook_xray_occ))
        sq_bb = BB_SQUARES[sq]
        if pinned_black & sq_bb:
            att &= LINE_BB[black_king_sq, sq]
        black_attacks2 |= black_attacks & att
        black_attacks |= att
        b_r_att |= att
        mv = min(int(count_bits(att & black_mobility_area)), 14)
        mg_mob -= int(ROOK_MOBILITY_BONUS[mv, 0])
        eg_mob -= int(ROOK_MOBILITY_BONUS[mv, 1])
        mg_mob_pure -= int(ROOK_MOBILITY_BONUS[mv, 0])
        rf = sq % 8
        if mv <= 3 and (bp_bb & FILE_MASKS[rf]) != np.uint64(0):
            kf = black_king_sq % 8
            if (kf < 4) == (rf < kf):
                tf = 1 if (int(castling_rights) & 12) != 0 else 2
                mg_mob += int(TRAPPED_ROOK[0]) * tf
                eg_mob += int(TRAPPED_ROOK[1]) * tf
        if (wq_bb | bq_bb) & FILE_MASKS[rf]:
            mg_mob -= int(ROOK_ON_QUEEN_FILE[0])
            eg_mob -= int(ROOK_ON_QUEEN_FILE[1])
        if att & w_k_zone:
            w_att_cnt += 1
            w_att_w += kaw_r
            w_k_atts += int(count_bits(att & w_k_adj))
        tmp &= tmp - np.uint64(1)

    tmp = bq_bb
    while tmp:
        sq = int(get_lsb_index(tmp))
        att = np.uint64(get_queen_attacks(np.int8(sq), all_occ))
        sq_bb = BB_SQUARES[sq]
        if pinned_black & sq_bb:
            att &= LINE_BB[black_king_sq, sq]
        black_attacks2 |= black_attacks & att
        black_attacks |= att
        b_q_att |= att
        mv = min(int(count_bits(att & black_mobility_area)), 27)
        mg_mob -= int(QUEEN_MOBILITY_BONUS[mv, 0])
        eg_mob -= int(QUEEN_MOBILITY_BONUS[mv, 1])
        mg_mob_pure -= int(QUEEN_MOBILITY_BONUS[mv, 0])
        if att & w_k_zone:
            w_att_cnt += 1
            w_att_w += kaw_q
            w_k_atts += int(count_bits(att & w_k_adj))
        snipers = (ROOK_RAYS[sq] & wr_bb) | (BISHOP_RAYS[sq] & wb_bb)
        if snipers:
            occ_s = all_occ ^ snipers
            ts = snipers
            weak_q = False
            while ts and not weak_q:
                ssq = int(get_lsb_index(ts))
                bb_bet = SQUARES_BETWEEN[sq, ssq] & occ_s
                if bb_bet != np.uint64(0) and (bb_bet & (bb_bet - np.uint64(1))) == np.uint64(0):
                    weak_q = True
                ts &= ts - np.uint64(1)
            if weak_q:
                mg_mob += int(WEAK_QUEEN[0])
                eg_mob += int(WEAK_QUEEN[1])
        tmp &= tmp - np.uint64(1)

    # --- Split Threats into White (`w_*`) and Black (`b_*`) ---
    w_mg_thr = w_eg_thr = 0
    b_mg_thr = b_eg_thr = 0
    white_non_pawns = wn_bb | wb_bb | wr_bb | wq_bb
    black_non_pawns = bn_bb | bb_bb | br_bb | bq_bb
    all_white = wp_bb | white_non_pawns
    all_black = bp_bb | black_non_pawns
    w_str = white_pawn_attacks | (white_attacks2 & ~black_attacks2)
    b_str = black_pawn_attacks | (black_attacks2 & ~white_attacks2)
    w_weak = all_white & black_attacks & ~w_str
    b_weak = all_black & white_attacks & ~b_str

    w_safe = ~black_attacks | white_attacks
    w_safe_p = wp_bb & w_safe
    w_safe_pa = ((w_safe_p & NOT_A_FILE) << np.uint64(7)) | ((w_safe_p & NOT_H_FILE) << np.uint64(9))
    w_sp_sq = w_safe_pa & black_non_pawns
    if w_sp_sq:
        c = int(count_bits(w_sp_sq))
        w_mg_thr += int(_ew_get(ew, use_ew, _EW_THREAT_SAFE_PAWN_MG, THREAT_SAFE_PAWN[0])) * c
        w_eg_thr += int(_ew_get(ew, use_ew, _EW_THREAT_SAFE_PAWN_EG, THREAT_SAFE_PAWN[1])) * c

    b_safe = ~white_attacks | black_attacks
    b_safe_p = bp_bb & b_safe
    b_safe_pa = ((b_safe_p & NOT_H_FILE) >> np.uint64(7)) | ((b_safe_p & NOT_A_FILE) >> np.uint64(9))
    b_sp_sq = b_safe_pa & white_non_pawns
    if b_sp_sq:
        c = int(count_bits(b_sp_sq))
        b_mg_thr += int(_ew_get(ew, use_ew, _EW_THREAT_SAFE_PAWN_MG, THREAT_SAFE_PAWN[0])) * c
        b_eg_thr += int(_ew_get(ew, use_ew, _EW_THREAT_SAFE_PAWN_EG, THREAT_SAFE_PAWN[1])) * c

    b_def = black_non_pawns & b_str
    w_def = white_non_pawns & w_str
    w_mt = (w_n_att | w_b_att) & (b_def | b_weak)
    if w_mt:
        for pt in range(5):
            inter = w_mt & piece_bbs[6 + pt]
            if inter:
                c = int(count_bits(inter))
                w_mg_thr += int(_ew_get(ew, use_ew, _EW_THREAT_BY_MINOR_BASE + pt * 2, THREAT_BY_MINOR[pt, 0])) * c
                w_eg_thr += int(_ew_get(ew, use_ew, _EW_THREAT_BY_MINOR_BASE + pt * 2 + 1, THREAT_BY_MINOR[pt, 1])) * c
    b_mt = (b_n_att | b_b_att) & (w_def | w_weak)
    if b_mt:
        for pt in range(5):
            inter = b_mt & piece_bbs[pt]
            if inter:
                c = int(count_bits(inter))
                b_mg_thr += int(_ew_get(ew, use_ew, _EW_THREAT_BY_MINOR_BASE + pt * 2, THREAT_BY_MINOR[pt, 0])) * c
                b_eg_thr += int(_ew_get(ew, use_ew, _EW_THREAT_BY_MINOR_BASE + pt * 2 + 1, THREAT_BY_MINOR[pt, 1])) * c

    w_rt = w_r_att & b_weak
    if w_rt:
        for pt in range(5):
            inter = w_rt & piece_bbs[6 + pt]
            if inter:
                c = int(count_bits(inter))
                w_mg_thr += int(_ew_get(ew, use_ew, _EW_THREAT_BY_ROOK_BASE + pt * 2, THREAT_BY_ROOK[pt, 0])) * c
                w_eg_thr += int(_ew_get(ew, use_ew, _EW_THREAT_BY_ROOK_BASE + pt * 2 + 1, THREAT_BY_ROOK[pt, 1])) * c
    b_rt = b_r_att & w_weak
    if b_rt:
        for pt in range(5):
            inter = b_rt & piece_bbs[pt]
            if inter:
                c = int(count_bits(inter))
                b_mg_thr += int(_ew_get(ew, use_ew, _EW_THREAT_BY_ROOK_BASE + pt * 2, THREAT_BY_ROOK[pt, 0])) * c
                b_eg_thr += int(_ew_get(ew, use_ew, _EW_THREAT_BY_ROOK_BASE + pt * 2 + 1, THREAT_BY_ROOK[pt, 1])) * c

    if (KING_ATTACKS[white_king_sq] & b_weak) != np.uint64(0):
        w_mg_thr += int(_ew_get(ew, use_ew, _EW_THREAT_BY_KING_MG, THREAT_BY_KING[0]))
        w_eg_thr += int(_ew_get(ew, use_ew, _EW_THREAT_BY_KING_EG, THREAT_BY_KING[1]))
    if (KING_ATTACKS[black_king_sq] & w_weak) != np.uint64(0):
        b_mg_thr += int(_ew_get(ew, use_ew, _EW_THREAT_BY_KING_MG, THREAT_BY_KING[0]))
        b_eg_thr += int(_ew_get(ew, use_ew, _EW_THREAT_BY_KING_EG, THREAT_BY_KING[1]))

    b_hang = b_weak & (~black_attacks | (black_non_pawns & white_attacks2))
    if b_hang:
        c = int(count_bits(b_hang))
        w_mg_thr += int(_ew_get(ew, use_ew, _EW_THREAT_HANGING_MG, THREAT_HANGING[0])) * c
        w_eg_thr += int(_ew_get(ew, use_ew, _EW_THREAT_HANGING_EG, THREAT_HANGING[1])) * c
    w_hang = w_weak & (~white_attacks | (white_non_pawns & black_attacks2))
    if w_hang:
        c = int(count_bits(w_hang))
        b_mg_thr += int(_ew_get(ew, use_ew, _EW_THREAT_HANGING_MG, THREAT_HANGING[0])) * c
        b_eg_thr += int(_ew_get(ew, use_ew, _EW_THREAT_HANGING_EG, THREAT_HANGING[1])) * c

    restr_mg = int(_ew_get(ew, use_ew, _EW_THREAT_RESTRICTED_MG, THREAT_RESTRICTED_PIECE[0]))
    restr_eg = int(_ew_get(ew, use_ew, _EW_THREAT_RESTRICTED_EG, THREAT_RESTRICTED_PIECE[1]))
    if restr_mg != 0 or restr_eg != 0:
        wr = black_attacks & ~b_str & white_attacks
        if wr:
            c = int(count_bits(wr))
            w_mg_thr += restr_mg * c
            w_eg_thr += restr_eg * c
        br = white_attacks & ~w_str & black_attacks
        if br:
            c = int(count_bits(br))
            b_mg_thr += restr_mg * c
            b_eg_thr += restr_eg * c

    w_p1 = (wp_bb << np.uint64(8)) & ~all_occ & ~np.uint64(0xFF00000000000000)
    w_p2 = ((w_p1 & np.uint64(0xFF0000)) << np.uint64(8)) & ~all_occ
    w_pt = (((w_p1 | w_p2) & ~black_pawn_attacks & w_safe))
    w_pa = ((w_pt & NOT_A_FILE) << np.uint64(7)) | ((w_pt & NOT_H_FILE) << np.uint64(9))
    if w_pa & black_non_pawns:
        c = int(count_bits(w_pa & black_non_pawns))
        w_mg_thr += int(_ew_get(ew, use_ew, _EW_THREAT_PAWN_PUSH_MG, THREAT_PAWN_PUSH[0])) * c
        w_eg_thr += int(_ew_get(ew, use_ew, _EW_THREAT_PAWN_PUSH_EG, THREAT_PAWN_PUSH[1])) * c

    b_p1 = (bp_bb >> np.uint64(8)) & ~all_occ & ~np.uint64(0xFF)
    b_p2 = ((b_p1 & np.uint64(0xFF0000000000)) >> np.uint64(8)) & ~all_occ
    b_pt = ((b_p1 | b_p2) & ~white_pawn_attacks & b_safe)
    b_pa = ((b_pt & NOT_H_FILE) >> np.uint64(7)) | ((b_pt & NOT_A_FILE) >> np.uint64(9))
    if b_pa & white_non_pawns:
        c = int(count_bits(b_pa & white_non_pawns))
        b_mg_thr += int(_ew_get(ew, use_ew, _EW_THREAT_PAWN_PUSH_MG, THREAT_PAWN_PUSH[0])) * c
        b_eg_thr += int(_ew_get(ew, use_ew, _EW_THREAT_PAWN_PUSH_EG, THREAT_PAWN_PUSH[1])) * c

    if bq_bb != np.uint64(0) and (bq_bb & (bq_bb - np.uint64(1))) == np.uint64(0):
        bq_sq = int(get_lsb_index(bq_bb))
        ws = white_mobility_area & ~b_str
        w_koq = w_n_att & KNIGHT_ATTACKS[bq_sq] & ws
        if w_koq:
            c = int(count_bits(w_koq))
            w_mg_thr += int(_ew_get(ew, use_ew, _EW_THREAT_KOQ_MG, THREAT_KNIGHT_ON_QUEEN[0])) * c
            w_eg_thr += int(_ew_get(ew, use_ew, _EW_THREAT_KOQ_EG, THREAT_KNIGHT_ON_QUEEN[1])) * c
        wc = ws & white_attacks2
        wsoq = np.uint64(0)
        if (w_b_att & BISHOP_RAYS[bq_sq] & wc) != np.uint64(0):
            wsoq |= w_b_att & get_bishop_attacks(np.int8(bq_sq), all_occ) & wc
        if (w_r_att & ROOK_RAYS[bq_sq] & wc) != np.uint64(0):
            wsoq |= w_r_att & get_rook_attacks(np.int8(bq_sq), all_occ) & wc
        if wsoq:
            c = int(count_bits(wsoq))
            w_mg_thr += int(_ew_get(ew, use_ew, _EW_THREAT_SOQ_MG, THREAT_SLIDER_ON_QUEEN[0])) * c
            w_eg_thr += int(_ew_get(ew, use_ew, _EW_THREAT_SOQ_EG, THREAT_SLIDER_ON_QUEEN[1])) * c

    if wq_bb != np.uint64(0) and (wq_bb & (wq_bb - np.uint64(1))) == np.uint64(0):
        wq_sq = int(get_lsb_index(wq_bb))
        bs = black_mobility_area & ~w_str
        b_koq = b_n_att & KNIGHT_ATTACKS[wq_sq] & bs
        if b_koq:
            c = int(count_bits(b_koq))
            b_mg_thr += int(_ew_get(ew, use_ew, _EW_THREAT_KOQ_MG, THREAT_KNIGHT_ON_QUEEN[0])) * c
            b_eg_thr += int(_ew_get(ew, use_ew, _EW_THREAT_KOQ_EG, THREAT_KNIGHT_ON_QUEEN[1])) * c
        bc = bs & black_attacks2
        bsoq = np.uint64(0)
        if (b_b_att & BISHOP_RAYS[wq_sq] & bc) != np.uint64(0):
            bsoq |= b_b_att & get_bishop_attacks(np.int8(wq_sq), all_occ) & bc
        if (b_r_att & ROOK_RAYS[wq_sq] & bc) != np.uint64(0):
            bsoq |= b_r_att & get_rook_attacks(np.int8(wq_sq), all_occ) & bc
        if bsoq:
            c = int(count_bits(bsoq))
            b_mg_thr += int(_ew_get(ew, use_ew, _EW_THREAT_SOQ_MG, THREAT_SLIDER_ON_QUEEN[0])) * c
            b_eg_thr += int(_ew_get(ew, use_ew, _EW_THREAT_SOQ_EG, THREAT_SLIDER_ON_QUEEN[1])) * c

    # --- Passed Pawns ---
    mg_pass_r, eg_pass_r, passed_cnt = evaluate_passed_pawns(
        piece_bbs, occupancy_bbs, white_attacks, black_attacks,
        w_passed, b_passed, np.int8(white_king_sq), np.int8(black_king_sq), ew, use_ew,
    )
    mg_pass, eg_pass = int(mg_pass_r), int(eg_pass_r)

    # --- Split King Safety (Mine vs Opp) ---
    CAMP_W = np.uint64(0x000000FFFFFFFFFF)
    CAMP_B = np.uint64(0xFFFFFFFFFF000000)
    w_kf = white_king_sq % 8
    b_kf = black_king_sq % 8
    w_flank = KING_FLANKS[w_kf]
    b_flank = KING_FLANKS[b_kf]
    w_b1 = black_attacks & w_flank & CAMP_W
    w_flank_att = int(count_bits(w_b1)) + int(count_bits(w_b1 & black_attacks2))
    w_flank_def = int(count_bits(white_attacks & w_flank & CAMP_W))
    b_b1 = white_attacks & b_flank & CAMP_B
    b_flank_att = int(count_bits(b_b1)) + int(count_bits(b_b1 & white_attacks2))
    b_flank_def = int(count_bits(black_attacks & b_flank & CAMP_B))
    w_k_def = bool(w_n_att & KING_ATTACKS[white_king_sq])
    b_k_def = bool(b_n_att & KING_ATTACKS[black_king_sq])

    kd_thr = int(_ew_get(ew, use_ew, _EW_KD_THR, KING_DANGER_THRESHOLD))
    out_mg_num = int(_ew_get(ew, use_ew, _EW_OUT_MG_NUM, KING_DANGER_OUT_MG_NUM))
    out_eg_num = int(_ew_get(ew, use_ew, _EW_OUT_EG_NUM, KING_DANGER_OUT_EG_NUM))
    pawnless_mg = int(_ew_get(ew, use_ew, _EW_PAWNLESS_MG, PAWNLESS_FLANK[0]))
    pawnless_eg = int(_ew_get(ew, use_ew, _EW_PAWNLESS_EG, PAWNLESS_FLANK[1]))
    flank_att_mg = int(_ew_get(ew, use_ew, _EW_FLANK_ATT_MG, FLANK_ATTACKS[0]))
    flank_att_eg = int(_ew_get(ew, use_ew, _EW_FLANK_ATT_EG, FLANK_ATTACKS[1]))
    eg_safe_scale = int(_ew_get(ew, use_ew, _EW_EG_SAFE_SCALE, np.int32(EG_SAFETY_SCALE)))

    w_danger = int(_evaluate_king_attackers(
        np.int8(white_king_sq), 0, piece_bbs, occupancy_bbs, black_attacks, white_attacks, w_k_zone,
        np.int32(w_att_w), np.int32(w_att_cnt), np.int32(w_k_atts),
        b_n_att, b_b_att, b_r_att, b_q_att,
        white_attacks2, black_attacks2, w_q_att,
        np.int32(count_bits(pinned_white)),
        np.int32(w_flank_att), np.int32(w_flank_def),
        np.int32(-mg_mob_pure), np.int32(w_mg_shield), w_k_def, ew, use_ew,
    ))
    b_danger = int(_evaluate_king_attackers(
        np.int8(black_king_sq), 1, piece_bbs, occupancy_bbs, white_attacks, black_attacks, b_k_zone,
        np.int32(b_att_w), np.int32(b_att_cnt), np.int32(b_k_atts),
        w_n_att, w_b_att, w_r_att, w_q_att,
        black_attacks2, white_attacks2, b_q_att,
        np.int32(count_bits(pinned_black)),
        np.int32(b_flank_att), np.int32(b_flank_def),
        np.int32(mg_mob_pure), np.int32(b_mg_shield), b_k_def, ew, use_ew,
    ))

    w_pen_mg = (w_danger * w_danger * out_mg_num) // int(KING_DANGER_OUT_MG_DEN) if w_danger > kd_thr else 0
    w_pen_eg = (w_danger * out_eg_num) // int(KING_DANGER_OUT_EG_DEN) if w_danger > kd_thr else 0
    b_pen_mg = (b_danger * b_danger * out_mg_num) // int(KING_DANGER_OUT_MG_DEN) if b_danger > kd_thr else 0
    b_pen_eg = (b_danger * out_eg_num) // int(KING_DANGER_OUT_EG_DEN) if b_danger > kd_thr else 0

    w_extra_mg = flank_att_mg * w_flank_att + (pawnless_mg if ((wp_bb | bp_bb) & w_flank) == np.uint64(0) else 0)
    w_extra_eg = flank_att_eg * w_flank_att + (pawnless_eg if ((wp_bb | bp_bb) & w_flank) == np.uint64(0) else 0)
    b_extra_mg = flank_att_mg * b_flank_att + (pawnless_mg if ((wp_bb | bp_bb) & b_flank) == np.uint64(0) else 0)
    b_extra_eg = flank_att_eg * b_flank_att + (pawnless_eg if ((wp_bb | bp_bb) & b_flank) == np.uint64(0) else 0)

    w_kp_prox_eg = 0
    if wp_bb != 0:
        md = 1 if (wp_bb & KING_ATTACKS[white_king_sq]) != 0 else min(
            int(CHEBYSHEV_DISTANCE[white_king_sq, sq])
            for sq in range(64) if (int(wp_bb) >> sq) & 1
        )
        w_kp_prox_eg = int(KING_PAWN_DIST_PENALTY_EG) * md
    b_kp_prox_eg = 0
    if bp_bb != 0:
        md = 1 if (bp_bb & KING_ATTACKS[black_king_sq]) != 0 else min(
            int(CHEBYSHEV_DISTANCE[black_king_sq, sq])
            for sq in range(64) if (int(bp_bb) >> sq) & 1
        )
        b_kp_prox_eg = int(KING_PAWN_DIST_PENALTY_EG) * md

    w_ks_mg = int(w_mg_shield) + w_extra_mg - w_pen_mg
    w_ks_eg = (int(w_eg_shield) + w_extra_eg - w_pen_eg) * (eg_safe_scale / 100.0) + w_kp_prox_eg
    b_ks_mg = int(b_mg_shield) + b_extra_mg - b_pen_mg
    b_ks_eg = (int(b_eg_shield) + b_extra_eg - b_pen_eg) * (eg_safe_scale / 100.0) + b_kp_prox_eg

    # --- Coordination, Space, Initiative, Scale Factor ---
    piece_counts_tup = (cnt_0, cnt_1, cnt_2, cnt_3, cnt_4, 1, cnt_6, cnt_7, cnt_8, cnt_9, cnt_10, 1)
    mg_coord_r, eg_coord_r = evaluate_piece_coordination(piece_bbs, piece_counts_tup)
    mg_coord, eg_coord = int(mg_coord_r), int(eg_coord_r)

    space_thr = int(_ew_get(ew, use_ew, _EW_SPACE_THR, SPACE_THRESHOLD))
    mg_space = 0
    if npm >= space_thr:
        w_space_mask = np.uint64(0x000000003C3C3C00)
        b_space_mask = np.uint64(0x003C3C3C00000000)
        w_sf = w_space_mask & ~wp_bb & ~black_pawn_attacks
        b_sf = b_space_mask & ~bp_bb & ~white_pawn_attacks
        wb = wp_bb | (wp_bb >> np.uint64(8))
        wb |= wb >> np.uint64(16)
        bb_sp = bp_bb | (bp_bb << np.uint64(8))
        bb_sp |= bb_sp << np.uint64(16)
        wb_cnt = int(count_bits(w_sf)) + int(count_bits(wb & w_sf & ~black_attacks))
        bb_cnt = int(count_bits(b_sf)) + int(count_bits(bb_sp & b_sf & ~white_attacks))
        ww = cnt_0 + cnt_1 + cnt_2 + cnt_3 + cnt_4
        bw = cnt_6 + cnt_7 + cnt_8 + cnt_9 + cnt_10
        sb_div = int(_ew_get(ew, use_ew, _EW_SPACE_BONUS_DIV, SPACE_BONUS_DIVISOR))
        ss_div = int(_ew_get(ew, use_ew, _EW_SPACE_SCALE_DIV, SPACE_SCALE_DIVISOR))
        s_div = max(1, sb_div * ss_div)
        mg_space = (wb_cnt * ww * ww) // s_div - (bb_cnt * bw * bw) // s_div

    mg_pre_init = (
        mg_mat + mg_pst + mg_imb + mg_pawn_s + mg_pass
        + (w_ks_mg - b_ks_mg) + mg_coord + mg_mob + mg_out + (w_mg_thr - b_mg_thr) + mg_space
    )
    eg_ks_int = int(_trunc_div(np.int32((int(w_eg_shield) + w_extra_eg - w_pen_eg - (int(b_eg_shield) + b_extra_eg - b_pen_eg)) * eg_safe_scale), np.int32(100))) + w_kp_prox_eg - b_kp_prox_eg
    eg_pre_init = (
        eg_mat + eg_pst + eg_imb + eg_pawn_s + eg_pass
        + eg_ks_int + eg_coord + eg_mob + eg_out + (w_eg_thr - b_eg_thr)
    )
    mg_init_r, eg_init_r = _compute_initiative(
        np.int32(mg_pre_init), np.int32(eg_pre_init), piece_bbs, passed_cnt,
        np.int8(white_king_sq), np.int8(black_king_sq),
    )
    mg_init, eg_init = int(mg_init_r), int(eg_init_r)
    eg_total_for_sf = eg_pre_init + eg_init
    sf = int(get_endgame_scale_factor_with_counts(
        piece_bbs, occupancy_bbs, game_state, np.int32(phase), np.int32(eg_total_for_sf),
        cnt_0, cnt_1, cnt_2, cnt_3, cnt_4, cnt_6, cnt_7, cnt_8, cnt_9, cnt_10,
        np.int8(white_king_sq), np.int8(black_king_sq),
    ))

    out["material"] = p_sign * _taper_float(mg_mat, eg_mat, phase, sf)
    out["pst"] = p_sign * _taper_float(mg_pst, eg_pst, phase, sf)
    out["imbalance"] = p_sign * _taper_float(mg_imb, eg_imb, phase, sf)
    out["pawns"] = p_sign * _taper_float(mg_pawn_s, eg_pawn_s, phase, sf)
    out["passed_pawns"] = p_sign * _taper_float(mg_pass, eg_pass, phase, sf)
    out["mobility"] = p_sign * _taper_float(mg_mob, eg_mob, phase, sf)
    out["coordination"] = p_sign * _taper_float(mg_coord, eg_coord, phase, sf)
    out["outpost"] = p_sign * _taper_float(mg_out, eg_out, phase, sf)
    out["space"] = p_sign * _taper_float(mg_space, 0.0, phase, sf)
    out["initiative"] = p_sign * _taper_float(mg_init, eg_init, phase, sf)

    if persp == WHITE:
        out["king_safety_mine"] = _taper_float(w_ks_mg, w_ks_eg, phase, sf)
        out["king_safety_opp"] = _taper_float(-b_ks_mg, -b_ks_eg, phase, sf)
        out["threats_mine"] = _taper_float(w_mg_thr, w_eg_thr, phase, sf)
        out["threats_opp"] = _taper_float(-b_mg_thr, -b_eg_thr, phase, sf)
    else:
        out["king_safety_mine"] = _taper_float(b_ks_mg, b_ks_eg, phase, sf)
        out["king_safety_opp"] = _taper_float(-w_ks_mg, -w_ks_eg, phase, sf)
        out["threats_mine"] = _taper_float(b_mg_thr, b_eg_thr, phase, sf)
        out["threats_opp"] = _taper_float(-w_mg_thr, -w_eg_thr, phase, sf)

    tempo = int(_ew_get(ew, use_ew, _EW_TEMPO, TEMPO_BONUS))
    out["tempo"] = float(tempo if stm == persp else -tempo)
    out["total"] = exact_persp
    other_sum = sum(out[k] for k in ADDITIVE_TERM_KEYS if k != "taper_rounding")
    out["taper_rounding"] = exact_persp - other_sum
    return out


def compute_move_concept_delta(piece_bbs, occupancy_bbs, game_state, move: int, search_context=None) -> dict[str, float]:
    """Compute Δc_m = c_p(s') - c_p(s) in the original side-to-move's perspective."""
    mover_side = int(game_state[0])
    before = evaluate_breakdown(piece_bbs, occupancy_bbs, game_state, search_context=search_context, perspective=mover_side)
    unmake_info = make_move(piece_bbs, occupancy_bbs, game_state, np.uint16(move))
    try:
        after = evaluate_breakdown(piece_bbs, occupancy_bbs, game_state, search_context=search_context, perspective=mover_side)
    finally:
        unmake_move(piece_bbs, occupancy_bbs, game_state, np.uint16(move), unmake_info)
    return {k: after[k] - before[k] for k in CONCEPT_KEYS}
