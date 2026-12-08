# chess_engine/classical/evaluation.py

import numba
import numpy as np

import chess_engine.classical.constants as _classical_constants
from chess_engine.classical.constants import *
from chess_engine.classical.engine_types import (
    create_default_search_context, search_context_type,
    piece_bbs_signature, occupancy_bbs_signature, game_state_signature,
)
from tune_eval_match.eval_weights import default_eval_weights
from chess_engine.classical.endgame import (
    get_endgame_scale_factor_with_counts,
    evaluate_special_endgame_with_material,
)

from chess_engine.classical.bitboard_utils import (
    get_lsb_index, count_bits, WHITE_KING_ZONES, BLACK_KING_ZONES,
    FILE_MASKS, SQUARES_BETWEEN, ROOK_RAYS, BISHOP_RAYS, LINE_BB,
)
from chess_engine.classical.move_generator import (
    get_bishop_attacks, get_rook_attacks, get_queen_attacks, KNIGHT_ATTACKS, KING_ATTACKS,
    get_pinned_pieces
)
from chess_engine.classical.pawns import (
    NOT_A_FILE, NOT_H_FILE, CENTER_FILES, CHEBYSHEV_DISTANCE, MANHATTAN_DISTANCE,
    WHITE_PASSED_PAWN_MASKS, BLACK_PASSED_PAWN_MASKS,
    WHITE_FORWARD_FILE_MASKS, BLACK_FORWARD_FILE_MASKS,
    PHALANX_MASK, WHITE_SUPPORT_MASK, BLACK_SUPPORT_MASK,
    evaluate_pawn_structure, evaluate_pawn_structure_cached,
    evaluate_piece_coordination
)
from chess_engine.classical.material import compute_imbalance, probe_material_table, _trunc_div

# Runtime HCE weight indices (must match tune_eval_match.eval_weights)
_EW_TEMPO = 0
_EW_SC_Q = 1
_EW_SC_R = 2
_EW_SC_B = 3
_EW_SC_N = 4
_EW_KD_WEAK = 5
_EW_KD_UNSAFE = 6
_EW_KD_BLOCK = 7
_EW_KD_ATT = 8
_EW_KD_NOQ = 9
_EW_KD_NDEF = 10
_EW_KD_OFF = 11
_EW_KD_THR = 12
# A1+A2
_EW_FLANK_ATT_NUM = 13
_EW_FLANK_DEF_MULT = 14
_EW_SHELTER_FB_NUM = 15
_EW_PAWNLESS_MG = 16
_EW_PAWNLESS_EG = 17
_EW_FLANK_ATT_MG = 18
_EW_OUT_MG_NUM = 19
_EW_OUT_EG_NUM = 20
_EW_EG_SAFE_SCALE = 21  # 100 == 1.0
# Passed (26..35)
_EW_PASS_SAFE_NONE = 26
_EW_PASS_SAFE_EDGE = 27
_EW_PASS_SAFE_BLOCK = 28
_EW_PASS_SUPPORT = 29
_EW_PASS_DYN_MULT = 30
_EW_PASS_DYN_OFF = 31
_EW_PASS_PROX_ENEMY = 32
_EW_PASS_PROX_FRIEND = 33
_EW_PASS_FILE_MG = 34
_EW_PASS_FILE_EG = 35
# Material N/B/R/Q (36..43)
_EW_MAT_N_MG = 36
_EW_MAT_N_EG = 37
_EW_MAT_B_MG = 38
_EW_MAT_B_EG = 39
_EW_MAT_R_MG = 40
_EW_MAT_R_EG = 41
_EW_MAT_Q_MG = 42
_EW_MAT_Q_EG = 43
# Passed rank 3..6 MG/EG
_EW_PASS_R3_MG = 46
_EW_PASS_R3_EG = 47
_EW_PASS_R4_MG = 48
_EW_PASS_R4_EG = 49
_EW_PASS_R5_MG = 50
_EW_PASS_R5_EG = 51
_EW_PASS_R6_MG = 52
_EW_PASS_R6_EG = 53
# Extended King Safety, Space, Imbalance Divisor (54..63)
_EW_KAW_N = 54
_EW_KAW_B = 55
_EW_KAW_R = 56
_EW_KAW_Q = 57
_EW_KD_NOQ_ROOKLESS = 58
_EW_FLANK_ATT_EG = 59
_EW_SPACE_THR = 60
_EW_SPACE_BONUS_DIV = 61
_EW_SPACE_SCALE_DIV = 62
# Threats (64..97)
_EW_THREAT_SAFE_PAWN_MG = 64
_EW_THREAT_SAFE_PAWN_EG = 65
_EW_THREAT_KOQ_MG = 66
_EW_THREAT_KOQ_EG = 67
_EW_THREAT_SOQ_MG = 68
_EW_THREAT_SOQ_EG = 69
_EW_THREAT_BY_MINOR_BASE = 70
_EW_THREAT_BY_ROOK_BASE = 80
_EW_THREAT_BY_KING_MG = 90
_EW_THREAT_BY_KING_EG = 91
_EW_THREAT_HANGING_MG = 92
_EW_THREAT_HANGING_EG = 93
_EW_THREAT_RESTRICTED_MG = 94
_EW_THREAT_RESTRICTED_EG = 95
_EW_THREAT_PAWN_PUSH_MG = 96
_EW_THREAT_PAWN_PUSH_EG = 97
# Endgame
_EW_UNSTOPPABLE_PAWN = 98


# Runtime default weights (match-SPSA baseline, 512 bytes <= 1 MB Numba limit)
DEFAULT_EVAL_WEIGHTS = np.ascontiguousarray(default_eval_weights(_classical_constants), dtype=np.int32)
_DEFAULT_EVAL_CTX = None


@numba.njit(cache=True, inline="always")
def _phase_limits_from_material(mat_n_mg, mat_b_mg, mat_r_mg, mat_q_mg):
    """Derive SF11 npm taper limits from the active MG material scale."""
    midgame_limit = np.int32(2 * (
        2 * mat_n_mg + 2 * mat_b_mg + 2 * mat_r_mg + mat_q_mg
    ))
    endgame_limit = np.int32(
        (midgame_limit * PHASE_ENDGAME_RATIO_NUM + PHASE_ENDGAME_RATIO_DEN // 2)
        // PHASE_ENDGAME_RATIO_DEN
    )
    return midgame_limit, endgame_limit


@numba.njit(cache=True, inline="always")
def _passed_rank_bonus(rel_rank, ew):
    """MG/EG base bonus for relative rank; ranks 3-6 runtime-tunable."""
    if rel_rank == 3:
        return ew[_EW_PASS_R3_MG], ew[_EW_PASS_R3_EG]
    if rel_rank == 4:
        return ew[_EW_PASS_R4_MG], ew[_EW_PASS_R4_EG]
    if rel_rank == 5:
        return ew[_EW_PASS_R5_MG], ew[_EW_PASS_R5_EG]
    if rel_rank == 6:
        return ew[_EW_PASS_R6_MG], ew[_EW_PASS_R6_EG]
    return PASSED_PAWN_BONUS[rel_rank, 0], PASSED_PAWN_BONUS[rel_rank, 1]


@numba.njit(cache=True, boundscheck=False, fastmath=True, inline='always')
def evaluate_passed_pawns(piece_bbs, occupancy_bbs, white_attacks, black_attacks,
                          w_passed, b_passed,
                          white_king_sq, black_king_sq, ew):
    """Evaluates passed pawns and candidate passed pawns dynamically via runtime ew."""
    passed_count = count_bits(w_passed) + count_bits(b_passed)
    path_none = ew[_EW_PASS_SAFE_NONE]
    path_edge = ew[_EW_PASS_SAFE_EDGE]
    path_block = ew[_EW_PASS_SAFE_BLOCK]
    path_sup = ew[_EW_PASS_SUPPORT]
    dyn_mult = ew[_EW_PASS_DYN_MULT]
    dyn_off = ew[_EW_PASS_DYN_OFF]
    prox_en = ew[_EW_PASS_PROX_ENEMY]
    prox_fr = ew[_EW_PASS_PROX_FRIEND]
    file_mg = ew[_EW_PASS_FILE_MG]
    file_eg = ew[_EW_PASS_FILE_EG]

    all_pieces = occupancy_bbs[2]
    white_pawns = piece_bbs[0]
    black_pawns = piece_bbs[6]
    all_pawns = white_pawns | black_pawns
    white_rq = piece_bbs[3] | piece_bbs[4]
    black_rq = piece_bbs[9] | piece_bbs[10]

    w_mg = np.int32(0)
    w_eg = np.int32(0)
    b_mg = np.int32(0)
    b_eg = np.int32(0)

    for side in range(2):
        is_white = side == 0
        passed_bb = w_passed if is_white else b_passed
        friendly_pawns = white_pawns if is_white else black_pawns
        enemy_pawns = black_pawns if is_white else white_pawns
        friendly_rq = white_rq if is_white else black_rq
        enemy_rq = black_rq if is_white else white_rq
        friendly_attacks = white_attacks if is_white else black_attacks
        enemy_attacks = black_attacks if is_white else white_attacks
        friendly_king_sq = white_king_sq if is_white else black_king_sq
        enemy_king_sq = black_king_sq if is_white else white_king_sq

        mg = np.int32(0)
        eg = np.int32(0)
        temp = passed_bb
        while temp:
            sq = get_lsb_index(temp)
            rank = sq >> 3
            rel_rank = rank if is_white else (7 - rank)
            file_idx = sq & 7

            p_bonus_mg, p_bonus_eg = _passed_rank_bonus(rel_rank, ew)
            block_sq = (sq + 8) if is_white else (sq - 8)
            block_mask = BB_SQUARES[block_sq]
            is_blocked = (all_pieces & block_mask) != 0

            if rel_rank > 2:
                w = np.int32(dyn_mult * rel_rank + dyn_off)
                dist_friendly = min(CHEBYSHEV_DISTANCE[friendly_king_sq, block_sq], KING_PROXIMITY_MAX_DIST)
                dist_enemy = min(CHEBYSHEV_DISTANCE[enemy_king_sq, block_sq], KING_PROXIMITY_MAX_DIST)
                proximity_bonus = ((dist_enemy * prox_en) // KING_PROX_ENEMY_DIV - dist_friendly * prox_fr) * w

                stop_rank = 7 if is_white else 0
                if (block_sq >> 3) != stop_rank:
                    block_sq_2nd = (block_sq + 8) if is_white else (block_sq - 8)
                    dist_friendly_2nd = min(CHEBYSHEV_DISTANCE[friendly_king_sq, block_sq_2nd], KING_PROXIMITY_MAX_DIST)
                    proximity_bonus -= dist_friendly_2nd * w

                proximity_bonus = max(KING_PROX_MIN_BONUS, min(KING_PROX_MAX_BONUS, proximity_bonus))
                p_bonus_eg += proximity_bonus

                if not is_blocked:
                    behind_mask = BLACK_FORWARD_FILE_MASKS[sq] if is_white else WHITE_FORWARD_FILE_MASKS[sq]
                    enemy_rq_behind = (enemy_rq & behind_mask) != 0
                    unsafe_squares = WHITE_PASSED_PAWN_MASKS[sq] if is_white else BLACK_PASSED_PAWN_MASKS[sq]
                    if not enemy_rq_behind:
                        unsafe_squares &= enemy_attacks

                    squares_to_queen = WHITE_FORWARD_FILE_MASKS[sq] if is_white else BLACK_FORWARD_FILE_MASKS[sq]
                    if unsafe_squares == np.uint64(0):
                        k = path_none
                    elif (unsafe_squares & squares_to_queen) == np.uint64(0):
                        k = path_edge
                    elif (unsafe_squares & block_mask) == np.uint64(0):
                        k = path_block
                    else:
                        k = np.int32(0)

                    our_rq_behind = (friendly_rq & behind_mask) != 0
                    block_defended = (friendly_attacks & block_mask) != 0
                    if our_rq_behind or block_defended:
                        k += path_sup

                    dynamic_bonus = k * w
                    p_bonus_mg += dynamic_bonus
                    p_bonus_eg += dynamic_bonus

            support_mask = WHITE_SUPPORT_MASK[sq] if is_white else BLACK_SUPPORT_MASK[sq]
            if (friendly_pawns & PHALANX_MASK[sq]) != np.uint64(0):
                p_bonus_mg += PASSED_PHALANX_BONUS[rel_rank]
                p_bonus_eg += PASSED_PHALANX_BONUS[rel_rank]
            elif (friendly_pawns & support_mask) != np.uint64(0):
                p_bonus_mg += PASSED_CONNECTED_BONUS[rel_rank]
                p_bonus_eg += PASSED_CONNECTED_BONUS[rel_rank]

            if rel_rank < 7:
                next_sq = block_sq
                next_mask = WHITE_PASSED_PAWN_MASKS[next_sq] if is_white else BLACK_PASSED_PAWN_MASKS[next_sq]
                next_passed = (enemy_pawns & next_mask) == np.uint64(0)
                any_pawn_ahead = (all_pawns & BB_SQUARES[next_sq]) != np.uint64(0)
                if not next_passed or any_pawn_ahead:
                    p_bonus_mg = _trunc_div(p_bonus_mg, CANDIDATE_PASSER_DIVISOR)
                    p_bonus_eg = _trunc_div(p_bonus_eg, CANDIDATE_PASSER_DIVISOR)

            edge_dist = np.int32(min(file_idx, 7 - file_idx))
            p_bonus_mg -= file_mg * edge_dist
            p_bonus_eg -= file_eg * edge_dist

            mg += p_bonus_mg
            eg += p_bonus_eg
            temp &= temp - np.uint64(1)

        if is_white:
            w_mg = mg
            w_eg = eg
        else:
            b_mg = mg
            b_eg = eg

    return np.int32(w_mg - b_mg), np.int32(w_eg - b_eg), passed_count


@numba.njit(cache=True, inline="always")
def _side_king_pawn_prox(pawns_bb, king_sq):
    if pawns_bb == 0:
        return np.int32(0)
    if (pawns_bb & KING_ATTACKS[king_sq]) != 0:
        return np.int32(KING_PAWN_DIST_PENALTY_EG)
    min_dist = 8
    temp = pawns_bb
    while temp:
        dist = CHEBYSHEV_DISTANCE[king_sq, get_lsb_index(temp)]
        if dist < min_dist:
            min_dist = dist
        temp &= temp - np.uint64(1)
    return np.int32(KING_PAWN_DIST_PENALTY_EG * min_dist)


@numba.njit(cache=True, boundscheck=False, fastmath=True, inline='always')
def _evaluate_attacks_mobility_threats_ew(
    piece_bbs, occupancy_bbs, white_king_sq, black_king_sq,
    white_pawn_attacks_span, black_pawn_attacks_span, castling_rights, ew
):
    kaw_n = ew[_EW_KAW_N]
    kaw_b = ew[_EW_KAW_B]
    kaw_r = ew[_EW_KAW_R]
    kaw_q = ew[_EW_KAW_Q]

    (wp_bb, wn_bb, wb_bb, wr_bb, wq_bb, wk_bb,
     bp_bb, bn_bb, bb_bb, br_bb, bq_bb, bk_bb) = piece_bbs

    white_occupancy = occupancy_bbs[0]
    black_occupancy = occupancy_bbs[1]
    all_occupancy = occupancy_bbs[2]

    # --- Pawn Attacks ---
    w_pa_left = (wp_bb & NOT_A_FILE) << np.uint64(7)
    w_pa_right = (wp_bb & NOT_H_FILE) << np.uint64(9)
    white_pawn_attacks = w_pa_left | w_pa_right
    b_pa_left = (bp_bb & NOT_H_FILE) >> np.uint64(7)
    b_pa_right = (bp_bb & NOT_A_FILE) >> np.uint64(9)
    black_pawn_attacks = b_pa_left | b_pa_right

    WHITE_OUTPOST_RANKS = np.uint64(0x0000FFFFFF000000)
    BLACK_OUTPOST_RANKS = np.uint64(0x000000FFFFFF0000)
    white_outposts = WHITE_OUTPOST_RANKS & white_pawn_attacks & ~black_pawn_attacks_span
    black_outposts = BLACK_OUTPOST_RANKS & black_pawn_attacks & ~white_pawn_attacks_span

    bishop_xray_occ = all_occupancy ^ wq_bb ^ bq_bb
    white_rook_xray_occ = bishop_xray_occ ^ wr_bb
    black_rook_xray_occ = bishop_xray_occ ^ br_bb
    q_all_bb = wq_bb | bq_bb
    all_pawns = wp_bb | bp_bb

    white_attacks_init = white_pawn_attacks | KING_ATTACKS[white_king_sq]
    black_attacks_init = black_pawn_attacks | KING_ATTACKS[black_king_sq]

    LOW_RANKS_WHITE = np.uint64(0x0000000000FFFF00)
    LOW_RANKS_BLACK = np.uint64(0x00FFFF0000000000)
    all_occ_shr8 = all_occupancy >> np.uint64(8)
    all_occ_shl8 = all_occupancy << np.uint64(8)
    white_blocked_low = wp_bb & (all_occ_shr8 | LOW_RANKS_WHITE)
    black_blocked_low = bp_bb & (all_occ_shl8 | LOW_RANKS_BLACK)

    pinned_white = get_pinned_pieces(piece_bbs, occupancy_bbs, 0)
    pinned_black = get_pinned_pieces(piece_bbs, occupancy_bbs, 1)

    white_mobility_area = ~(black_pawn_attacks | white_blocked_low | wq_bb | wk_bb | pinned_white)
    black_mobility_area = ~(white_pawn_attacks | black_blocked_low | bq_bb | bk_bb | pinned_black)

    white_double_pawn = w_pa_left & w_pa_right
    white_attacks2_init = white_double_pawn | (KING_ATTACKS[white_king_sq] & white_pawn_attacks)
    black_double_pawn = b_pa_left & b_pa_right
    black_attacks2_init = black_double_pawn | (KING_ATTACKS[black_king_sq] & black_pawn_attacks)

    white_king_adjacent = KING_ATTACKS[white_king_sq]
    black_king_adjacent = KING_ATTACKS[black_king_sq]
    white_king_zone = WHITE_KING_ZONES[white_king_sq] & ~white_double_pawn
    black_king_zone = BLACK_KING_ZONES[black_king_sq] & ~black_double_pawn

    has_king_protector = (KING_PROTECTOR[0] != 0) or (KING_PROTECTOR[1] != 0)
    w_blocked_center = count_bits(wp_bb & all_occ_shr8 & CENTER_FILES) if wb_bb else 0
    b_blocked_center = count_bits(bp_bb & all_occ_shl8 & CENTER_FILES) if bb_bb else 0

    CENTER_SQUARES = np.uint64(0x0000001818000000)
    LONG_DIAGONALS_NON_CENTER = np.uint64(0x8142240000244281)

    white_attacks = np.uint64(0)
    white_attacks2 = np.uint64(0)
    white_knight_attacks = np.uint64(0)
    white_bishop_attacks = np.uint64(0)
    white_rook_attacks = np.uint64(0)
    white_queen_attacks = np.uint64(0)
    black_attacks = np.uint64(0)
    black_attacks2 = np.uint64(0)
    black_knight_attacks = np.uint64(0)
    black_bishop_attacks = np.uint64(0)
    black_rook_attacks = np.uint64(0)
    black_queen_attacks = np.uint64(0)
    b_cnt_delta = np.int32(0)
    b_attacker_weight = np.int32(0)
    b_king_attacks_count = np.int32(0)
    w_cnt_delta = np.int32(0)
    w_attacker_weight = np.int32(0)
    w_king_attacks_count = np.int32(0)
    w_mg_mob = np.int32(0)
    w_eg_mob = np.int32(0)
    w_mg_mob_pure = np.int32(0)
    w_mg_out = np.int32(0)
    w_eg_out = np.int32(0)
    b_mg_mob = np.int32(0)
    b_eg_mob = np.int32(0)
    b_mg_mob_pure = np.int32(0)
    b_mg_out = np.int32(0)
    b_eg_out = np.int32(0)

    for side in range(2):
        is_white = side == 0
        kn_bb = wn_bb if is_white else bn_bb
        bi_bb = wb_bb if is_white else bb_bb
        rk_bb = wr_bb if is_white else br_bb
        qn_bb = wq_bb if is_white else bq_bb
        own_pawns = wp_bb if is_white else bp_bb
        own_occ = white_occupancy if is_white else black_occupancy
        rook_xray_occ = white_rook_xray_occ if is_white else black_rook_xray_occ
        own_king_sq = white_king_sq if is_white else black_king_sq
        enemy_king_zone = black_king_zone if is_white else white_king_zone
        enemy_king_adjacent = black_king_adjacent if is_white else white_king_adjacent
        own_pinned = pinned_white if is_white else pinned_black
        own_mobility_area = white_mobility_area if is_white else black_mobility_area
        own_outposts = white_outposts if is_white else black_outposts
        own_attacks = white_attacks_init if is_white else black_attacks_init
        own_attacks2 = white_attacks2_init if is_white else black_attacks2_init
        enemy_r_bb = br_bb if is_white else wr_bb
        enemy_b_bb = bb_bb if is_white else wb_bb
        blocked_center_count = w_blocked_center if is_white else b_blocked_center
        cr_side_mask = np.uint8(3) if is_white else np.uint8(12)

        kn_att = np.uint64(0)
        bi_att = np.uint64(0)
        rk_att = np.uint64(0)
        qn_att = np.uint64(0)

        mg_mob = np.int32(0)
        eg_mob = np.int32(0)
        mg_mob_pure = np.int32(0)
        mg_out = np.int32(0)
        eg_out = np.int32(0)
        en_att_cnt = np.int32(0)
        en_att_wt = np.int32(0)
        en_king_att_cnt = np.int32(0)

        # Knights
        temp_bb = kn_bb
        while temp_bb:
            sq = get_lsb_index(temp_bb)
            att = KNIGHT_ATTACKS[sq]
            if own_pinned & BB_SQUARES[sq]:
                att = np.uint64(0)
            own_attacks2 |= (own_attacks & att)
            own_attacks |= att
            kn_att |= att
            clamped = min(count_bits(att & own_mobility_area), 8)
            mg_mob += KNIGHT_MOBILITY_BONUS[clamped, 0]
            eg_mob += KNIGHT_MOBILITY_BONUS[clamped, 1]
            mg_mob_pure += KNIGHT_MOBILITY_BONUS[clamped, 0]

            if has_king_protector:
                kp_dist = CHEBYSHEV_DISTANCE[sq, own_king_sq]
                mg_mob -= KING_PROTECTOR[0] * kp_dist
                eg_mob -= KING_PROTECTOR[1] * kp_dist

            if (sq < 56) if is_white else (sq >= 8):
                ahead_sq = (sq + 8) if is_white else (sq - 8)
                if (all_pawns & BB_SQUARES[ahead_sq]) != np.uint64(0):
                    mg_mob += MINOR_BEHIND_PAWN[0]
                    eg_mob += MINOR_BEHIND_PAWN[1]

            if att & enemy_king_zone:
                en_att_cnt += 1
                en_att_wt += kaw_n
                en_king_att_cnt += count_bits(att & enemy_king_adjacent)

            if (BB_SQUARES[sq] & own_outposts) != np.uint64(0):
                rel_rank = (sq // 8) if is_white else (7 - (sq // 8))
                mg_out += OUTPOST_BONUS_KNIGHT[rel_rank, 0]
                eg_out += OUTPOST_BONUS_KNIGHT[rel_rank, 1]
            elif (att & own_outposts & ~own_occ) != np.uint64(0):
                mg_out += REACHABLE_OUTPOST_BONUS[0]
                eg_out += REACHABLE_OUTPOST_BONUS[1]

            temp_bb &= temp_bb - np.uint64(1)

        # Bishops
        if bi_bb:
            bp_mult = np.int32(1) + BISHOP_PAWNS_CENTER_BLOCKED_FACTOR * blocked_center_count
            temp_bb = bi_bb
            while temp_bb:
                sq = get_lsb_index(temp_bb)
                att = get_bishop_attacks(sq, bishop_xray_occ)
                sq_bb = BB_SQUARES[sq]
                if own_pinned & sq_bb:
                    att &= LINE_BB[own_king_sq, sq]
                own_attacks2 |= (own_attacks & att)
                own_attacks |= att
                bi_att |= att
                clamped = min(count_bits(att & own_mobility_area), 13)
                mg_mob += BISHOP_MOBILITY_BONUS[clamped, 0]
                eg_mob += BISHOP_MOBILITY_BONUS[clamped, 1]
                mg_mob_pure += BISHOP_MOBILITY_BONUS[clamped, 0]

                if has_king_protector:
                    kp_dist = CHEBYSHEV_DISTANCE[sq, own_king_sq]
                    mg_mob -= KING_PROTECTOR[0] * kp_dist
                    eg_mob -= KING_PROTECTOR[1] * kp_dist

                if (sq < 56) if is_white else (sq >= 8):
                    ahead_sq = (sq + 8) if is_white else (sq - 8)
                    if (all_pawns & BB_SQUARES[ahead_sq]) != np.uint64(0):
                        mg_mob += MINOR_BEHIND_PAWN[0]
                        eg_mob += MINOR_BEHIND_PAWN[1]

                bishop_color_mask = DARK_SQUARES if (sq_bb & DARK_SQUARES) != np.uint64(0) else LIGHT_SQUARES
                same_color_pawns = count_bits(own_pawns & bishop_color_mask)
                mg_mob -= BISHOP_PAWNS_PENALTY[0] * same_color_pawns * bp_mult
                eg_mob -= BISHOP_PAWNS_PENALTY[1] * same_color_pawns * bp_mult

                if att & enemy_king_zone:
                    en_att_cnt += 1
                    en_att_wt += kaw_b
                    en_king_att_cnt += count_bits(att & enemy_king_adjacent)

                if (sq_bb & own_outposts) != np.uint64(0):
                    rel_rank = (sq >> 3) if is_white else (7 - (sq >> 3))
                    mg_out += OUTPOST_BONUS_BISHOP[rel_rank, 0]
                    eg_out += OUTPOST_BONUS_BISHOP[rel_rank, 1]

                if (sq_bb & LONG_DIAGONALS_NON_CENTER) != np.uint64(0):
                    bishop_center_attacks = get_bishop_attacks(sq, all_pawns) & CENTER_SQUARES
                    if (bishop_center_attacks & (bishop_center_attacks - np.uint64(1))) != np.uint64(0):
                        mg_mob += LONG_DIAGONAL_BISHOP[0]
                        eg_mob += LONG_DIAGONAL_BISHOP[1]

                temp_bb &= temp_bb - np.uint64(1)

        # Rooks
        temp_bb = rk_bb
        while temp_bb:
            sq = get_lsb_index(temp_bb)
            att = get_rook_attacks(sq, rook_xray_occ)
            sq_bb = BB_SQUARES[sq]
            if own_pinned & sq_bb:
                att &= LINE_BB[own_king_sq, sq]
            own_attacks2 |= (own_attacks & att)
            own_attacks |= att
            rk_att |= att
            moves = count_bits(att & own_mobility_area)
            clamped = min(moves, 14)
            mg_mob += ROOK_MOBILITY_BONUS[clamped, 0]
            eg_mob += ROOK_MOBILITY_BONUS[clamped, 1]
            mg_mob_pure += ROOK_MOBILITY_BONUS[clamped, 0]

            rook_file = sq % 8
            if moves <= 3 and (own_pawns & FILE_MASKS[rook_file]) != np.uint64(0):
                king_file = own_king_sq % 8
                if (king_file < 4) == (rook_file < king_file):
                    trap_factor = np.int32(1) if (castling_rights & cr_side_mask) != np.uint8(0) else np.int32(2)
                    mg_mob -= TRAPPED_ROOK[0] * trap_factor
                    eg_mob -= TRAPPED_ROOK[1] * trap_factor

            if q_all_bb & FILE_MASKS[rook_file]:
                mg_mob += ROOK_ON_QUEEN_FILE[0]
                eg_mob += ROOK_ON_QUEEN_FILE[1]

            if att & enemy_king_zone:
                en_att_cnt += 1
                en_att_wt += kaw_r
                en_king_att_cnt += count_bits(att & enemy_king_adjacent)

            temp_bb &= temp_bb - np.uint64(1)

        # Queens
        temp_bb = qn_bb
        while temp_bb:
            sq = get_lsb_index(temp_bb)
            att = get_queen_attacks(sq, all_occupancy)
            sq_bb = BB_SQUARES[sq]
            if own_pinned & sq_bb:
                att &= LINE_BB[own_king_sq, sq]
            own_attacks2 |= (own_attacks & att)
            own_attacks |= att
            qn_att |= att
            clamped = min(count_bits(att & own_mobility_area), 27)
            mg_mob += QUEEN_MOBILITY_BONUS[clamped, 0]
            eg_mob += QUEEN_MOBILITY_BONUS[clamped, 1]
            mg_mob_pure += QUEEN_MOBILITY_BONUS[clamped, 0]

            if att & enemy_king_zone:
                en_att_cnt += 1
                en_att_wt += kaw_q
                en_king_att_cnt += count_bits(att & enemy_king_adjacent)

            snipers = (ROOK_RAYS[sq] & enemy_r_bb) | (BISHOP_RAYS[sq] & enemy_b_bb)
            if snipers:
                occ_snipers = all_occupancy ^ snipers
                temp_snipers = snipers
                is_weak = False
                while temp_snipers and not is_weak:
                    sniper_sq = get_lsb_index(temp_snipers)
                    blockers_between = SQUARES_BETWEEN[sq, sniper_sq] & occ_snipers
                    if blockers_between != np.uint64(0) and (blockers_between & (blockers_between - np.uint64(1))) == np.uint64(0):
                        is_weak = True
                    temp_snipers &= temp_snipers - np.uint64(1)
                if is_weak:
                    mg_mob -= WEAK_QUEEN[0]
                    eg_mob -= WEAK_QUEEN[1]

            temp_bb &= temp_bb - np.uint64(1)

        if is_white:
            white_attacks = own_attacks
            white_attacks2 = own_attacks2
            white_knight_attacks = kn_att
            white_bishop_attacks = bi_att
            white_rook_attacks = rk_att
            white_queen_attacks = qn_att
            b_cnt_delta = en_att_cnt
            b_attacker_weight = en_att_wt
            b_king_attacks_count = en_king_att_cnt
            w_mg_mob = mg_mob
            w_eg_mob = eg_mob
            w_mg_mob_pure = mg_mob_pure
            w_mg_out = mg_out
            w_eg_out = eg_out
        else:
            black_attacks = own_attacks
            black_attacks2 = own_attacks2
            black_knight_attacks = kn_att
            black_bishop_attacks = bi_att
            black_rook_attacks = rk_att
            black_queen_attacks = qn_att
            w_cnt_delta = en_att_cnt
            w_attacker_weight = en_att_wt
            w_king_attacks_count = en_king_att_cnt
            b_mg_mob = mg_mob
            b_eg_mob = eg_mob
            b_mg_mob_pure = mg_mob_pure
            b_mg_out = mg_out
            b_eg_out = eg_out

    w_attacker_count = np.int32(count_bits(white_king_zone & black_pawn_attacks)) + w_cnt_delta
    b_attacker_count = np.int32(count_bits(black_king_zone & white_pawn_attacks)) + b_cnt_delta

    mg_mobility = np.int32(w_mg_mob - b_mg_mob)
    eg_mobility = np.int32(w_eg_mob - b_eg_mob)
    mg_mobility_pure = np.int32(w_mg_mob_pure - b_mg_mob_pure)
    mg_outpost = np.int32(w_mg_out - b_mg_out)
    eg_outpost = np.int32(w_eg_out - b_eg_out)

    # --- Threats Evaluation ---
    white_non_pawns = wn_bb | wb_bb | wr_bb | wq_bb
    black_non_pawns = bn_bb | bb_bb | br_bb | bq_bb
    all_white_pieces = wp_bb | white_non_pawns
    all_black_pieces = bp_bb | black_non_pawns

    white_strongly_protected = white_pawn_attacks | (white_attacks2 & ~black_attacks2)
    black_strongly_protected = black_pawn_attacks | (black_attacks2 & ~white_attacks2)
    white_weak = all_white_pieces & black_attacks & ~white_strongly_protected
    black_weak = all_black_pieces & white_attacks & ~black_strongly_protected

    white_safe = ~black_attacks | white_attacks
    black_safe = ~white_attacks | black_attacks
    restr_mg = ew[_EW_THREAT_RESTRICTED_MG]
    restr_eg = ew[_EW_THREAT_RESTRICTED_EG]

    w_mg_t = np.int32(0)
    w_eg_t = np.int32(0)
    b_mg_t = np.int32(0)
    b_eg_t = np.int32(0)

    for side in range(2):
        is_white = side == 0
        enemy_offset = 6 if is_white else 0
        own_pawns = wp_bb if is_white else bp_bb
        own_king_sq = white_king_sq if is_white else black_king_sq
        own_attacks = white_attacks if is_white else black_attacks
        own_attacks2 = white_attacks2 if is_white else black_attacks2
        own_kn_att = white_knight_attacks if is_white else black_knight_attacks
        own_bi_att = white_bishop_attacks if is_white else black_bishop_attacks
        own_rk_att = white_rook_attacks if is_white else black_rook_attacks
        own_mobility_area = white_mobility_area if is_white else black_mobility_area
        own_safe = white_safe if is_white else black_safe
        enemy_attacks = black_attacks if is_white else white_attacks
        enemy_pawn_attacks = black_pawn_attacks if is_white else white_pawn_attacks
        enemy_non_pawns = black_non_pawns if is_white else white_non_pawns
        enemy_strongly_protected = black_strongly_protected if is_white else white_strongly_protected
        enemy_weak = black_weak if is_white else white_weak
        enemy_q_bb = bq_bb if is_white else wq_bb

        mg_t = np.int32(0)
        eg_t = np.int32(0)

        # 1. ThreatBySafePawn
        safe_pawns = own_pawns & own_safe
        if is_white:
            safe_pa = ((safe_pawns & NOT_A_FILE) << np.uint64(7)) | ((safe_pawns & NOT_H_FILE) << np.uint64(9))
        else:
            safe_pa = ((safe_pawns & NOT_H_FILE) >> np.uint64(7)) | ((safe_pawns & NOT_A_FILE) >> np.uint64(9))
        sp_sq = safe_pa & enemy_non_pawns
        if sp_sq:
            c = count_bits(sp_sq)
            mg_t += ew[_EW_THREAT_SAFE_PAWN_MG] * c
            eg_t += ew[_EW_THREAT_SAFE_PAWN_EG] * c

        # 2. ThreatByMinor
        enemy_defended = enemy_non_pawns & enemy_strongly_protected
        minor_thr = (own_kn_att | own_bi_att) & (enemy_defended | enemy_weak)
        if minor_thr:
            for pt in range(5):
                inter = minor_thr & piece_bbs[enemy_offset + pt]
                if inter:
                    c = count_bits(inter)
                    mg_t += ew[_EW_THREAT_BY_MINOR_BASE + pt * 2] * c
                    eg_t += ew[_EW_THREAT_BY_MINOR_BASE + pt * 2 + 1] * c

        # 3. ThreatByRook
        rook_thr = own_rk_att & enemy_weak
        if rook_thr:
            for pt in range(5):
                inter = rook_thr & piece_bbs[enemy_offset + pt]
                if inter:
                    c = count_bits(inter)
                    mg_t += ew[_EW_THREAT_BY_ROOK_BASE + pt * 2] * c
                    eg_t += ew[_EW_THREAT_BY_ROOK_BASE + pt * 2 + 1] * c

        # 4. ThreatByKing
        if (KING_ATTACKS[own_king_sq] & enemy_weak) != np.uint64(0):
            mg_t += ew[_EW_THREAT_BY_KING_MG]
            eg_t += ew[_EW_THREAT_BY_KING_EG]

        # 5. Hanging
        hanging = enemy_weak & (~enemy_attacks | (enemy_non_pawns & own_attacks2))
        if hanging:
            c = count_bits(hanging)
            mg_t += ew[_EW_THREAT_HANGING_MG] * c
            eg_t += ew[_EW_THREAT_HANGING_EG] * c

        # 6. Restricted piece threat
        if restr_mg != 0 or restr_eg != 0:
            restricted = enemy_attacks & ~enemy_strongly_protected & own_attacks
            if restricted:
                c = count_bits(restricted)
                mg_t += restr_mg * c
                eg_t += restr_eg * c

        # 7. ThreatByPawnPush
        if is_white:
            p1 = (own_pawns << np.uint64(8)) & ~all_occupancy & ~np.uint64(0xFF00000000000000)
            p2 = ((p1 & np.uint64(0xFF0000)) << np.uint64(8)) & ~all_occupancy
            land = (p1 | p2) & ~enemy_pawn_attacks & own_safe
            pa = ((land & NOT_A_FILE) << np.uint64(7)) | ((land & NOT_H_FILE) << np.uint64(9))
        else:
            p1 = (own_pawns >> np.uint64(8)) & ~all_occupancy & ~np.uint64(0xFF)
            p2 = ((p1 & np.uint64(0xFF0000000000)) >> np.uint64(8)) & ~all_occupancy
            land = (p1 | p2) & ~enemy_pawn_attacks & own_safe
            pa = ((land & NOT_H_FILE) >> np.uint64(7)) | ((land & NOT_A_FILE) >> np.uint64(9))
        push_thr = pa & enemy_non_pawns
        if push_thr:
            c = count_bits(push_thr)
            mg_t += ew[_EW_THREAT_PAWN_PUSH_MG] * c
            eg_t += ew[_EW_THREAT_PAWN_PUSH_EG] * c

        # 8. KnightOnQueen & SliderOnQueen
        if enemy_q_bb != np.uint64(0) and (enemy_q_bb & (enemy_q_bb - np.uint64(1))) == np.uint64(0):
            eq_sq = get_lsb_index(enemy_q_bb)
            safe_q_thr = own_mobility_area & ~enemy_strongly_protected

            koq = own_kn_att & KNIGHT_ATTACKS[eq_sq] & safe_q_thr
            if koq != np.uint64(0):
                c = count_bits(koq)
                mg_t += ew[_EW_THREAT_KOQ_MG] * c
                eg_t += ew[_EW_THREAT_KOQ_EG] * c

            soq_cand = safe_q_thr & own_attacks2
            soq = np.uint64(0)
            if (own_bi_att & BISHOP_RAYS[eq_sq] & soq_cand) != np.uint64(0):
                soq |= own_bi_att & get_bishop_attacks(eq_sq, all_occupancy) & soq_cand
            if (own_rk_att & ROOK_RAYS[eq_sq] & soq_cand) != np.uint64(0):
                soq |= own_rk_att & get_rook_attacks(eq_sq, all_occupancy) & soq_cand
            if soq != np.uint64(0):
                c = count_bits(soq)
                mg_t += ew[_EW_THREAT_SOQ_MG] * c
                eg_t += ew[_EW_THREAT_SOQ_EG] * c

        if is_white:
            w_mg_t = mg_t
            w_eg_t = eg_t
        else:
            b_mg_t = mg_t
            b_eg_t = eg_t

    mg_threats = np.int32(w_mg_t - b_mg_t)
    eg_threats = np.int32(w_eg_t - b_eg_t)

    return (white_attacks, black_attacks, white_pawn_attacks, black_pawn_attacks,
            white_attacks2, black_attacks2, pinned_white, pinned_black,
            mg_mobility, eg_mobility, mg_threats, eg_threats, mg_outpost, eg_outpost,
            white_knight_attacks, white_bishop_attacks, white_rook_attacks, white_queen_attacks,
            black_knight_attacks, black_bishop_attacks, black_rook_attacks, black_queen_attacks,
            w_attacker_weight, w_attacker_count, w_king_attacks_count,
            b_attacker_weight, b_attacker_count, b_king_attacks_count,
            white_king_zone, black_king_zone, mg_mobility_pure)


@numba.njit(cache=True, boundscheck=False, fastmath=True)
def evaluate_attacks_mobility_threats(piece_bbs, occupancy_bbs, white_king_sq, black_king_sq, white_pawn_attacks_span, black_pawn_attacks_span, castling_rights):
    return _evaluate_attacks_mobility_threats_ew(
        piece_bbs, occupancy_bbs, white_king_sq, black_king_sq,
        white_pawn_attacks_span, black_pawn_attacks_span, castling_rights,
        DEFAULT_EVAL_WEIGHTS,
    )


@numba.njit(cache=True, inline="always")
def _eval_kp_side_pawns(
    is_white, own_pawns, enemy_pawns, own_king_bb, enemy_king_sq,
    other_occ, side_to_move, unstoppable_bonus,
):
    score = np.int32(0)
    cnt = 0
    temp = own_pawns
    while temp:
        sq = get_lsb_index(temp)
        cnt += 1
        rel_sq = sq if is_white else (sq ^ 56)
        score += EG_MATERIAL_VALUES[0] + PST_EG[0, rel_sq]

        fwd_mask = WHITE_FORWARD_FILE_MASKS[sq] if is_white else BLACK_FORWARD_FILE_MASKS[sq]
        pass_mask = WHITE_PASSED_PAWN_MASKS[sq] if is_white else BLACK_PASSED_PAWN_MASKS[sq]
        if not (pass_mask & enemy_pawns) and not (fwd_mask & own_pawns):
            rank = sq >> 3
            rel_rank = rank if is_white else (7 - rank)
            steps = 7 - rel_rank
            if rel_rank == 1:
                step1 = (sq + 8) if is_white else (sq - 8)
                step2 = (sq + 16) if is_white else (sq - 16)
                if not (other_occ & (BB_SQUARES[step1] | BB_SQUARES[step2])):
                    steps = 5
            if fwd_mask & own_king_bb:
                steps += 1
            prom_sq = ((sq & 7) + 56) if is_white else (sq & 7)
            king_dist = CHEBYSHEV_DISTANCE[enemy_king_sq, prom_sq]
            adj = steps + (1 if side_to_move == (1 if is_white else 0) else 0)
            if king_dist > adj:
                score += unstoppable_bonus
        temp &= temp - np.uint64(1)
    return score, cnt


@numba.njit(cache=True, boundscheck=False, fastmath=True)
def _evaluate_king_pawn_endgame(piece_bbs, occupancy_bbs, game_state, castling_rights, search_context, ew):
    """King+Pawn endgame evaluation including square-of-the-pawn rule."""
    side_to_move = game_state[0]
    white_pawns = piece_bbs[0]
    white_king_sq = get_lsb_index(piece_bbs[5])
    black_pawns = piece_bbs[6]
    black_king_sq = get_lsb_index(piece_bbs[11])

    all_occ = occupancy_bbs[2]
    unstop = ew[_EW_UNSTOPPABLE_PAWN]
    w_sc, wp_cnt = _eval_kp_side_pawns(
        True, white_pawns, black_pawns, piece_bbs[5], black_king_sq,
        all_occ ^ piece_bbs[5], side_to_move, unstop,
    )
    b_sc, bp_cnt = _eval_kp_side_pawns(
        False, black_pawns, white_pawns, piece_bbs[11], white_king_sq,
        all_occ ^ piece_bbs[11], side_to_move, unstop,
    )

    score = np.int32(w_sc - b_sc + PST_EG[5, white_king_sq] - PST_EG[5, black_king_sq ^ 56])

    res = evaluate_pawn_structure_cached(piece_bbs, game_state[PAWN_KEY_INDEX], castling_rights, search_context)
    score += res[1]

    white_pawn_attacks = ((white_pawns & NOT_A_FILE) << np.uint64(7)) | ((white_pawns & NOT_H_FILE) << np.uint64(9))
    black_pawn_attacks = ((black_pawns & NOT_H_FILE) >> np.uint64(7)) | ((black_pawns & NOT_A_FILE) >> np.uint64(9))
    white_attacks = white_pawn_attacks | KING_ATTACKS[white_king_sq]
    black_attacks = black_pawn_attacks | KING_ATTACKS[black_king_sq]

    _, eg_passed_score, _ = evaluate_passed_pawns(
        piece_bbs, occupancy_bbs, white_attacks, black_attacks,
        res[6], res[7], white_king_sq, black_king_sq, ew,
    )
    score += eg_passed_score

    temp_pawns = white_pawns | black_pawns
    while temp_pawns:
        sq = get_lsb_index(temp_pawns)
        score += (MANHATTAN_DISTANCE[black_king_sq, sq] - MANHATTAN_DISTANCE[white_king_sq, sq]) * KING_PAWN_PROXIMITY_FACTOR
        temp_pawns &= temp_pawns - np.uint64(1)

    return score, wp_cnt, bp_cnt, white_king_sq, black_king_sq


@numba.njit(cache=True, inline="always")
def _material_mg_eg(piece_type, ew):
    """MG/EG unit value; pawn/king from constants; N/B/R/Q runtime-tunable."""
    if piece_type == 1:
        return ew[_EW_MAT_N_MG], ew[_EW_MAT_N_EG]
    if piece_type == 2:
        return ew[_EW_MAT_B_MG], ew[_EW_MAT_B_EG]
    if piece_type == 3:
        return ew[_EW_MAT_R_MG], ew[_EW_MAT_R_EG]
    if piece_type == 4:
        return ew[_EW_MAT_Q_MG], ew[_EW_MAT_Q_EG]
    return MG_MATERIAL_VALUES[piece_type], EG_MATERIAL_VALUES[piece_type]


@numba.njit(cache=True, boundscheck=False, fastmath=True, inline='always')
def _evaluate_space_ew(
    piece_bbs, white_attacks, black_attacks,
    white_pawn_attacks, black_pawn_attacks, piece_counts, npm, ew
):
    """Evaluates space control advantage (midgame only)."""
    space_thr = ew[_EW_SPACE_THR]
    if npm < space_thr:
        return np.int32(0)

    white_pawns = piece_bbs[0]
    black_pawns = piece_bbs[6]

    white_space_mask = np.uint64(0x000000003C3C3C00)
    black_space_mask = np.uint64(0x003C3C3C00000000)

    white_safe = white_space_mask & ~white_pawns & ~black_pawn_attacks
    black_safe = black_space_mask & ~black_pawns & ~white_pawn_attacks

    w_behind = white_pawns | (white_pawns >> np.uint64(8))
    w_behind |= (w_behind >> np.uint64(16))

    b_behind = black_pawns | (black_pawns << np.uint64(8))
    b_behind |= (b_behind << np.uint64(16))

    w_bonus = count_bits(white_safe) + count_bits(w_behind & white_safe & ~black_attacks)
    b_bonus = count_bits(black_safe) + count_bits(b_behind & black_safe & ~white_attacks)

    w_weight = piece_counts[0] + piece_counts[1] + piece_counts[2] + piece_counts[3] + piece_counts[4]
    b_weight = piece_counts[6] + piece_counts[7] + piece_counts[8] + piece_counts[9] + piece_counts[10]

    space_div = max(np.int32(1), ew[_EW_SPACE_BONUS_DIV] * ew[_EW_SPACE_SCALE_DIV])
    white_space_scaled = (w_bonus * w_weight * w_weight) // space_div
    black_space_scaled = (b_bonus * b_weight * b_weight) // space_div

    return np.int32(white_space_scaled - black_space_scaled)


@numba.njit(cache=True, boundscheck=False, fastmath=True, inline='always')
def _compute_initiative(mg, eg, piece_bbs, passed_count, white_king_sq, black_king_sq):
    """
    Computes initiative correction based on complexity (SF11-style).
    """
    # 1. outflanking
    w_king_file = white_king_sq % 8
    b_king_file = black_king_sq % 8
    w_king_rank = white_king_sq // 8
    b_king_rank = black_king_sq // 8
    outflanking = abs(w_king_file - b_king_file) - abs(w_king_rank - b_king_rank)

    # 2. infiltration
    infiltration = (w_king_rank > 3) or (b_king_rank < 4)

    # 3. pawnsOnBothFlanks
    pawns = piece_bbs[0] | piece_bbs[6]
    pawns_on_both_flanks = ((pawns & QUEEN_SIDE_BB) != np.uint64(0)) and ((pawns & KING_SIDE_BB) != np.uint64(0))

    # 4. almostUnwinnable
    almost_unwinnable = (passed_count == 0) and (outflanking < 0) and not pawns_on_both_flanks

    # 5. pawn count
    pawn_count = count_bits(pawns)

    # Convert booleans to int32 to ensure static JIT typing
    # Note: Pure pawn endgame is intercepted at L1633 before full eval, so pure_pawn_endgame is always 0.
    infiltration_val = np.int32(1) if infiltration else np.int32(0)
    pawns_on_both_flanks_val = np.int32(1) if pawns_on_both_flanks else np.int32(0)
    almost_unwinnable_val = np.int32(1) if almost_unwinnable else np.int32(0)

    # Compute MG complexity (weights scaled by 0.78)
    mg_complexity = (
        INITIATIVE_PASSED_WEIGHT_MG * passed_count
        + INITIATIVE_PAWN_WEIGHT_MG * pawn_count
        + INITIATIVE_OUTFLANKING_WEIGHT_MG * outflanking
        + INITIATIVE_INFILTRATION_WEIGHT_MG * infiltration_val
        + INITIATIVE_BOTH_FLANKS_WEIGHT_MG * pawns_on_both_flanks_val
        - INITIATIVE_ALMOST_UNWIN_WEIGHT_MG * almost_unwinnable_val
        + INITIATIVE_OFFSET_MG
    )

    # Compute EG complexity (weights scaled by 0.563)
    eg_complexity = (
        INITIATIVE_PASSED_WEIGHT_EG * passed_count
        + INITIATIVE_PAWN_WEIGHT_EG * pawn_count
        + INITIATIVE_OUTFLANKING_WEIGHT_EG * outflanking
        + INITIATIVE_INFILTRATION_WEIGHT_EG * infiltration_val
        + INITIATIVE_BOTH_FLANKS_WEIGHT_EG * pawns_on_both_flanks_val
        - INITIATIVE_ALMOST_UNWIN_WEIGHT_EG * almost_unwinnable_val
        + INITIATIVE_OFFSET_EG
    )

    # Apply sign and caps (dampen only for MG, can amplify or dampen for EG)
    mg_sign = np.int32(1) if mg > 0 else (np.int32(-1) if mg < 0 else np.int32(0))
    eg_sign = np.int32(1) if eg > 0 else (np.int32(-1) if eg < 0 else np.int32(0))

    u = mg_sign * max(min(mg_complexity + INITIATIVE_MG_OFFSET, np.int32(0)), -abs(mg))
    v = eg_sign * max(eg_complexity, -abs(eg))

    return u, v


@numba.njit(cache=True, boundscheck=False, fastmath=True, inline='always')
def _apply_rule50_damping(value, game_state):
    # Wave 3-11 (E-2): SF19 evaluate.cpp:63 `v -= v * rule50 / 199` (C truncation, colour-symmetric).
    rule50 = np.int64(game_state[3])
    v = np.int64(value)
    if rule50 <= 0:
        return np.int32(v)
    return np.int32(v - _trunc_div(v * rule50, np.int64(EVAL_RULE50_DAMPING_DIV)))


eval_return_type = numba.types.Tuple([numba.int32, numba.uint64, numba.uint64])


@numba.njit(
    eval_return_type(
        piece_bbs_signature,
        occupancy_bbs_signature,
        game_state_signature,
        numba.boolean,
        search_context_type,
    ),
    cache=True,
    boundscheck=False,
    fastmath=True,
)
def _evaluate_position_jit(piece_bbs, occupancy_bbs, game_state, lazy, search_context):
    """Tapered HCE evaluation from side-to-move perspective (1-overload JIT)."""
    side_to_move = game_state[0]
    ew = search_context.eval_weights

    # --- Specialized endgames (SF11) ---
    w_non_king_eval = piece_bbs[0] | piece_bbs[1] | piece_bbs[2] | piece_bbs[3] | piece_bbs[4]
    b_non_king_eval = piece_bbs[6] | piece_bbs[7] | piece_bbs[8] | piece_bbs[9] | piece_bbs[10]
    if ((w_non_king_eval & (w_non_king_eval - np.uint64(1))) == np.uint64(0)
            or (b_non_king_eval & (b_non_king_eval - np.uint64(1))) == np.uint64(0)):
        mat_0_mg = MG_MATERIAL_VALUES[0]
        mat_1_mg, mat_1_eg = _material_mg_eg(1, ew)
        mat_2_mg, mat_2_eg = _material_mg_eg(2, ew)
        mat_3_mg, mat_3_eg = _material_mg_eg(3, ew)
        mat_4_mg, mat_4_eg = _material_mg_eg(4, ew)
        mat_0_eg = EG_MATERIAL_VALUES[0]
        hit_special, special_score = evaluate_special_endgame_with_material(
            piece_bbs, occupancy_bbs, game_state, np.int32(0),
            mat_0_mg, mat_1_mg, mat_2_mg, mat_3_mg, mat_4_mg,
            mat_0_eg, mat_1_eg, mat_2_eg, mat_3_eg, mat_4_eg,
        )
        if hit_special:
            val = np.int32(special_score) if side_to_move == 0 else np.int32(-special_score)
            return val, PINNED_UNCOMPUTED_SENTINEL, PINNED_UNCOMPUTED_SENTINEL

    # --- Multi-pawn pure king-and-pawn endgame ---
    all_pieces_except_pawns_and_kings = (
        piece_bbs[1] | piece_bbs[2] | piece_bbs[3] | piece_bbs[4] |
        piece_bbs[7] | piece_bbs[8] | piece_bbs[9] | piece_bbs[10]
    )
    if all_pieces_except_pawns_and_kings == 0:
        castling_rights = np.uint8(game_state[1])
        score, wp_cnt, bp_cnt, wk_sq, bk_sq = _evaluate_king_pawn_endgame(
            piece_bbs, occupancy_bbs, game_state, castling_rights, search_context, ew
        )
        sf = get_endgame_scale_factor_with_counts(
            piece_bbs, occupancy_bbs, game_state, np.int32(0), score,
            wp_cnt, 0, 0, 0, 0, bp_cnt, 0, 0, 0, 0, wk_sq, bk_sq,
        )
        if sf == SCALE_FACTOR_DRAW:
            return np.int32(0), PINNED_UNCOMPUTED_SENTINEL, PINNED_UNCOMPUTED_SENTINEL

        if sf != SCALE_FACTOR_NORMAL:
            score = _trunc_div(score * sf, SCALE_FACTOR_NORMAL)
        tempo = ew[_EW_TEMPO]
        final_score = np.int32(score + tempo) if side_to_move == 0 else np.int32(-score + tempo)
        final_score = _apply_rule50_damping(final_score, game_state)
        return final_score, PINNED_UNCOMPUTED_SENTINEL, PINNED_UNCOMPUTED_SENTINEL

    white_king_sq = get_lsb_index(piece_bbs[5])
    black_king_sq = get_lsb_index(piece_bbs[11])

    # --- 1. & 2. Phase, Material, Imbalance, and PST ---
    cnt_0 = np.int32(count_bits(piece_bbs[0]))
    cnt_1 = np.int32(count_bits(piece_bbs[1]))
    cnt_2 = np.int32(count_bits(piece_bbs[2]))
    cnt_3 = np.int32(count_bits(piece_bbs[3]))
    cnt_4 = np.int32(count_bits(piece_bbs[4]))
    cnt_5 = np.int32(1)
    cnt_6 = np.int32(count_bits(piece_bbs[6]))
    cnt_7 = np.int32(count_bits(piece_bbs[7]))
    cnt_8 = np.int32(count_bits(piece_bbs[8]))
    cnt_9 = np.int32(count_bits(piece_bbs[9]))
    cnt_10 = np.int32(count_bits(piece_bbs[10]))
    cnt_11 = np.int32(1)
    piece_counts = (cnt_0, cnt_1, cnt_2, cnt_3, cnt_4, cnt_5, cnt_6, cnt_7, cnt_8, cnt_9, cnt_10, cnt_11)

    psqt_packed = game_state[PSQT_SCORE_INDEX]
    psqt_mg = np.int32(np.uint32(psqt_packed))
    psqt_eg = np.int32(np.uint32((psqt_packed + np.uint64(0x80000000)) >> np.uint64(32)))

    mat_mg, mat_eg, npm, phase = probe_material_table(
        cnt_0, cnt_1, cnt_2, cnt_3, cnt_4,
        cnt_6, cnt_7, cnt_8, cnt_9, cnt_10, ew, search_context,
    )
    mg_score = np.int32(psqt_mg + mat_mg)
    eg_score = np.int32(psqt_eg + mat_eg)

    # --- Lazy Evaluation Checkpoint ---
    if lazy:
        sf = get_endgame_scale_factor_with_counts(
            piece_bbs, occupancy_bbs, game_state, phase, eg_score,
            cnt_0, cnt_1, cnt_2, cnt_3, cnt_4, cnt_6, cnt_7, cnt_8, cnt_9, cnt_10,
            white_king_sq, black_king_sq,
        )
        if sf != SCALE_FACTOR_NORMAL:
            eg_scaled = _trunc_div(eg_score * sf, SCALE_FACTOR_NORMAL)
            final_score = _trunc_div(mg_score * phase + eg_scaled * (MAX_PHASE - phase), MAX_PHASE)
        else:
            final_score = _trunc_div(mg_score * phase + eg_score * (MAX_PHASE - phase), MAX_PHASE)
        val = np.int32(final_score) if side_to_move == 0 else np.int32(-final_score)
        val = _apply_rule50_damping(val, game_state)
        if val >= VALUE_KNOWN_WIN:
            val = np.int32(VALUE_KNOWN_WIN - 1)
        elif val <= -VALUE_KNOWN_WIN:
            val = np.int32(-VALUE_KNOWN_WIN + 1)
        return val, PINNED_UNCOMPUTED_SENTINEL, PINNED_UNCOMPUTED_SENTINEL

    # --- 4. Pawn Structure (Cached) ---
    pawn_key = game_state[PAWN_KEY_INDEX]
    castling_rights = np.uint8(game_state[1])
    (mg_pawn_structure, eg_pawn_structure,
     white_mg_shield, white_eg_shield, black_mg_shield, black_eg_shield,
     w_passed, b_passed,
     white_pawn_attacks_span, black_pawn_attacks_span) = evaluate_pawn_structure_cached(
         piece_bbs, pawn_key, castling_rights, search_context
     )
    mg_score += mg_pawn_structure
    eg_score += eg_pawn_structure

    # --- Dynamic Lazy Evaluation Threshold Early Exit ---
    v = _trunc_div(mg_score + eg_score, 2)
    if abs(v) > LAZY_EVAL_THRESHOLD + npm // 64:
        sf = get_endgame_scale_factor_with_counts(
            piece_bbs, occupancy_bbs, game_state, phase, eg_score,
            cnt_0, cnt_1, cnt_2, cnt_3, cnt_4, cnt_6, cnt_7, cnt_8, cnt_9, cnt_10,
            white_king_sq, black_king_sq,
        )
        if sf != SCALE_FACTOR_NORMAL:
            eg_scaled = _trunc_div(eg_score * sf, SCALE_FACTOR_NORMAL)
            final_score = _trunc_div(mg_score * phase + eg_scaled * (MAX_PHASE - phase), MAX_PHASE)
        else:
            final_score = _trunc_div(mg_score * phase + eg_score * (MAX_PHASE - phase), MAX_PHASE)
        val = np.int32(final_score) if side_to_move == 0 else np.int32(-final_score)
        val = _apply_rule50_damping(val, game_state)
        if val >= VALUE_KNOWN_WIN:
            val = np.int32(VALUE_KNOWN_WIN - 1)
        elif val <= -VALUE_KNOWN_WIN:
            val = np.int32(-VALUE_KNOWN_WIN + 1)
        return val, PINNED_UNCOMPUTED_SENTINEL, PINNED_UNCOMPUTED_SENTINEL

    # --- Compute Attacks, Mobility, Threats (Optimized Single Pass) ---
    (white_attacks, black_attacks, white_pawn_attacks, black_pawn_attacks,
     white_attacks2, black_attacks2, pinned_white, pinned_black,
     mg_mobility, eg_mobility, mg_threats, eg_threats,
     mg_outpost, eg_outpost,
     white_knight_attacks, white_bishop_attacks, white_rook_attacks, white_queen_attacks,
     black_knight_attacks, black_bishop_attacks, black_rook_attacks, black_queen_attacks,
     w_attacker_weight, w_attacker_count, w_king_attacks_count,
     b_attacker_weight, b_attacker_count, b_king_attacks_count,
     white_king_zone, black_king_zone, mg_mobility_pure) = _evaluate_attacks_mobility_threats_ew(
         piece_bbs, occupancy_bbs, white_king_sq, black_king_sq,
         white_pawn_attacks_span, black_pawn_attacks_span, castling_rights, ew)

    # --- 4.5 Passed Pawns (Dynamic Evaluation) ---
    mg_passed, eg_passed, passed_count = evaluate_passed_pawns(
        piece_bbs, occupancy_bbs, white_attacks, black_attacks,
        w_passed, b_passed, white_king_sq, black_king_sq, ew)
    mg_score += mg_passed
    eg_score += eg_passed

    # --- 3. King Safety (fused zero-NRT path) ---
    wp_bb = piece_bbs[0]
    bp_bb = piece_bbs[6]
    all_pawns = wp_bb | bp_bb
    all_pieces_occupancy = occupancy_bbs[2]

    CAMP_WHITE = np.uint64(0x000000FFFFFFFFFF)
    CAMP_BLACK = np.uint64(0xFFFFFFFFFF000000)

    white_flank_bb = KING_FLANKS[white_king_sq % 8]
    w_b1 = black_attacks & white_flank_bb & CAMP_WHITE
    w_flank_attack = count_bits(w_b1) + count_bits(w_b1 & black_attacks2)
    w_flank_defense = count_bits(white_attacks & white_flank_bb & CAMP_WHITE)

    black_flank_bb = KING_FLANKS[black_king_sq % 8]
    b_b1 = white_attacks & black_flank_bb & CAMP_BLACK
    b_flank_attack = count_bits(b_b1) + count_bits(b_b1 & white_attacks2)
    b_flank_defense = count_bits(black_attacks & black_flank_bb & CAMP_BLACK)

    w_knight_def = (white_knight_attacks & KING_ATTACKS[white_king_sq]) != np.uint64(0)
    b_knight_def = (black_knight_attacks & KING_ATTACKS[black_king_sq]) != np.uint64(0)

    sc_r = ew[_EW_SC_R]
    sc_q = ew[_EW_SC_Q]
    sc_b = ew[_EW_SC_B]
    sc_n = ew[_EW_SC_N]
    kd_weak = ew[_EW_KD_WEAK]
    kd_unsafe = ew[_EW_KD_UNSAFE]
    kd_att = ew[_EW_KD_ATT]
    kd_block = ew[_EW_KD_BLOCK]
    kd_off = ew[_EW_KD_OFF]
    kd_ndef = ew[_EW_KD_NDEF]
    kd_noq = ew[_EW_KD_NOQ]
    kd_noq_rookless = ew[_EW_KD_NOQ_ROOKLESS]
    flank_att_num = ew[_EW_FLANK_ATT_NUM]
    flank_def_mult = ew[_EW_FLANK_DEF_MULT]
    shelter_fb_num = ew[_EW_SHELTER_FB_NUM]

    kd_thr = ew[_EW_KD_THR]
    out_mg_num = ew[_EW_OUT_MG_NUM]
    out_eg_num = ew[_EW_OUT_EG_NUM]
    pawnless_mg = ew[_EW_PAWNLESS_MG]
    pawnless_eg = ew[_EW_PAWNLESS_EG]
    flank_att_mg = ew[_EW_FLANK_ATT_MG]
    flank_att_eg = ew[_EW_FLANK_ATT_EG]
    eg_safe_scale = ew[_EW_EG_SAFE_SCALE]

    w_pinned_cnt = np.int32(count_bits(pinned_white))
    b_pinned_cnt = np.int32(count_bits(pinned_black))
    w_danger = np.int32(0)
    b_danger = np.int32(0)

    for color in range(2):
        is_white = color == 0
        king_sq = white_king_sq if is_white else black_king_sq
        enemy_attacks_bb = black_attacks if is_white else white_attacks
        friendly_attacks_bb = white_attacks if is_white else black_attacks
        king_zone = white_king_zone if is_white else black_king_zone
        attacker_weight = w_attacker_weight if is_white else b_attacker_weight
        attacker_count = w_attacker_count if is_white else b_attacker_count
        king_attacks_count = w_king_attacks_count if is_white else b_king_attacks_count
        en_n_attacks_all = black_knight_attacks if is_white else white_knight_attacks
        en_b_attacks_all = black_bishop_attacks if is_white else white_bishop_attacks
        en_r_attacks_all = black_rook_attacks if is_white else white_rook_attacks
        en_q_attacks_all = black_queen_attacks if is_white else white_queen_attacks
        friendly_attacks2 = white_attacks2 if is_white else black_attacks2
        enemy_attacks2 = black_attacks2 if is_white else white_attacks2
        friendly_queen_attacks = white_queen_attacks if is_white else black_queen_attacks
        pinned_count = w_pinned_cnt if is_white else b_pinned_cnt
        flank_attack = np.int32(w_flank_attack) if is_white else np.int32(b_flank_attack)
        flank_defense = np.int32(w_flank_defense) if is_white else np.int32(b_flank_defense)
        mg_mobility_diff = np.int32(-mg_mobility_pure) if is_white else np.int32(mg_mobility_pure)
        mg_shield = np.int32(white_mg_shield) if is_white else np.int32(black_mg_shield)
        knight_defends = w_knight_def if is_white else b_knight_def

        friendly_start_idx = 0 if is_white else 6
        friendly_queen = piece_bbs[friendly_start_idx + 4]
        occ_xray = all_pieces_occupancy ^ friendly_queen

        rook_check_rays = (
            get_rook_attacks(king_sq, occ_xray)
            if ((ROOK_RAYS[king_sq] & (en_r_attacks_all | en_q_attacks_all)) != np.uint64(0))
            else np.uint64(0)
        )
        bishop_check_rays = (
            get_bishop_attacks(king_sq, occ_xray)
            if ((BISHOP_RAYS[king_sq] & (en_b_attacks_all | en_q_attacks_all)) != np.uint64(0))
            else np.uint64(0)
        )

        weak = enemy_attacks_bb & ~friendly_attacks2 & (~friendly_attacks_bb | KING_ATTACKS[king_sq] | friendly_queen_attacks)
        enemy_occupancy = occupancy_bbs[1] if is_white else occupancy_bbs[0]
        safe = ~enemy_occupancy & (~friendly_attacks_bb | (weak & enemy_attacks2))

        safe_check_units = np.int32(0)
        unsafe_checks = np.uint64(0)

        rook_safe_checks = rook_check_rays & safe & en_r_attacks_all
        if rook_safe_checks != np.uint64(0):
            safe_check_units += sc_r
        else:
            unsafe_checks |= rook_check_rays & en_r_attacks_all

        queen_safe_checks = (rook_check_rays | bishop_check_rays) & safe & en_q_attacks_all & ~friendly_queen_attacks & ~rook_safe_checks
        if queen_safe_checks != np.uint64(0):
            safe_check_units += sc_q

        bishop_safe_checks = bishop_check_rays & safe & en_b_attacks_all & ~queen_safe_checks
        if bishop_safe_checks != np.uint64(0):
            safe_check_units += sc_b
        else:
            unsafe_checks |= bishop_check_rays & en_b_attacks_all

        knight_check_squares = KNIGHT_ATTACKS[king_sq] & en_n_attacks_all
        if (knight_check_squares & safe) != np.uint64(0):
            safe_check_units += sc_n
        else:
            unsafe_checks |= knight_check_squares

        weak_sq_count = count_bits(king_zone & weak)
        unsafe_check_count = count_bits(unsafe_checks)

        flank_term = (flank_att_num * flank_attack * flank_attack) // KING_FLANK_ATTACK_DEN
        flank_term = (flank_term * np.int32(100)) // np.int32(128)
        flank_def_term = (flank_def_mult * flank_defense * np.int32(100)) // np.int32(128)

        kingDanger = (
              attacker_count * attacker_weight
            + safe_check_units
            + kd_weak * weak_sq_count
            + kd_unsafe * unsafe_check_count
            + kd_att * king_attacks_count
            + kd_block * pinned_count
            + flank_term
            + mg_mobility_diff
            - _trunc_div(shelter_fb_num * mg_shield, KING_SHELTER_FEEDBACK_DEN)
            - flank_def_term
            + kd_off
        )

        if knight_defends:
            kingDanger -= kd_ndef

        enemy_start_idx = 6 if is_white else 0
        if not piece_bbs[enemy_start_idx + 4]:
            if piece_bbs[enemy_start_idx + 3]:
                kingDanger -= kd_noq
            else:
                kingDanger -= kd_noq_rookless

        if is_white:
            w_danger = kingDanger
        else:
            b_danger = kingDanger

    w_penalty_mg = (w_danger * w_danger * out_mg_num) // KING_DANGER_OUT_MG_DEN if w_danger > kd_thr else np.int32(0)
    w_penalty_eg = (w_danger * out_eg_num) // KING_DANGER_OUT_EG_DEN if w_danger > kd_thr else np.int32(0)
    b_penalty_mg = (b_danger * b_danger * out_mg_num) // KING_DANGER_OUT_MG_DEN if b_danger > kd_thr else np.int32(0)
    b_penalty_eg = (b_danger * out_eg_num) // KING_DANGER_OUT_EG_DEN if b_danger > kd_thr else np.int32(0)

    w_extra_mg = flank_att_mg * w_flank_attack + (pawnless_mg if (all_pawns & white_flank_bb) == np.uint64(0) else np.int32(0))
    w_extra_eg = flank_att_eg * w_flank_attack + (pawnless_eg if (all_pawns & white_flank_bb) == np.uint64(0) else np.int32(0))
    b_extra_mg = flank_att_mg * b_flank_attack + (pawnless_mg if (all_pawns & black_flank_bb) == np.uint64(0) else np.int32(0))
    b_extra_eg = flank_att_eg * b_flank_attack + (pawnless_eg if (all_pawns & black_flank_bb) == np.uint64(0) else np.int32(0))

    white_mg_score = white_mg_shield + w_extra_mg - w_penalty_mg
    white_eg_score = white_eg_shield + w_extra_eg - w_penalty_eg
    black_mg_score = black_mg_shield + b_extra_mg - b_penalty_mg
    black_eg_score = black_eg_shield + b_extra_eg - b_penalty_eg

    mg_king_safety = white_mg_score - black_mg_score
    eg_king_safety = _trunc_div((white_eg_score - black_eg_score) * eg_safe_scale, np.int32(100))
    eg_king_safety += _side_king_pawn_prox(wp_bb, white_king_sq) - _side_king_pawn_prox(bp_bb, black_king_sq)
    mg_score += mg_king_safety
    eg_score += eg_king_safety

    # --- 5. Piece Coordination ---
    mg_coord, eg_coord = evaluate_piece_coordination(piece_bbs, piece_counts)
    mg_score += mg_coord
    eg_score += eg_coord

    # --- 6. Piece Mobility ---
    mg_score += mg_mobility
    eg_score += eg_mobility

    # --- 7. Outpost Evaluation ---
    mg_score += mg_outpost
    eg_score += eg_outpost

    # --- 8. Threat Evaluation ---
    mg_score += mg_threats
    eg_score += eg_threats

    # --- 8.5 Space Evaluation ---
    mg_space = _evaluate_space_ew(
        piece_bbs, white_attacks, black_attacks,
        white_pawn_attacks, black_pawn_attacks, piece_counts, npm, ew,
    )
    mg_score += mg_space

    # --- 8.75 Initiative (space evaluation is enabled above; stale "disabled" notes removed) ---
    mg_init, eg_init = _compute_initiative(mg_score, eg_score, piece_bbs, passed_count, white_king_sq, black_king_sq)
    mg_score += mg_init
    eg_score += eg_init

    # --- 9. Endgame Scale Factor + Tapered Evaluation ---
    sf = get_endgame_scale_factor_with_counts(
        piece_bbs, occupancy_bbs, game_state, phase, eg_score,
        cnt_0, cnt_1, cnt_2, cnt_3, cnt_4, cnt_6, cnt_7, cnt_8, cnt_9, cnt_10,
        white_king_sq, black_king_sq,
    )
    if sf != SCALE_FACTOR_NORMAL:
        eg_scaled = _trunc_div(eg_score * sf, SCALE_FACTOR_NORMAL)
        final_score = _trunc_div(mg_score * phase + eg_scaled * (MAX_PHASE - phase), MAX_PHASE)
    else:
        final_score = _trunc_div(mg_score * phase + eg_score * (MAX_PHASE - phase), MAX_PHASE)

    # --- 10. Tempo Bonus (runtime-tunable) ---
    tempo = ew[_EW_TEMPO]

    # --- 11. Return side-relative score ---
    res_score = final_score + tempo if side_to_move == 0 else -final_score + tempo
    res_score = _apply_rule50_damping(res_score, game_state)
    if res_score >= VALUE_KNOWN_WIN:
        res_score = VALUE_KNOWN_WIN - 1
    elif res_score <= -VALUE_KNOWN_WIN:
        res_score = -VALUE_KNOWN_WIN + 1
    return np.int32(res_score), pinned_white, pinned_black


def evaluate_position(piece_bbs, occupancy_bbs, game_state, lazy: bool = False):
    """Pure-Python convenience wrapper backed lazily by a default SearchContext."""
    global _DEFAULT_EVAL_CTX
    if _DEFAULT_EVAL_CTX is None:
        _DEFAULT_EVAL_CTX = create_default_search_context(tt_mb=1)
    pawn_key = np.uint64(game_state[PAWN_KEY_INDEX])
    pawn_keys = _DEFAULT_EVAL_CTX.pawn_table_keys
    pawn_keys[int(pawn_key) & (len(pawn_keys) - 1)] = pawn_key ^ np.uint64(1)
    return _evaluate_position_jit(piece_bbs, occupancy_bbs, game_state, bool(lazy), _DEFAULT_EVAL_CTX)
