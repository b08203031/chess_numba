# chess_engine/move_generator.py
import numpy as np
import numba

from chess_engine.classical_old.move import (
    encode_move, SPECIAL_MOVE_FLAG_NORMAL, SPECIAL_MOVE_FLAG_PROMOTION, SPECIAL_MOVE_FLAG_EN_PASSANT, SPECIAL_MOVE_FLAG_CASTLING,
    PROMO_QUEEN, PROMO_ROOK, PROMO_BISHOP, PROMO_KNIGHT,
    get_from_square, get_to_square, get_special_move_flag, get_promotion_piece
)
from chess_engine.classical_old.board_operations import make_move, unmake_move
from chess_engine.classical_old.engine_types import (
    piece_bbs_signature, occupancy_bbs_signature, game_state_signature
)
from chess_engine.classical_old.constants import BB_SQUARES, ROOK, QUEEN, BISHOP, KING, KNIGHT, PAWN
import numba.types as nbt

# =============================================================================
# Constants and Pre-computation
# =============================================================================
NOT_A_FILE = ~np.uint64(0x0101010101010101)
NOT_H_FILE = ~np.uint64(0x8080808080808080)
NOT_AB_FILE = ~np.uint64(0x0303030303030303)
NOT_GH_FILE = ~np.uint64(0xC0C0C0C0C0C0C0C0)
RANK_1 = np.uint64(0xFF)
RANK_2 = np.uint64(0xFF00)
RANK_3 = np.uint64(0xFF0000)
RANK_4 = np.uint64(0xFF000000)
RANK_5 = np.uint64(0xFF00000000)
RANK_6 = np.uint64(0xFF0000000000)
RANK_7 = np.uint64(0xFF000000000000)
RANK_8 = np.uint64(0xFF00000000000000)
WHITE, BLACK = 0, 1
EMPTY = np.uint64(0)

BISHOP_RELEVANT_BITS = np.array([6,5,5,5,5,5,5,6,5,5,5,5,5,5,5,5,5,5,7,7,7,7,5,5,5,5,7,9,9,7,5,5,5,5,7,9,9,7,5,5,5,5,7,7,7,7,5,5,5,5,5,5,5,5,5,5,6,5,5,5,5,5,5,6], dtype=np.uint8)
ROOK_RELEVANT_BITS = np.array([12,11,11,11,11,11,11,12,11,10,10,10,10,10,10,11,11,10,10,10,10,10,10,11,11,10,10,10,10,10,10,11,11,10,10,10,10,10,10,11,11,10,10,10,10,10,10,11,11,10,10,10,10,10,10,11,12,11,11,11,11,11,11,12], dtype=np.uint8)
BISHOP_MAGIC_NUMBERS = np.array([
    0x440010805110220, 0x8200800b3004085, 0x4140082091440, 0x2110c0089003808,
    0xc20404a101100040, 0x1008804c1008009, 0xc002008220118002, 0x26820a0104111408,
    0x2110600404080041, 0x1300201840090, 0x40410401184315, 0x8000020a02020042,
    0x800c840c20010000, 0x1140a0804040884, 0x20018404924028, 0x201009049101000,
    0x1004c042080140, 0x20282304040082, 0x402004420240100, 0xa094000124008010,
    0x401004890400644, 0x200e802148044008, 0x24040021008824c0, 0x20861a0200820e,
    0x2030130104202200, 0x81150020144400, 0xc60880010004410, 0x42008008048002,
    0x489840020822001, 0x404002031000, 0x4084008484020501, 0x1062412049c00,
    0x8054040101210, 0x4d04022080080d82, 0x1044004100080200, 0x60180080080,
    0xc002288400020020, 0x300828100120300, 0x8404080208094100, 0x8214110030020080,
    0x8013084240001024, 0x200b451010000881, 0x103808000400, 0xa0022018002100,
    0x1013049536004400, 0x3008030802016120, 0x10500081010182, 0x8a682600a10080,
    0x10022804040c0001, 0x2044404840001, 0x280010088440002, 0x6880003484040205,
    0x3222020c00, 0xa00a00549020412, 0x8020a04201810042, 0x6300142058011,
    0x6401440488011008, 0x14248082900, 0x420000284048810, 0x82009000840400,
    0x2400000a10021608, 0x4010104044088880, 0x48304a018010100, 0x420040082004200,
], dtype=np.uint64)

ROOK_MAGIC_NUMBERS = np.array([
    0x1c80001080c00220, 0x2040001000402000, 0x2080082000801002, 0x8080042801801001,
    0x80080080228400, 0x9100010034008826, 0x3600080200010084, 0x6200010202468224,
    0x8100800340088822, 0x400050002000, 0x2001028420080, 0x12000932016040,
    0x101001025002800, 0x8200808004000200, 0x200800100800200, 0x4002000042008104,
    0x101c308000400c82, 0x210004000200040, 0x81010040122000, 0x2201010010000820,
    0x48808004000800, 0x801010018020400, 0x40010210a48, 0x1008020000842849,
    0x816080004010, 0x200180400081, 0x2001004100200810, 0x2000210100089001,
    0x14008080480104, 0x240040080020080, 0x8508050080800200, 0x90001000c8042,
    0x684400081800030, 0x491000c004402000, 0x40018c2000801000, 0x20010a0012004020,
    0x4009001005000800, 0x8082005042000814, 0x1205000401000200, 0x88801044800500,
    0x10080400020800d, 0x4440004020008080, 0x2004183120020, 0x211001000210008,
    0x804880011010004, 0x420025102a0028, 0x421100200040208, 0xc10282000c,
    0x1153248000400080, 0x2009441002600, 0x81b000200880, 0x4000821000080080,
    0x608441188010100, 0x1208082004c0080, 0x1013a2080400, 0x800808409055200,
    0x80a00211080c102, 0x8621008091204606, 0x8c0102001000a41, 0x1a00412090040a,
    0x8220020041009aa, 0x201000208040041, 0x8006010850008204, 0x1094004093002402,
], dtype=np.uint64)

from chess_engine.classical_old.bitboard_utils import get_lsb_index, count_bits, SQUARES_BETWEEN, ROOK_RAYS, BISHOP_RAYS, LINE_BB

@numba.njit(numba.uint64(numba.uint8), cache=True, boundscheck=False, fastmath=True)
def mask_bishop_attacks(sq):
    attacks, tr, tf = EMPTY, sq // 8, sq % 8
    for r, f in zip(range(tr + 1, 7), range(tf + 1, 7)): attacks |= BB_SQUARES[r * 8 + f]
    for r, f in zip(range(tr - 1, 0, -1), range(tf + 1, 7)): attacks |= BB_SQUARES[r * 8 + f]
    for r, f in zip(range(tr + 1, 7), range(tf - 1, 0, -1)): attacks |= BB_SQUARES[r * 8 + f]
    for r, f in zip(range(tr - 1, 0, -1), range(tf - 1, 0, -1)): attacks |= BB_SQUARES[r * 8 + f]
    return attacks
@numba.njit(numba.uint64(numba.uint8), cache=True, boundscheck=False, fastmath=True)
def mask_rook_attacks(sq):
    attacks, tr, tf = EMPTY, sq // 8, sq % 8
    for r in range(tr + 1, 7): attacks |= BB_SQUARES[r * 8 + tf]
    for r in range(tr - 1, 0, -1): attacks |= BB_SQUARES[r * 8 + tf]
    for f in range(tf + 1, 7): attacks |= BB_SQUARES[tr * 8 + f]
    for f in range(tf - 1, 0, -1): attacks |= BB_SQUARES[tr * 8 + f]
    return attacks
BISHOP_MASKS, ROOK_MASKS = (np.fromiter((mask_bishop_attacks(sq) for sq in range(64)), dtype=np.uint64), np.fromiter((mask_rook_attacks(sq) for sq in range(64)), dtype=np.uint64))
@numba.njit(numba.uint64(numba.uint8, numba.uint64), cache=True, boundscheck=False, fastmath=True)
def bishop_attacks_on_the_fly(sq, block):
    attacks, tr, tf = EMPTY, sq // 8, sq % 8
    for r, f in zip(range(tr + 1, 8), range(tf + 1, 8)):
        attacks |= BB_SQUARES[r*8+f]
        if BB_SQUARES[r*8+f] & block: break
    for r, f in zip(range(tr - 1, -1, -1), range(tf + 1, 8)):
        attacks |= BB_SQUARES[r*8+f]
        if BB_SQUARES[r*8+f] & block: break
    for r, f in zip(range(tr + 1, 8), range(tf - 1, -1, -1)):
        attacks |= BB_SQUARES[r*8+f]
        if BB_SQUARES[r*8+f] & block: break
    for r, f in zip(range(tr - 1, -1, -1), range(tf - 1, -1, -1)):
        attacks |= BB_SQUARES[r*8+f]
        if BB_SQUARES[r*8+f] & block: break
    return attacks
@numba.njit(numba.uint64(numba.uint8, numba.uint64), cache=True, boundscheck=False, fastmath=True)
def rook_attacks_on_the_fly(sq, block):
    attacks, tr, tf = EMPTY, sq // 8, sq % 8
    for r in range(tr + 1, 8):
        attacks |= BB_SQUARES[r*8+tf]
        if BB_SQUARES[r*8+tf] & block: break
    for r in range(tr - 1, -1, -1):
        attacks |= BB_SQUARES[r*8+tf]
        if BB_SQUARES[r*8+tf] & block: break
    for f in range(tf + 1, 8):
        attacks |= BB_SQUARES[tr*8+f]
        if BB_SQUARES[tr*8+f] & block: break
    for f in range(tf - 1, -1, -1):
        attacks |= BB_SQUARES[tr*8+f]
        if BB_SQUARES[tr*8+f] & block: break
    return attacks
@numba.njit(numba.uint64(numba.int32, numba.uint8, numba.uint64), cache=True, boundscheck=False, fastmath=True)
def set_occupancy(index, bits_in_mask, attack_mask):
    occupancy = EMPTY
    for count in range(bits_in_mask):
        sq = get_lsb_index(attack_mask)
        attack_mask &= ~BB_SQUARES[sq]
        if index & (1 << count): occupancy |= BB_SQUARES[sq]
    return occupancy

@numba.njit(cache=True, boundscheck=False, fastmath=True)
def init_sliders_attacks():
    """
    Build bishop + rook magic attack tables.

    Rook table is *packed* by per-square occupancy cardinality (sum 2^bits = 102400
    entries ≈ 819 KiB). A fixed (64, 4096) layout is 2 MiB and exceeds Numba's
    1_000_000-byte constant-array cache limit, which forces dynamic globals and
    disables disk cache for get_rook_attacks and every transitive caller
    (movegen / eval / search).
    """
    bishop_attacks = np.zeros((64, 512), dtype=np.uint64)
    rook_size = 0
    for sq in range(64):
        rook_size += 1 << int(ROOK_RELEVANT_BITS[sq])
    rook_attacks = np.zeros(rook_size, dtype=np.uint64)
    rook_offsets = np.zeros(64, dtype=np.int32)

    rook_offset = 0
    for sq in range(64):
        attack_mask, relevant_bits_count = BISHOP_MASKS[sq], count_bits(BISHOP_MASKS[sq])
        indices = 1 << relevant_bits_count
        for i in range(indices):
            occ = set_occupancy(i, relevant_bits_count, attack_mask)
            magic_index = (np.uint64(occ) * BISHOP_MAGIC_NUMBERS[sq]) >> np.uint64(64 - BISHOP_RELEVANT_BITS[sq])
            bishop_attacks[sq, magic_index] = bishop_attacks_on_the_fly(sq, occ)

        rook_offsets[sq] = rook_offset
        attack_mask, relevant_bits_count = ROOK_MASKS[sq], count_bits(ROOK_MASKS[sq])
        indices = 1 << relevant_bits_count
        for i in range(indices):
            occ = set_occupancy(i, relevant_bits_count, attack_mask)
            magic_index = (np.uint64(occ) * ROOK_MAGIC_NUMBERS[sq]) >> np.uint64(64 - ROOK_RELEVANT_BITS[sq])
            rook_attacks[rook_offset + magic_index] = rook_attacks_on_the_fly(sq, occ)
        rook_offset += indices
    return bishop_attacks, rook_attacks, rook_offsets

BISHOP_ATTACKS, _rook_attacks_packed, _rook_attack_offsets = init_sliders_attacks()
# Contiguous packed rook table (~819200 bytes < Numba 1e6 cache limit).
ROOK_ATTACKS = np.ascontiguousarray(_rook_attacks_packed)
ROOK_ATTACK_OFFSETS = np.ascontiguousarray(_rook_attack_offsets)

# Explicit signatures are required: without them Numba specializes on
# Literal[int](sq) for castling/constant squares (10+ overloads of the same body).
@numba.njit(numba.uint64(numba.int64, numba.uint64), cache=True, boundscheck=False, fastmath=True)
def get_bishop_attacks(sq, occ):
    """
    使用魔法位元棋盤查表獲取主教的攻擊。
    """
    occ &= BISHOP_MASKS[sq]
    occ *= BISHOP_MAGIC_NUMBERS[sq]
    occ >>= np.uint64(64-BISHOP_RELEVANT_BITS[sq])
    return BISHOP_ATTACKS[sq, occ]

@numba.njit(numba.uint64(numba.int64, numba.uint64), cache=True, boundscheck=False, fastmath=True)
def get_rook_attacks(sq, occ):
    """
    Magic bitboard rook attacks via packed table + per-square base offset.
    Branch-free; table size stays under Numba's global-array cache limit.
    """
    occ &= ROOK_MASKS[sq]
    occ *= ROOK_MAGIC_NUMBERS[sq]
    occ >>= np.uint64(64 - ROOK_RELEVANT_BITS[sq])
    return ROOK_ATTACKS[ROOK_ATTACK_OFFSETS[sq] + occ]


@numba.njit(numba.uint64(numba.int64, numba.uint64), cache=True, boundscheck=False, fastmath=True)
def get_queen_attacks(sq, occ):
    return get_rook_attacks(sq, occ) | get_bishop_attacks(sq, occ)

KNIGHT_ATTACKS, KING_ATTACKS = (np.empty(64, dtype=np.uint64), np.empty(64, dtype=np.uint64))
def _precompute_leaper_attacks():
    for sq in range(64):
        bb = BB_SQUARES[sq]
        KNIGHT_ATTACKS[sq] = (((bb << 17) & NOT_A_FILE)|((bb << 15) & NOT_H_FILE)|((bb << 10) & NOT_AB_FILE)|((bb << 6) & NOT_GH_FILE)|((bb >> 6) & NOT_AB_FILE)|((bb >> 10) & NOT_GH_FILE)|((bb >> 15) & NOT_A_FILE)|((bb >> 17) & NOT_H_FILE))
        KING_ATTACKS[sq] = (((bb << 1)|(bb << 9)|(bb >> 7)) & NOT_A_FILE)|(((bb >> 1)|(bb >> 9)|(bb << 7)) & NOT_H_FILE)|(bb << 8)|(bb >> 8)
_precompute_leaper_attacks()

PAWN_ATTACKS = np.zeros((2, 64), dtype=np.uint64)
def _precompute_pawn_attacks():
    for sq in range(64):
        bb_sq = BB_SQUARES[sq]
        # White pawn attackers for square sq
        PAWN_ATTACKS[WHITE, sq] = ((bb_sq & NOT_A_FILE) >> 9) | ((bb_sq & NOT_H_FILE) >> 7)
        # Black pawn attackers for square sq
        PAWN_ATTACKS[BLACK, sq] = ((bb_sq & NOT_H_FILE) << 9) | ((bb_sq & NOT_A_FILE) << 7)
_precompute_pawn_attacks()


@numba.njit(
    numba.boolean(piece_bbs_signature, occupancy_bbs_signature, numba.int64, numba.int64),
    cache=True, boundscheck=False, fastmath=True,
)
def is_square_attacked(piece_bbs, occupancy_bbs, sq, attacker_side):
    """
    Checks if a given square is attacked by the specified side.
    """
    all_pieces_bb = occupancy_bbs[2]

    if attacker_side == WHITE:
        wp, wn, wb, wr, wq, wk = piece_bbs[0], piece_bbs[1], piece_bbs[2], piece_bbs[3], piece_bbs[4], piece_bbs[5]
        if PAWN_ATTACKS[WHITE, sq] & wp: return True
        if KING_ATTACKS[sq] & wk: return True
        if KNIGHT_ATTACKS[sq] & wn: return True
        diag_sliders = wb | wq
        if (diag_sliders & BISHOP_RAYS[sq]) and (get_bishop_attacks(sq, all_pieces_bb) & diag_sliders):
            return True
        orth_sliders = wr | wq
        if (orth_sliders & ROOK_RAYS[sq]) and (get_rook_attacks(sq, all_pieces_bb) & orth_sliders):
            return True
    else: # Attacker is BLACK
        bp, bn, bb, br, bq, bk = piece_bbs[6], piece_bbs[7], piece_bbs[8], piece_bbs[9], piece_bbs[10], piece_bbs[11]
        if PAWN_ATTACKS[BLACK, sq] & bp: return True
        if KING_ATTACKS[sq] & bk: return True
        if KNIGHT_ATTACKS[sq] & bn: return True
        diag_sliders = bb | bq
        if (diag_sliders & BISHOP_RAYS[sq]) and (get_bishop_attacks(sq, all_pieces_bb) & diag_sliders):
            return True
        orth_sliders = br | bq
        if (orth_sliders & ROOK_RAYS[sq]) and (get_rook_attacks(sq, all_pieces_bb) & orth_sliders):
            return True
        
    return False

@numba.njit(
    numba.uint64(piece_bbs_signature, occupancy_bbs_signature, numba.int64),
    cache=True, boundscheck=False, fastmath=True,
)
def get_pinned_pieces(piece_bbs, occupancy_bbs, side):
    """
    Returns a bitboard of all pieces of 'side' that are pinned to their King
    by enemy sliding pieces.
    Optimized using bitboard operations and precomputed SQUARES_BETWEEN.
    """
    king_idx = KING if side == WHITE else (KING + 6)
    king_bb = piece_bbs[king_idx]
    if not king_bb: return np.uint64(0)
    king_sq = get_lsb_index(king_bb)

    pinned = np.uint64(0)
    occupied = occupancy_bbs[2]
    own_pieces = occupancy_bbs[side]
    enemy_offset = 6 if side == WHITE else 0

    enemy_rooks = piece_bbs[ROOK + enemy_offset] | piece_bbs[QUEEN + enemy_offset]
    enemy_bishops = piece_bbs[BISHOP + enemy_offset] | piece_bbs[QUEEN + enemy_offset]

    # Orthogonal pinners: enemy rooks/queens on same rank or file as king
    if enemy_rooks:
        pinners = ROOK_RAYS[king_sq] & enemy_rooks
        while pinners:
            pinner_sq = get_lsb_index(pinners)
            blockers = SQUARES_BETWEEN[king_sq, pinner_sq] & occupied
            # If exactly one piece between king and pinner, and it belongs to side, it's pinned
            if (blockers & own_pieces) and (blockers & (blockers - np.uint64(1))) == np.uint64(0):
                pinned |= blockers
            pinners &= pinners - np.uint64(1)

    # Diagonal pinners: enemy bishops/queens on same diagonal as king
    if enemy_bishops:
        pinners = BISHOP_RAYS[king_sq] & enemy_bishops
        while pinners:
            pinner_sq = get_lsb_index(pinners)
            blockers = SQUARES_BETWEEN[king_sq, pinner_sq] & occupied
            if (blockers & own_pieces) and (blockers & (blockers - np.uint64(1))) == np.uint64(0):
                pinned |= blockers
            pinners &= pinners - np.uint64(1)

    return pinned

@numba.njit(cache=True, boundscheck=False, fastmath=True)
def is_square_attacked_with_occ(piece_bbs, sq, occ, attacker_side):
    """
    Checks if a given square is attacked by the specified side,
    using a CUSTOM occupancy bitboard instead of the actual occupancy.
    
    This is equivalent to SF18's attackers_to_exist(sq, occ, attacker_side).
    Used for king move legality: check if the destination square is attacked
    when the king's origin square is removed from the occupancy.
    
    Args:
        piece_bbs: 12-element piece bitboard array
        sq: target square index (0-63)
        occ: custom occupancy bitboard (e.g. pieces() ^ from_sq for king moves)
        attacker_side: side to check attacks from (WHITE=0 or BLACK=1)
    
    Returns:
        bool: True if the square is attacked
    """
    if attacker_side == WHITE:
        wp, wn, wb, wr, wq, wk = piece_bbs[0], piece_bbs[1], piece_bbs[2], piece_bbs[3], piece_bbs[4], piece_bbs[5]
        if PAWN_ATTACKS[WHITE, sq] & wp: return True
        if KING_ATTACKS[sq] & wk: return True
        if KNIGHT_ATTACKS[sq] & wn: return True
        diag_sliders = wb | wq
        if (diag_sliders & BISHOP_RAYS[sq]) and (get_bishop_attacks(sq, occ) & diag_sliders):
            return True
        orth_sliders = wr | wq
        if (orth_sliders & ROOK_RAYS[sq]) and (get_rook_attacks(sq, occ) & orth_sliders):
            return True
    else:
        bp, bn, bb, br, bq, bk = piece_bbs[6], piece_bbs[7], piece_bbs[8], piece_bbs[9], piece_bbs[10], piece_bbs[11]
        if PAWN_ATTACKS[BLACK, sq] & bp: return True
        if KING_ATTACKS[sq] & bk: return True
        if KNIGHT_ATTACKS[sq] & bn: return True
        diag_sliders = bb | bq
        if (diag_sliders & BISHOP_RAYS[sq]) and (get_bishop_attacks(sq, occ) & diag_sliders):
            return True
        orth_sliders = br | bq
        if (orth_sliders & ROOK_RAYS[sq]) and (get_rook_attacks(sq, occ) & orth_sliders):
            return True
    
    return False

@numba.njit(cache=True, boundscheck=False, fastmath=True)
def get_blockers_for_king(piece_bbs, occupancy_bbs, king_side):
    """
    Computes all pieces (of EITHER side) that block slider attacks toward
    king_side's king, plus the enemy pinners themselves.
    
    Equivalent to SF18's update_slider_blockers(Color c).
    
    Key difference from get_pinned_pieces():
    - get_pinned_pieces() returns ONLY friendly pieces that are pinned.
    - get_blockers_for_king() returns ALL single blockers on any slider ray
      to the king, regardless of color. This is needed for discovered check
      detection (a friendly piece can be a blocker for the ENEMY king).
    
    Args:
        piece_bbs: 12-element piece bitboard array
        occupancy_bbs: 3-element occupancy array [white, black, all]
        king_side: the side whose king we're computing blockers for
    
    Returns:
        (blockers, pinners) where:
        - blockers: uint64 bitboard of all single-piece ray blockers
        - pinners: uint64 bitboard of enemy sliders that pin through blockers
    """
    king_idx = KING if king_side == WHITE else (KING + 6)
    king_bb = piece_bbs[king_idx]
    if not king_bb:
        return np.uint64(0), np.uint64(0)
    king_sq = get_lsb_index(king_bb)

    blockers = np.uint64(0)
    pinners_bb = np.uint64(0)
    occupied = occupancy_bbs[2]
    own_pieces = occupancy_bbs[king_side]
    enemy_offset = 6 if king_side == WHITE else 0

    enemy_rooks = piece_bbs[ROOK + enemy_offset] | piece_bbs[QUEEN + enemy_offset]
    enemy_bishops = piece_bbs[BISHOP + enemy_offset] | piece_bbs[QUEEN + enemy_offset]

    # Bug #20: Exclude enemy snipers from occupancy (SF19 update_slider_blockers)
    # and populate pinners_bb whenever a single blocker belongs to king_side.
    rook_snipers = (ROOK_RAYS[king_sq] & enemy_rooks) if enemy_rooks else np.uint64(0)
    bishop_snipers = (BISHOP_RAYS[king_sq] & enemy_bishops) if enemy_bishops else np.uint64(0)
    all_snipers = rook_snipers | bishop_snipers
    occ_no_snipers = occupied ^ all_snipers

    while all_snipers:
        sniper_sq = get_lsb_index(all_snipers)
        between = SQUARES_BETWEEN[king_sq, sniper_sq]
        b = between & occ_no_snipers
        if b and (b & (b - np.uint64(1))) == np.uint64(0):
            blockers |= b
            if b & own_pieces:
                pinners_bb |= BB_SQUARES[sniper_sq]
        all_snipers &= all_snipers - np.uint64(1)

    return blockers, pinners_bb

@numba.njit(cache=True, boundscheck=False, fastmath=True)
def is_move_pseudo_legal(piece_bbs, occupancy_bbs, game_state, move):
    """
    Checks if a given move is pseudo-legal in the current position.
    This is much faster than generating all moves and checking if it's in the list.
    """
    if move == 0:
        return False

    from_sq = get_from_square(move)
    to_sq = get_to_square(move)
    special_flag = get_special_move_flag(move)
    if special_flag != SPECIAL_MOVE_FLAG_PROMOTION and get_promotion_piece(move) != 0:
        return False
    side_to_move = game_state[0]

    # Optimization: Unpack occupancy
    white_pieces_bb = occupancy_bbs[0]
    black_pieces_bb = occupancy_bbs[1]
    all_pieces_bb = occupancy_bbs[2]

    own_pieces_bb = white_pieces_bb if side_to_move == WHITE else black_pieces_bb
    opponent_pieces_bb = black_pieces_bb if side_to_move == WHITE else white_pieces_bb

    from_bb = BB_SQUARES[from_sq]
    to_bb = BB_SQUARES[to_sq]

    # The piece must belong to the side to move
    if not (from_bb & own_pieces_bb):
        return False

    # Cannot capture own piece
    if to_bb & own_pieces_bb:
        return False

    # Find the piece type
    piece_type = -1
    offset = 0 if side_to_move == WHITE else 6
    for pt in range(6):
        if from_bb & piece_bbs[pt + offset]:
            piece_type = pt
            break
            
    if piece_type == -1:
        return False

    # --- Castling ---
    if special_flag == SPECIAL_MOVE_FLAG_CASTLING:
        if piece_type != KING:
            return False
            
        castling_rights = game_state[1]
        if side_to_move == WHITE:
            if from_sq != 4: return False
            if to_sq == 6: # Kingside
                if not (castling_rights & 1): return False
                if all_pieces_bb & 0x60: return False
                if is_square_attacked(piece_bbs, occupancy_bbs, 4, BLACK): return False
                if is_square_attacked(piece_bbs, occupancy_bbs, 5, BLACK): return False
                if is_square_attacked(piece_bbs, occupancy_bbs, 6, BLACK): return False
                return True
            elif to_sq == 2: # Queenside
                if not (castling_rights & 2): return False
                if all_pieces_bb & 0xe: return False
                if is_square_attacked(piece_bbs, occupancy_bbs, 4, BLACK): return False
                if is_square_attacked(piece_bbs, occupancy_bbs, 3, BLACK): return False
                if is_square_attacked(piece_bbs, occupancy_bbs, 2, BLACK): return False
                return True
            else:
                return False
        else: # BLACK
            if from_sq != 60: return False
            if to_sq == 62: # Kingside
                if not (castling_rights & 4): return False
                if all_pieces_bb & 0x6000000000000000: return False
                if is_square_attacked(piece_bbs, occupancy_bbs, 60, WHITE): return False
                if is_square_attacked(piece_bbs, occupancy_bbs, 61, WHITE): return False
                if is_square_attacked(piece_bbs, occupancy_bbs, 62, WHITE): return False
                return True
            elif to_sq == 58: # Queenside
                if not (castling_rights & 8): return False
                if all_pieces_bb & 0xe00000000000000: return False
                if is_square_attacked(piece_bbs, occupancy_bbs, 60, WHITE): return False
                if is_square_attacked(piece_bbs, occupancy_bbs, 59, WHITE): return False
                if is_square_attacked(piece_bbs, occupancy_bbs, 58, WHITE): return False
                return True
            else:
                return False

    # --- Pawns ---
    if piece_type == PAWN:
        if side_to_move == WHITE:
            dir = 8
            start_rank = 1
            promo_rank = 7
            attacks = PAWN_ATTACKS[WHITE, to_sq] # These are backwards attacks, meaning from where pawn could have come
        else:
            dir = -8
            start_rank = 6
            promo_rank = 0
            attacks = PAWN_ATTACKS[BLACK, to_sq]
            
        is_promo = ((to_sq >> 3) == promo_rank)
        
        # Check promotion flag matches destination rank
        if is_promo and special_flag != SPECIAL_MOVE_FLAG_PROMOTION: return False
        if not is_promo and special_flag == SPECIAL_MOVE_FLAG_PROMOTION: return False

        if special_flag == SPECIAL_MOVE_FLAG_EN_PASSANT:
            ep_sq = game_state[2]
            if ep_sq >= 64 or to_sq != ep_sq:
                return False
            if to_bb & all_pieces_bb:
                return False
            ep_cap_sq = (from_sq & 56) | (to_sq & 7)
            enemy_pawn_idx = 6 if side_to_move == WHITE else 0
            if not (piece_bbs[enemy_pawn_idx] & BB_SQUARES[ep_cap_sq]):
                return False
            # Check if pawn can attack ep square
            return (attacks & from_bb) != 0

        # Push
        if from_sq + dir == to_sq:
            if to_bb & all_pieces_bb: return False
            return True
            
        # Double push
        if (from_sq >> 3) == start_rank and from_sq + dir * 2 == to_sq:
            if (BB_SQUARES[from_sq + dir] | to_bb) & all_pieces_bb: return False
            return True

        # Capture
        if (attacks & from_bb):
            if to_bb & opponent_pieces_bb: return True
            return False

        return False

    # --- En Passant flag on non-pawn ---
    if special_flag == SPECIAL_MOVE_FLAG_EN_PASSANT:
        return False
        
    # --- Promotion flag on non-pawn ---
    if special_flag == SPECIAL_MOVE_FLAG_PROMOTION:
        return False

    # --- Leapers ---
    if piece_type == KNIGHT:
        return (KNIGHT_ATTACKS[from_sq] & to_bb) != 0
    if piece_type == KING:
        return (KING_ATTACKS[from_sq] & to_bb) != 0

    # --- Sliders ---
    if piece_type == BISHOP:
        return (get_bishop_attacks(from_sq, all_pieces_bb) & to_bb) != 0
    if piece_type == ROOK:
        return (get_rook_attacks(from_sq, all_pieces_bb) & to_bb) != 0
    if piece_type == QUEEN:
        return (get_queen_attacks(from_sq, all_pieces_bb) & to_bb) != 0

    return False

@numba.njit(cache=True, boundscheck=False, fastmath=True)
def generate_pseudo_legal_moves_buffer(piece_bbs, occupancy_bbs, game_state, moves_buffer, ply):
    """
    Generates all pseudo-legal moves for the current position into the provided buffer at the given ply.
    Returns the count of legal moves.
    """
    move_count = 0
    
    side_to_move = game_state[0]
    castling_rights = game_state[1]
    en_passant_square = game_state[2]
    
    (wp_bb, wn_bb, wb_bb, wr_bb, wq_bb, wk_bb, 
     bp_bb, bn_bb, bb_bb, br_bb, bq_bb, bk_bb) = piece_bbs
     
    # Optimization: Unpack all 3 elements. occupancy_bbs[2] is the pre-calculated union of white and black pieces.
    white_pieces_bb, black_pieces_bb, all_pieces_bb = occupancy_bbs
 
    own_pieces_bb = white_pieces_bb if side_to_move == WHITE else black_pieces_bb
    opponent_pieces_bb = black_pieces_bb if side_to_move == WHITE else white_pieces_bb
    empty_squares = ~all_pieces_bb
    WK, WQ, BK, BQ = 1, 2, 4, 8
 
    # --- Pseudo-legal move generation ---
    
    # (The pseudo-legal move generation logic is copied here and adapted)
    if side_to_move == WHITE:
        # --- Pawn Moves ---
        single_pushes = (wp_bb << 8) & empty_squares
        double_pushes = ((single_pushes & RANK_3) << 8) & empty_squares
        captures_west = ((wp_bb & NOT_A_FILE) << 7) & opponent_pieces_bb
        captures_east = ((wp_bb & NOT_H_FILE) << 9) & opponent_pieces_bb
 
        # Single and Double Pushes
        pushes = single_pushes
        while pushes:
            to_sq = get_lsb_index(pushes)
            from_sq = to_sq - 8
            if to_sq >= 56: # Promotion
                moves_buffer[ply, move_count] = encode_move(from_sq, to_sq, PROMO_QUEEN, SPECIAL_MOVE_FLAG_PROMOTION)
                moves_buffer[ply, move_count + 1] = encode_move(from_sq, to_sq, PROMO_ROOK, SPECIAL_MOVE_FLAG_PROMOTION)
                moves_buffer[ply, move_count + 2] = encode_move(from_sq, to_sq, PROMO_BISHOP, SPECIAL_MOVE_FLAG_PROMOTION)
                moves_buffer[ply, move_count + 3] = encode_move(from_sq, to_sq, PROMO_KNIGHT, SPECIAL_MOVE_FLAG_PROMOTION)
                move_count += 4
            else:
                moves_buffer[ply, move_count] = encode_move(from_sq, to_sq, 0, SPECIAL_MOVE_FLAG_NORMAL); move_count += 1
            pushes &= (pushes - np.uint64(1))
        
        pushes = double_pushes
        while pushes:
            to_sq = get_lsb_index(pushes)
            from_sq = to_sq - 16
            moves_buffer[ply, move_count] = encode_move(from_sq, to_sq, 0, SPECIAL_MOVE_FLAG_NORMAL); move_count += 1
            pushes &= (pushes - np.uint64(1))
 
        # Captures
        caps_west = captures_west
        while caps_west:
            to_sq = get_lsb_index(caps_west)
            from_sq = to_sq - 7
            if to_sq >= 56: # Promotion
                moves_buffer[ply, move_count] = encode_move(from_sq, to_sq, PROMO_QUEEN, SPECIAL_MOVE_FLAG_PROMOTION)
                moves_buffer[ply, move_count + 1] = encode_move(from_sq, to_sq, PROMO_ROOK, SPECIAL_MOVE_FLAG_PROMOTION)
                moves_buffer[ply, move_count + 2] = encode_move(from_sq, to_sq, PROMO_BISHOP, SPECIAL_MOVE_FLAG_PROMOTION)
                moves_buffer[ply, move_count + 3] = encode_move(from_sq, to_sq, PROMO_KNIGHT, SPECIAL_MOVE_FLAG_PROMOTION)
                move_count += 4
            else:
                moves_buffer[ply, move_count] = encode_move(from_sq, to_sq, 0, SPECIAL_MOVE_FLAG_NORMAL); move_count += 1
            caps_west &= (caps_west - np.uint64(1))
 
        caps_east = captures_east
        while caps_east:
            to_sq = get_lsb_index(caps_east)
            from_sq = to_sq - 9
            if to_sq >= 56: # Promotion
                moves_buffer[ply, move_count] = encode_move(from_sq, to_sq, PROMO_QUEEN, SPECIAL_MOVE_FLAG_PROMOTION)
                moves_buffer[ply, move_count + 1] = encode_move(from_sq, to_sq, PROMO_ROOK, SPECIAL_MOVE_FLAG_PROMOTION)
                moves_buffer[ply, move_count + 2] = encode_move(from_sq, to_sq, PROMO_BISHOP, SPECIAL_MOVE_FLAG_PROMOTION)
                moves_buffer[ply, move_count + 3] = encode_move(from_sq, to_sq, PROMO_KNIGHT, SPECIAL_MOVE_FLAG_PROMOTION)
                move_count += 4
            else:
                moves_buffer[ply, move_count] = encode_move(from_sq, to_sq, 0, SPECIAL_MOVE_FLAG_NORMAL); move_count += 1
            caps_east &= (caps_east - np.uint64(1))
 
        # En Passant
        if en_passant_square != 64:
            ep_target_bb = BB_SQUARES[np.uint8(en_passant_square)]
            west_attackers = ((wp_bb & NOT_A_FILE) << 7) & ep_target_bb
            if west_attackers:
                from_sq = np.uint8(en_passant_square - 7)
                moves_buffer[ply, move_count] = encode_move(from_sq, np.uint8(en_passant_square), 0, SPECIAL_MOVE_FLAG_EN_PASSANT); move_count += 1
            east_attackers = ((wp_bb & NOT_H_FILE) << 9) & ep_target_bb
            if east_attackers:
                from_sq = np.uint8(en_passant_square - 9)
                moves_buffer[ply, move_count] = encode_move(from_sq, np.uint8(en_passant_square), 0, SPECIAL_MOVE_FLAG_EN_PASSANT); move_count += 1
 
        # --- Castling (attack checks deferred to legal filter / search, T-3) ---
        if (castling_rights & WK) and not (all_pieces_bb & 0x60): moves_buffer[ply, move_count]=encode_move(4,6,0,SPECIAL_MOVE_FLAG_CASTLING); move_count+=1
        if (castling_rights & WQ) and not (all_pieces_bb & 0xe): moves_buffer[ply, move_count]=encode_move(4,2,0,SPECIAL_MOVE_FLAG_CASTLING); move_count+=1
 
    else: # BLACK
        # --- Pawn Moves ---
        single_pushes = (bp_bb >> 8) & empty_squares
        double_pushes = ((single_pushes & RANK_6) >> 8) & empty_squares
        captures_west = ((bp_bb & NOT_H_FILE) >> 7) & opponent_pieces_bb
        captures_east = ((bp_bb & NOT_A_FILE) >> 9) & opponent_pieces_bb
 
        pushes = single_pushes
        while pushes:
            to_sq = get_lsb_index(pushes)
            from_sq = to_sq + 8
            if to_sq <= 7: # Promotion
                moves_buffer[ply, move_count] = encode_move(from_sq, to_sq, PROMO_QUEEN, SPECIAL_MOVE_FLAG_PROMOTION)
                moves_buffer[ply, move_count + 1] = encode_move(from_sq, to_sq, PROMO_ROOK, SPECIAL_MOVE_FLAG_PROMOTION)
                moves_buffer[ply, move_count + 2] = encode_move(from_sq, to_sq, PROMO_BISHOP, SPECIAL_MOVE_FLAG_PROMOTION)
                moves_buffer[ply, move_count + 3] = encode_move(from_sq, to_sq, PROMO_KNIGHT, SPECIAL_MOVE_FLAG_PROMOTION)
                move_count += 4
            else:
                moves_buffer[ply, move_count] = encode_move(from_sq, to_sq, 0, SPECIAL_MOVE_FLAG_NORMAL); move_count += 1
            pushes &= (pushes - np.uint64(1))
        
        pushes = double_pushes
        while pushes:
            to_sq = get_lsb_index(pushes)
            from_sq = to_sq + 16
            moves_buffer[ply, move_count] = encode_move(from_sq, to_sq, 0, SPECIAL_MOVE_FLAG_NORMAL); move_count += 1
            pushes &= (pushes - np.uint64(1))
 
        caps_west = captures_west
        while caps_west:
            to_sq = get_lsb_index(caps_west)
            from_sq = to_sq + 7
            if to_sq <= 7: # Promotion
                moves_buffer[ply, move_count] = encode_move(from_sq, to_sq, PROMO_QUEEN, SPECIAL_MOVE_FLAG_PROMOTION)
                moves_buffer[ply, move_count + 1] = encode_move(from_sq, to_sq, PROMO_ROOK, SPECIAL_MOVE_FLAG_PROMOTION)
                moves_buffer[ply, move_count + 2] = encode_move(from_sq, to_sq, PROMO_BISHOP, SPECIAL_MOVE_FLAG_PROMOTION)
                moves_buffer[ply, move_count + 3] = encode_move(from_sq, to_sq, PROMO_KNIGHT, SPECIAL_MOVE_FLAG_PROMOTION)
                move_count += 4
            else:
                moves_buffer[ply, move_count] = encode_move(from_sq, to_sq, 0, SPECIAL_MOVE_FLAG_NORMAL); move_count += 1
            caps_west &= (caps_west - np.uint64(1))
 
        caps_east = captures_east
        while caps_east:
            to_sq = get_lsb_index(caps_east)
            from_sq = to_sq + 9
            if to_sq <= 7: # Promotion
                moves_buffer[ply, move_count] = encode_move(from_sq, to_sq, PROMO_QUEEN, SPECIAL_MOVE_FLAG_PROMOTION)
                moves_buffer[ply, move_count + 1] = encode_move(from_sq, to_sq, PROMO_ROOK, SPECIAL_MOVE_FLAG_PROMOTION)
                moves_buffer[ply, move_count + 2] = encode_move(from_sq, to_sq, PROMO_BISHOP, SPECIAL_MOVE_FLAG_PROMOTION)
                moves_buffer[ply, move_count + 3] = encode_move(from_sq, to_sq, PROMO_KNIGHT, SPECIAL_MOVE_FLAG_PROMOTION)
                move_count += 4
            else:
                moves_buffer[ply, move_count] = encode_move(from_sq, to_sq, 0, SPECIAL_MOVE_FLAG_NORMAL); move_count += 1
            caps_east &= (caps_east - np.uint64(1))
 
        # En Passant
        if en_passant_square != 64:
            ep_target_bb = BB_SQUARES[np.uint8(en_passant_square)]
            west_attackers = ((bp_bb & NOT_H_FILE) >> 7) & ep_target_bb
            if west_attackers:
                from_sq = np.uint8(en_passant_square + 7)
                moves_buffer[ply, move_count] = encode_move(from_sq, np.uint8(en_passant_square), 0, SPECIAL_MOVE_FLAG_EN_PASSANT); move_count += 1
            east_attackers = ((bp_bb & NOT_A_FILE) >> 9) & ep_target_bb
            if east_attackers:
                from_sq = np.uint8(en_passant_square + 9)
                moves_buffer[ply, move_count] = encode_move(from_sq, np.uint8(en_passant_square), 0, SPECIAL_MOVE_FLAG_EN_PASSANT); move_count += 1
 
        # --- Castling (attack checks deferred to legal filter / search, T-3) ---
        if (castling_rights & BK) and not (all_pieces_bb & 0x6000000000000000): moves_buffer[ply, move_count]=encode_move(60,62,0,SPECIAL_MOVE_FLAG_CASTLING); move_count+=1
        if (castling_rights & BQ) and not (all_pieces_bb & 0xe00000000000000): moves_buffer[ply, move_count]=encode_move(60,58,0,SPECIAL_MOVE_FLAG_CASTLING); move_count+=1
 
    # --- Leaper Moves (Knights, Bishops, Rooks, Queens, Kings) ---
    leaper_bbs = (wn_bb, wb_bb, wr_bb, wq_bb, wk_bb) if side_to_move == WHITE else (bn_bb, bb_bb, br_bb, bq_bb, bk_bb)
    for piece_type in range(5):
        bb = leaper_bbs[piece_type]
        while bb:
            from_sq = get_lsb_index(bb)
            if piece_type == 0: targets = KNIGHT_ATTACKS[from_sq] & ~own_pieces_bb
            elif piece_type == 1: targets = get_bishop_attacks(from_sq, all_pieces_bb) & ~own_pieces_bb
            elif piece_type == 2: targets = get_rook_attacks(from_sq, all_pieces_bb) & ~own_pieces_bb
            elif piece_type == 3: targets = get_queen_attacks(from_sq, all_pieces_bb) & ~own_pieces_bb
            else: targets = KING_ATTACKS[from_sq] & ~own_pieces_bb
            
            while targets:
                to_sq = get_lsb_index(targets)
                moves_buffer[ply, move_count] = encode_move(from_sq, to_sq, 0, SPECIAL_MOVE_FLAG_NORMAL); move_count+=1
                targets &= (targets - np.uint64(1))
            bb &= (bb - np.uint64(1))
     
    return move_count
 
@numba.njit(cache=True, inline="always")
def _emit_piece_evasions(n_bb, b_bb, r_bb, q_bb, all_pieces_bb, target_mask, moves_buffer, ply, move_count):
    """Emit N/B/R/Q pseudo-legal evasion moves targeting squares in target_mask."""
    bb = n_bb
    while bb:
        from_sq = get_lsb_index(bb)
        targets = KNIGHT_ATTACKS[from_sq] & target_mask
        while targets:
            to_sq = get_lsb_index(targets)
            moves_buffer[ply, move_count] = encode_move(from_sq, to_sq, 0, SPECIAL_MOVE_FLAG_NORMAL)
            move_count += 1
            targets &= targets - np.uint64(1)
        bb &= bb - np.uint64(1)

    bb = b_bb
    while bb:
        from_sq = get_lsb_index(bb)
        if BISHOP_RAYS[from_sq] & target_mask:
            targets = get_bishop_attacks(from_sq, all_pieces_bb) & target_mask
            while targets:
                to_sq = get_lsb_index(targets)
                moves_buffer[ply, move_count] = encode_move(from_sq, to_sq, 0, SPECIAL_MOVE_FLAG_NORMAL)
                move_count += 1
                targets &= targets - np.uint64(1)
        bb &= bb - np.uint64(1)

    bb = r_bb
    while bb:
        from_sq = get_lsb_index(bb)
        if ROOK_RAYS[from_sq] & target_mask:
            targets = get_rook_attacks(from_sq, all_pieces_bb) & target_mask
            while targets:
                to_sq = get_lsb_index(targets)
                moves_buffer[ply, move_count] = encode_move(from_sq, to_sq, 0, SPECIAL_MOVE_FLAG_NORMAL)
                move_count += 1
                targets &= targets - np.uint64(1)
        bb &= bb - np.uint64(1)

    bb = q_bb
    while bb:
        from_sq = get_lsb_index(bb)
        targets = np.uint64(0)
        if BISHOP_RAYS[from_sq] & target_mask:
            targets |= get_bishop_attacks(from_sq, all_pieces_bb)
        if ROOK_RAYS[from_sq] & target_mask:
            targets |= get_rook_attacks(from_sq, all_pieces_bb)
        targets &= target_mask
        while targets:
            to_sq = get_lsb_index(targets)
            moves_buffer[ply, move_count] = encode_move(from_sq, to_sq, 0, SPECIAL_MOVE_FLAG_NORMAL)
            move_count += 1
            targets &= targets - np.uint64(1)
        bb &= bb - np.uint64(1)

    return move_count


@numba.njit(cache=True, boundscheck=False, fastmath=True)
def generate_evasions_buffer(piece_bbs, occupancy_bbs, game_state, moves_buffer, ply):
    """
    Generate pseudo-legal check evasions directly (SF19 movegen.cpp:207-240 style).
    Excludes moves that cannot resolve check (non-blocking/non-capturing pieces, castling,
    non-king moves on double check, and king moves along checking slider rays).
    """
    move_count = 0
    side_to_move = game_state[0]
    en_passant_square = game_state[2]

    (wp_bb, wn_bb, wb_bb, wr_bb, wq_bb, wk_bb,
     bp_bb, bn_bb, bb_bb, br_bb, bq_bb, bk_bb) = piece_bbs
    white_pieces_bb, black_pieces_bb, all_pieces_bb = occupancy_bbs

    own_pieces_bb = white_pieces_bb if side_to_move == WHITE else black_pieces_bb
    empty_squares = ~all_pieces_bb
    king_bb = wk_bb if side_to_move == WHITE else bk_bb
    if not king_bb:
        return 0
    king_sq = get_lsb_index(king_bb)

    enemy_side = 1 - side_to_move
    if side_to_move == WHITE:
        ep_p, ep_n, ep_b, ep_r, ep_q, ep_k = bp_bb, bn_bb, bb_bb, br_bb, bq_bb, bk_bb
    else:
        ep_p, ep_n, ep_b, ep_r, ep_q, ep_k = wp_bb, wn_bb, wb_bb, wr_bb, wq_bb, wk_bb

    diag_sliders = ep_b | ep_q
    orth_sliders = ep_r | ep_q
    checkers = (
        (ep_p & PAWN_ATTACKS[enemy_side, king_sq])
        | (ep_n & KNIGHT_ATTACKS[king_sq])
        | (ep_k & KING_ATTACKS[king_sq])
    )
    if diag_sliders & BISHOP_RAYS[king_sq]:
        checkers |= get_bishop_attacks(king_sq, all_pieces_bb) & diag_sliders
    if orth_sliders & ROOK_RAYS[king_sq]:
        checkers |= get_rook_attacks(king_sq, all_pieces_bb) & orth_sliders

    slider_attacks = np.uint64(0)
    sliders = checkers & (diag_sliders | orth_sliders)
    while sliders:
        s_sq = get_lsb_index(sliders)
        slider_attacks |= LINE_BB[king_sq, s_sq] & ~BB_SQUARES[s_sq]
        sliders &= sliders - np.uint64(1)

    if checkers != np.uint64(0) and (checkers & (checkers - np.uint64(1))) == np.uint64(0):
        checker_sq = get_lsb_index(checkers)
        capture_target = checkers
        block_targets = SQUARES_BETWEEN[king_sq, checker_sq]
        evasion_targets = capture_target | block_targets

        if side_to_move == WHITE:
            all_single_pushes = (wp_bb << 8) & empty_squares
            double_pushes = ((all_single_pushes & RANK_3) << 8) & empty_squares & block_targets
            single_pushes = all_single_pushes & block_targets
            captures_west = ((wp_bb & NOT_A_FILE) << 7) & capture_target
            captures_east = ((wp_bb & NOT_H_FILE) << 9) & capture_target

            pushes = single_pushes
            while pushes:
                to_sq = get_lsb_index(pushes)
                from_sq = to_sq - 8
                if to_sq >= 56:
                    moves_buffer[ply, move_count] = encode_move(from_sq, to_sq, PROMO_QUEEN, SPECIAL_MOVE_FLAG_PROMOTION)
                    moves_buffer[ply, move_count + 1] = encode_move(from_sq, to_sq, PROMO_ROOK, SPECIAL_MOVE_FLAG_PROMOTION)
                    moves_buffer[ply, move_count + 2] = encode_move(from_sq, to_sq, PROMO_BISHOP, SPECIAL_MOVE_FLAG_PROMOTION)
                    moves_buffer[ply, move_count + 3] = encode_move(from_sq, to_sq, PROMO_KNIGHT, SPECIAL_MOVE_FLAG_PROMOTION)
                    move_count += 4
                else:
                    moves_buffer[ply, move_count] = encode_move(from_sq, to_sq, 0, SPECIAL_MOVE_FLAG_NORMAL)
                    move_count += 1
                pushes &= pushes - np.uint64(1)

            pushes = double_pushes
            while pushes:
                to_sq = get_lsb_index(pushes)
                from_sq = to_sq - 16
                moves_buffer[ply, move_count] = encode_move(from_sq, to_sq, 0, SPECIAL_MOVE_FLAG_NORMAL)
                move_count += 1
                pushes &= pushes - np.uint64(1)

            caps_west = captures_west
            while caps_west:
                to_sq = get_lsb_index(caps_west)
                from_sq = to_sq - 7
                if to_sq >= 56:
                    moves_buffer[ply, move_count] = encode_move(from_sq, to_sq, PROMO_QUEEN, SPECIAL_MOVE_FLAG_PROMOTION)
                    moves_buffer[ply, move_count + 1] = encode_move(from_sq, to_sq, PROMO_ROOK, SPECIAL_MOVE_FLAG_PROMOTION)
                    moves_buffer[ply, move_count + 2] = encode_move(from_sq, to_sq, PROMO_BISHOP, SPECIAL_MOVE_FLAG_PROMOTION)
                    moves_buffer[ply, move_count + 3] = encode_move(from_sq, to_sq, PROMO_KNIGHT, SPECIAL_MOVE_FLAG_PROMOTION)
                    move_count += 4
                else:
                    moves_buffer[ply, move_count] = encode_move(from_sq, to_sq, 0, SPECIAL_MOVE_FLAG_NORMAL)
                    move_count += 1
                caps_west &= caps_west - np.uint64(1)

            caps_east = captures_east
            while caps_east:
                to_sq = get_lsb_index(caps_east)
                from_sq = to_sq - 9
                if to_sq >= 56:
                    moves_buffer[ply, move_count] = encode_move(from_sq, to_sq, PROMO_QUEEN, SPECIAL_MOVE_FLAG_PROMOTION)
                    moves_buffer[ply, move_count + 1] = encode_move(from_sq, to_sq, PROMO_ROOK, SPECIAL_MOVE_FLAG_PROMOTION)
                    moves_buffer[ply, move_count + 2] = encode_move(from_sq, to_sq, PROMO_BISHOP, SPECIAL_MOVE_FLAG_PROMOTION)
                    moves_buffer[ply, move_count + 3] = encode_move(from_sq, to_sq, PROMO_KNIGHT, SPECIAL_MOVE_FLAG_PROMOTION)
                    move_count += 4
                else:
                    moves_buffer[ply, move_count] = encode_move(from_sq, to_sq, 0, SPECIAL_MOVE_FLAG_NORMAL)
                    move_count += 1
                caps_east &= caps_east - np.uint64(1)

            if en_passant_square != 64:
                ep_target_bb = BB_SQUARES[np.uint8(en_passant_square)]
                ep_cap_bb = BB_SQUARES[np.uint8(en_passant_square - 8)]
                if ((ep_target_bb & block_targets) | (ep_cap_bb & capture_target)) != np.uint64(0):
                    west_attackers = ((wp_bb & NOT_A_FILE) << 7) & ep_target_bb
                    if west_attackers:
                        from_sq = np.uint8(en_passant_square - 7)
                        moves_buffer[ply, move_count] = encode_move(from_sq, np.uint8(en_passant_square), 0, SPECIAL_MOVE_FLAG_EN_PASSANT)
                        move_count += 1
                    east_attackers = ((wp_bb & NOT_H_FILE) << 9) & ep_target_bb
                    if east_attackers:
                        from_sq = np.uint8(en_passant_square - 9)
                        moves_buffer[ply, move_count] = encode_move(from_sq, np.uint8(en_passant_square), 0, SPECIAL_MOVE_FLAG_EN_PASSANT)
                        move_count += 1

            n_bb, b_bb, r_bb, q_bb = wn_bb, wb_bb, wr_bb, wq_bb
        else:
            all_single_pushes = (bp_bb >> 8) & empty_squares
            double_pushes = ((all_single_pushes & RANK_6) >> 8) & empty_squares & block_targets
            single_pushes = all_single_pushes & block_targets
            captures_west = ((bp_bb & NOT_H_FILE) >> 7) & capture_target
            captures_east = ((bp_bb & NOT_A_FILE) >> 9) & capture_target

            pushes = single_pushes
            while pushes:
                to_sq = get_lsb_index(pushes)
                from_sq = to_sq + 8
                if to_sq <= 7:
                    moves_buffer[ply, move_count] = encode_move(from_sq, to_sq, PROMO_QUEEN, SPECIAL_MOVE_FLAG_PROMOTION)
                    moves_buffer[ply, move_count + 1] = encode_move(from_sq, to_sq, PROMO_ROOK, SPECIAL_MOVE_FLAG_PROMOTION)
                    moves_buffer[ply, move_count + 2] = encode_move(from_sq, to_sq, PROMO_BISHOP, SPECIAL_MOVE_FLAG_PROMOTION)
                    moves_buffer[ply, move_count + 3] = encode_move(from_sq, to_sq, PROMO_KNIGHT, SPECIAL_MOVE_FLAG_PROMOTION)
                    move_count += 4
                else:
                    moves_buffer[ply, move_count] = encode_move(from_sq, to_sq, 0, SPECIAL_MOVE_FLAG_NORMAL)
                    move_count += 1
                pushes &= pushes - np.uint64(1)

            pushes = double_pushes
            while pushes:
                to_sq = get_lsb_index(pushes)
                from_sq = to_sq + 16
                moves_buffer[ply, move_count] = encode_move(from_sq, to_sq, 0, SPECIAL_MOVE_FLAG_NORMAL)
                move_count += 1
                pushes &= pushes - np.uint64(1)

            caps_west = captures_west
            while caps_west:
                to_sq = get_lsb_index(caps_west)
                from_sq = to_sq + 7
                if to_sq <= 7:
                    moves_buffer[ply, move_count] = encode_move(from_sq, to_sq, PROMO_QUEEN, SPECIAL_MOVE_FLAG_PROMOTION)
                    moves_buffer[ply, move_count + 1] = encode_move(from_sq, to_sq, PROMO_ROOK, SPECIAL_MOVE_FLAG_PROMOTION)
                    moves_buffer[ply, move_count + 2] = encode_move(from_sq, to_sq, PROMO_BISHOP, SPECIAL_MOVE_FLAG_PROMOTION)
                    moves_buffer[ply, move_count + 3] = encode_move(from_sq, to_sq, PROMO_KNIGHT, SPECIAL_MOVE_FLAG_PROMOTION)
                    move_count += 4
                else:
                    moves_buffer[ply, move_count] = encode_move(from_sq, to_sq, 0, SPECIAL_MOVE_FLAG_NORMAL)
                    move_count += 1
                caps_west &= caps_west - np.uint64(1)

            caps_east = captures_east
            while caps_east:
                to_sq = get_lsb_index(caps_east)
                from_sq = to_sq + 9
                if to_sq <= 7:
                    moves_buffer[ply, move_count] = encode_move(from_sq, to_sq, PROMO_QUEEN, SPECIAL_MOVE_FLAG_PROMOTION)
                    moves_buffer[ply, move_count + 1] = encode_move(from_sq, to_sq, PROMO_ROOK, SPECIAL_MOVE_FLAG_PROMOTION)
                    moves_buffer[ply, move_count + 2] = encode_move(from_sq, to_sq, PROMO_BISHOP, SPECIAL_MOVE_FLAG_PROMOTION)
                    moves_buffer[ply, move_count + 3] = encode_move(from_sq, to_sq, PROMO_KNIGHT, SPECIAL_MOVE_FLAG_PROMOTION)
                    move_count += 4
                else:
                    moves_buffer[ply, move_count] = encode_move(from_sq, to_sq, 0, SPECIAL_MOVE_FLAG_NORMAL)
                    move_count += 1
                caps_east &= caps_east - np.uint64(1)

            if en_passant_square != 64:
                ep_target_bb = BB_SQUARES[np.uint8(en_passant_square)]
                ep_cap_bb = BB_SQUARES[np.uint8(en_passant_square + 8)]
                if ((ep_target_bb & block_targets) | (ep_cap_bb & capture_target)) != np.uint64(0):
                    west_attackers = ((bp_bb & NOT_H_FILE) >> 7) & ep_target_bb
                    if west_attackers:
                        from_sq = np.uint8(en_passant_square + 7)
                        moves_buffer[ply, move_count] = encode_move(from_sq, np.uint8(en_passant_square), 0, SPECIAL_MOVE_FLAG_EN_PASSANT)
                        move_count += 1
                    east_attackers = ((bp_bb & NOT_A_FILE) >> 9) & ep_target_bb
                    if east_attackers:
                        from_sq = np.uint8(en_passant_square + 9)
                        moves_buffer[ply, move_count] = encode_move(from_sq, np.uint8(en_passant_square), 0, SPECIAL_MOVE_FLAG_EN_PASSANT)
                        move_count += 1

            n_bb, b_bb, r_bb, q_bb = bn_bb, bb_bb, br_bb, bq_bb

        move_count = _emit_piece_evasions(
            n_bb, b_bb, r_bb, q_bb, all_pieces_bb, evasion_targets, moves_buffer, ply, move_count
        )

    targets = KING_ATTACKS[king_sq] & ~own_pieces_bb & ~slider_attacks
    while targets:
        to_sq = get_lsb_index(targets)
        moves_buffer[ply, move_count] = encode_move(king_sq, to_sq, 0, SPECIAL_MOVE_FLAG_NORMAL)
        move_count += 1
        targets &= targets - np.uint64(1)

    return move_count


@numba.njit(cache=True, boundscheck=False, fastmath=True)
def generate_evasion_captures_buffer(piece_bbs, occupancy_bbs, game_state, moves_buffer, ply, checker_count, evasion_targets):
    """
    Generate pseudo-legal capture/queen-promotion evasions for staged MovePicker while in check.
    Exact disjoint complement of generate_evasion_quiets_buffer.
    """
    move_count = 0
    side_to_move = game_state[0]
    en_passant_square = game_state[2]

    (wp_bb, wn_bb, wb_bb, wr_bb, wq_bb, wk_bb,
     bp_bb, bn_bb, bb_bb, br_bb, bq_bb, bk_bb) = piece_bbs
    white_pieces_bb, black_pieces_bb, all_pieces_bb = occupancy_bbs

    opponent_pieces_bb = black_pieces_bb if side_to_move == WHITE else white_pieces_bb
    empty_squares = ~all_pieces_bb
    king_bb = wk_bb if side_to_move == WHITE else bk_bb
    if not king_bb:
        return 0
    king_sq = get_lsb_index(king_bb)

    slider_attacks = np.uint64(0)
    if checker_count == 1:
        capture_target = evasion_targets & opponent_pieces_bb
        block_targets = evasion_targets & empty_squares

        if side_to_move == WHITE:
            enemy_sliders = bb_bb | br_bb | bq_bb
        else:
            enemy_sliders = wb_bb | wr_bb | wq_bb
        if capture_target & enemy_sliders:
            checker_sq = get_lsb_index(capture_target)
            slider_attacks = LINE_BB[king_sq, checker_sq] & ~capture_target

        if side_to_move == WHITE:
            promo_pushes = ((wp_bb << 8) & empty_squares & block_targets) & RANK_8
            while promo_pushes:
                to_sq = get_lsb_index(promo_pushes)
                from_sq = to_sq - 8
                moves_buffer[ply, move_count] = encode_move(from_sq, to_sq, PROMO_QUEEN, SPECIAL_MOVE_FLAG_PROMOTION)
                move_count += 1
                promo_pushes &= promo_pushes - np.uint64(1)

            captures_west = ((wp_bb & NOT_A_FILE) << 7) & capture_target
            captures_east = ((wp_bb & NOT_H_FILE) << 9) & capture_target

            promo_caps_west = captures_west & RANK_8
            while promo_caps_west:
                to_sq = get_lsb_index(promo_caps_west)
                from_sq = to_sq - 7
                moves_buffer[ply, move_count] = encode_move(from_sq, to_sq, PROMO_QUEEN, SPECIAL_MOVE_FLAG_PROMOTION)
                moves_buffer[ply, move_count + 1] = encode_move(from_sq, to_sq, PROMO_ROOK, SPECIAL_MOVE_FLAG_PROMOTION)
                moves_buffer[ply, move_count + 2] = encode_move(from_sq, to_sq, PROMO_BISHOP, SPECIAL_MOVE_FLAG_PROMOTION)
                moves_buffer[ply, move_count + 3] = encode_move(from_sq, to_sq, PROMO_KNIGHT, SPECIAL_MOVE_FLAG_PROMOTION)
                move_count += 4
                promo_caps_west &= promo_caps_west - np.uint64(1)

            promo_caps_east = captures_east & RANK_8
            while promo_caps_east:
                to_sq = get_lsb_index(promo_caps_east)
                from_sq = to_sq - 9
                moves_buffer[ply, move_count] = encode_move(from_sq, to_sq, PROMO_QUEEN, SPECIAL_MOVE_FLAG_PROMOTION)
                moves_buffer[ply, move_count + 1] = encode_move(from_sq, to_sq, PROMO_ROOK, SPECIAL_MOVE_FLAG_PROMOTION)
                moves_buffer[ply, move_count + 2] = encode_move(from_sq, to_sq, PROMO_BISHOP, SPECIAL_MOVE_FLAG_PROMOTION)
                moves_buffer[ply, move_count + 3] = encode_move(from_sq, to_sq, PROMO_KNIGHT, SPECIAL_MOVE_FLAG_PROMOTION)
                move_count += 4
                promo_caps_east &= promo_caps_east - np.uint64(1)

            caps_west = captures_west & ~RANK_8
            while caps_west:
                to_sq = get_lsb_index(caps_west)
                from_sq = to_sq - 7
                moves_buffer[ply, move_count] = encode_move(from_sq, to_sq, 0, SPECIAL_MOVE_FLAG_NORMAL)
                move_count += 1
                caps_west &= caps_west - np.uint64(1)

            caps_east = captures_east & ~RANK_8
            while caps_east:
                to_sq = get_lsb_index(caps_east)
                from_sq = to_sq - 9
                moves_buffer[ply, move_count] = encode_move(from_sq, to_sq, 0, SPECIAL_MOVE_FLAG_NORMAL)
                move_count += 1
                caps_east &= caps_east - np.uint64(1)

            if en_passant_square != 64:
                ep_target_bb = BB_SQUARES[np.uint8(en_passant_square)]
                ep_cap_bb = BB_SQUARES[np.uint8(en_passant_square - 8)]
                if ((ep_target_bb & block_targets) | (ep_cap_bb & capture_target)) != np.uint64(0):
                    west_attackers = ((wp_bb & NOT_A_FILE) << 7) & ep_target_bb
                    if west_attackers:
                        from_sq = np.uint8(en_passant_square - 7)
                        moves_buffer[ply, move_count] = encode_move(from_sq, np.uint8(en_passant_square), 0, SPECIAL_MOVE_FLAG_EN_PASSANT)
                        move_count += 1
                    east_attackers = ((wp_bb & NOT_H_FILE) << 9) & ep_target_bb
                    if east_attackers:
                        from_sq = np.uint8(en_passant_square - 9)
                        moves_buffer[ply, move_count] = encode_move(from_sq, np.uint8(en_passant_square), 0, SPECIAL_MOVE_FLAG_EN_PASSANT)
                        move_count += 1

            n_bb, b_bb, r_bb, q_bb = wn_bb, wb_bb, wr_bb, wq_bb
        else:
            promo_pushes = ((bp_bb >> 8) & empty_squares & block_targets) & RANK_1
            while promo_pushes:
                to_sq = get_lsb_index(promo_pushes)
                from_sq = to_sq + 8
                moves_buffer[ply, move_count] = encode_move(from_sq, to_sq, PROMO_QUEEN, SPECIAL_MOVE_FLAG_PROMOTION)
                move_count += 1
                promo_pushes &= promo_pushes - np.uint64(1)

            captures_west = ((bp_bb & NOT_H_FILE) >> 7) & capture_target
            captures_east = ((bp_bb & NOT_A_FILE) >> 9) & capture_target

            promo_caps_west = captures_west & RANK_1
            while promo_caps_west:
                to_sq = get_lsb_index(promo_caps_west)
                from_sq = to_sq + 7
                moves_buffer[ply, move_count] = encode_move(from_sq, to_sq, PROMO_QUEEN, SPECIAL_MOVE_FLAG_PROMOTION)
                moves_buffer[ply, move_count + 1] = encode_move(from_sq, to_sq, PROMO_ROOK, SPECIAL_MOVE_FLAG_PROMOTION)
                moves_buffer[ply, move_count + 2] = encode_move(from_sq, to_sq, PROMO_BISHOP, SPECIAL_MOVE_FLAG_PROMOTION)
                moves_buffer[ply, move_count + 3] = encode_move(from_sq, to_sq, PROMO_KNIGHT, SPECIAL_MOVE_FLAG_PROMOTION)
                move_count += 4
                promo_caps_west &= promo_caps_west - np.uint64(1)

            promo_caps_east = captures_east & RANK_1
            while promo_caps_east:
                to_sq = get_lsb_index(promo_caps_east)
                from_sq = to_sq + 9
                moves_buffer[ply, move_count] = encode_move(from_sq, to_sq, PROMO_QUEEN, SPECIAL_MOVE_FLAG_PROMOTION)
                moves_buffer[ply, move_count + 1] = encode_move(from_sq, to_sq, PROMO_ROOK, SPECIAL_MOVE_FLAG_PROMOTION)
                moves_buffer[ply, move_count + 2] = encode_move(from_sq, to_sq, PROMO_BISHOP, SPECIAL_MOVE_FLAG_PROMOTION)
                moves_buffer[ply, move_count + 3] = encode_move(from_sq, to_sq, PROMO_KNIGHT, SPECIAL_MOVE_FLAG_PROMOTION)
                move_count += 4
                promo_caps_east &= promo_caps_east - np.uint64(1)

            caps_west = captures_west & ~RANK_1
            while caps_west:
                to_sq = get_lsb_index(caps_west)
                from_sq = to_sq + 7
                moves_buffer[ply, move_count] = encode_move(from_sq, to_sq, 0, SPECIAL_MOVE_FLAG_NORMAL)
                move_count += 1
                caps_west &= caps_west - np.uint64(1)

            caps_east = captures_east & ~RANK_1
            while caps_east:
                to_sq = get_lsb_index(caps_east)
                from_sq = to_sq + 9
                moves_buffer[ply, move_count] = encode_move(from_sq, to_sq, 0, SPECIAL_MOVE_FLAG_NORMAL)
                move_count += 1
                caps_east &= caps_east - np.uint64(1)

            if en_passant_square != 64:
                ep_target_bb = BB_SQUARES[np.uint8(en_passant_square)]
                ep_cap_bb = BB_SQUARES[np.uint8(en_passant_square + 8)]
                if ((ep_target_bb & block_targets) | (ep_cap_bb & capture_target)) != np.uint64(0):
                    west_attackers = ((bp_bb & NOT_H_FILE) >> 7) & ep_target_bb
                    if west_attackers:
                        from_sq = np.uint8(en_passant_square + 7)
                        moves_buffer[ply, move_count] = encode_move(from_sq, np.uint8(en_passant_square), 0, SPECIAL_MOVE_FLAG_EN_PASSANT)
                        move_count += 1
                    east_attackers = ((bp_bb & NOT_A_FILE) >> 9) & ep_target_bb
                    if east_attackers:
                        from_sq = np.uint8(en_passant_square + 9)
                        moves_buffer[ply, move_count] = encode_move(from_sq, np.uint8(en_passant_square), 0, SPECIAL_MOVE_FLAG_EN_PASSANT)
                        move_count += 1

            n_bb, b_bb, r_bb, q_bb = bn_bb, bb_bb, br_bb, bq_bb

        move_count = _emit_piece_evasions(
            n_bb, b_bb, r_bb, q_bb, all_pieces_bb, capture_target, moves_buffer, ply, move_count
        )

    capture_targets = KING_ATTACKS[king_sq] & opponent_pieces_bb & ~slider_attacks
    while capture_targets:
        to_sq = get_lsb_index(capture_targets)
        moves_buffer[ply, move_count] = encode_move(king_sq, to_sq, 0, SPECIAL_MOVE_FLAG_NORMAL)
        move_count += 1
        capture_targets &= capture_targets - np.uint64(1)

    return move_count


@numba.njit(cache=True, boundscheck=False, fastmath=True)
def generate_evasion_quiets_buffer(piece_bbs, occupancy_bbs, game_state, moves_buffer, ply, start_idx, checker_count, evasion_targets):
    """
    Generate pseudo-legal quiet check evasions (and quiet underpromotions) starting at start_idx.
    Exact disjoint complement of generate_evasion_captures_buffer.
    """
    move_count = start_idx
    side_to_move = game_state[0]

    (wp_bb, wn_bb, wb_bb, wr_bb, wq_bb, wk_bb,
     bp_bb, bn_bb, bb_bb, br_bb, bq_bb, bk_bb) = piece_bbs
    white_pieces_bb, black_pieces_bb, all_pieces_bb = occupancy_bbs

    opponent_pieces_bb = black_pieces_bb if side_to_move == WHITE else white_pieces_bb
    empty_squares = ~all_pieces_bb
    king_bb = wk_bb if side_to_move == WHITE else bk_bb
    if not king_bb:
        return move_count
    king_sq = get_lsb_index(king_bb)

    slider_attacks = np.uint64(0)
    if checker_count == 1:
        capture_target = evasion_targets & opponent_pieces_bb
        block_targets = evasion_targets & empty_squares

        if side_to_move == WHITE:
            enemy_sliders = bb_bb | br_bb | bq_bb
        else:
            enemy_sliders = wb_bb | wr_bb | wq_bb
        if capture_target & enemy_sliders:
            checker_sq = get_lsb_index(capture_target)
            slider_attacks = LINE_BB[king_sq, checker_sq] & ~capture_target

        if block_targets != np.uint64(0):
            if side_to_move == WHITE:
                all_single_pushes = (wp_bb << 8) & empty_squares
                double_pushes = ((all_single_pushes & RANK_3) << 8) & empty_squares & block_targets
                single_pushes = all_single_pushes & block_targets

                pushes = single_pushes & ~RANK_8
                while pushes:
                    to_sq = get_lsb_index(pushes)
                    from_sq = to_sq - 8
                    moves_buffer[ply, move_count] = encode_move(from_sq, to_sq, 0, SPECIAL_MOVE_FLAG_NORMAL)
                    move_count += 1
                    pushes &= pushes - np.uint64(1)

                quiet_underpromos = single_pushes & RANK_8
                while quiet_underpromos:
                    to_sq = get_lsb_index(quiet_underpromos)
                    from_sq = to_sq - 8
                    moves_buffer[ply, move_count] = encode_move(from_sq, to_sq, PROMO_ROOK, SPECIAL_MOVE_FLAG_PROMOTION)
                    moves_buffer[ply, move_count + 1] = encode_move(from_sq, to_sq, PROMO_BISHOP, SPECIAL_MOVE_FLAG_PROMOTION)
                    moves_buffer[ply, move_count + 2] = encode_move(from_sq, to_sq, PROMO_KNIGHT, SPECIAL_MOVE_FLAG_PROMOTION)
                    move_count += 3
                    quiet_underpromos &= quiet_underpromos - np.uint64(1)

                pushes = double_pushes
                while pushes:
                    to_sq = get_lsb_index(pushes)
                    from_sq = to_sq - 16
                    moves_buffer[ply, move_count] = encode_move(from_sq, to_sq, 0, SPECIAL_MOVE_FLAG_NORMAL)
                    move_count += 1
                    pushes &= pushes - np.uint64(1)

                n_bb, b_bb, r_bb, q_bb = wn_bb, wb_bb, wr_bb, wq_bb
            else:
                all_single_pushes = (bp_bb >> 8) & empty_squares
                double_pushes = ((all_single_pushes & RANK_6) >> 8) & empty_squares & block_targets
                single_pushes = all_single_pushes & block_targets

                pushes = single_pushes & ~RANK_1
                while pushes:
                    to_sq = get_lsb_index(pushes)
                    from_sq = to_sq + 8
                    moves_buffer[ply, move_count] = encode_move(from_sq, to_sq, 0, SPECIAL_MOVE_FLAG_NORMAL)
                    move_count += 1
                    pushes &= pushes - np.uint64(1)

                quiet_underpromos = single_pushes & RANK_1
                while quiet_underpromos:
                    to_sq = get_lsb_index(quiet_underpromos)
                    from_sq = to_sq + 8
                    moves_buffer[ply, move_count] = encode_move(from_sq, to_sq, PROMO_ROOK, SPECIAL_MOVE_FLAG_PROMOTION)
                    moves_buffer[ply, move_count + 1] = encode_move(from_sq, to_sq, PROMO_BISHOP, SPECIAL_MOVE_FLAG_PROMOTION)
                    moves_buffer[ply, move_count + 2] = encode_move(from_sq, to_sq, PROMO_KNIGHT, SPECIAL_MOVE_FLAG_PROMOTION)
                    move_count += 3
                    quiet_underpromos &= quiet_underpromos - np.uint64(1)

                pushes = double_pushes
                while pushes:
                    to_sq = get_lsb_index(pushes)
                    from_sq = to_sq + 16
                    moves_buffer[ply, move_count] = encode_move(from_sq, to_sq, 0, SPECIAL_MOVE_FLAG_NORMAL)
                    move_count += 1
                    pushes &= pushes - np.uint64(1)

                n_bb, b_bb, r_bb, q_bb = bn_bb, bb_bb, br_bb, bq_bb

            move_count = _emit_piece_evasions(
                n_bb, b_bb, r_bb, q_bb, all_pieces_bb, block_targets, moves_buffer, ply, move_count
            )

    targets = KING_ATTACKS[king_sq] & empty_squares & ~slider_attacks
    while targets:
        to_sq = get_lsb_index(targets)
        moves_buffer[ply, move_count] = encode_move(king_sq, to_sq, 0, SPECIAL_MOVE_FLAG_NORMAL)
        move_count += 1
        targets &= targets - np.uint64(1)

    return move_count


@numba.njit(cache=True, boundscheck=False, fastmath=True)
def generate_legal_moves_buffer(piece_bbs, occupancy_bbs, game_state, moves_buffer, ply):
    """
    Generates all fully legal moves for the current position into the provided buffer at the given ply.
    Returns the count of legal moves.
    """
    side_to_move = game_state[0]
    opponent_side = 1 - side_to_move
    king_bb = piece_bbs[5] if side_to_move == WHITE else piece_bbs[11]
    if king_bb:
        original_king_sq = get_lsb_index(king_bb)
        in_check = is_square_attacked(piece_bbs, occupancy_bbs, int(original_king_sq), int(opponent_side))
    else:
        original_king_sq = np.int8(-1)
        in_check = False

    if in_check:
        move_count = generate_evasions_buffer(piece_bbs, occupancy_bbs, game_state, moves_buffer, ply)
    else:
        move_count = generate_pseudo_legal_moves_buffer(piece_bbs, occupancy_bbs, game_state, moves_buffer, ply)

    legal_move_count = 0
    pinned = get_pinned_pieces(piece_bbs, occupancy_bbs, int(side_to_move))
    all_pieces_bb = occupancy_bbs[2]
    occ_without_king = all_pieces_bb ^ king_bb

    for i in range(move_count):
        move = moves_buffer[ply, i]
        from_sq = get_from_square(move)
        to_sq = get_to_square(move)
        flag = get_special_move_flag(move)

        if in_check:
            if from_sq == original_king_sq:
                if not is_square_attacked_with_occ(piece_bbs, to_sq, occ_without_king, opponent_side):
                    moves_buffer[ply, legal_move_count] = move
                    legal_move_count += 1
            elif flag != SPECIAL_MOVE_FLAG_EN_PASSANT:
                if (pinned & BB_SQUARES[from_sq]) == np.uint64(0):
                    moves_buffer[ply, legal_move_count] = move
                    legal_move_count += 1
            else:
                unmake_info = make_move(piece_bbs, occupancy_bbs, game_state, move)
                if not is_square_attacked(piece_bbs, occupancy_bbs, int(original_king_sq), int(game_state[0])):
                    moves_buffer[ply, legal_move_count] = move
                    legal_move_count += 1
                unmake_move(piece_bbs, occupancy_bbs, game_state, move, unmake_info)
        else:
            if from_sq != original_king_sq and flag != SPECIAL_MOVE_FLAG_EN_PASSANT:
                if (pinned & BB_SQUARES[from_sq]) == np.uint64(0) or (LINE_BB[from_sq, to_sq] & king_bb) != np.uint64(0):
                    moves_buffer[ply, legal_move_count] = move
                    legal_move_count += 1
            elif from_sq == original_king_sq and flag != SPECIAL_MOVE_FLAG_CASTLING:
                if not is_square_attacked_with_occ(piece_bbs, to_sq, occ_without_king, opponent_side):
                    moves_buffer[ply, legal_move_count] = move
                    legal_move_count += 1
            elif flag == SPECIAL_MOVE_FLAG_CASTLING:
                mid_sq = (from_sq + to_sq) >> 1
                if (not is_square_attacked(piece_bbs, occupancy_bbs, int(mid_sq), int(opponent_side))
                        and not is_square_attacked(piece_bbs, occupancy_bbs, int(to_sq), int(opponent_side))):
                    moves_buffer[ply, legal_move_count] = move
                    legal_move_count += 1
            else:
                ep_cap_sq = (from_sq & 56) | (to_sq & 7)
                occ_ep = (all_pieces_bb ^ BB_SQUARES[from_sq] ^ BB_SQUARES[ep_cap_sq]) | BB_SQUARES[to_sq]
                if not is_square_attacked_with_occ(piece_bbs, original_king_sq, occ_ep, opponent_side):
                    moves_buffer[ply, legal_move_count] = move
                    legal_move_count += 1

    return legal_move_count
 
 
def generate_legal_moves(piece_bbs, occupancy_bbs, game_state):
    """
    Wrapper for generate_legal_moves_buffer to maintain compatibility.
    Allocates a new array.
    """
    moves = np.zeros((1, 256), dtype=np.uint16)
    count = generate_legal_moves_buffer(piece_bbs, occupancy_bbs, game_state, moves, 0)
    return moves[0, :count]


@numba.njit(cache=True, boundscheck=False, fastmath=True)
def _is_in_check_jit(piece_bbs, occupancy_bbs, game_state):
    """
    Checks if the current side to move is in check.
    """
    side_to_move = game_state[0]
    king_bb = piece_bbs[5] if side_to_move == WHITE else piece_bbs[11]
    if king_bb == 0: # Should not happen in a legal position
        return False
    king_sq = get_lsb_index(king_bb)
    return is_square_attacked(piece_bbs, occupancy_bbs, int(king_sq), int(1 - side_to_move))

def is_in_check(piece_bbs, occupancy_bbs, game_state):
    return _is_in_check_jit(piece_bbs, occupancy_bbs, game_state)


@numba.njit(numba.boolean(piece_bbs_signature), cache=True, boundscheck=False, fastmath=True)
def has_sufficient_material(piece_bbs):
    """
    Checks if either side has sufficient mating material.
    If not, the position is a draw by insufficient material.
    """
    # Pawns, Rooks, Queens are sufficient material.
    if (piece_bbs[0] | piece_bbs[3] | piece_bbs[4] |
        piece_bbs[6] | piece_bbs[9] | piece_bbs[10]) != np.uint64(0):
        return True

    # Count minor pieces (Knights, Bishops) using hardware-accelerated local popcount
    w_knights = piece_bbs[1]
    w_bishops = piece_bbs[2]
    b_knights = piece_bbs[7]
    b_bishops = piece_bbs[8]

    wn_cnt = count_bits(w_knights)
    wb_cnt = count_bits(w_bishops)
    bn_cnt = count_bits(b_knights)
    bb_cnt = count_bits(b_bishops)

    w_minors = wn_cnt + wb_cnt
    b_minors = bn_cnt + bb_cnt

    # Either side has at least two minor pieces -> sufficient.
    if w_minors > 1 or b_minors > 1:
        return True

    # Both sides have at least one minor piece (i.e. exactly 1 minor piece each:
    # Knight vs Knight, Knight vs Bishop, Bishop vs Knight, Bishop vs Bishop).
    if w_minors == 1 and b_minors == 1:
        # The ONLY 1-minor vs 1-minor dead position is Bishop vs Bishop of the same color.
        if wb_cnt == 1 and bb_cnt == 1:
            light_squares = np.uint64(0x55AA55AA55AA55AA)
            w_light = (w_bishops & light_squares) != np.uint64(0)
            b_light = (b_bishops & light_squares) != np.uint64(0)
            if w_light == b_light:
                return False  # Same color bishops -> dead position (insufficient)
            return True  # Opposite color bishops -> can mate
        # Knight vs Knight, Knight vs Bishop, Bishop vs Knight -> can mate (sufficient)
        return True

    # King + Bishop vs King, King + Knight vs King, King vs King -> insufficient.
    return False


@numba.njit(cache=True, boundscheck=False, fastmath=True)
def generate_pseudo_legal_quiets_buffer(piece_bbs, occupancy_bbs, game_state, moves_buffer, ply, start_idx):
    """
    Generates all pseudo-legal quiet moves (non-captures, non-promotions) for the current position into the provided buffer starting at start_idx.
    Returns the updated total move count.
    """
    move_count = start_idx
    
    side_to_move = game_state[0]
    castling_rights = game_state[1]
    en_passant_square = game_state[2]
    
    (wp_bb, wn_bb, wb_bb, wr_bb, wq_bb, wk_bb, 
     bp_bb, bn_bb, bb_bb, br_bb, bq_bb, bk_bb) = piece_bbs
     
    # Optimization: Unpack all 3 elements. occupancy_bbs[2] is the pre-calculated union of white and black pieces.
    white_pieces_bb, black_pieces_bb, all_pieces_bb = occupancy_bbs

    own_pieces_bb = white_pieces_bb if side_to_move == WHITE else black_pieces_bb
    empty_squares = ~all_pieces_bb
    WK, WQ, BK, BQ = 1, 2, 4, 8

    # --- Pseudo-legal quiet move generation ---
    if side_to_move == WHITE:
        # --- Pawn Moves ---
        single_pushes = (wp_bb << 8) & empty_squares
        double_pushes = ((single_pushes & RANK_3) << 8) & empty_squares

        # Single Pushes (non-promotion and quiet underpromotions; quiet queen promotions are in captures_buffer)
        pushes = single_pushes & ~RANK_8
        while pushes:
            to_sq = get_lsb_index(pushes)
            from_sq = to_sq - 8
            moves_buffer[ply, move_count] = encode_move(from_sq, to_sq, 0, SPECIAL_MOVE_FLAG_NORMAL)
            move_count += 1
            pushes &= (pushes - np.uint64(1))

        quiet_underpromos = single_pushes & RANK_8
        while quiet_underpromos:
            to_sq = get_lsb_index(quiet_underpromos)
            from_sq = to_sq - 8
            moves_buffer[ply, move_count] = encode_move(from_sq, to_sq, PROMO_ROOK, SPECIAL_MOVE_FLAG_PROMOTION)
            moves_buffer[ply, move_count + 1] = encode_move(from_sq, to_sq, PROMO_BISHOP, SPECIAL_MOVE_FLAG_PROMOTION)
            moves_buffer[ply, move_count + 2] = encode_move(from_sq, to_sq, PROMO_KNIGHT, SPECIAL_MOVE_FLAG_PROMOTION)
            move_count += 3
            quiet_underpromos &= (quiet_underpromos - np.uint64(1))
        
        # Double Pushes
        pushes = double_pushes
        while pushes:
            to_sq = get_lsb_index(pushes)
            from_sq = to_sq - 16
            moves_buffer[ply, move_count] = encode_move(from_sq, to_sq, 0, SPECIAL_MOVE_FLAG_NORMAL); move_count += 1
            pushes &= (pushes - np.uint64(1))

        # --- Castling (attack checks deferred to legal filter / search, T-3) ---
        if (castling_rights & WK) and not (all_pieces_bb & 0x60):
            moves_buffer[ply, move_count] = encode_move(4, 6, 0, SPECIAL_MOVE_FLAG_CASTLING)
            move_count += 1
        if (castling_rights & WQ) and not (all_pieces_bb & 0xE):
            moves_buffer[ply, move_count] = encode_move(4, 2, 0, SPECIAL_MOVE_FLAG_CASTLING)
            move_count += 1

    else: # BLACK
        # --- Pawn Moves ---
        single_pushes = (bp_bb >> 8) & empty_squares
        double_pushes = ((single_pushes & RANK_6) >> 8) & empty_squares

        # Single Pushes (non-promotion and quiet underpromotions; quiet queen promotions are in captures_buffer)
        pushes = single_pushes & ~RANK_1
        while pushes:
            to_sq = get_lsb_index(pushes)
            from_sq = to_sq + 8
            moves_buffer[ply, move_count] = encode_move(from_sq, to_sq, 0, SPECIAL_MOVE_FLAG_NORMAL)
            move_count += 1
            pushes &= (pushes - np.uint64(1))

        quiet_underpromos = single_pushes & RANK_1
        while quiet_underpromos:
            to_sq = get_lsb_index(quiet_underpromos)
            from_sq = to_sq + 8
            moves_buffer[ply, move_count] = encode_move(from_sq, to_sq, PROMO_ROOK, SPECIAL_MOVE_FLAG_PROMOTION)
            moves_buffer[ply, move_count + 1] = encode_move(from_sq, to_sq, PROMO_BISHOP, SPECIAL_MOVE_FLAG_PROMOTION)
            moves_buffer[ply, move_count + 2] = encode_move(from_sq, to_sq, PROMO_KNIGHT, SPECIAL_MOVE_FLAG_PROMOTION)
            move_count += 3
            quiet_underpromos &= (quiet_underpromos - np.uint64(1))
        
        # Double Pushes
        pushes = double_pushes
        while pushes:
            to_sq = get_lsb_index(pushes)
            from_sq = to_sq + 16
            moves_buffer[ply, move_count] = encode_move(from_sq, to_sq, 0, SPECIAL_MOVE_FLAG_NORMAL); move_count += 1
            pushes &= (pushes - np.uint64(1))

        # --- Castling (attack checks deferred to legal filter / search, T-3) ---
        if (castling_rights & BK) and not (all_pieces_bb & 0x6000000000000000):
            moves_buffer[ply, move_count] = encode_move(60, 62, 0, SPECIAL_MOVE_FLAG_CASTLING)
            move_count += 1
        if (castling_rights & BQ) and not (all_pieces_bb & 0xE00000000000000):
            moves_buffer[ply, move_count] = encode_move(60, 58, 0, SPECIAL_MOVE_FLAG_CASTLING)
            move_count += 1

    # --- Leaper Moves (Knights, Bishops, Rooks, Queens, Kings) ---
    if side_to_move == WHITE:
        n_bb, b_bb, r_bb, q_bb, k_bb = wn_bb, wb_bb, wr_bb, wq_bb, wk_bb
    else:
        n_bb, b_bb, r_bb, q_bb, k_bb = bn_bb, bb_bb, br_bb, bq_bb, bk_bb

    bb = n_bb
    while bb:
        from_sq = get_lsb_index(bb)
        targets = KNIGHT_ATTACKS[from_sq] & empty_squares
        while targets:
            to_sq = get_lsb_index(targets)
            moves_buffer[ply, move_count] = encode_move(from_sq, to_sq, 0, SPECIAL_MOVE_FLAG_NORMAL)
            move_count += 1
            targets &= (targets - np.uint64(1))
        bb &= (bb - np.uint64(1))

    bb = b_bb
    while bb:
        from_sq = get_lsb_index(bb)
        targets = get_bishop_attacks(from_sq, all_pieces_bb) & empty_squares
        while targets:
            to_sq = get_lsb_index(targets)
            moves_buffer[ply, move_count] = encode_move(from_sq, to_sq, 0, SPECIAL_MOVE_FLAG_NORMAL)
            move_count += 1
            targets &= (targets - np.uint64(1))
        bb &= (bb - np.uint64(1))

    bb = r_bb
    while bb:
        from_sq = get_lsb_index(bb)
        targets = get_rook_attacks(from_sq, all_pieces_bb) & empty_squares
        while targets:
            to_sq = get_lsb_index(targets)
            moves_buffer[ply, move_count] = encode_move(from_sq, to_sq, 0, SPECIAL_MOVE_FLAG_NORMAL)
            move_count += 1
            targets &= (targets - np.uint64(1))
        bb &= (bb - np.uint64(1))

    bb = q_bb
    while bb:
        from_sq = get_lsb_index(bb)
        targets = get_queen_attacks(from_sq, all_pieces_bb) & empty_squares
        while targets:
            to_sq = get_lsb_index(targets)
            moves_buffer[ply, move_count] = encode_move(from_sq, to_sq, 0, SPECIAL_MOVE_FLAG_NORMAL)
            move_count += 1
            targets &= (targets - np.uint64(1))
        bb &= (bb - np.uint64(1))

    bb = k_bb
    if bb:
        from_sq = get_lsb_index(bb)
        targets = KING_ATTACKS[from_sq] & empty_squares
        while targets:
            to_sq = get_lsb_index(targets)
            moves_buffer[ply, move_count] = encode_move(from_sq, to_sq, 0, SPECIAL_MOVE_FLAG_NORMAL)
            move_count += 1
            targets &= (targets - np.uint64(1))
    
    return move_count

@numba.njit(cache=True, boundscheck=False, fastmath=True)
def generate_pseudo_legal_captures_buffer(piece_bbs, occupancy_bbs, game_state, moves_buffer, ply):
    """
    Generates all pseudo-legal capture and promotion moves for the current position into the provided buffer at the given ply.
    This is used in quiescence search.
    Returns the count of legal moves.
    """
    move_count = 0

    side_to_move = game_state[0]
    en_passant_square = game_state[2]

    (wp_bb, wn_bb, wb_bb, wr_bb, wq_bb, wk_bb,
     bp_bb, bn_bb, bb_bb, br_bb, bq_bb, bk_bb) = piece_bbs

    # Optimization: Unpack all 3 elements. occupancy_bbs[2] is the pre-calculated union of white and black pieces.
    white_pieces_bb, black_pieces_bb, all_pieces_bb = occupancy_bbs

    opponent_pieces_bb = black_pieces_bb if side_to_move == WHITE else white_pieces_bb
    own_pieces_bb = white_pieces_bb if side_to_move == WHITE else black_pieces_bb

    if side_to_move == WHITE:
        # --- Pawn Captures & Promotions ---
        single_pushes = (wp_bb << 8) & ~all_pieces_bb
        captures_west = ((wp_bb & NOT_A_FILE) << 7) & opponent_pieces_bb
        captures_east = ((wp_bb & NOT_H_FILE) << 9) & opponent_pieces_bb

        # Promotion via single push (quiet queen promotion only; underpromotions in quiets_buffer)
        promo_pushes = single_pushes & RANK_8
        while promo_pushes:
            to_sq = get_lsb_index(promo_pushes)
            from_sq = to_sq - 8
            moves_buffer[ply, move_count] = encode_move(from_sq, to_sq, PROMO_QUEEN, SPECIAL_MOVE_FLAG_PROMOTION)
            move_count += 1
            promo_pushes &= (promo_pushes - np.uint64(1))

        # Capture Promotions
        promo_caps_west = captures_west & RANK_8
        while promo_caps_west:
            to_sq = get_lsb_index(promo_caps_west)
            from_sq = to_sq - 7
            moves_buffer[ply, move_count] = encode_move(from_sq, to_sq, PROMO_QUEEN, SPECIAL_MOVE_FLAG_PROMOTION)
            moves_buffer[ply, move_count + 1] = encode_move(from_sq, to_sq, PROMO_ROOK, SPECIAL_MOVE_FLAG_PROMOTION)
            moves_buffer[ply, move_count + 2] = encode_move(from_sq, to_sq, PROMO_BISHOP, SPECIAL_MOVE_FLAG_PROMOTION)
            moves_buffer[ply, move_count + 3] = encode_move(from_sq, to_sq, PROMO_KNIGHT, SPECIAL_MOVE_FLAG_PROMOTION)
            move_count += 4
            promo_caps_west &= (promo_caps_west - np.uint64(1))

        promo_caps_east = captures_east & RANK_8
        while promo_caps_east:
            to_sq = get_lsb_index(promo_caps_east)
            from_sq = to_sq - 9
            moves_buffer[ply, move_count] = encode_move(from_sq, to_sq, PROMO_QUEEN, SPECIAL_MOVE_FLAG_PROMOTION)
            moves_buffer[ply, move_count + 1] = encode_move(from_sq, to_sq, PROMO_ROOK, SPECIAL_MOVE_FLAG_PROMOTION)
            moves_buffer[ply, move_count + 2] = encode_move(from_sq, to_sq, PROMO_BISHOP, SPECIAL_MOVE_FLAG_PROMOTION)
            moves_buffer[ply, move_count + 3] = encode_move(from_sq, to_sq, PROMO_KNIGHT, SPECIAL_MOVE_FLAG_PROMOTION)
            move_count += 4
            promo_caps_east &= (promo_caps_east - np.uint64(1))

        # Regular Captures (non-promotion)
        caps_west = captures_west & ~RANK_8
        while caps_west:
            to_sq = get_lsb_index(caps_west)
            from_sq = to_sq - 7
            moves_buffer[ply, move_count] = encode_move(from_sq, to_sq, 0, SPECIAL_MOVE_FLAG_NORMAL)
            move_count += 1
            caps_west &= (caps_west - np.uint64(1))

        caps_east = captures_east & ~RANK_8
        while caps_east:
            to_sq = get_lsb_index(caps_east)
            from_sq = to_sq - 9
            moves_buffer[ply, move_count] = encode_move(from_sq, to_sq, 0, SPECIAL_MOVE_FLAG_NORMAL)
            move_count += 1
            caps_east &= (caps_east - np.uint64(1))

        # En Passant
        if en_passant_square != 64:
            ep_target_bb = BB_SQUARES[np.uint8(en_passant_square)]
            west_attackers = ((wp_bb & NOT_A_FILE) << 7) & ep_target_bb
            if west_attackers:
                from_sq = np.uint8(en_passant_square - 7)
                moves_buffer[ply, move_count] = encode_move(from_sq, np.uint8(en_passant_square), 0, SPECIAL_MOVE_FLAG_EN_PASSANT); move_count += 1
            east_attackers = ((wp_bb & NOT_H_FILE) << 9) & ep_target_bb
            if east_attackers:
                from_sq = np.uint8(en_passant_square - 9)
                moves_buffer[ply, move_count] = encode_move(from_sq, np.uint8(en_passant_square), 0, SPECIAL_MOVE_FLAG_EN_PASSANT); move_count += 1

    else: # BLACK
        # --- Pawn Captures & Promotions ---
        single_pushes = (bp_bb >> 8) & ~all_pieces_bb
        captures_west = ((bp_bb & NOT_H_FILE) >> 7) & opponent_pieces_bb
        captures_east = ((bp_bb & NOT_A_FILE) >> 9) & opponent_pieces_bb

        # Promotion via single push (quiet queen promotion only; underpromotions in quiets_buffer)
        promo_pushes = single_pushes & RANK_1
        while promo_pushes:
            to_sq = get_lsb_index(promo_pushes)
            from_sq = to_sq + 8
            moves_buffer[ply, move_count] = encode_move(from_sq, to_sq, PROMO_QUEEN, SPECIAL_MOVE_FLAG_PROMOTION)
            move_count += 1
            promo_pushes &= (promo_pushes - np.uint64(1))

        # Capture Promotions
        promo_caps_west = captures_west & RANK_1
        while promo_caps_west:
            to_sq = get_lsb_index(promo_caps_west)
            from_sq = to_sq + 7
            moves_buffer[ply, move_count] = encode_move(from_sq, to_sq, PROMO_QUEEN, SPECIAL_MOVE_FLAG_PROMOTION)
            moves_buffer[ply, move_count + 1] = encode_move(from_sq, to_sq, PROMO_ROOK, SPECIAL_MOVE_FLAG_PROMOTION)
            moves_buffer[ply, move_count + 2] = encode_move(from_sq, to_sq, PROMO_BISHOP, SPECIAL_MOVE_FLAG_PROMOTION)
            moves_buffer[ply, move_count + 3] = encode_move(from_sq, to_sq, PROMO_KNIGHT, SPECIAL_MOVE_FLAG_PROMOTION)
            move_count += 4
            promo_caps_west &= (promo_caps_west - np.uint64(1))

        promo_caps_east = captures_east & RANK_1
        while promo_caps_east:
            to_sq = get_lsb_index(promo_caps_east)
            from_sq = to_sq + 9
            moves_buffer[ply, move_count] = encode_move(from_sq, to_sq, PROMO_QUEEN, SPECIAL_MOVE_FLAG_PROMOTION)
            moves_buffer[ply, move_count + 1] = encode_move(from_sq, to_sq, PROMO_ROOK, SPECIAL_MOVE_FLAG_PROMOTION)
            moves_buffer[ply, move_count + 2] = encode_move(from_sq, to_sq, PROMO_BISHOP, SPECIAL_MOVE_FLAG_PROMOTION)
            moves_buffer[ply, move_count + 3] = encode_move(from_sq, to_sq, PROMO_KNIGHT, SPECIAL_MOVE_FLAG_PROMOTION)
            move_count += 4
            promo_caps_east &= (promo_caps_east - np.uint64(1))

        # Regular Captures (non-promotion)
        caps_west = captures_west & ~RANK_1
        while caps_west:
            to_sq = get_lsb_index(caps_west)
            from_sq = to_sq + 7
            moves_buffer[ply, move_count] = encode_move(from_sq, to_sq, 0, SPECIAL_MOVE_FLAG_NORMAL)
            move_count += 1
            caps_west &= (caps_west - np.uint64(1))

        caps_east = captures_east & ~RANK_1
        while caps_east:
            to_sq = get_lsb_index(caps_east)
            from_sq = to_sq + 9
            moves_buffer[ply, move_count] = encode_move(from_sq, to_sq, 0, SPECIAL_MOVE_FLAG_NORMAL)
            move_count += 1
            caps_east &= (caps_east - np.uint64(1))

        # En Passant
        if en_passant_square != 64:
            ep_target_bb = BB_SQUARES[np.uint8(en_passant_square)]
            west_attackers = ((bp_bb & NOT_H_FILE) >> 7) & ep_target_bb
            if west_attackers:
                from_sq = np.uint8(en_passant_square + 7)
                moves_buffer[ply, move_count] = encode_move(from_sq, np.uint8(en_passant_square), 0, SPECIAL_MOVE_FLAG_EN_PASSANT); move_count += 1
            east_attackers = ((bp_bb & NOT_A_FILE) >> 9) & ep_target_bb
            if east_attackers:
                from_sq = np.uint8(en_passant_square + 9)
                moves_buffer[ply, move_count] = encode_move(from_sq, np.uint8(en_passant_square), 0, SPECIAL_MOVE_FLAG_EN_PASSANT); move_count += 1

    # --- Piece Captures (Knights, Bishops, Rooks, Queens, Kings; ray pre-filtered) ---
    bb = wn_bb if side_to_move == WHITE else bn_bb
    while bb:
        from_sq = get_lsb_index(bb)
        capture_targets = KNIGHT_ATTACKS[from_sq] & opponent_pieces_bb
        while capture_targets:
            to_sq = get_lsb_index(capture_targets)
            moves_buffer[ply, move_count] = encode_move(from_sq, to_sq, 0, SPECIAL_MOVE_FLAG_NORMAL)
            move_count += 1
            capture_targets &= (capture_targets - np.uint64(1))
        bb &= (bb - np.uint64(1))

    bb = wb_bb if side_to_move == WHITE else bb_bb
    while bb:
        from_sq = get_lsb_index(bb)
        if BISHOP_RAYS[from_sq] & opponent_pieces_bb:
            capture_targets = get_bishop_attacks(from_sq, all_pieces_bb) & opponent_pieces_bb
            while capture_targets:
                to_sq = get_lsb_index(capture_targets)
                moves_buffer[ply, move_count] = encode_move(from_sq, to_sq, 0, SPECIAL_MOVE_FLAG_NORMAL)
                move_count += 1
                capture_targets &= (capture_targets - np.uint64(1))
        bb &= (bb - np.uint64(1))

    bb = wr_bb if side_to_move == WHITE else br_bb
    while bb:
        from_sq = get_lsb_index(bb)
        if ROOK_RAYS[from_sq] & opponent_pieces_bb:
            capture_targets = get_rook_attacks(from_sq, all_pieces_bb) & opponent_pieces_bb
            while capture_targets:
                to_sq = get_lsb_index(capture_targets)
                moves_buffer[ply, move_count] = encode_move(from_sq, to_sq, 0, SPECIAL_MOVE_FLAG_NORMAL)
                move_count += 1
                capture_targets &= (capture_targets - np.uint64(1))
        bb &= (bb - np.uint64(1))

    bb = wq_bb if side_to_move == WHITE else bq_bb
    while bb:
        from_sq = get_lsb_index(bb)
        targets = np.uint64(0)
        if BISHOP_RAYS[from_sq] & opponent_pieces_bb:
            targets |= get_bishop_attacks(from_sq, all_pieces_bb)
        if ROOK_RAYS[from_sq] & opponent_pieces_bb:
            targets |= get_rook_attacks(from_sq, all_pieces_bb)
        capture_targets = targets & opponent_pieces_bb
        while capture_targets:
            to_sq = get_lsb_index(capture_targets)
            moves_buffer[ply, move_count] = encode_move(from_sq, to_sq, 0, SPECIAL_MOVE_FLAG_NORMAL)
            move_count += 1
            capture_targets &= (capture_targets - np.uint64(1))
        bb &= (bb - np.uint64(1))

    bb = wk_bb if side_to_move == WHITE else bk_bb
    if bb:
        from_sq = get_lsb_index(bb)
        capture_targets = KING_ATTACKS[from_sq] & opponent_pieces_bb
        while capture_targets:
            to_sq = get_lsb_index(capture_targets)
            moves_buffer[ply, move_count] = encode_move(from_sq, to_sq, 0, SPECIAL_MOVE_FLAG_NORMAL)
            move_count += 1
            capture_targets &= (capture_targets - np.uint64(1))

    return move_count
