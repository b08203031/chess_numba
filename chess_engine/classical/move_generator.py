# chess_engine/move_generator.py
import numpy as np
import numba

from chess_engine.classical.move import (
    encode_move, SPECIAL_MOVE_FLAG_NORMAL, SPECIAL_MOVE_FLAG_PROMOTION,
    SPECIAL_MOVE_FLAG_EN_PASSANT, SPECIAL_MOVE_FLAG_CASTLING,
    PROMO_QUEEN, PROMO_ROOK, PROMO_BISHOP, PROMO_KNIGHT,
    get_from_square, get_to_square, get_special_move_flag, get_promotion_piece,
)
from chess_engine.classical.board_operations import make_move, unmake_move
from chess_engine.classical.engine_types import (
    piece_bbs_signature, occupancy_bbs_signature, game_state_signature,
    _pb, _ob, _gs, int_to_ptr, array_data_ptr, njit_sig,
    register_shared_table, make_sym_loader_1d, make_sym_loader_2d, make_direct_sym_caller,
)
from chess_engine.classical.constants import BB_SQUARES, ROOK, QUEEN, BISHOP, KING, KNIGHT, PAWN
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

from chess_engine.classical.bitboard_utils import (
    get_lsb_index, count_bits, SQUARES_BETWEEN, ROOK_RAYS, BISHOP_RAYS,
    LINE_BB, HAS_FAST_BMI2, pext_u64, mb_get,
    _ld_rook_ray, _ld_bishop_ray, _ld_sq_between, _ld_line_bb,
)


@numba.njit(cache=True, inline='always')
def _mg_bit(sq):
    return np.uint64(1) << np.uint64(sq)


@numba.njit(numba.uint64(numba.uint8), cache=True, boundscheck=False, fastmath=True)
def mask_bishop_attacks(sq):
    """Build relevant inner diagonal blocker mask for bishop magic/PEXT indexing."""
    attacks, tr, tf = EMPTY, sq // 8, sq % 8
    for r, f in zip(range(tr + 1, 7), range(tf + 1, 7)): attacks |= BB_SQUARES[r * 8 + f]
    for r, f in zip(range(tr - 1, 0, -1), range(tf + 1, 7)): attacks |= BB_SQUARES[r * 8 + f]
    for r, f in zip(range(tr + 1, 7), range(tf - 1, 0, -1)): attacks |= BB_SQUARES[r * 8 + f]
    for r, f in zip(range(tr - 1, 0, -1), range(tf - 1, 0, -1)): attacks |= BB_SQUARES[r * 8 + f]
    return attacks


@numba.njit(numba.uint64(numba.uint8), cache=True, boundscheck=False, fastmath=True)
def mask_rook_attacks(sq):
    """Build relevant inner orthogonal blocker mask for rook magic/PEXT indexing."""
    attacks, tr, tf = EMPTY, sq // 8, sq % 8
    for r in range(tr + 1, 7): attacks |= BB_SQUARES[r * 8 + tf]
    for r in range(tr - 1, 0, -1): attacks |= BB_SQUARES[r * 8 + tf]
    for f in range(tf + 1, 7): attacks |= BB_SQUARES[tr * 8 + f]
    for f in range(tf - 1, 0, -1): attacks |= BB_SQUARES[tr * 8 + f]
    return attacks


BISHOP_MASKS, ROOK_MASKS = (np.fromiter((mask_bishop_attacks(sq) for sq in range(64)), dtype=np.uint64), np.fromiter((mask_rook_attacks(sq) for sq in range(64)), dtype=np.uint64))


@numba.njit(numba.uint64(numba.uint8, numba.uint64), cache=True, boundscheck=False, fastmath=True)
def bishop_attacks_on_the_fly(sq, block):
    """Compute diagonal ray attacks from `sq` given blocker bitboard `block`."""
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
    """Compute orthogonal ray attacks from `sq` given blocker bitboard `block`."""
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
    """Expand compact blocker permutation `index` onto bits of `attack_mask`."""
    occupancy = EMPTY
    for count in range(bits_in_mask):
        sq = get_lsb_index(attack_mask)
        attack_mask &= ~BB_SQUARES[sq]
        if index & (1 << count): occupancy |= BB_SQUARES[sq]
    return occupancy


@numba.njit(cache=True, boundscheck=False, fastmath=True)
def init_sliders_attacks(use_pext):
    """
    Build packed bishop (41,984 B) and rook (819,200 B) attack tables.
    Stores sequential PEXT order when use_pext=True, else Magic Bitboard order.
    """
    bishop_size = 0
    rook_size = 0
    for sq in range(64):
        bishop_size += 1 << int(BISHOP_RELEVANT_BITS[sq])
        rook_size += 1 << int(ROOK_RELEVANT_BITS[sq])
    bishop_attacks = np.zeros(bishop_size, dtype=np.uint64)
    bishop_offsets = np.zeros(64, dtype=np.int32)
    rook_attacks = np.zeros(rook_size, dtype=np.uint64)
    rook_offsets = np.zeros(64, dtype=np.int32)

    bishop_offset = 0
    rook_offset = 0
    for sq in range(64):
        bishop_offsets[sq] = bishop_offset
        attack_mask, relevant_bits_count = BISHOP_MASKS[sq], count_bits(BISHOP_MASKS[sq])
        indices = 1 << relevant_bits_count
        for i in range(indices):
            occ = set_occupancy(i, relevant_bits_count, attack_mask)
            if use_pext:
                idx = np.uint64(i)
            else:
                idx = (np.uint64(occ) * BISHOP_MAGIC_NUMBERS[sq]) >> np.uint64(64 - BISHOP_RELEVANT_BITS[sq])
            bishop_attacks[bishop_offset + idx] = bishop_attacks_on_the_fly(sq, occ)
        bishop_offset += indices

        rook_offsets[sq] = rook_offset
        attack_mask, relevant_bits_count = ROOK_MASKS[sq], count_bits(ROOK_MASKS[sq])
        indices = 1 << relevant_bits_count
        for i in range(indices):
            occ = set_occupancy(i, relevant_bits_count, attack_mask)
            if use_pext:
                idx = np.uint64(i)
            else:
                idx = (np.uint64(occ) * ROOK_MAGIC_NUMBERS[sq]) >> np.uint64(64 - ROOK_RELEVANT_BITS[sq])
            rook_attacks[rook_offset + idx] = rook_attacks_on_the_fly(sq, occ)
        rook_offset += indices
    return bishop_attacks, bishop_offsets, rook_attacks, rook_offsets


_bishop_attacks_packed, _bishop_attack_offsets, _rook_attacks_packed, _rook_attack_offsets = init_sliders_attacks(HAS_FAST_BMI2)
# Contiguous packed slider tables (41,984 B + 819,200 B, both <= 1e6 cache limit).
BISHOP_ATTACKS = np.ascontiguousarray(_bishop_attacks_packed)
BISHOP_ATTACK_OFFSETS = np.ascontiguousarray(_bishop_attack_offsets)
ROOK_ATTACKS = np.ascontiguousarray(_rook_attacks_packed)
ROOK_ATTACK_OFFSETS = np.ascontiguousarray(_rook_attack_offsets)

# Precomputed per-square row base pointers eliminate offset lookup & .rodata embedding.
_BISHOP_ROW_PTRS = np.ascontiguousarray([BISHOP_ATTACKS.ctypes.data + int(BISHOP_ATTACK_OFFSETS[sq]) * 8 for sq in range(64)], dtype=np.int64)
_ROOK_ROW_PTRS = np.ascontiguousarray([ROOK_ATTACKS.ctypes.data + int(ROOK_ATTACK_OFFSETS[sq]) * 8 for sq in range(64)], dtype=np.int64)

register_shared_table("chess_bishop_attacks", BISHOP_ATTACKS)
register_shared_table("chess_rook_attacks", ROOK_ATTACKS)
register_shared_table("chess_bishop_row_ptrs", _BISHOP_ROW_PTRS)
register_shared_table("chess_rook_row_ptrs", _ROOK_ROW_PTRS)
register_shared_table("chess_bishop_masks", BISHOP_MASKS)
register_shared_table("chess_rook_masks", ROOK_MASKS)
register_shared_table("chess_bishop_magics", BISHOP_MAGIC_NUMBERS)
register_shared_table("chess_rook_magics", ROOK_MAGIC_NUMBERS)
register_shared_table("chess_bishop_rel_bits", BISHOP_RELEVANT_BITS)
register_shared_table("chess_rook_rel_bits", ROOK_RELEVANT_BITS)

_ld_bishop_row_ptr = make_sym_loader_1d("chess_bishop_row_ptrs", nbt.int64)
_ld_rook_row_ptr = make_sym_loader_1d("chess_rook_row_ptrs", nbt.int64)
_ld_bishop_mask = make_sym_loader_1d("chess_bishop_masks", nbt.uint64)
_ld_rook_mask = make_sym_loader_1d("chess_rook_masks", nbt.uint64)
_ld_bishop_magic = make_sym_loader_1d("chess_bishop_magics", nbt.uint64)
_ld_rook_magic = make_sym_loader_1d("chess_rook_magics", nbt.uint64)
_ld_bishop_rel = make_sym_loader_1d("chess_bishop_rel_bits", nbt.uint8)
_ld_rook_rel = make_sym_loader_1d("chess_rook_rel_bits", nbt.uint8)

# Explicit signatures prevent Literal[int](sq) specialization storms.
if HAS_FAST_BMI2:
    @numba.njit(numba.uint64(numba.int64, numba.uint64), cache=True, boundscheck=False, fastmath=True, inline='always')
    def get_bishop_attacks(sq, occ):
        """Fast bishop attacks via zero-copy packed table + hardware BMI2 PEXT."""
        return int_to_ptr(_ld_bishop_row_ptr(sq), np.uint64)[pext_u64(occ, _ld_bishop_mask(sq))]

    @numba.njit(numba.uint64(numba.int64, numba.uint64), cache=True, boundscheck=False, fastmath=True, inline='always')
    def get_rook_attacks(sq, occ):
        """Fast rook attacks via zero-copy packed table + hardware BMI2 PEXT."""
        return int_to_ptr(_ld_rook_row_ptr(sq), np.uint64)[pext_u64(occ, _ld_rook_mask(sq))]
else:
    @numba.njit(numba.uint64(numba.int64, numba.uint64), cache=True, boundscheck=False, fastmath=True, inline='always')
    def get_bishop_attacks(sq, occ):
        """Packed magic bitboard bishop attacks (fallback when fast BMI2 is unavailable)."""
        occ &= _ld_bishop_mask(sq)
        occ *= _ld_bishop_magic(sq)
        occ >>= np.uint64(64 - _ld_bishop_rel(sq))
        return int_to_ptr(_ld_bishop_row_ptr(sq), np.uint64)[occ]

    @numba.njit(numba.uint64(numba.int64, numba.uint64), cache=True, boundscheck=False, fastmath=True, inline='always')
    def get_rook_attacks(sq, occ):
        """Packed magic bitboard rook attacks (fallback when fast BMI2 is unavailable)."""
        occ &= _ld_rook_mask(sq)
        occ *= _ld_rook_magic(sq)
        occ >>= np.uint64(64 - _ld_rook_rel(sq))
        return int_to_ptr(_ld_rook_row_ptr(sq), np.uint64)[occ]


@numba.njit(numba.uint64(numba.int64, numba.uint64), cache=True, boundscheck=False, fastmath=True, inline='always')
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

register_shared_table("chess_knight_attacks", KNIGHT_ATTACKS)
register_shared_table("chess_king_attacks", KING_ATTACKS)
register_shared_table("chess_pawn_attacks", PAWN_ATTACKS)
_ld_knight_att = make_sym_loader_1d("chess_knight_attacks", nbt.uint64)
_ld_king_att = make_sym_loader_1d("chess_king_attacks", nbt.uint64)
_ld_pawn_att = make_sym_loader_2d("chess_pawn_attacks", 64, nbt.uint64)


@numba.njit(cache=True, boundscheck=False, fastmath=True, inline='always')
def _sq_attacked_core_ptr(pb_ptr, sq, occ, attacker_side):
    """Zero-NRT core bitboard attack check for attacker_side against sq."""
    piece_bbs = int_to_ptr(pb_ptr, np.uint64)
    off = 0 if attacker_side == WHITE else 6
    if _ld_pawn_att(attacker_side, sq) & piece_bbs[off + PAWN]: return True
    if _ld_king_att(sq) & piece_bbs[off + KING]: return True
    if _ld_knight_att(sq) & piece_bbs[off + KNIGHT]: return True
    q_bb = piece_bbs[off + QUEEN]
    diag = piece_bbs[off + BISHOP] | q_bb
    if (diag & _ld_bishop_ray(sq)) and (get_bishop_attacks(sq, occ) & diag): return True
    orth = piece_bbs[off + ROOK] | q_bb
    if (orth & _ld_rook_ray(sq)) and (get_rook_attacks(sq, occ) & orth): return True
    return False


@numba.njit(cache=True, boundscheck=False, fastmath=True, inline='always')
def is_square_attacked(piece_bbs, occupancy_bbs, sq, attacker_side):
    """Return True if sq is attacked by attacker_side."""
    return _sq_attacked_core_ptr(array_data_ptr(piece_bbs), sq, occupancy_bbs[2], attacker_side)


_PINNED_ARGS = (numba.int64, numba.int64, numba.int64)
_call_get_pinned_sym = make_direct_sym_caller("chess_fn_get_pinned", nbt.uint64, _PINNED_ARGS)


@njit_sig(numba.uint64(*_PINNED_ARGS), fn_sym="chess_fn_get_pinned", cache=True, boundscheck=False, fastmath=True, inline='never')
def get_pinned_pieces_ptr(pb_ptr, ob_ptr, side):
    """Zero-NRT bitboard of friendly pieces pinned to their King by enemy sliders."""
    piece_bbs, occupancy_bbs = _pb(pb_ptr), _ob(ob_ptr)
    king_bb = piece_bbs[KING if side == WHITE else KING + 6]
    if not king_bb: return EMPTY
    king_sq = get_lsb_index(king_bb)
    pinned = EMPTY
    occupied, own_pieces = occupancy_bbs[2], occupancy_bbs[side]
    enemy_off = 6 if side == WHITE else 0
    enemy_q = piece_bbs[QUEEN + enemy_off]
    pinners = ((_ld_rook_ray(king_sq) & (piece_bbs[ROOK + enemy_off] | enemy_q)) | (_ld_bishop_ray(king_sq) & (piece_bbs[BISHOP + enemy_off] | enemy_q)))
    while pinners:
        pinner_sq = get_lsb_index(pinners)
        blockers = _ld_sq_between(king_sq, pinner_sq) & occupied
        if (blockers & own_pieces) and (blockers & (blockers - np.uint64(1))) == EMPTY:
            pinned |= blockers
        pinners &= pinners - np.uint64(1)
    return pinned


@njit_sig(numba.uint64(piece_bbs_signature, occupancy_bbs_signature, numba.int64), cache=True, boundscheck=False, fastmath=True)
def get_pinned_pieces(piece_bbs, occupancy_bbs, side):
    """Return bitboard of friendly pieces pinned to their King by enemy sliders."""
    return _call_get_pinned_sym(array_data_ptr(piece_bbs), array_data_ptr(occupancy_bbs), side)


_IS_ATK_OCC_ARGS = (numba.int64, numba.int64, numba.uint64, numba.int64)
_call_is_sq_attacked_occ_sym = make_direct_sym_caller("chess_fn_is_sq_attacked_occ", nbt.boolean, _IS_ATK_OCC_ARGS)


@njit_sig(numba.boolean(*_IS_ATK_OCC_ARGS), fn_sym="chess_fn_is_sq_attacked_occ", cache=True, boundscheck=False, fastmath=True, inline='never')
def is_square_attacked_with_occ_raw(pb_ptr, sq, occ, attacker_side):
    """Zero-NRT attack check against sq under custom occupancy occ."""
    return _sq_attacked_core_ptr(pb_ptr, sq, occ, attacker_side)


@numba.njit(cache=True, boundscheck=False, fastmath=True, inline='always')
def is_square_attacked_with_occ(piece_bbs, sq, occ, attacker_side):
    """Return True if sq is attacked by attacker_side using custom occupancy occ."""
    return _call_is_sq_attacked_occ_sym(array_data_ptr(piece_bbs), np.int64(sq), np.uint64(occ), np.int64(attacker_side))


_BLOCKERS_RET_TY = nbt.Tuple([nbt.uint64, nbt.uint64])
_BLOCKERS_ARGS = (numba.int64, numba.int64, numba.int64)
_call_get_blockers_sym = make_direct_sym_caller("chess_fn_get_blockers", _BLOCKERS_RET_TY, _BLOCKERS_ARGS)


@njit_sig(_BLOCKERS_RET_TY(*_BLOCKERS_ARGS), fn_sym="chess_fn_get_blockers", cache=True, boundscheck=False, fastmath=True, inline='never')
def get_blockers_for_king_ptr(pb_ptr, ob_ptr, king_side):
    """Zero-NRT (blockers, pinners) for king_side."""
    piece_bbs, occupancy_bbs = _pb(pb_ptr), _ob(ob_ptr)
    king_bb = piece_bbs[KING if king_side == WHITE else KING + 6]
    if not king_bb: return EMPTY, EMPTY
    king_sq = get_lsb_index(king_bb)
    blockers = pinners_bb = EMPTY
    occupied, own_pieces = occupancy_bbs[2], occupancy_bbs[king_side]
    enemy_off = 6 if king_side == WHITE else 0
    enemy_q = piece_bbs[QUEEN + enemy_off]
    all_snipers = ((_ld_rook_ray(king_sq) & (piece_bbs[ROOK + enemy_off] | enemy_q)) | (_ld_bishop_ray(king_sq) & (piece_bbs[BISHOP + enemy_off] | enemy_q)))
    occ_no_snipers = occupied ^ all_snipers
    while all_snipers:
        sniper_sq = get_lsb_index(all_snipers)
        b = _ld_sq_between(king_sq, sniper_sq) & occ_no_snipers
        if b and (b & (b - np.uint64(1))) == EMPTY:
            blockers |= b
            if b & own_pieces:
                pinners_bb |= _mg_bit(sniper_sq)
        all_snipers &= all_snipers - np.uint64(1)
    return blockers, pinners_bb


@numba.njit(cache=True, boundscheck=False, fastmath=True, inline='always')
def get_blockers_for_king(piece_bbs, occupancy_bbs, king_side):
    """Return (blockers, pinners) for king_side (SF19 update_slider_blockers style)."""
    return _call_get_blockers_sym(array_data_ptr(piece_bbs), array_data_ptr(occupancy_bbs), king_side)


_PSEUDO_LEGAL_ARGS = (numba.int64, numba.int64, numba.int64, numba.uint16)
_call_is_pseudo_legal_sym = make_direct_sym_caller("chess_fn_is_pseudo_legal", nbt.boolean, _PSEUDO_LEGAL_ARGS)


@njit_sig(numba.boolean(*_PSEUDO_LEGAL_ARGS), fn_sym="chess_fn_is_pseudo_legal", cache=True, boundscheck=False, fastmath=True, inline='never')
def is_move_pseudo_legal_raw(pb_ptr, ob_ptr, gs_ptr, move):
    """Zero-NRT encoded 16-bit move pseudo-legality check."""
    if move == 0: return False
    piece_bbs, occupancy_bbs, game_state = _pb(pb_ptr), _ob(ob_ptr), _gs(gs_ptr)
    from_sq, to_sq, special_flag = get_from_square(move), get_to_square(move), get_special_move_flag(move)
    if special_flag != SPECIAL_MOVE_FLAG_PROMOTION and get_promotion_piece(move) != 0: return False

    side_to_move = game_state[0]
    all_pieces_bb = occupancy_bbs[2]
    own_pieces_bb = occupancy_bbs[0] if side_to_move == WHITE else occupancy_bbs[1]
    opponent_pieces_bb = occupancy_bbs[1] if side_to_move == WHITE else occupancy_bbs[0]
    from_bb, to_bb = _mg_bit(from_sq), _mg_bit(to_sq)
    if not (from_bb & own_pieces_bb) or (to_bb & own_pieces_bb): return False

    pc = int(mb_get(game_state, from_sq))
    offset = 0 if side_to_move == WHITE else 6
    if pc < offset or pc >= offset + 6: return False
    piece_type = pc - offset

    if special_flag == SPECIAL_MOVE_FLAG_CASTLING:
        if piece_type != KING: return False
        king_sq, k_to, q_to, k_r, q_r, k_occ, q_occ, opp = ((4, 6, 2, 1, 2, np.uint64(0x60), np.uint64(0xE), BLACK) if side_to_move == WHITE else (60, 62, 58, 4, 8, np.uint64(0x6000000000000000), np.uint64(0xE00000000000000), WHITE))
        if from_sq != king_sq or (to_sq != k_to and to_sq != q_to): return False
        req_r, empty_mask = (k_r, k_occ) if to_sq == k_to else (q_r, q_occ)
        if not (game_state[1] & req_r) or (all_pieces_bb & empty_mask): return False
        mid_sq = (king_sq + to_sq) >> 1
        return not (_sq_attacked_core_ptr(pb_ptr, king_sq, all_pieces_bb, opp) or _sq_attacked_core_ptr(pb_ptr, mid_sq, all_pieces_bb, opp) or _sq_attacked_core_ptr(pb_ptr, to_sq, all_pieces_bb, opp))

    if piece_type == PAWN:
        is_w = side_to_move == WHITE
        d, start_rank, promo_rank = (8, 1, 7) if is_w else (-8, 6, 0)
        attacks = _ld_pawn_att(WHITE if is_w else BLACK, to_sq)
        is_promo = (to_sq >> 3) == promo_rank
        if is_promo != (special_flag == SPECIAL_MOVE_FLAG_PROMOTION): return False
        if special_flag == SPECIAL_MOVE_FLAG_EN_PASSANT:
            ep_sq = game_state[2]
            if ep_sq >= 64 or to_sq != ep_sq or (to_bb & all_pieces_bb): return False
            ep_cap_sq = (from_sq & 56) | (to_sq & 7)
            if not (piece_bbs[6 if is_w else 0] & _mg_bit(ep_cap_sq)): return False
            return (attacks & from_bb) != 0
        if from_sq + d == to_sq: return not (to_bb & all_pieces_bb)
        if (from_sq >> 3) == start_rank and from_sq + d * 2 == to_sq: return not ((_mg_bit(from_sq + d) | to_bb) & all_pieces_bb)
        return bool((attacks & from_bb) and (to_bb & opponent_pieces_bb))

    if special_flag == SPECIAL_MOVE_FLAG_EN_PASSANT or special_flag == SPECIAL_MOVE_FLAG_PROMOTION: return False
    if piece_type == KNIGHT: return (_ld_knight_att(from_sq) & to_bb) != 0
    if piece_type == KING: return (_ld_king_att(from_sq) & to_bb) != 0
    if piece_type == BISHOP: return (get_bishop_attacks(from_sq, all_pieces_bb) & to_bb) != 0
    if piece_type == ROOK: return (get_rook_attacks(from_sq, all_pieces_bb) & to_bb) != 0
    if piece_type == QUEEN: return (get_queen_attacks(from_sq, all_pieces_bb) & to_bb) != 0
    return False


@numba.njit(cache=True, boundscheck=False, fastmath=True, inline='always')
def is_move_pseudo_legal(piece_bbs, occupancy_bbs, game_state, move):
    """Return True if encoded 16-bit move is pseudo-legal in the current position."""
    return _call_is_pseudo_legal_sym(array_data_ptr(piece_bbs), array_data_ptr(occupancy_bbs), array_data_ptr(game_state), np.uint16(move))


@numba.njit(cache=True, inline="always")
def _emit_pawn_normal(bb, offset, row_ptr, move_count):
    row = int_to_ptr(row_ptr, np.uint16)
    while bb:
        to_sq = get_lsb_index(bb)
        row[move_count] = encode_move(to_sq + offset, to_sq, 0, SPECIAL_MOVE_FLAG_NORMAL)
        move_count += 1
        bb &= bb - np.uint64(1)
    return move_count


@numba.njit(cache=True, inline="always")
def _emit_pawn_promos(bb, offset, row_ptr, move_count):
    row = int_to_ptr(row_ptr, np.uint16)
    while bb:
        to_sq = get_lsb_index(bb)
        from_sq = to_sq + offset
        row[move_count] = encode_move(from_sq, to_sq, PROMO_QUEEN, SPECIAL_MOVE_FLAG_PROMOTION)
        row[move_count + 1] = encode_move(from_sq, to_sq, PROMO_ROOK, SPECIAL_MOVE_FLAG_PROMOTION)
        row[move_count + 2] = encode_move(from_sq, to_sq, PROMO_BISHOP, SPECIAL_MOVE_FLAG_PROMOTION)
        row[move_count + 3] = encode_move(from_sq, to_sq, PROMO_KNIGHT, SPECIAL_MOVE_FLAG_PROMOTION)
        move_count += 4
        bb &= bb - np.uint64(1)
    return move_count


@numba.njit(cache=True, inline="always")
def _emit_pawn_queen_promos(bb, offset, row_ptr, move_count):
    row = int_to_ptr(row_ptr, np.uint16)
    while bb:
        to_sq = get_lsb_index(bb)
        row[move_count] = encode_move(to_sq + offset, to_sq, PROMO_QUEEN, SPECIAL_MOVE_FLAG_PROMOTION)
        move_count += 1
        bb &= bb - np.uint64(1)
    return move_count


@numba.njit(cache=True, inline="always")
def _emit_pawn_knight_promos(bb, offset, row_ptr, move_count):
    row = int_to_ptr(row_ptr, np.uint16)
    while bb:
        to_sq = get_lsb_index(bb)
        row[move_count] = encode_move(to_sq + offset, to_sq, PROMO_KNIGHT, SPECIAL_MOVE_FLAG_PROMOTION)
        move_count += 1
        bb &= bb - np.uint64(1)
    return move_count


@numba.njit(cache=True, inline="always")
def _emit_pawn_underpromos(bb, offset, row_ptr, move_count):
    row = int_to_ptr(row_ptr, np.uint16)
    while bb:
        to_sq = get_lsb_index(bb)
        from_sq = to_sq + offset
        row[move_count] = encode_move(from_sq, to_sq, PROMO_ROOK, SPECIAL_MOVE_FLAG_PROMOTION)
        row[move_count + 1] = encode_move(from_sq, to_sq, PROMO_BISHOP, SPECIAL_MOVE_FLAG_PROMOTION)
        row[move_count + 2] = encode_move(from_sq, to_sq, PROMO_KNIGHT, SPECIAL_MOVE_FLAG_PROMOTION)
        move_count += 3
        bb &= bb - np.uint64(1)
    return move_count


@numba.njit(cache=True, inline="always")
def _emit_pawn_maybe_promo(bb, offset, promo_rank_mask, row_ptr, move_count):
    row = int_to_ptr(row_ptr, np.uint16)
    while bb:
        to_sq = get_lsb_index(bb)
        from_sq = to_sq + offset
        if _mg_bit(to_sq) & promo_rank_mask:
            row[move_count] = encode_move(from_sq, to_sq, PROMO_QUEEN, SPECIAL_MOVE_FLAG_PROMOTION)
            row[move_count + 1] = encode_move(from_sq, to_sq, PROMO_ROOK, SPECIAL_MOVE_FLAG_PROMOTION)
            row[move_count + 2] = encode_move(from_sq, to_sq, PROMO_BISHOP, SPECIAL_MOVE_FLAG_PROMOTION)
            row[move_count + 3] = encode_move(from_sq, to_sq, PROMO_KNIGHT, SPECIAL_MOVE_FLAG_PROMOTION)
            move_count += 4
        else:
            row[move_count] = encode_move(from_sq, to_sq, 0, SPECIAL_MOVE_FLAG_NORMAL)
            move_count += 1
        bb &= bb - np.uint64(1)
    return move_count


@numba.njit(cache=True, inline="always")
def _emit_pawn_ep(ep_sq, pawns_bb, is_white, row_ptr, move_count):
    row = int_to_ptr(row_ptr, np.uint16)
    ep_target_bb = _mg_bit(ep_sq)
    if is_white:
        w_att, e_att = ((pawns_bb & NOT_A_FILE) << 7) & ep_target_bb, ((pawns_bb & NOT_H_FILE) << 9) & ep_target_bb
        w_from, e_from = ep_sq - 7, ep_sq - 9
    else:
        w_att, e_att = ((pawns_bb & NOT_H_FILE) >> 7) & ep_target_bb, ((pawns_bb & NOT_A_FILE) >> 9) & ep_target_bb
        w_from, e_from = ep_sq + 7, ep_sq + 9
    if w_att:
        row[move_count] = encode_move(np.uint8(w_from), np.uint8(ep_sq), 0, SPECIAL_MOVE_FLAG_EN_PASSANT)
        move_count += 1
    if e_att:
        row[move_count] = encode_move(np.uint8(e_from), np.uint8(ep_sq), 0, SPECIAL_MOVE_FLAG_EN_PASSANT)
        move_count += 1
    return move_count


@numba.njit(cache=True, inline="always")
def _emit_castling(is_white, castling_rights, all_pieces_bb, row_ptr, move_count):
    row = int_to_ptr(row_ptr, np.uint16)
    ksq, k_r, q_r, k_occ, q_occ = ((4, 1, 2, np.uint64(0x60), np.uint64(0xE)) if is_white else (60, 4, 8, np.uint64(0x6000000000000000), np.uint64(0xE00000000000000)))
    if (castling_rights & k_r) and not (all_pieces_bb & k_occ):
        row[move_count] = encode_move(ksq, ksq + 2, 0, SPECIAL_MOVE_FLAG_CASTLING)
        move_count += 1
    if (castling_rights & q_r) and not (all_pieces_bb & q_occ):
        row[move_count] = encode_move(ksq, ksq - 2, 0, SPECIAL_MOVE_FLAG_CASTLING)
        move_count += 1
    return move_count


@numba.njit(cache=True, inline="always")
def _emit_targets(from_sq, targets, row_ptr, move_count):
    row = int_to_ptr(row_ptr, np.uint16)
    while targets:
        to_sq = get_lsb_index(targets)
        row[move_count] = encode_move(from_sq, to_sq, 0, SPECIAL_MOVE_FLAG_NORMAL)
        move_count += 1
        targets &= targets - np.uint64(1)
    return move_count


@numba.njit(cache=True, inline="always")
def _emit_king_moves(k_bb, target_mask, row_ptr, move_count):
    if k_bb:
        from_sq = get_lsb_index(k_bb)
        move_count = _emit_targets(from_sq, _ld_king_att(from_sq) & target_mask, row_ptr, move_count)
    return move_count


@numba.njit(cache=True, inline="always")
def _emit_piece_evasions(n_bb, b_bb, r_bb, q_bb, all_pieces_bb, target_mask, row_ptr, move_count, filter_rays=True):
    """Emit N/B/R/Q pseudo-legal moves targeting squares in target_mask."""
    bb = n_bb
    while bb:
        from_sq = get_lsb_index(bb)
        move_count = _emit_targets(from_sq, _ld_knight_att(from_sq) & target_mask, row_ptr, move_count)
        bb &= bb - np.uint64(1)
    bb = b_bb
    while bb:
        from_sq = get_lsb_index(bb)
        if (not filter_rays) or (_ld_bishop_ray(from_sq) & target_mask):
            move_count = _emit_targets(from_sq, get_bishop_attacks(from_sq, all_pieces_bb) & target_mask, row_ptr, move_count)
        bb &= bb - np.uint64(1)
    bb = r_bb
    while bb:
        from_sq = get_lsb_index(bb)
        if (not filter_rays) or (_ld_rook_ray(from_sq) & target_mask):
            move_count = _emit_targets(from_sq, get_rook_attacks(from_sq, all_pieces_bb) & target_mask, row_ptr, move_count)
        bb &= bb - np.uint64(1)
    bb = q_bb
    while bb:
        from_sq = get_lsb_index(bb)
        if not filter_rays:
            targets = get_queen_attacks(from_sq, all_pieces_bb)
        else:
            targets = EMPTY
            if _ld_bishop_ray(from_sq) & target_mask:
                targets |= get_bishop_attacks(from_sq, all_pieces_bb)
            if _ld_rook_ray(from_sq) & target_mask:
                targets |= get_rook_attacks(from_sq, all_pieces_bb)
        move_count = _emit_targets(from_sq, targets & target_mask, row_ptr, move_count)
        bb &= bb - np.uint64(1)
    return move_count


@numba.njit(cache=True, inline="always")
def _single_checker_slider_mask(king_sq, capture_target, piece_bbs, is_white):
    opp_off = 6 if is_white else 0
    enemy_sliders = piece_bbs[opp_off + BISHOP] | piece_bbs[opp_off + ROOK] | piece_bbs[opp_off + QUEEN]
    if capture_target & enemy_sliders: return _ld_line_bb(king_sq, get_lsb_index(capture_target)) & ~capture_target
    return EMPTY


@numba.njit(cache=True, inline="always")
def _row_ptr(moves_buffer, ply):
    return array_data_ptr(moves_buffer) + np.int64(ply) * np.int64(moves_buffer.strides[0])


_GEN_4_ARGS = (numba.int64, numba.int64, numba.int64, numba.int64)
_GEN_5_ARGS = (numba.int64, numba.int64, numba.int64, numba.int64, numba.int64)
_GEN_EVA_CAP_ARGS = (numba.int64, numba.int64, numba.int64, numba.int64, numba.int64, numba.uint64)
_GEN_EVA_QUIET_ARGS = (numba.int64, numba.int64, numba.int64, numba.int64, numba.int64, numba.int64, numba.uint64)

_call_gen_all_sym = make_direct_sym_caller("chess_fn_gen_all", nbt.int64, _GEN_4_ARGS)
_call_gen_evasions_sym = make_direct_sym_caller("chess_fn_gen_evasions", nbt.int64, _GEN_4_ARGS)
_call_gen_evasion_caps_sym = make_direct_sym_caller("chess_fn_gen_evasion_caps", nbt.int64, _GEN_EVA_CAP_ARGS)
_call_gen_evasion_quiets_sym = make_direct_sym_caller("chess_fn_gen_evasion_quiets", nbt.int64, _GEN_EVA_QUIET_ARGS)
_call_gen_quiets_sym = make_direct_sym_caller("chess_fn_gen_quiets", nbt.int64, _GEN_5_ARGS)
_call_gen_caps_sym = make_direct_sym_caller("chess_fn_gen_caps", nbt.int64, _GEN_4_ARGS)
_call_gen_qchecks_sym = make_direct_sym_caller("chess_fn_gen_qchecks", nbt.int64, _GEN_5_ARGS)


@njit_sig(numba.int64(*_GEN_4_ARGS), fn_sym="chess_fn_gen_all", cache=True, boundscheck=False, fastmath=True, inline='never')
def generate_pseudo_legal_moves_raw(pb_ptr, ob_ptr, gs_ptr, row_ptr):
    """Zero-NRT pseudo-legal move generation directly into row_ptr."""
    piece_bbs, occupancy_bbs, game_state = _pb(pb_ptr), _ob(ob_ptr), _gs(gs_ptr)
    move_count = 0
    is_white = game_state[0] == WHITE
    off = 0 if is_white else 6
    all_pieces_bb = occupancy_bbs[2]
    own_pieces_bb = occupancy_bbs[0 if is_white else 1]
    opponent_pieces_bb = occupancy_bbs[1 if is_white else 0]
    empty_squares = ~all_pieces_bb
    p_bb = piece_bbs[off]

    if is_white:
        single_pushes = (p_bb << 8) & empty_squares
        double_pushes = ((single_pushes & RANK_3) << 8) & empty_squares
        cap_w = ((p_bb & NOT_A_FILE) << 7) & opponent_pieces_bb
        cap_e = ((p_bb & NOT_H_FILE) << 9) & opponent_pieces_bb
        promo_rank, s_off, d_off, w_off, e_off = RANK_8, -8, -16, -7, -9
    else:
        single_pushes = (p_bb >> 8) & empty_squares
        double_pushes = ((single_pushes & RANK_6) >> 8) & empty_squares
        cap_w = ((p_bb & NOT_H_FILE) >> 7) & opponent_pieces_bb
        cap_e = ((p_bb & NOT_A_FILE) >> 9) & opponent_pieces_bb
        promo_rank, s_off, d_off, w_off, e_off = RANK_1, 8, 16, 7, 9

    move_count = _emit_pawn_maybe_promo(single_pushes, s_off, promo_rank, row_ptr, move_count)
    move_count = _emit_pawn_normal(double_pushes, d_off, row_ptr, move_count)
    move_count = _emit_pawn_maybe_promo(cap_w, w_off, promo_rank, row_ptr, move_count)
    move_count = _emit_pawn_maybe_promo(cap_e, e_off, promo_rank, row_ptr, move_count)
    if game_state[2] != 64:
        move_count = _emit_pawn_ep(game_state[2], p_bb, is_white, row_ptr, move_count)
    move_count = _emit_castling(is_white, game_state[1], all_pieces_bb, row_ptr, move_count)

    non_own = ~own_pieces_bb
    move_count = _emit_piece_evasions(piece_bbs[off + KNIGHT], piece_bbs[off + BISHOP], piece_bbs[off + ROOK], piece_bbs[off + QUEEN], all_pieces_bb, non_own, row_ptr, move_count, False)
    return _emit_king_moves(piece_bbs[off + KING], non_own, row_ptr, move_count)


@numba.njit(cache=True, boundscheck=False, fastmath=True, inline='always')
def generate_pseudo_legal_moves_buffer(piece_bbs, occupancy_bbs, game_state, moves_buffer, ply):
    """Generate all pseudo-legal moves into moves_buffer at ply; returns move count."""
    return _call_gen_all_sym(array_data_ptr(piece_bbs), array_data_ptr(occupancy_bbs), array_data_ptr(game_state), _row_ptr(moves_buffer, ply))


@njit_sig(numba.int64(*_GEN_4_ARGS), fn_sym="chess_fn_gen_evasions", cache=True, boundscheck=False, fastmath=True, inline='never')
def generate_evasions_raw(pb_ptr, ob_ptr, gs_ptr, row_ptr):
    """Zero-NRT pseudo-legal check evasions directly into row_ptr."""
    piece_bbs, occupancy_bbs, game_state = _pb(pb_ptr), _ob(ob_ptr), _gs(gs_ptr)
    move_count = 0
    side_to_move, en_passant_square = game_state[0], game_state[2]
    is_white = side_to_move == WHITE
    off, enemy_side, opp_off = (0, BLACK, 6) if is_white else (6, WHITE, 0)
    own_pieces_bb, all_pieces_bb = occupancy_bbs[side_to_move], occupancy_bbs[2]
    empty_squares = ~all_pieces_bb
    king_bb = piece_bbs[off + KING]
    if not king_bb: return 0
    king_sq = get_lsb_index(king_bb)

    ep_q = piece_bbs[opp_off + QUEEN]
    diag_sliders, orth_sliders = piece_bbs[opp_off + BISHOP] | ep_q, piece_bbs[opp_off + ROOK] | ep_q
    checkers = ((piece_bbs[opp_off + PAWN] & _ld_pawn_att(enemy_side, king_sq)) | (piece_bbs[opp_off + KNIGHT] & _ld_knight_att(king_sq)) | (piece_bbs[opp_off + KING] & _ld_king_att(king_sq)))
    if diag_sliders & _ld_bishop_ray(king_sq):
        checkers |= get_bishop_attacks(king_sq, all_pieces_bb) & diag_sliders
    if orth_sliders & _ld_rook_ray(king_sq):
        checkers |= get_rook_attacks(king_sq, all_pieces_bb) & orth_sliders

    slider_attacks = EMPTY
    sliders = checkers & (diag_sliders | orth_sliders)
    while sliders:
        s_sq = get_lsb_index(sliders)
        slider_attacks |= _ld_line_bb(king_sq, s_sq) & ~_mg_bit(s_sq)
        sliders &= sliders - np.uint64(1)

    if checkers != EMPTY and (checkers & (checkers - np.uint64(1))) == EMPTY:
        capture_target = checkers
        block_targets = _ld_sq_between(king_sq, get_lsb_index(checkers))
        evasion_targets = capture_target | block_targets
        p_bb = piece_bbs[off + PAWN]
        if is_white:
            all_single = (p_bb << 8) & empty_squares
            double_pushes = ((all_single & RANK_3) << 8) & empty_squares & block_targets
            cap_w = ((p_bb & NOT_A_FILE) << 7) & capture_target
            cap_e = ((p_bb & NOT_H_FILE) << 9) & capture_target
            promo_rank, s_off, d_off, w_off, e_off = RANK_8, -8, -16, -7, -9
        else:
            all_single = (p_bb >> 8) & empty_squares
            double_pushes = ((all_single & RANK_6) >> 8) & empty_squares & block_targets
            cap_w = ((p_bb & NOT_H_FILE) >> 7) & capture_target
            cap_e = ((p_bb & NOT_A_FILE) >> 9) & capture_target
            promo_rank, s_off, d_off, w_off, e_off = RANK_1, 8, 16, 7, 9
        single_pushes = all_single & block_targets

        move_count = _emit_pawn_maybe_promo(single_pushes, s_off, promo_rank, row_ptr, move_count)
        move_count = _emit_pawn_normal(double_pushes, d_off, row_ptr, move_count)
        move_count = _emit_pawn_maybe_promo(cap_w, w_off, promo_rank, row_ptr, move_count)
        move_count = _emit_pawn_maybe_promo(cap_e, e_off, promo_rank, row_ptr, move_count)
        if en_passant_square != 64:
            if ((_mg_bit(en_passant_square) & block_targets) | (_mg_bit(en_passant_square + s_off) & capture_target)) != EMPTY:
                move_count = _emit_pawn_ep(en_passant_square, p_bb, is_white, row_ptr, move_count)
        move_count = _emit_piece_evasions(piece_bbs[off + KNIGHT], piece_bbs[off + BISHOP], piece_bbs[off + ROOK], piece_bbs[off + QUEEN], all_pieces_bb, evasion_targets, row_ptr, move_count)

    return _emit_king_moves(king_bb, ~own_pieces_bb & ~slider_attacks, row_ptr, move_count)


@numba.njit(cache=True, boundscheck=False, fastmath=True, inline='always')
def generate_evasions_buffer(piece_bbs, occupancy_bbs, game_state, moves_buffer, ply):
    """Generate pseudo-legal check evasions directly (SF19 movegen style)."""
    return _call_gen_evasions_sym(array_data_ptr(piece_bbs), array_data_ptr(occupancy_bbs), array_data_ptr(game_state), _row_ptr(moves_buffer, ply))


@njit_sig(numba.int64(*_GEN_EVA_CAP_ARGS), fn_sym="chess_fn_gen_evasion_caps", cache=True, boundscheck=False, fastmath=True, inline='never')
def generate_evasion_captures_raw(pb_ptr, ob_ptr, gs_ptr, row_ptr, checker_count, evasion_targets):
    """Zero-NRT capture/queen-promotion evasions into row_ptr."""
    piece_bbs, occupancy_bbs, game_state = _pb(pb_ptr), _ob(ob_ptr), _gs(gs_ptr)
    move_count = 0
    is_white = game_state[0] == WHITE
    en_passant_square = game_state[2]
    off = 0 if is_white else 6
    opponent_pieces_bb = occupancy_bbs[1 if is_white else 0]
    all_pieces_bb = occupancy_bbs[2]
    empty_squares = ~all_pieces_bb
    king_bb = piece_bbs[off + KING]
    if not king_bb: return 0
    king_sq = get_lsb_index(king_bb)

    slider_attacks = EMPTY
    if checker_count == 1:
        capture_target = evasion_targets & opponent_pieces_bb
        block_targets = evasion_targets & empty_squares
        slider_attacks = _single_checker_slider_mask(king_sq, capture_target, piece_bbs, is_white)
        p_bb = piece_bbs[off + PAWN]
        if is_white:
            promo_pushes = ((p_bb << 8) & empty_squares & block_targets) & RANK_8
            cap_w = ((p_bb & NOT_A_FILE) << 7) & capture_target
            cap_e = ((p_bb & NOT_H_FILE) << 9) & capture_target
            promo_rank, s_off, w_off, e_off = RANK_8, -8, -7, -9
        else:
            promo_pushes = ((p_bb >> 8) & empty_squares & block_targets) & RANK_1
            cap_w = ((p_bb & NOT_H_FILE) >> 7) & capture_target
            cap_e = ((p_bb & NOT_A_FILE) >> 9) & capture_target
            promo_rank, s_off, w_off, e_off = RANK_1, 8, 7, 9

        move_count = _emit_pawn_queen_promos(promo_pushes, s_off, row_ptr, move_count)
        move_count = _emit_pawn_promos(cap_w & promo_rank, w_off, row_ptr, move_count)
        move_count = _emit_pawn_promos(cap_e & promo_rank, e_off, row_ptr, move_count)
        move_count = _emit_pawn_normal(cap_w & ~promo_rank, w_off, row_ptr, move_count)
        move_count = _emit_pawn_normal(cap_e & ~promo_rank, e_off, row_ptr, move_count)
        if en_passant_square != 64:
            if ((_mg_bit(en_passant_square) & block_targets) | (_mg_bit(en_passant_square + s_off) & capture_target)) != EMPTY:
                move_count = _emit_pawn_ep(en_passant_square, p_bb, is_white, row_ptr, move_count)
        move_count = _emit_piece_evasions(piece_bbs[off + KNIGHT], piece_bbs[off + BISHOP], piece_bbs[off + ROOK], piece_bbs[off + QUEEN], all_pieces_bb, capture_target, row_ptr, move_count)

    return _emit_king_moves(king_bb, opponent_pieces_bb & ~slider_attacks, row_ptr, move_count)


@numba.njit(cache=True, boundscheck=False, fastmath=True, inline='always')
def generate_evasion_captures_buffer(piece_bbs, occupancy_bbs, game_state, moves_buffer, ply, checker_count, evasion_targets):
    """Generate pseudo-legal capture/queen-promotion evasions (complement of evasion quiets)."""
    return _call_gen_evasion_caps_sym(array_data_ptr(piece_bbs), array_data_ptr(occupancy_bbs), array_data_ptr(game_state), _row_ptr(moves_buffer, ply), np.int64(checker_count), np.uint64(evasion_targets))


@njit_sig(numba.int64(*_GEN_EVA_QUIET_ARGS), fn_sym="chess_fn_gen_evasion_quiets", cache=True, boundscheck=False, fastmath=True, inline='never')
def generate_evasion_quiets_raw(pb_ptr, ob_ptr, gs_ptr, row_ptr, start_idx, checker_count, evasion_targets):
    """Zero-NRT quiet evasions & underpromotions into row_ptr starting at start_idx."""
    piece_bbs, occupancy_bbs, game_state = _pb(pb_ptr), _ob(ob_ptr), _gs(gs_ptr)
    move_count = start_idx
    is_white = game_state[0] == WHITE
    off = 0 if is_white else 6
    opponent_pieces_bb = occupancy_bbs[1 if is_white else 0]
    all_pieces_bb = occupancy_bbs[2]
    empty_squares = ~all_pieces_bb
    king_bb = piece_bbs[off + KING]
    if not king_bb: return move_count
    king_sq = get_lsb_index(king_bb)

    slider_attacks = EMPTY
    if checker_count == 1:
        capture_target = evasion_targets & opponent_pieces_bb
        block_targets = evasion_targets & empty_squares
        slider_attacks = _single_checker_slider_mask(king_sq, capture_target, piece_bbs, is_white)
        if block_targets != EMPTY:
            p_bb = piece_bbs[off + PAWN]
            if is_white:
                all_single = (p_bb << 8) & empty_squares
                double_pushes = ((all_single & RANK_3) << 8) & empty_squares & block_targets
                promo_rank, s_off, d_off = RANK_8, -8, -16
            else:
                all_single = (p_bb >> 8) & empty_squares
                double_pushes = ((all_single & RANK_6) >> 8) & empty_squares & block_targets
                promo_rank, s_off, d_off = RANK_1, 8, 16
            single_pushes = all_single & block_targets
            move_count = _emit_pawn_normal(single_pushes & ~promo_rank, s_off, row_ptr, move_count)
            move_count = _emit_pawn_underpromos(single_pushes & promo_rank, s_off, row_ptr, move_count)
            move_count = _emit_pawn_normal(double_pushes, d_off, row_ptr, move_count)
            move_count = _emit_piece_evasions(piece_bbs[off + KNIGHT], piece_bbs[off + BISHOP], piece_bbs[off + ROOK], piece_bbs[off + QUEEN], all_pieces_bb, block_targets, row_ptr, move_count)

    return _emit_king_moves(king_bb, empty_squares & ~slider_attacks, row_ptr, move_count)


@numba.njit(cache=True, boundscheck=False, fastmath=True, inline='always')
def generate_evasion_quiets_buffer(piece_bbs, occupancy_bbs, game_state, moves_buffer, ply, start_idx, checker_count, evasion_targets):
    """Generate pseudo-legal quiet evasions & underpromotions starting at start_idx."""
    return _call_gen_evasion_quiets_sym(array_data_ptr(piece_bbs), array_data_ptr(occupancy_bbs), array_data_ptr(game_state), _row_ptr(moves_buffer, ply), np.int64(start_idx), np.int64(checker_count), np.uint64(evasion_targets))


@njit_sig(numba.int64(piece_bbs_signature, occupancy_bbs_signature, game_state_signature, numba.uint16[:, ::1], numba.int64), cache=True, boundscheck=False, fastmath=True)
def generate_legal_moves_buffer(piece_bbs, occupancy_bbs, game_state, moves_buffer, ply):
    """Generate all legal moves into moves_buffer at ply; returns legal count."""
    side_to_move = game_state[0]
    opponent_side = 1 - side_to_move
    king_bb = piece_bbs[5 if side_to_move == WHITE else 11]
    if king_bb:
        original_king_sq = get_lsb_index(king_bb)
        in_check = is_square_attacked(piece_bbs, occupancy_bbs, int(original_king_sq), int(opponent_side))
    else:
        original_king_sq, in_check = np.int8(-1), False

    if in_check:
        move_count = generate_evasions_buffer(piece_bbs, occupancy_bbs, game_state, moves_buffer, ply)
    else:
        move_count = generate_pseudo_legal_moves_buffer(piece_bbs, occupancy_bbs, game_state, moves_buffer, ply)

    legal_count = 0
    pinned = get_pinned_pieces(piece_bbs, occupancy_bbs, int(side_to_move))
    all_pieces_bb = occupancy_bbs[2]
    occ_without_king = all_pieces_bb ^ king_bb

    for i in range(move_count):
        move = moves_buffer[ply, i]
        from_sq, to_sq, flag = get_from_square(move), get_to_square(move), get_special_move_flag(move)
        legal = False
        if in_check:
            if from_sq == original_king_sq:
                legal = not is_square_attacked_with_occ(piece_bbs, to_sq, occ_without_king, opponent_side)
            elif flag != SPECIAL_MOVE_FLAG_EN_PASSANT:
                legal = (pinned & _mg_bit(from_sq)) == EMPTY
            else:
                unmake_info = make_move(piece_bbs, occupancy_bbs, game_state, move)
                legal = not is_square_attacked(piece_bbs, occupancy_bbs, int(original_king_sq), int(game_state[0]))
                unmake_move(piece_bbs, occupancy_bbs, game_state, move, unmake_info)
        else:
            if from_sq != original_king_sq and flag != SPECIAL_MOVE_FLAG_EN_PASSANT:
                legal = (pinned & _mg_bit(from_sq)) == EMPTY or (_ld_line_bb(from_sq, to_sq) & king_bb) != EMPTY
            elif from_sq == original_king_sq and flag != SPECIAL_MOVE_FLAG_CASTLING:
                legal = not is_square_attacked_with_occ(piece_bbs, to_sq, occ_without_king, opponent_side)
            elif flag == SPECIAL_MOVE_FLAG_CASTLING:
                mid_sq = (from_sq + to_sq) >> 1
                legal = (not is_square_attacked_with_occ(piece_bbs, int(mid_sq), all_pieces_bb, int(opponent_side)) and not is_square_attacked_with_occ(piece_bbs, int(to_sq), all_pieces_bb, int(opponent_side)))
            else:
                ep_cap_sq = (from_sq & 56) | (to_sq & 7)
                occ_ep = (all_pieces_bb ^ _mg_bit(from_sq) ^ _mg_bit(ep_cap_sq)) | _mg_bit(to_sq)
                legal = not is_square_attacked_with_occ(piece_bbs, original_king_sq, occ_ep, opponent_side)
        if legal:
            moves_buffer[ply, legal_count] = move
            legal_count += 1
    return legal_count


def generate_legal_moves(piece_bbs, occupancy_bbs, game_state):
    """Allocate an array and return all legal moves for the position."""
    moves = np.zeros((1, 256), dtype=np.uint16)
    count = generate_legal_moves_buffer(piece_bbs, occupancy_bbs, game_state, moves, 0)
    return moves[0, :count]


@numba.njit(cache=True, boundscheck=False, fastmath=True, inline='always')
def _is_in_check_raw(pb_ptr, ob_ptr, gs_ptr):
    """Zero-NRT in-check check for the side to move."""
    piece_bbs, occupancy_bbs, game_state = int_to_ptr(pb_ptr, np.uint64), int_to_ptr(ob_ptr, np.uint64), int_to_ptr(gs_ptr, np.uint64)
    side_to_move = game_state[0]
    king_bb = piece_bbs[5 if side_to_move == WHITE else 11]
    if king_bb == 0: return False
    return _sq_attacked_core_ptr(pb_ptr, int(get_lsb_index(king_bb)), occupancy_bbs[2], int(1 - side_to_move))


@numba.njit(cache=True, boundscheck=False, fastmath=True, inline='always')
def _is_in_check_jit(piece_bbs, occupancy_bbs, game_state):
    """Return True if the side to move is currently in check."""
    return _is_in_check_raw(array_data_ptr(piece_bbs), array_data_ptr(occupancy_bbs), array_data_ptr(game_state))


def is_in_check(piece_bbs, occupancy_bbs, game_state):
    """Return True if the side to move is in check."""
    return _is_in_check_jit(piece_bbs, occupancy_bbs, game_state)


@numba.njit(cache=True, boundscheck=False, fastmath=True, inline='always')
def has_sufficient_material_raw(pb_ptr):
    """Zero-NRT sufficient mating material check."""
    piece_bbs = _pb(pb_ptr)
    if (piece_bbs[0] | piece_bbs[3] | piece_bbs[4] | piece_bbs[6] | piece_bbs[9] | piece_bbs[10]) != EMPTY: return True
    wb_cnt, bb_cnt = count_bits(piece_bbs[2]), count_bits(piece_bbs[8])
    w_minors = count_bits(piece_bbs[1]) + wb_cnt
    b_minors = count_bits(piece_bbs[7]) + bb_cnt
    if w_minors > 1 or b_minors > 1: return True
    if w_minors == 1 and b_minors == 1:
        if wb_cnt == 1 and bb_cnt == 1:
            light_sq = np.uint64(0x55AA55AA55AA55AA)
            return ((piece_bbs[2] & light_sq) != EMPTY) != ((piece_bbs[8] & light_sq) != EMPTY)
        return True
    return False


@numba.njit(numba.boolean(piece_bbs_signature), cache=True, boundscheck=False, fastmath=True)
def has_sufficient_material(piece_bbs):
    """Return True if either side has sufficient mating material."""
    return has_sufficient_material_raw(array_data_ptr(piece_bbs))


@njit_sig(numba.int64(*_GEN_5_ARGS), fn_sym="chess_fn_gen_quiets", cache=True, boundscheck=False, fastmath=True, inline='never')
def generate_pseudo_legal_quiets_raw(pb_ptr, ob_ptr, gs_ptr, row_ptr, start_idx):
    """Zero-NRT pseudo-legal quiet moves (& underpromotions) into row_ptr."""
    piece_bbs, occupancy_bbs, game_state = int_to_ptr(pb_ptr, np.uint64), int_to_ptr(ob_ptr, np.uint64), int_to_ptr(gs_ptr, np.uint64)
    move_count = start_idx
    is_white = game_state[0] == WHITE
    off = 0 if is_white else 6
    all_pieces_bb = occupancy_bbs[2]
    empty_squares = ~all_pieces_bb
    p_bb = piece_bbs[off + PAWN]

    if is_white:
        single_pushes = (p_bb << 8) & empty_squares
        double_pushes = ((single_pushes & RANK_3) << 8) & empty_squares
        promo_rank = RANK_8
        s_off, d_off = -8, -16
    else:
        single_pushes = (p_bb >> 8) & empty_squares
        double_pushes = ((single_pushes & RANK_6) >> 8) & empty_squares
        promo_rank = RANK_1
        s_off, d_off = 8, 16

    move_count = _emit_pawn_normal(single_pushes & ~promo_rank, s_off, row_ptr, move_count)
    if single_pushes & promo_rank:
        move_count = _emit_pawn_underpromos(single_pushes & promo_rank, s_off, row_ptr, move_count)
    move_count = _emit_pawn_normal(double_pushes, d_off, row_ptr, move_count)
    cr = game_state[1]
    if cr:
        move_count = _emit_castling(is_white, cr, all_pieces_bb, row_ptr, move_count)
    move_count = _emit_piece_evasions(piece_bbs[off + KNIGHT], piece_bbs[off + BISHOP], piece_bbs[off + ROOK], piece_bbs[off + QUEEN], all_pieces_bb, empty_squares, row_ptr, move_count, False)
    return _emit_king_moves(piece_bbs[off + KING], empty_squares, row_ptr, move_count)


@numba.njit(cache=True, boundscheck=False, fastmath=True, inline='always')
def generate_pseudo_legal_quiets_buffer(piece_bbs, occupancy_bbs, game_state, moves_buffer, ply, start_idx):
    """Generate pseudo-legal quiet moves (and underpromotions) starting at start_idx."""
    return _call_gen_quiets_sym(array_data_ptr(piece_bbs), array_data_ptr(occupancy_bbs), array_data_ptr(game_state), _row_ptr(moves_buffer, ply), np.int64(start_idx))


@njit_sig(numba.int64(*_GEN_4_ARGS), fn_sym="chess_fn_gen_caps", cache=True, boundscheck=False, fastmath=True, inline='never')
def generate_pseudo_legal_captures_raw(pb_ptr, ob_ptr, gs_ptr, row_ptr):
    """Zero-NRT pseudo-legal captures and queen promotions into row_ptr."""
    piece_bbs, occupancy_bbs, game_state = int_to_ptr(pb_ptr, np.uint64), int_to_ptr(ob_ptr, np.uint64), int_to_ptr(gs_ptr, np.uint64)
    move_count = 0
    is_white = game_state[0] == WHITE
    off = 0 if is_white else 6
    opponent_pieces_bb = occupancy_bbs[1 if is_white else 0]
    all_pieces_bb = occupancy_bbs[2]
    p_bb = piece_bbs[off + PAWN]

    promo_rank = RANK_8 if is_white else RANK_1
    promo_src = RANK_7 if is_white else RANK_2
    if is_white:
        cap_w = ((p_bb & NOT_A_FILE) << 7) & opponent_pieces_bb
        cap_e = ((p_bb & NOT_H_FILE) << 9) & opponent_pieces_bb
        s_off, w_off, e_off = -8, -7, -9
    else:
        cap_w = ((p_bb & NOT_H_FILE) >> 7) & opponent_pieces_bb
        cap_e = ((p_bb & NOT_A_FILE) >> 9) & opponent_pieces_bb
        s_off, w_off, e_off = 8, 7, 9

    if p_bb & promo_src:
        push_promos = (((p_bb & promo_src) << 8) if is_white else ((p_bb & promo_src) >> 8)) & ~all_pieces_bb
        if push_promos:
            move_count = _emit_pawn_queen_promos(push_promos, s_off, row_ptr, move_count)
        move_count = _emit_pawn_promos(cap_w & promo_rank, w_off, row_ptr, move_count)
        move_count = _emit_pawn_promos(cap_e & promo_rank, e_off, row_ptr, move_count)
    move_count = _emit_pawn_normal(cap_w & ~promo_rank, w_off, row_ptr, move_count)
    move_count = _emit_pawn_normal(cap_e & ~promo_rank, e_off, row_ptr, move_count)
    if game_state[2] != 64:
        move_count = _emit_pawn_ep(game_state[2], p_bb, is_white, row_ptr, move_count)

    move_count = _emit_piece_evasions(piece_bbs[off + KNIGHT], piece_bbs[off + BISHOP], piece_bbs[off + ROOK], piece_bbs[off + QUEEN], all_pieces_bb, opponent_pieces_bb, row_ptr, move_count)
    return _emit_king_moves(piece_bbs[off + KING], opponent_pieces_bb, row_ptr, move_count)


@numba.njit(cache=True, boundscheck=False, fastmath=True, inline='always')
def generate_pseudo_legal_captures_buffer(piece_bbs, occupancy_bbs, game_state, moves_buffer, ply):
    """Generate pseudo-legal capture and queen-promotion moves into moves_buffer at ply."""
    return _call_gen_caps_sym(array_data_ptr(piece_bbs), array_data_ptr(occupancy_bbs), array_data_ptr(game_state), _row_ptr(moves_buffer, ply))


@njit_sig(numba.int64(*_GEN_5_ARGS), fn_sym="chess_fn_gen_qchecks", cache=True, boundscheck=False, fastmath=True, inline='never')
def generate_quiet_checks_raw(pb_ptr, ob_ptr, gs_ptr, row_ptr, start_idx):
    """Zero-NRT pseudo-legal non-capture checking moves (& knight underpromotions) into row_ptr."""
    piece_bbs, occupancy_bbs, game_state = int_to_ptr(pb_ptr, np.uint64), int_to_ptr(ob_ptr, np.uint64), int_to_ptr(gs_ptr, np.uint64)
    is_white = game_state[0] == WHITE
    off = 0 if is_white else 6
    opp_side = BLACK if is_white else WHITE
    their_king_bb = piece_bbs[11 if is_white else 5]
    if their_king_bb == EMPTY:
        return start_idx

    move_count = start_idx
    their_king_sq = get_lsb_index(their_king_bb)
    all_occ = occupancy_bbs[2]
    empty = ~all_occ
    own_pieces = occupancy_bbs[0 if is_white else 1]
    blockers, _ = _call_get_blockers_sym(pb_ptr, ob_ptr, np.int64(opp_side))
    dc = blockers & own_pieces

    check_sq_pawn = _ld_pawn_att(WHITE if is_white else BLACK, their_king_sq)
    check_sq_knight = _ld_knight_att(their_king_sq)
    check_sq_bishop = get_bishop_attacks(their_king_sq, all_occ)
    check_sq_rook = get_rook_attacks(their_king_sq, all_occ)
    check_sq_queen = check_sq_bishop | check_sq_rook

    p_bb = piece_bbs[off + PAWN]
    promo_src = RANK_7 if is_white else RANK_2
    pawns_not_7 = p_bb & ~promo_src
    pawns_on_7 = p_bb & promo_src
    if is_white:
        b1 = (pawns_not_7 << np.uint64(8)) & empty
        b2 = ((b1 & RANK_3) << np.uint64(8)) & empty
        s_off, d_off = -8, -16
    else:
        b1 = (pawns_not_7 >> np.uint64(8)) & empty
        b2 = ((b1 & RANK_6) >> np.uint64(8)) & empty
        s_off, d_off = 8, 16
    chk1 = b1 & check_sq_pawn
    chk2 = b2 & check_sq_pawn
    dc_pawns = dc & pawns_not_7
    if dc_pawns:
        their_king_file_mask = np.uint64(0x0101010101010101) << np.uint64(their_king_sq & 7)
        dc_cand = dc_pawns & ~their_king_file_mask
        if is_white:
            dc1 = (dc_cand << np.uint64(8)) & empty
            dc2 = ((dc1 & RANK_3) << np.uint64(8)) & empty
        else:
            dc1 = (dc_cand >> np.uint64(8)) & empty
            dc2 = ((dc1 & RANK_6) >> np.uint64(8)) & empty
        chk1 |= dc1
        chk2 |= dc2
    if chk1:
        move_count = _emit_pawn_normal(chk1, s_off, row_ptr, move_count)
    if chk2:
        move_count = _emit_pawn_normal(chk2, d_off, row_ptr, move_count)
    if pawns_on_7:
        push_k = (((pawns_on_7 << np.uint64(8)) if is_white else (pawns_on_7 >> np.uint64(8))) & empty & check_sq_knight)
        if push_k:
            move_count = _emit_pawn_knight_promos(push_k, s_off, row_ptr, move_count)

    n_bb = piece_bbs[off + KNIGHT]
    n_dc = n_bb & dc
    while n_dc:
        from_sq = get_lsb_index(n_dc)
        move_count = _emit_targets(from_sq, _ld_knight_att(from_sq) & empty, row_ptr, move_count)
        n_dc &= n_dc - np.uint64(1)
    t_n = check_sq_knight & empty
    if t_n:
        n_dir = n_bb & ~dc
        while n_dir:
            from_sq = get_lsb_index(n_dir)
            move_count = _emit_targets(from_sq, _ld_knight_att(from_sq) & t_n, row_ptr, move_count)
            n_dir &= n_dir - np.uint64(1)

    b_bb = piece_bbs[off + BISHOP]
    b_dc = b_bb & dc
    while b_dc:
        from_sq = get_lsb_index(b_dc)
        move_count = _emit_targets(from_sq, get_bishop_attacks(from_sq, all_occ) & empty & ~_ld_line_bb(from_sq, their_king_sq), row_ptr, move_count)
        b_dc &= b_dc - np.uint64(1)
    t_b = check_sq_bishop & empty
    if t_b:
        b_dir = b_bb & ~dc
        while b_dir:
            from_sq = get_lsb_index(b_dir)
            if _ld_bishop_ray(from_sq) & t_b:
                move_count = _emit_targets(from_sq, get_bishop_attacks(from_sq, all_occ) & t_b, row_ptr, move_count)
            b_dir &= b_dir - np.uint64(1)

    r_bb = piece_bbs[off + ROOK]
    r_dc = r_bb & dc
    while r_dc:
        from_sq = get_lsb_index(r_dc)
        move_count = _emit_targets(from_sq, get_rook_attacks(from_sq, all_occ) & empty & ~_ld_line_bb(from_sq, their_king_sq), row_ptr, move_count)
        r_dc &= r_dc - np.uint64(1)
    t_r = check_sq_rook & empty
    if t_r:
        r_dir = r_bb & ~dc
        while r_dir:
            from_sq = get_lsb_index(r_dir)
            if _ld_rook_ray(from_sq) & t_r:
                move_count = _emit_targets(from_sq, get_rook_attacks(from_sq, all_occ) & t_r, row_ptr, move_count)
            r_dir &= r_dir - np.uint64(1)

    t_q = check_sq_queen & empty
    if t_q:
        q_bb = piece_bbs[off + QUEEN]
        while q_bb:
            from_sq = get_lsb_index(q_bb)
            if (_ld_bishop_ray(from_sq) | _ld_rook_ray(from_sq)) & t_q:
                move_count = _emit_targets(from_sq, (get_bishop_attacks(from_sq, all_occ) | get_rook_attacks(from_sq, all_occ)) & t_q, row_ptr, move_count)
            q_bb &= q_bb - np.uint64(1)

    k_bb = piece_bbs[off + KING]
    if k_bb & dc:
        from_sq = get_lsb_index(k_bb)
        move_count = _emit_targets(from_sq, _ld_king_att(from_sq) & empty & ~_ld_line_bb(from_sq, their_king_sq), row_ptr, move_count)

    return move_count


@numba.njit(cache=True, boundscheck=False, fastmath=True, inline='always')
def generate_quiet_checks_buffer(piece_bbs, occupancy_bbs, game_state, moves_buffer, ply, start_idx=0):
    """Generate pseudo-legal non-capture checking moves into moves_buffer at ply."""
    return _call_gen_qchecks_sym(array_data_ptr(piece_bbs), array_data_ptr(occupancy_bbs), array_data_ptr(game_state), _row_ptr(moves_buffer, ply), np.int64(start_idx))

