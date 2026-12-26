// Attack tables & geometry (port of move_generator.py / bitboard_utils.py precompute).
// Slider lookup: BMI2 PEXT when compiled with BMI2 (e.g. -march=native on Intel / Zen3+),
// otherwise the same packed magic tables as Python. Pass -DNO_PEXT to force magics (Zen1/2).
#pragma once
#include "types.h"

#if defined(__BMI2__) && !defined(NO_PEXT)
#define USE_PEXT 1
#include <immintrin.h>
#endif

constexpr Bitboard NOT_A_FILE = ~0x0101010101010101ULL;
constexpr Bitboard NOT_H_FILE = ~0x8080808080808080ULL;
constexpr Bitboard NOT_AB_FILE = ~0x0303030303030303ULL;
constexpr Bitboard NOT_GH_FILE = ~0xC0C0C0C0C0C0C0C0ULL;
constexpr Bitboard RANK_1 = 0xFFULL;
constexpr Bitboard RANK_2 = 0xFF00ULL;
constexpr Bitboard RANK_3 = 0xFF0000ULL;
constexpr Bitboard RANK_6 = 0xFF0000000000ULL;
constexpr Bitboard RANK_7 = 0xFF000000000000ULL;
constexpr Bitboard RANK_8 = 0xFF00000000000000ULL;

struct Magic {
    Bitboard mask;
    const Bitboard* attacks;
#ifndef USE_PEXT
    Bitboard magic;
    unsigned shift;
#endif

    unsigned index(Bitboard occ) const {
#ifdef USE_PEXT
        return unsigned(_pext_u64(occ, mask));
#else
        return unsigned(((occ & mask) * magic) >> shift);
#endif
    }
};

extern Magic BISHOP_MAGICS[64];
extern Magic ROOK_MAGICS[64];
extern Bitboard KNIGHT_ATTACKS[64];
extern Bitboard KING_ATTACKS[64];
// PAWN_ATTACKS[c][sq]: squares from which a pawn of color c attacks sq (Python semantics).
extern Bitboard PAWN_ATTACKS[2][64];
extern Bitboard ROOK_RAYS[64];
extern Bitboard BISHOP_RAYS[64];
extern Bitboard SQUARES_BETWEEN[64][64];
extern Bitboard LINE_BB[64][64];
extern Bitboard FILE_MASKS[8];
extern Bitboard RANK_MASKS[8];
extern Bitboard KING_ZONES[64];
extern Bitboard KING_RING_MASKS[64][8];

void bitboards_init();

inline Bitboard bishop_attacks(int sq, Bitboard occ) {
    const Magic& m = BISHOP_MAGICS[sq];
    return m.attacks[m.index(occ)];
}
inline Bitboard rook_attacks(int sq, Bitboard occ) {
    const Magic& m = ROOK_MAGICS[sq];
    return m.attacks[m.index(occ)];
}
inline Bitboard queen_attacks(int sq, Bitboard occ) {
    return bishop_attacks(sq, occ) | rook_attacks(sq, occ);
}
