#include "bitboard.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>

#include "tables_generated.h"

Magic BISHOP_MAGICS[64];
Magic ROOK_MAGICS[64];
Bitboard KNIGHT_ATTACKS[64];
Bitboard KING_ATTACKS[64];
Bitboard PAWN_ATTACKS[2][64];
Bitboard ROOK_RAYS[64];
Bitboard BISHOP_RAYS[64];
Bitboard SQUARES_BETWEEN[64][64];
Bitboard LINE_BB[64][64];
Bitboard FILE_MASKS[8];
Bitboard RANK_MASKS[8];
Bitboard KING_ZONES[64];
Bitboard KING_RING_MASKS[64][8];

namespace {

// Packed sizes identical to Python: 41,984 B bishop + 819,200 B rook.
constexpr int BISHOP_TABLE_SIZE = 5248;
constexpr int ROOK_TABLE_SIZE = 102400;
Bitboard BISHOP_TABLE[BISHOP_TABLE_SIZE];
Bitboard ROOK_TABLE[ROOK_TABLE_SIZE];

bool on_board(int r, int f) { return r >= 0 && r < 8 && f >= 0 && f < 8; }

Bitboard mask_bishop(int sq) {
    Bitboard a = 0;
    int tr = sq / 8, tf = sq % 8;
    for (int r = tr + 1, f = tf + 1; r < 7 && f < 7; ++r, ++f) a |= sq_bb(r * 8 + f);
    for (int r = tr - 1, f = tf + 1; r > 0 && f < 7; --r, ++f) a |= sq_bb(r * 8 + f);
    for (int r = tr + 1, f = tf - 1; r < 7 && f > 0; ++r, --f) a |= sq_bb(r * 8 + f);
    for (int r = tr - 1, f = tf - 1; r > 0 && f > 0; --r, --f) a |= sq_bb(r * 8 + f);
    return a;
}

Bitboard mask_rook(int sq) {
    Bitboard a = 0;
    int tr = sq / 8, tf = sq % 8;
    for (int r = tr + 1; r < 7; ++r) a |= sq_bb(r * 8 + tf);
    for (int r = tr - 1; r > 0; --r) a |= sq_bb(r * 8 + tf);
    for (int f = tf + 1; f < 7; ++f) a |= sq_bb(tr * 8 + f);
    for (int f = tf - 1; f > 0; --f) a |= sq_bb(tr * 8 + f);
    return a;
}

Bitboard slide(int sq, Bitboard block, const int (*dirs)[2]) {
    Bitboard a = 0;
    int tr = sq / 8, tf = sq % 8;
    for (int d = 0; d < 4; ++d) {
        for (int r = tr + dirs[d][0], f = tf + dirs[d][1]; on_board(r, f); r += dirs[d][0], f += dirs[d][1]) {
            a |= sq_bb(r * 8 + f);
            if (block & sq_bb(r * 8 + f)) break;
        }
    }
    return a;
}

constexpr int BISHOP_DIRS[4][2] = {{1, 1}, {-1, 1}, {1, -1}, {-1, -1}};
constexpr int ROOK_DIRS[4][2] = {{1, 0}, {-1, 0}, {0, 1}, {0, -1}};

void init_sliders(Magic* magics, Bitboard* table, int table_size, const uint64_t* magic_nums,
                  const uint8_t* rel_bits, const int (*dirs)[2], bool bishop) {
#ifdef USE_PEXT
    (void)magic_nums;
#endif
    int offset = 0;
    for (int sq = 0; sq < 64; ++sq) {
        Magic& m = magics[sq];
        m.mask = bishop ? mask_bishop(sq) : mask_rook(sq);
#ifndef USE_PEXT
        m.magic = magic_nums[sq];
        m.shift = 64u - rel_bits[sq];
#endif
        m.attacks = table + offset;
        if (popcount(m.mask) != rel_bits[sq]) {
            std::fprintf(stderr, "relevant-bits mismatch at sq %d\n", sq);
            std::abort();
        }
        Bitboard occ = 0;
        do {  // Carry-Rippler subset enumeration.
            Bitboard att = slide(sq, occ, dirs);
            Bitboard& slot = table[offset + m.index(occ)];
            if (slot && slot != att) {
                std::fprintf(stderr, "destructive magic collision at sq %d\n", sq);
                std::abort();
            }
            slot = att;
            occ = (occ - m.mask) & m.mask;
        } while (occ);
        offset += 1 << rel_bits[sq];
    }
    if (offset != table_size) {
        std::fprintf(stderr, "slider table size mismatch %d != %d\n", offset, table_size);
        std::abort();
    }
}

}  // namespace

void bitboards_init() {
    static bool done = false;
    if (done) return;
    done = true;

    for (int f = 0; f < 8; ++f) FILE_MASKS[f] = 0x0101010101010101ULL << f;
    for (int r = 0; r < 8; ++r) RANK_MASKS[r] = 0xFFULL << (r * 8);

    // SF11 3x3 king zones clamped to B2-G7 (bitboard_utils._init_king_attack_zones).
    for (int sq = 0; sq < 64; ++sq) {
        int cr = std::max(1, std::min(6, sq / 8));
        int cf = std::max(1, std::min(6, sq % 8));
        Bitboard bb = 0;
        for (int r = cr - 1; r <= cr + 1; ++r)
            for (int f = cf - 1; f <= cf + 1; ++f)
                bb |= sq_bb(r * 8 + f);
        KING_ZONES[sq] = bb;
    }

    // Chebyshev distance rings around ksq (bitboard_utils._init_king_ring_masks).
    for (int ksq = 0; ksq < 64; ++ksq) {
        for (int d = 0; d < 8; ++d) KING_RING_MASKS[ksq][d] = 0;
        int kr = ksq >> 3, kf = ksq & 7;
        for (int sq = 0; sq < 64; ++sq) {
            int d = std::max(std::abs((sq >> 3) - kr), std::abs((sq & 7) - kf));
            KING_RING_MASKS[ksq][d] |= sq_bb(sq);
        }
    }

    for (int sq = 0; sq < 64; ++sq) {
        Bitboard b = sq_bb(sq);
        KNIGHT_ATTACKS[sq] = ((b << 17) & NOT_A_FILE) | ((b << 15) & NOT_H_FILE) | ((b << 10) & NOT_AB_FILE) |
                             ((b << 6) & NOT_GH_FILE) | ((b >> 6) & NOT_AB_FILE) | ((b >> 10) & NOT_GH_FILE) |
                             ((b >> 15) & NOT_A_FILE) | ((b >> 17) & NOT_H_FILE);
        KING_ATTACKS[sq] = (((b << 1) | (b << 9) | (b >> 7)) & NOT_A_FILE) |
                           (((b >> 1) | (b >> 9) | (b << 7)) & NOT_H_FILE) | (b << 8) | (b >> 8);
        PAWN_ATTACKS[WHITE][sq] = ((b & NOT_A_FILE) >> 9) | ((b & NOT_H_FILE) >> 7);
        PAWN_ATTACKS[BLACK][sq] = ((b & NOT_H_FILE) << 9) | ((b & NOT_A_FILE) << 7);
    }

    for (int sq = 0; sq < 64; ++sq) {
        int r = sq / 8, f = sq % 8;
        ROOK_RAYS[sq] = 0;
        for (int k = 0; k < 8; ++k) {
            if (k != r) ROOK_RAYS[sq] |= sq_bb(k * 8 + f);
            if (k != f) ROOK_RAYS[sq] |= sq_bb(r * 8 + k);
        }
        BISHOP_RAYS[sq] = slide(sq, 0, BISHOP_DIRS);
    }

    for (int s1 = 0; s1 < 64; ++s1) {
        int r1 = s1 / 8, f1 = s1 % 8;
        for (int s2 = 0; s2 < 64; ++s2) {
            SQUARES_BETWEEN[s1][s2] = 0;
            LINE_BB[s1][s2] = 0;
            if (s1 == s2) continue;
            int r2 = s2 / 8, f2 = s2 % 8;
            int dr = (r2 > r1) - (r2 < r1), df = (f2 > f1) - (f2 < f1);
            bool aligned = r1 == r2 || f1 == f2 || std::abs(r1 - r2) == std::abs(f1 - f2);
            if (!aligned) continue;
            for (int r = r1 + dr, f = f1 + df; r != r2 || f != f2; r += dr, f += df)
                SQUARES_BETWEEN[s1][s2] |= sq_bb(r * 8 + f);
            Bitboard line = sq_bb(s1);
            for (int sign = 1; sign >= -1; sign -= 2)
                for (int r = r1 + sign * dr, f = f1 + sign * df; on_board(r, f); r += sign * dr, f += sign * df)
                    line |= sq_bb(r * 8 + f);
            LINE_BB[s1][s2] = line;
        }
    }

    init_sliders(BISHOP_MAGICS, BISHOP_TABLE, BISHOP_TABLE_SIZE, gen::BISHOP_MAGIC_NUMBERS,
                 gen::BISHOP_RELEVANT_BITS, BISHOP_DIRS, true);
    init_sliders(ROOK_MAGICS, ROOK_TABLE, ROOK_TABLE_SIZE, gen::ROOK_MAGIC_NUMBERS,
                 gen::ROOK_RELEVANT_BITS, ROOK_DIRS, false);
}
