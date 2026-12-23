// Core scalar types and bit helpers (port of chess_engine/classical constants & bitboard_utils).
#pragma once
#include <cstdint>

using Bitboard = uint64_t;
using Move = uint16_t;

enum Color : int { WHITE = 0, BLACK = 1 };
enum PieceType : int { PAWN = 0, KNIGHT = 1, BISHOP = 2, ROOK = 3, QUEEN = 4, KING = 5 };

// Piece index = color * 6 + piece type (same as piece_bbs[12] in Python).
constexpr int NO_SQ = 64;
constexpr int MAX_MOVES = 256;
constexpr int MAX_PLY = 128;

// Castling rights bits (board_operations.py).
constexpr int WK_CASTLE = 1, WQ_CASTLE = 2, BK_CASTLE = 4, BQ_CASTLE = 8;

inline int lsb(Bitboard b) { return __builtin_ctzll(b); }
inline int msb(Bitboard b) { return 63 - __builtin_clzll(b); }
inline int popcount(Bitboard b) { return __builtin_popcountll(b); }
constexpr Bitboard sq_bb(int sq) { return 1ULL << sq; }
inline bool more_than_one(Bitboard b) { return (b & (b - 1)) != 0; }

// Matches Python's floor division `//` when b > 0 (and arbitrary non-zero b).
inline int64_t floor_div(int64_t a, int64_t b) {
    int64_t q = a / b, r = a % b;
    return (r != 0 && ((r < 0) != (b < 0))) ? q - 1 : q;
}

// Compile-time constant divisor floor division: 1-cycle arithmetic shift for power-of-2 D > 0.
template <int64_t D>
inline constexpr int64_t floor_div_const(int64_t a) {
    static_assert(D != 0, "divisor must be non-zero");
    if constexpr (D > 0 && (D & (D - 1)) == 0) {
        return a >> __builtin_ctzll(static_cast<uint64_t>(D));
    } else {
        const int64_t q = a / D, r = a % D;
        return (r != 0 && ((r < 0) != (D < 0))) ? q - 1 : q;
    }
}

// SWAR (eg << 32) + mg packing identical to constants.PST_PACKED / evaluation.py.
inline constexpr uint64_t pack_swar(int32_t mg, int32_t eg) {
    return (uint64_t(uint32_t(eg)) << 32) + uint64_t(int64_t(mg));
}
inline void unpack_swar(uint64_t s, int32_t& mg, int32_t& eg) {
    mg = int32_t(uint32_t(s));
    eg = int32_t(uint32_t((s + 0x80000000ULL) >> 32));
}
