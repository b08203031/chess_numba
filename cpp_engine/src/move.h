// 16-bit move encoding (port of chess_engine/classical/move.py, bit-identical)
// and 8-byte interleaved ExtMove for cache-friendly search move picking/sorting.
//   bits 0-5  from, 6-11 to, 12-13 promotion (N,B,R,Q), 14-15 special flag
#pragma once
#include <cstdint>
#include <string>
#include "types.h"

constexpr int FLAG_NORMAL = 0;
constexpr int FLAG_PROMOTION = 1;
constexpr int FLAG_EN_PASSANT = 2;
constexpr int FLAG_CASTLING = 3;

constexpr int PROMO_KNIGHT = 0, PROMO_BISHOP = 1, PROMO_ROOK = 2, PROMO_QUEEN = 3;

constexpr Move encode_move(int from, int to, int promo, int flag) {
    return Move(from | (to << 6) | (promo << 12) | (flag << 14));
}
constexpr int move_from(Move m) { return m & 0x3F; }
constexpr int move_to(Move m) { return (m >> 6) & 0x3F; }
constexpr int move_promo(Move m) { return (m >> 12) & 0x3; }
constexpr int move_flag(Move m) { return (m >> 14) & 0x3; }

struct ExtMove {
    Move move;
    int16_t pad;
    int32_t score;
};
static_assert(sizeof(ExtMove) == 8, "ExtMove must be 8 bytes");

inline std::string square_name(int sq) {
    return std::string{char('a' + (sq & 7)), char('1' + (sq >> 3))};
}

inline std::string move_to_uci(Move m) {
    if (m == 0) return "0000";
    std::string s = square_name(move_from(m)) + square_name(move_to(m));
    if (move_flag(m) == FLAG_PROMOTION) s += "nbrq"[move_promo(m)];
    return s;
}
