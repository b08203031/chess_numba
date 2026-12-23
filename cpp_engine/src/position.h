// Board state + make/unmake (port of fen_parser.py / board_operations.py / zobrist.py).
// Field layout mirrors Python game_state[18]; pack_game_state() reproduces it bit-exactly
// for parity checks against the Numba engine.
#pragma once
#include <algorithm>
#include <string>

#include "move.h"
#include "tables_generated.h"
#include "types.h"

constexpr int CUCKOO_TABLE_SIZE = 8192;
constexpr uint64_t CUCKOO_TABLE_MASK = 0x1FFFULL;
extern uint64_t CUCKOO_KEYS[CUCKOO_TABLE_SIZE];
extern Move CUCKOO_MOVES[CUCKOO_TABLE_SIZE];

inline uint64_t get_tt_key(uint64_t raw_key, int halfmove) {
    if (halfmove < 14) return raw_key;
    const int bucket = std::min((halfmove - 14) >> 3, 11);
    return raw_key ^ gen::RULE50_KEYS[bucket];
}

struct UndoEntry {
    uint64_t key, pawn_key, minor_key, np_key_w, np_key_b, psqt;
    int halfmove;
    int8_t moving_pt, captured_pt;
    uint8_t castling, ep;
};

struct MoveResult {
    int8_t moving_pt;
    int8_t captured_pt;  // -1 if none
};

struct Position {
    Bitboard pieces[12];
    Bitboard occ[3];  // [WHITE, BLACK, ALL]
    int side;
    int castling;
    int ep;  // NO_SQ when none (only set if an enemy pawn can actually capture)
    int halfmove;
    uint64_t key;
    uint64_t pawn_key;
    uint64_t minor_key;
    uint64_t np_key[2];
    uint64_t psqt;  // packed (eg << 32) + mg, wrap-around arithmetic like Python
    int8_t mailbox[64];

    bool set_fen(const std::string& fen);
    std::string fen() const;

    MoveResult make_move(Move m, UndoEntry& u);
    void unmake_move(Move m, const UndoEntry& u);
    void make_null(UndoEntry& u);
    void unmake_null(const UndoEntry& u);

    // Python game_state[18] layout: side, castling, ep, halfmove, key, pawn, minor,
    // np_white, np_black, psqt, then mailbox as int8 packed little-endian into words 10..17.
    void pack_game_state(uint64_t out[18]) const;

    // Full recomputation of hashes/psqt/occupancy/mailbox; returns empty string if consistent.
    std::string verify_incremental() const;

    uint64_t compute_hash() const;
};

void zobrist_init();
