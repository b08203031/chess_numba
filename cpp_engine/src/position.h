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

struct alignas(64) UndoEntry {
    uint64_t key, pawn_key, minor_key, np_key_w, np_key_b;
    int halfmove;
    int8_t moving_pt, captured_pt;
    uint8_t castling, ep;
    uint64_t psqt;  // at tail so make_move<false>/unmake_move<false> skips it cleanly
    uint64_t kpst;  // incremental v8/v11 KPST SWAR accumulator (uses trailing 8B of CL)
};
static_assert(sizeof(UndoEntry) == 64, "UndoEntry must be 64 bytes");

struct MoveResult {
    int8_t moving_pt;
    int8_t captured_pt;  // -1 if none
};

struct alignas(64) Position {
    // CL 0..1 (bytes 0..127): bitboards + compact state scalars
    Bitboard pieces[12];
    Bitboard occ[3];  // [WHITE, BLACK, ALL]
    int16_t halfmove;
    int8_t side;
    uint8_t castling;
    uint8_t ep;  // NO_SQ when none (only set if an enemy pawn can actually capture)
    uint8_t pad_[3];
    // CL 2 (bytes 128..191): mailbox[64] in ONE single aligned cache line
    int8_t mailbox[64];
    // CL 3 (bytes 192..255): all 5 hash keys + psqt in ONE aligned cache line matching UndoEntry
    uint64_t key;
    uint64_t pawn_key;
    uint64_t minor_key;
    uint64_t np_key[2];
    uint64_t psqt;  // packed (eg << 32) + mg, wrap-around arithmetic like Python
    uint64_t kpst;  // incremental v8/v11 KPST SWAR (w_kpst - b_kpst); 0 when unused
    uint64_t pad2_;

    bool set_fen(const std::string& fen);
    std::string fen() const;

    template <bool UPDATE_PSQT = true>
    MoveResult make_move(Move m, UndoEntry& u);
    template <bool UPDATE_PSQT = true>
    void unmake_move(Move m, const UndoEntry& u);
    void make_null(UndoEntry& u);
    void unmake_null(const UndoEntry& u);

    // Python game_state[18] layout: side, castling, ep, halfmove, key, pawn, minor,
    // np_white, np_black, psqt, then mailbox as int8 packed little-endian into words 10..17.
    void pack_game_state(uint64_t out[18]) const;

    // Full recomputation of hashes/psqt/occupancy/mailbox; returns empty string if consistent.
    std::string verify_incremental() const;

    uint64_t compute_hash() const;
#ifdef HAS_HCE_V8_STRUCTURAL
    uint64_t compute_kpst() const;
#endif
};
static_assert(sizeof(Position) == 256, "Position must be 4 exact 64-byte cache lines");
static_assert(offsetof(Position, mailbox) == 128, "mailbox must be 64B-aligned in CL 2");
static_assert(offsetof(Position, key) == 192, "hash keys must be 64B-aligned in CL 3");

void zobrist_init();
