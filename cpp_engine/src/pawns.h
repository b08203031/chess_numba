// Pawn structure tables, 64-byte aligned hash cache, and piece coordination (port of pawns.py).
#pragma once
#include <cstddef>
#include <memory>
#include <new>

#include "position.h"

constexpr Bitboard CENTER_FILES = 0x3C3C3C3C3C3C3C3CULL;
constexpr size_t PAWN_TABLE_SIZE = 16384;  // 1 MiB/thread (64-byte entries, L2/L3 friendly)
constexpr uint64_t PAWN_TABLE_MASK = PAWN_TABLE_SIZE - 1;

extern uint8_t MANHATTAN_DIST[64][64];
extern uint8_t CHEBYSHEV_DIST[64][64];
extern Bitboard ADJACENT_FILES[8];
extern Bitboard WHITE_FORWARD_RANKS[64];
extern Bitboard BLACK_FORWARD_RANKS[64];
extern Bitboard WHITE_PASSED_MASKS[64];
extern Bitboard BLACK_PASSED_MASKS[64];
extern Bitboard WHITE_FORWARD_FILE[64];
extern Bitboard BLACK_FORWARD_FILE[64];
extern Bitboard PHALANX_MASK[64];
extern Bitboard WHITE_SUPPORT_MASK[64];
extern Bitboard BLACK_SUPPORT_MASK[64];
extern Bitboard WHITE_BWD_MASK[64];
extern Bitboard BLACK_BWD_MASK[64];

constexpr uint32_t PAWN_META_INVALID = 0x0000FFFFu;

inline uint32_t pack_pawn_meta(int w_ksq, int b_ksq, uint32_t cr) {
    return uint32_t(w_ksq & 0xFF) | (uint32_t(b_ksq & 0xFF) << 8) | ((cr & 0xFFu) << 16);
}

struct alignas(64) PawnEntry {
    uint64_t key = 0;
    Bitboard w_passed = 0, b_passed = 0;
    Bitboard w_attacks_span = 0, b_attacks_span = 0;
    int32_t mg = 0, eg = 0;
    int16_t w_shield_mg = 0, w_shield_eg = 0;
    int16_t b_shield_mg = 0, b_shield_eg = 0;
    uint32_t meta = PAWN_META_INVALID;  // w_ksq | (b_ksq << 8) | (castling << 16)
};
static_assert(sizeof(PawnEntry) == 64, "PawnEntry must fit in one 64-byte cache line");

struct PawnTable {
    struct AlignedDeleter {
        void operator()(PawnEntry* p) const noexcept {
            if (p) ::operator delete(p, std::align_val_t{64});
        }
    };
    std::unique_ptr<PawnEntry[], AlignedDeleter> entries;
    PawnTable() = default;
    void ensure_allocated() {
        if (entries) return;
        void* mem = ::operator new(PAWN_TABLE_SIZE * sizeof(PawnEntry), std::align_val_t{64});
        PawnEntry* raw = static_cast<PawnEntry*>(mem);
        for (size_t i = 0; i < PAWN_TABLE_SIZE; ++i) new (&raw[i]) PawnEntry();
        entries.reset(raw);
    }
    void clear() {
        if (!entries) return;
        for (size_t i = 0; i < PAWN_TABLE_SIZE; ++i) {
            entries[i].key = 0;
            entries[i].meta = PAWN_META_INVALID;
        }
    }
};

struct PawnEvalResult {
    int32_t mg, eg;
    int32_t w_sh_mg, w_sh_eg;
    int32_t b_sh_mg, b_sh_eg;
    Bitboard w_passed, b_passed;
    Bitboard w_span, b_span;
};

void pawns_init();

PawnEvalResult evaluate_pawn_structure_kings(const Position& pos, int w_ksq, int b_ksq, PawnTable& pt,
                                             const int32_t* ew);

void evaluate_piece_coordination(const Position& pos, const int32_t counts[12], const int32_t* ew,
                                 int32_t& mg_out, int32_t& eg_out);
