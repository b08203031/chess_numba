// Tapered Classical HCE evaluation (port of chess_engine/classical/evaluation.py)
// with per-thread 64B-aligned EvalCache, cached ew_sig, and pre-packed SWAR weights.
#pragma once
#include <cstddef>
#include <cstdint>
#include <memory>
#include <new>

#include "eval_weights.h"
#include "material.h"
#include "pawns.h"
#include "position.h"

constexpr size_t EVAL_CACHE_SIZE = 16384;  // 512 KiB/thread (32-byte entries)
constexpr uint64_t EVAL_CACHE_MASK = EVAL_CACHE_SIZE - 1;

struct alignas(32) EvalCacheEntry {
    uint64_t key = 0;
    Bitboard pinned_w = 0;
    Bitboard pinned_b = 0;
    int32_t score = 0;
    uint8_t halfmove = 255;
    uint8_t valid = 0;
    uint16_t pad = 0;
};
static_assert(sizeof(EvalCacheEntry) == 32, "EvalCacheEntry must be 32 bytes");

struct EvalCache {
    struct AlignedDeleter {
        void operator()(EvalCacheEntry* p) const noexcept {
            if (p) ::operator delete(p, std::align_val_t{64});
        }
    };
    std::unique_ptr<EvalCacheEntry[], AlignedDeleter> entries;
    EvalCache() = default;
    void ensure_allocated() {
        if (entries) return;
        void* mem = ::operator new(EVAL_CACHE_SIZE * sizeof(EvalCacheEntry), std::align_val_t{64});
        EvalCacheEntry* raw = static_cast<EvalCacheEntry*>(mem);
        for (size_t i = 0; i < EVAL_CACHE_SIZE; ++i) new (&raw[i]) EvalCacheEntry();
        entries.reset(raw);
    }
    void clear() {
        if (!entries) return;
        for (size_t i = 0; i < EVAL_CACHE_SIZE; ++i) entries[i].valid = 0;
    }
};

struct PieceSwar {
    uint64_t kp = 0, mbp = 0, ro = 0, bp = 0, ldb = 0, tr = 0, rqf = 0, wq = 0;
};

struct ThreatSwar {
    uint64_t safe_pawn = 0;
    uint64_t minor_thr[5] = {};
    uint64_t rook_thr[5] = {};
    uint64_t king_thr = 0;
    uint64_t hanging = 0;
    uint64_t restricted = 0;
    uint64_t pawn_push = 0;
    uint64_t koq = 0;
    uint64_t soq = 0;
    bool has_restricted = false;
};

struct EvalContext {
    PawnTable pawn_table;
    MaterialTable material_table;
    EvalCache eval_cache;
    int32_t ew[EW_SIZE];
    uint64_t ew_sig = 0;
    PieceSwar ps;
    ThreatSwar ts;
    uint64_t space_recip = 0;
    int32_t space_threshold = 0;
    int32_t init_mg_base = 0;
    int32_t contempt_mg = 0;
    int32_t contempt_eg = 0;

    EvalContext();
    void refresh_from_ew();
    void reset_ew_defaults();
    void set_eval_weights(const int32_t new_ew[EW_SIZE]);
    void set_contempt(int root_side, int32_t contempt_cp) {
        const int32_t mg = (root_side == WHITE) ? contempt_cp : -contempt_cp;
        const int32_t eg = (root_side == WHITE) ? (contempt_cp / 2) : -(contempt_cp / 2);
        if (mg != contempt_mg || eg != contempt_eg) {
            contempt_mg = mg;
            contempt_eg = eg;
            eval_cache.clear();
        }
    }
    void ensure_tables() {
        pawn_table.ensure_allocated();
        material_table.ensure_allocated();
        eval_cache.ensure_allocated();
    }
    void clear_tables() {
        pawn_table.clear();
        material_table.clear();
        eval_cache.clear();
    }
    inline void prefetch(uint64_t key, uint64_t pawn_key) const {
        __builtin_prefetch(&eval_cache.entries[key & EVAL_CACHE_MASK], 0, 3);
        __builtin_prefetch(&pawn_table.entries[pawn_key & PAWN_TABLE_MASK], 0, 3);
    }
};

struct EvalResult {
    int32_t score;
    Bitboard pinned_w;
    Bitboard pinned_b;
};

EvalResult evaluate(const Position& pos, EvalContext& ctx, bool lazy = false, bool use_cache = true);
EvalResult evaluate_for_search(const Position& pos, EvalContext& ctx);
