// 4-way associative Transposition Table with lockless 16-bit XOR checksum (port of transposition_table.py).
#pragma once
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <new>

#include "types.h"

constexpr uint8_t TT_FLAG_NONE = 0;
constexpr uint8_t TT_FLAG_EXACT = 1;
constexpr uint8_t TT_FLAG_ALPHA = 2;
constexpr uint8_t TT_FLAG_BETA = 3;
constexpr int16_t TT_EVAL_NONE = 32767;

struct TTEntry {
    std::atomic<uint64_t> lo;
    std::atomic<uint64_t> hi;
};
static_assert(sizeof(TTEntry) == 16, "TTEntry must be 16 bytes");
static_assert(std::atomic<uint64_t>::is_always_lock_free, "atomic<uint64_t> must be lock-free");

class TranspositionTable {
public:
    explicit TranspositionTable(int size_mb = 512) { resize(size_mb); }
    TranspositionTable(const TranspositionTable&) = delete;
    TranspositionTable& operator=(const TranspositionTable&) = delete;

    void resize(int size_mb);
    void clear();

    size_t size() const { return num_entries_; }

    void prefetch(uint64_t zobrist_key) const {
        if (num_entries_ >= 4) {
            const size_t base = size_t(((zobrist_key >> 32) & mask_) << 2);
            __builtin_prefetch(&entries_[base], 0, 3);
        }
    }

    bool probe(uint64_t zobrist_key, uint8_t& flag, int32_t& depth, int32_t& score,
               int16_t& static_eval, bool& is_pv, Move& best_move) const;

    void probe_best_move(uint64_t zobrist_key, uint8_t& flag, Move& best_move) const;

    void store(uint64_t zobrist_key, int depth, int score, int16_t static_eval,
               int flag, Move best_move, uint8_t current_generation, bool is_pv);

    void penalize(uint64_t zobrist_key, int penalty);

    int hashfull(uint8_t current_generation) const;

private:
    struct AlignedDeleter {
        void operator()(TTEntry* p) const noexcept {
            if (p) ::operator delete(p, std::align_val_t{64});
        }
    };

    std::unique_ptr<TTEntry[], AlignedDeleter> entries_;
    size_t num_entries_ = 0;
    uint64_t mask_ = 0;  // (num_entries >> 2) - 1
};
