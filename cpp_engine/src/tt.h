// 4-way associative Transposition Table with lockless 16-bit XOR checksum (port of transposition_table.py).
#pragma once
#include <cstddef>
#include <cstdint>
#include <memory>
#include <new>

#include "profiler.h"
#include "types.h"

constexpr uint8_t TT_FLAG_NONE = 0;
constexpr uint8_t TT_FLAG_EXACT = 1;
constexpr uint8_t TT_FLAG_ALPHA = 2;
constexpr uint8_t TT_FLAG_BETA = 3;
constexpr int16_t TT_EVAL_NONE = 32767;

struct TTEntry {
    uint64_t lo;
    uint64_t hi;
};
static_assert(sizeof(TTEntry) == 16, "TTEntry must be 16 bytes");

namespace tt_detail {

template <bool SMP>
inline uint64_t load_u64(const uint64_t* p) {
    if constexpr (SMP) return __atomic_load_n(p, __ATOMIC_RELAXED);
    else return *p;
}

template <bool SMP>
inline void store_u64(uint64_t* p, uint64_t v) {
    if constexpr (SMP) __atomic_store_n(p, v, __ATOMIC_RELAXED);
    else *p = v;
}

inline uint16_t compute_checksum(uint32_t key32, int16_t score, int16_t static_eval,
                                 uint8_t depth, uint8_t flag, Move best_move, bool is_pv) {
    const uint16_t k_fold = uint16_t(key32 & 0xFFFFu) ^ uint16_t(key32 >> 16);
    const uint16_t df_u16 = uint16_t(depth) | (uint16_t(flag) << 8);
    const uint16_t pv_u16 = is_pv ? 1u : 0u;
    return uint16_t(k_fold ^ uint16_t(score) ^ uint16_t(static_eval) ^ df_u16 ^ best_move ^ pv_u16 ^ 0x9E37u);
}

inline bool verify_tt(uint64_t lo, uint64_t hi, uint32_t key32, uint8_t& flag, uint8_t& depth,
                      int16_t& score, int16_t& static_eval, uint8_t& gen, Move& best_move, bool& is_pv) {
    score = int16_t(uint16_t((lo >> 32) & 0xFFFFu));
    static_eval = int16_t(uint16_t(lo >> 48));
    depth = uint8_t(hi & 0xFFu);
    flag = uint8_t((hi >> 8) & 0xFFu);
    gen = uint8_t((hi >> 16) & 0xFFu);
    is_pv = ((hi >> 24) & 0xFFu) != 0;
    best_move = Move((hi >> 32) & 0xFFFFu);
    const uint16_t chk = uint16_t(hi >> 48);
    return flag <= TT_FLAG_BETA && chk == compute_checksum(key32, score, static_eval, depth, flag, best_move, is_pv);
}

}  // namespace tt_detail

class TranspositionTable {
public:
    explicit TranspositionTable(int size_mb = 512) { resize(size_mb); }
    TranspositionTable(const TranspositionTable&) = delete;
    TranspositionTable& operator=(const TranspositionTable&) = delete;

    void resize(int size_mb);
    void clear();

    size_t size() const { return num_entries_; }
    bool is_mt_dirty() const { return mt_dirty_; }
    void mark_mt_dirty() { mt_dirty_ = true; }

    void prefetch(uint64_t zobrist_key) const {
        if (num_entries_ >= 4) {
            const size_t base = size_t(((zobrist_key >> 32) & mask_) << 2);
            __builtin_prefetch(&entries_[base], 0, 3);
        }
    }

    template <bool SMP = true>
    inline bool probe(uint64_t zobrist_key, uint8_t& flag, int32_t& depth, int32_t& score,
                      int16_t& static_eval, bool& is_pv, Move& best_move) const {
        PROF_SCOPE(PROF_TT_PROBE);
        if (num_entries_ >= 4) {
            const size_t base = size_t(((zobrist_key >> 32) & mask_) << 2);
            const uint32_t key32 = uint32_t(zobrist_key);
            for (size_t i = 0; i < 4; ++i) {
                const uint64_t lo = tt_detail::load_u64<SMP>(&entries_[base + i].lo);
                if (__builtin_expect(uint32_t(lo) == key32, 0)) {
                    const uint64_t hi = tt_detail::load_u64<SMP>(&entries_[base + i].hi);
                    const uint8_t e_flag_raw = uint8_t((hi >> 8) & 0xFFu);
                    if (e_flag_raw == TT_FLAG_NONE) continue;
                    if constexpr (SMP) {
                        uint8_t e_flag = 0, e_depth = 0, e_gen = 0;
                        int16_t e_score = 0, e_se = TT_EVAL_NONE;
                        Move e_bm = 0;
                        bool e_pv = false;
                        if (!tt_detail::verify_tt(lo, hi, key32, e_flag, e_depth, e_score, e_se, e_gen, e_bm, e_pv))
                            break;
                        flag = e_flag;
                        depth = int32_t(e_depth);
                        score = int32_t(e_score);
                        static_eval = e_se;
                        is_pv = e_pv;
                        best_move = e_bm;
                    } else {
                        flag = e_flag_raw;
                        depth = int32_t(uint8_t(hi & 0xFFu));
                        score = int32_t(int16_t(uint16_t((lo >> 32) & 0xFFFFu)));
                        static_eval = int16_t(uint16_t(lo >> 48));
                        is_pv = ((hi >> 24) & 0xFFu) != 0;
                        best_move = Move((hi >> 32) & 0xFFFFu);
                    }
                    return true;
                }
            }
        }
        flag = TT_FLAG_NONE;
        depth = 0;
        score = 0;
        static_eval = TT_EVAL_NONE;
        is_pv = false;
        best_move = 0;
        return false;
    }

    void probe_best_move(uint64_t zobrist_key, uint8_t& flag, Move& best_move) const;

    template <bool SMP = true>
    void store(uint64_t zobrist_key, int depth, int score, int16_t static_eval,
               int flag, Move best_move, uint8_t current_generation, bool is_pv);

    template <bool SMP = true>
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
    bool mt_dirty_ = false;
};
