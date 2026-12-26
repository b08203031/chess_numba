// 6-way associative 64B cache-line-aligned SIMD SOA Transposition Table.
#pragma once
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <memory>
#include <new>

#if defined(__SSE2__)
#include <emmintrin.h>
#endif

#include "profiler.h"
#include "types.h"

constexpr uint8_t TT_FLAG_NONE = 0;
constexpr uint8_t TT_FLAG_EXACT = 1;
constexpr uint8_t TT_FLAG_ALPHA = 2;
constexpr uint8_t TT_FLAG_BETA = 3;
constexpr int16_t TT_EVAL_NONE = 32767;
constexpr uint8_t TT_PV_BIT = 0x04u;
constexpr uint8_t TT_GEN_SHIFT = 3u;
constexpr uint8_t TT_GEN_MASK = 0x1Fu;  // 5-bit generation (0..31)
constexpr size_t TT_CLUSTER_SIZE = 6;

struct alignas(8) TTEntryData {
    Move move16;         // 2B (bytes 0..1)
    int16_t value16;     // 2B (bytes 2..3)
    int16_t eval16;      // 2B (bytes 4..5, TT_EVAL_NONE = 32767)
    uint8_t depth8;      // 1B (byte 6)
    uint8_t gen_bound8;  // 1B (byte 7): bits 0..1 = flag (0..3), bit 2 = is_pv, bits 3..7 = 5-bit gen (0..31)
};
static_assert(sizeof(TTEntryData) == 8 && alignof(TTEntryData) <= 8, "TTEntryData must be 8 bytes");

struct alignas(64) TTCluster {
    uint16_t key16[6];   // 12B (offsets 0..11) — ALL 6 keys matched in ONE SSE2 _mm_cmpeq_epi16!
    uint32_t pad_;       // 4B  (offsets 12..15) — makes data[0..5] 8-byte aligned!
    TTEntryData data[6]; // 48B (offsets 16..63) — EACH entry is an 8B-aligned single atomic movq!
};
static_assert(sizeof(TTCluster) == 64, "TTCluster must be 64 bytes");
static_assert(alignof(TTCluster) == 64, "TTCluster must be 64-byte aligned");
static_assert(offsetof(TTCluster, data) == 16, "TTCluster::data must start at offset 16");

namespace tt_detail {

#if defined(__GNUC__) || defined(__clang__)
using u64_alias_t = uint64_t __attribute__((__may_alias__));
#else
using u64_alias_t = uint64_t;
#endif

template <bool SMP>
inline uint64_t load_u64(const TTEntryData* p) {
    if constexpr (SMP) {
        return __atomic_load_n(reinterpret_cast<const u64_alias_t*>(p), __ATOMIC_RELAXED);
    } else {
        uint64_t v = 0;
        std::memcpy(&v, p, sizeof(v));
        return v;
    }
}

template <bool SMP>
inline void store_u64(TTEntryData* p, uint64_t v) {
    if constexpr (SMP) {
        __atomic_store_n(reinterpret_cast<u64_alias_t*>(p), v, __ATOMIC_RELAXED);
    } else {
        std::memcpy(p, &v, sizeof(v));
    }
}

template <bool SMP>
inline void store_u16(uint16_t* p, uint16_t v) {
    if constexpr (SMP) __atomic_store_n(p, v, __ATOMIC_RELAXED);
    else *p = v;
}

inline uint32_t match_keys(const uint16_t* keys_ptr, uint16_t k16) {
#if defined(__SSE2__)
    const __m128i keys = _mm_load_si128(reinterpret_cast<const __m128i*>(keys_ptr));
    const __m128i target = _mm_set1_epi16(int16_t(k16));
    return uint32_t(_mm_movemask_epi8(_mm_cmpeq_epi16(keys, target))) & 0x0FFFu;
#else
    uint32_t mask = 0;
    for (int i = 0; i < int(TT_CLUSTER_SIZE); ++i) {
        if (keys_ptr[i] == k16) mask |= (3u << (i * 2));
    }
    return mask;
#endif
}

inline uint64_t pack_entry_u64(uint8_t depth, int16_t score, int16_t static_eval,
                               uint8_t flag, uint8_t gen5, Move best_move, bool is_pv) {
    const uint8_t gen_bound = uint8_t((flag & 3u) | (is_pv ? TT_PV_BIT : 0u) |
                                      ((gen5 & TT_GEN_MASK) << TT_GEN_SHIFT));
    return uint64_t(best_move) |
           (uint64_t(uint16_t(score)) << 16) |
           (uint64_t(uint16_t(static_eval)) << 32) |
           (uint64_t(depth) << 48) |
           (uint64_t(gen_bound) << 56);
}

}  // namespace tt_detail

class TranspositionTable {
public:
    explicit TranspositionTable(int size_mb = 512) { resize(size_mb); }
    TranspositionTable(const TranspositionTable&) = delete;
    TranspositionTable& operator=(const TranspositionTable&) = delete;

    void resize(int size_mb);
    void clear();

    size_t size() const { return num_clusters_ * TT_CLUSTER_SIZE; }
    bool is_mt_dirty() const { return mt_dirty_; }
    void mark_mt_dirty() { mt_dirty_ = true; }

    inline void prefetch(uint64_t zobrist_key) const {
        const size_t idx = size_t((zobrist_key >> 32) & mask_);
        __builtin_prefetch(&clusters_[idx], 0, 3);
    }

    template <bool SMP = true>
    inline bool probe(uint64_t zobrist_key, uint8_t& flag, int32_t& depth, int32_t& score,
                      int16_t& static_eval, bool& is_pv, Move& best_move) const {
        PROF_SCOPE(PROF_TT_PROBE);
        const TTCluster& c = clusters_[size_t((zobrist_key >> 32) & mask_)];
        const uint16_t k16 = uint16_t(zobrist_key);
        uint32_t match_mask = tt_detail::match_keys(c.key16, k16);
        if (__builtin_expect(match_mask == 0, 1)) {
            flag = TT_FLAG_NONE;
            depth = 0;
            score = 0;
            static_eval = TT_EVAL_NONE;
            is_pv = false;
            best_move = 0;
            return false;
        }
        do {
            const int idx = __builtin_ctz(match_mask) >> 1;
            match_mask &= ~(3u << (idx * 2));
            const uint64_t raw = tt_detail::load_u64<SMP>(&c.data[idx]);
            const uint8_t gb = uint8_t(raw >> 56);
            const uint8_t e_flag = uint8_t(gb & 3u);
            if (__builtin_expect(e_flag != TT_FLAG_NONE, 1)) {
                best_move = Move(raw & 0xFFFFu);
                score = int32_t(int16_t(uint16_t(raw >> 16)));
                static_eval = int16_t(uint16_t(raw >> 32));
                depth = int32_t(uint8_t(raw >> 48));
                flag = e_flag;
                is_pv = (gb & TT_PV_BIT) != 0;
                return true;
            }
        } while (match_mask);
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
        void operator()(TTCluster* p) const noexcept {
            if (p) ::operator delete(p, std::align_val_t{64});
        }
    };

    std::unique_ptr<TTCluster[], AlignedDeleter> clusters_;
    size_t num_clusters_ = 0;
    uint64_t mask_ = 0;  // num_clusters_ - 1
    bool mt_dirty_ = false;
};
