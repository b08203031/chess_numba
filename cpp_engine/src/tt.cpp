#include "tt.h"

#include <algorithm>
#include <cstdlib>

#include "profiler.h"
#include "tables_generated.h"

namespace {

inline uint16_t compute_checksum(uint32_t key32, int16_t score, int16_t static_eval,
                                 uint8_t depth, uint8_t flag, Move best_move, bool is_pv) {
    const uint16_t k_fold = uint16_t(key32 & 0xFFFFu) ^ uint16_t(key32 >> 16);
    const uint16_t df_u16 = uint16_t(depth) | (uint16_t(flag) << 8);
    const uint16_t pv_u16 = is_pv ? 1u : 0u;
    return uint16_t(k_fold ^ uint16_t(score) ^ uint16_t(static_eval) ^ df_u16 ^ best_move ^ pv_u16 ^ 0x9E37u);
}

inline void pack_tt(uint32_t key32, uint8_t depth, int16_t score, int16_t static_eval,
                    uint8_t flag, uint8_t gen, Move best_move, bool is_pv,
                    uint64_t& lo_out, uint64_t& hi_out) {
    const uint16_t chk = compute_checksum(key32, score, static_eval, depth, flag, best_move, is_pv);
    lo_out = uint64_t(key32) |
             (uint64_t(uint16_t(score)) << 32) |
             (uint64_t(uint16_t(static_eval)) << 48);
    hi_out = uint64_t(depth) |
             (uint64_t(flag) << 8) |
             (uint64_t(gen) << 16) |
             (uint64_t(is_pv ? 1u : 0u) << 24) |
             (uint64_t(best_move) << 32) |
             (uint64_t(chk) << 48);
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

inline void write_entry(TTEntry& e, uint64_t lo, uint64_t hi) {
    e.lo.store(lo, std::memory_order_relaxed);
    e.hi.store(hi, std::memory_order_relaxed);
}

}  // namespace

void TranspositionTable::resize(int size_mb) {
    if (size_mb < 1) size_mb = 1;
    const size_t max_entries = (size_t(size_mb) * 1024ULL * 1024ULL) / sizeof(TTEntry);
    size_t num_entries = 1;
    while ((num_entries << 1) <= max_entries) num_entries <<= 1;
    if (num_entries < 4) num_entries = 4;

    void* mem = ::operator new(num_entries * sizeof(TTEntry), std::align_val_t{64});
    TTEntry* raw = static_cast<TTEntry*>(mem);
    for (size_t i = 0; i < num_entries; ++i) new (&raw[i]) TTEntry();
    entries_.reset(raw);
    num_entries_ = num_entries;
    mask_ = uint64_t((num_entries >> 2) - 1);
    clear();
}

void TranspositionTable::clear() {
    const uint64_t empty_lo = uint64_t(uint16_t(TT_EVAL_NONE)) << 48;
    for (size_t i = 0; i < num_entries_; ++i) {
        entries_[i].lo.store(empty_lo, std::memory_order_relaxed);
        entries_[i].hi.store(0ULL, std::memory_order_relaxed);
    }
}

bool TranspositionTable::probe(uint64_t zobrist_key, uint8_t& flag, int32_t& depth, int32_t& score,
                               int16_t& static_eval, bool& is_pv, Move& best_move) const {
    PROF_SCOPE(PROF_TT_PROBE);
    if (num_entries_ >= 4) {
        const size_t base = size_t(((zobrist_key >> 32) & mask_) << 2);
        const uint32_t key32 = uint32_t(zobrist_key);
        for (size_t i = 0; i < 4; ++i) {
            const uint64_t lo = entries_[base + i].lo.load(std::memory_order_relaxed);
            if (__builtin_expect(uint32_t(lo) == key32, 0)) {
                const uint64_t hi = entries_[base + i].hi.load(std::memory_order_relaxed);
                if (uint8_t((hi >> 8) & 0xFFu) == TT_FLAG_NONE) continue;
                uint8_t e_flag = 0, e_depth = 0, e_gen = 0;
                int16_t e_score = 0, e_se = TT_EVAL_NONE;
                Move e_bm = 0;
                bool e_pv = false;
                if (!verify_tt(lo, hi, key32, e_flag, e_depth, e_score, e_se, e_gen, e_bm, e_pv)) break;
                flag = e_flag;
                depth = int32_t(e_depth);
                score = int32_t(e_score);
                static_eval = e_se;
                is_pv = e_pv;
                best_move = e_bm;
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

void TranspositionTable::probe_best_move(uint64_t zobrist_key, uint8_t& flag, Move& best_move) const {
    int32_t d = 0, s = 0;
    int16_t se = TT_EVAL_NONE;
    bool pv = false;
    if (!probe(zobrist_key, flag, d, s, se, pv, best_move)) {
        flag = TT_FLAG_NONE;
        best_move = 0;
    }
}

void TranspositionTable::store(uint64_t zobrist_key, int depth, int score, int16_t static_eval,
                               int flag, Move best_move, uint8_t current_generation, bool is_pv) {
    PROF_SCOPE(PROF_TT_STORE);
    if (num_entries_ < 4) return;
    const size_t base = size_t(((zobrist_key >> 32) & mask_) << 2);
    const uint32_t key32 = uint32_t(zobrist_key);

    ptrdiff_t empty_idx = -1;
    size_t replace_idx = base;
    int min_val = 999999;

    for (size_t i = 0; i < 4; ++i) {
        const size_t idx = base + i;
        const uint64_t lo = entries_[idx].lo.load(std::memory_order_relaxed);
        const uint64_t hi = entries_[idx].hi.load(std::memory_order_relaxed);
        const uint8_t e_flag_raw = uint8_t((hi >> 8) & 0xFFu);
        if (e_flag_raw == TT_FLAG_NONE) {
            if (empty_idx < 0) empty_idx = ptrdiff_t(idx);
            continue;
        }
        if (uint32_t(lo) == key32) {
            uint8_t e_flag = 0, e_depth = 0, e_gen = 0;
            int16_t e_score = 0, e_se = TT_EVAL_NONE;
            Move e_bm = 0;
            bool e_pv = false;
            const bool e_valid = verify_tt(lo, hi, key32, e_flag, e_depth, e_score, e_se, e_gen, e_bm, e_pv);
            Move final_bm = best_move;
            bool replace = true;
            if (e_valid) {
                final_bm = best_move == 0 ? e_bm : best_move;
                replace = (flag == TT_FLAG_EXACT && (depth > 0 || e_depth == 0)) ||
                          e_gen != current_generation ||
                          (depth + (is_pv ? 2 : 0) > int(e_depth) + (e_pv ? 2 : 0) - 4);
            }
            if (replace) {
                const int16_t se_i16 = static_eval != TT_EVAL_NONE ? static_eval : (e_valid ? e_se : TT_EVAL_NONE);
                uint64_t nlo = 0, nhi = 0;
                pack_tt(key32, uint8_t(depth), int16_t(score), se_i16, uint8_t(flag),
                        current_generation, final_bm, is_pv, nlo, nhi);
                write_entry(entries_[idx], nlo, nhi);
            } else {
                int16_t new_se = e_se;
                uint8_t new_depth = e_depth;
                Move new_bm = e_bm;
                bool updated = false;
                if (static_eval != TT_EVAL_NONE && e_se == TT_EVAL_NONE) {
                    new_se = static_eval;
                    updated = true;
                }
                if (best_move != 0 && flag != TT_FLAG_ALPHA &&
                    (e_bm == 0 || (depth > 0 && e_flag == TT_FLAG_ALPHA)) && new_bm != best_move) {
                    new_bm = best_move;
                    updated = true;
                }
                if (e_depth >= 8 && e_flag != TT_FLAG_EXACT && std::abs(int32_t(e_score)) >= gen::MATE_IN_MAX_PLY) {
                    const uint8_t aged_depth = uint8_t(e_depth - 1);
                    if (aged_depth != new_depth) {
                        new_depth = aged_depth;
                        updated = true;
                    }
                }
                if (updated) {
                    uint64_t nlo = 0, nhi = 0;
                    pack_tt(key32, new_depth, e_score, new_se, e_flag, e_gen, new_bm, e_pv, nlo, nhi);
                    write_entry(entries_[idx], nlo, nhi);
                }
            }
            return;
        }
        if (empty_idx < 0) {
            const int e_depth_i = int(hi & 0xFFu);
            const int e_gen_i = int((hi >> 16) & 0xFFu);
            const bool e_pv_b = ((hi >> 24) & 0xFFu) != 0;
            const int age = std::min(15, (int(current_generation) - e_gen_i + 256) & 255);
            const int rv = e_depth_i + (e_pv_b ? 2 : 0) - age * 8;
            if (rv < min_val) {
                min_val = rv;
                replace_idx = idx;
            }
        }
    }

    const size_t dst = empty_idx >= 0 ? size_t(empty_idx) : replace_idx;
    uint64_t nlo = 0, nhi = 0;
    pack_tt(key32, uint8_t(depth), int16_t(score), static_eval, uint8_t(flag),
            current_generation, best_move, is_pv, nlo, nhi);
    write_entry(entries_[dst], nlo, nhi);
}

void TranspositionTable::penalize(uint64_t zobrist_key, int penalty) {
    if (num_entries_ < 4) return;
    const size_t base = size_t(((zobrist_key >> 32) & mask_) << 2);
    const uint32_t key32 = uint32_t(zobrist_key);
    for (size_t i = 0; i < 4; ++i) {
        const size_t idx = base + i;
        const uint64_t lo = entries_[idx].lo.load(std::memory_order_relaxed);
        if (uint32_t(lo) == key32) {
            const uint64_t hi = entries_[idx].hi.load(std::memory_order_relaxed);
            if (uint8_t((hi >> 8) & 0xFFu) == TT_FLAG_NONE) continue;
            uint8_t e_flag = 0, e_depth = 0, e_gen = 0;
            int16_t e_score = 0, e_se = TT_EVAL_NONE;
            Move e_bm = 0;
            bool e_pv = false;
            if (verify_tt(lo, hi, key32, e_flag, e_depth, e_score, e_se, e_gen, e_bm, e_pv)) {
                const uint8_t new_depth = uint8_t(std::max(0, int(e_depth) - penalty));
                if (new_depth != e_depth) {
                    uint64_t nlo = 0, nhi = 0;
                    pack_tt(key32, new_depth, e_score, e_se, e_flag, e_gen, e_bm, e_pv, nlo, nhi);
                    write_entry(entries_[idx], nlo, nhi);
                }
            }
            break;
        }
    }
}

int TranspositionTable::hashfull(uint8_t current_generation) const {
    const size_t scan_buckets = std::min(size_t(1000), num_entries_ >> 2);
    if (scan_buckets == 0) return 0;
    size_t cnt = 0;
    for (size_t i = 0; i < scan_buckets; ++i) {
        const size_t base = i << 2;
        for (size_t j = 0; j < 4; ++j) {
            const uint64_t hi = entries_[base + j].hi.load(std::memory_order_relaxed);
            const uint8_t flag = uint8_t((hi >> 8) & 0xFFu);
            const uint8_t gen_u = uint8_t((hi >> 16) & 0xFFu);
            if (flag != TT_FLAG_NONE && gen_u == current_generation) ++cnt;
        }
    }
    return int((cnt * 1000) / (scan_buckets << 2));
}
