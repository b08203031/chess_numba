#include "tt.h"

#include <algorithm>
#include <cstdlib>
#include <cstring>

#include "tables_generated.h"

void TranspositionTable::resize(int size_mb) {
    if (size_mb < 1) size_mb = 1;
    const size_t max_clusters = (size_t(size_mb) * 1024ULL * 1024ULL) / sizeof(TTCluster);
    size_t num_clusters = 1;
    while ((num_clusters << 1) <= max_clusters) num_clusters <<= 1;
    if (num_clusters < 1) num_clusters = 1;

    void* mem = ::operator new(num_clusters * sizeof(TTCluster), std::align_val_t{64});
    TTCluster* raw = static_cast<TTCluster*>(mem);
    std::memset(raw, 0, num_clusters * sizeof(TTCluster));
    clusters_.reset(raw);
    num_clusters_ = num_clusters;
    mask_ = uint64_t(num_clusters - 1);
    mt_dirty_ = false;
}

void TranspositionTable::clear() {
    if (clusters_ && num_clusters_ > 0) {
        std::memset(clusters_.get(), 0, num_clusters_ * sizeof(TTCluster));
    }
    mt_dirty_ = false;
}

void TranspositionTable::probe_best_move(uint64_t zobrist_key, uint8_t& flag, Move& best_move) const {
    int32_t d = 0, s = 0;
    int16_t se = TT_EVAL_NONE;
    bool pv = false;
    if (!probe<true>(zobrist_key, flag, d, s, se, pv, best_move)) {
        flag = TT_FLAG_NONE;
        best_move = 0;
    }
}

template <bool SMP>
void TranspositionTable::store(uint64_t zobrist_key, int depth, int score, int16_t static_eval,
                               int flag, Move best_move, uint8_t current_generation, bool is_pv) {
    PROF_SCOPE(PROF_TT_STORE);
    TTCluster& c = clusters_[size_t((zobrist_key >> 32) & mask_)];
    const uint16_t k16 = uint16_t(zobrist_key);
    const uint8_t cur_gen5 = uint8_t(current_generation & TT_GEN_MASK);
    const int d_clamped = depth < 0 ? 0 : (depth > 255 ? 255 : depth);

    uint32_t match_mask = tt_detail::match_keys(c.key16, k16);
    while (match_mask) {
        const int idx = __builtin_ctz(match_mask) >> 1;
        match_mask &= ~(3u << (idx * 2));
        const uint64_t raw = tt_detail::load_u64<SMP>(&c.data[idx]);
        const uint8_t gb = uint8_t(raw >> 56);
        const uint8_t e_flag = uint8_t(gb & 3u);
        if (e_flag == TT_FLAG_NONE) continue;

        const uint8_t e_depth = uint8_t(raw >> 48);
        const uint8_t e_gen5 = uint8_t(gb >> TT_GEN_SHIFT);
        const int16_t e_score = int16_t(uint16_t(raw >> 16));
        const int16_t e_se = int16_t(uint16_t(raw >> 32));
        const Move e_bm = Move(raw & 0xFFFFu);
        const bool e_pv = (gb & TT_PV_BIT) != 0;

        const Move final_bm = (best_move == 0) ? e_bm : best_move;
        const bool replace = (flag == TT_FLAG_EXACT && (d_clamped > 0 || e_depth == 0)) ||
                             e_gen5 != cur_gen5 ||
                             (d_clamped + (is_pv ? 2 : 0) > int(e_depth) + (e_pv ? 2 : 0) - 4);
        if (replace) {
            const int16_t se_i16 = (static_eval != TT_EVAL_NONE) ? static_eval : e_se;
            const uint64_t nraw = tt_detail::pack_entry_u64(
                uint8_t(d_clamped), int16_t(score), se_i16, uint8_t(flag), cur_gen5, final_bm, is_pv);
            tt_detail::store_u64<SMP>(&c.data[idx], nraw);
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
                (e_bm == 0 || (d_clamped > 0 && e_flag == TT_FLAG_ALPHA)) && new_bm != best_move) {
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
                const uint64_t nraw = tt_detail::pack_entry_u64(
                    new_depth, e_score, new_se, e_flag, e_gen5, new_bm, e_pv);
                tt_detail::store_u64<SMP>(&c.data[idx], nraw);
            }
        }
        return;
    }

    size_t dst = 0;
    int min_val = 999999;
    for (size_t i = 0; i < TT_CLUSTER_SIZE; ++i) {
        const uint64_t raw = tt_detail::load_u64<SMP>(&c.data[i]);
        const uint8_t gb = uint8_t(raw >> 56);
        if ((gb & 3u) == TT_FLAG_NONE) {
            dst = i;
            break;
        }
        const int e_depth_i = int(uint8_t(raw >> 48));
        const int e_gen_i = int(gb >> TT_GEN_SHIFT);
        const bool e_pv_b = (gb & TT_PV_BIT) != 0;
        const int age = std::min(15, (int(cur_gen5) - e_gen_i) & int(TT_GEN_MASK));
        const int rv = e_depth_i + (e_pv_b ? 2 : 0) - age * 8;
        if (rv < min_val) {
            min_val = rv;
            dst = i;
        }
    }

    const uint64_t nraw = tt_detail::pack_entry_u64(
        uint8_t(d_clamped), int16_t(score), static_eval, uint8_t(flag), cur_gen5, best_move, is_pv);
    tt_detail::store_u64<SMP>(&c.data[dst], nraw);
    tt_detail::store_u16<SMP>(&c.key16[dst], k16);
}

template <bool SMP>
void TranspositionTable::penalize(uint64_t zobrist_key, int penalty) {
    TTCluster& c = clusters_[size_t((zobrist_key >> 32) & mask_)];
    const uint16_t k16 = uint16_t(zobrist_key);
    uint32_t match_mask = tt_detail::match_keys(c.key16, k16);
    while (match_mask) {
        const int idx = __builtin_ctz(match_mask) >> 1;
        match_mask &= ~(3u << (idx * 2));
        const uint64_t raw = tt_detail::load_u64<SMP>(&c.data[idx]);
        const uint8_t gb = uint8_t(raw >> 56);
        const uint8_t e_flag = uint8_t(gb & 3u);
        if (e_flag == TT_FLAG_NONE) continue;
        const uint8_t e_depth = uint8_t(raw >> 48);
        const uint8_t new_depth = uint8_t(std::max(0, int(e_depth) - penalty));
        if (new_depth != e_depth) {
            const uint64_t nraw = (raw & ~(uint64_t(0xFFu) << 48)) | (uint64_t(new_depth) << 48);
            tt_detail::store_u64<SMP>(&c.data[idx], nraw);
        }
        break;
    }
}

int TranspositionTable::hashfull(uint8_t current_generation) const {
    const size_t scan_clusters = std::min(size_t(1000), num_clusters_);
    if (scan_clusters == 0) return 0;
    const uint8_t cur_gen5 = uint8_t(current_generation & TT_GEN_MASK);
    size_t cnt = 0;
    for (size_t i = 0; i < scan_clusters; ++i) {
        const TTCluster& c = clusters_[i];
        for (size_t j = 0; j < TT_CLUSTER_SIZE; ++j) {
            const uint64_t raw = tt_detail::load_u64<true>(&c.data[j]);
            const uint8_t gb = uint8_t(raw >> 56);
            if ((gb & 3u) != TT_FLAG_NONE && (gb >> TT_GEN_SHIFT) == cur_gen5) ++cnt;
        }
    }
    return int((cnt * 1000) / (scan_clusters * TT_CLUSTER_SIZE));
}

template void TranspositionTable::store<false>(uint64_t, int, int, int16_t, int, Move, uint8_t, bool);
template void TranspositionTable::store<true>(uint64_t, int, int, int16_t, int, Move, uint8_t, bool);
template void TranspositionTable::penalize<false>(uint64_t, int);
template void TranspositionTable::penalize<true>(uint64_t, int);
