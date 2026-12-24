#include "material.h"

#include <algorithm>

#include "eval_weights.h"
#include "tables_generated.h"
#include "types.h"

namespace {

inline int32_t imbalance_side(const int32_t ours[6], const int32_t theirs[6]) {
    int32_t bonus = 0;
    for (int pt1 = 0; pt1 < 6; ++pt1) {
        if (ours[pt1] == 0) continue;
        int32_t v = 0;
        for (int pt2 = 0; pt2 <= pt1; ++pt2) {
            v += gen::IMBALANCE_QUADRATIC_OURS[pt1][pt2] * ours[pt2];
            v += gen::IMBALANCE_QUADRATIC_THEIRS[pt1][pt2] * theirs[pt2];
        }
        bonus += ours[pt1] * v;
    }
    return bonus;
}

inline uint64_t pack_pair_u64(const int32_t* ew, int idx64) {
    const uint64_t lo = uint32_t(ew[2 * idx64]);
    const uint64_t hi = uint32_t(ew[2 * idx64 + 1]);
    return lo | (hi << 32);
}

MaterialResult fill_material_table(int32_t c0, int32_t c1, int32_t c2, int32_t c3, int32_t c4,
                                   int32_t c6, int32_t c7, int32_t c8, int32_t c9, int32_t c10,
                                   const int32_t* ew, MaterialTable& mt,
                                   uint64_t mat_key, uint64_t ew_sig, size_t idx) {
    const int32_t m1_mg = ew[EW_MAT_N_MG], m1_eg = ew[EW_MAT_N_EG];
    const int32_t m2_mg = ew[EW_MAT_B_MG], m2_eg = ew[EW_MAT_B_EG];
    const int32_t m3_mg = ew[EW_MAT_R_MG], m3_eg = ew[EW_MAT_R_EG];
    const int32_t m4_mg = ew[EW_MAT_Q_MG], m4_eg = ew[EW_MAT_Q_EG];

    const int32_t mat_mg = (c0 - c6) * gen::MG_MATERIAL_VALUES[0] +
                           (c1 - c7) * m1_mg + (c2 - c8) * m2_mg +
                           (c3 - c9) * m3_mg + (c4 - c10) * m4_mg;
    const int32_t mat_eg = (c0 - c6) * gen::EG_MATERIAL_VALUES[0] +
                           (c1 - c7) * m1_eg + (c2 - c8) * m2_eg +
                           (c3 - c9) * m3_eg + (c4 - c10) * m4_eg;
    const int32_t w_npm = c1 * m1_mg + c2 * m2_mg + c3 * m3_mg + c4 * m4_mg;
    const int32_t b_npm = c7 * m1_mg + c8 * m2_mg + c9 * m3_mg + c10 * m4_mg;
    const int32_t npm = w_npm + b_npm;

    const int32_t mid_lim = 2 * (2 * m1_mg + 2 * m2_mg + 2 * m3_mg + m4_mg);
    const int32_t end_lim = int32_t(floor_div(
        int64_t(mid_lim) * gen::PHASE_ENDGAME_RATIO_NUM + gen::PHASE_ENDGAME_RATIO_DEN / 2,
        gen::PHASE_ENDGAME_RATIO_DEN));
    const int32_t npm_clamped = std::min(mid_lim, std::max(end_lim, npm));
    const int32_t phase_den = mid_lim - end_lim;
    const int32_t phase = phase_den <= 0
                              ? gen::PHASE_MIDGAME
                              : int32_t(floor_div(int64_t(npm_clamped - end_lim) * gen::PHASE_MIDGAME, phase_den));

    int32_t mg_imb = 0, eg_imb = 0;
    compute_imbalance(c0, c1, c2, c3, c4, c6, c7, c8, c9, c10, ew, mg_imb, eg_imb);

    MaterialEntry& e = mt.entries[idx];
    e.key = mat_key;
    e.ew_sig = ew_sig;
    e.mg_val = mat_mg + mg_imb;
    e.eg_val = mat_eg + eg_imb;
    e.npm = npm;
    e.phase = phase;
    return {e.mg_val, e.eg_val, npm, phase};
}

}  // namespace

void compute_imbalance(int32_t c0, int32_t c1, int32_t c2, int32_t c3, int32_t c4,
                       int32_t c6, int32_t c7, int32_t c8, int32_t c9, int32_t c10,
                       const int32_t* ew, int32_t& mg_out, int32_t& eg_out) {
    if (c0 == c6 && c1 == c7 && c2 == c8 && c3 == c9 && c4 == c10) {
        mg_out = eg_out = 0;
        return;
    }
    const int32_t scale_mg = ew[EW_IMBALANCE_SCALE_MG];
    const int32_t scale_eg = ew[EW_IMBALANCE_SCALE_EG];
    const int32_t imb_div = std::max(1, ew[EW_IMBALANCE_DIVISOR]);
    const int32_t w[6] = {c2 > 1 ? 1 : 0, c0, c1, c2, c3, c4};
    const int32_t b[6] = {c8 > 1 ? 1 : 0, c6, c7, c8, c9, c10};
    const int32_t raw = (imbalance_side(w, b) - imbalance_side(b, w)) / imb_div;
    mg_out = int32_t((int64_t(raw) * scale_mg) / 100);
    eg_out = int32_t((int64_t(raw) * scale_eg) / 100);
}

uint64_t compute_ew_sig(const int32_t* ew) {
    uint64_t ew_sig =
        (pack_pair_u64(ew, 18) * 0x9E3779B97F4A7C15ULL + pack_pair_u64(ew, 19) * 0xBF58476D1CE4E5B9ULL) ^
        (pack_pair_u64(ew, 20) * 0x94D049BB133111EBULL + pack_pair_u64(ew, 21) * 0xD6E8FEB86659FD93ULL) ^
        (pack_pair_u64(ew, 22) * 0xA0761D6478BD642FULL + uint64_t(uint32_t(ew[EW_IMBALANCE_DIVISOR])) * 0xE7037ED1A0B428DBULL);
    ew_sig ^= ew_sig >> 29;
    return ew_sig;
}

MaterialResult probe_material_table_sig(int32_t c0, int32_t c1, int32_t c2, int32_t c3, int32_t c4,
                                        int32_t c6, int32_t c7, int32_t c8, int32_t c9, int32_t c10,
                                        const int32_t* ew, uint64_t ew_sig, MaterialTable& mt) {
    const uint64_t mat_key = (uint64_t(c0) & 0x3FULL) |
                             ((uint64_t(c1) & 0x3FULL) << 6) |
                             ((uint64_t(c2) & 0x3FULL) << 12) |
                             ((uint64_t(c3) & 0x3FULL) << 18) |
                             ((uint64_t(c4) & 0x3FULL) << 24) |
                             ((uint64_t(c6) & 0x3FULL) << 30) |
                             ((uint64_t(c7) & 0x3FULL) << 36) |
                             ((uint64_t(c8) & 0x3FULL) << 42) |
                             ((uint64_t(c9) & 0x3FULL) << 48) |
                             ((uint64_t(c10) & 0x3FULL) << 54);

    const size_t idx = size_t(((mat_key * 0x9E3779B97F4A7C15ULL) >> 51) & MATERIAL_TABLE_MASK);
    const MaterialEntry& e = mt.entries[idx];
    // EvalContext::refresh_from_ew() always clears material_table, so key alone identifies valid ew weights.
    if (__builtin_expect(e.key == mat_key, 1))
        return {e.mg_val, e.eg_val, e.npm, e.phase};
    return fill_material_table(c0, c1, c2, c3, c4, c6, c7, c8, c9, c10, ew, mt, mat_key, ew_sig, idx);
}

MaterialResult probe_material_table(int32_t c0, int32_t c1, int32_t c2, int32_t c3, int32_t c4,
                                    int32_t c6, int32_t c7, int32_t c8, int32_t c9, int32_t c10,
                                    const int32_t* ew, MaterialTable& mt) {
    const uint64_t ew_sig = compute_ew_sig(ew);
    const uint64_t mat_key = (uint64_t(c0) & 0x3FULL) |
                             ((uint64_t(c1) & 0x3FULL) << 6) |
                             ((uint64_t(c2) & 0x3FULL) << 12) |
                             ((uint64_t(c3) & 0x3FULL) << 18) |
                             ((uint64_t(c4) & 0x3FULL) << 24) |
                             ((uint64_t(c6) & 0x3FULL) << 30) |
                             ((uint64_t(c7) & 0x3FULL) << 36) |
                             ((uint64_t(c8) & 0x3FULL) << 42) |
                             ((uint64_t(c9) & 0x3FULL) << 48) |
                             ((uint64_t(c10) & 0x3FULL) << 54);
    const size_t idx = size_t(((mat_key * 0x9E3779B97F4A7C15ULL) >> 51) & MATERIAL_TABLE_MASK);
    const MaterialEntry& e = mt.entries[idx];
    if (__builtin_expect(e.key == mat_key && e.ew_sig == ew_sig, 1))
        return {e.mg_val, e.eg_val, e.npm, e.phase};
    return fill_material_table(c0, c1, c2, c3, c4, c6, c7, c8, c9, c10, ew, mt, mat_key, ew_sig, idx);
}
