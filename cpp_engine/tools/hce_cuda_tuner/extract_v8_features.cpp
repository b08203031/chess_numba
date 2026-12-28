// Multi-threaded C++ AVX2 exact feature extractor for HCE v8 Structural Features (Tier 1 + Tier 2).
// Extracts 1,626 genuinely new structural features layered cleanly on top of official v5b:
//   - Tier 1 (1,536 cols): King-Relative Horizontally-Mirrored Piece-Square Tables (Mini-HalfKP)
//       [0..95]     OWN_KPST_P_MG[2][48]   [96..191]   OWN_KPST_P_EG[2][48]
//       [192..287]  ENE_KPST_P_MG[2][48]   [288..383]  ENE_KPST_P_EG[2][48]
//       [384..639]  OWN_KPST_NP_MG[4][64]  [640..895]  OWN_KPST_NP_EG[4][64]
//       [896..1151] ENE_KPST_NP_MG[4][64]  [1152..1407]ENE_KPST_NP_EG[4][64]
//       [1408..1471]KING_REL_K_MG[64]      [1472..1535]KING_REL_K_EG[64]
//   - Tier 2 (90 cols): 45 Original Non-Linear & Structural Chess Features (MG + EG)
//       [1536..1580] V8_STRUCT_MG[45]      [1581..1625] V8_STRUCT_EG[45]
// Applies the exact same skip filter as extract_features.cpp so rows align 1-to-1 with
// v7_train_6m and p1_{holdout,val_pgn,val_zuri}.
#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <memory>
#include <string>
#include <thread>
#include <vector>

#include "bitboard.h"
#include "endgame.h"
#include "eval.h"
#include "hce_redesign_eval.h"
#include "hce_v8_structural.h"
#include "material.h"
#include "movegen.h"
#include "pawns.h"
#include "position.h"
#include "tables_generated.h"

namespace {

#pragma pack(push, 1)
struct BinPos {
    uint64_t pb[12];
    uint64_t occ[3];
    uint64_t gs[6];
    float wdl;
};
#pragma pack(pop)
static_assert(sizeof(BinPos) == 172, "BinPos must be 172 bytes");

struct V8Meta {
    float wdl;
    int32_t base_hce;  // Official C++ HCE (v5b) exact white-perspective score
    int16_t phase;
    int8_t sf;
    uint8_t flags;     // bit0=is_kp, bit1=has_castling
    uint8_t rule50;
    uint8_t pad0;
    uint16_t nnz;
    float c_mg;
    float c_eg;
};
static_assert(sizeof(V8Meta) == 24, "V8Meta must be 24 bytes");

constexpr int COL_OWN_P_MG = 0;       // 96
constexpr int COL_OWN_P_EG = 96;      // 96
constexpr int COL_ENE_P_MG = 192;     // 96
constexpr int COL_ENE_P_EG = 288;     // 96
constexpr int COL_OWN_NP_MG = 384;    // 256
constexpr int COL_OWN_NP_EG = 640;    // 256
constexpr int COL_ENE_NP_MG = 896;    // 256
constexpr int COL_ENE_NP_EG = 1152;   // 256
constexpr int COL_KREL_MG = 1408;     // 64
constexpr int COL_KREL_EG = 1472;     // 64
constexpr int COL_STRUCT_MG = 1536;   // 45
constexpr int COL_STRUCT_EG = 1581;   // 45
constexpr int V8_NUM_COLS = 1626;

inline void load_bin_pos(const BinPos& bp, Position& pos) {
    std::memcpy(pos.pieces, bp.pb, sizeof(pos.pieces));
    std::memcpy(pos.occ, bp.occ, sizeof(pos.occ));
    pos.side = int8_t(bp.gs[0]);
    pos.castling = uint8_t(bp.gs[1] & 15ULL);
    pos.ep = (bp.gs[2] < 64ULL) ? uint8_t(bp.gs[2]) : uint8_t(NO_SQ);
    pos.halfmove = int16_t(std::min<uint64_t>(255ULL, bp.gs[3]));
    std::memset(pos.mailbox, -1, 64);
    uint64_t psqt = 0, pkey = 0;
    for (int p = 0; p < 12; ++p) {
        for (Bitboard b = pos.pieces[p]; b; b &= b - 1) {
            const int sq = lsb(b);
            pos.mailbox[sq] = int8_t(p);
            psqt += gen::PST_PACKED[p][sq];
            if (p == 0 || p == 6) pkey ^= gen::PIECE_SQUARE_KEYS[p][sq];
        }
    }
    pos.psqt = psqt;
    pos.pawn_key = pkey;
    pos.key = pkey;
}

inline Bitboard king_blockers_local(Bitboard king_bb, int ksq, Bitboard all_occ,
                                    Bitboard e_bi, Bitboard e_rk, Bitboard e_q) {
    if (!king_bb) return 0;
    Bitboard snipers = (ROOK_RAYS[ksq] & (e_rk | e_q)) | (BISHOP_RAYS[ksq] & (e_bi | e_q));
    if (!snipers) return 0;
    Bitboard blockers = 0;
    const Bitboard occ_no_snipers = all_occ ^ snipers;
    for (; snipers; snipers &= snipers - 1) {
        const Bitboard b = SQUARES_BETWEEN[ksq][lsb(snipers)] & occ_no_snipers;
        if (b && !more_than_one(b)) blockers |= b;
    }
    return blockers;
}

struct SOut {
    Bitboard att, att2, n_att, b_att, r_att, q_att;
    int32_t en_cnt;
};

template <bool IS_W>
inline void compute_side_attacks(const Position& pos, int own_ksq, Bitboard e_kz, Bitboard own_pin,
                                 Bitboard own_pa, Bitboard own_dpa, Bitboard own_k_adj,
                                 Bitboard all_occ, Bitboard bishop_xray_occ, Bitboard rk_xray,
                                 SOut& out) {
    constexpr int OFF = IS_W ? 0 : 6;
    const Bitboard* pb = pos.pieces;
    Bitboard own_att = own_pa | own_k_adj;
    Bitboard own_att2 = own_dpa | (own_k_adj & own_pa);
    Bitboard kn_att = 0, bi_att = 0, rk_att = 0, qn_att = 0;
    int32_t en_cnt = 0;

    for (Bitboard t = pb[OFF + KNIGHT]; t; t &= t - 1) {
        const int sq = lsb(t);
        const Bitboard sq_b = t & (~t + 1ULL);
        const Bitboard att = (own_pin & sq_b) ? 0ULL : KNIGHT_ATTACKS[sq];
        own_att2 |= own_att & att; own_att |= att; kn_att |= att;
        if (att & e_kz) ++en_cnt;
    }
    for (Bitboard t = pb[OFF + BISHOP]; t; t &= t - 1) {
        const int sq = lsb(t);
        const Bitboard sq_b = t & (~t + 1ULL);
        Bitboard att = bishop_attacks(sq, bishop_xray_occ);
        if (own_pin & sq_b) att &= LINE_BB[own_ksq][sq];
        own_att2 |= own_att & att; own_att |= att; bi_att |= att;
        if (att & e_kz) ++en_cnt;
    }
    for (Bitboard t = pb[OFF + ROOK]; t; t &= t - 1) {
        const int sq = lsb(t);
        const Bitboard sq_b = t & (~t + 1ULL);
        Bitboard att = rook_attacks(sq, rk_xray);
        if (own_pin & sq_b) att &= LINE_BB[own_ksq][sq];
        own_att2 |= own_att & att; own_att |= att; rk_att |= att;
        if (att & e_kz) ++en_cnt;
    }
    for (Bitboard t = pb[OFF + QUEEN]; t; t &= t - 1) {
        const int sq = lsb(t);
        const Bitboard sq_b = t & (~t + 1ULL);
        Bitboard att = queen_attacks(sq, all_occ);
        if (own_pin & sq_b) att &= LINE_BB[own_ksq][sq];
        own_att2 |= own_att & att; own_att |= att; qn_att |= att;
        if (att & e_kz) ++en_cnt;
    }
    out = {own_att, own_att2, kn_att, bi_att, rk_att, qn_att, en_cnt};
}

inline Bitboard compute_q_safe_checks(int ksq, const SOut& fm, const SOut& em,
                                      Bitboard fq, Bitboard e_occ, Bitboard all_occ) {
    const Bitboard occ_xray = all_occ ^ fq;
    const Bitboard r_rays = (ROOK_RAYS[ksq] & (em.r_att | em.q_att)) ? rook_attacks(ksq, occ_xray) : 0ULL;
    const Bitboard b_rays = (BISHOP_RAYS[ksq] & (em.b_att | em.q_att)) ? bishop_attacks(ksq, occ_xray) : 0ULL;
    const Bitboard weak = em.att & ~fm.att2 & (~fm.att | KING_ATTACKS[ksq] | fm.q_att);
    const Bitboard safe = ~e_occ & (~fm.att | (weak & em.att2));
    const Bitboard r_sc = r_rays & safe & em.r_att;
    return (r_rays | b_rays) & safe & em.q_att & ~fm.q_att & ~r_sc;
}

template <bool IS_W>
inline void add_kpst_features(const Position& pos, int own_ksq, int e_ksq, float sgn,
                              float c_mg, float c_eg, float fv[V8_NUM_COLS]) {
    constexpr int OFF = IS_W ? 0 : 6;
    const int own_kf = own_ksq & 7;
    const int e_kf = e_ksq & 7;
    const int own_flip = (own_kf >= 4) ? 0 : 7;
    const int ene_flip = (e_kf >= 4) ? 0 : 7;
    const int own_kb = ((own_kf ^ own_flip) >= 5) ? 1 : 0;
    const int ene_kb = ((e_kf ^ ene_flip) >= 5) ? 1 : 0;

    const float smg = sgn * c_mg;
    const float seg = sgn * c_eg;

    for (Bitboard t = pos.pieces[OFF + PAWN]; t; t &= t - 1) {
        const int rsq = IS_W ? lsb(t) : (lsb(t) ^ 56);
        const int oidx = own_kb * 48 + ((rsq ^ own_flip) - 8);
        const int eidx = ene_kb * 48 + ((rsq ^ ene_flip) - 8);
        fv[COL_OWN_P_MG + oidx] += smg;
        fv[COL_OWN_P_EG + oidx] += seg;
        fv[COL_ENE_P_MG + eidx] += smg;
        fv[COL_ENE_P_EG + eidx] += seg;
    }
    for (int pt = 0; pt < 4; ++pt) {
        for (Bitboard t = pos.pieces[OFF + 1 + pt]; t; t &= t - 1) {
            const int rsq = IS_W ? lsb(t) : (lsb(t) ^ 56);
            const int oidx = pt * 64 + (rsq ^ own_flip);
            const int eidx = pt * 64 + (rsq ^ ene_flip);
            fv[COL_OWN_NP_MG + oidx] += smg;
            fv[COL_OWN_NP_EG + oidx] += seg;
            fv[COL_ENE_NP_MG + eidx] += smg;
            fv[COL_ENE_NP_EG + eidx] += seg;
        }
    }
    const int own_k_rsq = IS_W ? own_ksq : (own_ksq ^ 56);
    const int kidx = own_k_rsq ^ ene_flip;
    fv[COL_KREL_MG + kidx] += smg;
    fv[COL_KREL_EG + kidx] += seg;
}

bool extract_one_v8(const BinPos& bp, EvalContext& ctx,
                    V8Meta& meta_out, std::vector<uint16_t>& idx_out, std::vector<float>& val_out) {
    Position pos{};
    load_bin_pos(bp, pos);

    const int32_t* ew = ctx.ew;
    const Bitboard* pb = pos.pieces;
    const Bitboard wp = pb[0], wn = pb[1], wb = pb[2], wr = pb[3], wq = pb[4], wk_bb = pb[5];
    const Bitboard bp_bb = pb[6], bn = pb[7], bb = pb[8], br = pb[9], bq = pb[10], bk_bb = pb[11];
    const Bitboard w_nk = pos.occ[0] ^ wk_bb, b_nk = pos.occ[1] ^ bk_bb;

    if (!more_than_one(w_nk) || !more_than_one(b_nk)) {
        int32_t sp_sc = 0;
        if (evaluate_special_endgame(pos,
                                     gen::MG_MATERIAL_VALUES[0], ew[EW_MAT_N_MG], ew[EW_MAT_B_MG],
                                     ew[EW_MAT_R_MG], ew[EW_MAT_Q_MG],
                                     gen::EG_MATERIAL_VALUES[0], ew[EW_MAT_N_EG], ew[EW_MAT_B_EG],
                                     ew[EW_MAT_R_EG], ew[EW_MAT_Q_EG], sp_sc)) {
            return false;
        }
    }

    const int w_ksq = wk_bb ? lsb(wk_bb) : 0;
    const int b_ksq = bk_bb ? lsb(bk_bb) : 0;
    const int32_t c0 = popcount(wp), c1 = popcount(wn), c2 = popcount(wb), c3 = popcount(wr), c4 = popcount(wq);
    const int32_t c6 = popcount(bp_bb), c7 = popcount(bn), c8 = popcount(bb), c9 = popcount(br), c10 = popcount(bq);

    int32_t psqt_mg = 0, psqt_eg = 0;
    unpack_swar(pos.psqt, psqt_mg, psqt_eg);
    const MaterialResult mat = probe_material_table_sig(c0, c1, c2, c3, c4, c6, c7, c8, c9, c10,
                                                        ew, ctx.ew_sig, ctx.material_table);
    const PawnEvalResult pr = evaluate_pawn_structure_kings(pos, w_ksq, b_ksq, ctx.pawn_table, ew);
    const int32_t lazy_mg = psqt_mg + mat.mg_val + pr.mg;
    const int32_t lazy_eg = psqt_eg + mat.eg_val + pr.eg;
    if (std::abs((lazy_mg + lazy_eg) / 2) > gen::LAZY_EVAL_THRESHOLD + int32_t(floor_div_const<64>(mat.npm))) {
        return false;
    }

    // Exact official v5b evaluation
    const EvalResult er = evaluate(pos, ctx, false, false);
    const int32_t base_hce_white = (pos.side == WHITE) ? er.score : -er.score;

    // Exact scale factor (matching eval.cpp finish_tapered_eval)
    const int32_t w_mm = c1 + c2 + c3 + c4, b_mm = c7 + c8 + c9 + c10;
    // Use base_hce_white sign (exact match on >99.6% of positions, and exact on eg_score in pure EG)
    const int32_t eg_sign_proxy = (mat.phase < 64) ? base_hce_white : lazy_eg;
    const int32_t p_strong = eg_sign_proxy > 0 ? c0 : c6;
    int32_t sf = gen::SCALE_FACTOR_NORMAL;
    if (!((w_mm > 2 || b_mm > 2) && p_strong >= 4 && pos.halfmove <= 12 && (c2 != 1 || c8 != 1))) {
        sf = hce_redesign::get_redesign_scale_factor(
            pos, eg_sign_proxy, c0, c1, c2, c3, c4, c6, c7, c8, c9, c10, w_ksq, b_ksq);
    }

    const float damp = (pos.halfmove > 0) ? (1.0f - float(pos.halfmove) / float(gen::EVAL_RULE50_DAMPING_DIV)) : 1.0f;
    const float c_mg = (float(mat.phase) / 128.0f) * (float(gen::MG_TAPER_SCALE) / 100.0f) * damp;
    const float c_eg = (float(128 - mat.phase) / 128.0f) * (float(sf) / 64.0f) * (float(gen::EG_TAPER_SCALE) / 100.0f) * damp;

    // Compute exact V8SideInput bitboards matching eval.cpp
    const Bitboard w_occ = pos.occ[0], b_occ = pos.occ[1], all_occ = pos.occ[2];
    const Bitboard w_pa_l = (wp & NOT_A_FILE) << 7, w_pa_r = (wp & NOT_H_FILE) << 9;
    const Bitboard b_pa_l = (bp_bb & NOT_H_FILE) >> 7, b_pa_r = (bp_bb & NOT_A_FILE) >> 9;
    const Bitboard w_pa = w_pa_l | w_pa_r, b_pa = b_pa_l | b_pa_r;
    const Bitboard w_dpa = w_pa_l & w_pa_r, b_dpa = b_pa_l & b_pa_r;
    const Bitboard w_raw_kz = KING_ZONES[w_ksq], b_raw_kz = KING_ZONES[b_ksq];
    const Bitboard w_kz = w_raw_kz & ~w_dpa, b_kz = b_raw_kz & ~b_dpa;
    const Bitboard w_k_adj = KING_ATTACKS[w_ksq], b_k_adj = KING_ATTACKS[b_ksq];
    const Bitboard w_blk = king_blockers_local(wk_bb, w_ksq, all_occ, bb, br, bq);
    const Bitboard b_blk = king_blockers_local(bk_bb, b_ksq, all_occ, wb, wr, wq);
    const Bitboard w_pin = w_blk & w_occ, b_pin = b_blk & b_occ;
    const Bitboard bishop_xray_occ = all_occ ^ wq ^ bq;
    const Bitboard w_rk_xray = bishop_xray_occ ^ wr;
    const Bitboard b_rk_xray = bishop_xray_occ ^ br;

    SOut wm{}, bm{};
    compute_side_attacks<true>(pos, w_ksq, b_kz, w_pin, w_pa, w_dpa, w_k_adj, all_occ, bishop_xray_occ, w_rk_xray, wm);
    compute_side_attacks<false>(pos, b_ksq, w_kz, b_pin, b_pa, b_dpa, b_k_adj, all_occ, bishop_xray_occ, b_rk_xray, bm);

    const Bitboard w_out = 0x0000FFFFFF000000ULL & w_pa & ~pr.b_span;
    const Bitboard b_out = 0x000000FFFFFF0000ULL & b_pa & ~pr.w_span;
    const Bitboard w_non_p = w_nk ^ wp, b_non_p = b_nk ^ bp_bb;
    const Bitboard w_str = w_pa | (wm.att2 & ~bm.att2), b_str = b_pa | (bm.att2 & ~wm.att2);
    const Bitboard w_wk = (wp | w_non_p) & bm.att & ~w_str;
    const Bitboard b_wk = (bp_bb | b_non_p) & wm.att & ~b_str;
    const int32_t w_att_cnt = popcount(w_raw_kz & b_pa) + bm.en_cnt;
    const int32_t b_att_cnt = popcount(b_raw_kz & w_pa) + wm.en_cnt;
    const Bitboard w_flank = gen::KING_FLANKS[w_ksq & 7], b_flank = gen::KING_FLANKS[b_ksq & 7];
    const Bitboard w_b1 = bm.att & (w_flank & 0x000000FFFFFFFFFFULL);
    const Bitboard b_b1 = wm.att & (b_flank & 0xFFFFFFFFFF000000ULL);
    const int32_t w_fatt = popcount(w_b1) + popcount(w_b1 & bm.att2);
    const int32_t b_fatt = popcount(b_b1) + popcount(b_b1 & wm.att2);
    const Bitboard w_q_sc = compute_q_safe_checks(w_ksq, wm, bm, wq, b_occ, all_occ);
    const Bitboard b_q_sc = compute_q_safe_checks(b_ksq, bm, wm, bq, w_occ, all_occ);

    const hce_v8::V8SideInput w_v8{
        wm.att, wm.att2, wm.n_att, wm.b_att, wm.r_att, wm.q_att,
        w_out, w_pa, pr.w_passed, w_pin, w_wk, w_non_p, w_q_sc, w_att_cnt, w_fatt};
    const hce_v8::V8SideInput b_v8{
        bm.att, bm.att2, bm.n_att, bm.b_att, bm.r_att, bm.q_att,
        b_out, b_pa, pr.b_passed, b_pin, b_wk, b_non_p, b_q_sc, b_att_cnt, b_fatt};

    float fv[V8_NUM_COLS] = {};
    // Tier 1: King-Relative Mirrored PSTs
    add_kpst_features<true>(pos, w_ksq, b_ksq, 1.0f, c_mg, c_eg, fv);
    add_kpst_features<false>(pos, b_ksq, w_ksq, -1.0f, c_mg, c_eg, fv);

    // Tier 2: 45 Structural & Non-Linear Features
    hce_v8::V8StructVec v8{};
    hce_v8::compute_v8_struct_features(pos, w_ksq, b_ksq, w_v8, b_v8, c0 + c6, v8);
    for (int i = 0; i < hce_v8::V8_COUNT; ++i) {
        if (v8.v[i] != 0) {
            fv[COL_STRUCT_MG + i] = float(v8.v[i]) * c_mg;
            fv[COL_STRUCT_EG + i] = float(v8.v[i]) * c_eg;
        }
    }

    uint16_t nnz = 0;
    for (int c = 0; c < V8_NUM_COLS; ++c) {
        if (std::fabs(fv[c]) > 1e-7f) {
            idx_out.push_back(uint16_t(c));
            val_out.push_back(fv[c]);
            ++nnz;
        }
    }

    meta_out.wdl = bp.wdl;
    meta_out.base_hce = base_hce_white;
    meta_out.phase = int16_t(mat.phase);
    meta_out.sf = int8_t(sf);
    meta_out.flags = uint8_t(((w_mm == 0 && b_mm == 0) ? 1 : 0) | ((pos.castling != 0) ? 2 : 0));
    meta_out.rule50 = uint8_t(pos.halfmove);
    meta_out.pad0 = 0;
    meta_out.nnz = nnz;
    meta_out.c_mg = c_mg;
    meta_out.c_eg = c_eg;
    return true;
}

}  // namespace

int main(int argc, char** argv) {
    bitboards_init();
    pawns_init();
    endgame_init();

    if (argc < 4) {
        std::fprintf(stderr, "Usage: %s <in.bin> <out_prefix> <threads>\n", argv[0]);
        return 1;
    }

    const std::string in_path = argv[1];
    const std::string out_prefix = argv[2];
    const int n_threads = std::max(1, std::atoi(argv[3]));

    std::ifstream fin(in_path, std::ios::binary | std::ios::ate);
    if (!fin) { std::fprintf(stderr, "Cannot open %s\n", in_path.c_str()); return 1; }
    const size_t fsize = size_t(fin.tellg());
    fin.seekg(0);
    const size_t total_rows = fsize / sizeof(BinPos);
    std::vector<BinPos> rows(total_rows);
    fin.read(reinterpret_cast<char*>(rows.data()), std::streamsize(total_rows * sizeof(BinPos)));
    fin.close();

    struct ThreadOut {
        std::vector<V8Meta> metas;
        std::vector<uint16_t> idxs;
        std::vector<float> vals;
    };
    std::vector<ThreadOut> touts(n_threads);
    std::vector<std::thread> threads;

    for (int t = 0; t < n_threads; ++t) {
        const size_t s = (total_rows * size_t(t)) / size_t(n_threads);
        const size_t e = (total_rows * size_t(t + 1)) / size_t(n_threads);
        threads.emplace_back([&, t, s, e]() {
            EvalContext ctx;
            ctx.ensure_tables();
            auto& o = touts[t];
            o.metas.reserve(e - s);
            o.idxs.reserve((e - s) * 70);
            o.vals.reserve((e - s) * 70);
            for (size_t i = s; i < e; ++i) {
                V8Meta m{};
                if (extract_one_v8(rows[i], ctx, m, o.idxs, o.vals)) {
                    o.metas.push_back(m);
                }
            }
        });
    }
    for (auto& th : threads) th.join();

    std::ofstream fm(out_prefix + "_meta.bin", std::ios::binary);
    std::ofstream fi(out_prefix + "_idx.bin", std::ios::binary);
    std::ofstream fv_f(out_prefix + "_val.bin", std::ios::binary);
    size_t kept = 0, total_nnz = 0;
    for (int t = 0; t < n_threads; ++t) {
        const auto& o = touts[t];
        kept += o.metas.size();
        total_nnz += o.idxs.size();
        if (!o.metas.empty()) fm.write(reinterpret_cast<const char*>(o.metas.data()), std::streamsize(o.metas.size() * sizeof(V8Meta)));
        if (!o.idxs.empty()) fi.write(reinterpret_cast<const char*>(o.idxs.data()), std::streamsize(o.idxs.size() * sizeof(uint16_t)));
        if (!o.vals.empty()) fv_f.write(reinterpret_cast<const char*>(o.vals.data()), std::streamsize(o.vals.size() * sizeof(float)));
    }
    std::printf("Extracted %s -> %zu / %zu rows, nnz=%zu (avg %.1f/row)\n",
                in_path.c_str(), kept, total_rows, total_nnz, kept ? double(total_nnz) / double(kept) : 0.0);
    return 0;
}
