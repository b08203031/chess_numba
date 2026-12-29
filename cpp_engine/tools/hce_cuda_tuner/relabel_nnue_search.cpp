// Multi-threaded C++ NNUE Shallow-Search Relabeler for HCE v11 Distillation.
// Reads streaming 172-byte BinPos chunks, evaluates each quiet position with a
// fixed-node NNUE search (e.g. net.nnue @ 1500-2500 nodes, ~D6-D7), and writes
// compact 184-byte BinPosLabeled records (exact BinPos + nnue_search_white +
// nnue_static_white + depth + label_flags).
//
// Usage:
//   relabel_nnue_search <in.bin> <out.bin> <nnue.nnue> <nodes> <threads> [max_rows]
#include <algorithm>
#include <atomic>
#include <chrono>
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
#include "movegen.h"
#include "nnue.h"
#include "pawns.h"
#include "position.h"
#include "search.h"
#include "tables_generated.h"

namespace {

#pragma pack(push, 1)
struct BinPos {
    uint64_t pb[12];
    uint64_t occ[3];
    uint64_t gs[6];
    float wdl;
};
struct BinPosLabeled {
    uint64_t pb[12];
    uint64_t occ[3];
    uint64_t gs[6];
    float wdl;
    int32_t nnue_srch_w;   // white-perspective NNUE shallow-search score (cp)
    int32_t nnue_stat_w;   // white-perspective NNUE static eval (cp)
    uint16_t nnue_depth;   // completed depth
    uint16_t label_flags;  // bit0=valid_srch, bit1=quiet_best_move, bit2=in_check, bit3=is_mate
};
#pragma pack(pop)
static_assert(sizeof(BinPos) == 172, "BinPos must be 172 bytes");
static_assert(sizeof(BinPosLabeled) == 184, "BinPosLabeled must be 184 bytes");

inline void load_bin_pos_full(const BinPos& bp, Position& pos) {
    std::memcpy(pos.pieces, bp.pb, sizeof(pos.pieces));
    std::memcpy(pos.occ, bp.occ, sizeof(pos.occ));
    pos.side = int8_t(bp.gs[0]);
    pos.castling = uint8_t(bp.gs[1] & 15ULL);
    pos.ep = (bp.gs[2] < 64ULL) ? uint8_t(bp.gs[2]) : uint8_t(NO_SQ);
    pos.halfmove = int16_t(std::min<uint64_t>(255ULL, bp.gs[3]));
    std::memset(pos.mailbox, -1, 64);
    uint64_t psqt = 0, pkey = 0, mkey = 0;
    uint64_t npk[2] = {0, 0};
    for (int p = 0; p < 12; ++p) {
        const int pt = p % 6, col = p < 6 ? WHITE : BLACK;
        for (Bitboard b = pos.pieces[p]; b; b &= b - 1) {
            const int sq = lsb(b);
            pos.mailbox[sq] = int8_t(p);
            psqt += gen::PST_PACKED[p][sq];
            const uint64_t k = gen::PIECE_SQUARE_KEYS[p][sq];
            const uint64_t is_p = uint64_t(pt == PAWN);
            const uint64_t is_m = uint64_t(uint32_t(pt - 1) <= 1u);
            pkey ^= k & (uint64_t(0) - is_p);
            mkey ^= k & (uint64_t(0) - is_m);
            npk[col] ^= k & (is_p - 1ULL);
        }
    }
    pos.psqt = psqt;
    pos.pawn_key = pkey;
    pos.minor_key = mkey;
    pos.np_key[0] = npk[0];
    pos.np_key[1] = npk[1];
    pos.key = pos.compute_hash();
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 6) {
        std::fprintf(stderr, "Usage: %s <in.bin> <out.bin> <nnue.nnue> <nodes> <threads> [max_rows]\n", argv[0]);
        return 1;
    }
    bitboards_init();
    pawns_init();
    endgame_init();
    zobrist_init();

    const std::string in_path = argv[1];
    const std::string out_path = argv[2];
    const std::string nnue_path = argv[3];
    const uint64_t srch_nodes = uint64_t(std::strtoull(argv[4], nullptr, 10));
    const int n_threads = std::max(1, std::atoi(argv[5]));

    std::ifstream fin(in_path, std::ios::binary | std::ios::ate);
    if (!fin) {
        std::fprintf(stderr, "Cannot open %s\n", in_path.c_str());
        return 1;
    }
    const size_t fsz = size_t(fin.tellg());
    if (fsz % sizeof(BinPos) != 0) {
        std::fprintf(stderr, "Bad file size %zu (not multiple of 172)\n", fsz);
        return 1;
    }
    size_t total_rows = fsz / sizeof(BinPos);
    if (argc >= 7) {
        const size_t cap = size_t(std::strtoull(argv[6], nullptr, 10));
        if (cap > 0 && cap < total_rows) total_rows = cap;
    }
    fin.seekg(0, std::ios::beg);

    std::string err;
    auto shared_net = load_nnue_network(nnue_path, err);
    if (!shared_net) {
        std::fprintf(stderr, "Failed to load NNUE %s: %s\n", nnue_path.c_str(), err.c_str());
        return 1;
    }
    std::printf("[relabel] %s -> %s | rows=%zu | nodes=%llu | threads=%d | net=%s\n",
                in_path.c_str(), out_path.c_str(), total_rows,
                (unsigned long long)srch_nodes, n_threads, shared_net->summary().c_str());
    std::fflush(stdout);

    std::ofstream fout(out_path, std::ios::binary);
    if (!fout) {
        std::fprintf(stderr, "Cannot open output %s\n", out_path.c_str());
        return 1;
    }

    constexpr size_t CHUNK = 200000;
    std::vector<BinPos> buf;
    std::vector<BinPosLabeled> out_buf;
    const auto t0 = std::chrono::steady_clock::now();
    size_t processed = 0, valid_cnt = 0, quiet_cnt = 0, check_cnt = 0, mate_cnt = 0;
    uint64_t sum_depth = 0;

    for (size_t offset = 0; offset < total_rows; offset += CHUNK) {
        const size_t n = std::min(CHUNK, total_rows - offset);
        buf.resize(n);
        out_buf.resize(n);
        fin.read(reinterpret_cast<char*>(buf.data()), std::streamsize(n * sizeof(BinPos)));

        std::atomic<size_t> next_idx{0};
        std::atomic<size_t> ch_valid{0}, ch_quiet{0}, ch_check{0}, ch_mate{0};
        std::atomic<uint64_t> ch_depth{0};
        std::vector<std::thread> workers;
        workers.reserve(n_threads);

        for (int t = 0; t < n_threads; ++t) {
            workers.emplace_back([&]() {
                SearchPool pool(1, 1);  // 1 MB TT per thread, 1 search thread
                pool.set_nnue_network(shared_net, true);
                EvalContext eval_ctx;
                eval_ctx.ensure_tables();
                NnueState nn_state(shared_net);
                uint8_t tt_gen = 1;
                const std::vector<uint64_t> empty_hist;
                size_t lv = 0, lq = 0, lc = 0, lm = 0;
                uint64_t ld = 0;

                while (true) {
                    const size_t b0 = next_idx.fetch_add(256, std::memory_order_relaxed);
                    if (b0 >= n) break;
                    const size_t b1 = std::min(b0 + 256, n);
                    for (size_t i = b0; i < b1; ++i) {
                        const BinPos& bp = buf[i];
                        BinPosLabeled& rec = out_buf[i];
                        std::memcpy(rec.pb, bp.pb, sizeof(bp.pb));
                        std::memcpy(rec.occ, bp.occ, sizeof(bp.occ));
                        std::memcpy(rec.gs, bp.gs, sizeof(bp.gs));
                        rec.wdl = bp.wdl;
                        rec.nnue_srch_w = 0;
                        rec.nnue_stat_w = 0;
                        rec.nnue_depth = 0;
                        rec.label_flags = 0;

                        Position pos{};
                        load_bin_pos_full(bp, pos);
                        const bool chk = in_check(pos);
                        if (chk) {
                            rec.label_flags |= 4;
                            ++lc;
                            continue;
                        }
                        if (!pos.pieces[5] || !pos.pieces[11]) continue;

                        // Static NNUE eval (from side-to-move -> white perspective)
                        nn_state.init_root(pos);
                        const int32_t st_stm = evaluate_nnue_score(pos, 0, eval_ctx, nn_state);
                        rec.nnue_stat_w = (pos.side == WHITE) ? st_stm : -st_stm;

                        // Shallow NNUE search
                        SearchLimits lim{};
                        lim.max_depth = 18;
                        lim.nodes_limit = srch_nodes;
                        lim.multi_pv = 1;
                        if (tt_gen == 0) {
                            pool.clear_tt();
                            tt_gen = 1;
                        }
                        const SearchResult sr = pool.search(pos, lim, empty_hist, tt_gen++, false);
                        rec.nnue_depth = uint16_t(std::clamp(sr.completed_depth, 0, 65535));
                        ld += uint64_t(rec.nnue_depth);

                        if (std::abs(sr.score) >= gen::VALUE_KNOWN_WIN) {
                            rec.label_flags |= 8;
                            rec.nnue_srch_w = (pos.side == WHITE) ? sr.score : -sr.score;
                            ++lm;
                        } else {
                            rec.nnue_srch_w = (pos.side == WHITE) ? sr.score : -sr.score;
                            rec.label_flags |= 1;
                            ++lv;
                            // Check if best move is tactically quiet (not capture, not promotion, not ep)
                            const Move bm = sr.best_move;
                            const bool is_cap = (bm != 0) &&
                                                (pos.mailbox[move_to(bm)] >= 0 ||
                                                 move_flag(bm) == FLAG_EN_PASSANT ||
                                                 move_flag(bm) == FLAG_PROMOTION);
                            if (bm != 0 && !is_cap) {
                                rec.label_flags |= 2;
                                ++lq;
                            }
                        }
                    }
                }
                ch_valid.fetch_add(lv, std::memory_order_relaxed);
                ch_quiet.fetch_add(lq, std::memory_order_relaxed);
                ch_check.fetch_add(lc, std::memory_order_relaxed);
                ch_mate.fetch_add(lm, std::memory_order_relaxed);
                ch_depth.fetch_add(ld, std::memory_order_relaxed);
            });
        }
        for (auto& th : workers) th.join();

        fout.write(reinterpret_cast<const char*>(out_buf.data()),
                   std::streamsize(n * sizeof(BinPosLabeled)));
        processed += n;
        valid_cnt += ch_valid.load();
        quiet_cnt += ch_quiet.load();
        check_cnt += ch_check.load();
        mate_cnt += ch_mate.load();
        sum_depth += ch_depth.load();

        const double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        const double rate = processed / std::max(0.001, sec);
        const double avg_d = (valid_cnt + mate_cnt) ? double(sum_depth) / double(valid_cnt + mate_cnt) : 0.0;
        std::printf("  [relabel] %zu/%zu (%.1f%%) | %.0f pos/s | valid=%zu quiet_best=%zu check=%zu mate=%zu | avgD=%.2f | ETA=%.1fm\n",
                    processed, total_rows, 100.0 * processed / total_rows, rate,
                    valid_cnt, quiet_cnt, check_cnt, mate_cnt, avg_d,
                    (total_rows - processed) / std::max(1.0, rate) / 60.0);
        std::fflush(stdout);
    }
    return 0;
}
