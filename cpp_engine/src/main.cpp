// Driver: UCI (default/uci), perft, divide, suite, checksum, parity, eval, eval-parity, see-parity,
// eval-bench, search-parity, bench.
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <map>
#include <sstream>
#include <string>
#include <vector>

#include "bitboard.h"
#include "endgame.h"
#include "eval.h"
#include "match_worker.h"
#include "movegen.h"
#include "pawns.h"
#include "position.h"
#include "profiler.h"
#include "search.h"
#include "see.h"
#include "tt.h"
#include "uci.h"

namespace {

struct NamedPos {
    const char* name;
    const char* fen;
    std::vector<uint64_t> expected;  // index = depth - 1
};

const std::vector<NamedPos> POSITIONS = {
    {"startpos", "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
     {20, 400, 8902, 197281, 4865609, 119060324}},
    {"kiwipete", "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
     {48, 2039, 97862, 4085603, 193690690, 8031647685ULL}},
    {"Position 3", "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",
     {14, 191, 2812, 43238, 674624, 11030083, 178633661}},
    {"Position 4", "r3k2r/Pppp1ppp/1b3nbN/nP6/BBP1P3/q4N2/Pp1P2PP/R2Q1RK1 w kq - 0 1",
     {6, 264, 9467, 422333, 15833292, 706045033}},
    {"Position 5", "rnbq1k1r/pp1Pbppp/2p5/8/2B5/8/PPP1NnPP/RNBQK2R w KQ - 1 8",
     {44, 1486, 62379, 2103487, 89941194, 3048196529ULL}},
};

struct BenchPos {
    const char* name;
    const char* fen;
};

const std::vector<BenchPos> BENCH_POSITIONS = {
    {"startpos", "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"},
    {"kiwipete", "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1"},
    {"pos3", "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1"},
    {"pos4", "r3k2r/Pppp1ppp/1b3nbN/nP6/BBP1P3/q4N2/Pp1P2PP/R2Q1RK1 w kq - 0 1"},
    {"pos5", "rnbq1k1r/pp1Pbppp/2p5/8/2B5/8/PPP1NnPP/RNBQK2R w KQ - 1 8"},
    {"bk01", "1k1r4/pp1b1R2/3q2pp/4p3/2B5/4Q3/PPP2B2/2K5 b - - 0 1"},
    {"kaufman03", "r1bqk2r/ppp2ppp/2n5/4P3/2Bp2n1/5N1P/PP1N1PP1/R2Q1RK1 b kq - 1 10"},
    {"sicilian", "r1bq1rk1/pp2ppbp/2np1np1/8/3NP3/2N1BP2/PPPQ2PP/R3KB1R w KQ - 4 9"},
    {"qgd", "r2q1rk1/pp1nbppp/2p1pn2/3p2B1/2PP4/2N1PN2/PP2BPPP/R2Q1RK1 w - - 4 9"},
    {"endgame_rk", "8/2p5/3k4/1p1P4/1P1R4/5K2/5P2/4r3 w - - 0 40"},
};

double now_sec() {
    using namespace std::chrono;
    return duration<double>(steady_clock::now().time_since_epoch()).count();
}

std::vector<std::string> split_pipe(const std::string& line) {
    std::vector<std::string> f;
    std::stringstream ss(line);
    for (std::string tok; std::getline(ss, tok, '|');) f.push_back(tok);
    return f;
}

uint64_t perft(Position& pos, int depth) {
    if (depth == 0) return 1;
    Move list[MAX_MOVES];
    const int n = generate_legal(pos, list);
    if (depth == 1) return uint64_t(n);
    uint64_t nodes = 0;
    UndoEntry u;
    for (int i = 0; i < n; ++i) {
        pos.make_move(list[i], u);
        nodes += perft(pos, depth - 1);
        pos.unmake_move(list[i], u);
    }
    return nodes;
}

// ---- Parity checksum (must match tools/gen_reference.py exactly) ----
constexpr uint64_t FNV_OFFSET = 0xcbf29ce484222325ULL;
constexpr uint64_t FNV_PRIME = 0x100000001B3ULL;
inline uint64_t mix(uint64_t h, uint64_t x) { return (h ^ x) * FNV_PRIME; }

uint64_t mix_state(uint64_t h, const Position& pos) {
    uint64_t gs[18];
    pos.pack_game_state(gs);
    for (uint64_t w : gs) h = mix(h, w);
    for (Bitboard b : pos.pieces) h = mix(h, b);
    for (Bitboard b : pos.occ) h = mix(h, b);
    return h;
}

uint64_t checksum_rec(Position& pos, int depth, uint64_t h, bool verify, uint64_t& nodes) {
    ++nodes;
    h = mix_state(h, pos);
    if (verify) {
        std::string err = pos.verify_incremental();
        if (!err.empty()) {
            std::printf("INCREMENTAL MISMATCH (%s) at %s\n", err.c_str(), pos.fen().c_str());
            std::exit(2);
        }
    }
    if (depth == 0) return h;
    Move list[MAX_MOVES];
    const int n = generate_legal(pos, list);
    h = mix(h, uint64_t(n));
    UndoEntry u;
    for (int i = 0; i < n; ++i) {
        h = mix(h, list[i]);
        pos.make_move(list[i], u);
        h = checksum_rec(pos, depth - 1, h, verify, nodes);
        pos.unmake_move(list[i], u);
    }
    return h;
}

uint64_t checksum(const std::string& fen, int depth, bool verify, uint64_t* nodes_out = nullptr) {
    Position pos;
    pos.set_fen(fen);
    uint64_t nodes = 0;
    uint64_t h = checksum_rec(pos, depth, FNV_OFFSET, verify, nodes);
    if (nodes_out) *nodes_out = nodes;
    return h;
}

std::string resolve_fen(const std::vector<std::string>& args, size_t start) {
    if (start >= args.size()) return POSITIONS[0].fen;
    std::string joined;
    for (size_t i = start; i < args.size(); ++i) joined += (i > start ? " " : "") + args[i];
    for (const auto& p : POSITIONS)
        if (joined == p.name) return p.fen;
    if (joined == "position3" || joined == "pos3") return POSITIONS[2].fen;
    if (joined == "position4" || joined == "pos4") return POSITIONS[3].fen;
    if (joined == "position5" || joined == "pos5") return POSITIONS[4].fen;
    return joined;
}

const NamedPos* find_named(const std::string& fen) {
    std::istringstream a(fen);
    std::string a0, a1, a2, a3;
    a >> a0 >> a1 >> a2 >> a3;
    for (const auto& p : POSITIONS) {
        std::istringstream b(p.fen);
        std::string b0, b1, b2, b3;
        b >> b0 >> b1 >> b2 >> b3;
        if (a0 == b0 && a1 == b1 && a2 == b2 && a3 == b3) return &p;
    }
    return nullptr;
}

bool run_perft(const std::string& fen, int max_depth, const char* label) {
    Position pos;
    if (!pos.set_fen(fen)) {
        std::printf("Bad FEN: %s\n", fen.c_str());
        return false;
    }
    const NamedPos* named = find_named(fen);
    std::printf("--- Perft: %s ---\nFEN: %s\n", label ? label : (named ? named->name : "custom"), fen.c_str());
    bool ok = true;
    uint64_t total_nodes = 0;
    double total_time = 0;
    for (int d = 1; d <= max_depth; ++d) {
        double t0 = now_sec();
        uint64_t nodes = perft(pos, d);
        double dt = now_sec() - t0;
        total_nodes += nodes;
        total_time += dt;
        long long expected = -1;
        if (named && d <= int(named->expected.size())) expected = (long long)named->expected[d - 1];
        const char* status = (expected < 0 || (uint64_t)expected == nodes) ? "OK" : "MISMATCH!";
        if (expected >= 0 && (uint64_t)expected != nodes) ok = false;
        std::printf("Depth %d: Nodes: %-12llu Time: %.4fs  NPS: %-12.0f Expected: %-12lld -> %s\n", d,
                    (unsigned long long)nodes, dt, dt > 0 ? nodes / dt : 0.0, expected, status);
    }
    if (total_time > 0)
        std::printf("Total Nodes: %llu  Total Time: %.4fs  Average NPS: %.0f\n", (unsigned long long)total_nodes,
                    total_time, total_nodes / total_time);
    return ok;
}

void run_divide(const std::string& fen, int depth) {
    Position pos;
    pos.set_fen(fen);
    Move list[MAX_MOVES];
    const int n = generate_legal(pos, list);
    uint64_t total = 0;
    UndoEntry u;
    for (int i = 0; i < n; ++i) {
        pos.make_move(list[i], u);
        uint64_t c = depth > 1 ? perft(pos, depth - 1) : 1;
        pos.unmake_move(list[i], u);
        std::printf("%s: %llu\n", move_to_uci(list[i]).c_str(), (unsigned long long)c);
        total += c;
    }
    std::printf("\nTotal Nodes: %llu\n", (unsigned long long)total);
}

int run_parity(const std::string& path) {
    std::ifstream in(path);
    if (!in) {
        std::printf("Cannot open %s (run: python tools/gen_reference.py)\n", path.c_str());
        return 1;
    }
    int fails = 0, total = 0;
    for (std::string line; std::getline(in, line);) {
        if (line.empty() || line[0] == '#') continue;
        auto f = split_pipe(line);
        if (f.size() < 5) continue;
        const int depth = std::stoi(f[1]);
        const uint64_t expected = std::stoull(f[2], nullptr, 16);
        const uint64_t exp_nodes = std::stoull(f[3]);
        uint64_t nodes = 0;
        const uint64_t got = checksum(f[4], depth, true, &nodes);
        const bool ok = got == expected && nodes == exp_nodes;
        ++total;
        if (!ok) ++fails;
        std::printf("%-22s d%d  nodes %-9llu  cpp %016llx  py %016llx  %s\n", f[0].c_str(), depth,
                    (unsigned long long)nodes, (unsigned long long)got, (unsigned long long)expected,
                    ok ? "OK" : "MISMATCH!");
    }
    std::printf("\nParity: %d/%d positions bit-identical to Python (state + hashes + PSQT + mailbox + move order)\n",
                total - fails, total);
    return fails ? 1 : 0;
}

int run_eval_cmd(const std::string& fen) {
    Position pos;
    if (!pos.set_fen(fen)) {
        std::printf("Bad FEN: %s\n", fen.c_str());
        return 1;
    }
    EvalContext ctx;
    EvalResult full = evaluate(pos, ctx, false);
    EvalResult lazy = evaluate(pos, ctx, true);
    std::printf("FEN: %s\n", fen.c_str());
    std::printf("full: %d  lazy: %d  pin_w: %016llx  pin_b: %016llx\n",
                full.score, lazy.score, (unsigned long long)full.pinned_w, (unsigned long long)full.pinned_b);
    return 0;
}

// Reference format (tools/gen_eval_reference.py): name|score_full|pin_w_hex|pin_b_hex|score_lazy|fen
int run_eval_parity(const std::string& path) {
    std::ifstream in(path);
    if (!in) {
        std::printf("Cannot open %s (run: python tools/gen_eval_reference.py)\n", path.c_str());
        return 1;
    }
    EvalContext fresh_ctx;
    EvalContext cached_ctx;
    int total = 0, fails = 0, max_diff = 0;
    for (std::string line; std::getline(in, line);) {
        if (line.empty() || line[0] == '#') continue;
        auto f = split_pipe(line);
        if (f.size() < 6) continue;
        const std::string& name = f[0];
        const int32_t exp_full = std::stoi(f[1]);
        const uint64_t exp_pw = std::stoull(f[2], nullptr, 16);
        const uint64_t exp_pb = std::stoull(f[3], nullptr, 16);
        const int32_t exp_lazy = std::stoi(f[4]);
        const std::string& fen = f[5];

        Position pos;
        if (!pos.set_fen(fen)) {
            std::printf("BAD FEN %s: %s\n", name.c_str(), fen.c_str());
            ++fails;
            ++total;
            continue;
        }
        fresh_ctx.clear_tables();
        EvalResult rf = evaluate(pos, fresh_ctx, false, false);
        EvalResult rl = evaluate(pos, fresh_ctx, true, false);
        EvalResult cf = evaluate(pos, cached_ctx, false, false);
        EvalResult cfc = evaluate(pos, cached_ctx, false, true);
        EvalResult cl = evaluate(pos, cached_ctx, true, false);

        const int diff = std::max(std::max(std::abs(rf.score - exp_full), std::abs(cf.score - exp_full)),
                                  std::abs(cfc.score - exp_full));
        if (diff > max_diff) max_diff = diff;

        const bool ok_fresh = rf.score == exp_full && rf.pinned_w == exp_pw && rf.pinned_b == exp_pb && rl.score == exp_lazy;
        const bool ok_cache = cf.score == exp_full && cf.pinned_w == exp_pw && cf.pinned_b == exp_pb &&
                              cfc.score == exp_full && cfc.pinned_w == exp_pw && cfc.pinned_b == exp_pb &&
                              cl.score == exp_lazy;
        ++total;
        if (!ok_fresh || !ok_cache) {
            ++fails;
            if (fails <= 30) {
                std::printf("MISMATCH %-24s full(cpp=%d/%d py=%d) lazy(cpp=%d/%d py=%d) pw(%016llx/%016llx) pb(%016llx/%016llx)  %s\n",
                            name.c_str(), rf.score, cf.score, exp_full, rl.score, cl.score, exp_lazy,
                            (unsigned long long)rf.pinned_w, (unsigned long long)exp_pw,
                            (unsigned long long)rf.pinned_b, (unsigned long long)exp_pb,
                            fen.c_str());
            }
        }
    }
    std::printf("Eval parity: %d/%d exact match (0-cp diff, cold & warm tables, full & lazy, pinned BBs); max_diff=%d\n",
                total - fails, total, max_diff);
    return fails ? 1 : 0;
}

// Reference format: fen|move_u16|see_val|ge_0|ge_neg100|ge_pos100
int run_see_parity(const std::string& path) {
    std::ifstream in(path);
    if (!in) {
        std::printf("Cannot open %s (run: python tools/gen_eval_reference.py)\n", path.c_str());
        return 1;
    }
    int total = 0, fails = 0;
    for (std::string line; std::getline(in, line);) {
        if (line.empty() || line[0] == '#') continue;
        auto f = split_pipe(line);
        if (f.size() < 6) continue;
        Position pos;
        if (!pos.set_fen(f[0])) {
            ++fails;
            ++total;
            continue;
        }
        const Move m = Move(std::stoul(f[1]));
        const int32_t exp_see = std::stoi(f[2]);
        const bool exp_ge0 = std::stoi(f[3]) != 0;
        const bool exp_gen = std::stoi(f[4]) != 0;
        const bool exp_gep = std::stoi(f[5]) != 0;

        const Bitboard pw = pinned_pieces(pos, WHITE);
        const Bitboard pb = pinned_pieces(pos, BLACK);
        const int from = move_from(m), to = move_to(m);
        const int promo = move_flag(m) == FLAG_PROMOTION ? (move_promo(m) + 1) : QUEEN;
        const int32_t got_see = see(pos, from, to, pw, pb, -1, -1, promo);
        const bool got_ge0 = see_ge(pos, from, to, 0, pw, pb, -1, -1, promo);
        const bool got_gen = see_ge(pos, from, to, -100, pw, pb, -1, -1, promo);
        const bool got_gep = see_ge(pos, from, to, 100, pw, pb, -1, -1, promo);

        ++total;
        if (got_see != exp_see || got_ge0 != exp_ge0 || got_gen != exp_gen || got_gep != exp_gep) {
            ++fails;
            if (fails <= 30) {
                std::printf("SEE MISMATCH %s mv=%s see(cpp=%d py=%d) ge0(%d/%d) ge-100(%d/%d) ge+100(%d/%d)\n",
                            f[0].c_str(), move_to_uci(m).c_str(), got_see, exp_see,
                            int(got_ge0), int(exp_ge0), int(got_gen), int(exp_gen), int(got_gep), int(exp_gep));
            }
        }
    }
    std::printf("SEE parity: %d/%d moves exact match (see + see_ge @ 0/-100/+100)\n", total - fails, total);
    return fails ? 1 : 0;
}

int run_eval_bench(const std::string& path, int iters) {
    std::ifstream in(path);
    if (!in) {
        std::printf("Cannot open %s\n", path.c_str());
        return 1;
    }
    std::vector<Position> positions;
    for (std::string line; std::getline(in, line);) {
        if (line.empty() || line[0] == '#') continue;
        auto f = split_pipe(line);
        if (f.size() < 6) continue;
        Position pos;
        if (pos.set_fen(f[5])) positions.push_back(pos);
    }
    if (positions.empty()) {
        std::printf("No positions loaded.\n");
        return 1;
    }

    EvalContext ctx;
    volatile int64_t sink = 0;

    // Warm pawn/material tables (use_cache=false to measure raw HCE throughput)
    for (const auto& p : positions) sink += evaluate(p, ctx, false, false).score;
    double t0 = now_sec();
    for (int it = 0; it < iters; ++it)
        for (const auto& p : positions) sink += evaluate(p, ctx, false, false).score;
    double dt_warm = now_sec() - t0;
    const double n_evals = double(iters) * double(positions.size());

    // Cold-table benchmark (smaller pass count to stay quick)
    const int cold_iters = std::max(1, iters / 20);
    double dt_cold = 0.0;
    for (int it = 0; it < cold_iters; ++it) {
        ctx.clear_tables();
        double tc = now_sec();
        for (const auto& p : positions) sink += evaluate(p, ctx, false, false).score;
        dt_cold += now_sec() - tc;
    }
    const double n_cold = double(cold_iters) * double(positions.size());

    std::printf("Eval bench: %zu positions  warm=%d iters  cold=%d iters  (sink=%lld)\n",
                positions.size(), iters, cold_iters, (long long)sink);
    std::printf("  Warm (cached pawn/mat): %.4fs  %.0f evals/s  %.1f ns/eval\n",
                dt_warm, n_evals / dt_warm, 1e9 * dt_warm / n_evals);
    std::printf("  Cold (cleared tables) : %.4fs  %.0f evals/s  %.1f ns/eval\n",
                dt_cold, n_cold / dt_cold, 1e9 * dt_cold / n_cold);
    return 0;
}

// Reference format (tools/gen_search_reference.py):
// name|depth|bestmove|score|search_nodes|q_nodes|tt_hits|time_s|fen
int run_search_parity(const std::string& path) {
    std::ifstream in(path);
    if (!in) {
        std::printf("Cannot open %s (run: python tools/gen_search_reference.py)\n", path.c_str());
        return 1;
    }
    int total = 0, exact_fails = 0, move_score_fails = 0;
    uint64_t total_cpp_nodes = 0, total_py_nodes = 0;
    double total_cpp_t = 0.0, total_py_t = 0.0;

    std::printf("%-18s %2s  %-6s %6s  %10s %10s %10s  %7s %7s  %10s %10s  %s\n",
                "Position", "D", "Move", "Score", "SNodes", "QNodes", "TTHits", "CppS", "PyS", "CppNPS", "PyNPS", "Status");
    for (std::string line; std::getline(in, line);) {
        if (line.empty() || line[0] == '#') continue;
        auto f = split_pipe(line);
        if (f.size() < 9) continue;
        const std::string& name = f[0];
        const int depth = std::stoi(f[1]);
        const std::string& exp_bm = f[2];
        const int32_t exp_score = std::stoi(f[3]);
        const uint64_t exp_sn = std::stoull(f[4]);
        const uint64_t exp_qn = std::stoull(f[5]);
        const uint64_t exp_tt = std::stoull(f[6]);
        const double py_t = std::stod(f[7]);
        const std::string& fen = f[8];

        Position pos;
        if (!pos.set_fen(fen)) {
            std::printf("BAD FEN %s: %s\n", name.c_str(), fen.c_str());
            ++exact_fails;
            ++move_score_fails;
            ++total;
            continue;
        }
        TranspositionTable tt(16);
        SearchContext ctx;
        std::atomic<bool> stop_flag{false};
        ctx.tt = &tt;
        ctx.stop_flag = &stop_flag;
        SearchLimits limits;
        limits.max_depth = depth;
        std::vector<uint64_t> hist{pos.key};

        const double t0 = now_sec();
        const SearchResult res = iterative_deepening_search(pos, limits, ctx, hist, 1, false);
        const double dt = now_sec() - t0;

        const std::string got_bm = move_to_uci(res.best_move);
        const bool ok_ms = (got_bm == exp_bm && res.score == exp_score);
        const bool ok_exact = ok_ms && res.search_nodes == exp_sn && res.q_nodes == exp_qn && res.tt_hits == exp_tt;

        const uint64_t cpp_nodes = res.search_nodes + res.q_nodes;
        const uint64_t py_nodes = exp_sn + exp_qn;
        total_cpp_nodes += cpp_nodes;
        total_py_nodes += py_nodes;
        total_cpp_t += dt;
        total_py_t += py_t;
        ++total;
        if (!ok_ms) ++move_score_fails;
        if (!ok_exact) ++exact_fails;

        const double cpp_nps = dt > 0 ? double(cpp_nodes) / dt : 0.0;
        const double py_nps = py_t > 0 ? double(py_nodes) / py_t : 0.0;
        std::printf("%-18s %2d  %-6s %6d  %10llu %10llu %10llu  %7.4f %7.4f  %10.0f %10.0f  %s\n",
                    name.c_str(), depth, got_bm.c_str(), res.score,
                    (unsigned long long)res.search_nodes, (unsigned long long)res.q_nodes,
                    (unsigned long long)res.tt_hits, dt, py_t, cpp_nps, py_nps,
                    ok_exact ? "EXACT" : (ok_ms ? "NODE_DIFF" : "MISMATCH!"));
        if (!ok_exact) {
            std::printf("   expected: move=%s score=%d sn=%llu qn=%llu tt=%llu (diff sn=%+lld qn=%+lld tt=%+lld)\n",
                        exp_bm.c_str(), exp_score,
                        (unsigned long long)exp_sn, (unsigned long long)exp_qn, (unsigned long long)exp_tt,
                        (long long)(int64_t(res.search_nodes) - int64_t(exp_sn)),
                        (long long)(int64_t(res.q_nodes) - int64_t(exp_qn)),
                        (long long)(int64_t(res.tt_hits) - int64_t(exp_tt)));
        }
    }

    const double avg_cpp_nps = total_cpp_t > 0 ? double(total_cpp_nodes) / total_cpp_t : 0.0;
    const double avg_py_nps = total_py_t > 0 ? double(total_py_nodes) / total_py_t : 0.0;
    std::printf("\nSearch parity: %d/%d exact (move+score+snodes+qnodes+tthits), %d/%d move+score match\n",
                total - exact_fails, total, total - move_score_fails, total);
    std::printf("Totals: C++ %llu nodes in %.4fs (%.0f NPS) | Py %llu nodes in %.4fs (%.0f NPS) | Speedup %.2fx\n",
                (unsigned long long)total_cpp_nodes, total_cpp_t, avg_cpp_nps,
                (unsigned long long)total_py_nodes, total_py_t, avg_py_nps,
                avg_py_nps > 0 ? avg_cpp_nps / avg_py_nps : 0.0);
    return exact_fails ? 1 : 0;
}

int run_bench(int depth, int threads) {
    uint64_t total_nodes = 0;
    double total_time = 0.0;
    SearchPool pool(16, threads);
    PROF_RESET();
    for (const auto& bp : BENCH_POSITIONS) {
        Position pos;
        if (!pos.set_fen(bp.fen)) continue;
        pool.reset();
        SearchLimits limits;
        limits.max_depth = depth;
        std::vector<uint64_t> hist{pos.key};

        const double t0 = now_sec();
        SearchResult res;
        {
            PROF_SCOPE(PROF_TOTAL_SEARCH);
            res = pool.search(pos, limits, hist, 1, false);
        }
        const double dt = now_sec() - t0;
        const uint64_t nodes = res.search_nodes + res.q_nodes;
        total_nodes += nodes;
        total_time += dt;
        std::printf("%-12s d%d  t%d  best=%-6s score=%6d  nodes=%-10llu time=%.4fs  nps=%.0f\n",
                    bp.name, depth, threads, move_to_uci(res.best_move).c_str(), res.score,
                    (unsigned long long)nodes, dt, dt > 0 ? double(nodes) / dt : 0.0);
    }
    std::printf("\nTotal (t%d): %llu nodes  %.4fs  %.0f NPS\n",
                threads, (unsigned long long)total_nodes, total_time,
                total_time > 0 ? double(total_nodes) / total_time : 0.0);
    PROF_REPORT();
    return 0;
}

int run_bench_time(int ms, int threads) {
    uint64_t total_nodes = 0;
    double total_time = 0.0;
    int total_depth = 0;
    int count = 0;
    SearchPool pool(16, threads);
    for (const auto& bp : BENCH_POSITIONS) {
        Position pos;
        if (!pos.set_fen(bp.fen)) continue;
        pool.reset();
        SearchLimits limits;
        limits.max_depth = MAX_PLY;
        limits.optimum_time_ms = ms;
        limits.maximum_time_ms = ms;
        std::vector<uint64_t> hist{pos.key};

        const double t0 = now_sec();
        const SearchResult res = pool.search(pos, limits, hist, 1, false);
        const double dt = now_sec() - t0;
        const uint64_t nodes = res.search_nodes + res.q_nodes;
        total_nodes += nodes;
        total_time += dt;
        total_depth += res.completed_depth;
        ++count;
        std::printf("%-12s %dms t%d  d=%2d  best=%-6s score=%6d  nodes=%-10llu time=%.4fs  nps=%.0f\n",
                    bp.name, ms, threads, res.completed_depth, move_to_uci(res.best_move).c_str(), res.score,
                    (unsigned long long)nodes, dt, dt > 0 ? double(nodes) / dt : 0.0);
    }
    std::printf("\nTotal (%dms, t%d): %llu nodes  %.4fs  %.0f NPS  avg_depth=%.2f\n",
                ms, threads, (unsigned long long)total_nodes, total_time,
                total_time > 0 ? double(total_nodes) / total_time : 0.0,
                count > 0 ? double(total_depth) / count : 0.0);
    return 0;
}

void usage() {
    std::printf(
        "Usage:\n"
        "  chess_cpp [uci]                        run standalone UCI loop (default)\n"
        "  chess_cpp perft <depth> [fen|startpos|kiwipete|pos3|pos4|pos5]\n"
        "  chess_cpp divide <depth> [fen]\n"
        "  chess_cpp suite [max_depth=5]          standard 5-position perft suite\n"
        "  chess_cpp checksum <depth> [fen]       parity checksum (+ incremental verify)\n"
        "  chess_cpp parity [ref_file]            compare against tools/gen_reference.py output\n"
        "  chess_cpp eval <fen>                   print full/lazy HCE score and pinned bitboards\n"
        "  chess_cpp eval-parity [ref_file]       compare against tools/gen_eval_reference.py\n"
        "  chess_cpp see-parity [ref_file]        compare SEE/SEE_GE against Python reference\n"
        "  chess_cpp eval-bench [ref] [iters]     benchmark C++ static eval throughput\n"
        "  chess_cpp search-parity [ref_file]     compare search against tools/gen_search_reference.py\n"
        "  chess_cpp bench [depth=9] [threads=1]  fixed-depth search benchmark (10 positions)\n"
        "  chess_cpp bench-time [ms=500] [thr=1]  fixed-time Lazy SMP scaling benchmark\n"
        "  chess_cpp match-worker [tt_mb=16] [thr=1]  persistent SPSA/SPRT self-play worker\n");
}

}  // namespace

int main(int argc, char** argv) {
    bitboards_init();
    zobrist_init();
    pawns_init();
    endgame_init();
    std::vector<std::string> args(argv + 1, argv + argc);
    if (args.empty() || args[0] == "uci") {
        uci_loop();
        return 0;
    }
    const std::string cmd = args[0];
    if (cmd == "perft" && args.size() >= 2) {
        return run_perft(resolve_fen(args, 2), std::stoi(args[1]), nullptr) ? 0 : 1;
    }
    if (cmd == "divide" && args.size() >= 2) {
        run_divide(resolve_fen(args, 2), std::stoi(args[1]));
        return 0;
    }
    if (cmd == "suite") {
        const int max_depth = args.size() >= 2 ? std::stoi(args[1]) : 5;
        bool ok = true;
        double t0 = now_sec();
        for (const auto& p : POSITIONS) {
            ok &= run_perft(p.fen, max_depth, p.name);
            std::printf("\n");
        }
        std::printf("Suite %s in %.2fs\n", ok ? "PASSED" : "FAILED", now_sec() - t0);
        return ok ? 0 : 1;
    }
    if (cmd == "checksum" && args.size() >= 2) {
        uint64_t nodes = 0;
        uint64_t h = checksum(resolve_fen(args, 2), std::stoi(args[1]), true, &nodes);
        std::printf("checksum %016llx  nodes %llu\n", (unsigned long long)h, (unsigned long long)nodes);
        return 0;
    }
    if (cmd == "parity") {
        return run_parity(args.size() >= 2 ? args[1] : "tests/reference_checksums.txt");
    }
    if (cmd == "eval" && args.size() >= 2) {
        return run_eval_cmd(resolve_fen(args, 1));
    }
    if (cmd == "eval-parity") {
        return run_eval_parity(args.size() >= 2 ? args[1] : "tests/eval_reference.txt");
    }
    if (cmd == "see-parity") {
        return run_see_parity(args.size() >= 2 ? args[1] : "tests/see_reference.txt");
    }
    if (cmd == "eval-bench") {
        const std::string path = args.size() >= 2 ? args[1] : "tests/eval_reference.txt";
        const int iters = args.size() >= 3 ? std::stoi(args[2]) : 200;
        return run_eval_bench(path, iters);
    }
    if (cmd == "search-parity") {
        return run_search_parity(args.size() >= 2 ? args[1] : "tests/search_reference.txt");
    }
    if (cmd == "bench") {
        const int depth = args.size() >= 2 ? std::stoi(args[1]) : 9;
        const int threads = args.size() >= 3 ? std::stoi(args[2]) : 1;
        return run_bench(depth, threads);
    }
    if (cmd == "bench-time") {
        const int ms = args.size() >= 2 ? std::stoi(args[1]) : 500;
        const int threads = args.size() >= 3 ? std::stoi(args[2]) : 1;
        return run_bench_time(ms, threads);
    }
    if (cmd == "match-worker") {
        const int tt_mb = args.size() >= 2 ? std::stoi(args[1]) : 16;
        const int threads = args.size() >= 3 ? std::stoi(args[2]) : 1;
        return run_match_worker(tt_mb, threads);
    }
    usage();
    return 1;
}
