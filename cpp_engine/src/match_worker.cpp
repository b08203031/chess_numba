#include "match_worker.h"

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

#include "eval.h"
#include "movegen.h"
#include "position.h"
#include "search.h"
#include "tables_generated.h"

namespace {

inline double now_sec() {
    using namespace std::chrono;
    return duration<double>(steady_clock::now().time_since_epoch()).count();
}

std::string trim(const std::string& s) {
    size_t a = 0;
    while (a < s.size() && std::isspace(static_cast<unsigned char>(s[a]))) ++a;
    size_t b = s.size();
    while (b > a && std::isspace(static_cast<unsigned char>(s[b - 1]))) --b;
    return s.substr(a, b - a);
}

std::string to_lower(std::string s) {
    for (char& c : s) c = char(std::tolower(static_cast<unsigned char>(c)));
    return s;
}

std::vector<std::string> split_pipe(const std::string& line) {
    std::vector<std::string> out;
    std::stringstream ss(line);
    for (std::string tok; std::getline(ss, tok, '|');) out.push_back(trim(tok));
    return out;
}

bool apply_overrides(const std::string& spec, const int32_t* defaults, int32_t* dst, int size) {
    std::memcpy(dst, defaults, size_t(size) * sizeof(int32_t));
    if (spec.empty() || spec == "-" || spec == "default") return true;
    size_t i = 0;
    while (i < spec.size()) {
        while (i < spec.size() && (spec[i] == ',' || std::isspace(static_cast<unsigned char>(spec[i])))) ++i;
        if (i >= spec.size()) break;
        size_t j = i;
        while (j < spec.size() && spec[j] != ',' && !std::isspace(static_cast<unsigned char>(spec[j]))) ++j;
        const std::string pair = spec.substr(i, j - i);
        i = j;
        const size_t eq = pair.find('=');
        if (eq == std::string::npos || eq == 0 || eq + 1 >= pair.size()) return false;
        try {
            const int idx = std::stoi(pair.substr(0, eq));
            const int32_t val = int32_t(std::stol(pair.substr(eq + 1)));
            if (idx < 0 || idx >= size) return false;
            dst[idx] = val;
        } catch (...) {
            return false;
        }
    }
    return true;
}

struct AdjConfig {
    bool enabled = false;
    int32_t win_cp = 800;
    int win_plies = 6;
    int32_t draw_cp = 10;
    int draw_plies = 10;
    int draw_min_ply = 60;
};

struct Adjudicator {
    AdjConfig cfg;
    int sign = 0;
    int win_run = 0;
    int draw_run = 0;

    // Returns -1 to continue, otherwise white-perspective score (0.0, 0.5, 1.0).
    double update(int ply, int32_t white_score) {
        if (!cfg.enabled) return -1.0;
        const int s = white_score >= cfg.win_cp ? 1 : (white_score <= -cfg.win_cp ? -1 : 0);
        if (s != 0 && s == sign) ++win_run;
        else win_run = (s != 0) ? 1 : 0;
        sign = s;
        if (win_run >= cfg.win_plies) return s > 0 ? 1.0 : 0.0;

        if (ply >= cfg.draw_min_ply && std::abs(white_score) <= cfg.draw_cp) ++draw_run;
        else draw_run = 0;
        if (draw_run >= cfg.draw_plies) return 0.5;
        return -1.0;
    }
};

inline int count_reps(const std::vector<uint64_t>& history, uint64_t key) {
    int n = 0;
    for (uint64_t k : history)
        if (k == key) ++n;
    return n;
}

// Returns white-perspective score (1.0 / 0.5 / 0.0) or -1.0 if game continues.
double terminal_score_white(Position& pos, const std::vector<uint64_t>& pos_history) {
    Move legal[MAX_MOVES];
    if (generate_legal(pos, legal) == 0) {
        if (in_check(pos)) return pos.side == WHITE ? 0.0 : 1.0;
        return 0.5;
    }
    if (pos.halfmove >= 100) return 0.5;
    if (!has_sufficient_material(pos)) return 0.5;
    if (count_reps(pos_history, pos.key) >= 2) return 0.5;
    return -1.0;
}

double play_single_game(const std::string& fen, SearchPool& pool_white, SearchPool& pool_black,
                        uint64_t nodes_limit, int movetime_ms, int max_plies, const AdjConfig& adj_cfg,
                        int& plies_out, uint64_t& nodes_out) {
    Position pos;
    pos.set_fen(fen);
    pool_white.reset();
    pool_black.reset();

    std::vector<uint64_t> pos_history;
    pos_history.reserve(size_t(max_plies));
    std::vector<uint64_t> game_zobrist_path;
    game_zobrist_path.reserve(size_t(max_plies) + 1);
    game_zobrist_path.push_back(pos.key);

    uint8_t tt_gen_w = 0, tt_gen_b = 0;
    Adjudicator adj{adj_cfg};
    plies_out = 0;
    nodes_out = 0;

    SearchLimits limits;
    limits.max_depth = 64;
    if (nodes_limit > 0) limits.nodes_limit = nodes_limit;
    if (movetime_ms > 0) {
        limits.optimum_time_ms = movetime_ms;
        limits.maximum_time_ms = movetime_ms;
    }
    if (nodes_limit == 0 && movetime_ms == 0) limits.nodes_limit = 10000;

    UndoEntry u;
    Move legal[MAX_MOVES];
    for (int ply = 0; ply < max_plies; ++ply) {
        const double term = terminal_score_white(pos, pos_history);
        if (term >= 0.0) {
            plies_out = ply;
            return term;
        }
        const int stm = pos.side;
        SearchPool& active = (stm == WHITE) ? pool_white : pool_black;
        uint8_t& gen = (stm == WHITE) ? tt_gen_w : tt_gen_b;
        const SearchResult res = active.search(pos, limits, game_zobrist_path, gen, false);
        nodes_out += res.search_nodes + res.q_nodes;

        if (adj_cfg.enabled) {
            const int32_t ws = (stm == WHITE) ? res.score : -res.score;
            const double verdict = adj.update(ply, ws);
            if (verdict >= 0.0) {
                plies_out = ply + 1;
                return verdict;
            }
        }

        Move mv = res.best_move;
        if (mv == 0) {
            const int n_legal = generate_legal(pos, legal);
            if (n_legal <= 0) {
                plies_out = ply;
                return in_check(pos) ? (stm == WHITE ? 0.0 : 1.0) : 0.5;
            }
            mv = legal[0];
        }

        pos_history.push_back(pos.key);
        pos.make_move(mv, u);
        game_zobrist_path.push_back(pos.key);
        gen = uint8_t((int(gen) + 1) & 0xFF);
        plies_out = ply + 1;
    }
    return 0.5;
}

}  // namespace

int run_match_worker(int tt_mb, int threads) {
    tt_mb = std::max(1, std::min(4096, tt_mb));
    threads = std::max(1, std::min(64, threads));
    SearchPool pool_a(tt_mb, threads);
    SearchPool pool_b(tt_mb, threads);

    int32_t ew_a[EW_SIZE], ew_b[EW_SIZE];
    int32_t tune_a[TUNE_SIZE], tune_b[TUNE_SIZE];

    std::string line;
    while (std::getline(std::cin, line)) {
        line = trim(line);
        if (line.empty()) continue;
        if (line == "ping") {
            std::printf("pong\n");
            std::fflush(stdout);
            continue;
        }
        if (line == "quit" || line == "exit") {
            return 0;
        }
        if (line == "verify-live") {
            Position pos;
            pos.set_fen("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1");
            EvalContext ctx;
            const int32_t s0 = evaluate(pos, ctx, false, false).score;
            int32_t ew_test[EW_SIZE];
            std::memcpy(ew_test, gen::DEFAULT_EVAL_WEIGHTS, sizeof(ew_test));
            ew_test[EW_TEMPO_BONUS] += 50;
            ctx.set_eval_weights(ew_test);
            const int32_t s1 = evaluate(pos, ctx, false, false).score;
            std::printf("ok %d\n", (s1 - s0 == 50) ? 1 : 0);
            std::fflush(stdout);
            continue;
        }
        if (line.rfind("set-nnue ", 0) == 0) {
            const std::string rest = trim(line.substr(9));
            size_t sp = 0;
            while (sp < rest.size() && !std::isspace(static_cast<unsigned char>(rest[sp]))) ++sp;
            const std::string side_tok = to_lower(rest.substr(0, sp));
            const std::string spec = trim(rest.substr(sp));
            if ((side_tok != "a" && side_tok != "b") || spec.empty()) {
                std::printf("err usage: set-nnue <a|b> <off|fallback|path>\n");
                std::fflush(stdout);
                continue;
            }
            SearchPool& target = (side_tok == "a") ? pool_a : pool_b;
            const std::string spec_low = to_lower(spec);
            if (spec_low == "off" || spec_low == "none" || spec_low == "hce" || spec_low == "<empty>") {
                target.set_nnue_network(nullptr, false);
                std::printf("ok %s\n", target.nnue_summary().c_str());
            } else {
                std::string err;
                if (target.load_nnue(spec, err, true)) {
                    std::printf("ok %s\n", target.nnue_summary().c_str());
                } else {
                    std::printf("err %s\n", err.c_str());
                }
            }
            std::fflush(stdout);
            continue;
        }
        if (line.rfind("pair ", 0) == 0) {
            const auto fields = split_pipe(line.substr(5));
            if (fields.size() < 6) {
                std::printf("err expected 6 pipe-delimited fields\n");
                std::fflush(stdout);
                continue;
            }
            uint64_t nodes_limit = 0;
            int movetime_ms = 0, max_plies = 400, adj_en = 0;
            AdjConfig adj;
            {
                std::istringstream iss(fields[0]);
                if (!(iss >> nodes_limit >> movetime_ms >> max_plies >> adj_en >>
                      adj.win_cp >> adj.win_plies >> adj.draw_cp >> adj.draw_plies >> adj.draw_min_ply)) {
                    std::printf("err invalid header params\n");
                    std::fflush(stdout);
                    continue;
                }
            }
            adj.enabled = (adj_en != 0);
            if (!apply_overrides(fields[1], gen::DEFAULT_EVAL_WEIGHTS, ew_a, EW_SIZE) ||
                !apply_overrides(fields[2], gen::DEFAULT_EVAL_WEIGHTS, ew_b, EW_SIZE) ||
                !apply_overrides(fields[3], pool_a.default_search_tune(), tune_a, TUNE_SIZE) ||
                !apply_overrides(fields[4], pool_b.default_search_tune(), tune_b, TUNE_SIZE)) {
                std::printf("err invalid weight/tune overrides\n");
                std::fflush(stdout);
                continue;
            }
            const std::string& fen = fields[5];
            Position check_pos;
            if (!check_pos.set_fen(fen)) {
                std::printf("err invalid fen: %s\n", fen.c_str());
                std::fflush(stdout);
                continue;
            }

            pool_a.set_eval_weights(ew_a);
            pool_b.set_eval_weights(ew_b);
            pool_a.set_search_tune(tune_a);
            pool_b.set_search_tune(tune_b);

            int g1_plies = 0, g2_plies = 0;
            uint64_t g1_nodes = 0, g2_nodes = 0;
            const double t0 = now_sec();
            const double s1 = play_single_game(fen, pool_a, pool_b, nodes_limit, movetime_ms, max_plies, adj, g1_plies, g1_nodes);
            const double s2 = play_single_game(fen, pool_b, pool_a, nodes_limit, movetime_ms, max_plies, adj, g2_plies, g2_nodes);
            const double dt = now_sec() - t0;
            const double pts_a = s1 + (1.0 - s2);
            const double pts_b = (1.0 - s1) + s2;
            std::printf("ok %.1f %.1f %d %d %llu %.6f\n",
                        pts_a, pts_b, g1_plies, g2_plies,
                        (unsigned long long)(g1_nodes + g2_nodes), dt);
            std::fflush(stdout);
            continue;
        }
        std::printf("err unknown command\n");
        std::fflush(stdout);
    }
    return 0;
}
