#include "uci.h"

#include <algorithm>
#include <cctype>
#include <cstdio>
#include <iostream>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#include "book.h"
#include "movegen.h"
#include "position.h"
#include "search.h"
#include "tables_generated.h"
#include "time_manager.h"

namespace {

constexpr const char* STARTPOS_FEN = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1";
constexpr const char* KIWIPETE_FEN = "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1";

std::string to_lower(std::string s) {
    for (char& c : s) c = char(std::tolower(static_cast<unsigned char>(c)));
    return s;
}

std::string trim(const std::string& s) {
    size_t a = 0;
    while (a < s.size() && std::isspace(static_cast<unsigned char>(s[a]))) ++a;
    size_t b = s.size();
    while (b > a && std::isspace(static_cast<unsigned char>(s[b - 1]))) --b;
    return s.substr(a, b - a);
}

bool parse_int_overrides(const std::string& spec, int32_t* dst, int max_size, int& count_out) {
    count_out = 0;
    const std::string t = trim(spec);
    const std::string low = to_lower(t);
    if (t.empty() || t == "-" || low == "default" || low == "reset") return true;

    size_t i = 0;
    while (i < t.size()) {
        while (i < t.size() && (t[i] == ',' || std::isspace(static_cast<unsigned char>(t[i])))) ++i;
        if (i >= t.size()) break;
        size_t j = i;
        while (j < t.size() && t[j] != ',' && !std::isspace(static_cast<unsigned char>(t[j]))) ++j;
        const std::string pair = t.substr(i, j - i);
        i = j;
        const size_t eq = pair.find('=');
        if (eq == std::string::npos || eq == 0 || eq + 1 >= pair.size()) return false;
        try {
            const int idx = std::stoi(pair.substr(0, eq));
            const int32_t val = int32_t(std::stol(pair.substr(eq + 1)));
            if (idx < 0 || idx >= max_size) return false;
            dst[idx] = val;
            ++count_out;
        } catch (...) {
            return false;
        }
    }
    return true;
}

void print_board(const Position& pos) {
    static constexpr char PC[] = "PNBRQKpnbrqk";
    for (int r = 7; r >= 0; --r) {
        std::printf(" %d | ", r + 1);
        for (int f = 0; f < 8; ++f) {
            const int pt = pos.mailbox[r * 8 + f];
            std::printf("%c ", (pt >= 0 && pt < 12) ? PC[pt] : '.');
        }
        std::printf("\n");
    }
    std::printf("   +-----------------\n     a b c d e f g h\n");
    std::printf("FEN: %s\nKey: %016llx\n", pos.fen().c_str(), (unsigned long long)pos.key);
    std::fflush(stdout);
}

void stop_and_join(std::thread& worker, SearchPool& pool) {
    pool.stop();
    if (worker.joinable()) worker.join();
}

void apply_position(const std::vector<std::string>& tokens, Position& pos, std::vector<uint64_t>& game_history) {
    size_t idx = 1;
    if (idx >= tokens.size()) return;

    bool has_base = false;
    if (tokens[idx] == "startpos") {
        pos.set_fen(STARTPOS_FEN);
        has_base = true;
        ++idx;
    } else if (tokens[idx] == "kiwipete") {
        pos.set_fen(KIWIPETE_FEN);
        has_base = true;
        ++idx;
    } else if (tokens[idx] == "fen") {
        ++idx;
        std::string fen;
        while (idx < tokens.size() && tokens[idx] != "moves") {
            if (!fen.empty()) fen.push_back(' ');
            fen += tokens[idx++];
        }
        if (!pos.set_fen(fen)) {
            std::printf("info string Invalid FEN: %s\n", fen.c_str());
            std::fflush(stdout);
            return;
        }
        has_base = true;
    }

    if (has_base) {
        game_history.clear();
        game_history.push_back(pos.key);
    }

    if (idx < tokens.size() && tokens[idx] == "moves") {
        ++idx;
        Move list[MAX_MOVES];
        UndoEntry u;
        for (; idx < tokens.size(); ++idx) {
            const std::string& m_uci = tokens[idx];
            const int n = generate_legal(pos, list);
            bool found = false;
            for (int i = 0; i < n; ++i) {
                if (move_to_uci(list[i]) == m_uci) {
                    pos.make_move(list[i], u);
                    game_history.push_back(pos.key);
                    found = true;
                    break;
                }
            }
            if (!found) {
                std::printf("info string Illegal move ignored: %s\n", m_uci.c_str());
                std::fflush(stdout);
                break;
            }
        }
    }
}

SearchLimits parse_go_limits(const std::vector<std::string>& tokens, int side_to_move, int move_overhead_ms) {
    SearchLimits limits;
    limits.max_depth = MAX_PLY;
    bool infinite = false;
    bool has_movetime = false;
    bool has_depth = false;
    bool has_nodes = false;
    bool has_clock = false;
    int movetime_ms = 0;
    int wtime = 0, btime = 0, winc = 0, binc = 0, movestogo = 0;

    for (size_t i = 1; i < tokens.size(); ++i) {
        const std::string& t = tokens[i];
        if (t == "infinite") {
            infinite = true;
        } else if (t == "depth" && i + 1 < tokens.size()) {
            limits.max_depth = std::max(1, std::min(MAX_PLY, std::stoi(tokens[++i])));
            has_depth = true;
        } else if (t == "nodes" && i + 1 < tokens.size()) {
            limits.nodes_limit = std::stoull(tokens[++i]);
            has_nodes = true;
        } else if (t == "movetime" && i + 1 < tokens.size()) {
            movetime_ms = std::max(1, std::stoi(tokens[++i]));
            has_movetime = true;
        } else if (t == "wtime" && i + 1 < tokens.size()) {
            wtime = std::stoi(tokens[++i]);
            has_clock = true;
        } else if (t == "btime" && i + 1 < tokens.size()) {
            btime = std::stoi(tokens[++i]);
            has_clock = true;
        } else if (t == "winc" && i + 1 < tokens.size()) {
            winc = std::stoi(tokens[++i]);
        } else if (t == "binc" && i + 1 < tokens.size()) {
            binc = std::stoi(tokens[++i]);
        } else if (t == "movestogo" && i + 1 < tokens.size()) {
            movestogo = std::stoi(tokens[++i]);
        }
    }

    if (infinite) {
        limits.optimum_time_ms = 0;
        limits.maximum_time_ms = 0;
    } else if (has_movetime) {
        limits.optimum_time_ms = movetime_ms;
        limits.maximum_time_ms = movetime_ms;
    } else if (has_clock) {
        const TimeAllocation alloc = calculate_search_time(wtime, btime, winc, binc, movestogo, side_to_move);
        limits.maximum_time_ms = std::max(10, alloc.maximum_ms - move_overhead_ms);
        limits.optimum_time_ms = std::max(10, std::min(limits.maximum_time_ms, alloc.optimum_ms - move_overhead_ms));
    } else if (!has_depth && !has_nodes) {
        limits.max_depth = MAX_PLY;
    }
    return limits;
}

}  // namespace

void uci_loop() {
    SearchPool pool(gen::TT_SIZE_MB, 1);
    OpeningBook book;
    book.load_default();
    bool own_book = true;
    int move_overhead_ms = 10;
    int multi_pv = 1;

    Position pos;
    pos.set_fen(STARTPOS_FEN);
    std::vector<uint64_t> game_history{pos.key};
    uint8_t tt_generation = 0;
    std::thread search_thread;

    std::string line;
    while (std::getline(std::cin, line)) {
        if (line.empty()) continue;
        std::istringstream iss(line);
        std::vector<std::string> tokens;
        for (std::string tok; iss >> tok;) tokens.push_back(tok);
        if (tokens.empty()) continue;

        const std::string& cmd = tokens[0];
        if (cmd == "uci") {
#if defined(USE_HCE_CANDIDATE)
            std::printf("id name ChessNumbaCpp-Cand\n");
#elif defined(USE_LEGACY_HCE)
            std::printf("id name ChessNumbaCpp-Legacy\n");
#else
            std::printf("id name ChessNumbaCpp\n");
#endif
            std::printf("id author chess_numba\n");
            std::printf("option name Hash type spin default %d min 1 max 4096\n", gen::TT_SIZE_MB);
            std::printf("option name Threads type spin default 1 min 1 max 64\n");
            std::printf("option name MultiPV type spin default 1 min 1 max 256\n");
            std::printf("option name Clear Hash type button\n");
            std::printf("option name OwnBook type check default true\n");
            std::printf("option name BookFile type string default polyglot.bin\n");
            std::printf("option name Move Overhead type spin default 10 min 0 max 5000\n");
            std::printf("option name Contempt type spin default 0 min -100 max 100\n");
            std::printf("option name EvalWeights type string default default\n");
            std::printf("option name SearchTune type string default default\n");
            std::printf("option name UseNNUE type check default false\n");
            std::printf("option name EvalFile type string default <empty>\n");
            std::printf("uciok\n");
            std::fflush(stdout);
        } else if (cmd == "isready") {
            std::printf("readyok\n");
            std::fflush(stdout);
        } else if (cmd == "setoption") {
            int name_idx = -1, val_idx = -1;
            for (size_t i = 1; i < tokens.size(); ++i) {
                if (tokens[i] == "name" && name_idx < 0) name_idx = int(i);
                else if (tokens[i] == "value" && val_idx < 0) val_idx = int(i);
            }
            if (name_idx < 0) continue;
            const int name_end = (val_idx > name_idx) ? val_idx : int(tokens.size());
            std::string opt_name;
            for (int i = name_idx + 1; i < name_end; ++i) {
                if (!opt_name.empty()) opt_name.push_back(' ');
                opt_name += tokens[i];
            }
            std::string opt_val;
            if (val_idx >= 0) {
                for (size_t i = size_t(val_idx + 1); i < tokens.size(); ++i) {
                    if (!opt_val.empty()) opt_val.push_back(' ');
                    opt_val += tokens[i];
                }
            }
            const std::string opt_low = to_lower(opt_name);
            if (opt_low == "hash" && !opt_val.empty()) {
                stop_and_join(search_thread, pool);
                const int hash_mb = std::max(1, std::min(4096, std::stoi(opt_val)));
                pool.resize_tt(hash_mb);
                std::printf("info string Hash set to %d MB\n", hash_mb);
                std::fflush(stdout);
            } else if (opt_low == "threads" && !opt_val.empty()) {
                stop_and_join(search_thread, pool);
                const int num_threads = std::max(1, std::min(64, std::stoi(opt_val)));
                pool.set_threads(num_threads);
                std::printf("info string Threads set to %d\n", num_threads);
                std::fflush(stdout);
            } else if (opt_low == "multipv" && !opt_val.empty()) {
                stop_and_join(search_thread, pool);
                try {
                    multi_pv = std::max(1, std::min(256, std::stoi(opt_val)));
                } catch (...) {
                    multi_pv = 1;
                }
                std::printf("info string MultiPV set to %d\n", multi_pv);
                std::fflush(stdout);
            } else if (opt_low == "clear hash") {
                stop_and_join(search_thread, pool);
                pool.clear_tt();
                std::printf("info string Hash cleared\n");
                std::fflush(stdout);
            } else if (opt_low == "ownbook" && !opt_val.empty()) {
                own_book = (to_lower(opt_val) == "true");
                std::printf("info string OwnBook set to %s\n", own_book ? "true" : "false");
                std::fflush(stdout);
            } else if (opt_low == "bookfile" && !opt_val.empty()) {
                stop_and_join(search_thread, pool);
                if (book.load(opt_val)) {
                    std::printf("info string Book loaded from %s (%zu entries)\n",
                                opt_val.c_str(), book.size());
                } else {
                    book.clear();
                    std::printf("info string Failed to load book from %s\n", opt_val.c_str());
                }
                std::fflush(stdout);
            } else if (opt_low == "move overhead" && !opt_val.empty()) {
                move_overhead_ms = std::max(0, std::min(5000, std::stoi(opt_val)));
                std::printf("info string Move Overhead set to %d ms\n", move_overhead_ms);
                std::fflush(stdout);
            } else if (opt_low == "contempt" && !opt_val.empty()) {
                stop_and_join(search_thread, pool);
                const int c = std::max(-100, std::min(100, std::stoi(opt_val)));
                pool.set_contempt(c);
                std::printf("info string Contempt set to %d\n", c);
                std::fflush(stdout);
            } else if (opt_low == "evalweights") {
                stop_and_join(search_thread, pool);
                int32_t ew[EW_SIZE];
                std::memcpy(ew, gen::DEFAULT_EVAL_WEIGHTS, sizeof(ew));
                int overrides = 0;
                if (parse_int_overrides(opt_val, ew, EW_SIZE, overrides)) {
                    pool.set_eval_weights(ew);
                    std::printf("info string EvalWeights updated (%d overrides)\n", overrides);
                } else {
                    std::printf("info string Invalid EvalWeights spec: %s\n", opt_val.c_str());
                }
                std::fflush(stdout);
            } else if (opt_low == "searchtune") {
                stop_and_join(search_thread, pool);
                int32_t tune[TUNE_SIZE];
                std::memcpy(tune, pool.default_search_tune(), sizeof(tune));
                int overrides = 0;
                if (parse_int_overrides(opt_val, tune, TUNE_SIZE, overrides)) {
                    if (overrides == 0) {
                        pool.reset_search_tune();
                        std::printf("info string SearchTune reset to %s defaults\n",
                                    pool.nnue_enabled() ? "NNUE" : "HCE");
                    } else {
                        pool.set_search_tune(tune);
                        std::printf("info string SearchTune updated (%d overrides)\n", overrides);
                    }
                } else {
                    std::printf("info string Invalid SearchTune spec: %s\n", opt_val.c_str());
                }
                std::fflush(stdout);
            } else if (opt_low == "usennue" && !opt_val.empty()) {
                stop_and_join(search_thread, pool);
                const bool want = (to_lower(trim(opt_val)) == "true");
                std::string err;
                if (pool.set_use_nnue(want, err)) {
                    std::printf("info string UseNNUE set to %s (%s)\n",
                                pool.nnue_enabled() ? "true" : "false",
                                pool.nnue_summary().c_str());
                } else {
                    std::printf("info string Failed to set UseNNUE: %s\n", err.c_str());
                }
                std::fflush(stdout);
            } else if (opt_low == "evalfile") {
                stop_and_join(search_thread, pool);
                const std::string val_trim = trim(opt_val);
                const std::string val_low = to_lower(val_trim);
                if (val_trim.empty() || val_low == "<empty>" || val_low == "none" || val_low == "off") {
                    pool.set_nnue_network(nullptr, false);
                    std::printf("info string EvalFile cleared; using Classical HCE\n");
                } else {
                    std::string err;
                    if (pool.load_nnue(val_trim, err, true)) {
                        std::printf("info string Loaded NNUE: %s\n", pool.nnue_summary().c_str());
                    } else {
                        std::printf("info string Failed to load NNUE from %s: %s\n",
                                    val_trim.c_str(), err.c_str());
                    }
                }
                std::fflush(stdout);
            }
        } else if (cmd == "ucinewgame") {
            stop_and_join(search_thread, pool);
            pool.reset();
            tt_generation = 0;
            pos.set_fen(STARTPOS_FEN);
            game_history.clear();
            game_history.push_back(pos.key);
        } else if (cmd == "position") {
            stop_and_join(search_thread, pool);
            apply_position(tokens, pos, game_history);
        } else if (cmd == "go") {
            stop_and_join(search_thread, pool);
            if (own_book && multi_pv == 1 && book.loaded() && pos.halfmove < 20) {
                const Move bm = book.probe(pos);
                if (bm != 0) {
                    std::printf("info string Playing from book\n");
                    std::printf("bestmove %s\n", move_to_uci(bm).c_str());
                    std::fflush(stdout);
                    continue;
                }
            }
            SearchLimits limits = parse_go_limits(tokens, pos.side, move_overhead_ms);
            limits.multi_pv = multi_pv;
            tt_generation = uint8_t((int(tt_generation) + 1) & 0xFF);
            Position search_pos = pos;
            std::vector<uint64_t> hist = game_history;
            const uint8_t gen = tt_generation;
            search_thread = std::thread([search_pos, limits, hist, gen, &pool]() mutable {
                const SearchResult res = pool.search(search_pos, limits, hist, gen, true);
                std::printf("bestmove %s\n", move_to_uci(res.best_move).c_str());
                std::fflush(stdout);
            });
        } else if (cmd == "stop") {
            pool.stop();
        } else if (cmd == "d") {
            print_board(pos);
        } else if (cmd == "quit") {
            stop_and_join(search_thread, pool);
            break;
        }
    }

    stop_and_join(search_thread, pool);
}
