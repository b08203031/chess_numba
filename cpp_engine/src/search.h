// Alpha-beta PVS/LMR search engine with persistent Lazy SMP SearchPool
// (port of chess_engine/classical/search.py).
#pragma once
#include <cstdlib>
#include <memory>
#include <string>
#include <vector>

#include "search_context.h"

struct SearchLimits {
    int max_depth = MAX_PLY;
    int optimum_time_ms = 0;
    int maximum_time_ms = 0;
    uint64_t nodes_limit = 0;
    int multi_pv = 1;
};

struct PvLine {
    Move move = 0;
    int32_t score = 0;
    int32_t uci_score = 0;
    int depth = 0;
    std::vector<Move> pv;
    bool inexact_lower = false;
    bool inexact_upper = false;
};

struct SearchResult {
    Move best_move = 0;
    int32_t score = 0;
    uint64_t search_nodes = 0;
    uint64_t q_nodes = 0;
    uint64_t tt_hits = 0;
    int completed_depth = 0;
    std::vector<Move> pv;
    std::vector<PvLine> multi_pvs;
};

struct RootThreadResult {
    int thread_id = 0;
    Move move = 0;
    int32_t score = -gen::INFINITY_SCORE;
    int32_t uci_score = -gen::INFINITY_SCORE;
    int depth = 0;
    std::vector<Move> pv;
    bool inexact_lower = false;
    bool inexact_upper = false;

    bool is_inexact() const { return inexact_lower || inexact_upper; }
    bool is_valid() const { return move != 0 && score > -gen::INFINITY_SCORE; }
    bool is_decisive() const { return std::abs(score) >= gen::MATE_IN_MAX_PLY; }
    bool is_exact_decisive() const { return is_valid() && is_decisive() && !is_inexact(); }
    bool is_win() const { return score >= gen::VALUE_KNOWN_WIN; }
    bool is_loss() const { return score <= -gen::VALUE_KNOWN_WIN; }
};

int select_best_thread_index(const std::vector<RootThreadResult>& results);
std::string format_score_uci(int32_t score);

SearchResult iterative_deepening_search(Position& pos, const SearchLimits& limits, SearchContext& ctx,
                                        const std::vector<uint64_t>& game_history, uint8_t tt_gen = 1,
                                        bool verbose = true);

class SearchPool {
public:
    explicit SearchPool(int tt_mb = gen::TT_SIZE_MB, int threads = 1);
    ~SearchPool();

    SearchPool(const SearchPool&) = delete;
    SearchPool& operator=(const SearchPool&) = delete;

    void resize_tt(int mb);
    void clear_tt();
    void set_threads(int n);
    int threads() const { return num_threads_; }
    void reset();
    void stop() { shared_.stop_flag.store(true, std::memory_order_relaxed); }

    void set_eval_weights(const int32_t ew[EW_SIZE]);
    void reset_eval_weights();
    void set_search_tune(const int32_t tune[TUNE_SIZE]);
    void reset_search_tune();
    void set_contempt(int cp);
    int contempt() const { return contempt_cp_; }
    const int32_t* eval_weights() const { return active_ew_; }
    const int32_t* search_tune() const { return active_tune_; }
    const int32_t* default_search_tune() const {
        return nnue_enabled() ? gen::DEFAULT_SEARCH_TUNE_NNUE : gen::DEFAULT_SEARCH_TUNE_HCE;
    }

    bool load_nnue(const std::string& path, std::string& err_out, bool enable = true);
    void set_nnue_network(std::shared_ptr<const NnueNetwork> net, bool enable = true);
    bool set_use_nnue(bool enable, std::string& err_out);
    bool nnue_enabled() const { return use_nnue_ && nnue_net_ != nullptr; }
    bool has_nnue_network() const { return nnue_net_ != nullptr; }
    std::string nnue_summary() const;

    SearchResult search(Position& pos, const SearchLimits& limits,
                        const std::vector<uint64_t>& game_history, uint8_t tt_gen = 1,
                        bool verbose = true);

private:
    struct HelperWorker;
    void apply_search_tune_array(const int32_t tune[TUNE_SIZE]);
    void sync_nnue_contexts();

    TranspositionTable tt_;
    SharedSearchState shared_;
    std::unique_ptr<SearchContext> main_ctx_;
    std::vector<std::unique_ptr<HelperWorker>> workers_;
    int32_t active_ew_[EW_SIZE];
    int32_t active_tune_[TUNE_SIZE];
    std::shared_ptr<const NnueNetwork> nnue_net_;
    bool use_nnue_ = false;
    bool custom_search_tune_ = false;
    int contempt_cp_ = 0;
    int num_threads_ = 1;
};
