// SharedSearchState (SF19 SharedHistories + TT + stop_flag) and thread-private SearchContext.
#pragma once
#include <algorithm>
#include <atomic>
#include <cstring>
#include <memory>
#include <vector>

#include "eval.h"
#include "position.h"
#include "search_tune.h"
#include "tables_generated.h"
#include "tt.h"
#include "types.h"

constexpr int16_t PAWN_HIST_UNINIT = -32768;

constexpr int32_t ACTIVE_PAWN_HISTORY_SIZE = 2048;
constexpr int32_t ACTIVE_PAWN_HISTORY_MASK = ACTIVE_PAWN_HISTORY_SIZE - 1;
constexpr size_t CONT_HIST_ELEMS = size_t(5) * 12 * 64 * 12 * 64;
constexpr size_t PAWN_HIST_ELEMS = size_t(ACTIVE_PAWN_HISTORY_SIZE) * 12 * 64;

template <typename T>
inline T rload(const std::atomic<T>& a) {
    return a.load(std::memory_order_relaxed);
}

template <typename T>
inline void rstore(std::atomic<T>& a, T v) {
    a.store(v, std::memory_order_relaxed);
}

struct SearchStackEntry {
    uint64_t ply_hash = 0;
    int32_t static_eval = 0;
    int32_t reduction = 0;
    int32_t cutoff_cnt = 0;
    int32_t move_count = 0;
    int32_t mp_stage = 0;
    int32_t mp_current_idx = 0;
    int32_t mp_captures_end = 0;
    int32_t mp_quiets_end = 0;
    int32_t mp_bad_captures_count = 0;
    int32_t mp_bad_captures_idx = 0;
    Move move = 0;
    int8_t piece = -1;
    int8_t captured_piece = -1;
    bool tt_hit = false;
    bool move_is_capture = false;
    bool tt_pv = false;
};

struct NodeState {
    Bitboard pinned_w = 0, pinned_b = 0;
    uint64_t pawn_key_idx = 0;
    Bitboard evasion_targets = 0;
    Bitboard their_king_bb = 0;
    Bitboard blockers_for_their_king = 0;
    Bitboard check_sq[5] = {};  // P, N, B, R, Q
    const std::atomic<int16_t>* ch[5] = {};  // ply - {1, 2, 3, 4, 6}
    const std::atomic<int16_t>* ph_row = nullptr;
    uint64_t tt_key = 0;
    Move tt_move = 0, excluded_move = 0, killer_1 = 0, killer_2 = 0, counter_move = 0;
    int side = 0;
    int their_king_sq = 0;
    int checker_cnt = 0;
    bool in_check = false, is_pv = false, cut_node = false;
    bool tt_hit = false, tt_pv = false, tt_capture = false;
    bool improving = false, static_full = false, is_exclusion = false;
    bool their_pin_ready = false, their_check_ready = false;
    bool ph_dirty = false, hist_ptrs_ready = false;
    int32_t tt_score_raw = 0, tt_depth = 0, tt_flag = 0, halfmove = 0;
    int32_t static_score = 0, raw_static_eval = 0, tt_refined_eval = 0, dissonance = 0;
    int32_t side_non_pawn_count = 0, depth = 0, orig_alpha = 0, alpha = 0, beta = 0;
    int32_t lmp_limit = 0, lmr_corr_term = 0, tt_score_adj = 0;
};

struct SharedSearchState {
    TranspositionTable* tt = nullptr;
    std::atomic<bool> stop_flag{false};

    std::unique_ptr<std::atomic<int16_t>[]> continuation_history;
    std::unique_ptr<std::atomic<int16_t>[]> pawn_history;
    std::unique_ptr<std::atomic<uint8_t>[]> pawn_dirty;
    std::unique_ptr<std::atomic<int16_t>[]> pawn_corr;
    std::unique_ptr<std::atomic<int16_t>[]> minor_corr;
    std::unique_ptr<std::atomic<int16_t>[]> np_corr_w;
    std::unique_ptr<std::atomic<int16_t>[]> np_corr_b;
    int16_t pawn_bg = -1238;

    SharedSearchState()
        : continuation_history(new std::atomic<int16_t>[CONT_HIST_ELEMS]),
          pawn_history(new std::atomic<int16_t>[PAWN_HIST_ELEMS]),
          pawn_dirty(new std::atomic<uint8_t>[size_t(ACTIVE_PAWN_HISTORY_SIZE)]),
          pawn_corr(new std::atomic<int16_t>[size_t(gen::CORRECTION_COLOR_SIZE)]),
          minor_corr(new std::atomic<int16_t>[size_t(gen::CORRECTION_COLOR_SIZE)]),
          np_corr_w(new std::atomic<int16_t>[size_t(gen::CORRECTION_HISTORY_SIZE)]),
          np_corr_b(new std::atomic<int16_t>[size_t(gen::CORRECTION_HISTORY_SIZE)]) {
        reset();
    }

    SharedSearchState(const SharedSearchState&) = delete;
    SharedSearchState& operator=(const SharedSearchState&) = delete;

    void reset() {
        for (size_t i = 0; i < CONT_HIST_ELEMS; ++i) rstore(continuation_history[i], int16_t(0));
        for (size_t i = 0; i < PAWN_HIST_ELEMS; ++i) rstore(pawn_history[i], PAWN_HIST_UNINIT);
        for (size_t i = 0; i < size_t(ACTIVE_PAWN_HISTORY_SIZE); ++i) rstore(pawn_dirty[i], uint8_t(0));
        for (size_t i = 0; i < size_t(gen::CORRECTION_COLOR_SIZE); ++i) rstore(pawn_corr[i], int16_t(0));
        for (size_t i = 0; i < size_t(gen::CORRECTION_COLOR_SIZE); ++i) rstore(minor_corr[i], int16_t(0));
        for (size_t i = 0; i < size_t(gen::CORRECTION_HISTORY_SIZE); ++i) rstore(np_corr_w[i], int16_t(0));
        for (size_t i = 0; i < size_t(gen::CORRECTION_HISTORY_SIZE); ++i) rstore(np_corr_b[i], int16_t(0));
        pawn_bg = -1238;
        stop_flag.store(false, std::memory_order_relaxed);
    }

    void age_shared_histories() {
        int32_t bg = pawn_bg;
        if (bg != 0) {
            bg = (bg + (bg < 0 ? 1 : 0)) >> 1;
            pawn_bg = int16_t(bg);
        }
        const int16_t bg_i16 = int16_t(bg);
        for (int pk = 0; pk < ACTIVE_PAWN_HISTORY_SIZE; ++pk) {
            if (!rload(pawn_dirty[pk])) continue;
            std::atomic<int16_t>* slot = pawn_history.get() + size_t(pk) * 768;
            bool any_diff = false;
            for (int i = 0; i < 768; ++i) {
                const int16_t raw = rload(slot[i]);
                if (raw == PAWN_HIST_UNINIT) continue;
                const int32_t v = raw;
                const int16_t nv = int16_t((v + (v < 0 ? 1 : 0)) >> 1);
                rstore(slot[i], nv);
                if (nv != bg_i16) any_diff = true;
            }
            if (!any_diff) {
                if (bg_i16 != 0) {
                    for (int i = 0; i < 768; ++i) rstore(slot[i], PAWN_HIST_UNINIT);
                }
                rstore(pawn_dirty[pk], uint8_t(0));
            }
        }
    }
};

struct alignas(64) SearchContext {
    EvalContext eval_ctx;
    SharedSearchState* shared = nullptr;
    std::unique_ptr<SharedSearchState> owned_shared;
    TranspositionTable* tt = nullptr;
    std::atomic<bool>* stop_flag = nullptr;

    // Cached direct pointers into SharedSearchState (zero extra indirection in hot loops)
    std::atomic<int16_t>* cont_hist = nullptr;
    std::atomic<int16_t>* pawn_hist = nullptr;
    std::atomic<uint8_t>* pawn_dirty = nullptr;
    std::atomic<int16_t>* pawn_corr = nullptr;
    std::atomic<int16_t>* minor_corr = nullptr;
    std::atomic<int16_t>* np_corr_w = nullptr;
    std::atomic<int16_t>* np_corr_b = nullptr;

    // Thread-private large history tables
    std::vector<int16_t> cont_corr;        // [12][64][12][64]
    std::vector<int16_t> low_ply_history;  // [5][4096]
    int16_t pawn_bg = -1238;

    // Thread-private fixed-size buffers
    Move killer_moves[MAX_PLY][2] = {};
    Move pv_table[MAX_PLY][MAX_PLY] = {};
    int32_t history_table[12][64] = {};
    int32_t butterfly_history[64][64] = {};
    int32_t capture_history[12][64][6] = {};
    Move counter_moves[12][64] = {};
    ExtMove moves_buffer[MAX_PLY][MAX_MOVES] = {};
    Move bad_captures[MAX_PLY][MAX_MOVES] = {};
    Move quiet_moves_tried[MAX_PLY][64] = {};
    int8_t quiet_pieces_tried[MAX_PLY][64] = {};
    Move capture_moves_tried[MAX_PLY][64] = {};
    int8_t capture_aggressor_tried[MAX_PLY][64] = {};
    int8_t capture_victim_tried[MAX_PLY][64] = {};
    int8_t capture_tosq_tried[MAX_PLY][64] = {};
    SearchStackEntry search_stack[MAX_PLY + 4];
    UndoEntry undo_stack[MAX_PLY + 4] = {};
    uint64_t ply_hashes[MAX_PLY + 4] = {};
    uint64_t game_history[1024] = {};
    int game_history_count = 0;
    Move last_iteration_pv[MAX_PLY] = {};
    int last_iteration_pv_len = 0;
    int32_t tune[TUNE_SIZE];

    uint64_t nodes_searched = 0;
    uint64_t node_limit = 0;
    uint64_t main_committed_nodes = 0;
    bool use_time_limit = false;
    int64_t end_time_ns = 0;
    uint8_t tt_generation = 0;
    int nmp_min_ply = 0;

    // Cross-thread node publication (cache-line isolated to prevent false sharing)
    alignas(64) std::atomic<uint64_t> published_nodes{0};
    const std::atomic<uint64_t>* helper_published[64] = {};
    int helper_published_count = 0;

    SearchContext()
        : owned_shared(std::make_unique<SharedSearchState>()),
          cont_corr(size_t(12) * 64 * 12 * 64, 0),
          low_ply_history(size_t(gen::LOW_PLY_HISTORY_SIZE) * gen::LOW_PLY_HISTORY_MOVE_SLOTS, 0) {
        std::memcpy(tune, gen::DEFAULT_SEARCH_TUNE, sizeof(tune));
        bind_shared(owned_shared.get());
    }

    explicit SearchContext(SharedSearchState* shared_ptr)
        : cont_corr(size_t(12) * 64 * 12 * 64, 0),
          low_ply_history(size_t(gen::LOW_PLY_HISTORY_SIZE) * gen::LOW_PLY_HISTORY_MOVE_SLOTS, 0) {
        std::memcpy(tune, gen::DEFAULT_SEARCH_TUNE, sizeof(tune));
        bind_shared(shared_ptr);
    }

    SearchContext(const SearchContext&) = delete;
    SearchContext& operator=(const SearchContext&) = delete;

    void bind_shared(SharedSearchState* s) {
        shared = s;
        if (s) {
            tt = s->tt;
            stop_flag = &s->stop_flag;
            cont_hist = s->continuation_history.get();
            pawn_hist = s->pawn_history.get();
            pawn_dirty = s->pawn_dirty.get();
            pawn_corr = s->pawn_corr.get();
            minor_corr = s->minor_corr.get();
            np_corr_w = s->np_corr_w.get();
            np_corr_b = s->np_corr_b.get();
            pawn_bg = s->pawn_bg;
        }
    }

    void reset(bool reset_shared = true) {
        std::memset(killer_moves, 0, sizeof(killer_moves));
        std::memset(pv_table, 0, sizeof(pv_table));
        std::memset(history_table, 0, sizeof(history_table));
        std::memset(butterfly_history, 0, sizeof(butterfly_history));
        std::memset(capture_history, 0, sizeof(capture_history));
        std::memset(counter_moves, 0, sizeof(counter_moves));
        std::memset(last_iteration_pv, 0, sizeof(last_iteration_pv));
        std::memset(ply_hashes, 0, sizeof(ply_hashes));
        std::memset(game_history, 0, sizeof(game_history));
        std::fill(cont_corr.begin(), cont_corr.end(), int16_t(0));
        std::fill(low_ply_history.begin(), low_ply_history.end(), int16_t(0));
        if (reset_shared && shared) {
            shared->reset();
        }
        pawn_bg = shared ? shared->pawn_bg : int16_t(-1238);
        for (auto& e : search_stack) e = SearchStackEntry{};
        last_iteration_pv_len = 0;
        nodes_searched = 0;
        main_committed_nodes = 0;
        published_nodes.store(0, std::memory_order_relaxed);
        helper_published_count = 0;
        game_history_count = 0;
        tt_generation = 0;
        nmp_min_ply = 0;
        eval_ctx.clear_tables();
        if (stop_flag) stop_flag->store(false, std::memory_order_relaxed);
    }

    void age_private_histories() {
        for (int i = 0; i < 12; ++i)
            for (int j = 0; j < 64; ++j)
                history_table[i][j] = int32_t((int64_t(history_table[i][j]) * gen::HISTORY_AGE_MAIN_NUM) / gen::HISTORY_AGE_MAIN_DEN);
        for (int i = 0; i < 64; ++i)
            for (int j = 0; j < 64; ++j)
                butterfly_history[i][j] = int32_t((int64_t(butterfly_history[i][j]) * gen::HISTORY_AGE_MAIN_NUM) / gen::HISTORY_AGE_MAIN_DEN);
        std::fill(low_ply_history.begin(), low_ply_history.end(), int16_t(gen::LOW_PLY_HISTORY_AGE_RESET));
    }

    void age_histories() {
        age_private_histories();
        if (shared) {
            shared->age_shared_histories();
            pawn_bg = shared->pawn_bg;
        }
    }
};
