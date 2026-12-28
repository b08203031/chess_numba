// SharedSearchState (SF19 SharedHistories + TT + stop_flag) and thread-private SearchContext.
#pragma once
#include <algorithm>
#include <atomic>
#include <cstring>
#include <memory>
#include <new>
#include <vector>

#include "eval.h"
#include "nnue.h"
#include "position.h"
#include "search_tune.h"
#include "tables_generated.h"
#include "tt.h"
#include "types.h"

constexpr int32_t ACTIVE_PAWN_HISTORY_SIZE = 512;
constexpr int32_t ACTIVE_PAWN_HISTORY_MASK = ACTIVE_PAWN_HISTORY_SIZE - 1;
constexpr size_t CONT_HIST_ELEMS = size_t(12) * 64 * 12 * 64;
constexpr size_t CONT_CORR_ELEMS = size_t(2) * 384 * 384;
constexpr size_t PAWN_HIST_ELEMS = size_t(ACTIVE_PAWN_HISTORY_SIZE) * 12 * 64;
constexpr size_t MOVES_STACK_SIZE = size_t(MAX_PLY + 8) * size_t(MAX_MOVES);
constexpr int16_t PAWN_HIST_INITIAL_BG = -1238;

template <bool SMP, typename T>
inline T hload(const T* p) {
    if constexpr (SMP) return __atomic_load_n(p, __ATOMIC_RELAXED);
    else return *p;
}

template <bool SMP, typename T>
inline void hstore(T* p, T v) {
    if constexpr (SMP) __atomic_store_n(p, v, __ATOMIC_RELAXED);
    else *p = v;
}

template <int K>
inline constexpr int64_t trunc_div_pow2_const(int64_t x) {
    static_assert(K > 0 && K < 63, "shift out of range");
    const int64_t mask = (1LL << K) - 1LL;
    return (x + ((x >> 63) & mask)) >> K;
}

// Exact truncating-toward-0 signed division by constant d in [2, INT32_MAX]
// for ALL int64_t dividends (including INT64_MIN). Falls back when shift == 0xFFFFFFFFu.
struct FastDiv64 {
    uint64_t mult = 0;
    uint32_t shift = 0xFFFFFFFFu;
    uint32_t pad = 0;

    static constexpr FastDiv64 make(int64_t d) {
        FastDiv64 fd{};
        if (d >= 2 && d <= 2147483647LL) {
            const uint64_t du = uint64_t(d);
            const uint32_t l = uint32_t(64 - __builtin_clzll(du - 1ULL));
            const __uint128_t one = __uint128_t(1) << (63 + l);
            fd.mult = uint64_t((one + du - 1ULL) / du);
            fd.shift = l - 1u;
        }
        return fd;
    }

    inline bool valid() const { return shift != 0xFFFFFFFFu; }

    inline int64_t apply(int64_t n) const {
        const uint64_t s = n < 0 ? ~uint64_t(0) : uint64_t(0);
        const uint64_t u = (uint64_t(n) ^ s) - s;
        const uint64_t q = uint64_t((__uint128_t(u) * mult) >> 64) >> shift;
        return int64_t((q ^ s) - s);
    }
};
static_assert(sizeof(FastDiv64) == 16, "FastDiv64 must be 16 bytes");

template <typename T>
struct AlignedArrayDeleter {
    void operator()(T* p) const noexcept {
        if (p) ::operator delete(p, std::align_val_t{64});
    }
};

template <typename T>
inline std::unique_ptr<T[], AlignedArrayDeleter<T>> make_aligned_array(size_t count) {
    void* mem = ::operator new(count * sizeof(T), std::align_val_t{64});
    return std::unique_ptr<T[], AlignedArrayDeleter<T>>(static_cast<T*>(mem));
}

struct alignas(32) SearchStackEntry {
    uint64_t ply_hash = 0;
    int32_t static_eval = 0;
    int32_t reduction = 0;
    int32_t cutoff_cnt = 0;
    int32_t move_count = 0;
    Move move = 0;
    int8_t piece = -1;
    int8_t captured_piece = -1;
    bool tt_hit = false;
    bool move_is_capture = false;
    bool tt_pv = false;
    uint8_t pad = 0;
};
static_assert(sizeof(SearchStackEntry) == 32, "SearchStackEntry must be 32 bytes");

enum MpStage : int16_t {
    MP_TT_MOVE = 0,
    MP_GEN_CAPTURES = 1,
    MP_GOOD_CAPTURES = 2,
    MP_KILLER_1 = 3,
    MP_KILLER_2 = 4,
    MP_COUNTER_MOVE = 5,
    MP_GEN_QUIETS = 6,
    MP_GOOD_QUIETS = 7,
    MP_BAD_CAPTURES = 8,
    MP_BAD_QUIETS = 9,
    MP_DONE = 10,
};

struct NodeState {
    Bitboard pinned_w = 0, pinned_b = 0;
    uint64_t pawn_key_idx = 0;
    Bitboard evasion_targets = 0;
    Bitboard their_king_bb;
    Bitboard blockers_for_their_king;
    Bitboard check_sq[5];  // P, N, B, R, Q (uninitialized until their_check_ready)
    Move tt_move = 0, excluded_move = 0, killer_1 = 0, killer_2 = 0, counter_move = 0;
    int16_t mp_stage = 0;
    int16_t mp_current_idx = 0;
    int16_t mp_captures_end = 0;
    int16_t mp_quiets_end = 0;
    int16_t mp_good_start = 0;
    int16_t mp_good_end = 0;
    int16_t mp_bad_captures_count = 0;
    int16_t mp_bad_captures_idx = 0;
    int16_t tt_depth = 0, halfmove = 0, depth = 0, side_non_pawn_count = 0;
    int8_t side = 0, their_king_sq = 0, checker_cnt = 0;
    bool in_check = false, is_pv = false, cut_node = false;
    bool tt_pv = false, improving = false, is_exclusion = false;
    bool our_pin_ready = false, their_pin_ready = false, their_check_ready = false, their_blk_ready = false;
    int32_t tt_score_raw = 0, static_score = 0, raw_static_eval = 0;
    int32_t tt_refined_eval = 0, dissonance = 0, orig_alpha = 0, alpha = 0;
};

struct SharedSearchState {
    TranspositionTable* tt = nullptr;
    std::atomic<bool> stop_flag{false};

    std::unique_ptr<int16_t[], AlignedArrayDeleter<int16_t>> continuation_history;
    std::unique_ptr<int16_t[], AlignedArrayDeleter<int16_t>> pawn_history;
    std::unique_ptr<int16_t[], AlignedArrayDeleter<int16_t>> cont_corr;
    std::unique_ptr<int16_t[], AlignedArrayDeleter<int16_t>> pawn_corr;
    std::unique_ptr<int16_t[], AlignedArrayDeleter<int16_t>> minor_corr;
    std::unique_ptr<int16_t[], AlignedArrayDeleter<int16_t>> np_corr_w;
    std::unique_ptr<int16_t[], AlignedArrayDeleter<int16_t>> np_corr_b;

    SharedSearchState()
        : continuation_history(make_aligned_array<int16_t>(CONT_HIST_ELEMS)),
          pawn_history(make_aligned_array<int16_t>(PAWN_HIST_ELEMS)),
          cont_corr(make_aligned_array<int16_t>(CONT_CORR_ELEMS)),
          pawn_corr(make_aligned_array<int16_t>(size_t(gen::CORRECTION_COLOR_SIZE))),
          minor_corr(make_aligned_array<int16_t>(size_t(gen::CORRECTION_COLOR_SIZE))),
          np_corr_w(make_aligned_array<int16_t>(size_t(gen::CORRECTION_HISTORY_SIZE))),
          np_corr_b(make_aligned_array<int16_t>(size_t(gen::CORRECTION_HISTORY_SIZE))) {
        reset();
    }

    SharedSearchState(const SharedSearchState&) = delete;
    SharedSearchState& operator=(const SharedSearchState&) = delete;

    void reset() {
        std::memset(continuation_history.get(), 0, CONT_HIST_ELEMS * sizeof(int16_t));
        std::fill_n(pawn_history.get(), PAWN_HIST_ELEMS, PAWN_HIST_INITIAL_BG);
        std::memset(cont_corr.get(), 0, CONT_CORR_ELEMS * sizeof(int16_t));
        std::memset(pawn_corr.get(), 0, size_t(gen::CORRECTION_COLOR_SIZE) * sizeof(int16_t));
        std::memset(minor_corr.get(), 0, size_t(gen::CORRECTION_COLOR_SIZE) * sizeof(int16_t));
        std::memset(np_corr_w.get(), 0, size_t(gen::CORRECTION_HISTORY_SIZE) * sizeof(int16_t));
        std::memset(np_corr_b.get(), 0, size_t(gen::CORRECTION_HISTORY_SIZE) * sizeof(int16_t));
        stop_flag.store(false, std::memory_order_relaxed);
    }

    void age_shared_histories() {
        int16_t* ph = pawn_history.get();
        for (size_t i = 0; i < PAWN_HIST_ELEMS; ++i) {
            const int32_t v = ph[i];
            ph[i] = int16_t((v + (v < 0 ? 1 : 0)) >> 1);
        }
    }
};

struct alignas(64) SearchContext {
    // Cache lines 0-1: hottest pointers & scalars (compact disp8 addressing from &ctx)
    TranspositionTable* tt = nullptr;
    std::atomic<bool>* stop_flag = nullptr;
    std::unique_ptr<NnueState> nnue_state;
    uint64_t nodes_searched = 0;
    uint64_t q_nodes = 0;
    uint64_t tt_hits = 0;
    uint64_t node_limit = 0;
    uint64_t main_committed_nodes = 0;
    int64_t end_time_ns = 0;
    bool use_time_limit = false;
    uint8_t tt_generation = 0;
    Move root_best_move = 0;
    int nmp_min_ply = 0;

    // Cached direct pointers into SharedSearchState
    int16_t* cont_hist = nullptr;
    int16_t* pawn_hist = nullptr;
    int16_t* cont_corr_ptr = nullptr;
    int16_t* pawn_corr = nullptr;
    int16_t* minor_corr = nullptr;
    int16_t* np_corr_w = nullptr;
    int16_t* np_corr_b = nullptr;

    int game_history_count = 0;
    int root_excluded_count = 0;
    int last_iteration_pv_len = 0;
    bool hce_tables_dirty = false;
    FastDiv64 nmp_r_div;
    FastDiv64 nmp_eval_div;

    SharedSearchState* shared = nullptr;
    std::unique_ptr<SharedSearchState> owned_shared;
    std::unique_ptr<ExtMove[]> moves_stack;

    int32_t tune[TUNE_SIZE];
    uint32_t lmr_dyn_mul[MAX_PLY];
    int32_t lmp_limit[2][MAX_PLY];
    alignas(64) int16_t lmr_table[2][64][64];

    // Thread-private hot buffers (L1D/L2 working set: unified main_history[2][4096] = 16 KiB)
    Move killer_moves[MAX_PLY][2] = {};
    int16_t main_history[2][4096] = {};        // bound +/-16384 (16.0 KiB, [side][move & 0x0FFFu])
    int16_t capture_history[12][64][6] = {};   // bound +/-10240 (9.0 KiB)
    Move counter_moves[12][64] = {};
    SearchStackEntry search_stack[MAX_PLY + 4];
    int16_t* cont_hist_ptrs[MAX_PLY + 4] = {};
    int16_t* cont_corr_ptrs[MAX_PLY + 4] = {};
    UndoEntry undo_stack[MAX_PLY + 4] = {};
    uint64_t ply_hashes[MAX_PLY + 4] = {};
    alignas(64) int16_t low_ply_history[gen::LOW_PLY_HISTORY_SIZE][gen::LOW_PLY_HISTORY_MOVE_SLOTS] = {};
    Move pv_table[MAX_PLY][MAX_PLY] = {};
    uint64_t game_history[1024] = {};
    Move last_iteration_pv[MAX_PLY] = {};
    Move root_excluded_moves[MAX_MOVES] = {};

    // Cold in NNUE mode (tables lazy-allocated on first HCE evaluate)
    EvalContext eval_ctx;

    // Cross-thread node publication (cache-line isolated to prevent false sharing)
    int16_t raw_static_stack[MAX_PLY];
    alignas(64) std::atomic<uint64_t> published_nodes{0};
    const std::atomic<uint64_t>* helper_published[64] = {};
    int helper_published_count = 0;

    inline bool nnue_active() const noexcept { return nnue_state != nullptr; }

    inline bool is_root_excluded(Move m) const noexcept {
        for (int i = 0; i < root_excluded_count; ++i)
            if (root_excluded_moves[i] == m) return true;
        return false;
    }

    void set_nnue(std::shared_ptr<const NnueNetwork> net, bool enable) {
        if (enable && net) {
            if (!nnue_state) nnue_state = std::make_unique<NnueState>(std::move(net));
            else nnue_state->set_network(std::move(net));
        } else {
            nnue_state.reset();
            if (hce_tables_dirty) {
                eval_ctx.clear_tables();
                hce_tables_dirty = false;
            }
        }
    }

    inline void set_stack_move(int ply, Move m, int8_t pc) noexcept {
        search_stack[ply].move = m;
        search_stack[ply].piece = pc;
        if (m != 0 && pc >= 0) {
            const int to_sq = move_to(m);
            cont_hist_ptrs[ply] = cont_hist + size_t((pc << 6) | to_sq) * 768ULL;
            const int pc_side = pc >= 6 ? 1 : 0;
            const int pc_rel = pc >= 6 ? pc - 6 : pc;
            cont_corr_ptrs[ply] = cont_corr_ptr + (size_t(pc_side) * 384ULL + size_t((pc_rel << 6) | to_sq)) * 384ULL;
        } else {
            cont_hist_ptrs[ply] = nullptr;
            cont_corr_ptrs[ply] = nullptr;
        }
    }

    inline void restore_stack_move(int ply, Move m, int8_t pc, int16_t* ch_ptr, int16_t* cc_ptr) noexcept {
        search_stack[ply].move = m;
        search_stack[ply].piece = pc;
        cont_hist_ptrs[ply] = ch_ptr;
        cont_corr_ptrs[ply] = cc_ptr;
    }

    inline void clear_stack_moves() noexcept {
        for (int i = 0; i < MAX_PLY + 4; ++i) {
            search_stack[i].move = 0;
            search_stack[i].piece = -1;
            cont_hist_ptrs[i] = nullptr;
            cont_corr_ptrs[i] = nullptr;
        }
        std::fill_n(raw_static_stack, MAX_PLY, TT_EVAL_NONE);
    }

    SearchContext()
        : owned_shared(std::make_unique<SharedSearchState>()),
          moves_stack(std::make_unique<ExtMove[]>(MOVES_STACK_SIZE)) {
        std::memcpy(tune, gen::DEFAULT_SEARCH_TUNE, sizeof(tune));
        rebuild_fast_divs();
        bind_shared(owned_shared.get());
    }

    explicit SearchContext(SharedSearchState* shared_ptr)
        : moves_stack(std::make_unique<ExtMove[]>(MOVES_STACK_SIZE)) {
        std::memcpy(tune, gen::DEFAULT_SEARCH_TUNE, sizeof(tune));
        rebuild_fast_divs();
        bind_shared(shared_ptr);
    }

    void rebuild_fast_divs() {
        const int64_t step = int64_t(tune[TUNE_LMR_DIV_STEP]);
        const int64_t lmp_scale = int64_t(tune[TUNE_LMP_SCALE]);
        for (int d = 0; d < MAX_PLY; ++d) {
            const int64_t extra = d > gen::LMR_DIVISOR_MIN_DEPTH ? int64_t(d - gen::LMR_DIVISOR_MIN_DEPTH) : 0;
            const int64_t dyn_div = int64_t(gen::LMR_STAT_SCORE_DIV) + extra * step;
            lmr_dyn_mul[d] = (dyn_div >= 1025 && dyn_div <= 200000)
                                 ? uint32_t(((1ULL << 42) + uint64_t(dyn_div) - 1ULL) / uint64_t(dyn_div))
                                 : 0u;
            const int32_t raw = gen::LMP_MOVE_COUNT[d];
            lmp_limit[0][d] = std::max(int32_t(floor_div_const<100>(int64_t(raw >> 1) * lmp_scale)), gen::LMP_MIN_LIMIT);
            lmp_limit[1][d] = std::max(int32_t(floor_div_const<100>(int64_t(raw) * lmp_scale)), gen::LMP_MIN_LIMIT);
        }
        const int32_t table_scale_pct = tune[TUNE_LMR_TABLE_SCALE];
        const int32_t not_imp_num = tune[TUNE_LMR_NOT_IMP];
        for (int d = 0; d < 64; ++d) {
            lmr_table[0][d][0] = 0;
            lmr_table[1][d][0] = 0;
            if (d == 0) {
                for (int mc = 1; mc < 64; ++mc) {
                    lmr_table[0][0][mc] = 0;
                    lmr_table[1][0][mc] = 0;
                }
                continue;
            }
            const int64_t rd = int64_t(gen::REDUCTIONS[d]);
            for (int mc = 1; mc < 64; ++mc) {
                int64_t r_scale = rd * int64_t(gen::REDUCTIONS[mc]);
                if (table_scale_pct != 100) r_scale = floor_div_const<100>(r_scale * table_scale_pct);
                const int64_t r_imp = r_scale + gen::LMR_REDUCTION_BASE_ADD;
                const int64_t r_not_imp = r_imp + floor_div_const<gen::LMR_NOT_IMP_DEN>(r_scale * not_imp_num);
                lmr_table[0][d][mc] = int16_t(std::min<int64_t>(std::max<int64_t>(r_not_imp, -32767), 32767));
                lmr_table[1][d][mc] = int16_t(std::min<int64_t>(std::max<int64_t>(r_imp, -32767), 32767));
            }
        }
        nmp_r_div = FastDiv64::make(int64_t(tune[TUNE_NMP_R_DIV]));
        nmp_eval_div = FastDiv64::make(int64_t(tune[TUNE_NMP_EVAL_DIV]));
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
            cont_corr_ptr = s->cont_corr.get();
            pawn_corr = s->pawn_corr.get();
            minor_corr = s->minor_corr.get();
            np_corr_w = s->np_corr_w.get();
            np_corr_b = s->np_corr_b.get();
        }
        std::memset(cont_hist_ptrs, 0, sizeof(cont_hist_ptrs));
        std::memset(cont_corr_ptrs, 0, sizeof(cont_corr_ptrs));
        std::fill_n(raw_static_stack, MAX_PLY, TT_EVAL_NONE);
    }

    void reset(bool reset_shared = true) {
        std::memset(killer_moves, 0, sizeof(killer_moves));
        std::memset(pv_table, 0, sizeof(pv_table));
        std::memset(main_history, 0, sizeof(main_history));
        std::memset(capture_history, 0, sizeof(capture_history));
        std::memset(counter_moves, 0, sizeof(counter_moves));
        std::memset(last_iteration_pv, 0, sizeof(last_iteration_pv));
        std::memset(ply_hashes, 0, sizeof(ply_hashes));
        std::memset(game_history, 0, sizeof(game_history));
        std::memset(low_ply_history, 0, sizeof(low_ply_history));
        if (reset_shared && shared) {
            shared->reset();
        }
        for (auto& e : search_stack) e = SearchStackEntry{};
        std::memset(cont_hist_ptrs, 0, sizeof(cont_hist_ptrs));
        std::memset(cont_corr_ptrs, 0, sizeof(cont_corr_ptrs));
        std::fill_n(raw_static_stack, MAX_PLY, TT_EVAL_NONE);
        last_iteration_pv_len = 0;
        root_excluded_count = 0;
        nodes_searched = 0;
        q_nodes = 0;
        tt_hits = 0;
        root_best_move = 0;
        main_committed_nodes = 0;
        published_nodes.store(0, std::memory_order_relaxed);
        helper_published_count = 0;
        game_history_count = 0;
        tt_generation = 0;
        nmp_min_ply = 0;
        if (nnue_state) {
            hce_tables_dirty = true;
            nnue_state->invalidate_all();
        } else {
            eval_ctx.clear_tables();
            hce_tables_dirty = false;
        }
        if (stop_flag) stop_flag->store(false, std::memory_order_relaxed);
    }

    void age_private_histories() {
        static_assert(gen::HISTORY_AGE_MAIN_DEN == 1024, "expected 1024");
        for (int c = 0; c < 2; ++c)
            for (int i = 0; i < 4096; ++i)
                main_history[c][i] = int16_t(trunc_div_pow2_const<10>(int64_t(main_history[c][i]) * gen::HISTORY_AGE_MAIN_NUM));
        static_assert(gen::LOW_PLY_HISTORY_AGE_RESET == 0, "expected 0 reset");
        std::memset(low_ply_history, 0, sizeof(low_ply_history));
    }

    void age_histories() {
        age_private_histories();
        if (shared) {
            shared->age_shared_histories();
        }
    }
};
