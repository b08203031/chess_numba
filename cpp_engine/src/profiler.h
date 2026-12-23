// Opt-in RDTSC cycle profiler (enabled only when -DPROFILE_HOTSPOTS is defined; zero overhead otherwise).
#pragma once
#ifdef PROFILE_HOTSPOTS

#include <cstdint>
#include <cstdio>
#include <x86intrin.h>

enum ProfSlot : int {
    PROF_TOTAL_SEARCH = 0,
    PROF_EVAL_TOTAL,
    PROF_EVAL_CACHE_HIT,
    PROF_EVAL_CACHE_MISS,
    PROF_EVAL_PAWN,
    PROF_EVAL_MAT,
    PROF_EVAL_MOB,
    PROF_EVAL_THREATS,
    PROF_EVAL_KS,
    PROF_EVAL_PASSED,
    PROF_EVAL_COORD,
    PROF_TT_PROBE,
    PROF_TT_STORE,
    PROF_GEN_CAPS,
    PROF_GEN_QUIETS,
    PROF_GEN_EVASIONS,
    PROF_SCORE_QUIETS,
    PROF_SCORE_CAPS,
    PROF_SEE_GE,
    PROF_ENSURE_PIN_CHK,
    PROF_UPDATE_HIST,
    PROF_REP_CHECK,
    PROF_IN_CHECK,
    PROF_MAKE_MOVE,
    PROF_UNMAKE_MOVE,
    PROF_COUNT
};

struct ProfData {
    uint64_t cycles[PROF_COUNT] = {};
    uint64_t calls[PROF_COUNT] = {};
};

inline ProfData& prof_data() {
    static ProfData d;
    return d;
}

inline void prof_reset() {
    prof_data() = ProfData{};
}

struct ProfScope {
    int slot;
    uint64_t start;
    explicit ProfScope(int s) : slot(s), start(__rdtsc()) {}
    ~ProfScope() {
        ProfData& d = prof_data();
        d.cycles[slot] += __rdtsc() - start;
        ++d.calls[slot];
    }
};

inline void prof_report() {
    static constexpr const char* NAMES[PROF_COUNT] = {
        "total_search",
        "eval_total",
        "  eval_cache_hit",
        "  eval_cache_miss",
        "  eval_pawn",
        "  eval_mat",
        "  eval_mob",
        "  eval_threats",
        "  eval_ks",
        "  eval_passed",
        "  eval_coord",
        "tt_probe",
        "tt_store",
        "gen_caps",
        "gen_quiets",
        "gen_evasions",
        "score_quiets",
        "score_caps",
        "see_ge",
        "ensure_pin_chk",
        "update_hist",
        "rep_check",
        "in_check",
        "make_move",
        "unmake_move",
    };
    const ProfData& d = prof_data();
    const double tot = d.cycles[PROF_TOTAL_SEARCH] > 0 ? double(d.cycles[PROF_TOTAL_SEARCH]) : 1.0;
    std::printf("\n=== HOTSPOT PROFILE (RDTSC inclusive cycles; single-thread) ===\n");
    std::printf("%-18s %12s %8s %14s %10s\n", "Subsystem", "Calls", "%Total", "Cycles", "Cyc/Call");
    for (int i = 0; i < PROF_COUNT; ++i) {
        if (d.calls[i] == 0) continue;
        std::printf("%-18s %12llu %7.2f%% %14llu %10.1f\n",
                    NAMES[i],
                    (unsigned long long)d.calls[i],
                    100.0 * double(d.cycles[i]) / tot,
                    (unsigned long long)d.cycles[i],
                    double(d.cycles[i]) / double(d.calls[i]));
    }
}

#define PROF_CAT2(a, b) a##b
#define PROF_CAT(a, b) PROF_CAT2(a, b)
#define PROF_SCOPE(slot) ProfScope PROF_CAT(_ps_, __LINE__)(slot)
#define PROF_COUNT_HIT(slot) (++prof_data().calls[slot])
#define PROF_RESET() prof_reset()
#define PROF_REPORT() prof_report()

#else
#define PROF_SCOPE(slot) ((void)0)
#define PROF_COUNT_HIT(slot) ((void)0)
#define PROF_RESET() ((void)0)
#define PROF_REPORT() ((void)0)
#endif
