// UCI time allocation helper (port of chess_engine/classical/time_manager.py).
#pragma once
#include <algorithm>

struct TimeAllocation {
    int optimum_ms;
    int maximum_ms;
};

inline TimeAllocation calculate_search_time(int wtime_ms, int btime_ms, int winc_ms, int binc_ms,
                                            int movestogo, int side_to_move) {
    const int time_remaining = side_to_move == 0 ? wtime_ms : btime_ms;
    const int increment = side_to_move == 0 ? winc_ms : binc_ms;
    if (movestogo <= 0) movestogo = 30;

    double optimum = (double(time_remaining) / movestogo) + (increment * 0.8);
    double maximum = optimum * 4.0;
    if (maximum >= time_remaining) maximum = double(std::max(10, time_remaining - 500));
    if (optimum > maximum) optimum = maximum;
    return {int(optimum), int(maximum)};
}
