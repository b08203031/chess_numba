"""Simple UCI search time allocation helpers."""


def calculate_search_time(wtime_ms, btime_ms, winc_ms, binc_ms, movestogo, side_to_move):
    """Compute optimum and maximum search times in milliseconds for the side to move."""
    time_remaining_ms = wtime_ms if side_to_move == 0 else btime_ms
    increment_ms = winc_ms if side_to_move == 0 else binc_ms
    if movestogo is None or movestogo == 0:
        movestogo = 30

    optimum_time = (time_remaining_ms / movestogo) + (increment_ms * 0.8)
    maximum_time = optimum_time * 4
    if maximum_time >= time_remaining_ms:
        maximum_time = max(10, time_remaining_ms - 500)
    optimum_time = min(optimum_time, maximum_time)

    return {
        'optimum_time': int(optimum_time),
        'maximum_time': int(maximum_time),
    }
