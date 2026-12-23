// Persistent stdin/stdout self-play worker for C++-accelerated SPSA and SPRT matching.
#pragma once

int run_match_worker(int tt_mb = 16, int threads = 1);
