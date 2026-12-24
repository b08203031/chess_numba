// Specialized endgames & scale factors (port of chess_engine/classical/endgame.py).
#pragma once
#include "position.h"

void endgame_init();

bool kpk_bitbase_probe(int wksq, int psq, int bksq, int us);

[[gnu::noinline]] bool evaluate_special_endgame(const Position& pos,
                              int32_t pawn_mg, int32_t knight_mg, int32_t bishop_mg,
                              int32_t rook_mg, int32_t queen_mg,
                              int32_t pawn_eg, int32_t knight_eg, int32_t bishop_eg,
                              int32_t rook_eg, int32_t queen_eg,
                              int32_t& score_out);

[[gnu::noinline]] int32_t get_endgame_scale_factor(const Position& pos, int32_t eg_score,
                                 int32_t wp, int32_t wn, int32_t wb, int32_t wr, int32_t wq,
                                 int32_t bp, int32_t bn, int32_t bb, int32_t br, int32_t bq,
                                 int wk_sq, int bk_sq);
