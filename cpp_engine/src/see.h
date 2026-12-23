// Static Exchange Evaluation (port of chess_engine/classical/see.py).
#pragma once
#include "position.h"

int32_t see(const Position& pos, int from_sq, int to_sq, Bitboard pinned_w, Bitboard pinned_b,
            int attacker_type = -1, int victim_type = -1, int promo_type = QUEEN);

bool see_ge(const Position& pos, int from_sq, int to_sq, int threshold, Bitboard pinned_w, Bitboard pinned_b,
            int attacker_type = -1, int victim_type = -1, int promo_type = QUEEN);
