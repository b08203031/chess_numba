// Move generation (port of chess_engine/classical/move_generator.py).
// Every generator emits moves in exactly the same order as the Python version,
// so search move ordering ties stay identical after the port.
#pragma once
#include "position.h"

bool is_square_attacked(const Position& pos, int sq, int attacker);
bool is_square_attacked_occ(const Position& pos, int sq, Bitboard occ, int attacker);
bool in_check(const Position& pos);
Bitboard pinned_pieces(const Position& pos, int side);
Bitboard blockers_for_king(const Position& pos, int king_side, Bitboard& pinners);
void pinned_and_blockers_for_king(const Position& pos, int king_side, Bitboard& pinned_out, Bitboard& blockers_out);
bool is_pseudo_legal(const Position& pos, Move m);
bool has_sufficient_material_slow(const Position& pos);
inline bool has_sufficient_material(const Position& pos) {
    const Bitboard* pb = pos.pieces;
    if (__builtin_expect((pb[0] | pb[3] | pb[4] | pb[6] | pb[9] | pb[10]) != 0, 1)) return true;
    return has_sufficient_material_slow(pos);
}

int generate_pseudo_legal(const Position& pos, Move* list);
int generate_evasions(const Position& pos, Move* list);
int generate_evasions(const Position& pos, ExtMove* list);
int generate_evasion_captures(const Position& pos, ExtMove* list, int checker_count, Bitboard evasion_targets);
int generate_evasion_quiets(const Position& pos, ExtMove* list, int start_idx, int checker_count,
                            Bitboard evasion_targets);
int generate_quiets(const Position& pos, ExtMove* list, int start_idx);
int generate_captures(const Position& pos, ExtMove* list);
int generate_legal(Position& pos, Move* list);
