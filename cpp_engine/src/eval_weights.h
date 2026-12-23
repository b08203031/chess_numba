// Runtime HCE weight slot indices (exact mirror of tune_eval_match/eval_weights.py).
#pragma once

constexpr int EW_SIZE = 128;

// G4 (0..12)
constexpr int EW_TEMPO_BONUS = 0;
constexpr int EW_SAFE_CHECK_QUEEN = 1;
constexpr int EW_SAFE_CHECK_ROOK = 2;
constexpr int EW_SAFE_CHECK_BISHOP = 3;
constexpr int EW_SAFE_CHECK_KNIGHT = 4;
constexpr int EW_KING_DANGER_WEAK_SQ = 5;
constexpr int EW_KING_DANGER_UNSAFE_CHECK = 6;
constexpr int EW_KING_DANGER_BLOCKERS = 7;
constexpr int EW_KING_DANGER_ATTACK_ON_KING_SQ = 8;
constexpr int EW_KING_DANGER_NO_QUEEN = 9;
constexpr int EW_KING_DANGER_KNIGHT_DEF = 10;
constexpr int EW_KING_DANGER_OFFSET = 11;
constexpr int EW_KING_DANGER_THRESHOLD = 12;

// A1+A2+A3 (13..25)
constexpr int EW_KING_FLANK_ATTACK_NUM = 13;
constexpr int EW_KING_FLANK_DEFENSE_MULT = 14;
constexpr int EW_KING_SHELTER_FEEDBACK_NUM = 15;
constexpr int EW_PAWNLESS_FLANK_MG = 16;
constexpr int EW_PAWNLESS_FLANK_EG = 17;
constexpr int EW_FLANK_ATTACKS_MG = 18;
constexpr int EW_KING_DANGER_OUT_MG_NUM = 19;
constexpr int EW_KING_DANGER_OUT_EG_NUM = 20;
constexpr int EW_EG_SAFETY_SCALE = 21;
constexpr int EW_SHELTER_BASE_MG = 22;
constexpr int EW_SHELTER_BASE_EG = 23;
constexpr int EW_BLOCKED_STORM = 24;
constexpr int EW_BLOCKED_STORM_EG = 25;

// Passed scalars (26..35)
constexpr int EW_PASSED_PATH_SAFE_NONE = 26;
constexpr int EW_PASSED_PATH_SAFE_EDGE = 27;
constexpr int EW_PASSED_PATH_SAFE_BLOCK = 28;
constexpr int EW_PASSED_PATH_SUPPORT = 29;
constexpr int EW_PASSED_DYNAMICS_MULT = 30;
constexpr int EW_PASSED_DYNAMICS_OFFSET = 31;
constexpr int EW_KING_PROX_ENEMY_MULT = 32;
constexpr int EW_KING_PROX_FRIENDLY_MULT = 33;
constexpr int EW_PASSED_FILE_BONUS_MG = 34;
constexpr int EW_PASSED_FILE_BONUS_EG = 35;

// Material N/B/R/Q MG+EG (36..43)
constexpr int EW_MAT_N_MG = 36;
constexpr int EW_MAT_N_EG = 37;
constexpr int EW_MAT_B_MG = 38;
constexpr int EW_MAT_B_EG = 39;
constexpr int EW_MAT_R_MG = 40;
constexpr int EW_MAT_R_EG = 41;
constexpr int EW_MAT_Q_MG = 42;
constexpr int EW_MAT_Q_EG = 43;

// Imbalance scales (44..45)
constexpr int EW_IMBALANCE_SCALE_MG = 44;
constexpr int EW_IMBALANCE_SCALE_EG = 45;

// Passed rank bonus MG/EG for ranks 3..6 (46..53)
constexpr int EW_PASS_R3_MG = 46;
constexpr int EW_PASS_R3_EG = 47;
constexpr int EW_PASS_R4_MG = 48;
constexpr int EW_PASS_R4_EG = 49;
constexpr int EW_PASS_R5_MG = 50;
constexpr int EW_PASS_R5_EG = 51;
constexpr int EW_PASS_R6_MG = 52;
constexpr int EW_PASS_R6_EG = 53;

// Extended King Safety, Space, Imbalance Divisor (54..63)
constexpr int EW_KING_ATTACK_WEIGHT_N = 54;
constexpr int EW_KING_ATTACK_WEIGHT_B = 55;
constexpr int EW_KING_ATTACK_WEIGHT_R = 56;
constexpr int EW_KING_ATTACK_WEIGHT_Q = 57;
constexpr int EW_KING_DANGER_NO_QUEEN_ROOKLESS = 58;
constexpr int EW_FLANK_ATTACKS_EG = 59;
constexpr int EW_SPACE_THRESHOLD = 60;
constexpr int EW_SPACE_BONUS_DIVISOR = 61;
constexpr int EW_SPACE_SCALE_DIVISOR = 62;
constexpr int EW_IMBALANCE_DIVISOR = 63;

// Threats (64..97)
constexpr int EW_THREAT_SAFE_PAWN_MG = 64;
constexpr int EW_THREAT_SAFE_PAWN_EG = 65;
constexpr int EW_THREAT_KNIGHT_ON_QUEEN_MG = 66;
constexpr int EW_THREAT_KNIGHT_ON_QUEEN_EG = 67;
constexpr int EW_THREAT_SLIDER_ON_QUEEN_MG = 68;
constexpr int EW_THREAT_SLIDER_ON_QUEEN_EG = 69;
constexpr int EW_THREAT_BY_MINOR_BASE = 70;
constexpr int EW_THREAT_BY_ROOK_BASE = 80;
constexpr int EW_THREAT_BY_KING_MG = 90;
constexpr int EW_THREAT_BY_KING_EG = 91;
constexpr int EW_THREAT_HANGING_MG = 92;
constexpr int EW_THREAT_HANGING_EG = 93;
constexpr int EW_THREAT_RESTRICTED_PIECE_MG = 94;
constexpr int EW_THREAT_RESTRICTED_PIECE_EG = 95;
constexpr int EW_THREAT_PAWN_PUSH_MG = 96;
constexpr int EW_THREAT_PAWN_PUSH_EG = 97;

// Endgame scalar & Pieces / Coordination / Initiative (98..127)
constexpr int EW_UNSTOPPABLE_PAWN_BONUS = 98;
constexpr int EW_KING_PROTECTOR_MG = 99;
constexpr int EW_KING_PROTECTOR_EG = 100;
constexpr int EW_MINOR_BEHIND_PAWN_MG = 101;
constexpr int EW_MINOR_BEHIND_PAWN_EG = 102;
constexpr int EW_BISHOP_PAWNS_PENALTY_MG = 103;
constexpr int EW_BISHOP_PAWNS_PENALTY_EG = 104;
constexpr int EW_LONG_DIAGONAL_BISHOP_MG = 105;
constexpr int EW_LONG_DIAGONAL_BISHOP_EG = 106;
constexpr int EW_TRAPPED_ROOK_MG = 107;
constexpr int EW_TRAPPED_ROOK_EG = 108;
constexpr int EW_ROOK_ON_QUEEN_FILE_MG = 109;
constexpr int EW_ROOK_ON_QUEEN_FILE_EG = 110;
constexpr int EW_WEAK_QUEEN_MG = 111;
constexpr int EW_WEAK_QUEEN_EG = 112;
constexpr int EW_REACHABLE_OUTPOST_MG = 113;
constexpr int EW_REACHABLE_OUTPOST_EG = 114;
constexpr int EW_BISHOP_PAIR_BONUS_MG = 115;
constexpr int EW_BISHOP_PAIR_BONUS_EG = 116;
constexpr int EW_BISHOP_PAIR_PAWN_SCALE_MG = 117;
constexpr int EW_BISHOP_PAIR_PAWN_SCALE_EG = 118;
constexpr int EW_ROOK_ON_SEMI_OPEN_MG = 119;
constexpr int EW_ROOK_ON_SEMI_OPEN_EG = 120;
constexpr int EW_ROOK_ON_OPEN_MG = 121;
constexpr int EW_ROOK_ON_OPEN_EG = 122;
constexpr int EW_KING_PAWN_DIST_PENALTY_EG = 123;
constexpr int EW_INITIATIVE_OFFSET_MG = 124;
constexpr int EW_INITIATIVE_OFFSET_EG = 125;
constexpr int EW_INITIATIVE_PASSED_WEIGHT_EG = 126;
constexpr int EW_INITIATIVE_PAWN_WEIGHT_EG = 127;
