// Classical HCE Candidate v10 (v10_core_only) -DUSE_HCE_CANDIDATE.
// Final Large-Sample Offline CUDA Joint Optimization (10.1M zero-leakage positions:
// 9.0M dataset_epd_wdl_20m train + 1.09M disjoint real-game val_pgn). Freezes KING_DANGER,
// IMBALANCE_QUADRATIC, PASSED_PATH, SPACE, and TEMPO for the upcoming Match-SPSA phase.
#pragma once

namespace hce_redesign_detail {
inline constexpr uint64_t pack_pst(int32_t mg, int32_t eg) { return (uint64_t(uint32_t(eg)) << 32) + uint64_t(int64_t(mg)); }
struct PstTable { uint64_t v[12][64]; };
inline constexpr int32_t P_MG[64] = {
       0,    0,    0,    0,    0,    0,    0,    0,
      -3,   -2,   -6,   -1,   -3,    0,   14,    8,
     -11,  -19,  -14,  -12,   -5,   -2,   -3,   -9,
      -8,  -12,   -5,   -2,    7,   -3,   11,  -10,
       4,   -3,   -7,    3,   12,    4,    2,    8,
       4,    4,   13,   24,   32,   14,    6,   15,
      51,   48,   51,   50,   53,   46,   49,   49,
       0,    0,    0,    0,    0,    0,    0,    0,
};
inline constexpr int32_t P_EG[64] = {
       0,    0,    0,    0,    0,    0,    0,    0,
      16,   11,   15,   18,   23,   25,   11,   -1,
      12,    7,   12,   13,   17,   16,    7,    6,
      17,    9,    6,    9,   10,    8,    7,   11,
      25,   14,   12,    7,   10,   10,   15,   19,
      46,   41,   40,   40,   40,   32,   38,   42,
      72,   71,   85,   78,   82,   86,   72,   73,
       0,    0,    0,    0,    0,    0,    0,    0,
};
inline constexpr int32_t N_MG[64] = {
     -46,  -26,  -34,  -28,  -17,  -27,  -32,  -52,
     -43,  -25,  -16,  -12,  -15,   -9,  -17,  -24,
     -28,  -10,   -6,    1,    5,   -1,   -1,  -18,
     -14,    4,   14,   18,   17,   19,    6,   -7,
     -21,    6,   16,   11,   16,   22,   11,  -12,
     -28,  -10,   12,   15,   16,    5,   -9,  -19,
     -46,  -27,   -3,    0,    2,   -3,  -19,  -44,
     -42,  -44,  -41,  -26,  -33,  -30,  -45,  -49,
};
inline constexpr int32_t N_EG[64] = {
     -50,  -41,  -32,  -21,  -23,  -30,  -35,  -51,
     -40,  -23,  -21,   -9,   -8,  -16,  -20,  -30,
     -36,  -15,   -6,    4,    5,   -7,  -12,  -31,
     -15,   -2,   14,   21,   22,   16,    7,  -12,
     -18,   -4,   15,   27,   27,   20,    3,  -11,
     -30,   -5,   14,   15,   18,   12,    0,  -35,
     -36,  -16,   -6,   17,   13,   -4,  -21,  -39,
     -52,  -43,  -29,  -28,  -24,  -28,  -37,  -58,
};
inline constexpr int32_t B_MG[64] = {
      -7,    9,  -14,  -12,  -11,  -24,   -9,  -18,
      -2,   -3,   10,  -10,  -10,    4,   -1,   -5,
      -4,   12,  -12,    5,    3,   -6,   10,    1,
      -6,    3,   10,   10,   14,    5,    6,   -1,
     -12,    9,    0,   13,   11,    8,   10,  -10,
      -2,    8,    5,   13,   10,    0,   -5,   -7,
      -8,  -13,    5,   -5,    0,   -1,   -8,   -8,
     -26,   -7,  -12,   -6,  -14,   -1,   -7,  -20,
};
inline constexpr int32_t B_EG[64] = {
     -32,  -25,  -15,  -12,  -13,  -17,  -32,  -29,
     -20,  -33,  -10,   -9,   -8,  -14,  -35,  -27,
     -17,   -3,  -13,    0,    2,  -15,   -7,  -17,
     -15,   -1,    6,    6,   10,    5,    1,  -14,
     -11,    2,    5,   12,   11,   14,    4,   -8,
     -11,    1,   -5,    5,    6,    2,   -5,   -1,
     -26,  -13,   -8,    6,    6,   -3,  -15,  -27,
     -40,  -18,  -26,   -8,   -9,  -26,  -23,  -41,
};
inline constexpr int32_t R_MG[64] = {
      -6,   -6,    0,    8,   10,    9,    1,   -9,
     -16,   -6,   -6,    1,    0,    4,    1,  -11,
     -18,   -7,   -9,   -2,    1,   -4,    0,  -14,
     -15,   -5,   -7,    0,   -3,   -2,   -2,  -15,
      -7,    8,   12,   19,   13,    9,    5,   -9,
      -4,   15,    5,    8,   12,    1,    4,   -6,
       4,    1,    9,   13,   16,    8,   11,   13,
       6,   -1,   -1,   -1,   -1,   -4,    5,    0,
};
inline constexpr int32_t R_EG[64] = {
     -14,  -11,  -12,  -16,  -17,  -13,  -15,  -20,
     -20,  -16,  -14,  -16,  -14,  -15,  -15,  -20,
     -12,   -5,   -8,  -11,   -9,  -12,   -5,  -12,
      -1,    5,    7,    3,    3,    4,    2,   -5,
       9,   12,   15,   17,   17,   10,    6,    6,
       8,   11,   14,   14,   12,    9,    1,    8,
       3,    5,    7,    8,    8,   13,    9,    6,
      14,   18,   20,   17,   18,   23,   16,   24,
};
inline constexpr int32_t Q_MG[64] = {
       1,   -8,   -4,   -2,    0,  -13,   -8,  -18,
      -6,   -5,    4,   -2,    0,    6,    3,   -8,
      -5,    2,    2,   -6,   -8,    0,   11,   -2,
       0,    3,   -3,   -9,   -8,    7,   11,    6,
      -4,    0,    2,  -10,   -3,    3,    9,   10,
      -3,   -2,    6,    6,    7,    6,   -3,   -3,
      -5,  -20,    6,    1,   -4,    5,    3,   -5,
     -14,   -7,   -6,   -7,   -3,  -14,  -11,  -20,
};
inline constexpr int32_t Q_EG[64] = {
     -60,  -54,  -48,  -39,  -39,  -48,  -56,  -70,
     -54,  -40,  -46,  -25,  -31,  -46,  -36,  -60,
     -42,  -19,  -14,  -13,  -11,  -14,  -25,  -41,
     -30,   -6,   -5,    6,   13,    4,   -3,  -18,
     -26,    4,    3,   17,   17,   17,    8,   -8,
     -37,  -16,   -8,    2,    7,   -7,  -18,  -25,
     -38,  -29,  -17,   -6,    3,  -16,  -24,  -46,
     -65,  -46,  -35,  -29,  -29,  -37,  -40,  -71,
};
inline constexpr int32_t K_MG[64] = {
      17,   42,   31,    2,  -11,   -3,   34,   30,
      26,   20,   -1,    1,  -14,  -16,   18,   25,
      -7,  -18,  -19,  -31,  -19,  -17,  -18,   -8,
     -16,  -31,  -27,  -45,  -41,  -35,  -25,  -20,
     -31,  -41,  -42,  -47,  -47,  -33,  -35,  -38,
     -30,  -33,  -34,  -51,  -48,  -37,  -45,  -25,
     -24,  -43,  -36,  -49,  -53,  -38,  -44,  -23,
     -25,  -48,  -42,  -50,  -52,  -32,  -37,  -37,
};
inline constexpr int32_t K_EG[64] = {
     -54,  -33,  -21,  -30,  -40,  -30,  -33,  -72,
     -28,  -22,  -10,  -13,  -10,  -10,  -20,  -37,
     -36,  -10,    7,    9,    9,    4,  -13,  -33,
     -28,   -3,   26,   27,   25,   18,    2,  -26,
     -18,    6,   33,   36,   33,   33,   11,  -23,
     -24,   -1,   31,   27,   29,   30,    1,  -24,
     -29,   -5,   -1,   -2,   -5,   -5,   -9,  -31,
     -57,  -40,  -39,  -24,   -9,  -24,  -34,  -48,
};
constexpr PstTable make_pst_packed() {
    PstTable t{};
    const int32_t* mg[6] = {P_MG, N_MG, B_MG, R_MG, Q_MG, K_MG};
    const int32_t* eg[6] = {P_EG, N_EG, B_EG, R_EG, Q_EG, K_EG};
    for (int pt = 0; pt < 6; ++pt) {
        for (int sq = 0; sq < 64; ++sq) {
            t.v[pt][sq] = pack_pst(mg[pt][sq], eg[pt][sq]);
            t.v[pt + 6][sq] = pack_pst(-mg[pt][sq ^ 56], -eg[pt][sq ^ 56]);
        }
    }
    return t;
}
inline constexpr PstTable PST_TABLE = make_pst_packed();
}  // namespace hce_redesign_detail
inline constexpr const uint64_t (&PST_PACKED)[12][64] = hce_redesign_detail::PST_TABLE.v;
inline constexpr int32_t MG_TAPER_SCALE = 90;
inline constexpr int32_t EG_TAPER_SCALE = 106;
inline constexpr int32_t EXTRA_MG_WEIGHTS[30] = {
       0,    0,    0,    1,   -2,    0,    4,    0,    0,    0,
       5,    6,   19,    2,    1,    3,    3,    0,    1,   -9,
       0,    6,  -45,   -5,    0,    0,    0,  -20,   -2,    0,
};
inline constexpr int32_t EXTRA_EG_WEIGHTS[30] = {
      60,    2,    4,    0,    0,   -6,    0,   16,   -6,    0,
       0,    0,    0,    0,    0,    0,    0,    0,    0,   -7,
       5,    5,  -45,    0,    0,    0,    0,    0,   -9,    0,
};
inline constexpr int32_t MG_MATERIAL_VALUES[6] = {100, 376, 397, 595, 1192, 0};
inline constexpr int32_t EG_MATERIAL_VALUES[6] = {121, 442, 460, 730, 1385, 0};
inline constexpr int32_t SEE_PIECE_VALUES[6] = {100, 376, 397, 595, 1192, 20000};
inline constexpr int32_t KNIGHT_MOBILITY_BONUS[9][2] = {
    { -17,  -26},
    { -14,  -21},
    {  -9,  -13},
    {  -4,   -4},
    {   0,    3},
    {   4,    9},
    {   8,   11},
    {  14,   10},
    {  19,    8},
};
inline constexpr int32_t BISHOP_MOBILITY_BONUS[14][2] = {
    { -10,  -18},
    {   0,  -13},
    {   9,   -5},
    {  17,    5},
    {  23,   16},
    {  27,   26},
    {  28,   33},
    {  29,   38},
    {  31,   40},
    {  35,   41},
    {  41,   41},
    {  48,   42},
    {  55,   43},
    {  62,   45},
};
inline constexpr int32_t ROOK_MOBILITY_BONUS[15][2] = {
    { -27,  -32},
    {  -9,   -5},
    {   3,   18},
    {   6,   35},
    {   5,   47},
    {   6,   55},
    {   9,   60},
    {  14,   64},
    {  19,   69},
    {  21,   73},
    {  24,   77},
    {  27,   80},
    {  31,   82},
    {  37,   82},
    {  42,   82},
};
inline constexpr int32_t QUEEN_MOBILITY_BONUS[28][2] = {
    { -26,  -10},
    { -10,   -2},
    {   3,    5},
    {  14,   12},
    {  22,   18},
    {  27,   25},
    {  30,   33},
    {  33,   40},
    {  36,   48},
    {  39,   54},
    {  42,   60},
    {  45,   65},
    {  47,   68},
    {  48,   71},
    {  49,   74},
    {  49,   75},
    {  48,   75},
    {  48,   75},
    {  49,   75},
    {  51,   74},
    {  54,   74},
    {  57,   74},
    {  60,   76},
    {  63,   78},
    {  66,   81},
    {  70,   85},
    {  73,   90},
    {  77,   94},
};
inline constexpr int32_t OUTPOST_BONUS_KNIGHT[8][2] = {
    {   0,    0},
    {   0,    0},
    {  12,    2},
    {  24,   16},
    {  36,   23},
    {  33,   22},
    {  21,    1},
    {   0,    0},
};
inline constexpr int32_t OUTPOST_BONUS_BISHOP[8][2] = {
    {   0,    0},
    {   0,    0},
    {   4,    5},
    {  30,   14},
    {  36,   13},
    {  27,   19},
    {   8,    1},
    {   0,    0},
};
inline constexpr int32_t PASSED_PAWN_BONUS[8][2] = {
    {   0,    0},
    { -11,   12},
    {  -5,   14},
    {   1,   31},
    {  25,   56},
    {  57,  103},
    { 124,   83},
    {   0,    0},
};
inline constexpr int32_t ISOLATED_PAWN_PENALTY[2] = {1, -12};
inline constexpr int32_t DOUBLED_PAWN_PENALTY[2] = {-10, -24};
inline constexpr int32_t WEAK_LEVER_PENALTY[2] = {-5, -27};
inline constexpr int32_t WEAK_UNOPPOSED_PENALTY[2] = {-11, -10};
inline constexpr int32_t BACKWARD_PAWN_PENALTY[2] = {2, -6};
inline constexpr int32_t CONNECTED_BONUS[8] = {0, 2, 7, 7, 12, 24, 68, 0};
inline constexpr int32_t CONNECTED_BONUS_EG[8] = {0, 7, 4, 11, 22, 19, 22, 0};
inline constexpr int32_t PASSED_CONNECTED_BONUS[8] = {0, 0, -1, -4, 2, 26, 51, 0};
inline constexpr int32_t PASSED_PHALANX_BONUS[8] = {0, 0, -2, 4, 4, 37, 74, 0};
inline constexpr int32_t SHELTER_STRENGTH[4][8] = {
    {  23,   50,   60,   39,   30,   20,   32,    0},
    { -18,   31,   20,  -26,  -22,   -8,  -47,    0},
    {   3,   49,   15,   11,   24,   -1,  -47,    0},
    { -31,   -3,  -19,  -18,  -20,  -50, -145,    0},
};
inline constexpr int32_t UNBLOCKED_STORM[4][8] = {
    { -54,  234,   78,  -56,  -40,  -29,  -33,    0},
    { -44,   16,  -78,  -33,  -24,   -5,  -18,    0},
    {   4,  -38, -105,  -13,    4,   10,    9,    0},
    {   3,    3,  -71,    1,    3,   16,   18,    0},
};
inline constexpr int32_t IMBALANCE_QUADRATIC_OURS[6][6] = {
    {1221,    0,    0,    0,    0,    0},
    {  26,   12,    0,    0,    0,    0},
    {  34,  160,  -53,    0,    0,    0},
    {   0,   66,    4,    0,    0,    0},
    { -23,   -6,   47,  109, -160,    0},
    {-208,   22,  132,  149, -121,   -4},
};
inline constexpr int32_t IMBALANCE_QUADRATIC_THEIRS[6][6] = {
    {   0,    0,    0,    0,    0,    0},
    {  41,    0,    0,    0,    0,    0},
    {  10,  109,    0,    0,    0,    0},
    {  60,   89,   44,    0,    0,    0},
    {  49,   69,   27,  -23,    0,    0},
    { 100,  187,  -40,  163,  430,    0},
};
inline constexpr int32_t DEFAULT_EVAL_WEIGHTS[128] = {
       21,   446,   458,   373,   410,   136,    80,    43,
       51,   539,    79,     0,    64,     3,     4,     6,
      -12,   -56,    -2,   141, 18096,   110,    20,     9,
      -42,   -31,     9,     6,     2,     3,     4,   -10,
        8,     1,     7,     2,   376,   442,   397,   460,
      595,   730,  1192,  1385,    65,    80,     1,    31,
       25,    56,    57,   103,   124,    83,    55,    22,
       32,    24,   867,     0,  6000,    10,     5,    20,
       74,    45,     8,     6,    28,     9,     6,    15,
       24,    27,    42,    29,    51,    41,    43,    73,
        4,    22,    22,    28,    25,    25,     1,    20,
       38,    22,    18,    33,    33,    17,     3,     3,
       23,    19,   800,     3,     2,     6,    14,     0,
        2,    21,    16,     9,     3,     1,     4,    22,
        5,    11,     9,    10,    17,     0,    16,    13,
        0,    31,    13,    -6,   -75,   -49,     4,     4,
};
static_assert(DEFAULT_EVAL_WEIGHTS[36] == MG_MATERIAL_VALUES[1] && DEFAULT_EVAL_WEIGHTS[37] == EG_MATERIAL_VALUES[1] &&
              DEFAULT_EVAL_WEIGHTS[38] == MG_MATERIAL_VALUES[2] && DEFAULT_EVAL_WEIGHTS[39] == EG_MATERIAL_VALUES[2] &&
              DEFAULT_EVAL_WEIGHTS[40] == MG_MATERIAL_VALUES[3] && DEFAULT_EVAL_WEIGHTS[41] == EG_MATERIAL_VALUES[3] &&
              DEFAULT_EVAL_WEIGHTS[42] == MG_MATERIAL_VALUES[4] && DEFAULT_EVAL_WEIGHTS[43] == EG_MATERIAL_VALUES[4],
              "Material table / DEFAULT_EVAL_WEIGHTS mismatch");
static_assert(MG_MATERIAL_VALUES[0] == SEE_PIECE_VALUES[0] && MG_MATERIAL_VALUES[1] == SEE_PIECE_VALUES[1] &&
              MG_MATERIAL_VALUES[2] == SEE_PIECE_VALUES[2] && MG_MATERIAL_VALUES[3] == SEE_PIECE_VALUES[3] &&
              MG_MATERIAL_VALUES[4] == SEE_PIECE_VALUES[4], "MG_MATERIAL_VALUES / SEE_PIECE_VALUES mismatch");
static_assert(DEFAULT_EVAL_WEIGHTS[46] == PASSED_PAWN_BONUS[3][0] && DEFAULT_EVAL_WEIGHTS[47] == PASSED_PAWN_BONUS[3][1] &&
              DEFAULT_EVAL_WEIGHTS[48] == PASSED_PAWN_BONUS[4][0] && DEFAULT_EVAL_WEIGHTS[49] == PASSED_PAWN_BONUS[4][1] &&
              DEFAULT_EVAL_WEIGHTS[50] == PASSED_PAWN_BONUS[5][0] && DEFAULT_EVAL_WEIGHTS[51] == PASSED_PAWN_BONUS[5][1] &&
              DEFAULT_EVAL_WEIGHTS[52] == PASSED_PAWN_BONUS[6][0] && DEFAULT_EVAL_WEIGHTS[53] == PASSED_PAWN_BONUS[6][1],
              "Passed pawn table / DEFAULT_EVAL_WEIGHTS mismatch");
inline constexpr int32_t CONNECTED_SUPPORT_WEIGHT = 15;
inline constexpr int32_t CONNECTED_SUPPORT_WEIGHT_EG = -4;
inline constexpr int32_t EVAL_RULE50_DAMPING_DIV = 199;
inline constexpr int32_t CANDIDATE_PASSER_DIVISOR = 2;
inline constexpr int32_t KING_PROXIMITY_MAX_DIST = 5;
inline constexpr int32_t KING_PROX_ENEMY_DIV = 3;
inline constexpr int32_t KING_PROX_MIN_BONUS = -500;
inline constexpr int32_t KING_PROX_MAX_BONUS = 500;
inline constexpr int32_t BISHOP_PAWNS_CENTER_BLOCKED_FACTOR = 1;
inline constexpr int32_t KING_FLANK_ATTACK_DEN = 8;
inline constexpr int32_t KING_SHELTER_FEEDBACK_DEN = 8;
inline constexpr int32_t KING_DANGER_OUT_MG_DEN = 409600;
inline constexpr int32_t KING_DANGER_OUT_EG_DEN = 340800;
inline constexpr int32_t INITIATIVE_PASSED_WEIGHT_MG = 7;
inline constexpr int32_t INITIATIVE_PAWN_WEIGHT_MG = 11;
inline constexpr int32_t INITIATIVE_OUTFLANKING_WEIGHT_MG = 5;
inline constexpr int32_t INITIATIVE_INFILTRATION_WEIGHT_MG = 10;
inline constexpr int32_t INITIATIVE_BOTH_FLANKS_WEIGHT_MG = 14;
inline constexpr int32_t INITIATIVE_ALMOST_UNWIN_WEIGHT_MG = 30;
inline constexpr int32_t INITIATIVE_MG_OFFSET = 39;
inline constexpr int32_t INITIATIVE_OUTFLANKING_WEIGHT_EG = 3;
inline constexpr int32_t INITIATIVE_INFILTRATION_WEIGHT_EG = 8;
inline constexpr int32_t INITIATIVE_BOTH_FLANKS_WEIGHT_EG = 17;
inline constexpr int32_t INITIATIVE_ALMOST_UNWIN_WEIGHT_EG = 25;
inline constexpr int32_t INITIATIVE_NO_NPM_WEIGHT_EG = 29;
