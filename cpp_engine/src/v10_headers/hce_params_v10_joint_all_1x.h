// Classical HCE Candidate v10 (v10_joint_all_1x) -DUSE_HCE_CANDIDATE.
// Final Large-Sample Offline CUDA Joint Optimization (10.1M zero-leakage positions:
// 9.0M dataset_epd_wdl_20m train + 1.09M disjoint real-game val_pgn). Freezes KING_DANGER,
// IMBALANCE_QUADRATIC, PASSED_PATH, SPACE, and TEMPO for the upcoming Match-SPSA phase.
#pragma once

namespace hce_redesign_detail {
inline constexpr uint64_t pack_pst(int32_t mg, int32_t eg) { return (uint64_t(uint32_t(eg)) << 32) + uint64_t(int64_t(mg)); }
struct PstTable { uint64_t v[12][64]; };
inline constexpr int32_t P_MG[64] = {
       0,    0,    0,    0,    0,    0,    0,    0,
      -5,    0,  -11,   -1,   -5,    0,   11,    4,
     -13,  -19,  -13,  -10,   -6,   -4,   -7,   -9,
     -12,  -14,   -4,    1,    7,    0,    8,   -8,
       5,   -5,   -6,    9,   11,    7,    2,    9,
       6,    7,   14,   25,   32,   15,    6,   14,
      51,   49,   51,   50,   53,   46,   49,   49,
       0,    0,    0,    0,    0,    0,    0,    0,
};
inline constexpr int32_t P_EG[64] = {
       0,    0,    0,    0,    0,    0,    0,    0,
      10,   14,   20,   19,   21,   18,   11,    5,
      10,    9,   13,   15,   13,   13,    7,    6,
      15,   10,    5,    8,    8,    5,    6,    9,
      23,   15,   13,    8,    9,   11,   15,   17,
      46,   42,   41,   45,   44,   34,   40,   44,
      72,   72,   85,   77,   81,   86,   73,   73,
       0,    0,    0,    0,    0,    0,    0,    0,
};
inline constexpr int32_t N_MG[64] = {
     -46,  -33,  -34,  -29,  -19,  -25,  -32,  -52,
     -43,  -25,  -16,   -9,  -14,   -6,  -18,  -24,
     -28,   -8,   -3,    3,    5,   -1,   -1,  -17,
     -16,    4,   16,   20,   17,   17,    5,  -10,
     -22,    5,   14,   14,   17,   24,   10,  -15,
     -28,   -9,   11,   16,   15,    5,   -9,  -19,
     -46,  -27,   -4,    0,    1,   -3,  -19,  -44,
     -41,  -44,  -41,  -26,  -33,  -30,  -45,  -49,
};
inline constexpr int32_t N_EG[64] = {
     -50,  -40,  -33,  -22,  -23,  -30,  -35,  -51,
     -40,  -23,  -19,   -8,   -8,  -13,  -19,  -31,
     -34,  -13,   -5,    7,    6,   -5,  -11,  -30,
     -17,   -1,   13,   21,   22,   16,    8,  -15,
     -20,   -3,   14,   26,   27,   19,    2,  -12,
     -30,   -5,   12,   14,   17,   11,   -1,  -36,
     -36,  -16,   -7,   17,   11,   -4,  -21,  -39,
     -52,  -43,  -30,  -29,  -24,  -28,  -37,  -58,
};
inline constexpr int32_t B_MG[64] = {
      -9,    7,  -13,  -11,   -9,  -19,   -9,  -18,
      -3,   -1,    9,   -8,   -7,    3,    0,   -5,
      -3,   13,  -13,    5,    0,   -7,   12,    3,
      -6,    3,    9,   10,   13,    7,    3,   -3,
     -11,    8,   -1,   10,    9,    8,    7,   -8,
      -3,    8,    6,   13,    9,    0,   -5,   -7,
      -8,  -11,    5,   -5,    0,   -1,   -7,   -8,
     -26,   -7,  -12,   -6,  -14,   -1,   -7,  -20,
};
inline constexpr int32_t B_EG[64] = {
     -32,  -27,  -14,  -14,  -14,  -18,  -33,  -28,
     -19,  -28,  -11,   -7,  -10,  -11,  -31,  -25,
     -17,   -2,   -9,   -1,    1,  -11,   -6,  -18,
     -17,   -1,    6,    8,    9,    6,    2,  -15,
     -13,    3,    8,   12,   10,   15,    2,   -8,
     -14,    0,   -2,    4,    5,    3,   -6,   -1,
     -28,  -11,  -11,    5,    5,   -5,  -15,  -27,
     -41,  -19,  -26,   -9,  -10,  -27,  -24,  -41,
};
inline constexpr int32_t R_MG[64] = {
     -11,   -4,    2,    8,    7,    5,    0,   -8,
     -14,   -5,   -5,    1,    0,    4,    1,  -11,
     -17,   -6,   -7,   -1,    0,   -3,    0,  -13,
     -14,   -3,   -5,    0,   -3,   -1,   -2,  -15,
      -6,    7,   10,   17,   11,    8,    5,   -9,
      -3,   13,    4,    5,   11,    1,    4,   -6,
       5,    4,    9,   13,   17,    8,   11,   13,
       6,   -1,   -1,   -1,   -1,   -4,    5,    0,
};
inline constexpr int32_t R_EG[64] = {
     -14,  -11,  -10,  -14,  -14,  -10,  -13,  -17,
     -20,  -15,  -11,  -14,  -15,  -12,  -14,  -20,
     -11,   -4,   -7,  -10,   -9,  -11,   -4,  -10,
      -2,    5,    6,    1,    1,    5,    2,   -5,
       6,    9,   12,   16,   16,    9,    6,    5,
       7,    6,   11,   13,   11,    8,    0,    8,
       3,    5,   10,    9,    8,   15,    9,    6,
      12,   15,   19,   16,   16,   23,   15,   23,
};
inline constexpr int32_t Q_MG[64] = {
       0,   -7,   -5,   -1,   -1,  -13,   -8,  -18,
      -6,   -4,    6,   -2,   -2,    5,    4,   -8,
      -4,    4,    2,   -6,   -7,    3,   11,   -2,
       2,    3,   -3,   -9,   -8,    8,   11,    5,
      -4,   -1,    3,   -9,   -2,    2,    7,    9,
      -4,   -2,    5,    5,    8,    6,   -3,   -3,
      -6,  -19,    5,    0,   -4,    4,    3,   -6,
     -14,   -7,   -6,   -7,   -3,  -14,  -11,  -20,
};
inline constexpr int32_t Q_EG[64] = {
     -60,  -54,  -48,  -34,  -38,  -47,  -56,  -70,
     -54,  -38,  -39,  -22,  -25,  -41,  -34,  -60,
     -42,  -18,  -14,  -12,  -10,  -14,  -24,  -41,
     -32,   -6,   -5,    8,   13,    3,   -5,  -20,
     -27,    3,    4,   18,   18,   16,    6,  -11,
     -39,  -16,   -8,    0,    7,   -8,  -19,  -27,
     -41,  -30,  -18,   -7,    2,  -16,  -24,  -47,
     -66,  -47,  -36,  -30,  -30,  -37,  -41,  -72,
};
inline constexpr int32_t K_MG[64] = {
      18,   39,   29,    1,   -9,    2,   35,   31,
      26,   20,   -1,    0,  -15,  -16,   20,   23,
      -7,  -18,  -19,  -31,  -20,  -17,  -18,   -8,
     -16,  -31,  -27,  -45,  -41,  -35,  -25,  -20,
     -31,  -41,  -42,  -47,  -47,  -33,  -35,  -38,
     -30,  -33,  -34,  -51,  -48,  -37,  -45,  -25,
     -24,  -43,  -36,  -49,  -53,  -38,  -44,  -23,
     -25,  -48,  -42,  -50,  -52,  -32,  -37,  -37,
};
inline constexpr int32_t K_EG[64] = {
     -54,  -33,  -22,  -29,  -36,  -29,  -32,  -67,
     -27,  -24,  -10,  -11,   -9,  -10,  -23,  -33,
     -36,  -11,    5,   10,    8,    3,  -11,  -32,
     -29,   -5,   27,   27,   24,   21,    0,  -26,
     -19,    4,   33,   37,   35,   35,    9,  -24,
     -25,   -3,   30,   27,   29,   29,   -2,  -24,
     -29,   -6,   -2,   -2,   -6,   -6,   -9,  -31,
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
       0,    0,    0,    0,   -1,    0,    5,    0,    0,    0,
       1,    4,   19,    1,   -3,    1,    4,    0,    2,   -9,
       0,    5,  -45,   -5,    0,    0,    0,  -19,   -2,    0,
};
inline constexpr int32_t EXTRA_EG_WEIGHTS[30] = {
      60,    1,    5,    0,    0,   -5,    0,   13,   -3,    0,
       0,    0,    0,    0,    0,    0,    0,    0,    0,   -8,
      14,    7,  -45,    0,    0,    0,    0,    0,  -10,    0,
};
inline constexpr int32_t MG_MATERIAL_VALUES[6] = {100, 377, 397, 595, 1191, 0};
inline constexpr int32_t EG_MATERIAL_VALUES[6] = {120, 444, 461, 730, 1385, 0};
inline constexpr int32_t SEE_PIECE_VALUES[6] = {100, 377, 397, 595, 1191, 20000};
inline constexpr int32_t KNIGHT_MOBILITY_BONUS[9][2] = {
    { -17,  -26},
    { -15,  -22},
    { -10,  -15},
    {  -4,   -6},
    {   0,    2},
    {   4,    9},
    {  10,   12},
    {  16,   12},
    {  21,   10},
};
inline constexpr int32_t BISHOP_MOBILITY_BONUS[14][2] = {
    { -10,  -18},
    {   0,  -14},
    {   9,   -7},
    {  17,    3},
    {  23,   15},
    {  26,   25},
    {  27,   33},
    {  28,   37},
    {  31,   41},
    {  35,   42},
    {  41,   43},
    {  48,   44},
    {  55,   44},
    {  62,   45},
};
inline constexpr int32_t ROOK_MOBILITY_BONUS[15][2] = {
    { -27,  -32},
    { -10,   -5},
    {   2,   18},
    {   5,   35},
    {   4,   47},
    {   5,   55},
    {   9,   61},
    {  14,   66},
    {  19,   70},
    {  22,   75},
    {  25,   79},
    {  28,   82},
    {  32,   83},
    {  37,   82},
    {  43,   81},
};
inline constexpr int32_t QUEEN_MOBILITY_BONUS[28][2] = {
    { -26,  -10},
    { -10,   -2},
    {   3,    5},
    {  14,   12},
    {  22,   18},
    {  27,   25},
    {  31,   32},
    {  34,   40},
    {  37,   48},
    {  40,   55},
    {  43,   61},
    {  46,   65},
    {  47,   68},
    {  48,   71},
    {  48,   73},
    {  48,   74},
    {  47,   74},
    {  47,   74},
    {  48,   74},
    {  50,   74},
    {  53,   74},
    {  57,   74},
    {  60,   75},
    {  63,   78},
    {  66,   81},
    {  70,   86},
    {  73,   90},
    {  77,   94},
};
inline constexpr int32_t OUTPOST_BONUS_KNIGHT[8][2] = {
    {   0,    0},
    {   0,    0},
    {  12,    2},
    {  26,   16},
    {  37,   22},
    {  34,   22},
    {  21,    1},
    {   0,    0},
};
inline constexpr int32_t OUTPOST_BONUS_BISHOP[8][2] = {
    {   0,    0},
    {   0,    0},
    {   4,    5},
    {  26,   14},
    {  34,   14},
    {  26,   18},
    {   8,    1},
    {   0,    0},
};
inline constexpr int32_t PASSED_PAWN_BONUS[8][2] = {
    {   0,    0},
    { -14,   10},
    { -10,   10},
    {  -3,   28},
    {  21,   52},
    {  57,  106},
    { 125,   81},
    {   0,    0},
};
inline constexpr int32_t ISOLATED_PAWN_PENALTY[2] = {2, -8};
inline constexpr int32_t DOUBLED_PAWN_PENALTY[2] = {-7, -17};
inline constexpr int32_t WEAK_LEVER_PENALTY[2] = {-5, -27};
inline constexpr int32_t WEAK_UNOPPOSED_PENALTY[2] = {-9, -10};
inline constexpr int32_t BACKWARD_PAWN_PENALTY[2] = {2, -5};
inline constexpr int32_t CONNECTED_BONUS[8] = {0, 2, 7, 6, 12, 26, 68, 0};
inline constexpr int32_t CONNECTED_BONUS_EG[8] = {0, 10, 4, 12, 21, 21, 23, 0};
inline constexpr int32_t PASSED_CONNECTED_BONUS[8] = {0, 0, 0, -2, 3, 26, 51, 0};
inline constexpr int32_t PASSED_PHALANX_BONUS[8] = {0, 0, -1, 5, 5, 37, 74, 0};
inline constexpr int32_t SHELTER_STRENGTH[4][8] = {
    {  29,   48,   56,   41,   30,   19,   32,    0},
    { -11,   18,   10,  -20,  -19,   -8,  -47,    0},
    {   7,   40,   13,   13,   25,    0,  -47,    0},
    { -28,   -5,  -19,  -20,  -20,  -50, -145,    0},
};
inline constexpr int32_t UNBLOCKED_STORM[4][8] = {
    { -51,  234,   78,  -55,  -41,  -31,  -31,    0},
    { -36,   16,  -78,  -33,  -22,   -8,  -13,    0},
    {   7,  -38, -105,  -13,    6,   12,    4,    0},
    {   2,    3,  -71,    2,    1,   13,   18,    0},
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
      -12,   -54,    -2,   141, 18096,   110,    20,     9,
      -42,   -31,     9,     6,     2,     3,     4,   -10,
        8,     1,     6,     1,   377,   444,   397,   461,
      595,   730,  1191,  1385,    65,    80,    -3,    28,
       21,    52,    57,   106,   125,    81,    55,    22,
       32,    24,   867,     0,  6000,    10,     5,    20,
       64,    44,     3,     0,    18,     0,     0,    10,
       26,    33,    32,    33,    46,    31,    33,    63,
        0,    12,    12,    18,    15,    16,     0,    11,
       28,    15,    19,    28,    24,    13,     3,     1,
       17,    19,   800,     4,     2,     6,    15,     0,
        1,    21,    21,     9,     3,     1,     6,    21,
        5,     8,     7,     8,    13,     0,    18,     9,
        0,    33,    12,    -5,   -74,   -46,     3,     4,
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
inline constexpr int32_t CONNECTED_SUPPORT_WEIGHT_EG = -1;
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

// === HCE v8 Structural Architecture (v10_joint_all_1x) ===
#define HAS_HCE_V8_STRUCTURAL 1

namespace hce_v8_detail {
inline constexpr uint64_t pack_v8(int32_t mg, int32_t eg) {
    return (uint64_t(uint32_t(eg)) << 32) + uint64_t(int64_t(mg));
}
struct OWN_P_T { uint64_t v[2][48]; };
inline constexpr int32_t OWN_P_MG[2][48] = {
    {
          -5,   -1,    2,   11,    3,    8,    6,    4,
          -2,    0,   -2,    7,    1,    8,    0,   -3,
           1,   -3,    1,    7,   -4,    3,    4,  -10,
          -3,    2,   -1,    5,  -12,   -2,    2,   -8,
          -2,   -2,   -2,   -2,   -1,   -1,   -3,   -7,
           0,    0,    0,    0,    0,    0,    0,    0,
    },
    {
         -14,  -15,   -7,  -10,   -3,   10,   21,   17,
         -13,  -13,   -5,   -7,   -2,    7,   13,   12,
          -4,    1,   -5,   -6,   -1,   -3,    4,    9,
          -1,    2,    2,   -1,   -3,   -2,    4,   14,
          -2,   -9,   -3,    1,    2,    0,   -7,   12,
           4,   -2,    1,    2,    2,    0,   -3,    2,
    },
};
inline constexpr int32_t OWN_P_EG[2][48] = {
    {
           6,    2,   -2,    2,   -1,    2,    0,    4,
           1,    5,   -6,    0,   10,   -2,    7,    1,
           5,    1,   -4,   -3,    6,   -2,    6,    5,
           0,   -1,   -3,   -6,    3,   -2,    3,    3,
          -2,   -5,   -7,  -11,   -1,   -4,    1,   -4,
          -2,   -2,   -2,   -1,    1,   -1,   -1,   -2,
    },
    {
           4,   -2,   -1,   -3,    7,   14,    2,  -11,
           1,    4,   -5,    1,    6,    4,    6,    0,
           1,   -3,   -6,    0,    0,    2,    3,    6,
          -2,   -4,   -2,   -3,   -1,    4,    3,    7,
          -7,   -9,  -13,  -16,  -10,    9,    5,    7,
          -3,   -4,   -6,    0,    3,    5,    5,    2,
    },
};
constexpr OWN_P_T make_OWN_P() {
    OWN_P_T t{};
    for (int i = 0; i < 2; ++i)
        for (int j = 0; j < 48; ++j)
            t.v[i][j] = pack_v8(OWN_P_MG[i][j], OWN_P_EG[i][j]);
    return t;
}
inline constexpr OWN_P_T OWN_P_TBL = make_OWN_P();
struct ENE_P_T { uint64_t v[2][48]; };
inline constexpr int32_t ENE_P_MG[2][48] = {
    {
           4,    7,    9,    0,   -1,   -6,    0,   -2,
           2,    5,    0,   -5,  -11,   -1,    8,   -1,
           0,    2,    0,   -5,   -9,   -2,    2,   -1,
          -1,    5,   -1,   -1,   -4,    0,    5,    4,
           0,   -1,    0,    0,    0,    0,    0,    1,
           0,    0,    0,    0,    0,    0,    0,    0,
    },
    {
          13,   13,   10,    6,    3,   -3,    1,   -4,
          13,   14,    5,    6,    4,    3,   -3,   -6,
           8,    3,    4,    2,    3,    1,   -4,   -9,
          -1,    1,   -4,   -8,    4,    1,  -13,  -17,
          -8,   -8,   -3,   -6,   -2,   -8,  -14,   -4,
           3,   -1,    1,    3,    2,   -1,   -4,    2,
    },
};
inline constexpr int32_t ENE_P_EG[2][48] = {
    {
           6,    2,   -6,    2,   -3,   -3,    2,    6,
           2,   -4,    4,    4,   -1,    4,   -5,   -1,
          -2,    1,    4,    6,    2,    7,    1,   -4,
           2,   -1,    0,    7,    3,    0,    0,   -3,
           2,   -1,    3,   -7,  -12,   -9,   -2,   -1,
          -1,    1,    2,   -2,   -1,   -3,    1,   -2,
    },
    {
           6,    1,   -7,    0,    2,    1,    7,    2,
           5,   -2,    3,   -6,    0,    4,    0,    2,
           3,    5,    4,   -1,    0,    3,    1,   -3,
           6,    6,    0,   -3,    0,   -5,    1,   -1,
           8,    9,    6,   -5,   -9,  -17,  -17,  -11,
           3,    5,    6,    8,    2,   -6,  -10,   -6,
    },
};
constexpr ENE_P_T make_ENE_P() {
    ENE_P_T t{};
    for (int i = 0; i < 2; ++i)
        for (int j = 0; j < 48; ++j)
            t.v[i][j] = pack_v8(ENE_P_MG[i][j], ENE_P_EG[i][j]);
    return t;
}
inline constexpr ENE_P_T ENE_P_TBL = make_ENE_P();
struct OWN_NP_T { uint64_t v[4][64]; };
inline constexpr int32_t OWN_NP_MG[4][64] = {
    {
          -1,    8,   -1,    4,    1,   -2,    1,   -3,
           1,   -1,    0,   -1,   -2,   -5,   -1,   -4,
           4,    4,   -3,    1,   -5,   -1,   -7,   -3,
           5,    0,    0,   -5,    0,   -4,    3,   -3,
           7,    4,    4,   -1,   -2,   -2,   -2,    7,
          -1,   -3,    2,   -1,    5,    1,   -9,   -1,
           4,    0,    4,    2,    4,    1,    1,    1,
          -5,    0,    0,    0,    0,    0,    0,   -1,
    },
    {
           6,    3,    1,   -2,   -2,    1,    0,    1,
           6,   -8,    1,   -4,    4,    3,    8,    3,
          -1,   -3,   -3,    0,    2,    5,    5,    1,
           1,    4,    1,   -4,    5,   -2,    5,    0,
          -2,    2,    2,    5,   -1,   -1,    2,   -5,
           5,   -3,   -2,   -1,    2,   -3,   -2,   -1,
          -7,  -10,   -2,   -2,   -2,    0,   -5,    1,
           0,    0,   -1,   -1,   -1,   -1,    0,    0,
    },
    {
           1,    0,   -3,   -4,    2,    1,   -3,   -6,
         -11,   -3,   -7,    1,   -1,    7,    4,   -7,
          -3,   -2,   -6,   -2,    1,   -1,    1,   -5,
          -6,   -8,   -5,    1,   -1,   -3,   -1,   -1,
          -2,    3,    4,   13,   10,   11,    2,    2,
          -5,   11,    7,   19,   12,    4,    5,    0,
          -3,  -10,    2,    2,   -4,    0,   -2,   -2,
           0,    1,   -3,   -4,   -2,    0,    0,    1,
    },
    {
           5,    0,   -1,    0,    4,    2,   -1,    1,
           2,    6,    1,    0,    5,    7,    2,    0,
           0,    4,    0,    2,    2,    2,    1,    0,
          -1,    0,    1,   -1,    3,   -1,   -1,    3,
          -3,    2,   -1,    1,   -6,    0,   -1,    0,
          -4,   -1,   -6,    0,   -5,   -1,   -1,   -2,
          -7,  -13,   -1,   -6,   -2,    4,   -3,    3,
           0,    1,    1,    1,    1,    2,    1,    3,
    },
};
inline constexpr int32_t OWN_NP_EG[4][64] = {
    {
          -3,    1,    0,   -1,    2,    0,   -4,   -2,
           1,   -1,   -3,   -2,   -1,   -5,   -1,   -1,
          -3,   -3,   -3,   -1,   -2,   -2,   -1,   -5,
           4,   -2,   -1,   -1,    0,    0,   -1,    1,
           3,   -2,    0,    1,    0,    1,    2,    4,
           2,   -2,    0,    2,    0,    4,   -2,    4,
           2,    2,    1,    1,    5,    1,    2,    2,
          -8,    1,    3,    4,    4,    3,    1,   -3,
    },
    {
          -2,    4,   -2,    0,    2,    0,    2,   -7,
          -3,   -7,   -2,   -3,    0,   -4,   -4,  -11,
          -1,   -1,   -7,    0,   -1,   -5,   -4,    2,
           3,   -4,   -1,   -3,   -1,   -2,   -2,    0,
           4,   -1,   -6,   -1,   -1,   -2,    0,    2,
           5,    1,   -6,   -2,    2,   -2,    5,    0,
           6,   -2,    5,    1,    2,    8,    1,    8,
           4,    6,    6,    4,    7,    6,    4,    3,
    },
    {
          -3,   -2,   -5,   -2,   -1,    0,    0,   -3,
           0,   -2,   -3,   -2,    1,   -3,   -3,   -1,
          -2,   -3,   -1,   -2,    0,    0,    0,   -6,
           2,    0,    0,    0,    4,    2,    2,   -1,
           1,    1,    0,   -2,    2,    2,    2,    3,
           1,    2,    1,   -1,    1,    6,    4,    2,
          -2,    0,   -2,   -1,    1,   -4,    0,   -2,
           3,    2,    0,    1,    4,    3,    6,    1,
    },
    {
          -3,   -4,   -4,   -8,   -8,   -5,   -2,    0,
          -2,   -6,   -9,   -9,   -5,  -13,  -12,   -1,
           0,   -5,   -6,   -7,   -4,    0,   -6,   -2,
          -1,   -2,   -4,   -7,    0,   -2,    0,    2,
           0,    0,   -6,   -5,   -3,    0,    5,    9,
           4,   -2,   -2,    1,   -1,    6,    5,   12,
           6,    7,    1,    1,    4,    9,    3,   11,
           9,    9,    8,    8,   10,   10,    6,   13,
    },
};
constexpr OWN_NP_T make_OWN_NP() {
    OWN_NP_T t{};
    for (int i = 0; i < 4; ++i)
        for (int j = 0; j < 64; ++j)
            t.v[i][j] = pack_v8(OWN_NP_MG[i][j], OWN_NP_EG[i][j]);
    return t;
}
inline constexpr OWN_NP_T OWN_NP_TBL = make_OWN_NP();
struct ENE_NP_T { uint64_t v[4][64]; };
inline constexpr int32_t ENE_NP_MG[4][64] = {
    {
          -1,    5,   -2,    2,    3,   -1,    2,   -2,
          -1,   -1,   -3,   -3,    0,   -2,    0,    2,
           2,   -5,    0,   -5,    1,   -1,    2,   -1,
           1,    0,   -5,   -1,   -5,    0,    3,    1,
           7,    1,    4,   -4,    0,   -2,    0,    7,
          -1,   -2,    5,   -1,    6,    0,  -10,   -1,
           4,    0,    6,    2,    4,    0,    0,    1,
          -4,    0,    0,    0,    0,    0,    0,   -2,
    },
    {
          10,    3,    4,    0,   -3,   -2,   -1,   -2,
           6,   11,    3,    5,   -5,    1,   -8,    3,
           6,    7,    9,    0,    1,   -7,   -7,   -5,
           0,    5,   -1,    5,   -3,   -1,    3,    1,
          -1,    2,    2,   -1,    5,   -1,    1,   -6,
           2,    1,   -1,   -2,    3,   -3,   -5,    2,
          -6,  -13,   -2,   -2,   -1,    0,   -4,    0,
          -1,    0,   -1,   -1,   -1,   -1,    0,    0,
    },
    {
          -1,   -6,   -3,    0,   -3,    0,    1,   -3,
          -9,   -3,    1,   -2,    2,    0,    3,   -9,
          -5,   -2,   -5,   -1,    0,   -2,    1,   -5,
          -2,   -6,   -4,    1,   -1,   -4,   -1,   -3,
           0,    1,    8,   11,   12,    7,    3,    1,
          -2,   13,   10,   18,   13,    3,    4,   -2,
          -3,  -11,    1,    1,   -3,    0,   -2,   -2,
           0,    0,   -4,   -4,   -2,    1,    0,    0,
    },
    {
           3,    0,    2,    3,    2,    0,   -1,    2,
          -1,   -2,    2,    5,    1,    7,    7,    2,
          -2,    2,    3,    3,    2,   -1,    2,    2,
          -2,    0,    1,    6,   -3,   -1,    0,    4,
          -3,   -4,   -4,   -3,   -3,    3,    5,    0,
          -4,    0,   -5,    1,   -5,   -3,   -2,   -3,
          -3,  -15,   -2,   -5,   -3,    4,   -2,    0,
           0,    1,    1,    1,    1,    2,    1,    2,
    },
};
inline constexpr int32_t ENE_NP_EG[4][64] = {
    {
          -2,   -4,    1,    2,   -1,   -2,   -1,   -2,
          -2,   -1,   -4,   -2,   -1,   -4,   -2,    3,
          -7,   -3,   -2,   -4,    1,   -2,   -1,   -1,
          -1,    0,    1,   -1,   -1,   -1,   -2,    6,
           3,   -1,    0,    0,    1,    1,    1,    3,
           2,   -1,    2,    0,    1,    2,   -2,    4,
           3,    1,    0,    2,    4,    2,    2,    2,
          -6,    2,    5,    4,    4,    2,    0,   -5,
    },
    {
          -5,    3,    0,    1,    0,   -2,    2,   -5,
          -3,   -5,   -2,   -3,   -2,   -4,   -6,  -10,
           1,   -2,   -5,   -2,    0,   -7,   -3,    0,
           1,   -1,   -3,   -2,   -2,   -1,   -5,    1,
           6,   -1,   -3,   -1,   -1,   -5,    1,    0,
           4,    4,   -6,    0,    1,   -1,    3,    0,
          11,    0,    8,    2,    1,    5,    0,    4,
           6,    8,    9,    7,    4,    4,    3,    2,
    },
    {
           0,   -1,    1,   -1,   -5,   -5,   -5,   -4,
           0,   -1,    0,   -1,   -1,   -6,   -5,   -1,
          -2,    1,    2,    0,   -2,   -3,   -4,   -7,
           1,    3,    5,    4,   -1,   -4,   -1,   -1,
           5,    4,    5,    1,   -1,   -2,    0,    0,
           4,    4,    6,    1,    0,    1,    1,   -1,
           0,    2,   -3,    1,   -1,   -3,   -2,   -3,
           2,    7,    6,    3,    1,   -2,    2,    3,
    },
    {
          -5,   -5,   -4,   -6,   -9,   -5,   -2,    1,
          -5,   -9,  -10,   -3,  -10,  -12,  -11,    2,
          -2,   -9,   -2,   -4,   -6,   -4,   -3,   -1,
          -2,   -3,   -7,   -2,   -4,    1,    1,    3,
           1,   -3,   -8,   -7,   -1,    1,    9,    8,
           6,   -1,   -1,    3,   -2,    5,    5,   11,
           7,    9,    2,    3,    2,    6,    2,   10,
          10,    9,   10,   10,    7,    8,    5,   11,
    },
};
constexpr ENE_NP_T make_ENE_NP() {
    ENE_NP_T t{};
    for (int i = 0; i < 4; ++i)
        for (int j = 0; j < 64; ++j)
            t.v[i][j] = pack_v8(ENE_NP_MG[i][j], ENE_NP_EG[i][j]);
    return t;
}
inline constexpr ENE_NP_T ENE_NP_TBL = make_ENE_NP();
struct KREL_T { uint64_t v[64]; };
inline constexpr int32_t KREL_MG[64] = {
       8,   16,    8,  -13,  -19,   -8,    4,    9,
       1,   -3,    6,  -27,  -25,    2,   -4,    6,
       0,    2,    5,   -3,    2,   10,   19,   -1,
       0,    1,    0,    0,    0,    2,    3,   -1,
       0,    0,    0,    0,    0,    0,    0,    0,
       0,    0,    0,    0,    0,    0,    0,    0,
       0,    0,    0,    0,    0,    0,    0,    0,
       0,    0,    0,    0,    0,    0,    0,    0,
};
inline constexpr int32_t KREL_EG[64] = {
     -13,  -16,  -11,  -15,   -5,    2,   -1,   -3,
     -10,   -5,   -7,   -9,    0,    5,    6,   -3,
      -1,   -5,   -6,   -7,    2,    5,    1,    2,
       2,    5,   -5,   -8,    1,    1,    7,   -2,
      11,   12,   -2,  -10,   -6,   -3,    8,    8,
       6,   23,    6,   -3,   -2,    5,   14,    3,
       0,    7,    9,    2,    2,    1,    5,   -3,
      -1,    1,    1,    0,    0,    0,    1,   -1,
};
constexpr KREL_T make_KREL() {
    KREL_T t{};
    for (int j = 0; j < 64; ++j) t.v[j] = pack_v8(KREL_MG[j], KREL_EG[j]);
    return t;
}
inline constexpr KREL_T KREL_TBL = make_KREL();
}  // namespace hce_v8_detail

inline constexpr const uint64_t (&V8_OWN_KPST_P_SWAR)[2][48] = hce_v8_detail::OWN_P_TBL.v;
inline constexpr const uint64_t (&V8_ENE_KPST_P_SWAR)[2][48] = hce_v8_detail::ENE_P_TBL.v;
inline constexpr const uint64_t (&V8_OWN_KPST_NP_SWAR)[4][64] = hce_v8_detail::OWN_NP_TBL.v;
inline constexpr const uint64_t (&V8_ENE_KPST_NP_SWAR)[4][64] = hce_v8_detail::ENE_NP_TBL.v;
inline constexpr const uint64_t (&V8_KING_REL_K_SWAR)[64] = hce_v8_detail::KREL_TBL.v;
inline constexpr int32_t V8_STRUCT_MG[45] = {
       0,    0,    0,    0,    0,    0,    0,    0,    0,
       0,    0,    0,   -3,    0,    0,    0,    0,    0,
       0,    0,  -11,    0,    0,   12,    0,    0,   12,
       0,    0,    0,    6,    0,    0,    0,    0,    0,
       0,  -10,    0,  -13,    0,    0,    0,    0,    6,
};
inline constexpr int32_t V8_STRUCT_EG[45] = {
       0,    0,    0,    0,    0,    0,    0,    0,    0,
       0,    0,    0,   28,    0,    0,    0,    0,    0,
       0,    0,  -21,    0,    0,    3,    0,    0,    2,
       0,    0,    0,    7,    0,    0,    0,    0,    0,
       0,    0,    0,  -20,    0,    0,    0,    0,    7,
};
