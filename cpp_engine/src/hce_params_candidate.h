// Classical HCE Redesign v5 (v5b_90_106_nn20) -DUSE_HCE_REDESIGN.
// Trained on 2.5M official tuner/data/hce positions (CUDA) and verified on all 3 pure-WDL gates
// (Holdout 500k + val_pgn 500k + val_zurichess 500k). Preserves FULL 736-dim file-asymmetric PST
// and all non-static Match-SPSA tactical weights, plus original A1-A5 upgrades in hce_redesign_eval.h.
#pragma once

namespace hce_redesign_detail {
inline constexpr uint64_t pack_pst(int32_t mg, int32_t eg) { return (uint64_t(uint32_t(eg)) << 32) + uint64_t(int64_t(mg)); }
struct PstTable { uint64_t v[12][64]; };
inline constexpr int32_t P_MG[64] = {
       0,    0,    0,    0,    0,    0,    0,    0,
      -7,   -5,   -9,   -2,   -4,   -5,   12,    7,
     -13,  -23,  -15,  -11,   -5,   -4,   -8,   -8,
      -8,  -15,   -4,    2,    9,    0,    8,  -10,
       5,   -3,   -7,    7,   16,    9,    0,   10,
       6,    8,   15,   26,   32,   15,    7,   15,
      51,   49,   51,   50,   53,   46,   49,   49,
       0,    0,    0,    0,    0,    0,    0,    0,
};
inline constexpr int32_t P_EG[64] = {
       0,    0,    0,    0,    0,    0,    0,    0,
      14,   11,   15,   15,   26,   25,   11,   -3,
      10,    8,   10,   13,   17,   15,    8,    5,
      13,    8,    4,    6,    7,    6,    6,    8,
      23,   14,   14,    8,   10,   11,   15,   17,
      46,   42,   42,   47,   46,   35,   41,   44,
      73,   72,   85,   77,   81,   86,   73,   73,
       0,    0,    0,    0,    0,    0,    0,    0,
};
inline constexpr int32_t N_MG[64] = {
     -46,  -31,  -34,  -29,  -19,  -25,  -34,  -52,
     -43,  -25,  -16,  -12,  -12,   -6,  -18,  -24,
     -29,   -9,   -4,    3,    6,    0,    1,  -16,
     -17,    4,   14,   19,   18,   19,    5,   -9,
     -23,    4,   13,   14,   17,   24,   11,  -15,
     -28,   -9,   11,   16,   15,    5,   -8,  -19,
     -46,  -27,   -4,    0,    1,   -3,  -19,  -44,
     -41,  -44,  -41,  -26,  -33,  -30,  -45,  -49,
};
inline constexpr int32_t N_EG[64] = {
     -50,  -40,  -33,  -22,  -23,  -29,  -35,  -51,
     -40,  -23,  -19,   -7,   -8,  -12,  -19,  -31,
     -34,  -14,   -7,    7,    6,   -3,   -9,  -29,
     -18,   -2,   13,   20,   23,   16,    9,  -15,
     -21,   -4,   13,   26,   26,   20,    3,  -12,
     -30,   -5,   12,   14,   17,   11,    0,  -36,
     -36,  -16,   -7,   17,   11,   -4,  -21,  -39,
     -51,  -43,  -30,  -29,  -24,  -28,  -37,  -58,
};
inline constexpr int32_t B_MG[64] = {
      -9,    7,  -13,  -11,   -9,  -19,   -9,  -18,
      -3,   -3,    9,   -8,   -7,    3,    2,   -5,
      -3,   14,  -13,    4,    1,   -7,   11,    3,
      -6,    2,    9,   10,   13,    7,    3,   -3,
     -11,    8,   -1,   10,    9,    8,    7,   -8,
      -4,    8,    6,   13,    9,    0,   -5,   -7,
      -7,  -10,    5,   -5,    0,   -1,   -7,   -8,
     -26,   -7,  -12,   -6,  -14,   -1,   -7,  -20,
};
inline constexpr int32_t B_EG[64] = {
     -32,  -27,  -15,  -14,  -14,  -17,  -33,  -28,
     -19,  -28,  -11,   -7,   -9,  -11,  -29,  -24,
     -17,   -1,   -9,   -1,    1,  -10,   -7,  -18,
     -17,   -1,    6,    8,    9,    6,    3,  -15,
     -13,    4,    7,   12,   10,   16,    1,   -8,
     -15,    1,   -2,    4,    5,    3,   -7,    0,
     -28,  -11,  -12,    5,    5,   -5,  -15,  -28,
     -41,  -19,  -27,   -9,  -10,  -27,  -24,  -41,
};
inline constexpr int32_t R_MG[64] = {
      -8,   -6,    0,    7,    8,    7,    1,  -10,
     -13,   -5,   -5,    1,    0,    4,    1,  -10,
     -17,   -6,   -6,   -1,    0,   -3,    0,  -12,
     -14,   -3,   -5,    0,   -3,   -1,   -2,  -15,
      -6,    7,   10,   16,   10,    7,    5,   -9,
      -3,   12,    3,    4,   10,    1,    3,   -6,
       5,    5,    9,   13,   17,    8,   11,   13,
       6,   -1,   -1,   -1,   -1,   -4,    5,    0,
};
inline constexpr int32_t R_EG[64] = {
     -12,  -10,   -9,  -14,  -14,  -11,  -14,  -18,
     -20,  -15,  -11,  -14,  -15,  -12,  -13,  -20,
     -11,   -4,   -7,   -9,  -10,  -11,   -4,   -9,
      -2,    5,    6,    1,    1,    4,    2,   -5,
       7,    9,   13,   17,   15,    8,    5,    4,
       7,    8,   11,   13,   11,    7,   -1,    8,
       3,    4,    9,    9,    8,   16,   10,    7,
      12,   15,   19,   16,   16,   22,   14,   23,
};
inline constexpr int32_t Q_MG[64] = {
       0,   -7,   -5,   -2,   -1,  -13,   -8,  -18,
      -6,   -4,    4,   -2,   -2,    5,    4,   -8,
      -4,    3,    2,   -5,   -8,    3,   11,   -2,
       2,    3,   -3,   -9,   -8,    8,   11,    5,
      -4,   -1,    3,   -9,   -2,    2,    7,    9,
      -4,   -2,    6,    5,    8,    6,   -3,   -3,
      -5,  -18,    5,    1,   -4,    4,    3,   -6,
     -14,   -7,   -6,   -7,   -3,  -14,  -11,  -20,
};
inline constexpr int32_t Q_EG[64] = {
     -60,  -54,  -48,  -34,  -37,  -47,  -56,  -70,
     -54,  -37,  -38,  -20,  -26,  -40,  -33,  -60,
     -42,  -17,  -14,  -11,  -10,  -14,  -24,  -41,
     -32,   -6,   -5,    8,   13,    4,   -5,  -20,
     -27,    3,    4,   18,   18,   16,    5,  -12,
     -39,  -16,   -8,    0,    7,   -8,  -19,  -28,
     -41,  -31,  -18,   -7,    2,  -17,  -24,  -48,
     -67,  -48,  -37,  -31,  -31,  -38,  -41,  -73,
};
inline constexpr int32_t K_MG[64] = {
      18,   40,   28,    3,   -8,    4,   34,   29,
      27,   21,   -2,    3,  -14,  -15,   19,   20,
      -7,  -18,  -19,  -31,  -20,  -18,  -20,   -8,
     -16,  -31,  -27,  -45,  -41,  -35,  -25,  -20,
     -31,  -41,  -42,  -47,  -47,  -33,  -35,  -38,
     -30,  -33,  -34,  -51,  -48,  -37,  -45,  -25,
     -24,  -43,  -36,  -49,  -53,  -38,  -44,  -23,
     -25,  -48,  -42,  -50,  -52,  -32,  -37,  -37,
};
inline constexpr int32_t K_EG[64] = {
     -53,  -31,  -21,  -26,  -39,  -29,  -32,  -68,
     -26,  -25,  -10,  -11,   -9,   -9,  -20,  -35,
     -37,  -11,    6,   10,    8,    3,  -10,  -31,
     -29,   -6,   28,   28,   23,   20,    0,  -25,
     -19,    3,   33,   38,   35,   36,    8,  -25,
     -25,   -4,   30,   27,   29,   28,   -4,  -24,
     -29,   -6,   -2,   -2,   -6,   -6,  -10,  -31,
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
       0,    0,    0,    1,   -1,    0,    4,    0,    0,    0,
       4,    5,   17,    2,    1,    2,    3,    0,    1,   -6,
       0,    3,  -45,   -4,    0,    0,    0,  -13,   -2,    0,
};
inline constexpr int32_t EXTRA_EG_WEIGHTS[30] = {
      60,    2,    3,    0,    0,   -6,    0,   12,   -5,    0,
       0,    0,    0,    0,    0,    0,    0,    0,    0,   -5,
       2,    6,  -45,    0,    0,    0,    0,    0,  -10,    0,
};
inline constexpr int32_t MG_MATERIAL_VALUES[6] = {100, 369, 386, 583, 1188, 0};
inline constexpr int32_t EG_MATERIAL_VALUES[6] = {114, 429, 446, 715, 1370, 0};
inline constexpr int32_t SEE_PIECE_VALUES[6] = {100, 369, 386, 583, 1188, 20000};
inline constexpr int32_t KNIGHT_MOBILITY_BONUS[9][2] = {
    { -17,  -26},
    { -12,  -19},
    {  -5,  -10},
    {   0,    0},
    {   3,    7},
    {   5,   12},
    {  10,   14},
    {  14,   14},
    {  19,   12},
};
inline constexpr int32_t BISHOP_MOBILITY_BONUS[14][2] = {
    { -10,  -18},
    {   2,  -12},
    {  13,   -4},
    {  21,    7},
    {  26,   18},
    {  29,   28},
    {  30,   35},
    {  30,   39},
    {  32,   41},
    {  36,   43},
    {  43,   43},
    {  49,   44},
    {  56,   45},
    {  62,   47},
};
inline constexpr int32_t ROOK_MOBILITY_BONUS[15][2] = {
    { -27,  -32},
    {  -5,   -4},
    {  10,   19},
    {  13,   35},
    {  12,   47},
    {  13,   54},
    {  15,   60},
    {  20,   64},
    {  24,   68},
    {  26,   73},
    {  28,   77},
    {  29,   80},
    {  32,   82},
    {  35,   82},
    {  38,   82},
};
inline constexpr int32_t QUEEN_MOBILITY_BONUS[28][2] = {
    { -26,  -10},
    { -10,   -2},
    {   4,    5},
    {  14,   11},
    {  21,   18},
    {  26,   24},
    {  30,   31},
    {  33,   37},
    {  37,   43},
    {  41,   50},
    {  43,   56},
    {  46,   60},
    {  47,   64},
    {  48,   67},
    {  48,   69},
    {  48,   71},
    {  48,   73},
    {  48,   74},
    {  49,   74},
    {  51,   74},
    {  54,   74},
    {  57,   75},
    {  61,   76},
    {  64,   78},
    {  66,   81},
    {  70,   86},
    {  73,   90},
    {  77,   94},
};
inline constexpr int32_t OUTPOST_BONUS_KNIGHT[8][2] = {
    {   0,    0},
    {   0,    0},
    {  12,    2},
    {  23,   17},
    {  38,   25},
    {  34,   19},
    {  21,    1},
    {   0,    0},
};
inline constexpr int32_t OUTPOST_BONUS_BISHOP[8][2] = {
    {   0,    0},
    {   0,    0},
    {   4,    5},
    {  26,   13},
    {  32,   17},
    {  26,   20},
    {   8,    1},
    {   0,    0},
};
inline constexpr int32_t PASSED_PAWN_BONUS[8][2] = {
    {   0,    0},
    {  -5,   13},
    {  -2,   14},
    {   2,   33},
    {  24,   54},
    {  58,   96},
    { 125,   83},
    {   0,    0},
};
inline constexpr int32_t ISOLATED_PAWN_PENALTY[2] = {0, -12};
inline constexpr int32_t DOUBLED_PAWN_PENALTY[2] = {-9, -23};
inline constexpr int32_t WEAK_LEVER_PENALTY[2] = {-5, -27};
inline constexpr int32_t WEAK_UNOPPOSED_PENALTY[2] = {-10, -8};
inline constexpr int32_t BACKWARD_PAWN_PENALTY[2] = {2, -6};
inline constexpr int32_t CONNECTED_BONUS[8] = {0, 2, 7, 6, 10, 26, 68, 0};
inline constexpr int32_t CONNECTED_BONUS_EG[8] = {0, 7, 4, 13, 16, 18, 25, 0};
inline constexpr int32_t PASSED_CONNECTED_BONUS[8] = {0, 0, 0, -1, 6, 22, 52, 0};
inline constexpr int32_t PASSED_PHALANX_BONUS[8] = {0, 0, 2, 5, 13, 38, 74, 0};
inline constexpr int32_t SHELTER_STRENGTH[4][8] = {
    {  19,   53,   58,   44,   30,   20,   32,    0},
    { -21,   30,   20,  -29,  -21,   -8,  -47,    0},
    {   2,   52,   18,   11,   22,   -1,  -47,    0},
    { -30,   -2,  -13,  -18,  -24,  -50, -145,    0},
};
inline constexpr int32_t UNBLOCKED_STORM[4][8] = {
    { -63,  234,   80,  -57,  -42,  -31,  -32,    0},
    { -39,   16,  -79,  -32,  -22,   -2,  -12,    0},
    {   7,  -38, -106,  -13,    7,   16,   12,    0},
    {  -1,    3,  -71,    5,    3,   17,   17,    0},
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
      21,  446,  458,  373,  410,  136,   80,   43,
      51,  539,   79,    0,   64,    3,    4,    6,
     -12,  -56,   -2,  141, 18096,  110,   20,    9,
     -42,  -31,    9,    6,    2,    3,    4,  -10,
       8,    1,    8,    3,  369,  429,  386,  446,
     583,  715, 1188, 1370,   65,   80,    2,   33,
      24,   54,   58,   96,  125,   83,   55,   22,
      32,   24,  867,    0, 6000,   10,    5,   20,
      74,   45,    8,    6,   28,    9,    6,   15,
      24,   27,   42,   29,   51,   41,   43,   73,
       4,   22,   22,   28,   25,   25,    1,   20,
      38,   22,   18,   33,   33,   17,    3,    3,
      23,   19,  800,    3,    1,    6,   14,    0,
       1,   20,   12,   11,    2,    2,    2,   22,
       6,    9,    7,    8,    8,   10,   27,   15,
       0,   32,   13,   -6,  -76,  -44,    7,    4,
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
inline constexpr int32_t CONNECTED_SUPPORT_WEIGHT = 11;
inline constexpr int32_t CONNECTED_SUPPORT_WEIGHT_EG = 3;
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

// === HCE v8 Structural Architecture (v8b_t1t2_l2e9) ===
#define HAS_HCE_V8_STRUCTURAL 1

namespace hce_v8_detail {
inline constexpr uint64_t pack_v8(int32_t mg, int32_t eg) {
    return (uint64_t(uint32_t(eg)) << 32) + uint64_t(int64_t(mg));
}
struct OWN_P_T { uint64_t v[2][48]; };
inline constexpr int32_t OWN_P_MG[2][48] = {
    {
          -6,    2,    3,    7,    2,    1,   -2,    3,
          -4,    2,   -1,    3,    2,    4,    3,    0,
          -4,   -4,    1,    3,   -8,    0,    3,   -6,
          -2,    1,    2,    7,  -10,    0,    2,   -3,
           0,    0,    0,    0,    0,    1,   -1,   -4,
           0,    0,    0,    1,    0,    0,    0,    1,
    },
    {
         -10,   -7,   -1,   -5,   -1,    0,    7,    9,
          -7,   -3,   -2,   -6,   -3,    0,    8,    9,
          -2,    1,   -2,   -3,   -1,   -1,    6,    7,
          -1,    2,    4,    3,   -2,   -4,    3,   12,
          -4,   -8,   -3,    2,    2,    0,   -6,    5,
           0,   -2,   -1,    1,    1,    0,   -2,    0,
    },
};
inline constexpr int32_t OWN_P_EG[2][48] = {
    {
           5,    2,   -4,    1,   -2,   -5,    1,    9,
           0,    0,   -1,   -1,    7,   -1,    1,    2,
           1,   -1,   -1,   -1,    9,    1,    5,    2,
          -1,   -1,   -2,   -1,    7,   -1,    4,    2,
           0,   -3,   -3,   -6,    0,   -1,    0,   -2,
          -3,   -3,   -3,   -1,   -1,   -2,   -2,   -3,
    },
    {
           2,   -1,   -2,   -3,    2,    7,    0,   -6,
           0,   -2,   -2,   -1,    1,    7,    0,    0,
          -2,   -4,   -1,    1,    0,    4,    1,    2,
          -1,   -5,   -1,    3,    2,    7,    2,    6,
          -1,   -5,   -6,   -7,   -4,    7,    6,    9,
          -7,   -3,   -5,    1,    1,    0,   -3,   -1,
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
           3,    2,    3,    3,   -1,   -3,   -4,   -9,
           0,    0,    1,   -1,   -5,    0,    7,   -4,
          -2,    1,   -2,   -2,   -7,    1,    1,   -4,
           1,    5,    2,    3,   -4,    1,    4,    4,
           0,    1,    1,    0,    0,    0,    0,    0,
           0,    0,    0,    0,    0,    0,    0,    0,
    },
    {
          10,    9,    6,    6,    2,   -1,   -6,   -5,
           8,    7,    6,    8,    9,    0,   -5,   -6,
           2,    4,    2,    3,    3,   -1,   -5,   -6,
          -1,   -1,   -4,   -6,    2,    0,  -10,  -14,
          -5,   -7,   -1,   -1,    2,   -1,   -8,   -1,
           1,    0,    1,    2,    2,    0,   -1,    1,
    },
};
inline constexpr int32_t ENE_P_EG[2][48] = {
    {
           3,    1,   -3,    0,   -2,   -3,    2,    7,
           1,   -1,   -1,    5,    0,    0,    0,   -1,
           1,    0,    1,    7,    1,    2,    1,   -2,
           2,    0,    1,    7,    1,    0,   -2,   -2,
           2,    1,    4,   -4,   -6,   -4,   -2,   -1,
          -3,   -1,   -1,   -1,   -2,   -3,   -2,   -3,
    },
    {
           2,   -2,   -4,   -1,    2,    0,    4,    3,
           2,    0,    0,   -2,    1,    0,    2,    2,
           5,    4,   -1,   -1,    1,   -2,    1,    1,
           4,    5,    0,   -5,    0,   -3,    2,    3,
           7,    8,    8,   -2,   -2,  -12,   -9,   -4,
          -3,    0,    0,    2,    0,   -6,   -7,   -5,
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
          -1,    5,   -2,    1,    1,    0,    1,   -1,
          -1,   -1,   -1,    3,   -2,   -3,   -1,   -1,
           2,    2,   -1,    0,   -1,    1,   -3,   -1,
           0,   -1,    1,    0,    0,   -2,    5,    2,
           2,    3,    1,   -1,   -1,    0,   -1,    6,
          -2,   -3,    1,   -3,    2,    1,   -7,   -1,
           2,   -1,    1,    0,    2,    1,    0,    0,
          -3,    0,   -1,    0,    0,    0,    0,   -1,
    },
    {
           3,   -1,   -2,   -3,   -3,    3,    0,    1,
           3,   -8,   -2,   -3,    2,    4,   10,    4,
          -2,   -3,   -4,    2,    0,    6,    4,    2,
           1,    4,    1,   -3,    7,    0,    4,    1,
          -1,    4,   -1,    3,    2,    0,    4,   -3,
           2,   -3,   -2,   -1,    2,   -2,   -1,   -1,
          -5,  -10,   -1,   -1,   -2,   -1,   -4,    1,
           0,    0,    0,   -1,    0,    0,    0,    0,
    },
    {
           4,    7,    1,    0,    4,    3,   -3,   -3,
         -10,   -4,   -3,   -1,    1,    7,    4,   -4,
          -2,   -3,   -4,    0,   -1,   -1,    1,   -4,
          -4,   -5,   -6,   -2,    0,   -2,    1,    0,
          -1,    1,    2,    8,    9,    8,    0,    0,
          -4,    9,    2,   11,    8,    2,    2,   -1,
          -2,   -8,   -1,    1,   -4,    0,   -1,   -1,
           0,    0,   -3,   -3,   -2,   -1,    0,    0,
    },
    {
           4,   -1,   -1,    2,    2,    1,    0,    1,
          -1,    1,    2,    0,    2,    5,    0,    0,
          -2,    1,    0,    2,    0,   -2,   -1,   -1,
          -3,    3,    1,    1,    0,   -1,   -3,    0,
          -3,    1,   -1,   -1,   -5,    2,    2,   -2,
          -1,    0,   -4,    1,   -1,   -1,    1,   -3,
          -2,   -6,    1,   -3,    0,    2,   -1,    3,
           1,    1,    1,    1,    1,    1,    1,    2,
    },
};
inline constexpr int32_t OWN_NP_EG[4][64] = {
    {
           0,   -1,   -1,    1,    2,    0,   -1,   -1,
           0,   -2,   -3,   -3,    0,   -3,    0,    1,
          -5,   -4,   -3,    0,   -2,   -1,    0,   -3,
          -1,   -1,   -2,   -1,    0,    1,   -1,    2,
           2,   -4,    0,    1,    1,    0,    1,    3,
           0,   -2,    3,    0,    1,    4,   -1,    4,
           1,    0,    0,    1,    4,    2,    1,    1,
          -3,    1,    2,    2,    2,    2,    0,   -1,
    },
    {
          -1,    3,   -4,   -2,    2,    2,    2,   -2,
          -1,   -5,   -4,   -3,    1,   -2,    2,  -10,
          -1,   -6,   -4,    0,   -1,    0,   -1,    2,
          -1,   -4,   -2,   -2,   -1,    0,   -1,    2,
           2,   -2,   -6,   -1,   -1,   -1,    1,    2,
           1,   -2,   -2,    0,    3,    0,    4,    1,
           2,    0,    5,   -1,    0,    4,    1,    5,
           3,    3,    4,    3,    3,    4,    3,    2,
    },
    {
          -2,   -2,   -3,   -2,    0,    1,    0,   -2,
           0,   -5,   -2,   -1,   -2,   -3,   -2,   -2,
          -2,   -2,    1,    0,    0,    0,   -1,   -6,
           0,   -1,   -1,   -1,    4,    1,    2,   -1,
           1,    0,    1,   -1,    0,    1,    1,    2,
           1,    1,    1,   -1,    0,    3,    1,   -1,
           1,    2,    1,    1,    1,   -3,    1,    0,
           3,    3,    0,    1,    3,    3,    5,    1,
    },
    {
          -1,   -2,   -3,   -5,   -7,   -3,   -1,    1,
           0,   -4,   -9,   -9,   -4,  -13,   -8,    0,
           1,   -5,   -3,   -6,   -4,   -1,   -4,   -1,
          -2,   -2,   -6,   -7,    0,    0,    2,    4,
           2,    0,   -5,   -6,   -1,    0,    6,    8,
           4,   -1,   -2,    0,    0,    4,    5,    9,
           5,    5,    0,    0,    2,    6,    2,    9,
           7,    6,    6,    5,    7,    6,    4,    7,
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
          -1,    3,   -1,    2,    1,   -2,    2,   -1,
          -1,   -2,   -3,   -1,    1,   -1,    0,   -2,
           3,   -3,    1,   -3,    2,   -1,    2,   -2,
           3,   -2,   -1,    0,    0,    0,    6,   -1,
           1,    1,    1,   -3,    2,    0,    1,    6,
          -1,   -2,    2,   -4,    3,    1,   -7,   -1,
           2,   -1,    1,    1,    2,    0,    0,    0,
          -3,    0,   -1,    0,    0,    0,    0,   -1,
    },
    {
           5,    0,    4,   -2,   -4,   -2,    0,   -1,
           3,   10,    4,    3,   -4,   -1,  -10,    3,
           5,    6,    7,    0,    2,   -7,   -6,   -3,
           0,    4,    1,    6,   -2,    0,    4,    2,
           0,    3,    0,   -1,    5,   -1,    4,   -5,
           2,    0,   -2,   -2,    3,   -2,   -3,   -2,
          -4,  -12,   -3,   -1,   -1,    0,   -2,    0,
           0,    0,    0,    0,    0,    0,    0,    0,
    },
    {
          -1,   -5,    2,    4,    0,    2,    3,    2,
          -8,   -2,    1,    0,    1,    3,    3,   -6,
          -2,   -2,   -4,   -2,    1,   -1,    1,   -5,
          -2,   -5,   -5,    1,   -3,   -3,    1,   -1,
          -1,   -1,    4,    8,    9,    7,    1,    0,
          -3,    9,    4,   13,    6,    1,    2,   -2,
          -1,   -8,   -1,    0,   -3,    0,   -1,   -1,
           0,    0,   -3,   -3,   -2,    0,    0,    0,
    },
    {
           3,   -2,    1,    2,    3,   -1,    0,    1,
          -2,   -2,    2,    2,    0,    5,    1,    1,
          -2,   -1,    1,    0,    2,   -2,    1,   -1,
          -2,    2,    2,    4,   -2,   -1,   -1,    0,
           0,    0,   -1,   -2,   -3,    2,    3,   -6,
           1,    2,   -2,    1,   -1,   -2,    0,   -5,
           1,   -5,    0,   -3,   -1,    2,   -1,    1,
           2,    1,    1,    1,    1,    1,    1,    1,
    },
};
inline constexpr int32_t ENE_NP_EG[4][64] = {
    {
          -1,   -3,   -1,    2,    1,    1,    0,   -1,
          -1,   -2,   -2,   -1,   -1,   -3,    1,    2,
          -8,   -2,    0,   -3,    2,   -4,   -2,   -1,
          -1,   -1,   -1,    0,    0,    1,   -1,    2,
           2,   -2,    0,    0,    2,    1,   -1,    3,
           1,    0,    1,    1,    1,    5,   -2,    2,
           1,    0,   -2,    2,    4,    3,    1,    1,
          -3,    1,    2,    2,    3,    1,    0,   -1,
    },
    {
          -1,    2,    0,    1,   -1,   -1,    3,   -2,
          -1,   -1,   -3,   -2,   -1,   -3,   -3,  -10,
          -1,   -2,   -1,    0,    0,   -3,   -5,    2,
           0,   -1,   -2,   -4,    0,   -1,   -3,    0,
           4,   -2,   -2,   -3,    1,   -5,    2,    1,
           3,    1,   -3,   -1,    3,    1,    2,    0,
           5,    0,    5,    0,   -1,    4,    2,    3,
           4,    4,    6,    5,    2,    3,    2,    1,
    },
    {
           1,    0,    1,    1,   -3,   -4,   -1,   -4,
           1,   -1,    0,   -1,   -2,   -5,   -5,   -3,
          -2,    0,    1,    1,   -1,   -1,   -3,   -7,
           2,    3,    3,    4,    0,   -3,   -1,   -2,
           2,    3,    3,    0,   -1,   -1,   -1,    1,
           1,    2,    3,    1,   -2,    1,    0,   -2,
           1,    2,   -1,    3,    0,   -1,    1,    0,
           3,    6,    3,    2,    2,    0,    2,    1,
    },
    {
          -1,   -3,   -2,   -8,   -7,   -3,    0,    1,
          -1,   -7,  -11,   -6,   -7,  -12,   -7,    1,
           0,   -4,   -3,   -4,   -5,    0,   -4,    0,
          -1,   -3,   -7,   -2,   -4,    1,    3,    4,
           2,   -1,   -5,   -7,    0,    1,    7,    8,
           5,    0,   -1,    0,    0,    3,    4,    9,
           7,    6,    1,    1,    1,    5,    1,    7,
           8,    7,    8,    7,    6,    4,    3,    6,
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
       6,   10,    8,   -8,  -16,  -14,   -1,    5,
      -1,   -4,    4,  -16,  -14,   -2,   -2,    4,
       0,    2,    3,    0,    1,    9,   20,   -1,
       0,    1,    0,    0,    0,    1,    3,    0,
       0,    0,    0,    0,    0,    0,    0,    0,
       0,    0,    0,    0,    0,    0,    0,    0,
       0,    0,    0,    0,    0,    0,    0,    0,
       0,    0,    0,    0,    0,    0,    0,    0,
};
inline constexpr int32_t KREL_EG[64] = {
      -5,  -10,   -5,  -10,   -5,    2,    0,   -1,
      -4,   -3,   -4,   -7,   -2,    3,    2,    0,
       1,    0,   -4,   -5,    0,    4,   -1,   -1,
       1,    5,   -5,   -6,   -1,    0,    5,   -1,
       8,   10,   -1,   -9,   -6,   -5,    6,    6,
       3,   15,    3,   -2,   -2,    2,   10,    3,
       0,    4,    4,    1,    1,    1,    2,   -1,
       0,    0,    0,    0,    0,    0,    0,    0,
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
       0,    0,    0,   -1,    0,    0,    0,    0,    0,
       0,    0,   -4,    0,    0,    5,    0,    0,    8,
       0,    0,    0,    2,    0,    0,    0,    0,    0,
       0,   -7,    0,   -9,    0,    0,    0,    0,    4,
};
inline constexpr int32_t V8_STRUCT_EG[45] = {
       0,    0,    0,    0,    0,    0,    0,    0,    0,
       0,    0,    0,   22,    0,    0,    0,    0,    0,
       0,    0,  -12,    0,    0,    2,    0,    0,    0,
       0,    0,    0,   -2,    0,    0,    0,    0,    0,
       0,    0,    0,   -8,    0,    0,    0,    0,    6,
};
