"""Export shared constant tables from the Python/Numba engine into a C++ header.

Single source of truth stays in chess_numba; re-run this after changing
Zobrist keys, magic numbers, PST, HCE, or search constants:

    python tools/export_tables.py [--repo ../chess_numba/chess_numba]
"""
import argparse
import os
import sys

def _detect_default_repo(root):
    for cand in (
        os.path.dirname(root),
        os.path.join(root, "..", "chess_numba", "chess_numba"),
        os.path.join(root, "..", "chess_numba"),
    ):
        norm = os.path.normpath(cand)
        if os.path.isdir(os.path.join(norm, "chess_engine", "classical")):
            return norm
    return os.path.normpath(os.path.join(root, "..", "chess_numba", "chess_numba"))


HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
DEFAULT_REPO = _detect_default_repo(ROOT)
OUT_PATH = os.path.join(ROOT, "src", "tables_generated.h")


def _fmt_u64_array(name, values, per_line=4):
    vals = [f"0x{int(v) & 0xFFFFFFFFFFFFFFFF:016x}ULL" for v in values]
    lines = [", ".join(vals[i:i + per_line]) for i in range(0, len(vals), per_line)]
    body = ",\n    ".join(lines)
    return f"inline constexpr uint64_t {name}[{len(vals)}] = {{\n    {body},\n}};\n"


def _fmt_u64_2d(name, rows, per_line=4):
    out = [f"inline constexpr uint64_t {name}[{len(rows)}][{len(rows[0])}] = {{"]
    for row in rows:
        vals = [f"0x{int(v) & 0xFFFFFFFFFFFFFFFF:016x}ULL" for v in row]
        lines = [", ".join(vals[i:i + per_line]) for i in range(0, len(vals), per_line)]
        out.append("    {\n        " + ",\n        ".join(lines) + ",\n    },")
    out.append("};\n")
    return "\n".join(out)


def _fmt_i32_array(name, values, per_line=8):
    vals = [str(int(v)) for v in values]
    lines = [", ".join(vals[i:i + per_line]) for i in range(0, len(vals), per_line)]
    body = ",\n    ".join(lines)
    return f"inline constexpr int32_t {name}[{len(vals)}] = {{\n    {body},\n}};\n"


def _fmt_i32_2d(name, rows):
    out = [f"inline constexpr int32_t {name}[{len(rows)}][{len(rows[0])}] = {{"]
    for row in rows:
        out.append("    {" + ", ".join(str(int(v)) for v in row) + "},")
    out.append("};\n")
    return "\n".join(out)


def _fmt_u8_array(name, values, per_line=16):
    vals = [str(int(v)) for v in values]
    lines = [", ".join(vals[i:i + per_line]) for i in range(0, len(vals), per_line)]
    body = ",\n    ".join(lines)
    return f"inline constexpr uint8_t {name}[{len(vals)}] = {{\n    {body},\n}};\n"


def _fmt_u64_scalar(name, val):
    return f"inline constexpr uint64_t {name} = 0x{int(val) & 0xFFFFFFFFFFFFFFFF:016x}ULL;\n"


def _fmt_i32_scalar(name, val):
    return f"inline constexpr int32_t {name} = {int(val)};\n"


def _fmt_bool_scalar(name, val):
    return f"inline constexpr bool {name} = {'true' if bool(val) else 'false'};\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", default=DEFAULT_REPO, help="path to chess_numba repo root")
    args = ap.parse_args()
    sys.path.insert(0, os.path.abspath(args.repo))

    from chess_engine.classical import zobrist, constants as C, move_generator as mg
    from tune_eval_match.eval_weights import default_eval_weights

    see_vals = [int(C.MG_MATERIAL_VALUES[i]) for i in range(5)] + [20000]
    def_ew = default_eval_weights(C).tolist()
    if hasattr(C, "default_search_tune_hce_array"):
        def_tune_hce = C.default_search_tune_hce_array().tolist()
    else:
        def_tune_hce = C.default_search_tune_array().tolist()
    if hasattr(C, "default_search_tune_nnue_array"):
        def_tune_nnue = C.default_search_tune_nnue_array().tolist()
    else:
        def_tune_nnue = list(def_tune_hce)
        nnue_overrides = getattr(C, "NNUE_SEARCH_TUNE_OVERRIDES", None)
        if isinstance(nnue_overrides, dict) and nnue_overrides:
            from tune_search.search_param_registry import get_spec

            for k, v in nnue_overrides.items():
                spec = get_spec(k)
                if spec.is_runtime and spec.runtime_index is not None:
                    def_tune_nnue[int(spec.runtime_index)] = int(round(v))

    search_i32_names = [
        "STAGE_TT_MOVE", "STAGE_GEN_CAPTURES", "STAGE_GOOD_CAPTURES", "STAGE_GEN_QUIETS",
        "STAGE_GOOD_QUIETS", "STAGE_BAD_CAPTURES", "STAGE_BAD_QUIETS", "STAGE_DONE",
        "SCORE_MIN", "SCORE_MAX", "SCORE_TT_MOVE", "GOOD_QUIET_THRESHOLD",
        "CAPTURE_ORDER_VICTIM_MULT", "CAPTURE_ORDER_AGGRESSOR_MULT", "CAPTURE_GOOD_SEE_DIV",
        "QS_EVASION_CAPTURE_BUCKET", "QS_EVASION_QUIET_CLAMP",
        "HISTORY_MAX_MAIN", "HISTORY_MAX_BUTTERFLY", "HISTORY_MAX_CAPTURE",
        "HISTORY_MAX_CONTINUATION", "HISTORY_MAX_PAWN",
        "PAWN_HISTORY_SIZE", "PAWN_HISTORY_MASK", "FIFTY_MOVE_RULE_LIMIT",
        "ORDERING_WEIGHT_MAIN", "ORDERING_WEIGHT_PAWN", "ORDERING_WEIGHT_BUTTERFLY",
        "ORDERING_WEIGHT_CONT_1", "ORDERING_WEIGHT_CONT_2", "ORDERING_WEIGHT_CONT_3",
        "ORDERING_WEIGHT_CONT_4", "ORDERING_WEIGHT_CONT_5",
        "HISTORY_WEIGHT_MAIN", "HISTORY_WEIGHT_CONT_1", "HISTORY_WEIGHT_CONT_2",
        "HISTORY_WEIGHT_CONT_3", "HISTORY_WEIGHT_CONT_4", "HISTORY_WEIGHT_CONT_5",
        "HISTORY_PRUNE_CONT1_FLOOR",
        "LOW_PLY_HISTORY_SIZE", "LOW_PLY_HISTORY_MOVE_SLOTS", "LOW_PLY_HISTORY_MASK",
        "LOW_PLY_HISTORY_MAX", "LOW_PLY_HISTORY_AGE_RESET",
        "HISTORY_QUIET_MALUS_SCALE_NUM", "HISTORY_QUIET_MALUS_SCALE_DEN",
        "HISTORY_QUIET_MALUS_DECAY_NUM", "HISTORY_QUIET_MALUS_DECAY_DEN",
        "HISTORY_PAWN_BONUS_NUM", "HISTORY_PAWN_MALUS_NUM", "HISTORY_PAWN_SCALE_DEN",
        "HISTORY_PAWN_MALUS_THRESHOLD",
        "HISTORY_LPH_SCALE_NUM", "HISTORY_LPH_SCALE_DEN",
        "HISTORY_AGE_MAIN_NUM", "HISTORY_AGE_MAIN_DEN",
        "HISTORY_BONUS_SCALE", "HISTORY_BONUS_CAP", "HISTORY_MALUS_CAP",
        "HISTORY_NODE_WIDTH_DIV",
        "CAPTURE_MALUS_SCALE_NUM", "CAPTURE_MALUS_SCALE_DEN",
        "FAIL_LOW_MIN_LEGAL_MOVES",
        "CHECK_BONUS", "CHECK_SEE_THRESHOLD", "LPH_ORDER_SCALE",
        "QUIET_THREAT_BY_LESSER_MULT", "PRIOR_CAPTURE_FAIL_LOW_BONUS",
        "CORRECTION_HISTORY_SIZE", "CORRECTION_HISTORY_MASK",
        "CORRECTION_COLOR_SIZE", "CORRECTION_COLOR_MASK", "CORRECTION_COLOR_SHIFT",
        "CORRECTION_HISTORY_LIMIT", "CORRECTION_HISTORY_DIVISOR",
        "CORRECTION_HISTORY_PAWN_WEIGHT", "CORRECTION_HISTORY_MINOR_WEIGHT",
        "CORRECTION_HISTORY_NON_PAWN_WEIGHT", "CORRECTION_HISTORY_UPDATE_DEPTH",
        "CORRECTION_HISTORY_CNTCV_FALLBACK", "CORRECTION_HISTORY_OUTER_SCALE",
        "CORRECTION_CNTCV_WEIGHT", "CORRECTION_BONUS_HAS_MOVE_DIV",
        "CORRECTION_BONUS_NO_MOVE_DIV",
        "CORRECTION_MINOR_SCALE_NUM", "CORRECTION_MINOR_SCALE_DEN",
        "CORRECTION_NP_SCALE_NUM", "CORRECTION_NP_SCALE_DEN",
        "CORRECTION_CONT_2PLY_NUM", "CORRECTION_CONT_4PLY_NUM", "CORRECTION_CONT_SCALE_DEN",
        "ASPIRATION_WINDOW_MIN", "ASPIRATION_WINDOW_BASE", "ASPIRATION_WINDOW_GROW_NUM",
        "ASPIRATION_EMA_SCALE", "ASPIRATION_EMA_CHI_NUM", "ASPIRATION_EMA_CHI_DEN",
        "ASPIRATION_EMA_MIN_WEIGHT", "ASPIRATION_EMA_MAX_WEIGHT",
        "ASPIRATION_WINDOW_SCALE_DIV",
        "MIN_SINGULAR_DEPTH", "SINGULAR_DOUBLE_EXT_MULTIPLIER",
        "SINGULAR_TT_DEPTH_SLACK", "SINGULAR_MARGIN_BASE", "SINGULAR_TTPV_BONUS",
        "SINGULAR_MARGIN_DIV", "SINGULAR_DOUBLE_EXT_MIN_DEPTH",
        "CAP_FP_MAX_LMR_DEPTH", "CAP_FP_BASE", "CAP_FP_LMR_MULT",
        "CAP_FP_CAPTHIST_NUM", "CAP_FP_CAPTHIST_DEN", "CAP_SEE_CAPTHIST_DEN",
        "MAX_QUIESCENCE_DEPTH", "RAZORING_MAX_DEPTH",
        "NMP_MIN_DEPTH", "NMP_MIN_SIDE_NON_PAWNS", "NMP_BETA_FLOOR",
        "NMP_EVAL_MARGIN_MAX",
        "LMR_MIN_DEPTH", "LMR_MIN_QUIET_MOVE_INDEX", "LMR_TABLE_SCALE_PERCENT",
        "LMR_NOT_IMP_NUM", "LMR_NOT_IMP_DEN", "LMR_REDUCTION_BASE_ADD",
        "LMR_TTPV_INCREASE", "LMR_TTPV_DECREASE_BASE", "LMR_TTPV_PV_BONUS",
        "LMR_TT_SCORE_GT_ALPHA", "LMR_TT_DEPTH_GE", "LMR_TT_DEPTH_GE_CUT",
        "LMR_ADVANCED_PAWN_RELIEF", "LMR_ADVANCED_PAWN_WHITE_RANK",
        "LMR_ADVANCED_PAWN_BLACK_RANK",
        "LMR_CUTOFF_CNT_BASE", "LMR_CUTOFF_CNT_EXTRA", "LMR_ALLNODE_EXTRA",
        "LMR_CORRECTION_DIVISOR", "LMR_ALLNODE_SCALE_NUM",
        "LMR_ALLNODE_SCALE_DENOM_BASE", "LMR_ALLNODE_SCALE_DENOM_OFFSET",
        "LMR_D_MAX_EXTRA", "LMR_CAPTURE_VICTIM_SCALE", "LMR_CAPTURE_VICTIM_DIV",
        "LMR_STAT_SCORE_DIV", "LMR_DIVISOR_MIN_DEPTH",
        "LMR_RESEARCH_DEEPER_MARGIN", "LMR_RESEARCH_SHALLOWER_MARGIN",
        "PROBCUT_R_IMPROVING", "PROBCUT_R_NOT_IMPROVING", "PROBCUT_TT_SHORTCUT_MARGIN",
        "QS_MOVE_COUNT_LIMIT", "QS_SMOOTH_DIV",
        "QS_STANDPAT_SMOOTH_A", "QS_STANDPAT_SMOOTH_B",
        "QS_FAILHIGH_SMOOTH_A", "QS_FAILHIGH_SMOOTH_B",
        "HINDSIGHT_REDUCE_MIN_PRIOR", "HINDSIGHT_INCREASE_MIN_PRIOR",
        "HINDSIGHT_EVAL_SUM_MARGIN",
        "DISSONANCE_TT_DEPTH_SLACK", "FP_DISSONANCE_THRESHOLD", "FP_MAX_LMR_DEPTH",
        "TT_SIZE_MB", "TT_CUTOFF_HALFMOVE_MAX", "TT_CONSISTENCY_MIN_DEPTH",
        "TT_DEEP_VERIFY_DEPTH", "TT_PENALIZE_MIN_DEPTH",
        "TT_CUT_PRIOR_QUIET_MALUS", "TT_CUT_PRIOR_QUIET_MAX_MC",
        "IIR_MIN_DEPTH", "LMP_MIN_LIMIT", "STOP_CHECK_MASK",
    ]
    search_bool_names = [
        "ENABLE_CHECK_SEE_GATE", "ENABLE_CONTINUATION_HISTORY_PRUNING",
        "ENABLE_DELTA_PRUNING", "ENABLE_IIR", "ENABLE_SINGULAR_EXTENSIONS",
        "ENABLE_MATE_DISTANCE_PRUNING", "ENABLE_HISTORY_PRUNING",
        "ENABLE_HIST_LMR_DEPTH_PRUNING", "ENABLE_CAPTURE_FUTILITY",
        "ENABLE_PROBCUT_TT_SHORTCUT", "ENABLE_SEE_IN_QUIESCENCE",
    ]

    parts = [
        "// AUTO-GENERATED by tools/export_tables.py -- DO NOT EDIT BY HAND.\n",
        "// Source repo: chess_numba (chess_engine/classical + tune_eval_match)\n",
        "#pragma once\n#include <cstdint>\n\nnamespace gen {\n\n",
        "// zobrist.py\n",
        _fmt_u64_2d("PIECE_SQUARE_KEYS", zobrist.PIECE_SQUARE_KEYS.tolist()),
        _fmt_u64_scalar("SIDE_TO_MOVE_KEY", zobrist.SIDE_TO_MOVE_KEY),
        "\n",
        _fmt_u64_array("EN_PASSANT_FILE_KEYS", zobrist.EN_PASSANT_FILE_KEYS.tolist()),
        _fmt_u64_array("CASTLING_RIGHTS_KEYS", zobrist.CASTLING_RIGHTS_KEYS.tolist()),
        _fmt_u64_array("RULE50_KEYS", zobrist.RULE50_KEYS.tolist()),
        "\n// move_generator.py\n",
        _fmt_u64_array("BISHOP_MAGIC_NUMBERS", mg.BISHOP_MAGIC_NUMBERS.tolist()),
        _fmt_u64_array("ROOK_MAGIC_NUMBERS", mg.ROOK_MAGIC_NUMBERS.tolist()),
        _fmt_u8_array("BISHOP_RELEVANT_BITS", mg.BISHOP_RELEVANT_BITS.tolist()),
        _fmt_u8_array("ROOK_RELEVANT_BITS", mg.ROOK_RELEVANT_BITS.tolist()),
        "\n// HCE masks & bitboards (shared across official C++ HCE, candidate, and legacy builds)\n",
        _fmt_u64_array("KING_FLANKS", C.KING_FLANKS.tolist()),
        _fmt_u64_scalar("DARK_SQUARES", C.DARK_SQUARES),
        _fmt_u64_scalar("LIGHT_SQUARES", C.LIGHT_SQUARES),
        _fmt_u64_scalar("QUEEN_SIDE_BB", C.QUEEN_SIDE_BB),
        _fmt_u64_scalar("KING_SIDE_BB", C.KING_SIDE_BB),
        _fmt_u64_scalar("PINNED_UNCOMPUTED_SENTINEL", C.PINNED_UNCOMPUTED_SENTINEL),
        "\n// Core phase & score constants (shared)\n",
        _fmt_i32_scalar("PHASE_MIDGAME", C.PHASE_MIDGAME),
        _fmt_i32_scalar("MAX_PHASE", C.MAX_PHASE),
        _fmt_i32_scalar("PHASE_ENDGAME_RATIO_NUM", C.PHASE_ENDGAME_RATIO_NUM),
        _fmt_i32_scalar("PHASE_ENDGAME_RATIO_DEN", C.PHASE_ENDGAME_RATIO_DEN),
        _fmt_i32_scalar("SCALE_FACTOR_NORMAL", C.SCALE_FACTOR_NORMAL),
        _fmt_i32_scalar("SCALE_FACTOR_DRAW", C.SCALE_FACTOR_DRAW),
        _fmt_i32_scalar("VALUE_KNOWN_WIN", C.VALUE_KNOWN_WIN),
        _fmt_i32_scalar("MATE_SCORE", C.MATE_SCORE),
        _fmt_i32_scalar("MATE_IN_MAX_PLY", C.MATE_IN_MAX_PLY),
        _fmt_i32_scalar("LAZY_EVAL_THRESHOLD", C.LAZY_EVAL_THRESHOLD),
        "\n#if !defined(USE_LEGACY_HCE) && !defined(USE_HCE_REDESIGN)\n"
        "#define USE_HCE_REDESIGN 1\n"
        "#endif\n\n"
        "#if defined(USE_HCE_CANDIDATE)\n"
        '#include "hce_params_candidate.h"\n'
        "#elif !defined(USE_LEGACY_HCE)\n"
        '#include "hce_params_redesign.h"\n'
        "#else\n"
        "// constants.py  (packed (eg << 32) + mg, mod 2^64)\n",
        _fmt_u64_2d("PST_PACKED", C.PST_PACKED.tolist()),
        "\n// HCE material & SEE tables\n",
        _fmt_i32_array("MG_MATERIAL_VALUES", C.MG_MATERIAL_VALUES.tolist()),
        _fmt_i32_array("EG_MATERIAL_VALUES", C.EG_MATERIAL_VALUES.tolist()),
        _fmt_i32_array("SEE_PIECE_VALUES", see_vals),
        "\n// HCE mobility, outpost, passed, pawn, shelter, imbalance tables\n",
        _fmt_i32_2d("KNIGHT_MOBILITY_BONUS", C.KNIGHT_MOBILITY_BONUS.tolist()),
        _fmt_i32_2d("BISHOP_MOBILITY_BONUS", C.BISHOP_MOBILITY_BONUS.tolist()),
        _fmt_i32_2d("ROOK_MOBILITY_BONUS", C.ROOK_MOBILITY_BONUS.tolist()),
        _fmt_i32_2d("QUEEN_MOBILITY_BONUS", C.QUEEN_MOBILITY_BONUS.tolist()),
        _fmt_i32_2d("OUTPOST_BONUS_KNIGHT", C.OUTPOST_BONUS_KNIGHT.tolist()),
        _fmt_i32_2d("OUTPOST_BONUS_BISHOP", C.OUTPOST_BONUS_BISHOP.tolist()),
        _fmt_i32_2d("PASSED_PAWN_BONUS", C.PASSED_PAWN_BONUS.tolist()),
        _fmt_i32_array("ISOLATED_PAWN_PENALTY", C.ISOLATED_PAWN_PENALTY.tolist()),
        _fmt_i32_array("DOUBLED_PAWN_PENALTY", C.DOUBLED_PAWN_PENALTY.tolist()),
        _fmt_i32_array("WEAK_LEVER_PENALTY", C.WEAK_LEVER_PENALTY.tolist()),
        _fmt_i32_array("WEAK_UNOPPOSED_PENALTY", C.WEAK_UNOPPOSED_PENALTY.tolist()),
        _fmt_i32_array("BACKWARD_PAWN_PENALTY", C.BACKWARD_PAWN_PENALTY.tolist()),
        _fmt_i32_array("CONNECTED_BONUS", C.CONNECTED_BONUS.tolist()),
        _fmt_i32_array("CONNECTED_BONUS_EG", C.CONNECTED_BONUS_EG.tolist()),
        _fmt_i32_array("PASSED_CONNECTED_BONUS", C.PASSED_CONNECTED_BONUS.tolist()),
        _fmt_i32_array("PASSED_PHALANX_BONUS", C.PASSED_PHALANX_BONUS.tolist()),
        _fmt_i32_2d("SHELTER_STRENGTH", C.SHELTER_STRENGTH.tolist()),
        _fmt_i32_2d("UNBLOCKED_STORM", C.UNBLOCKED_STORM.tolist()),
        _fmt_i32_2d("IMBALANCE_QUADRATIC_OURS", C.IMBALANCE_QUADRATIC_OURS.tolist()),
        _fmt_i32_2d("IMBALANCE_QUADRATIC_THEIRS", C.IMBALANCE_QUADRATIC_THEIRS.tolist()),
        f"\n// Default runtime eval_weights ({len(def_ew)} slots)\n",
        _fmt_i32_array("DEFAULT_EVAL_WEIGHTS", def_ew),
        "\n// HCE scalar constants\n",
        _fmt_i32_scalar("EVAL_RULE50_DAMPING_DIV", C.EVAL_RULE50_DAMPING_DIV),
        _fmt_i32_scalar("CANDIDATE_PASSER_DIVISOR", C.CANDIDATE_PASSER_DIVISOR),
        _fmt_i32_scalar("KING_PROXIMITY_MAX_DIST", C.KING_PROXIMITY_MAX_DIST),
        _fmt_i32_scalar("KING_PROX_ENEMY_DIV", C.KING_PROX_ENEMY_DIV),
        _fmt_i32_scalar("KING_PROX_MIN_BONUS", C.KING_PROX_MIN_BONUS),
        _fmt_i32_scalar("KING_PROX_MAX_BONUS", C.KING_PROX_MAX_BONUS),
        _fmt_i32_scalar("CONNECTED_SUPPORT_WEIGHT", C.CONNECTED_SUPPORT_WEIGHT),
        _fmt_i32_scalar("CONNECTED_SUPPORT_WEIGHT_EG", C.CONNECTED_SUPPORT_WEIGHT_EG),
        _fmt_i32_scalar("BISHOP_PAWNS_CENTER_BLOCKED_FACTOR", C.BISHOP_PAWNS_CENTER_BLOCKED_FACTOR),
        _fmt_i32_scalar("KING_FLANK_ATTACK_DEN", C.KING_FLANK_ATTACK_DEN),
        _fmt_i32_scalar("KING_SHELTER_FEEDBACK_DEN", C.KING_SHELTER_FEEDBACK_DEN),
        _fmt_i32_scalar("KING_DANGER_OUT_MG_DEN", C.KING_DANGER_OUT_MG_DEN),
        _fmt_i32_scalar("KING_DANGER_OUT_EG_DEN", C.KING_DANGER_OUT_EG_DEN),
        _fmt_i32_scalar("INITIATIVE_PASSED_WEIGHT_MG", C.INITIATIVE_PASSED_WEIGHT_MG),
        _fmt_i32_scalar("INITIATIVE_PAWN_WEIGHT_MG", C.INITIATIVE_PAWN_WEIGHT_MG),
        _fmt_i32_scalar("INITIATIVE_OUTFLANKING_WEIGHT_MG", C.INITIATIVE_OUTFLANKING_WEIGHT_MG),
        _fmt_i32_scalar("INITIATIVE_INFILTRATION_WEIGHT_MG", C.INITIATIVE_INFILTRATION_WEIGHT_MG),
        _fmt_i32_scalar("INITIATIVE_BOTH_FLANKS_WEIGHT_MG", C.INITIATIVE_BOTH_FLANKS_WEIGHT_MG),
        _fmt_i32_scalar("INITIATIVE_ALMOST_UNWIN_WEIGHT_MG", C.INITIATIVE_ALMOST_UNWIN_WEIGHT_MG),
        _fmt_i32_scalar("INITIATIVE_MG_OFFSET", C.INITIATIVE_MG_OFFSET),
        _fmt_i32_scalar("INITIATIVE_OUTFLANKING_WEIGHT_EG", C.INITIATIVE_OUTFLANKING_WEIGHT_EG),
        _fmt_i32_scalar("INITIATIVE_INFILTRATION_WEIGHT_EG", C.INITIATIVE_INFILTRATION_WEIGHT_EG),
        _fmt_i32_scalar("INITIATIVE_BOTH_FLANKS_WEIGHT_EG", C.INITIATIVE_BOTH_FLANKS_WEIGHT_EG),
        _fmt_i32_scalar("INITIATIVE_ALMOST_UNWIN_WEIGHT_EG", C.INITIATIVE_ALMOST_UNWIN_WEIGHT_EG),
        _fmt_i32_scalar("INITIATIVE_NO_NPM_WEIGHT_EG", C.INITIATIVE_NO_NPM_WEIGHT_EG),
        "#endif  // HCE parameter set selection\n",
        "\n// Search tables\n",
        _fmt_i32_array("REDUCTIONS", C.REDUCTIONS.tolist(), per_line=16),
        _fmt_i32_array("LMP_MOVE_COUNT", C.LMP_MOVE_COUNT.tolist(), per_line=16),
        _fmt_i32_array("DEFAULT_SEARCH_TUNE_HCE", def_tune_hce, per_line=10),
        _fmt_i32_array("DEFAULT_SEARCH_TUNE_NNUE", def_tune_nnue, per_line=10),
        _fmt_i32_array("DEFAULT_SEARCH_TUNE", def_tune_hce, per_line=10),
        "\n// Search scalars (INFINITY_SCORE avoids <cmath> INFINITY macro)\n",
        _fmt_i32_scalar("INFINITY_SCORE", C.INFINITY),
    ]
    for name in search_i32_names:
        parts.append(_fmt_i32_scalar(name, getattr(C, name)))
    for name in search_bool_names:
        parts.append(_fmt_bool_scalar(name, getattr(C, name)))
    parts.append("\n}  // namespace gen\n")

    os.makedirs(os.path.dirname(OUT_PATH), exist_ok=True)
    with open(OUT_PATH, "w", encoding="utf-8", newline="\n") as f:
        f.write("".join(parts))
    print(
        f"Wrote {OUT_PATH} ({len(def_ew)} eval_weights, "
        f"{len(def_tune_hce)} search_tune_hce, {len(def_tune_nnue)} search_tune_nnue)"
    )


if __name__ == "__main__":
    main()
