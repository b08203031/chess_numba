"""
Match-SPSA parameter blocks and specifications for classical HCE.

Defaults are read dynamically from ``chess_engine.classical.constants`` via
``tune_eval_match.eval_weights.default_eval_weights()``, never stale hardcoded
snapshots.  Each parameter carries tuning metadata: ``(fallback, min, max,
step_c, spsa_r_end)``.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Sequence, Tuple

from tune_eval_match.eval_weights import (
    EVAL_PARAM_INDEX,
    default_eval_weights,
    params_from_weights,
)

ParamSpec = Tuple[float, float, float, float, float]  # fallback, lo, hi, c, r_end
ASYNC_CANONICAL_R_END = 0.002


@dataclass(frozen=True)
class EvalParamSpec:
    """Metadata view compatible with tune_search's registry specs."""

    name: str
    default: int
    minimum: float
    maximum: float
    step: float
    batch_r_end: float
    canonical_r_end: float
    runtime_index: int

# ---------------------------------------------------------------------------
# Master parameter specification registry (covers all EW indices 0..98)
# ---------------------------------------------------------------------------
ALL_PARAM_SPECS: Dict[str, ParamSpec] = {
    # --- G4: Tempo & King Danger linear ---
    "TEMPO_BONUS": (19, 0, 50, 2, 2.0),
    "SAFE_CHECK_QUEEN": (356, 100, 900, 25, 1.5),
    "SAFE_CHECK_ROOK": (451, 100, 950, 25, 1.5),
    "SAFE_CHECK_BISHOP": (358, 80, 800, 22, 1.5),
    "SAFE_CHECK_KNIGHT": (463, 100, 950, 25, 1.5),
    "KING_DANGER_WEAK_SQ": (136, 20, 350, 12, 1.5),
    "KING_DANGER_UNSAFE_CHECK": (80, 5, 250, 10, 1.5),
    "KING_DANGER_BLOCKERS": (43, 0, 160, 6, 1.5),
    "KING_DANGER_ATTACK_ON_KING_SQ": (51, 0, 160, 6, 1.5),
    "KING_DANGER_NO_QUEEN": (539, 100, 1200, 30, 1.5),
    "KING_DANGER_NO_QUEEN_ROOKLESS": (867, 150, 1600, 35, 1.5),
    "KING_DANGER_KNIGHT_DEF": (79, 0, 250, 10, 1.5),
    "KING_DANGER_OFFSET": (0, -180, 180, 12, 1.5),
    "KING_DANGER_THRESHOLD": (66, 0, 220, 8, 1.5),
    # --- Block A: King Flank / Shelter Feedback / Danger Output ---
    "KING_FLANK_ATTACK_NUM": (3, 1, 12, 1, 2.0),
    "KING_FLANK_DEFENSE_MULT": (4, 0, 16, 1, 2.0),
    "KING_SHELTER_FEEDBACK_NUM": (6, 1, 16, 1, 2.0),
    "PAWNLESS_FLANK_MG": (-12, -80, 20, 3, 1.5),
    "PAWNLESS_FLANK_EG": (-56, -150, 20, 5, 1.5),
    "FLANK_ATTACKS_MG": (-2, -30, 15, 1, 2.0),
    "FLANK_ATTACKS_EG": (0, -30, 20, 2, 1.5),
    "KING_DANGER_OUT_MG_NUM": (120, 40, 400, 8, 1.5),
    "KING_DANGER_OUT_EG_NUM": (17076, 4000, 45000, 800, 1.5),
    "EG_SAFETY_SCALE": (110, 20, 220, 8, 1.5),
    "SHELTER_BASE_MG": (20, -40, 80, 4, 1.5),
    "SHELTER_BASE_EG": (9, -40, 60, 3, 1.5),
    "BLOCKED_STORM": (-42, -150, 10, 6, 1.5),
    "BLOCKED_STORM_EG": (-31, -120, 20, 5, 1.5),
    # --- King Attack Weights ---
    "KING_ATTACK_WEIGHT_N": (56, 5, 150, 5, 1.5),
    "KING_ATTACK_WEIGHT_B": (19, 0, 120, 5, 1.5),
    "KING_ATTACK_WEIGHT_R": (29, 0, 120, 5, 1.5),
    "KING_ATTACK_WEIGHT_Q": (20, 0, 120, 5, 1.5),
    # --- Space ---
    "SPACE_THRESHOLD": (6000, 1000, 14000, 400, 1.5),
    "SPACE_BONUS_DIVISOR": (15, 4, 40, 2, 2.0),
    "SPACE_SCALE_DIVISOR": (6, 2, 20, 1, 2.0),
    # --- Threats (MG) ---
    "THREAT_SAFE_PAWN_MG": (58, 5, 140, 5, 1.5),
    "THREAT_KNIGHT_ON_QUEEN_MG": (8, 0, 60, 3, 1.5),
    "THREAT_SLIDER_ON_QUEEN_MG": (15, 0, 80, 3, 1.5),
    "THREAT_BY_MINOR_P_MG": (6, 0, 50, 3, 1.5),
    "THREAT_BY_MINOR_N_MG": (24, 0, 90, 4, 1.5),
    "THREAT_BY_MINOR_B_MG": (42, 0, 110, 4, 1.5),
    "THREAT_BY_MINOR_R_MG": (51, 0, 130, 5, 1.5),
    "THREAT_BY_MINOR_Q_MG": (43, 0, 140, 5, 1.5),
    "THREAT_BY_ROOK_P_MG": (4, 0, 50, 3, 1.5),
    "THREAT_BY_ROOK_N_MG": (22, 0, 90, 4, 1.5),
    "THREAT_BY_ROOK_B_MG": (25, 0, 90, 4, 1.5),
    "THREAT_BY_ROOK_R_MG": (1, 0, 80, 3, 1.5),
    "THREAT_BY_ROOK_Q_MG": (38, 0, 120, 4, 1.5),
    "THREAT_BY_KING_MG": (18, 0, 70, 3, 1.5),
    "THREAT_HANGING_MG": (4, 0, 80, 4, 1.5),
    "THREAT_RESTRICTED_PIECE_MG": (0, -20, 40, 2, 1.5),
    "THREAT_PAWN_PUSH_MG": (11, 0, 60, 3, 1.5),
    # --- Threats (EG) ---
    "THREAT_SAFE_PAWN_EG": (41, 0, 110, 4, 1.5),
    "THREAT_KNIGHT_ON_QUEEN_EG": (0, 0, 50, 3, 1.5),
    "THREAT_SLIDER_ON_QUEEN_EG": (0, 0, 50, 3, 1.5),
    "THREAT_BY_MINOR_P_EG": (15, 0, 60, 3, 1.5),
    "THREAT_BY_MINOR_N_EG": (27, 0, 90, 4, 1.5),
    "THREAT_BY_MINOR_B_EG": (29, 0, 90, 4, 1.5),
    "THREAT_BY_MINOR_R_EG": (41, 0, 110, 4, 1.5),
    "THREAT_BY_MINOR_Q_EG": (73, 0, 160, 6, 1.5),
    "THREAT_BY_ROOK_P_EG": (22, 0, 70, 3, 1.5),
    "THREAT_BY_ROOK_N_EG": (28, 0, 90, 4, 1.5),
    "THREAT_BY_ROOK_B_EG": (25, 0, 90, 4, 1.5),
    "THREAT_BY_ROOK_R_EG": (20, 0, 80, 4, 1.5),
    "THREAT_BY_ROOK_Q_EG": (22, 0, 100, 4, 1.5),
    "THREAT_BY_KING_EG": (33, 0, 90, 4, 1.5),
    "THREAT_HANGING_EG": (17, 0, 80, 4, 1.5),
    "THREAT_RESTRICTED_PIECE_EG": (0, -20, 40, 2, 1.5),
    "THREAT_PAWN_PUSH_EG": (14, 0, 60, 3, 1.5),
    # --- Passed scalars ---
    "PASSED_PATH_SAFE_NONE_ATTACK": (10, 2, 40, 2, 2.0),
    "PASSED_PATH_SAFE_EDGE_ATTACK": (6, 1, 24, 1, 2.0),
    "PASSED_PATH_SAFE_BLOCK_ONLY": (2, 0, 16, 1, 2.0),
    "PASSED_PATH_SUPPORT_BONUS": (3, 0, 14, 1, 2.0),
    "PASSED_DYNAMICS_MULT": (4, 1, 16, 1, 2.0),
    "PASSED_DYNAMICS_OFFSET": (-10, -40, 10, 2, 2.0),
    "KING_PROX_ENEMY_MULT": (8, 1, 24, 1, 2.0),
    "KING_PROX_FRIENDLY_MULT": (1, 0, 8, 1, 2.5),
    "PASSED_FILE_BONUS_MG": (11, 0, 50, 2, 2.0),
    "PASSED_FILE_BONUS_EG": (6, 0, 24, 1, 2.0),
    "UNSTOPPABLE_PAWN_BONUS": (800, 400, 1200, 40, 1.5),
    # --- Material & Imbalance ---
    "MAT_N_MG": (353, 280, 420, 8, 1.5),
    "MAT_N_EG": (419, 330, 500, 10, 1.5),
    "MAT_B_MG": (361, 300, 450, 8, 1.5),
    "MAT_B_EG": (439, 350, 520, 10, 1.5),
    "MAT_R_MG": (567, 480, 680, 12, 1.5),
    "MAT_R_EG": (702, 560, 820, 14, 1.5),
    "MAT_Q_MG": (1180, 1000, 1380, 20, 1.5),
    "MAT_Q_EG": (1317, 1100, 1520, 22, 1.5),
    "IMBALANCE_DIVISOR": (20, 8, 45, 2, 2.0),
    "IMBALANCE_SCALE_MG": (53, 15, 120, 4, 1.5),
    "IMBALANCE_SCALE_EG": (79, 25, 150, 5, 1.5),
    # --- Passed rank table (ranks 3..6) ---
    "PASSED_RANK3_MG": (0, -10, 40, 2, 2.0),
    "PASSED_RANK3_EG": (36, 0, 75, 3, 2.0),
    "PASSED_RANK4_MG": (30, 5, 80, 3, 2.0),
    "PASSED_RANK4_EG": (52, 5, 110, 4, 2.0),
    "PASSED_RANK5_MG": (66, 20, 160, 6, 2.0),
    "PASSED_RANK5_EG": (102, 20, 180, 6, 2.0),
    "PASSED_RANK6_MG": (126, 40, 250, 10, 2.0),
    "PASSED_RANK6_EG": (95, 30, 220, 8, 2.0),
    # --- Pieces & Coordination & Initiative (99..127) ---
    "KING_PROTECTOR_MG": (2, 0, 12, 1, 2.0),
    "KING_PROTECTOR_EG": (1, 0, 12, 1, 2.0),
    "MINOR_BEHIND_PAWN_MG": (5, 0, 30, 2, 1.5),
    "MINOR_BEHIND_PAWN_EG": (18, -5, 35, 2, 1.5),
    "BISHOP_PAWNS_PENALTY_MG": (0, 0, 15, 1, 2.0),
    "BISHOP_PAWNS_PENALTY_EG": (3, 0, 15, 1, 2.0),
    "LONG_DIAGONAL_BISHOP_MG": (22, 0, 50, 3, 1.5),
    "LONG_DIAGONAL_BISHOP_EG": (8, -5, 35, 2, 1.5),
    "TRAPPED_ROOK_MG": (13, 0, 50, 3, 1.5),
    "TRAPPED_ROOK_EG": (1, -5, 30, 2, 1.5),
    "ROOK_ON_QUEEN_FILE_MG": (3, 0, 20, 1, 2.0),
    "ROOK_ON_QUEEN_FILE_EG": (3, 0, 20, 1, 2.0),
    "WEAK_QUEEN_MG": (21, 0, 55, 3, 1.5),
    "WEAK_QUEEN_EG": (2, 0, 30, 2, 1.5),
    "REACHABLE_OUTPOST_MG": (12, 0, 35, 2, 1.5),
    "REACHABLE_OUTPOST_EG": (6, 0, 25, 2, 1.5),
    "BISHOP_PAIR_BONUS_MG": (10, 0, 60, 3, 1.5),
    "BISHOP_PAIR_BONUS_EG": (13, 0, 70, 4, 1.5),
    "BISHOP_PAIR_PAWN_SCALE_MG": (17, 0, 60, 3, 1.5),
    "BISHOP_PAIR_PAWN_SCALE_EG": (32, 0, 80, 4, 1.5),
    "ROOK_ON_SEMI_OPEN_MG": (16, 0, 40, 2, 1.5),
    "ROOK_ON_SEMI_OPEN_EG": (2, 0, 30, 2, 1.5),
    "ROOK_ON_OPEN_MG": (30, 5, 65, 3, 1.5),
    "ROOK_ON_OPEN_EG": (18, 0, 45, 2, 1.5),
    "KING_PAWN_DIST_PENALTY_EG": (-5, -20, 0, 1, 2.0),
    "INITIATIVE_OFFSET_MG": (-76, -150, 0, 8, 1.5),
    "INITIATIVE_OFFSET_EG": (-48, -120, 0, 6, 1.5),
    "INITIATIVE_PASSED_WEIGHT_EG": (7, 0, 30, 2, 1.5),
    "INITIATIVE_PAWN_WEIGHT_EG": (4, 0, 25, 2, 1.5),
}


def _block(names: Sequence[str]) -> Dict[str, ParamSpec]:
    return {name: ALL_PARAM_SPECS[name] for name in names}


def _block_with_overrides(
    names: Sequence[str],
    overrides: Dict[str, Tuple[float, float, float]] | None = None,
) -> Dict[str, ParamSpec]:
    out: Dict[str, ParamSpec] = {}
    ov = overrides or {}
    for name in names:
        fb, lo, hi, c, r = ALL_PARAM_SPECS[name]
        if name in ov:
            lo, hi, c = ov[name]
        out[name] = (fb, lo, hi, c, r)
    return out


BLOCK_THREATS_MG = _block([
    "THREAT_SAFE_PAWN_MG",
    "THREAT_KNIGHT_ON_QUEEN_MG",
    "THREAT_SLIDER_ON_QUEEN_MG",
    "THREAT_BY_MINOR_P_MG",
    "THREAT_BY_MINOR_N_MG",
    "THREAT_BY_MINOR_B_MG",
    "THREAT_BY_MINOR_R_MG",
    "THREAT_BY_MINOR_Q_MG",
    "THREAT_BY_ROOK_P_MG",
    "THREAT_BY_ROOK_N_MG",
    "THREAT_BY_ROOK_B_MG",
    "THREAT_BY_ROOK_R_MG",
    "THREAT_BY_ROOK_Q_MG",
    "THREAT_BY_KING_MG",
    "THREAT_HANGING_MG",
    "THREAT_RESTRICTED_PIECE_MG",
    "THREAT_PAWN_PUSH_MG",
])

BLOCK_THREATS_EG = _block([
    "THREAT_SAFE_PAWN_EG",
    "THREAT_KNIGHT_ON_QUEEN_EG",
    "THREAT_SLIDER_ON_QUEEN_EG",
    "THREAT_BY_MINOR_P_EG",
    "THREAT_BY_MINOR_N_EG",
    "THREAT_BY_MINOR_B_EG",
    "THREAT_BY_MINOR_R_EG",
    "THREAT_BY_MINOR_Q_EG",
    "THREAT_BY_ROOK_P_EG",
    "THREAT_BY_ROOK_N_EG",
    "THREAT_BY_ROOK_B_EG",
    "THREAT_BY_ROOK_R_EG",
    "THREAT_BY_ROOK_Q_EG",
    "THREAT_BY_KING_EG",
    "THREAT_HANGING_EG",
    "THREAT_RESTRICTED_PIECE_EG",
    "THREAT_PAWN_PUSH_EG",
])

BLOCK_THREATS = {**BLOCK_THREATS_MG, **BLOCK_THREATS_EG}

BLOCK_G4 = _block([
    "TEMPO_BONUS",
    "SAFE_CHECK_QUEEN",
    "SAFE_CHECK_ROOK",
    "SAFE_CHECK_BISHOP",
    "SAFE_CHECK_KNIGHT",
    "KING_DANGER_WEAK_SQ",
    "KING_DANGER_UNSAFE_CHECK",
    "KING_DANGER_BLOCKERS",
    "KING_DANGER_ATTACK_ON_KING_SQ",
    "KING_DANGER_NO_QUEEN",
    "KING_DANGER_NO_QUEEN_ROOKLESS",
    "KING_DANGER_KNIGHT_DEF",
    "KING_DANGER_OFFSET",
    "KING_DANGER_THRESHOLD",
])

BLOCK_A = _block([
    "KING_FLANK_ATTACK_NUM",
    "KING_FLANK_DEFENSE_MULT",
    "KING_SHELTER_FEEDBACK_NUM",
    "PAWNLESS_FLANK_MG",
    "PAWNLESS_FLANK_EG",
    "FLANK_ATTACKS_MG",
    "FLANK_ATTACKS_EG",
    "KING_DANGER_OUT_MG_NUM",
    "KING_DANGER_OUT_EG_NUM",
    "EG_SAFETY_SCALE",
    "SHELTER_BASE_MG",
    "SHELTER_BASE_EG",
    "BLOCKED_STORM",
    "BLOCKED_STORM_EG",
])

BLOCK_KING_WEIGHTS = _block([
    "KING_ATTACK_WEIGHT_N",
    "KING_ATTACK_WEIGHT_B",
    "KING_ATTACK_WEIGHT_R",
    "KING_ATTACK_WEIGHT_Q",
    "KING_DANGER_NO_QUEEN",
    "KING_DANGER_NO_QUEEN_ROOKLESS",
    "KING_DANGER_OUT_MG_NUM",
    "KING_DANGER_OUT_EG_NUM",
    "KING_DANGER_THRESHOLD",
    "EG_SAFETY_SCALE",
    "KING_FLANK_ATTACK_NUM",
])

BLOCK_SPACE = _block([
    "SPACE_THRESHOLD",
    "SPACE_BONUS_DIVISOR",
    "SPACE_SCALE_DIVISOR",
])

BLOCK_PASSED = _block([
    "PASSED_PATH_SAFE_NONE_ATTACK",
    "PASSED_PATH_SAFE_EDGE_ATTACK",
    "PASSED_PATH_SAFE_BLOCK_ONLY",
    "PASSED_PATH_SUPPORT_BONUS",
    "PASSED_DYNAMICS_MULT",
    "PASSED_DYNAMICS_OFFSET",
    "KING_PROX_ENEMY_MULT",
    "KING_PROX_FRIENDLY_MULT",
    "PASSED_FILE_BONUS_MG",
    "PASSED_FILE_BONUS_EG",
])

BLOCK_MATERIAL = _block([
    "MAT_N_MG",
    "MAT_N_EG",
    "MAT_B_MG",
    "MAT_B_EG",
    "MAT_R_MG",
    "MAT_R_EG",
    "MAT_Q_MG",
    "MAT_Q_EG",
    "IMBALANCE_SCALE_MG",
    "IMBALANCE_SCALE_EG",
])

BLOCK_IMBALANCE = _block([
    "IMBALANCE_DIVISOR",
    "IMBALANCE_SCALE_MG",
    "IMBALANCE_SCALE_EG",
])

BLOCK_PASSED_RANK = _block([
    "PASSED_RANK3_MG",
    "PASSED_RANK3_EG",
    "PASSED_RANK4_MG",
    "PASSED_RANK4_EG",
    "PASSED_RANK5_MG",
    "PASSED_RANK5_EG",
    "PASSED_RANK6_MG",
    "PASSED_RANK6_EG",
])

BLOCK_PIECES = _block([
    "KING_PROTECTOR_MG",
    "KING_PROTECTOR_EG",
    "MINOR_BEHIND_PAWN_MG",
    "MINOR_BEHIND_PAWN_EG",
    "BISHOP_PAWNS_PENALTY_MG",
    "BISHOP_PAWNS_PENALTY_EG",
    "LONG_DIAGONAL_BISHOP_MG",
    "LONG_DIAGONAL_BISHOP_EG",
    "TRAPPED_ROOK_MG",
    "TRAPPED_ROOK_EG",
    "ROOK_ON_QUEEN_FILE_MG",
    "ROOK_ON_QUEEN_FILE_EG",
    "WEAK_QUEEN_MG",
    "WEAK_QUEEN_EG",
    "REACHABLE_OUTPOST_MG",
    "REACHABLE_OUTPOST_EG",
    "BISHOP_PAIR_BONUS_MG",
    "BISHOP_PAIR_BONUS_EG",
    "BISHOP_PAIR_PAWN_SCALE_MG",
    "BISHOP_PAIR_PAWN_SCALE_EG",
    "ROOK_ON_SEMI_OPEN_MG",
    "ROOK_ON_SEMI_OPEN_EG",
    "ROOK_ON_OPEN_MG",
    "ROOK_ON_OPEN_EG",
])

BLOCK_INITIATIVE = _block([
    "KING_PAWN_DIST_PENALTY_EG",
    "INITIATIVE_OFFSET_MG",
    "INITIATIVE_OFFSET_EG",
    "INITIATIVE_PASSED_WEIGHT_EG",
    "INITIATIVE_PAWN_WEIGHT_EG",
])

BLOCK_HCE_KS_SPACE = _block([
    "KING_ATTACK_WEIGHT_N",
    "KING_ATTACK_WEIGHT_B",
    "KING_ATTACK_WEIGHT_R",
    "KING_ATTACK_WEIGHT_Q",
    "SAFE_CHECK_QUEEN",
    "SAFE_CHECK_ROOK",
    "SAFE_CHECK_BISHOP",
    "SAFE_CHECK_KNIGHT",
    "KING_DANGER_WEAK_SQ",
    "KING_DANGER_UNSAFE_CHECK",
    "KING_DANGER_BLOCKERS",
    "KING_DANGER_ATTACK_ON_KING_SQ",
    "KING_DANGER_NO_QUEEN",
    "KING_DANGER_NO_QUEEN_ROOKLESS",
    "KING_DANGER_KNIGHT_DEF",
    "KING_DANGER_OFFSET",
    "KING_DANGER_THRESHOLD",
    "KING_DANGER_OUT_MG_NUM",
    "KING_DANGER_OUT_EG_NUM",
    "SPACE_THRESHOLD",
    "SPACE_BONUS_DIVISOR",
    "SPACE_SCALE_DIVISOR",
])

BLOCK_HCE_ENDGAME_PASSED = {
    **BLOCK_PASSED,
    **BLOCK_PASSED_RANK,
    **BLOCK_INITIATIVE,
}

BLOCK_HCE_MATERIAL_IMB = {
    **BLOCK_MATERIAL,
    **_block(["IMBALANCE_DIVISOR", "TEMPO_BONUS"]),
}

BLOCK_HCE_CORE_ASYNC = _block([
    "KING_ATTACK_WEIGHT_N",
    "KING_ATTACK_WEIGHT_B",
    "KING_ATTACK_WEIGHT_R",
    "KING_ATTACK_WEIGHT_Q",
    "SAFE_CHECK_QUEEN",
    "SAFE_CHECK_ROOK",
    "SAFE_CHECK_BISHOP",
    "SAFE_CHECK_KNIGHT",
    "KING_DANGER_OUT_MG_NUM",
    "KING_DANGER_OUT_EG_NUM",
    "KING_DANGER_THRESHOLD",
    "SPACE_BONUS_DIVISOR",
    "SPACE_SCALE_DIVISOR",
    "MINOR_BEHIND_PAWN_MG",
    "MINOR_BEHIND_PAWN_EG",
    "TRAPPED_ROOK_MG",
    "TRAPPED_ROOK_EG",
    "KING_PROTECTOR_MG",
    "KING_PROTECTOR_EG",
    "BISHOP_PAIR_BONUS_MG",
    "BISHOP_PAIR_BONUS_EG",
    "WEAK_QUEEN_MG",
    "PASSED_PATH_SAFE_NONE_ATTACK",
    "PASSED_DYNAMICS_MULT",
    "IMBALANCE_SCALE_MG",
    "THREAT_SAFE_PAWN_MG",
])

# Round-2+ curated zero-discrete-bomb blocks (calibrated c_end / bounds per block)
BLOCK_KS_DANGER_V2 = _block_with_overrides(
    [
        "KING_DANGER_WEAK_SQ",
        "KING_DANGER_ATTACK_ON_KING_SQ",
        "KING_DANGER_UNSAFE_CHECK",
        "KING_DANGER_OUT_MG_NUM",
        "KING_DANGER_OFFSET",
        "KING_DANGER_KNIGHT_DEF",
        "EG_SAFETY_SCALE",
        "SPACE_THRESHOLD",
        "KING_DANGER_BLOCKERS",
        "BLOCKED_STORM",
        "KING_DANGER_NO_QUEEN",
        "BLOCKED_STORM_EG",
    ],
    overrides={
        "KING_DANGER_WEAK_SQ": (40, 300, 8),
        "KING_DANGER_ATTACK_ON_KING_SQ": (10, 140, 4),
        "KING_DANGER_UNSAFE_CHECK": (10, 220, 7),
        "KING_DANGER_OUT_MG_NUM": (60, 280, 5),
        "KING_DANGER_OFFSET": (-150, 150, 12),
        "KING_DANGER_KNIGHT_DEF": (0, 220, 10),
        "EG_SAFETY_SCALE": (30, 200, 8),
        "SPACE_THRESHOLD": (2000, 12000, 400),
        "KING_DANGER_BLOCKERS": (0, 140, 6),
        "BLOCKED_STORM": (-130, 10, 6),
        "KING_DANGER_NO_QUEEN": (150, 1100, 30),
        "BLOCKED_STORM_EG": (-110, 20, 5),
    },
)

BLOCK_THREATS_CORE_V1 = _block([
    "THREAT_HANGING_MG",
    "THREAT_SLIDER_ON_QUEEN_MG",
    "THREAT_BY_MINOR_P_MG",
    "THREAT_PAWN_PUSH_MG",
    "THREAT_KNIGHT_ON_QUEEN_MG",
    "THREAT_BY_ROOK_P_MG",
    "THREAT_BY_MINOR_R_MG",
    "THREAT_BY_ROOK_B_MG",
    "THREAT_HANGING_EG",
    "THREAT_BY_ROOK_P_EG",
    "THREAT_SLIDER_ON_QUEEN_EG",
    "THREAT_PAWN_PUSH_EG",
    "THREAT_BY_MINOR_P_EG",
    "THREAT_KNIGHT_ON_QUEEN_EG",
    "THREAT_BY_KING_EG",
])

BLOCK_ENDGAME_PASSED_CLEAN = _block([
    "PASSED_RANK3_EG",
    "PASSED_RANK4_MG",
    "PASSED_RANK4_EG",
    "PASSED_RANK5_MG",
    "PASSED_RANK5_EG",
    "PASSED_RANK6_MG",
    "PASSED_RANK6_EG",
    "PASSED_FILE_BONUS_MG",
    "PASSED_FILE_BONUS_EG",
    "INITIATIVE_OFFSET_EG",
    "INITIATIVE_PASSED_WEIGHT_EG",
    "KING_PAWN_DIST_PENALTY_EG",
])

BLOCK_MATERIAL_IMB_V2 = _block_with_overrides(
    [
        "MAT_N_MG",
        "MAT_N_EG",
        "MAT_B_MG",
        "MAT_B_EG",
        "MAT_R_MG",
        "MAT_R_EG",
        "MAT_Q_MG",
        "MAT_Q_EG",
        "IMBALANCE_SCALE_MG",
        "IMBALANCE_SCALE_EG",
        "TEMPO_BONUS",
        "INITIATIVE_OFFSET_EG",
    ],
    overrides={
        "IMBALANCE_SCALE_MG": (15, 120, 8),
        "IMBALANCE_SCALE_EG": (25, 150, 10),
        "INITIATIVE_OFFSET_EG": (-120, 0, 5),
    },
)

BLOCK_V12_STAGE1_KING_DANGER = _block_with_overrides(
    [
        "KING_ATTACK_WEIGHT_N",
        "KING_ATTACK_WEIGHT_B",
        "KING_ATTACK_WEIGHT_R",
        "KING_ATTACK_WEIGHT_Q",
        "SAFE_CHECK_QUEEN",
        "SAFE_CHECK_ROOK",
        "SAFE_CHECK_BISHOP",
        "SAFE_CHECK_KNIGHT",
        "KING_DANGER_WEAK_SQ",
        "KING_DANGER_UNSAFE_CHECK",
        "KING_DANGER_BLOCKERS",
        "KING_DANGER_ATTACK_ON_KING_SQ",
        "KING_DANGER_NO_QUEEN",
        "KING_DANGER_KNIGHT_DEF",
        "KING_DANGER_OFFSET",
        "KING_DANGER_OUT_MG_NUM",
    ],
    overrides={
        "KING_ATTACK_WEIGHT_N": (15, 130, 4),
        "KING_ATTACK_WEIGHT_B": (5, 90, 3),
        "KING_ATTACK_WEIGHT_R": (5, 100, 4),
        "KING_ATTACK_WEIGHT_Q": (5, 100, 3),
        "SAFE_CHECK_QUEEN": (150, 850, 25),
        "SAFE_CHECK_ROOK": (150, 900, 25),
        "SAFE_CHECK_BISHOP": (100, 750, 22),
        "SAFE_CHECK_KNIGHT": (120, 850, 25),
        "KING_DANGER_WEAK_SQ": (40, 300, 10),
        "KING_DANGER_UNSAFE_CHECK": (15, 220, 8),
        "KING_DANGER_BLOCKERS": (5, 140, 5),
        "KING_DANGER_ATTACK_ON_KING_SQ": (10, 140, 5),
        "KING_DANGER_NO_QUEEN": (150, 1100, 30),
        "KING_DANGER_KNIGHT_DEF": (10, 220, 8),
        "KING_DANGER_OFFSET": (-150, 150, 12),
        "KING_DANGER_OUT_MG_NUM": (60, 280, 6),
    },
)

# Focused 8-dim high-SNR King Safety core (drops the 8 low-z/noisy axes from the
# 16-dim stage1 block while preserving internal kd^2 scale/offset compensation).
BLOCK_V12_STAGE1_KING_DANGER_CORE = _block_with_overrides(
    [
        "KING_ATTACK_WEIGHT_N",
        "KING_ATTACK_WEIGHT_B",
        "KING_ATTACK_WEIGHT_R",
        "SAFE_CHECK_QUEEN",
        "SAFE_CHECK_ROOK",
        "KING_DANGER_UNSAFE_CHECK",
        "KING_DANGER_OFFSET",
        "KING_DANGER_OUT_MG_NUM",
    ],
    overrides={
        "KING_ATTACK_WEIGHT_N": (15, 130, 4),
        "KING_ATTACK_WEIGHT_B": (5, 90, 3),
        "KING_ATTACK_WEIGHT_R": (5, 100, 4),
        "SAFE_CHECK_QUEEN": (150, 850, 25),
        "SAFE_CHECK_ROOK": (150, 900, 25),
        "KING_DANGER_UNSAFE_CHECK": (15, 220, 8),
        "KING_DANGER_OFFSET": (-150, 150, 12),
        "KING_DANGER_OUT_MG_NUM": (60, 280, 6),
    },
)

# 10,000-position val_pgn.npz sensitivity-calibrated Stage 2 block (14 dims):
# Dropped 4 ultra-rare/dead axes (THREAT_BY_ROOK_Q_MG 0.3%/0.11cp, THREAT_BY_KING_MG 1.1%/0.10cp,
# THREAT_BY_MINOR_Q_MG 0.8%/0.24cp, THREAT_BY_MINOR_R_MG 1.1%/0.20cp) and equalized c_end to ~0.7cp
# (reducing max/min RMS imbalance from 18.9x -> ~2.2x).
BLOCK_V12_STAGE2_THREATS_MG_SCALES = _block_with_overrides(
    [
        "TEMPO_BONUS",
        "EG_SAFETY_SCALE",
        "SPACE_THRESHOLD",
        "SPACE_BONUS_DIVISOR",
        "IMBALANCE_SCALE_MG",
        "IMBALANCE_SCALE_EG",
        "THREAT_SAFE_PAWN_MG",
        "THREAT_SLIDER_ON_QUEEN_MG",
        "THREAT_BY_MINOR_N_MG",
        "THREAT_BY_MINOR_B_MG",
        "THREAT_BY_ROOK_N_MG",
        "THREAT_BY_ROOK_B_MG",
        "THREAT_HANGING_MG",
        "THREAT_PAWN_PUSH_MG",
    ],
    overrides={
        "TEMPO_BONUS": (5, 45, 1),
        "EG_SAFETY_SCALE": (40, 200, 4),
        "SPACE_THRESHOLD": (2000, 12000, 350),
        "SPACE_BONUS_DIVISOR": (5, 25, 1),
        "IMBALANCE_SCALE_MG": (20, 120, 7),
        "IMBALANCE_SCALE_EG": (30, 140, 4),
        "THREAT_SAFE_PAWN_MG": (20, 140, 8),
        "THREAT_SLIDER_ON_QUEEN_MG": (5, 75, 3),
        "THREAT_BY_MINOR_N_MG": (5, 80, 4),
        "THREAT_BY_MINOR_B_MG": (10, 100, 7),
        "THREAT_BY_ROOK_N_MG": (5, 80, 8),
        "THREAT_BY_ROOK_B_MG": (5, 80, 8),
        "THREAT_HANGING_MG": (5, 80, 4),
        "THREAT_PAWN_PUSH_MG": (5, 60, 3),
    },
)

BLOCK_V12_STAGE3_THREATS_EG = _block_with_overrides(
    [
        # 10,000-position val_pgn.npz equal-sensitivity calibration (~0.70 cp, 1.37x max/min).
        # Dropped 3 ultra-rare/dead EG axes (NZ < 0.75%, RMS(+-1) < 0.055 cp):
        # THREAT_BY_MINOR_Q_EG (0.60%), THREAT_BY_ROOK_R_EG (0.70%), THREAT_BY_ROOK_Q_EG (0.42%).
        "THREAT_SAFE_PAWN_EG",
        "THREAT_BY_MINOR_P_EG",
        "THREAT_BY_MINOR_N_EG",
        "THREAT_BY_MINOR_B_EG",
        "THREAT_BY_MINOR_R_EG",
        "THREAT_BY_ROOK_P_EG",
        "THREAT_BY_ROOK_N_EG",
        "THREAT_BY_ROOK_B_EG",
        "THREAT_BY_KING_EG",
        "THREAT_HANGING_EG",
        "THREAT_PAWN_PUSH_EG",
    ],
    overrides={
        "THREAT_SAFE_PAWN_EG": (10, 110, 8),
        "THREAT_BY_MINOR_P_EG": (0, 55, 2),
        "THREAT_BY_MINOR_N_EG": (5, 85, 4),
        "THREAT_BY_MINOR_B_EG": (5, 85, 7),
        "THREAT_BY_MINOR_R_EG": (10, 110, 8),
        "THREAT_BY_ROOK_P_EG": (0, 65, 2),
        "THREAT_BY_ROOK_N_EG": (5, 85, 5),
        "THREAT_BY_ROOK_B_EG": (5, 85, 5),
        "THREAT_BY_KING_EG": (5, 90, 3),
        "THREAT_HANGING_EG": (0, 70, 2),
        "THREAT_PAWN_PUSH_EG": (0, 60, 3),
    },
)

BLOCK_V12_STAGE4_PASSED_PATH = _block_with_overrides(
    [
        # 10,000-position val_pgn.npz equal-sensitivity calibration (~1.4 cp, 2.15x max/min).
        # Dropped multiplier bomb KING_PROX_ENEMY_MULT (NZ=38.8%, RMS(+-1)=5.51 cp!).
        "PASSED_PATH_SAFE_NONE_ATTACK",
        "PASSED_PATH_SAFE_EDGE_ATTACK",
        "PASSED_PATH_SAFE_BLOCK_ONLY",
        "PASSED_PATH_SUPPORT_BONUS",
        "PASSED_FILE_BONUS_MG",
        "PASSED_FILE_BONUS_EG",
    ],
    overrides={
        "PASSED_PATH_SAFE_NONE_ATTACK": (3, 25, 1),
        "PASSED_PATH_SAFE_EDGE_ATTACK": (2, 18, 1),
        "PASSED_PATH_SAFE_BLOCK_ONLY": (0, 10, 1),
        "PASSED_PATH_SUPPORT_BONUS": (0, 10, 1),
        "PASSED_FILE_BONUS_MG": (0, 35, 3),
        "PASSED_FILE_BONUS_EG": (0, 20, 1),
    },
)

BLOCK_V12_S123_TOP7_POLISH = _block_with_overrides(
    [
        # Independent replication polish block combining the top H1/H2-consistent axes
        # across v12 Stage 1 (king danger), Stage 2 (MG threats), and Stage 3 (EG threats).
        # Option A (Stockfish Fishtest regime: large c_end ~1.35 cp + low step r_end=0.003):
        # 10,000-position val_pgn.npz RMS(+-c_end) = 1.022..1.378 cp (1.35x max/min, 7d RMS=3.45 cp).
        "THREAT_BY_MINOR_B_MG",
        "KING_DANGER_UNSAFE_CHECK",
        "SAFE_CHECK_QUEEN",
        "THREAT_HANGING_EG",
        "THREAT_BY_MINOR_B_EG",
        "THREAT_BY_ROOK_N_MG",
        "THREAT_PAWN_PUSH_MG",
    ],
    overrides={
        "THREAT_BY_MINOR_B_MG": (10, 110, 15),      # 1.375 cp
        "KING_DANGER_UNSAFE_CHECK": (20, 225, 12),  # 1.319 cp (nonlinear kd^2)
        "SAFE_CHECK_QUEEN": (150, 850, 28),         # 1.341 cp (nonlinear kd^2)
        "THREAT_HANGING_EG": (0, 70, 3),            # 1.195 cp
        "THREAT_BY_MINOR_B_EG": (0, 85, 14),        # 1.375 cp
        "THREAT_BY_ROOK_N_MG": (0, 80, 14),         # 1.022 cp (clip-free below t0=22)
        "THREAT_PAWN_PUSH_MG": (5, 65, 5),          # 1.378 cp
    },
)

BLOCK_KING_DANGER_CORE = _block([
    "KING_ATTACK_WEIGHT_N",
    "KING_ATTACK_WEIGHT_B",
    "KING_ATTACK_WEIGHT_R",
    "KING_ATTACK_WEIGHT_Q",
    "SAFE_CHECK_QUEEN",
    "SAFE_CHECK_ROOK",
    "SAFE_CHECK_BISHOP",
    "SAFE_CHECK_KNIGHT",
    "KING_DANGER_WEAK_SQ",
    "KING_DANGER_UNSAFE_CHECK",
    "KING_DANGER_BLOCKERS",
    "KING_DANGER_ATTACK_ON_KING_SQ",
    "KING_DANGER_NO_QUEEN",
    "KING_DANGER_NO_QUEEN_ROOKLESS",
    "KING_DANGER_KNIGHT_DEF",
    "KING_DANGER_OFFSET",
    "KING_DANGER_THRESHOLD",
    "KING_FLANK_ATTACK_NUM",
    "KING_FLANK_DEFENSE_MULT",
    "KING_SHELTER_FEEDBACK_NUM",
    "KING_DANGER_OUT_MG_NUM",
    "KING_DANGER_OUT_EG_NUM",
])

BLOCK_DYNAMIC_NON_KS = _block([
    "TEMPO_BONUS",
    "EG_SAFETY_SCALE",
    "FLANK_ATTACKS_MG",
    "FLANK_ATTACKS_EG",
    "SPACE_THRESHOLD",
    "SPACE_BONUS_DIVISOR",
    "SPACE_SCALE_DIVISOR",
    "IMBALANCE_DIVISOR",
    "IMBALANCE_SCALE_MG",
    "IMBALANCE_SCALE_EG",
    "PASSED_PATH_SAFE_NONE_ATTACK",
    "PASSED_PATH_SAFE_EDGE_ATTACK",
    "PASSED_PATH_SAFE_BLOCK_ONLY",
    "PASSED_PATH_SUPPORT_BONUS",
    "PASSED_DYNAMICS_MULT",
    "PASSED_DYNAMICS_OFFSET",
    "KING_PROX_ENEMY_MULT",
    "KING_PROX_FRIENDLY_MULT",
    *BLOCK_THREATS_MG.keys(),
    *BLOCK_THREATS_EG.keys(),
])

BLOCK_DYNAMIC_ALL = {**BLOCK_KING_DANGER_CORE, **BLOCK_DYNAMIC_NON_KS}

BLOCKS: Dict[str, Dict[str, ParamSpec]] = {
    "v12_stage1_king_danger_core": BLOCK_V12_STAGE1_KING_DANGER_CORE,
    "v12_stage1_king_danger": BLOCK_V12_STAGE1_KING_DANGER,
    "v12_stage2_threats_mg_scales": BLOCK_V12_STAGE2_THREATS_MG_SCALES,
    "v12_stage3_threats_eg": BLOCK_V12_STAGE3_THREATS_EG,
    "v12_stage4_passed_path": BLOCK_V12_STAGE4_PASSED_PATH,
    "v12_s123_top7_polish": BLOCK_V12_S123_TOP7_POLISH,
    "king_danger_core": BLOCK_KING_DANGER_CORE,
    "dynamic_non_ks": BLOCK_DYNAMIC_NON_KS,
    "dynamic_all": BLOCK_DYNAMIC_ALL,
    "material_imb_v2": BLOCK_MATERIAL_IMB_V2,
    "ks_danger_v2": BLOCK_KS_DANGER_V2,
    "threats_core_v1": BLOCK_THREATS_CORE_V1,
    "endgame_passed_clean": BLOCK_ENDGAME_PASSED_CLEAN,
    "threats_mg": BLOCK_THREATS_MG,
    "threats_eg": BLOCK_THREATS_EG,
    "threats": BLOCK_THREATS,
    "king_weights": BLOCK_KING_WEIGHTS,
    "g4": BLOCK_G4,
    "a": BLOCK_A,
    "space": BLOCK_SPACE,
    "passed": BLOCK_PASSED,
    "passed_rank": BLOCK_PASSED_RANK,
    "material": BLOCK_MATERIAL,
    "imbalance": BLOCK_IMBALANCE,
    "pieces": BLOCK_PIECES,
    "initiative": BLOCK_INITIATIVE,
    "hce_ks_space": BLOCK_HCE_KS_SPACE,
    "hce_pieces": BLOCK_PIECES,
    "hce_endgame_passed": BLOCK_HCE_ENDGAME_PASSED,
    "hce_material_imb": BLOCK_HCE_MATERIAL_IMB,
    "hce_core_async": BLOCK_HCE_CORE_ASYNC,
}

BLOCK_ORDER = (
    "v12_stage1_king_danger",
    "v12_stage2_threats_mg_scales",
    "v12_stage3_threats_eg",
    "v12_stage4_passed_path",
    "v12_s123_top7_polish",
    "king_danger_core",
    "dynamic_non_ks",
    "dynamic_all",
    "material_imb_v2",
    "ks_danger_v2",
    "threats_core_v1",
    "endgame_passed_clean",
    "hce_core_async",
    "hce_ks_space",
    "hce_pieces",
    "hce_endgame_passed",
    "hce_material_imb",
    "threats_mg",
    "threats_eg",
    "king_weights",
    "g4",
    "a",
    "space",
    "passed",
    "imbalance",
    "passed_rank",
    "material",
    "pieces",
    "initiative",
)

# Active block for SPSA (mutated by set_active_block / select_custom_params)
_ACTIVE_BLOCK = "threats_mg"
EVAL_MATCH_PARAMS: Dict[str, ParamSpec] = BLOCK_THREATS_MG


def set_active_block(name: str) -> str:
    """Select SPSA parameter dict. Returns canonical block name."""
    global _ACTIVE_BLOCK, EVAL_MATCH_PARAMS
    key = name.strip().lower()
    if key not in BLOCKS:
        raise ValueError(f"Unknown block {name!r}; choose from {sorted(BLOCKS)}")
    _ACTIVE_BLOCK = key
    EVAL_MATCH_PARAMS = BLOCKS[key]
    return key


def select_custom_params(names: Sequence[str]) -> str:
    """Select an explicit list of parameters from EVAL_PARAM_INDEX."""
    global _ACTIVE_BLOCK, EVAL_MATCH_PARAMS
    cleaned = [n.strip() for n in names if n.strip()]
    if not cleaned:
        raise ValueError("Custom --params list cannot be empty")
    unknown = [n for n in cleaned if n not in ALL_PARAM_SPECS or n not in EVAL_PARAM_INDEX]
    if unknown:
        raise ValueError(f"Unknown eval params: {unknown}")
    deduped = list(dict.fromkeys(cleaned))
    _ACTIVE_BLOCK = "custom"
    EVAL_MATCH_PARAMS = {n: ALL_PARAM_SPECS[n] for n in deduped}
    return _ACTIVE_BLOCK


def active_block() -> str:
    return _ACTIVE_BLOCK


def param_names():
    return list(EVAL_MATCH_PARAMS.keys())


def default_params(constants_module=None, base_header=None) -> dict:
    """Load live defaults for the active block from a C++ header or constants_module."""
    names = param_names()
    if base_header is not None:
        from tune_eval_match.header_sync import params_from_header

        return params_from_header(base_header, names)
    live = params_from_weights(default_eval_weights(constants_module), names)
    return {k: float(live[k]) for k in names}


def bounds(name: str):
    _d, lo, hi, _c, _r = EVAL_MATCH_PARAMS[name]
    return float(lo), float(hi)


def step_c(name: str) -> float:
    return float(EVAL_MATCH_PARAMS[name][3])


def r_end(name: str) -> float:
    return float(EVAL_MATCH_PARAMS[name][4])


def _resolve_raw_spec(name: str, block: str | None = None) -> ParamSpec:
    if block is not None:
        bkey = block.strip().lower()
        if bkey in BLOCKS and name in BLOCKS[bkey]:
            return BLOCKS[bkey][name]
    if name in EVAL_MATCH_PARAMS:
        return EVAL_MATCH_PARAMS[name]
    return ALL_PARAM_SPECS[name]


def async_c_end(name: str, block: str | None = None) -> float:
    """Fishtest async SPSA terminal perturbation amplitude ``c_end``."""
    return float(_resolve_raw_spec(name, block=block)[3])


def async_r_end(name: str) -> float:
    """Fishtest async SPSA canonical step ratio ``r_end`` (0.002)."""
    if name not in ALL_PARAM_SPECS:
        raise KeyError(f"Unknown eval param: {name}")
    return float(ASYNC_CANONICAL_R_END)


def get_spec(name: str, constants_module=None, block: str | None = None) -> EvalParamSpec:
    """Return full parameter spec with live default read from ``constants_module``."""
    if name not in ALL_PARAM_SPECS or name not in EVAL_PARAM_INDEX:
        raise KeyError(f"Unknown eval param: {name}")
    _d, lo, hi, c, batch_r = _resolve_raw_spec(name, block=block)
    live = params_from_weights(default_eval_weights(constants_module), [name])[name]
    return EvalParamSpec(
        name=name,
        default=int(live),
        minimum=float(lo),
        maximum=float(hi),
        step=float(c),
        batch_r_end=float(batch_r),
        canonical_r_end=float(ASYNC_CANONICAL_R_END),
        runtime_index=int(EVAL_PARAM_INDEX[name]),
    )


def clip_params_float(params: dict) -> dict:
    live = default_params()
    out = {}
    for k in EVAL_MATCH_PARAMS:
        if k not in params:
            out[k] = float(live[k])
            continue
        lo, hi = bounds(k)
        x = float(params[k])
        if x < lo:
            x = lo
        elif x > hi:
            x = hi
        out[k] = x
    return out


def quantize_params(params: dict) -> dict:
    live = default_params()
    out = {}
    for k in EVAL_MATCH_PARAMS:
        lo, hi = bounds(k)
        v = params[k] if k in params else live[k]
        iv = int(round(float(v)))
        out[k] = int(max(lo, min(hi, iv)))
    return out


def clip_params(params: dict) -> dict:
    return quantize_params(params)
