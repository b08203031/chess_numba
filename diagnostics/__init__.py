"""HCE Chess Engine Diagnostic System (Concept Preferences, Depth Lens & Forgotten Solutions)."""

from diagnostics.epd_loader import (
    EpdPosition,
    load_endgame_passed_pawns,
    load_epd_file,
    load_general_balanced,
    load_tactical_sacrifices,
)

_EVAL_BREAKDOWN_EXPORTS = {
    "CONCEPT_KEYS",
    "CORE_CONCEPT_KEYS",
    "compute_move_concept_delta",
    "evaluate_breakdown",
    "mirror_board",
}


def __getattr__(name: str):
    if name in _EVAL_BREAKDOWN_EXPORTS:
        from diagnostics import eval_breakdown as _eb
        return getattr(_eb, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "CONCEPT_KEYS",
    "CORE_CONCEPT_KEYS",
    "EpdPosition",
    "compute_move_concept_delta",
    "evaluate_breakdown",
    "load_endgame_passed_pawns",
    "load_epd_file",
    "load_general_balanced",
    "load_tactical_sacrifices",
    "mirror_board",
]
