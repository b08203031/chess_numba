# chess_engine/engine_types.py
import sys
import numba
import numpy as np
from numba import types
from numba.experimental import structref
from chess_engine.classical.transposition_table import tt_entry_dtype, numba_tt_entry_type
from chess_engine.classical.constants import (
    MAX_PLY, CORRECTION_HISTORY_SIZE, CORRECTION_COLOR_SIZE, MATERIAL_TABLE_SIZE,
    LOW_PLY_HISTORY_SIZE, LOW_PLY_HISTORY_MOVE_SLOTS,
)

"""
此模組定義了西洋棋引擎中使用的 Numba 類型和類別。

SearchContext uses StructRef (not jitclass) so Numba disk-cache keys are
stable across processes. jitclass embeds id(class) in the type name, which
forced a full recompile of search (~minutes) on every engine restart.
"""

# --- Color Constants / 顏色常量 ---
WHITE, BLACK = 0, 1

# --- Piece Type Constants / 棋子類型常量 ---
PAWN, KNIGHT, BISHOP, ROOK, QUEEN, KING = 0, 1, 2, 3, 4, 5


# --- Numba Type Signatures for the Refactored Board State / 重構後棋盤狀態的 Numba 類型簽名 ---
piece_bbs_signature = numba.uint64[::1]
occupancy_bbs_signature = numba.uint64[::1]
game_state_signature = numba.uint64[::1]
piece_counts_signature = numba.types.UniTuple(numba.int32, 12)

unmake_info_signature = numba.types.Tuple([
    numba.int8, numba.int8, numba.uint8, numba.uint8, numba.uint16, numba.uint64, numba.uint64,
    numba.uint64, numba.uint64, numba.uint64, numba.uint64
])

# --- Search Context / 搜尋上下文 (StructRef) ---
# Field order is part of the type; keep stable for disk cache.
# Prefer C-contiguous array types so typeof(constructed ctx) matches the
# signature type used in @njit (layout mismatches create extra overloads).
pawn_table_entry_dtype = np.dtype([
    ('keys', np.uint64),            # 8B (offset 0)
    ('w_passed', np.uint64),        # 8B (offset 8)
    ('b_passed', np.uint64),        # 8B (offset 16)
    ('w_attacks_span', np.uint64),  # 8B (offset 24)
    ('b_attacks_span', np.uint64),  # 8B (offset 32)
    ('mg', np.int32),               # 4B (offset 40)
    ('eg', np.int32),               # 4B (offset 44)
    ('w_shield_mg', np.int16),      # 2B (offset 48)
    ('w_shield_eg', np.int16),      # 2B (offset 50)
    ('b_shield_mg', np.int16),      # 2B (offset 52)
    ('b_shield_eg', np.int16),      # 2B (offset 54)
    ('w_king_sq', np.int8),         # 1B (offset 56)
    ('b_king_sq', np.int8),         # 1B (offset 57)
    ('castling_rights', np.uint8),  # 1B (offset 58)
    ('padding', np.uint8, 5),       # 5B (offset 59..63) -> 64 bytes
])
numba_pawn_table_entry_type = numba.from_dtype(pawn_table_entry_dtype)

material_table_entry_dtype = np.dtype([
    ('key', np.uint64),     # 8B: packed 10 piece counts (sentinel 0xFFFFFFFFFFFFFFFF)
    ('ew_sig', np.uint64),  # 8B: signature of material/imbalance eval_weights[36..45, 63]
    ('mg_val', np.int32),   # 4B: material_mg + imbalance_mg
    ('eg_val', np.int32),   # 4B: material_eg + imbalance_eg
    ('npm', np.int32),      # 4B: w_npm + b_npm
    ('phase', np.int32),    # 4B: 0..PHASE_MIDGAME
])
numba_material_table_entry_type = numba.from_dtype(material_table_entry_dtype)

search_context_spec = [
    ('transposition_table', numba.types.Array(numba_tt_entry_type, 1, 'C')),
    ('killer_moves', numba.uint16[::1]),
    ('pv_table', numba.uint16[:, ::1]),
    ('history_table', numba.int32[:, ::1]),
    ('nodes_searched', numba.uint64),
    ('nodes_searched_array', numba.uint64[::1]),
    ('end_time', numba.float64),
    ('stop_flag', numba.boolean[::1]),
    ('game_history', numba.uint64[::1]),
    ('game_history_count', numba.int32),
    ('ply_path_stack', numba.uint64[::1]),
    ('tt_generation', numba.uint8),
    ('counter_moves', numba.uint16[:, ::1]),
    ('move_stack', numba.uint16[::1]),
    ('piece_stack', numba.int8[::1]),
    ('static_eval_stack', numba.int32[::1]),

    ('move_scores', numba.int32[:, ::1]),
    ('moves_buffer', numba.uint16[:, ::1]),
    ('quiet_moves_tried', numba.uint16[:, ::1]),
    ('quiet_pieces_tried', numba.int8[:, ::1]),
    ('bad_captures', numba.uint16[:, ::1]),
    ('mp_stage', numba.int32[::1]),
    ('mp_current_idx', numba.int32[::1]),
    ('mp_captures_end', numba.int32[::1]),
    ('mp_quiets_end', numba.int32[::1]),
    ('mp_bad_captures_count', numba.int32[::1]),
    ('mp_bad_captures_idx', numba.int32[::1]),
    ('continuation_history', numba.int16[:, :, :, :, ::1]),
    ('low_ply_history', numba.int16[:, ::1]),
    ('pawn_history', numba.int16[:, :, ::1]),
    ('pawn_correction_history', numba.int16[::1]),
    ('minor_correction_history', numba.int16[::1]),
    ('non_pawn_correction_history_white', numba.int16[::1]),
    ('non_pawn_correction_history_black', numba.int16[::1]),
    ('continuation_correction_history', numba.int16[:, :, :, ::1]),
    ('butterfly_history', numba.int32[:, ::1]),
    ('capture_history', numba.int32[:, :, ::1]),
    ('capture_moves_tried', numba.uint16[:, ::1]),
    ('capture_aggressor_tried', numba.int8[:, ::1]),
    ('capture_victim_tried', numba.int8[:, ::1]),
    ('capture_tosq_tried', numba.int8[:, ::1]),
    ('nmp_min_ply', numba.int32),
    ('cutoff_cnt', numba.int32[::1]),
    ('move_count_stack', numba.int32[::1]),
    ('tt_hit_stack', numba.boolean[::1]),
    ('move_is_capture_stack', numba.boolean[::1]),
    ('captured_piece_stack', numba.int8[::1]),
    ('reduction_stack', numba.int32[::1]),
    ('tt_pv_stack', numba.boolean[::1]),
    ('last_iteration_pv', numba.uint16[::1]),
    ('last_iteration_pv_len', numba.int32),
    ('pawn_table', numba.types.Array(numba_pawn_table_entry_type, 1, 'C')),
    ('material_table', numba.types.Array(numba_material_table_entry_type, 1, 'C')),
    # Runtime HCE weights for match-SPSA (live under Numba when mutated in-place)
    ('eval_weights', numba.int32[::1]),
]

_SEARCH_CONTEXT_FIELD_NAMES = [name for name, _ in search_context_spec]


class SearchContextProxy(structref.StructRefProxy):
    """
    Python-side proxy for the search context StructRef.
    njit sees fields via structref.register; pure-Python attribute access is
    wired below (StructRef does not auto-mirror fields to Python).
    """

    def __new__(cls, *args):
        if cls is SearchContextProxy and len(args) == len(_SEARCH_CONTEXT_FIELD_NAMES):
            return _construct_search_context_proxy(*args)
        return structref.StructRefProxy.__new__(cls, *args)


@structref.register
class SearchContextType(types.StructRef):
    def preprocess_fields(self, fields):
        # Drop literal specializations so cache keys stay stable.
        return tuple((name, types.unliteral(typ)) for name, typ in fields)


structref.define_proxy(SearchContextProxy, SearchContextType, _SEARCH_CONTEXT_FIELD_NAMES)

# Fixed type used in @njit signatures (stable across processes).
search_context_type = SearchContextType(tuple(search_context_spec))


@numba.njit(cache=True)
def _construct_search_context_proxy(
    transposition_table, killer_moves, pv_table, history_table, nodes_searched,
    nodes_searched_array, end_time, stop_flag, game_history, game_history_count,
    ply_path_stack, tt_generation, counter_moves, move_stack, piece_stack,
    static_eval_stack, move_scores, moves_buffer, quiet_moves_tried,
    quiet_pieces_tried, bad_captures, mp_stage,
    mp_current_idx, mp_captures_end, mp_quiets_end, mp_bad_captures_count,
    mp_bad_captures_idx, continuation_history, low_ply_history, pawn_history,
    pawn_correction_history, minor_correction_history,
    non_pawn_correction_history_white, non_pawn_correction_history_black,
    continuation_correction_history, butterfly_history, capture_history,
    capture_moves_tried, capture_aggressor_tried, capture_victim_tried,
    capture_tosq_tried, nmp_min_ply, cutoff_cnt, move_count_stack, tt_hit_stack,
    move_is_capture_stack, captured_piece_stack, reduction_stack, tt_pv_stack,
    last_iteration_pv, last_iteration_pv_len, pawn_table, material_table,
    eval_weights,
):
    """Disk-cached StructRef constructor matching search_context_spec field order."""
    return SearchContextProxy(
        transposition_table, killer_moves, pv_table, history_table, nodes_searched,
        nodes_searched_array, end_time, stop_flag, game_history, game_history_count,
        ply_path_stack, tt_generation, counter_moves, move_stack, piece_stack,
        static_eval_stack, move_scores, moves_buffer, quiet_moves_tried,
        quiet_pieces_tried, bad_captures, mp_stage,
        mp_current_idx, mp_captures_end, mp_quiets_end, mp_bad_captures_count,
        mp_bad_captures_idx, continuation_history, low_ply_history, pawn_history,
        pawn_correction_history, minor_correction_history,
        non_pawn_correction_history_white, non_pawn_correction_history_black,
        continuation_correction_history, butterfly_history, capture_history,
        capture_moves_tried, capture_aggressor_tried, capture_victim_tried,
        capture_tosq_tried, nmp_min_ply, cutoff_cnt, move_count_stack, tt_hit_stack,
        move_is_capture_stack, captured_piece_stack, reduction_stack, tt_pv_stack,
        last_iteration_pv, last_iteration_pv_len, pawn_table, material_table,
        eval_weights,
    )


# --- Pure-Python field accessors (required by UCI / iterative_deepening aging) ---
# Static typed getters/setters grouped by Numba field type keep real source
# locators for disk caching (cache=True) while avoiding 96 separate .nbc blobs.
_SCALAR_FIELDS = {
    "nodes_searched", "end_time", "game_history_count", "tt_generation",
    "nmp_min_ply", "last_iteration_pv_len",
}


@numba.njit(cache=True, nogil=True)
def _sc_get_u64(self):
    return self.nodes_searched


@numba.njit(cache=True, nogil=True)
def _sc_set_u64(self, value):
    self.nodes_searched = value


@numba.njit(cache=True, nogil=True)
def _sc_get_f64(self):
    return self.end_time


@numba.njit(cache=True, nogil=True)
def _sc_set_f64(self, value):
    self.end_time = value


@numba.njit(cache=True, nogil=True)
def _sc_get_u8(self):
    return self.tt_generation


@numba.njit(cache=True, nogil=True)
def _sc_set_u8(self, value):
    self.tt_generation = value


@numba.njit(cache=True, nogil=True)
def _sc_get_i32(self, idx):
    if idx == 0:
        return self.game_history_count
    elif idx == 1:
        return self.nmp_min_ply
    else:
        return self.last_iteration_pv_len


@numba.njit(cache=True, nogil=True)
def _sc_set_i32(self, idx, value):
    if idx == 0:
        self.game_history_count = value
    elif idx == 1:
        self.nmp_min_ply = value
    else:
        self.last_iteration_pv_len = value


@numba.njit(cache=True, nogil=True)
def _sc_get_tt(self):
    return self.transposition_table


@numba.njit(cache=True, nogil=True)
def _sc_get_pawn_table(self):
    return self.pawn_table


@numba.njit(cache=True, nogil=True)
def _sc_get_material_table(self):
    return self.material_table


@numba.njit(cache=True, nogil=True)
def _sc_get_i8_1d(self, idx):
    if idx == 0:
        return self.piece_stack
    else:
        return self.captured_piece_stack


@numba.njit(cache=True, nogil=True)
def _sc_get_i8_2d(self, idx):
    if idx == 0:
        return self.quiet_pieces_tried
    elif idx == 1:
        return self.capture_aggressor_tried
    elif idx == 2:
        return self.capture_victim_tried
    else:
        return self.capture_tosq_tried


@numba.njit(cache=True, nogil=True)
def _sc_get_u16_1d(self, idx):
    if idx == 0:
        return self.killer_moves
    elif idx == 1:
        return self.move_stack
    else:
        return self.last_iteration_pv


@numba.njit(cache=True, nogil=True)
def _sc_get_u16_2d(self, idx):
    if idx == 0:
        return self.pv_table
    elif idx == 1:
        return self.counter_moves
    elif idx == 2:
        return self.moves_buffer
    elif idx == 3:
        return self.quiet_moves_tried
    elif idx == 4:
        return self.bad_captures
    else:
        return self.capture_moves_tried


@numba.njit(cache=True, nogil=True)
def _sc_get_i16_1d(self, idx):
    if idx == 0:
        return self.pawn_correction_history
    elif idx == 1:
        return self.minor_correction_history
    elif idx == 2:
        return self.non_pawn_correction_history_white
    else:
        return self.non_pawn_correction_history_black


@numba.njit(cache=True, nogil=True)
def _sc_get_i16_2d(self):
    return self.low_ply_history


@numba.njit(cache=True, nogil=True)
def _sc_get_i16_3d(self):
    return self.pawn_history


@numba.njit(cache=True, nogil=True)
def _sc_get_i16_4d(self):
    return self.continuation_correction_history


@numba.njit(cache=True, nogil=True)
def _sc_get_i16_5d(self):
    return self.continuation_history


@numba.njit(cache=True, nogil=True)
def _sc_get_i32_1d(self, idx):
    if idx == 0:
        return self.static_eval_stack
    elif idx == 1:
        return self.mp_stage
    elif idx == 2:
        return self.mp_current_idx
    elif idx == 3:
        return self.mp_captures_end
    elif idx == 4:
        return self.mp_quiets_end
    elif idx == 5:
        return self.mp_bad_captures_count
    elif idx == 6:
        return self.mp_bad_captures_idx
    elif idx == 7:
        return self.cutoff_cnt
    elif idx == 8:
        return self.move_count_stack
    elif idx == 9:
        return self.reduction_stack
    else:
        return self.eval_weights


@numba.njit(cache=True, nogil=True)
def _sc_get_i32_2d(self, idx):
    if idx == 0:
        return self.history_table
    elif idx == 1:
        return self.move_scores
    else:
        return self.butterfly_history


@numba.njit(cache=True, nogil=True)
def _sc_get_i32_3d(self):
    return self.capture_history


@numba.njit(cache=True, nogil=True)
def _sc_get_u64_1d(self, idx):
    if idx == 0:
        return self.nodes_searched_array
    elif idx == 1:
        return self.game_history
    else:
        return self.ply_path_stack


@numba.njit(cache=True, nogil=True)
def _sc_get_bool_1d(self, idx):
    if idx == 0:
        return self.stop_flag
    elif idx == 1:
        return self.tt_hit_stack
    elif idx == 2:
        return self.move_is_capture_stack
    else:
        return self.tt_pv_stack


def _coerce_u64(value):
    return value if type(value) is np.uint64 else np.uint64(int(value) & 0xFFFFFFFFFFFFFFFF)


def _coerce_f64(value):
    return value if type(value) is float else float(value)


def _coerce_i32(value):
    if type(value) is np.int32:
        return value
    return np.int32(((int(value) + 0x80000000) & 0xFFFFFFFF) - 0x80000000)


def _coerce_u8(value):
    return value if type(value) is np.uint8 else np.uint8(int(value) & 0xFF)


_SCALAR_ACCESSOR_GROUPS = (
    (_sc_get_u64, _sc_set_u64, _coerce_u64, ("nodes_searched",)),
    (_sc_get_f64, _sc_set_f64, _coerce_f64, ("end_time",)),
    (_sc_get_u8, _sc_set_u8, _coerce_u8, ("tt_generation",)),
    (_sc_get_i32, _sc_set_i32, _coerce_i32, ("game_history_count", "nmp_min_ply", "last_iteration_pv_len")),
)

_ARRAY_ACCESSOR_GROUPS = (
    (_sc_get_tt, ("transposition_table",)),
    (_sc_get_pawn_table, ("pawn_table",)),
    (_sc_get_material_table, ("material_table",)),
    (_sc_get_i8_1d, ("piece_stack", "captured_piece_stack")),
    (
        _sc_get_i8_2d,
        (
            "quiet_pieces_tried", "capture_aggressor_tried",
            "capture_victim_tried", "capture_tosq_tried",
        ),
    ),
    (_sc_get_u16_1d, ("killer_moves", "move_stack", "last_iteration_pv")),
    (
        _sc_get_u16_2d,
        (
            "pv_table", "counter_moves", "moves_buffer",
            "quiet_moves_tried", "bad_captures", "capture_moves_tried",
        ),
    ),
    (
        _sc_get_i16_1d,
        (
            "pawn_correction_history", "minor_correction_history",
            "non_pawn_correction_history_white", "non_pawn_correction_history_black",
        ),
    ),
    (_sc_get_i16_2d, ("low_ply_history",)),
    (_sc_get_i16_3d, ("pawn_history",)),
    (_sc_get_i16_4d, ("continuation_correction_history",)),
    (_sc_get_i16_5d, ("continuation_history",)),
    (
        _sc_get_i32_1d,
        (
            "static_eval_stack", "mp_stage", "mp_current_idx", "mp_captures_end",
            "mp_quiets_end", "mp_bad_captures_count", "mp_bad_captures_idx",
            "cutoff_cnt", "move_count_stack", "reduction_stack",
            "eval_weights",
        ),
    ),
    (_sc_get_i32_2d, ("history_table", "move_scores", "butterfly_history")),
    (_sc_get_i32_3d, ("capture_history",)),
    (
        _sc_get_u64_1d,
        ("nodes_searched_array", "game_history", "ply_path_stack"),
    ),
    (
        _sc_get_bool_1d,
        ("stop_flag", "tt_hit_stack", "move_is_capture_stack", "tt_pv_stack"),
    ),
)


def _make_prop(getter, idx=None, setter=None, coercer=None):
    if idx is None:
        if setter is None:
            return property(lambda self, _g=getter: _g(self))
        return property(
            lambda self, _g=getter: _g(self),
            lambda self, value, _s=setter, _c=coercer: _s(self, _c(value)),
        )
    idx_i32 = np.int32(idx)
    if setter is None:
        return property(lambda self, _g=getter, _i=idx_i32: _g(self, _i))
    return property(
        lambda self, _g=getter, _i=idx_i32: _g(self, _i),
        lambda self, value, _s=setter, _i=idx_i32, _c=coercer: _s(self, _i, _c(value)),
    )


def _install_python_field_accessors():
    """Bind cached StructRef property accessors onto SearchContextProxy."""
    registered_scalars = set()
    registered_arrays = set()

    for getter, setter, coercer, names in _SCALAR_ACCESSOR_GROUPS:
        use_index = len(names) > 1
        for idx, name in enumerate(names):
            registered_scalars.add(name)
            setattr(
                SearchContextProxy,
                name,
                _make_prop(getter, idx if use_index else None, setter, coercer),
            )

    for getter, names in _ARRAY_ACCESSOR_GROUPS:
        use_index = len(names) > 1
        for idx, name in enumerate(names):
            registered_arrays.add(name)
            # Arrays: return live reference so in-place mutation works from Python.
            setattr(
                SearchContextProxy,
                name,
                _make_prop(getter, idx if use_index else None),
            )

    if registered_scalars != _SCALAR_FIELDS:
        raise RuntimeError(f"Scalar accessor mismatch: {registered_scalars ^ _SCALAR_FIELDS}")
    all_fields = set(_SEARCH_CONTEXT_FIELD_NAMES)
    if (registered_scalars | registered_arrays) != all_fields:
        raise RuntimeError(
            f"SearchContext accessor mismatch: {(registered_scalars | registered_arrays) ^ all_fields}"
        )

    # Backward-compatible Python array views into the AoS pawn_table.
    for _pt_field in (
        "keys", "w_king_sq", "b_king_sq", "castling_rights",
        "mg", "eg", "w_shield_mg", "w_shield_eg", "b_shield_mg", "b_shield_eg",
        "w_passed", "b_passed", "w_attacks_span", "b_attacks_span",
    ):
        setattr(
            SearchContextProxy,
            f"pawn_table_{_pt_field}",
            property(lambda self, _f=_pt_field: _sc_get_pawn_table(self)[_f]),
        )


_install_python_field_accessors()


def SearchContext(
    transposition_table, killer_moves, pv_table, history_table, butterfly_history,
    continuation_history, capture_history, pawn_history, pawn_correction_history,
    minor_correction_history, non_pawn_correction_history_white, non_pawn_correction_history_black,
    continuation_correction_history=None, stop_flag=None
):
    """
    Build a SearchContext StructRef. Allocation stays in pure Python so construction
    does not require a process-specific jitclass compile.
    """
    if continuation_history.shape[0] < 5:
        new_shape = (5,) + continuation_history.shape[1:]
        new_continuation_history = np.zeros(new_shape, dtype=np.int16)
        new_continuation_history[0:continuation_history.shape[0]] = continuation_history
        continuation_history = new_continuation_history

    if pawn_correction_history.shape[0] < CORRECTION_COLOR_SIZE:
        new_pawn_correction = np.zeros(CORRECTION_COLOR_SIZE, dtype=np.int16)
        new_pawn_correction[0:pawn_correction_history.shape[0]] = pawn_correction_history
        pawn_correction_history = new_pawn_correction

    if minor_correction_history.shape[0] < CORRECTION_COLOR_SIZE:
        new_minor_correction = np.zeros(CORRECTION_COLOR_SIZE, dtype=np.int16)
        new_minor_correction[0:minor_correction_history.shape[0]] = minor_correction_history
        minor_correction_history = new_minor_correction

    if continuation_correction_history is None:
        continuation_correction_history = np.zeros((12, 64, 12, 64), dtype=np.int16)

    # Ensure C-contiguous so typeof matches search_context_type layouts.
    transposition_table = np.ascontiguousarray(transposition_table)
    killer_moves = np.ascontiguousarray(killer_moves)
    pv_table = np.ascontiguousarray(pv_table)
    history_table = np.ascontiguousarray(history_table)
    butterfly_history = np.ascontiguousarray(butterfly_history)
    continuation_history = np.ascontiguousarray(continuation_history)
    capture_history = np.ascontiguousarray(capture_history)
    pawn_history = np.ascontiguousarray(pawn_history)
    pawn_correction_history = np.ascontiguousarray(pawn_correction_history)
    minor_correction_history = np.ascontiguousarray(minor_correction_history)
    non_pawn_correction_history_white = np.ascontiguousarray(non_pawn_correction_history_white)
    non_pawn_correction_history_black = np.ascontiguousarray(non_pawn_correction_history_black)
    continuation_correction_history = np.ascontiguousarray(continuation_correction_history)

    low_ply_history = np.zeros((LOW_PLY_HISTORY_SIZE, LOW_PLY_HISTORY_MOVE_SLOTS), dtype=np.int16)
    nodes_searched = np.uint64(0)
    # [0] publishes current iteration progress to Python; [1] is the optional
    # in-JIT node budget for this iteration (0 disables fixed-node stopping).
    nodes_searched_array = np.zeros(2, dtype=np.uint64)
    end_time = 0.0
    if stop_flag is None:
        stop_flag = np.array([False], dtype=np.bool_)
    else:
        stop_flag = np.ascontiguousarray(stop_flag)

    game_history = np.zeros(1024, dtype=np.uint64)
    game_history_count = np.int32(0)
    ply_path_stack = np.zeros(MAX_PLY, dtype=np.uint64)
    tt_generation = np.uint8(0)

    counter_moves = np.zeros((12, 64), dtype=np.uint16)
    move_stack = np.zeros(MAX_PLY, dtype=np.uint16)
    piece_stack = np.full(MAX_PLY, -1, dtype=np.int8)
    static_eval_stack = np.zeros(MAX_PLY, dtype=np.int32)

    move_scores = np.zeros((MAX_PLY, 256), dtype=np.int32)
    moves_buffer = np.zeros((MAX_PLY, 256), dtype=np.uint16)
    quiet_moves_tried = np.zeros((MAX_PLY, 64), dtype=np.uint16)
    quiet_pieces_tried = np.zeros((MAX_PLY, 64), dtype=np.int8)
    capture_moves_tried = np.zeros((MAX_PLY, 64), dtype=np.uint16)
    capture_aggressor_tried = np.zeros((MAX_PLY, 64), dtype=np.int8)
    capture_victim_tried = np.zeros((MAX_PLY, 64), dtype=np.int8)
    capture_tosq_tried = np.zeros((MAX_PLY, 64), dtype=np.int8)
    bad_captures = np.zeros((MAX_PLY, 256), dtype=np.uint16)

    mp_stage = np.zeros(MAX_PLY, dtype=np.int32)
    mp_current_idx = np.zeros(MAX_PLY, dtype=np.int32)
    mp_captures_end = np.zeros(MAX_PLY, dtype=np.int32)
    mp_quiets_end = np.zeros(MAX_PLY, dtype=np.int32)
    mp_bad_captures_count = np.zeros(MAX_PLY, dtype=np.int32)
    mp_bad_captures_idx = np.zeros(MAX_PLY, dtype=np.int32)

    cutoff_cnt = np.zeros(MAX_PLY, dtype=np.int32)
    move_count_stack = np.zeros(MAX_PLY, dtype=np.int32)
    tt_hit_stack = np.zeros(MAX_PLY, dtype=np.bool_)
    move_is_capture_stack = np.zeros(MAX_PLY, dtype=np.bool_)
    captured_piece_stack = np.full(MAX_PLY, -1, dtype=np.int8)
    reduction_stack = np.zeros(MAX_PLY, dtype=np.int32)
    tt_pv_stack = np.zeros(MAX_PLY, dtype=np.bool_)
    last_iteration_pv = np.zeros(MAX_PLY, dtype=np.uint16)
    last_iteration_pv_len = np.int32(0)

    pawn_table = np.zeros(262144, dtype=pawn_table_entry_dtype)
    pawn_table['keys'].fill(np.uint64(0xFFFFFFFFFFFFFFFF))
    pawn_table['w_king_sq'].fill(-1)
    pawn_table['b_king_sq'].fill(-1)

    material_table = np.zeros(MATERIAL_TABLE_SIZE, dtype=material_table_entry_dtype)
    material_table['key'].fill(np.uint64(0xFFFFFFFFFFFFFFFF))

    # Bug #17: never silently degrade to a short/zero weight table. evaluation.py reads indices up
    # to 98 under boundscheck=False, so a 64-long (or all-zero) fallback means out-of-bounds reads
    # and a meaningless evaluation. Fail loudly instead.
    try:
        from chess_engine.classical import constants as _classical_constants
        from tune_eval_match.eval_weights import default_eval_weights
        eval_weights = np.ascontiguousarray(default_eval_weights(_classical_constants), dtype=np.int32)
    except Exception as exc:
        raise RuntimeError(
            "SearchContext requires tune_eval_match.eval_weights.default_eval_weights() "
            "(runtime HCE weight table); refusing to fall back to an invalid table."
        ) from exc
    if eval_weights.shape[0] < 128:
        raise RuntimeError(
            f"eval_weights table too short ({eval_weights.shape[0]} < 128); "
            "evaluation.py indexes up to slot 98 with bounds checking disabled."
        )

    # Positional args MUST match search_context_spec order.
    ctx = SearchContextProxy(
        transposition_table,
        killer_moves,
        pv_table,
        history_table,
        nodes_searched,
        nodes_searched_array,
        end_time,
        stop_flag,
        game_history,
        game_history_count,
        ply_path_stack,
        tt_generation,
        counter_moves,
        move_stack,
        piece_stack,
        static_eval_stack,
        move_scores,
        moves_buffer,
        quiet_moves_tried,
        quiet_pieces_tried,
        bad_captures,
        mp_stage,
        mp_current_idx,
        mp_captures_end,
        mp_quiets_end,
        mp_bad_captures_count,
        mp_bad_captures_idx,
        continuation_history,
        low_ply_history,
        pawn_history,
        pawn_correction_history,
        minor_correction_history,
        non_pawn_correction_history_white,
        non_pawn_correction_history_black,
        continuation_correction_history,
        butterfly_history,
        capture_history,
        capture_moves_tried,
        capture_aggressor_tried,
        capture_victim_tried,
        capture_tosq_tried,
        np.int32(0),
        cutoff_cnt,
        move_count_stack,
        tt_hit_stack,
        move_is_capture_stack,
        captured_piece_stack,
        reduction_stack,
        tt_pv_stack,
        last_iteration_pv,
        last_iteration_pv_len,
        pawn_table,
        material_table,
        eval_weights,
    )
    return ctx


def create_smp_helper_context(main_context):
    """
    Create a thread-private SearchContext for a Lazy SMP helper worker.
    Wraps main_context.transposition_table, main_context.stop_flag, and SF19
    SharedHistories (pawn_history, continuation_history, pawn_correction_history,
    minor_correction_history, non_pawn_correction_history_white,
    non_pawn_correction_history_black) via np.frombuffer so each helper thread
    owns an independent Numba NRT_MemInfo header (preventing atomic refcount
    contention across CPU cores) while sharing physical memory.
    """
    main_tt = main_context.transposition_table
    main_stop = main_context.stop_flag
    shared_tt = np.frombuffer(main_tt.data, dtype=tt_entry_dtype)
    shared_stop_flag = np.frombuffer(main_stop.data, dtype=np.bool_)

    killer_moves = np.zeros(MAX_PLY * 2, dtype=np.uint16)
    pv_table = np.zeros((MAX_PLY, MAX_PLY), dtype=np.uint16)
    history_table = np.zeros((12, 64), dtype=np.int32)
    butterfly_history = np.zeros((64, 64), dtype=np.int32)
    capture_history = np.zeros((12, 64, 6), dtype=np.int32)
    continuation_correction_history = np.zeros((12, 64, 12, 64), dtype=np.int16)

    # SF19 SharedHistories: zero-copy physical memory sharing with distinct NRT_MemInfo headers.
    shared_cont = np.frombuffer(
        main_context.continuation_history.data, dtype=np.int16
    ).reshape(main_context.continuation_history.shape)
    shared_pawn_hist = np.frombuffer(
        main_context.pawn_history.data, dtype=np.int16
    ).reshape(main_context.pawn_history.shape)
    shared_pawn_corr = np.frombuffer(
        main_context.pawn_correction_history.data, dtype=np.int16
    ).reshape(main_context.pawn_correction_history.shape)
    shared_minor_corr = np.frombuffer(
        main_context.minor_correction_history.data, dtype=np.int16
    ).reshape(main_context.minor_correction_history.shape)
    shared_np_corr_w = np.frombuffer(
        main_context.non_pawn_correction_history_white.data, dtype=np.int16
    ).reshape(main_context.non_pawn_correction_history_white.shape)
    shared_np_corr_b = np.frombuffer(
        main_context.non_pawn_correction_history_black.data, dtype=np.int16
    ).reshape(main_context.non_pawn_correction_history_black.shape)

    helper_ctx = SearchContext(
        shared_tt,
        killer_moves,
        pv_table,
        history_table,
        butterfly_history,
        shared_cont,
        capture_history,
        shared_pawn_hist,
        shared_pawn_corr,
        shared_minor_corr,
        shared_np_corr_w,
        shared_np_corr_b,
        continuation_correction_history,
        stop_flag=shared_stop_flag,
    )
    helper_ctx.eval_weights[:] = main_context.eval_weights[:]
    return helper_ctx


def reset_search_context(ctx, reset_shared=True):
    """
    Reset thread-local history tables, stacks, pawn/material hash tables, and counters on ctx
    (used on ucinewgame for both main and Lazy SMP helper contexts).
    Pass reset_shared=False for helpers to avoid redundant resets of SharedHistories buffers.
    """
    ctx.killer_moves.fill(0)
    ctx.pv_table.fill(0)
    ctx.history_table.fill(0)
    ctx.butterfly_history.fill(0)
    ctx.capture_history.fill(0)
    ctx.continuation_correction_history.fill(0)
    if reset_shared:
        ctx.continuation_history.fill(0)
        ctx.pawn_history.fill(-1238)
        ctx.pawn_correction_history.fill(0)
        ctx.minor_correction_history.fill(0)
        ctx.non_pawn_correction_history_white.fill(0)
        ctx.non_pawn_correction_history_black.fill(0)
    ctx.counter_moves.fill(0)
    ctx.low_ply_history.fill(0)
    ctx.move_stack.fill(0)
    ctx.piece_stack.fill(-1)
    ctx.static_eval_stack.fill(0)
    ctx.reduction_stack.fill(0)
    ctx.tt_pv_stack.fill(False)
    ctx.last_iteration_pv.fill(0)
    ctx.last_iteration_pv_len = np.int32(0)
    ctx.nodes_searched = np.uint64(0)
    ctx.nodes_searched_array.fill(0)
    # Bug #29: per-game state that used to survive ucinewgame.
    ctx.game_history.fill(0)
    ctx.game_history_count = np.int32(0)
    ctx.tt_generation = np.uint8(0)
    ctx.nmp_min_ply = np.int32(0)
    ctx.cutoff_cnt.fill(0)
    ctx.move_count_stack.fill(0)
    ctx.tt_hit_stack.fill(False)
    ctx.move_is_capture_stack.fill(False)
    ctx.captured_piece_stack.fill(-1)
    ctx.pawn_table_keys.fill(np.uint64(0xFFFFFFFFFFFFFFFF))
    ctx.pawn_table_w_king_sq.fill(-1)
    ctx.pawn_table_b_king_sq.fill(-1)
    ctx.material_table['key'].fill(np.uint64(0xFFFFFFFFFFFFFFFF))
    ctx.stop_flag[0] = False
    search_mod = sys.modules.get(__package__ + ".search")
    if search_mod is not None and hasattr(search_mod, "_reset_cached_helper_contexts"):
        search_mod._reset_cached_helper_contexts(ctx)


def create_default_search_context(tt_mb: int = 1):
    """Allocate default buffers and build a SearchContext (convenience factory for eval/tests)."""
    from chess_engine.classical.transposition_table import create_transposition_table

    return SearchContext(
        create_transposition_table(tt_mb),
        np.zeros(MAX_PLY * 2, dtype=np.uint16),
        np.zeros((MAX_PLY, MAX_PLY), dtype=np.uint16),
        np.zeros((12, 64), dtype=np.int32),
        np.zeros((64, 64), dtype=np.int32),
        np.zeros((5, 12, 64, 12, 64), dtype=np.int16),
        np.zeros((12, 64, 6), dtype=np.int32),
        np.full((8192, 12, 64), -1238, dtype=np.int16),
        np.zeros(CORRECTION_COLOR_SIZE, dtype=np.int16),
        np.zeros(CORRECTION_COLOR_SIZE, dtype=np.int16),
        np.zeros(CORRECTION_HISTORY_SIZE, dtype=np.int16),
        np.zeros(CORRECTION_HISTORY_SIZE, dtype=np.int16),
    )
