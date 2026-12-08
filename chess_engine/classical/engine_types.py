"""Numba StructRef definitions, stable type signatures, and deferred compilation helpers."""
import os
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


def njit_sig(sig, **kwargs):
    """Explicit-signature @numba.njit that defers eager compile when CHESS_NUMBA_DEFER_EAGER=1."""
    def decorator(fn):
        disp = numba.njit(**kwargs)(fn)
        disp._explicit_sig = sig
        if not os.environ.get("CHESS_NUMBA_DEFER_EAGER"):
            disp.compile(sig)
            disp.disable_compile()
        return disp
    return decorator


def compile_explicit(*dispatchers):
    """Compile (or load from disk cache) and lock explicit-signature dispatchers."""
    for disp in dispatchers:
        sig = getattr(disp, "_explicit_sig", None)
        if sig is not None and not disp.overloads:
            disp.compile(sig)
            disp.disable_compile()


WHITE, BLACK = 0, 1
PAWN, KNIGHT, BISHOP, ROOK, QUEEN, KING = 0, 1, 2, 3, 4, 5

piece_bbs_signature = numba.uint64[::1]
occupancy_bbs_signature = numba.uint64[::1]
game_state_signature = numba.uint64[::1]
piece_counts_signature = numba.types.UniTuple(numba.int32, 12)
unmake_info_signature = numba.types.Tuple([
    numba.int8, numba.int8, numba.uint8, numba.uint8, numba.uint16,
    numba.uint64, numba.uint64, numba.uint64, numba.uint64, numba.uint64, numba.uint64,
])

undo_entry_dtype = np.dtype([
    ('zobrist_key', np.uint64), ('pawn_key', np.uint64), ('minor_key', np.uint64),
    ('np_white_key', np.uint64), ('np_black_key', np.uint64), ('psqt_score', np.uint64),
    ('halfmove_clock', np.uint16), ('moving_piece', np.int8), ('captured_piece', np.int8),
    ('castling_rights', np.uint8), ('ep_square', np.uint8), ('pad', np.uint8, 10),
])
numba_undo_entry_type = numba.from_dtype(undo_entry_dtype)
undo_stack_signature = numba.types.Array(numba_undo_entry_type, 1, 'C')

search_stack_entry_dtype = np.dtype([
    ('ply_hash', np.uint64), ('static_eval', np.int32), ('reduction', np.int32),
    ('cutoff_cnt', np.int32), ('move_count', np.int32), ('mp_stage', np.int32),
    ('mp_current_idx', np.int32), ('mp_captures_end', np.int32), ('mp_quiets_end', np.int32),
    ('mp_bad_captures_count', np.int32), ('mp_bad_captures_idx', np.int32),
    ('move', np.uint16), ('piece', np.int8), ('captured_piece', np.int8),
    ('tt_hit', np.bool_), ('move_is_capture', np.bool_), ('tt_pv', np.bool_),
    ('pad', np.uint8, 9),
])
numba_search_stack_entry_type = numba.from_dtype(search_stack_entry_dtype)
search_stack_signature = numba.types.Array(numba_search_stack_entry_type, 1, 'C')

pawn_table_entry_dtype = np.dtype([
    ('keys', np.uint64), ('w_passed', np.uint64), ('b_passed', np.uint64),
    ('w_attacks_span', np.uint64), ('b_attacks_span', np.uint64),
    ('mg', np.int32), ('eg', np.int32),
    ('w_shield_mg', np.int16), ('w_shield_eg', np.int16),
    ('b_shield_mg', np.int16), ('b_shield_eg', np.int16),
    ('w_king_sq', np.int8), ('b_king_sq', np.int8),
    ('castling_rights', np.uint8), ('padding', np.uint8, 5),
])
numba_pawn_table_entry_type = numba.from_dtype(pawn_table_entry_dtype)

material_table_entry_dtype = np.dtype([
    ('key', np.uint64), ('ew_sig', np.uint64),
    ('mg_val', np.int32), ('eg_val', np.int32), ('npm', np.int32), ('phase', np.int32),
])
numba_material_table_entry_type = numba.from_dtype(material_table_entry_dtype)

# Field order is part of the StructRef cache key; keep C-contiguous layouts exact.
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
    ('tt_generation', numba.uint8),
    ('counter_moves', numba.uint16[:, ::1]),
    ('search_stack', search_stack_signature),
    ('undo_stack', undo_stack_signature),
    ('move_scores', numba.int32[:, ::1]),
    ('moves_buffer', numba.uint16[:, ::1]),
    ('quiet_moves_tried', numba.uint16[:, ::1]),
    ('quiet_pieces_tried', numba.int8[:, ::1]),
    ('bad_captures', numba.uint16[:, ::1]),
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
    ('last_iteration_pv', numba.uint16[::1]),
    ('last_iteration_pv_len', numba.int32),
    ('pawn_table', numba.types.Array(numba_pawn_table_entry_type, 1, 'C')),
    ('material_table', numba.types.Array(numba_material_table_entry_type, 1, 'C')),
    ('eval_weights', numba.int32[::1]),
]
_SEARCH_CONTEXT_FIELD_NAMES = [name for name, _ in search_context_spec]


class SearchContextProxy(structref.StructRefProxy):
    """Python-side proxy for the disk-cached SearchContext StructRef."""

    def __new__(cls, *args):
        if cls is SearchContextProxy and len(args) == len(_SEARCH_CONTEXT_FIELD_NAMES):
            return _construct_search_context_proxy(*args)
        return structref.StructRefProxy.__new__(cls, *args)


@structref.register
class SearchContextType(types.StructRef):
    """StructRef type dropping literal specializations for stable disk-cache keys."""

    def preprocess_fields(self, fields):
        return tuple((name, types.unliteral(typ)) for name, typ in fields)


structref.define_proxy(SearchContextProxy, SearchContextType, _SEARCH_CONTEXT_FIELD_NAMES)
search_context_type = SearchContextType(tuple(search_context_spec))


@numba.njit(cache=True)
def _construct_search_context_proxy(
    transposition_table, killer_moves, pv_table, history_table, nodes_searched, nodes_searched_array,
    end_time, stop_flag, game_history, game_history_count, tt_generation, counter_moves,
    search_stack, undo_stack, move_scores, moves_buffer, quiet_moves_tried, quiet_pieces_tried,
    bad_captures, continuation_history, low_ply_history, pawn_history, pawn_correction_history,
    minor_correction_history, non_pawn_correction_history_white, non_pawn_correction_history_black,
    continuation_correction_history, butterfly_history, capture_history, capture_moves_tried,
    capture_aggressor_tried, capture_victim_tried, capture_tosq_tried, nmp_min_ply,
    last_iteration_pv, last_iteration_pv_len, pawn_table, material_table, eval_weights,
):
    """Disk-cached StructRef constructor matching search_context_spec field order."""
    return SearchContextProxy(
        transposition_table, killer_moves, pv_table, history_table, nodes_searched, nodes_searched_array,
        end_time, stop_flag, game_history, game_history_count, tt_generation, counter_moves,
        search_stack, undo_stack, move_scores, moves_buffer, quiet_moves_tried, quiet_pieces_tried,
        bad_captures, continuation_history, low_ply_history, pawn_history, pawn_correction_history,
        minor_correction_history, non_pawn_correction_history_white, non_pawn_correction_history_black,
        continuation_correction_history, butterfly_history, capture_history, capture_moves_tried,
        capture_aggressor_tried, capture_victim_tried, capture_tosq_tried, nmp_min_ply,
        last_iteration_pv, last_iteration_pv_len, pawn_table, material_table, eval_weights,
    )


_SCALAR_FIELDS = {
    "nodes_searched", "end_time", "game_history_count", "tt_generation",
    "nmp_min_ply", "last_iteration_pv_len",
}


@numba.njit(cache=True, nogil=True)
def _sc_get_u64(self): return self.nodes_searched
@numba.njit(cache=True, nogil=True)
def _sc_set_u64(self, value): self.nodes_searched = value
@numba.njit(cache=True, nogil=True)
def _sc_get_f64(self): return self.end_time
@numba.njit(cache=True, nogil=True)
def _sc_set_f64(self, value): self.end_time = value
@numba.njit(cache=True, nogil=True)
def _sc_get_u8(self): return self.tt_generation
@numba.njit(cache=True, nogil=True)
def _sc_set_u8(self, value): self.tt_generation = value
@numba.njit(cache=True, nogil=True)
def _sc_get_i32(self, idx):
    return self.game_history_count if idx == 0 else (self.nmp_min_ply if idx == 1 else self.last_iteration_pv_len)
@numba.njit(cache=True, nogil=True)
def _sc_set_i32(self, idx, value):
    if idx == 0: self.game_history_count = value
    elif idx == 1: self.nmp_min_ply = value
    else: self.last_iteration_pv_len = value
@numba.njit(cache=True, nogil=True)
def _sc_get_tt(self): return self.transposition_table
@numba.njit(cache=True, nogil=True)
def _sc_get_pawn_table(self): return self.pawn_table
@numba.njit(cache=True, nogil=True)
def _sc_get_material_table(self): return self.material_table
@numba.njit(cache=True, nogil=True)
def _sc_get_search_stack(self): return self.search_stack
@numba.njit(cache=True, nogil=True)
def _sc_get_undo_stack(self): return self.undo_stack
@numba.njit(cache=True, nogil=True)
def _sc_get_i8_2d(self, idx):
    if idx == 0: return self.quiet_pieces_tried
    if idx == 1: return self.capture_aggressor_tried
    return self.capture_victim_tried if idx == 2 else self.capture_tosq_tried
@numba.njit(cache=True, nogil=True)
def _sc_get_u16_1d(self, idx): return self.killer_moves if idx == 0 else self.last_iteration_pv
@numba.njit(cache=True, nogil=True)
def _sc_get_u16_2d(self, idx):
    if idx == 0: return self.pv_table
    if idx == 1: return self.counter_moves
    if idx == 2: return self.moves_buffer
    if idx == 3: return self.quiet_moves_tried
    return self.bad_captures if idx == 4 else self.capture_moves_tried
@numba.njit(cache=True, nogil=True)
def _sc_get_i16_1d(self, idx):
    if idx == 0: return self.pawn_correction_history
    if idx == 1: return self.minor_correction_history
    return self.non_pawn_correction_history_white if idx == 2 else self.non_pawn_correction_history_black
@numba.njit(cache=True, nogil=True)
def _sc_get_i16_2d(self): return self.low_ply_history
@numba.njit(cache=True, nogil=True)
def _sc_get_i16_3d(self): return self.pawn_history
@numba.njit(cache=True, nogil=True)
def _sc_get_i16_4d(self): return self.continuation_correction_history
@numba.njit(cache=True, nogil=True)
def _sc_get_i16_5d(self): return self.continuation_history
@numba.njit(cache=True, nogil=True)
def _sc_get_i32_1d(self): return self.eval_weights
@numba.njit(cache=True, nogil=True)
def _sc_get_i32_2d(self, idx):
    return self.history_table if idx == 0 else (self.move_scores if idx == 1 else self.butterfly_history)
@numba.njit(cache=True, nogil=True)
def _sc_get_i32_3d(self): return self.capture_history
@numba.njit(cache=True, nogil=True)
def _sc_get_u64_1d(self, idx): return self.nodes_searched_array if idx == 0 else self.game_history
@numba.njit(cache=True, nogil=True)
def _sc_get_bool_1d(self): return self.stop_flag


def _coerce_u64(v): return v if type(v) is np.uint64 else np.uint64(int(v) & 0xFFFFFFFFFFFFFFFF)
def _coerce_f64(v): return v if type(v) is float else float(v)
def _coerce_i32(v): return v if type(v) is np.int32 else np.int32(((int(v) + 0x80000000) & 0xFFFFFFFF) - 0x80000000)
def _coerce_u8(v): return v if type(v) is np.uint8 else np.uint8(int(v) & 0xFF)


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
    (_sc_get_search_stack, ("search_stack",)),
    (_sc_get_undo_stack, ("undo_stack",)),
    (_sc_get_i8_2d, ("quiet_pieces_tried", "capture_aggressor_tried", "capture_victim_tried", "capture_tosq_tried")),
    (_sc_get_u16_1d, ("killer_moves", "last_iteration_pv")),
    (_sc_get_u16_2d, ("pv_table", "counter_moves", "moves_buffer", "quiet_moves_tried", "bad_captures", "capture_moves_tried")),
    (_sc_get_i16_1d, ("pawn_correction_history", "minor_correction_history", "non_pawn_correction_history_white", "non_pawn_correction_history_black")),
    (_sc_get_i16_2d, ("low_ply_history",)),
    (_sc_get_i16_3d, ("pawn_history",)),
    (_sc_get_i16_4d, ("continuation_correction_history",)),
    (_sc_get_i16_5d, ("continuation_history",)),
    (_sc_get_i32_1d, ("eval_weights",)),
    (_sc_get_i32_2d, ("history_table", "move_scores", "butterfly_history")),
    (_sc_get_i32_3d, ("capture_history",)),
    (_sc_get_u64_1d, ("nodes_searched_array", "game_history")),
    (_sc_get_bool_1d, ("stop_flag",)),
)


def _make_prop(getter, idx=None, setter=None, coercer=None):
    if idx is None:
        if setter is None:
            return property(lambda self, _g=getter: _g(self))
        return property(lambda self, _g=getter: _g(self), lambda self, v, _s=setter, _c=coercer: _s(self, _c(v)))
    idx_i32 = np.int32(idx)
    if setter is None:
        return property(lambda self, _g=getter, _i=idx_i32: _g(self, _i))
    return property(lambda self, _g=getter, _i=idx_i32: _g(self, _i), lambda self, v, _s=setter, _i=idx_i32, _c=coercer: _s(self, _i, _c(v)))


def _install_python_field_accessors():
    """Bind cached StructRef property accessors onto SearchContextProxy."""
    reg_scalars, reg_arrays = set(), set()
    for getter, setter, coercer, names in _SCALAR_ACCESSOR_GROUPS:
        use_idx = len(names) > 1
        for idx, name in enumerate(names):
            reg_scalars.add(name)
            setattr(SearchContextProxy, name, _make_prop(getter, idx if use_idx else None, setter, coercer))
    for getter, names in _ARRAY_ACCESSOR_GROUPS:
        use_idx = len(names) > 1
        for idx, name in enumerate(names):
            reg_arrays.add(name)
            setattr(SearchContextProxy, name, _make_prop(getter, idx if use_idx else None))
    if reg_scalars != _SCALAR_FIELDS or (reg_scalars | reg_arrays) != set(_SEARCH_CONTEXT_FIELD_NAMES):
        raise RuntimeError("SearchContext accessor mismatch")

    for _f in (
        "keys", "w_king_sq", "b_king_sq", "castling_rights", "mg", "eg",
        "w_shield_mg", "w_shield_eg", "b_shield_mg", "b_shield_eg",
        "w_passed", "b_passed", "w_attacks_span", "b_attacks_span",
    ):
        setattr(SearchContextProxy, f"pawn_table_{_f}", property(lambda self, _f=_f: _sc_get_pawn_table(self)[_f]))
    for _attr, _ssf in (
        ("ply_path_stack", "ply_hash"), ("static_eval_stack", "static_eval"),
        ("reduction_stack", "reduction"), ("cutoff_cnt", "cutoff_cnt"),
        ("move_count_stack", "move_count"), ("mp_stage", "mp_stage"),
        ("mp_current_idx", "mp_current_idx"), ("mp_captures_end", "mp_captures_end"),
        ("mp_quiets_end", "mp_quiets_end"), ("mp_bad_captures_count", "mp_bad_captures_count"),
        ("mp_bad_captures_idx", "mp_bad_captures_idx"), ("move_stack", "move"),
        ("piece_stack", "piece"), ("captured_piece_stack", "captured_piece"),
        ("tt_hit_stack", "tt_hit"), ("move_is_capture_stack", "move_is_capture"),
        ("tt_pv_stack", "tt_pv"),
    ):
        setattr(SearchContextProxy, _attr, property(lambda self, _f=_ssf: _sc_get_search_stack(self)[_f]))


_install_python_field_accessors()


def _pad_1d(arr, target_len):
    if arr.shape[0] < target_len:
        out = np.zeros(target_len, dtype=arr.dtype)
        out[0:arr.shape[0]] = arr
        return out
    return np.ascontiguousarray(arr)


def SearchContext(
    transposition_table, killer_moves, pv_table, history_table, butterfly_history,
    continuation_history, capture_history, pawn_history, pawn_correction_history,
    minor_correction_history, non_pawn_correction_history_white, non_pawn_correction_history_black,
    continuation_correction_history=None, stop_flag=None,
):
    """Allocate C-contiguous buffers and construct a SearchContext StructRef."""
    if continuation_history.shape[0] < 5:
        out = np.zeros((5,) + continuation_history.shape[1:], dtype=np.int16)
        out[0:continuation_history.shape[0]] = continuation_history
        continuation_history = out
    pawn_correction_history = _pad_1d(pawn_correction_history, CORRECTION_COLOR_SIZE)
    minor_correction_history = _pad_1d(minor_correction_history, CORRECTION_COLOR_SIZE)
    if continuation_correction_history is None:
        continuation_correction_history = np.zeros((12, 64, 12, 64), dtype=np.int16)
    stop_flag = np.array([False], dtype=np.bool_) if stop_flag is None else np.ascontiguousarray(stop_flag)

    search_stack = np.zeros(MAX_PLY + 4, dtype=search_stack_entry_dtype)
    search_stack['piece'].fill(-1)
    search_stack['captured_piece'].fill(-1)

    pawn_table = np.zeros(262144, dtype=pawn_table_entry_dtype)
    pawn_table['keys'].fill(np.uint64(0xFFFFFFFFFFFFFFFF))
    pawn_table['w_king_sq'].fill(-1)
    pawn_table['b_king_sq'].fill(-1)
    material_table = np.zeros(MATERIAL_TABLE_SIZE, dtype=material_table_entry_dtype)
    material_table['key'].fill(np.uint64(0xFFFFFFFFFFFFFFFF))

    try:
        from chess_engine.classical import constants as _classical_constants
        from tune_eval_match.eval_weights import default_eval_weights
        eval_weights = np.ascontiguousarray(default_eval_weights(_classical_constants), dtype=np.int32)
    except Exception as exc:
        raise RuntimeError("SearchContext requires tune_eval_match.eval_weights.default_eval_weights()") from exc
    if eval_weights.shape[0] < 128:
        raise RuntimeError(f"eval_weights table too short ({eval_weights.shape[0]} < 128)")

    nodes_searched_array = np.zeros(2, dtype=np.uint64)
    return SearchContextProxy(
        np.ascontiguousarray(transposition_table), np.ascontiguousarray(killer_moves),
        np.ascontiguousarray(pv_table), np.ascontiguousarray(history_table),
        np.uint64(0), nodes_searched_array, 0.0, stop_flag,
        np.zeros(1024, dtype=np.uint64), np.int32(0), np.uint8(0),
        np.zeros((12, 64), dtype=np.uint16), search_stack, np.zeros(MAX_PLY + 4, dtype=undo_entry_dtype),
        np.zeros((MAX_PLY, 256), dtype=np.int32), np.zeros((MAX_PLY, 256), dtype=np.uint16),
        np.zeros((MAX_PLY, 64), dtype=np.uint16), np.zeros((MAX_PLY, 64), dtype=np.int8),
        np.zeros((MAX_PLY, 256), dtype=np.uint16), np.ascontiguousarray(continuation_history),
        np.zeros((LOW_PLY_HISTORY_SIZE, LOW_PLY_HISTORY_MOVE_SLOTS), dtype=np.int16),
        np.ascontiguousarray(pawn_history), pawn_correction_history, minor_correction_history,
        np.ascontiguousarray(non_pawn_correction_history_white),
        np.ascontiguousarray(non_pawn_correction_history_black),
        np.ascontiguousarray(continuation_correction_history),
        np.ascontiguousarray(butterfly_history), np.ascontiguousarray(capture_history),
        np.zeros((MAX_PLY, 64), dtype=np.uint16), np.zeros((MAX_PLY, 64), dtype=np.int8),
        np.zeros((MAX_PLY, 64), dtype=np.int8), np.zeros((MAX_PLY, 64), dtype=np.int8),
        np.int32(0), np.zeros(MAX_PLY, dtype=np.uint16), np.int32(0),
        pawn_table, material_table, eval_weights,
    )


def create_smp_helper_context(main_context):
    """Create a thread-private SearchContext sharing TT, stop_flag, and SF19 SharedHistories."""
    def _alias(arr): return np.frombuffer(arr.data, dtype=arr.dtype).reshape(arr.shape)
    helper_ctx = SearchContext(
        np.frombuffer(main_context.transposition_table.data, dtype=tt_entry_dtype),
        np.zeros(MAX_PLY * 2, dtype=np.uint16), np.zeros((MAX_PLY, MAX_PLY), dtype=np.uint16),
        np.zeros((12, 64), dtype=np.int32), np.zeros((64, 64), dtype=np.int32),
        _alias(main_context.continuation_history), np.zeros((12, 64, 6), dtype=np.int32),
        _alias(main_context.pawn_history), _alias(main_context.pawn_correction_history),
        _alias(main_context.minor_correction_history),
        _alias(main_context.non_pawn_correction_history_white),
        _alias(main_context.non_pawn_correction_history_black),
        np.zeros((12, 64, 12, 64), dtype=np.int16),
        stop_flag=np.frombuffer(main_context.stop_flag.data, dtype=np.bool_),
    )
    helper_ctx.eval_weights[:] = main_context.eval_weights[:]
    return helper_ctx


def reset_search_context(ctx, reset_shared=True):
    """Reset per-game/thread histories, stacks, and hash tables on ctx (ucinewgame)."""
    for arr in (
        ctx.killer_moves, ctx.pv_table, ctx.history_table, ctx.butterfly_history,
        ctx.capture_history, ctx.continuation_correction_history, ctx.counter_moves,
        ctx.low_ply_history, ctx.last_iteration_pv, ctx.nodes_searched_array, ctx.game_history,
    ):
        arr.fill(0)
    if reset_shared:
        for arr in (
            ctx.continuation_history, ctx.pawn_correction_history, ctx.minor_correction_history,
            ctx.non_pawn_correction_history_white, ctx.non_pawn_correction_history_black,
        ):
            arr.fill(0)
        ctx.pawn_history.fill(-1238)
    ss = ctx.search_stack
    ss.view(np.uint8).fill(0)
    ss['piece'].fill(-1)
    ss['captured_piece'].fill(-1)
    ctx.last_iteration_pv_len = np.int32(0)
    ctx.nodes_searched = np.uint64(0)
    ctx.game_history_count = np.int32(0)
    ctx.tt_generation = np.uint8(0)
    ctx.nmp_min_ply = np.int32(0)
    ctx.pawn_table_keys.fill(np.uint64(0xFFFFFFFFFFFFFFFF))
    ctx.pawn_table_w_king_sq.fill(-1)
    ctx.pawn_table_b_king_sq.fill(-1)
    ctx.material_table['key'].fill(np.uint64(0xFFFFFFFFFFFFFFFF))
    ctx.stop_flag[0] = False
    search_mod = sys.modules.get(__package__ + ".search")
    if search_mod is not None and hasattr(search_mod, "_reset_cached_helper_contexts"):
        search_mod._reset_cached_helper_contexts(ctx)


def create_default_search_context(tt_mb: int = 1):
    """Allocate default buffers and build a SearchContext for tests/eval."""
    from chess_engine.classical.transposition_table import create_transposition_table
    return SearchContext(
        create_transposition_table(tt_mb),
        np.zeros(MAX_PLY * 2, dtype=np.uint16), np.zeros((MAX_PLY, MAX_PLY), dtype=np.uint16),
        np.zeros((12, 64), dtype=np.int32), np.zeros((64, 64), dtype=np.int32),
        np.zeros((5, 12, 64, 12, 64), dtype=np.int16), np.zeros((12, 64, 6), dtype=np.int32),
        np.full((8192, 12, 64), -1238, dtype=np.int16),
        np.zeros(CORRECTION_COLOR_SIZE, dtype=np.int16), np.zeros(CORRECTION_COLOR_SIZE, dtype=np.int16),
        np.zeros(CORRECTION_HISTORY_SIZE, dtype=np.int16), np.zeros(CORRECTION_HISTORY_SIZE, dtype=np.int16),
    )
