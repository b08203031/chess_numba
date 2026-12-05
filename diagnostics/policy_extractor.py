"""Module 2: MultiPV root policy extraction (Softmax / Argmax) for Classical engines and Stockfish."""
from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import chess
import chess.engine
import numpy as np

from chess_engine.classical.board_operations import make_move, unmake_move
from chess_engine.classical.constants import (
    CORRECTION_COLOR_SIZE,
    CORRECTION_HISTORY_SIZE,
    INFINITY,
    MATE_IN_MAX_PLY,
    MAX_PLY,
    NO_MOVE,
    PAWN_HISTORY_SIZE,
    VALUE_KNOWN_WIN,
)
from chess_engine.classical.core import generate_legal_moves
from chess_engine.classical.engine_types import SearchContext, reset_search_context
from chess_engine.classical.fen_parser import parse_fen
from chess_engine.classical.move import (
    SPECIAL_MOVE_FLAG_EN_PASSANT,
    get_special_move_flag,
    get_to_square,
    move_to_uci,
)
from chess_engine.classical.search import (
    _b_false,
    _b_true,
    _i32,
    _search,
    _u16,
    iterative_deepening_search,
    quiescence_search,
)
from chess_engine.classical.transposition_table import (
    clear_transposition_table,
    create_transposition_table,
)

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_STOCKFISH_PATH = ROOT / "external" / "stockfish" / "stockfish-windows-x86-64-avx2.exe"


@dataclass(frozen=True)
class CandidatePolicy:
    """Extracted root move scores and normalized probability distribution."""

    depth: int
    temperature: float
    ranked_moves: tuple[tuple[int, str, float], ...]  # (engine_move_u16, uci, score_cp)
    probabilities: dict[int, float]                   # engine_move_u16 -> prob


def clamp_eval_for_policy(score_cp: float, mate_clamp: float = 2000.0) -> float:
    """Clamp mate/known-win scores so single decisive lines do not crush Softmax averages."""
    if score_cp >= MATE_IN_MAX_PLY or score_cp >= VALUE_KNOWN_WIN:
        return min(mate_clamp, max(float(VALUE_KNOWN_WIN), float(score_cp))) if mate_clamp > VALUE_KNOWN_WIN else mate_clamp
    if score_cp <= -MATE_IN_MAX_PLY or score_cp <= -VALUE_KNOWN_WIN:
        return -mate_clamp
    if score_cp > mate_clamp:
        return mate_clamp
    if score_cp < -mate_clamp:
        return -mate_clamp
    return float(score_cp)


def softmax_policy(
    move_scores: list[tuple[int, float]] | dict[int, float],
    temperature: float = 50.0,
    mate_clamp: float = 2000.0,
) -> dict[int, float]:
    """Convert root centipawn scores into a normalized Softmax or Hard-Argmax distribution."""
    items = list(move_scores.items()) if isinstance(move_scores, dict) else list(move_scores)
    if not items:
        return {}

    clamped = [(int(mv), clamp_eval_for_policy(sc, mate_clamp=mate_clamp)) for mv, sc in items]
    max_sc = max(sc for _, sc in clamped)

    if temperature <= 0.0:
        best_mv = max(clamped, key=lambda pair: pair[1])[0]
        return {mv: (1.0 if mv == best_mv else 0.0) for mv, _ in clamped}

    exps = [math.exp((sc - max_sc) / temperature) for _, sc in clamped]
    total_exp = sum(exps)
    if total_exp <= 0.0:
        uniform = 1.0 / len(clamped)
        return {mv: uniform for mv, _ in clamped}
    return {mv: w / total_exp for (mv, _), w in zip(clamped, exps)}


def make_diag_context(engine: str = "classical", tt_mb: int = 8):
    """Create an isolated (tt, SearchContext) pair for `classical` or `classical_old`."""
    if engine == "classical":
        tt = create_transposition_table(tt_mb)
        ctx = SearchContext(
            tt,
            np.zeros(MAX_PLY * 2, dtype=np.uint16),
            np.zeros((MAX_PLY, MAX_PLY), dtype=np.uint16),
            np.zeros((12, 64), dtype=np.int32),
            np.zeros((64, 64), dtype=np.int32),
            np.zeros((5, 12, 64, 12, 64), dtype=np.int16),
            np.zeros((12, 64, 6), dtype=np.int32),
            np.full((PAWN_HISTORY_SIZE, 12, 64), -1238, dtype=np.int16),
            np.zeros(CORRECTION_COLOR_SIZE, dtype=np.int16),
            np.zeros(CORRECTION_COLOR_SIZE, dtype=np.int16),
            np.zeros(CORRECTION_HISTORY_SIZE, dtype=np.int16),
            np.zeros(CORRECTION_HISTORY_SIZE, dtype=np.int16),
            np.zeros((12, 64, 12, 64), dtype=np.int16),
        )
        return tt, ctx

    if engine == "classical_old":
        from chess_engine.classical_old.engine_types import SearchContext as SearchContextOld
        from chess_engine.classical_old.transposition_table import create_transposition_table as create_tt_old

        tt = create_tt_old(tt_mb)
        ctx = SearchContextOld(
            tt,
            np.zeros(MAX_PLY * 2, dtype=np.uint16),
            np.zeros((MAX_PLY, MAX_PLY), dtype=np.uint16),
            np.zeros((12, 64), dtype=np.int32),
            np.zeros((64, 64), dtype=np.int32),
            np.zeros((5, 12, 64, 12, 64), dtype=np.int16),
            np.zeros((12, 64, 6), dtype=np.int32),
            np.full((PAWN_HISTORY_SIZE, 12, 64), -1238, dtype=np.int16),
            np.zeros(CORRECTION_COLOR_SIZE, dtype=np.int16),
            np.zeros(CORRECTION_COLOR_SIZE, dtype=np.int16),
            np.zeros(CORRECTION_HISTORY_SIZE, dtype=np.int16),
            np.zeros(CORRECTION_HISTORY_SIZE, dtype=np.int16),
            np.zeros((12, 64, 12, 64), dtype=np.int16),
        )
        return tt, ctx

    raise ValueError(f"Unsupported engine backend: {engine!r}")


def _get_engine_fns(engine: str):
    if engine == "classical":
        return (
            clear_transposition_table,
            reset_search_context,
            iterative_deepening_search,
            _search,
            quiescence_search,
            make_move,
            unmake_move,
            generate_legal_moves,
            _i32,
            _u16,
            _b_true,
            _b_false,
        )
    if engine == "classical_old":
        from chess_engine.classical_old.board_operations import make_move as mk_old, unmake_move as unmk_old
        from chess_engine.classical_old.core import generate_legal_moves as gen_old
        from chess_engine.classical_old.engine_types import reset_search_context as rsc_old
        from chess_engine.classical_old.search import (
            _b_false as bf_old,
            _b_true as bt_old,
            _i32 as i32_old,
            _search as search_old,
            _u16 as u16_old,
            iterative_deepening_search as ids_old,
            quiescence_search as qs_old,
        )
        from chess_engine.classical_old.transposition_table import clear_transposition_table as cltt_old

        return (
            cltt_old,
            rsc_old,
            ids_old,
            search_old,
            qs_old,
            mk_old,
            unmk_old,
            gen_old,
            i32_old,
            u16_old,
            bt_old,
            bf_old,
        )
    raise ValueError(f"Unsupported engine backend: {engine!r}")


def extract_engine_policy(
    piece_bbs,
    occupancy_bbs,
    game_state,
    depth: int,
    multipv: int = 5,
    temperature: float = 50.0,
    ctx=None,
    tt=None,
    engine: str = "classical",
    preserve_ctx: bool = False,
) -> CandidatePolicy:
    """
    Score root legal moves at exact `depth` using MultiPV emulation and build
    a normalized Softmax (or Hard-Argmax when `temperature <= 0`) policy.
    """
    if depth < 1:
        raise ValueError(f"depth must be >= 1, got {depth}")

    if ctx is None:
        tt, ctx = make_diag_context(engine=engine, tt_mb=8)
    elif tt is None:
        tt = ctx.transposition_table

    (
        clear_tt_fn,
        reset_ctx_fn,
        ids_fn,
        search_fn,
        qs_fn,
        mk_fn,
        unmk_fn,
        gen_fn,
        i32_fn,
        u16_fn,
        b_true_fn,
        b_false_fn,
    ) = _get_engine_fns(engine)

    pb = piece_bbs.copy()
    ob = occupancy_bbs.copy()
    gs = game_state.copy()

    if not preserve_ctx:
        clear_tt_fn(tt)
        reset_ctx_fn(ctx)

    legal_moves = [int(m) for m in gen_fn(pb, ob, gs)]
    if not legal_moves:
        return CandidatePolicy(depth=depth, temperature=temperature, ranked_moves=(), probabilities={})

    # Warm TT and move ordering up to depth - 1 before scoring each legal root move
    if depth >= 2:
        ids_fn(
            pb.copy(), ob.copy(), gs.copy(), depth - 1,
            {"optimum_time": 0, "maximum_time": 0},
            ctx, verbose=False, num_threads=1,
            game_history_list=[int(gs[4])],
        )

    ctx.ply_path_stack[0] = gs[4]
    ctx.game_history[0] = gs[4]
    ctx.game_history_count = np.int32(1)
    ctx.stop_flag[0] = False
    ctx.end_time = 0.0
    ctx.nodes_searched = np.uint64(0)

    scored: list[tuple[int, str, float]] = []
    root_side = int(gs[0])
    opp_occ_before = int(ob[1] if root_side == 0 else ob[0])

    for mv in legal_moves:
        to_sq = int(get_to_square(mv))
        sp_flag = int(get_special_move_flag(mv))
        is_cap = bool(((opp_occ_before >> to_sq) & 1) or (sp_flag == int(SPECIAL_MOVE_FLAG_EN_PASSANT)))
        unmake_info = mk_fn(pb, ob, gs, np.uint16(mv))
        moved_pt = int(unmake_info[0])
        if moved_pt != -1 and root_side == 1:
            moved_pt += 6
        ctx.move_stack[0] = np.uint16(mv)
        ctx.piece_stack[0] = np.int8(moved_pt)
        ctx.move_is_capture_stack[0] = is_cap
        ctx.move_count_stack[0] = np.int32(1)

        if depth == 1:
            child_sc, _ = qs_fn(
                pb, ob, gs, i32_fn(-INFINITY), i32_fn(INFINITY),
                i32_fn(1), ctx, i32_fn(0), b_true_fn(),
            )
            sc = -float(int(child_sc))
        else:
            res = search_fn(
                pb, ob, gs, i32_fn(depth - 1),
                i32_fn(-INFINITY), i32_fn(INFINITY),
                ctx, i32_fn(1), u16_fn(NO_MOVE), b_true_fn(), b_false_fn(),
            )
            sc = -float(int(res[0]))

        unmk_fn(pb, ob, gs, np.uint16(mv), unmake_info)
        scored.append((mv, move_to_uci(mv), sc))

    # Stable descending sort; tie-break by UCI for reproducibility
    scored.sort(key=lambda item: (-item[2], item[1]))
    top = scored[:multipv] if (multipv and multipv > 0) else scored
    probs = softmax_policy([(m, s) for m, _, s in top], temperature=temperature)
    return CandidatePolicy(
        depth=depth,
        temperature=temperature,
        ranked_moves=tuple(top),
        probabilities=probs,
    )


class StockfishOracle:
    """Reusable UCI MultiPV oracle wrapper around external Stockfish."""

    def __init__(self, sf_path: Optional[Path] = None, threads: int = 1, hash_mb: int = 32):
        self.sf_path = Path(sf_path or DEFAULT_STOCKFISH_PATH)
        if not self.sf_path.exists():
            raise FileNotFoundError(f"Stockfish binary not found: {self.sf_path}")
        self._engine = chess.engine.SimpleEngine.popen_uci(str(self.sf_path))
        self._engine.configure({"Threads": threads, "Hash": hash_mb})

    def close(self) -> None:
        if self._engine is not None:
            try:
                self._engine.quit()
            except chess.engine.EngineTerminatedError:
                pass
            self._engine = None

    def __enter__(self) -> "StockfishOracle":
        return self

    def __exit__(self, *_exc) -> None:
        self.close()

    def extract_policy(
        self,
        fen: str,
        depth: int = 10,
        multipv: int = 5,
        temperature: float = 50.0,
    ) -> CandidatePolicy:
        """Analyze `fen` with Stockfish MultiPV and map moves onto engine uint16 IDs."""
        board = chess.Board(fen)
        pb, ob, gs = parse_fen(fen)
        legal_by_uci = {move_to_uci(int(m)): int(m) for m in generate_legal_moves(pb, ob, gs)}

        k = min(max(1, multipv), len(legal_by_uci)) if legal_by_uci else 1
        infos = self._engine.analyse(board, chess.engine.Limit(depth=depth), multipv=k)
        if not isinstance(infos, list):
            infos = [infos]

        scored: list[tuple[int, str, float]] = []
        seen: set[int] = set()
        for info in infos:
            pv = info.get("pv")
            score_obj = info.get("score")
            if not pv or score_obj is None:
                continue
            uci = pv[0].uci()
            eng_mv = legal_by_uci.get(uci)
            if eng_mv is None or eng_mv in seen:
                continue
            seen.add(eng_mv)
            pov = score_obj.pov(board.turn)
            if pov.is_mate():
                m_in = pov.mate()
                cp = float(VALUE_KNOWN_WIN + (500 - abs(m_in or 1))) if (m_in is not None and m_in > 0) else -float(VALUE_KNOWN_WIN + (500 - abs(m_in or 1)))
            else:
                cp = float(pov.score(mate_score=VALUE_KNOWN_WIN))
            scored.append((eng_mv, uci, cp))

        scored.sort(key=lambda item: (-item[2], item[1]))
        probs = softmax_policy([(m, s) for m, _, s in scored], temperature=temperature)
        return CandidatePolicy(
            depth=depth,
            temperature=temperature,
            ranked_moves=tuple(scored),
            probabilities=probs,
        )
