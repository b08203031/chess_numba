"""Pure 0-ply static-evaluation match & HCE discrepancy audit (MyEngine HCE vs SF11 / Old / External HCE)."""
from __future__ import annotations

import argparse
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor, as_completed
import math
from pathlib import Path
import random
import re
import statistics
import subprocess
import sys
import threading
import time
from typing import Any, Optional

import chess
import chess.pgn
import numpy as np

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from chess_engine.classical.engine_types import create_default_search_context
from chess_engine.classical.evaluation import _evaluate_position_jit
from chess_engine.classical.fen_parser import parse_fen
from chess_engine.classical_old import constants as _OLD_CONSTANTS
from tools.match_core import calculate_elo_statistics, load_openings
from tune_eval_match import eval_weights as EW


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_EPD = ROOT / "data" / "openings.epd"
DEFAULT_SF11 = ROOT / "stockfish_11" / "src" / "stockfish11.exe"
DEFAULT_STASH_EVAL = ROOT / "external" / "stash" / "stash-37.0-eval.exe"
DEFAULT_ETHEREAL_EVAL = ROOT / "external" / "ethereal" / "Ethereal12.75-eval.exe"
DEFAULT_WEISS_EVAL = ROOT / "external" / "weiss" / "weiss-2.0-eval.exe"

EVAL_OPPONENTS: dict[str, dict[str, object]] = {
    "sf11": {"path": DEFAULT_SF11, "label": "SF11_HCE", "has_terms": True},
    "stash": {"path": DEFAULT_STASH_EVAL, "label": "Stash37_HCE", "has_terms": False},
    "ethereal": {"path": DEFAULT_ETHEREAL_EVAL, "label": "Ethereal12_HCE", "has_terms": False},
    "weiss": {"path": DEFAULT_WEISS_EVAL, "label": "Weiss2_HCE", "has_terms": False},
}

SF11_TERMS = (
    "Material",
    "Imbalance",
    "Pawns",
    "Knights",
    "Bishops",
    "Rooks",
    "Queens",
    "Mobility",
    "King safety",
    "Threats",
    "Passed",
    "Space",
    "Initiative",
)
_TERM_RE = re.compile(
    r"^\s*(Material|Imbalance|Pawns|Knights|Bishops|Rooks|Queens|Mobility|King safety|Threats|Passed|Space|Initiative|Total)\s*\|"
    r"\s*([^|]+)\|\s*([^|]+)\|\s*([+-]?\d+\.\d+|----)\s+([+-]?\d+\.\d+|----)"
)
_TOTAL_EVAL_RE = re.compile(r"Total evaluation:\s*([+-]?\d+\.\d+)\s*\(white side\)")
_INT_EVAL_RE = re.compile(r"^[+-]?\d+$")
_MATE_SCORE = 100_000

_SF11_KS_OVERRIDES: dict[int, int] = {
    EW.EW_KING_ATTACK_WEIGHT_B: 33,
    EW.EW_KING_ATTACK_WEIGHT_Q: 10,
    EW.EW_SAFE_CHECK_QUEEN: 494,
    EW.EW_SAFE_CHECK_ROOK: 684,
    EW.EW_SAFE_CHECK_BISHOP: 402,
    EW.EW_SAFE_CHECK_KNIGHT: 500,
    EW.EW_KING_DANGER_UNSAFE_CHECK: 94,
    EW.EW_KING_DANGER_BLOCKERS: 62,
    EW.EW_KING_DANGER_OFFSET: 23,
    EW.EW_FLANK_ATTACKS_MG: -4,
}

_SF11_THREATS_OVERRIDES: dict[int, int] = {
    EW.EW_THREAT_HANGING_MG: 33,
    EW.EW_THREAT_HANGING_EG: 17,
    EW.EW_THREAT_SAFE_PAWN_MG: 83,
    EW.EW_THREAT_SAFE_PAWN_EG: 45,
    EW.EW_THREAT_PAWN_PUSH_MG: 23,
    EW.EW_THREAT_PAWN_PUSH_EG: 19,
    EW.EW_THREAT_RESTRICTED_PIECE_MG: 3,
    EW.EW_THREAT_RESTRICTED_PIECE_EG: 3,
    EW.EW_THREAT_SLIDER_ON_QUEEN_MG: 28,
    EW.EW_THREAT_SLIDER_ON_QUEEN_EG: 9,
    EW.EW_THREAT_KNIGHT_ON_QUEEN_MG: 8,
    EW.EW_THREAT_KNIGHT_ON_QUEEN_EG: 6,
}

PRESETS: dict[str, dict[int, int]] = {
    "ctrl": {},
    "sf11_ks": dict(_SF11_KS_OVERRIDES),
    "sf11_threats": dict(_SF11_THREATS_OVERRIDES),
    "sf11_ks_threats": {**_SF11_KS_OVERRIDES, **_SF11_THREATS_OVERRIDES},
}


def _apply_eval_preset(ctx: object, preset_name: str) -> None:
    overrides = PRESETS[preset_name]
    for idx, val in overrides.items():
        ctx.eval_weights[idx] = np.int32(val)


class _ExternalEvalClient:
    """Long-lived external UCI subprocess used exclusively for static `eval` queries."""

    def __init__(self, engine_path: str, label: str = "External") -> None:
        self.label = label
        self.proc = subprocess.Popen(
            [engine_path],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            text=True,
            bufsize=1,
        )
        self._send("uci")
        while True:
            line = self.proc.stdout.readline()
            if not line:
                raise RuntimeError(f"{self.label} terminated during uci handshake")
            if line.strip() == "uciok":
                break
        self._send("isready")
        while True:
            line = self.proc.stdout.readline()
            if not line:
                raise RuntimeError(f"{self.label} terminated during isready")
            if line.strip() == "readyok":
                break

    def _send(self, cmd: str) -> None:
        assert self.proc.stdin is not None
        self.proc.stdin.write(cmd + "\n")
        self.proc.stdin.flush()

    def eval_fen(self, fen: str, turn: chess.Color, *, parse_terms: bool = False) -> tuple[int, dict[str, tuple[float, float]]]:
        """Return static eval in side-to-move centipawns (and optional SF11 table terms in White-POV cp)."""
        self._send(f"position fen {fen}")
        self._send("eval")
        terms: dict[str, tuple[float, float]] = {}
        white_cp: Optional[int] = None
        assert self.proc.stdout is not None
        while True:
            line = self.proc.stdout.readline()
            if not line:
                raise RuntimeError(f"{self.label} EOF on eval for FEN: {fen}")
            if parse_terms:
                m_term = _TERM_RE.match(line)
                if m_term:
                    name = m_term.group(1)
                    mg = 0.0 if m_term.group(4) == "----" else float(m_term.group(4)) * 100.0
                    eg = 0.0 if m_term.group(5) == "----" else float(m_term.group(5)) * 100.0
                    terms[name] = (mg, eg)
            if "Total evaluation:" in line:
                m_tot = _TOTAL_EVAL_RE.search(line)
                if m_tot:
                    white_cp = int(round(float(m_tot.group(1)) * 100.0))
                else:
                    # Fallback if ever invoked in check (`none (in check)`): cannot evaluate statically.
                    white_cp = 0
                break
            stripped = line.strip()
            if _INT_EVAL_RE.match(stripped):
                white_cp = int(stripped)
                break
        assert white_cp is not None
        stm_cp = white_cp if turn == chess.WHITE else -white_cp
        return stm_cp, terms

    def close(self) -> None:
        try:
            self._send("quit")
            self.proc.wait(timeout=3.0)
        except Exception:
            self.proc.kill()
        finally:
            if self.proc.stdin is not None:
                self.proc.stdin.close()
            if self.proc.stdout is not None:
                self.proc.stdout.close()


_SF11EvalClient = _ExternalEvalClient


def _eval_board(board: chess.Board, ctx: object, eval_jit: Any = _evaluate_position_jit) -> int:
    """Return full HCE static eval in side-to-move centipawns using the supplied JIT evaluator."""
    pb, ob, gs = parse_fen(board.fen())
    return int(eval_jit(pb, ob, gs, False, ctx)[0])


def _hce_sources_match_old() -> bool:
    """Return True when HCE evaluation code in classical/ and classical_old/ is logically identical."""
    new_dir = ROOT / "chess_engine" / "classical"
    old_dir = ROOT / "chess_engine" / "classical_old"
    for fname in ("evaluation.py", "pawns.py", "material.py", "endgame.py"):
        new_src = (new_dir / fname).read_text(encoding="utf-8").replace("\r\n", "\n")
        old_src = (
            (old_dir / fname)
            .read_text(encoding="utf-8")
            .replace("\r\n", "\n")
            .replace("chess_engine.classical_old", "chess_engine.classical")
        )
        if new_src != old_src:
            return False
    return True


def _create_old_eval_ctx(force_module: bool = False) -> tuple[object, Any, str]:
    """Create Old_HCE SearchContext and JIT evaluator, reusing classical JIT when HCE code matches."""
    if not force_module and _hce_sources_match_old():
        ctx_old = create_default_search_context(tt_mb=1)
        ctx_old.eval_weights[:] = EW.default_eval_weights(_OLD_CONSTANTS)
        return ctx_old, _evaluate_position_jit, "weights-fastpath"

    from chess_engine.classical_old.engine_types import create_default_search_context as old_create_ctx
    from chess_engine.classical_old.evaluation import _evaluate_position_jit as old_eval_jit

    ctx_old = old_create_ctx(tt_mb=1)
    ctx_old.eval_weights[:] = EW.default_eval_weights(_OLD_CONSTANTS)
    return ctx_old, old_eval_jit, "classical_old-module"


def _make_board_eval_fn(ctx: object, eval_jit: Any = _evaluate_position_jit) -> Callable[[chess.Board], int]:
    """Build a side-to-move centipawn evaluator callback bound to (ctx, eval_jit)."""
    def _eval_fn(board: chess.Board) -> int:
        return _eval_board(board, ctx, eval_jit)

    return _eval_fn


def _make_sf11_eval_fn(sf_client: _ExternalEvalClient) -> Callable[[chess.Board], int]:
    """Build a side-to-move centipawn evaluator callback backed by an external static-eval process."""
    def _eval_fn(board: chess.Board) -> int:
        stm_cp, _ = sf_client.eval_fen(board.fen(), board.turn)
        return stm_cp

    return _eval_fn


def _choose_eval_only_move(
    board: chess.Board,
    eval_fn: Callable[[chess.Board], int],
    sample_out: Optional[list[str]] = None,
) -> tuple[chess.Move, int]:
    """Select the legal move maximizing 0-ply static evaluation (1-evasion fallback only if check)."""
    best_move: Optional[chess.Move] = None
    best_score = -10_000_000

    for move in board.legal_moves:
        board.push(move)
        if board.is_checkmate():
            board.pop()
            return move, _MATE_SCORE
        if (
            board.is_stalemate()
            or board.is_insufficient_material()
            or board.can_claim_fifty_moves()
            or board.is_repetition(3)
        ):
            score = 0
        elif board.is_check():
            # SF11 `eval` prints `none (in check)`, so resolve checks symmetrically with 1-evasion min.
            worst_reply = 10_000_000
            for reply in board.legal_moves:
                board.push(reply)
                if board.is_checkmate():
                    ev_score = -_MATE_SCORE
                elif (
                    board.is_stalemate()
                    or board.is_insufficient_material()
                    or board.can_claim_fifty_moves()
                    or board.is_repetition(3)
                    or board.is_check()
                ):
                    ev_score = 0
                else:
                    ev_score = eval_fn(board)
                board.pop()
                if ev_score < worst_reply:
                    worst_reply = ev_score
            score = 0 if worst_reply == 10_000_000 else worst_reply
        else:
            if sample_out is not None and len(sample_out) < 4:
                sample_out.append(board.fen())
            score = -eval_fn(board)
        board.pop()
        if score > best_score:
            best_score = score
            best_move = move

    assert best_move is not None
    return best_move, best_score


_WORKER_TLS = threading.local()


def _get_worker_state(
    opponent: str,
    sf_path: str,
    preset: str,
    old_module: bool,
    lock: threading.Lock,
    pool: list[_ExternalEvalClient],
) -> tuple[Callable[[chess.Board], int], Callable[[chess.Board], int]]:
    if not hasattr(_WORKER_TLS, "ctx_new") or _WORKER_TLS.preset != preset:
        ctx_new = create_default_search_context(tt_mb=1)
        _apply_eval_preset(ctx_new, preset)
        _WORKER_TLS.ctx_new = ctx_new
        _WORKER_TLS.new_eval_fn = _make_board_eval_fn(ctx_new, _evaluate_position_jit)
        _WORKER_TLS.preset = preset

    if opponent == "old":
        if not hasattr(_WORKER_TLS, "ctx_old") or _WORKER_TLS.old_module != old_module:
            ctx_old, old_eval_jit, _ = _create_old_eval_ctx(force_module=old_module)
            _WORKER_TLS.ctx_old = ctx_old
            _WORKER_TLS.old_eval_jit = old_eval_jit
            _WORKER_TLS.old_module = old_module
            _WORKER_TLS.opp_eval_fn = _make_board_eval_fn(ctx_old, old_eval_jit)
    else:
        if not hasattr(_WORKER_TLS, "sf") or _WORKER_TLS.sf_path != sf_path:
            label = str(EVAL_OPPONENTS.get(opponent, {}).get("label", opponent))
            client = _ExternalEvalClient(sf_path, label=label)
            _WORKER_TLS.sf = client
            _WORKER_TLS.sf_path = sf_path
            _WORKER_TLS.opp_eval_fn = _make_sf11_eval_fn(client)
            with lock:
                pool.append(client)

    return _WORKER_TLS.new_eval_fn, _WORKER_TLS.opp_eval_fn


def _play_single_game(
    game_idx: int,
    fen: Optional[str],
    my_is_white: bool,
    opponent: str,
    sf_path: str,
    preset: str,
    old_module: bool,
    adjudicate_cp: int,
    adjudicate_plies: int,
    max_plies: int,
    lock: threading.Lock,
    pool: list[_ExternalEvalClient],
) -> tuple[int, str, chess.pgn.Game, list[str], str]:
    new_eval_fn, opp_eval_fn = _get_worker_state(opponent, sf_path, preset, old_module, lock, pool)
    if opponent == "old":
        new_label = "New_HCE" if preset == "ctrl" else f"New_HCE[{preset}]"
        opp_label = "Old_HCE"
    else:
        new_label = "MyEngine_HCE"
        opp_label = str(EVAL_OPPONENTS.get(opponent, {}).get("label", opponent))

    board = chess.Board(fen) if fen else chess.Board()
    game = chess.pgn.Game()
    game.headers["Event"] = "Pure Static-Eval Match (0-ply)"
    game.headers["Site"] = "Local"
    game.headers["Round"] = str(game_idx + 1)
    game.headers["White"] = new_label if my_is_white else opp_label
    game.headers["Black"] = opp_label if my_is_white else new_label
    if fen:
        game.headers["FEN"] = fen
        game.headers["SetUp"] = "1"

    node = game
    win_streak_white = 0
    win_streak_black = 0
    draw_streak = 0
    sampled_fens: list[str] = []
    termination = "normal"

    for ply in range(max_plies):
        if board.is_game_over(claim_draw=True):
            break
        my_turn = (board.turn == chess.WHITE) == my_is_white
        eval_fn = new_eval_fn if my_turn else opp_eval_fn
        want_sample = sampled_fens if (ply % 10 == 4 and len(sampled_fens) < 4) else None
        move, score_mover = _choose_eval_only_move(board, eval_fn, want_sample)
        score_white = score_mover if board.turn == chess.WHITE else -score_mover
        board.push(move)
        node = node.add_variation(move)
        node.comment = f"d=0, eval={score_mover / 100.0:+.2f}, n=1"

        if board.is_game_over(claim_draw=True):
            break
        if abs(score_white) < _MATE_SCORE // 2:
            if score_white >= adjudicate_cp:
                win_streak_white += 1
                win_streak_black = 0
            elif score_white <= -adjudicate_cp:
                win_streak_black += 1
                win_streak_white = 0
            else:
                win_streak_white = win_streak_black = 0
            if ply >= 100 and abs(score_white) <= 15:
                draw_streak += 1
            else:
                draw_streak = 0
            if win_streak_white >= adjudicate_plies:
                result = "1-0"
                termination = f"adjudicated +{adjudicate_cp}cp"
                break
            if win_streak_black >= adjudicate_plies:
                result = "0-1"
                termination = f"adjudicated -{adjudicate_cp}cp"
                break
            if draw_streak >= 16:
                result = "1/2-1/2"
                termination = "adjudicated draw"
                break
    else:
        result = "1/2-1/2"
        termination = "max plies"

    if termination == "normal":
        out = board.outcome(claim_draw=True)
        result = out.result() if out is not None else "1/2-1/2"

    game.headers["Result"] = result
    if termination != "normal":
        game.headers["Termination"] = termination
    return game_idx, result, game, sampled_fens, termination


def _audit_hce_components(
    fens: list[str],
    sf_path: str,
    preset: str = "ctrl",
    *,
    opp_label: str = "SF11",
    parse_terms: bool = True,
) -> None:
    if not fens:
        print("\n[Audit] No non-check sample FENs collected.")
        return
    ctx = create_default_search_context(tt_mb=1)
    _apply_eval_preset(ctx, preset)
    sf = _ExternalEvalClient(sf_path, label=opp_label)
    my_vals: list[float] = []
    sf_vals: list[float] = []
    diffs: list[float] = []
    abs_diffs: list[float] = []
    term_rows: dict[str, list[float]] = {t: [] for t in SF11_TERMS}
    try:
        for fen in fens:
            b = chess.Board(fen)
            if b.is_check():
                continue
            my_cp = float(_eval_board(b, ctx))
            sf_cp_stm, terms = sf.eval_fen(fen, b.turn, parse_terms=parse_terms)
            sign = 1.0 if b.turn == chess.WHITE else -1.0
            my_vals.append(my_cp)
            sf_vals.append(float(sf_cp_stm))
            diffs.append(my_cp - float(sf_cp_stm))
            abs_diffs.append(abs(my_cp - float(sf_cp_stm)))
            if parse_terms:
                for t in SF11_TERMS:
                    mg, eg = terms.get(t, (0.0, 0.0))
                    # Approximate blended SF11 term impact in mover POV.
                    term_rows[t].append(0.5 * (mg + eg) * sign)
    finally:
        sf.close()

    n = len(diffs)
    if n < 5:
        print(f"\n[Audit] Too few valid samples ({n}).")
        return
    std_my = statistics.stdev(my_vals)
    std_sf = statistics.stdev(sf_vals)
    corr = float(np.corrcoef(my_vals, sf_vals)[0, 1]) if std_my > 1e-9 and std_sf > 1e-9 else 0.0
    slope, intercept = np.polyfit(sf_vals, my_vals, 1) if std_sf > 1e-9 else (1.0, 0.0)
    high_idx = [i for i, ad in enumerate(abs_diffs) if ad >= 100.0]

    print(f"\n=== HCE Static-Eval Audit vs {opp_label} (n={n} non-check positions, |diff|>=100cp: {len(high_idx)}) ===")
    print(
        f"  Mean diff (My - {opp_label}): {statistics.mean(diffs):+.1f} cp | "
        f"MAE: {statistics.mean(abs_diffs):.1f} cp | Median |diff|: {statistics.median(abs_diffs):.1f} cp"
    )
    ratio_str = f"{std_my / std_sf:.3f}" if std_sf > 1e-9 else "inf"
    print(
        f"  Std(My)={std_my:.1f} vs Std({opp_label})={std_sf:.1f} (ratio={ratio_str}) | "
        f"r={corr:.4f} | Fit: My ≈ {slope:.3f} * {opp_label} + ({intercept:+.1f})"
    )
    if parse_terms and any(any(v != 0.0 for v in term_rows[t]) for t in SF11_TERMS):
        print("  SF11 Term    | Mean|term| All | Mean|term| HighDiff | Corr(term, My-SF11)")
        print("  -------------+----------------+---------------------+---------------------")
        diff_arr = np.array(diffs, dtype=np.float64)
        for t in SF11_TERMS:
            arr = np.array(term_rows[t], dtype=np.float64)
            mean_all = float(np.mean(np.abs(arr)))
            mean_hi = float(np.mean(np.abs(arr[high_idx]))) if high_idx else 0.0
            t_std = float(np.std(arr))
            t_corr = float(np.corrcoef(arr, diff_arr)[0, 1]) if t_std > 1e-9 else 0.0
            print(f"  {t:12s} | {mean_all:11.1f} cp | {mean_hi:16.1f} cp | {t_corr:+.3f}")


def _audit_new_vs_old_eval(fens: list[str], preset: str = "ctrl", old_module: bool = False) -> None:
    """Print static-eval divergence and 0-ply best-move disagreement between New_HCE and Old_HCE."""
    if not fens:
        print("\n[Audit] No non-check sample FENs collected.")
        return

    ctx_new = create_default_search_context(tt_mb=1)
    _apply_eval_preset(ctx_new, preset)
    ctx_old, old_eval_jit, mode = _create_old_eval_ctx(force_module=old_module)
    new_eval_fn = _make_board_eval_fn(ctx_new, _evaluate_position_jit)
    old_eval_fn = _make_board_eval_fn(ctx_old, old_eval_jit)

    new_vals: list[float] = []
    old_vals: list[float] = []
    diffs: list[float] = []
    abs_diffs: list[float] = []
    valid_boards: list[chess.Board] = []

    for fen in fens:
        b = chess.Board(fen)
        if b.is_check() or b.is_game_over(claim_draw=True):
            continue
        new_cp = float(new_eval_fn(b))
        old_cp = float(old_eval_fn(b))
        new_vals.append(new_cp)
        old_vals.append(old_cp)
        diff = new_cp - old_cp
        diffs.append(diff)
        abs_diffs.append(abs(diff))
        valid_boards.append(b)

    n = len(diffs)
    if n < 5:
        print(f"\n[Audit] Too few valid samples ({n}).")
        return

    move_sample = valid_boards[: min(len(valid_boards), 200)]
    move_disagree = 0
    for b in move_sample:
        new_move, _ = _choose_eval_only_move(b, new_eval_fn)
        old_move, _ = _choose_eval_only_move(b, old_eval_fn)
        if new_move != old_move:
            move_disagree += 1

    changed = sum(1 for ad in abs_diffs if ad > 0.0)
    ge_25 = sum(1 for ad in abs_diffs if ad >= 25.0)
    ge_50 = sum(1 for ad in abs_diffs if ad >= 50.0)
    ge_100 = sum(1 for ad in abs_diffs if ad >= 100.0)
    std_new = statistics.stdev(new_vals)
    std_old = statistics.stdev(old_vals)
    corr = float(np.corrcoef(new_vals, old_vals)[0, 1]) if std_new > 1e-9 and std_old > 1e-9 else 1.0
    slope, intercept = np.polyfit(old_vals, new_vals, 1) if std_old > 1e-9 else (1.0, 0.0)

    print(
        f"\n=== New_HCE vs Old_HCE Static-Eval Divergence Audit "
        f"(mode={mode}, n={n} non-check positions) ==="
    )
    print(
        f"  changed: {changed}/{n} ({changed / n * 100:.1f}%) | "
        f"|diff|>=25cp: {ge_25}/{n} ({ge_25 / n * 100:.1f}%) | "
        f">=50cp: {ge_50}/{n} ({ge_50 / n * 100:.1f}%) | "
        f">=100cp: {ge_100}/{n} ({ge_100 / n * 100:.1f}%)"
    )
    print(
        f"  Mean diff (New - Old): {statistics.mean(diffs):+.2f} cp | "
        f"MAE: {statistics.mean(abs_diffs):.2f} cp | "
        f"Median |diff|: {statistics.median(abs_diffs):.1f} cp | "
        f"Max |diff|: {max(abs_diffs):.0f} cp"
    )
    print(
        f"  Std(New)={std_new:.1f} vs Std(Old)={std_old:.1f} (ratio={std_new / std_old:.3f}) | "
        f"r={corr:.5f} | Fit: New ≈ {slope:.4f} * Old + ({intercept:+.2f})"
    )
    print(
        f"  0-ply best-move disagreement: {move_disagree}/{len(move_sample)} "
        f"({move_disagree / len(move_sample) * 100:.1f}%)"
    )


def _game_score_for_new(res: str, my_white: bool) -> float:
    """Convert PGN result string into score (1.0 / 0.5 / 0.0) for the New/MyEngine side."""
    if res == "1-0":
        return 1.0 if my_white else 0.0
    if res == "0-1":
        return 0.0 if my_white else 1.0
    return 0.5


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="0-ply static-eval match: MyEngine HCE vs SF11, Old HCE, Stash 37.0, Ethereal 12.75, or Weiss 2.0."
    )
    parser.add_argument(
        "--opponent",
        type=str,
        default="sf11",
        choices=("sf11", "old", "stash", "ethereal", "weiss"),
    )
    parser.add_argument("--games", type=int, default=200)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--epd", type=str, default=str(DEFAULT_EPD))
    parser.add_argument("--sf-path", "--opponent-path", dest="sf_path", type=str, default=None)
    parser.add_argument("--pgn-out", type=str, default=None)
    parser.add_argument("--adjudicate-cp", type=int, default=800)
    parser.add_argument("--adjudicate-plies", type=int, default=8)
    parser.add_argument("--max-plies", type=int, default=200)
    parser.add_argument("--component-sample", type=int, default=120)
    parser.add_argument("--progress-every", type=int, default=20, help="Print live standings every N games (0=off).")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--preset", type=str, default="ctrl", choices=sorted(PRESETS.keys()))
    parser.add_argument(
        "--old-module",
        action="store_true",
        help="Force loading chess_engine.classical_old.evaluation._evaluate_position_jit instead of weights fastpath.",
    )
    args = parser.parse_args(argv)

    if args.games < 2 or args.games % 2 != 0:
        raise ValueError("--games must be an even integer >= 2")

    if args.opponent != "old":
        if args.sf_path is None:
            args.sf_path = str(EVAL_OPPONENTS[args.opponent]["path"])
        if not Path(args.sf_path).exists():
            raise FileNotFoundError(f"Static-eval opponent executable not found: {args.sf_path}")
    elif args.sf_path is None:
        args.sf_path = str(DEFAULT_SF11)

    default_pgn = "eval_only_new_vs_old.pgn" if args.opponent == "old" else f"eval_only_vs_{args.opponent}.pgn"
    pgn_path = Path(args.pgn_out) if args.pgn_out else ROOT / "tournament_analysis" / default_pgn

    epd_path = args.epd if Path(args.epd).exists() else None
    openings = load_openings(epd_path=epd_path, enabled=True) if epd_path else [None]
    rng = random.Random(args.seed)
    n_pairs = args.games // 2
    if len(openings) >= n_pairs:
        chosen = rng.sample(openings, n_pairs)
    else:
        chosen = [openings[i % len(openings)] for i in range(n_pairs)]

    # Warm up Numba _evaluate_position_jit once before spawning worker threads.
    warmup_ctx = create_default_search_context(tt_mb=1)
    _apply_eval_preset(warmup_ctx, args.preset)
    _eval_board(chess.Board(), warmup_ctx, _evaluate_position_jit)
    if args.opponent == "old":
        old_warmup_ctx, old_eval_jit, old_mode = _create_old_eval_ctx(force_module=args.old_module)
        _eval_board(chess.Board(), old_warmup_ctx, old_eval_jit)
        diff_slots = int(np.sum(warmup_ctx.eval_weights != old_warmup_ctx.eval_weights))
        print(
            f"[Setup] opponent=old | backend={old_mode} | "
            f"differing eval_weights slots={diff_slots}/{len(warmup_ctx.eval_weights)}",
            flush=True,
        )

    tasks: list[tuple[int, Optional[str], bool]] = []
    for pair_idx, fen in enumerate(chosen):
        tasks.append((pair_idx * 2, fen, True))
        tasks.append((pair_idx * 2 + 1, fen, False))

    started = time.perf_counter()
    lock = threading.Lock()
    pool: list[_ExternalEvalClient] = []
    outcomes: dict[int, tuple[str, chess.pgn.Game, list[str], str]] = {}
    done = live_w = live_d = live_l = 0
    live_penta = [0, 0, 0, 0, 0]

    try:
        with ThreadPoolExecutor(max_workers=args.workers) as ex:
            futs = [
                ex.submit(
                    _play_single_game,
                    gidx,
                    fen,
                    my_white,
                    args.opponent,
                    args.sf_path,
                    args.preset,
                    args.old_module,
                    args.adjudicate_cp,
                    args.adjudicate_plies,
                    args.max_plies,
                    lock,
                    pool,
                )
                for gidx, fen, my_white in tasks
            ]
            for fut in as_completed(futs):
                gidx, res, game, samples, term = fut.result()
                outcomes[gidx] = (res, game, samples, term)
                done += 1
                sc = _game_score_for_new(res, (gidx % 2) == 0)
                if sc == 1.0:
                    live_w += 1
                elif sc == 0.0:
                    live_l += 1
                else:
                    live_d += 1
                mate_gidx = gidx ^ 1
                if mate_gidx in outcomes:
                    mate_sc = _game_score_for_new(outcomes[mate_gidx][0], (mate_gidx % 2) == 0)
                    live_penta[int(round((sc + mate_sc) * 2))] += 1
                if args.progress_every > 0 and (done % args.progress_every == 0 or done == args.games):
                    pct = (live_w + 0.5 * live_d) / done * 100.0
                    elo_now, elo_err_now = calculate_elo_statistics(live_w, live_d, live_l)
                    elo_str = (
                        "inf"
                        if math.isinf(elo_now)
                        else f"{elo_now:+.1f}±{elo_err_now:.1f}"
                    )
                    print(
                        f"[Progress {done}/{args.games} ({done / args.games * 100:.1f}%)] "
                        f"{live_w}W-{live_d}D-{live_l}L ({pct:.2f}%) | "
                        f"Elo: {elo_str} | Penta: {live_penta} | "
                        f"{time.perf_counter() - started:.1f}s",
                        flush=True,
                    )
    finally:
        for client in pool:
            client.close()

    elapsed = time.perf_counter() - started
    wins = draws = losses = 0
    penta = [0, 0, 0, 0, 0]
    total_plies = 0
    term_counts: dict[str, int] = {}
    all_samples: list[str] = []

    pgn_path.parent.mkdir(parents=True, exist_ok=True)
    with open(pgn_path, "w", encoding="utf-8", newline="\n") as out_f:
        for pair_idx in range(n_pairs):
            pair_pts = 0.0
            for offset in (0, 1):
                gidx = pair_idx * 2 + offset
                res, game, samples, term = outcomes[gidx]
                sc = _game_score_for_new(res, offset == 0)
                if sc == 1.0:
                    wins += 1
                elif sc == 0.0:
                    losses += 1
                else:
                    draws += 1
                pair_pts += sc
                total_plies += sum(1 for _ in game.mainline_moves())
                term_counts[term] = term_counts.get(term, 0) + 1
                all_samples.extend(samples)
                exporter = chess.pgn.StringExporter(headers=True, variations=True, comments=True)
                out_f.write(game.accept(exporter) + "\n\n")
            penta[int(round(pair_pts * 2))] += 1

    score_pct = (wins + 0.5 * draws) / args.games * 100.0
    elo, elo_err = calculate_elo_statistics(wins, draws, losses)
    if args.opponent == "old":
        new_label = "New_HCE" if args.preset == "ctrl" else f"New_HCE[{args.preset}]"
        print(f"=== Pure Static-Eval (0-ply) Match: {new_label} vs Old_HCE ({args.games} games, {elapsed:.2f}s) ===")
        print(f"{new_label}: {wins}W - {draws}D - {losses}L ({score_pct:.2f}%)")
    else:
        opp_label = str(EVAL_OPPONENTS.get(args.opponent, {}).get("label", args.opponent))
        print(f"=== Pure Static-Eval (0-ply) Match: MyEngine_HCE[{args.preset}] vs {opp_label} ({args.games} games, {elapsed:.2f}s) ===")
        print(f"MyEngine_HCE: {wins}W - {draws}D - {losses}L ({score_pct:.2f}%)")
    if math.isinf(elo):
        print("Elo: beyond finite estimate (perfect/zero score)")
    else:
        print(f"Elo difference: {elo:+.1f} ± {elo_err:.1f} (95% CI)")
    print(f"Pentanomial [LL, LD, DD/WL, WD, WW]: {penta}")
    print(f"Avg game length: {total_plies / args.games:.1f} plies | Terminations: {term_counts}")
    print(f"PGN saved: {pgn_path}")

    rng.shuffle(all_samples)
    if args.opponent == "old":
        _audit_new_vs_old_eval(all_samples[: args.component_sample], args.preset, args.old_module)
    else:
        opp_meta = EVAL_OPPONENTS.get(args.opponent, {})
        _audit_hce_components(
            all_samples[: args.component_sample],
            args.sf_path,
            args.preset,
            opp_label=str(opp_meta.get("label", args.opponent)),
            parse_terms=bool(opp_meta.get("has_terms", False)),
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
