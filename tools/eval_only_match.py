"""Pure 0-ply static-evaluation match & HCE discrepancy audit (MyEngine HCE vs Stockfish 11 HCE)."""
from __future__ import annotations

import argparse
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
from typing import Optional

import chess
import chess.pgn
import numpy as np

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from chess_engine.classical.engine_types import create_default_search_context
from chess_engine.classical.evaluation import _evaluate_position_jit
from chess_engine.classical.fen_parser import parse_fen
from tools.match_core import calculate_elo_statistics, load_openings
from tune_eval_match import eval_weights as EW


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_EPD = ROOT / "data" / "openings.epd"
DEFAULT_SF11 = ROOT / "stockfish_11" / "src" / "stockfish11.exe"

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


class _SF11EvalClient:
    """Long-lived Stockfish 11 subprocess used exclusively for static `eval` queries."""

    def __init__(self, sf_path: str) -> None:
        self.proc = subprocess.Popen(
            [sf_path],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            text=True,
            bufsize=1,
        )
        self._send("uci")
        while True:
            line = self.proc.stdout.readline()
            if not line:
                raise RuntimeError("Stockfish 11 terminated during uci handshake")
            if line.strip() == "uciok":
                break
        self._send("isready")
        while True:
            line = self.proc.stdout.readline()
            if not line:
                raise RuntimeError("Stockfish 11 terminated during isready")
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
                raise RuntimeError(f"Stockfish 11 EOF on eval for FEN: {fen}")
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
        assert white_cp is not None
        stm_cp = white_cp if turn == chess.WHITE else -white_cp
        return stm_cp, terms

    def close(self) -> None:
        try:
            self._send("quit")
            self.proc.wait(timeout=3.0)
        except Exception:
            self.proc.kill()


def _my_eval_board(board: chess.Board, ctx: object) -> int:
    """Return MyEngine classical full HCE static eval in side-to-move centipawns."""
    pb, ob, gs = parse_fen(board.fen())
    return int(_evaluate_position_jit(pb, ob, gs, False, ctx)[0])


def _choose_eval_only_move(
    board: chess.Board,
    evaluator_kind: str,
    ctx: object,
    sf_client: _SF11EvalClient,
    sample_out: Optional[list[str]] = None,
) -> tuple[chess.Move, int]:
    """Select the legal move maximizing 0-ply static evaluation (1-evasion fallback only if check)."""
    best_move: Optional[chess.Move] = None
    best_score = -10_000_000
    mover = board.turn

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
                    if evaluator_kind == "my":
                        ev_score = _my_eval_board(board, ctx)
                    else:
                        ev_score, _ = sf_client.eval_fen(board.fen(), mover)
                board.pop()
                if ev_score < worst_reply:
                    worst_reply = ev_score
            score = 0 if worst_reply == 10_000_000 else worst_reply
        else:
            child_fen = board.fen()
            if sample_out is not None and len(sample_out) < 4:
                sample_out.append(child_fen)
            if evaluator_kind == "my":
                score = -_my_eval_board(board, ctx)
            else:
                stm_cp, _ = sf_client.eval_fen(child_fen, board.turn)
                score = -stm_cp
        board.pop()
        if score > best_score:
            best_score = score
            best_move = move

    assert best_move is not None
    return best_move, best_score


_WORKER_TLS = threading.local()


def _get_worker_state(sf_path: str, preset: str, lock: threading.Lock, pool: list[_SF11EvalClient]):
    if not hasattr(_WORKER_TLS, "sf"):
        client = _SF11EvalClient(sf_path)
        ctx = create_default_search_context(tt_mb=1)
        _apply_eval_preset(ctx, preset)
        _WORKER_TLS.sf = client
        _WORKER_TLS.ctx = ctx
        with lock:
            pool.append(client)
    return _WORKER_TLS.ctx, _WORKER_TLS.sf


def _play_single_game(
    game_idx: int,
    fen: Optional[str],
    my_is_white: bool,
    sf_path: str,
    preset: str,
    adjudicate_cp: int,
    adjudicate_plies: int,
    max_plies: int,
    lock: threading.Lock,
    pool: list[_SF11EvalClient],
) -> tuple[int, str, chess.pgn.Game, list[str], str]:
    ctx, sf_client = _get_worker_state(sf_path, preset, lock, pool)
    board = chess.Board(fen) if fen else chess.Board()
    game = chess.pgn.Game()
    game.headers["Event"] = "Pure Static-Eval Match (0-ply)"
    game.headers["Site"] = "Local"
    game.headers["Round"] = str(game_idx + 1)
    game.headers["White"] = "MyEngine_HCE" if my_is_white else "SF11_HCE"
    game.headers["Black"] = "SF11_HCE" if my_is_white else "MyEngine_HCE"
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
        kind = "my" if my_turn else "sf11"
        want_sample = sampled_fens if (ply % 10 == 4 and len(sampled_fens) < 4) else None
        move, score_mover = _choose_eval_only_move(board, kind, ctx, sf_client, want_sample)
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


def _audit_hce_components(fens: list[str], sf_path: str, preset: str = "ctrl") -> None:
    if not fens:
        print("\n[Audit] No non-check sample FENs collected.")
        return
    ctx = create_default_search_context(tt_mb=1)
    _apply_eval_preset(ctx, preset)
    sf = _SF11EvalClient(sf_path)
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
            my_cp = float(_my_eval_board(b, ctx))
            sf_cp_stm, terms = sf.eval_fen(fen, b.turn, parse_terms=True)
            sign = 1.0 if b.turn == chess.WHITE else -1.0
            my_vals.append(my_cp)
            sf_vals.append(float(sf_cp_stm))
            diffs.append(my_cp - float(sf_cp_stm))
            abs_diffs.append(abs(my_cp - float(sf_cp_stm)))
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
    corr = float(np.corrcoef(my_vals, sf_vals)[0, 1])
    slope, intercept = np.polyfit(sf_vals, my_vals, 1)
    std_my = statistics.stdev(my_vals)
    std_sf = statistics.stdev(sf_vals)
    high_idx = [i for i, ad in enumerate(abs_diffs) if ad >= 100.0]

    print(f"\n=== HCE Component Discrepancy Audit (n={n} non-check positions, |diff|>=100cp: {len(high_idx)}) ===")
    print(f"  Mean diff (My - SF11): {statistics.mean(diffs):+.1f} cp | MAE: {statistics.mean(abs_diffs):.1f} cp | Median |diff|: {statistics.median(abs_diffs):.1f} cp")
    print(f"  Std(My)={std_my:.1f} vs Std(SF11)={std_sf:.1f} (ratio={std_my / std_sf:.3f}) | r={corr:.4f} | Fit: My ≈ {slope:.3f} * SF11 + ({intercept:+.1f})")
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


def main() -> int:
    parser = argparse.ArgumentParser(description="0-ply static-eval match: MyEngine HCE vs Stockfish 11 HCE.")
    parser.add_argument("--games", type=int, default=200)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--epd", type=str, default=str(DEFAULT_EPD))
    parser.add_argument("--sf-path", type=str, default=str(DEFAULT_SF11))
    parser.add_argument("--pgn-out", type=str, default=str(ROOT / "tournament_analysis" / "eval_only_vs_sf11.pgn"))
    parser.add_argument("--adjudicate-cp", type=int, default=800)
    parser.add_argument("--adjudicate-plies", type=int, default=8)
    parser.add_argument("--max-plies", type=int, default=200)
    parser.add_argument("--component-sample", type=int, default=120)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--preset", type=str, default="ctrl", choices=sorted(PRESETS.keys()))
    args = parser.parse_args()

    if args.games < 2 or args.games % 2 != 0:
        raise ValueError("--games must be an even integer >= 2")

    epd_path = args.epd if Path(args.epd).exists() else None
    openings = load_openings(epd_path=epd_path, enabled=True) if epd_path else [None]
    rng = random.Random(args.seed)
    n_pairs = args.games // 2
    if len(openings) >= n_pairs:
        chosen = rng.sample(openings, n_pairs)
    else:
        chosen = [openings[i % len(openings)] for i in range(n_pairs)]

    # Warm up Numba evaluate_position once before spawning worker threads.
    warmup_ctx = create_default_search_context(tt_mb=1)
    _apply_eval_preset(warmup_ctx, args.preset)
    _my_eval_board(chess.Board(), warmup_ctx)

    tasks: list[tuple[int, Optional[str], bool]] = []
    for pair_idx, fen in enumerate(chosen):
        tasks.append((pair_idx * 2, fen, True))
        tasks.append((pair_idx * 2 + 1, fen, False))

    started = time.perf_counter()
    lock = threading.Lock()
    pool: list[_SF11EvalClient] = []
    outcomes: dict[int, tuple[str, chess.pgn.Game, list[str], str]] = {}

    try:
        with ThreadPoolExecutor(max_workers=args.workers) as ex:
            futs = [
                ex.submit(
                    _play_single_game,
                    gidx,
                    fen,
                    my_white,
                    args.sf_path,
                    args.preset,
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
    finally:
        for client in pool:
            client.close()

    elapsed = time.perf_counter() - started
    wins = draws = losses = 0
    penta = [0, 0, 0, 0, 0]
    total_plies = 0
    term_counts: dict[str, int] = {}
    all_samples: list[str] = []

    pgn_path = Path(args.pgn_out)
    pgn_path.parent.mkdir(parents=True, exist_ok=True)
    with open(pgn_path, "w", encoding="utf-8", newline="\n") as out_f:
        for pair_idx in range(n_pairs):
            pair_pts = 0.0
            for offset in (0, 1):
                gidx = pair_idx * 2 + offset
                res, game, samples, term = outcomes[gidx]
                my_white = offset == 0
                if res == "1-0":
                    sc = 1.0 if my_white else 0.0
                elif res == "0-1":
                    sc = 0.0 if my_white else 1.0
                else:
                    sc = 0.5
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
    print(f"=== Pure Static-Eval (0-ply) Match: MyEngine_HCE[{args.preset}] vs SF11_HCE ({args.games} games, {elapsed:.2f}s) ===")
    print(f"MyEngine_HCE: {wins}W - {draws}D - {losses}L ({score_pct:.2f}%)")
    if math.isinf(elo):
        print("Elo: beyond finite estimate (perfect/zero score)")
    else:
        print(f"Elo difference: {elo:+.1f} ± {elo_err:.1f} (95% CI)")
    print(f"Pentanomial [LL, LD, DD/WL, WD, WW]: {penta}")
    print(f"Avg game length: {total_plies / args.games:.1f} plies | Terminations: {term_counts}")
    print(f"PGN saved: {pgn_path}")

    rng.shuffle(all_samples)
    _audit_hce_components(all_samples[: args.component_sample], args.sf_path, args.preset)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
