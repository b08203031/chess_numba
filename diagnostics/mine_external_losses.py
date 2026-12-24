"""Mine external-engine PGN losses for blindspot turning points, build verified EPD, and benchmark cf2579b.

Usage:
    python -m diagnostics.mine_external_losses
    python -m diagnostics.mine_external_losses --target-epd 75 --sf-depth 14 --bench-nodes 100000
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import re
import statistics
import sys
import threading
import time
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Optional

import chess
import chess.engine
import chess.pgn

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from diagnostics.epd_loader import load_epd_file

DEFAULT_PGNS: tuple[tuple[str, Path], ...] = (
    ("sf11", ROOT / "tournament_analysis" / "tournament_analysis" / "match_sf11_w50_250ms.pgn"),
    ("stash", ROOT / "tournament_analysis" / "match_stash_p0_qs_100k.pgn"),
    ("weiss", ROOT / "tournament_analysis" / "match_weiss_500ms.pgn"),
)
DEFAULT_SF11_PATH = ROOT / "stockfish_11" / "src" / "stockfish11.exe"
DEFAULT_EPD_OUT = ROOT / "data" / "epd" / "blindspot_sf11.epd"
DEFAULT_REPORT_OUT = ROOT / "tournament_analysis" / "diagnostics" / "external_loss_forensics_20261220.md"

_EVAL_RE = re.compile(r"eval=([+-]?\d+(?:\.\d+)?|#[-+]?\d+)")
_DEPTH_RE = re.compile(r"\bd=(\d+)")
_NODES_RE = re.compile(r"\bn=(\d+)")
_TIME_RE = re.compile(r"\bt=(\d+)ms")
_NPS_RE = re.compile(r"\bnps=(\d+)")

MATE_SCORE_BASE = 30000
BLINDSPOT_MY_ABS_MAX = 120
OPP_JUMP_THRESHOLD = 180
OPP_WIN_THRESHOLD = 180
SF_GAP_THRESHOLD = 100
ENDGAME_NON_KING_MAX = 12


@dataclass
class MoveRecord:
    ply: int
    mover_is_my: bool
    san: str
    uci: str
    fen_before: str
    eval_cp: Optional[int]
    eval_raw: str
    depth: Optional[int]
    nodes: Optional[int]
    time_ms: Optional[int]
    nps: Optional[int]


@dataclass
class TurningPoint:
    source: str
    opponent: str
    round_id: str
    result: str
    outcome_type: str  # "loss" or "blown_draw"
    my_is_white: bool
    termination: str
    tier: str  # "strict_jump", "cross_180", "hallucinated_180", "blown_draw", "gradual_loss"
    ply: int
    fen_before: str
    fen_key: str
    my_move_uci: str
    my_move_san: str
    opp_move_uci: str
    opp_move_san: str
    my_eval_cp: Optional[int]
    prev_opp_eval_cp: Optional[int]
    opp_eval_cp: Optional[int]
    opp_jump_cp: Optional[int]
    eval_gap_cp: Optional[int]
    my_depth: Optional[int]
    my_median_depth: Optional[float]
    depth_drop: Optional[float]
    my_time_ms: Optional[int]
    my_nodes: Optional[int]
    my_median_nodes: Optional[float]
    opp_depth: Optional[int]
    non_king_pieces: int
    is_pawn_endgame: bool
    opp_reply_is_forcing: bool
    my_eval_zero_anomaly: bool
    # Populated by SF11 MultiPV=2 verification
    sf_verified: bool = False
    sf_bm_uci: str = ""
    sf_bm_san: str = ""
    sf_top1_cp: Optional[int] = None
    sf_top2_cp: Optional[int] = None
    sf_top1_mate: Optional[int] = None
    sf_top2_mate: Optional[int] = None
    sf_gap_cp: Optional[int] = None
    sf_played_cp: Optional[int] = None
    sf_played_loss_cp: Optional[int] = None
    sf_bm_is_forcing: bool = False
    sf_pv_forcing_2ply: bool = False
    sf_pv_uci: str = ""
    sf_qualifies: bool = False
    sf_qual_type: str = ""  # "gap100" or "refut"
    bucket: str = ""
    sub_reason: str = ""


def _parse_eval_cp(comment: str) -> tuple[Optional[int], str]:
    m = _EVAL_RE.search(comment or "")
    if not m:
        return None, ""
    raw = m.group(1)
    if raw.startswith("#"):
        val = int(raw[1:])
        if val == 0:
            return -MATE_SCORE_BASE, raw
        cp = (MATE_SCORE_BASE - abs(val)) if val > 0 else -(MATE_SCORE_BASE - abs(val))
        return cp, raw
    return int(round(float(raw) * 100.0)), raw


def _parse_int(rx: re.Pattern[str], comment: str) -> Optional[int]:
    m = rx.search(comment or "")
    return int(m.group(1)) if m else None


def _fen_key(fen: str) -> str:
    return " ".join(fen.split()[:4])


def _count_material(board: chess.Board) -> tuple[int, bool]:
    non_king = 0
    has_non_pawn_piece = False
    for sq, piece in board.piece_map().items():
        if piece.piece_type == chess.KING:
            continue
        non_king += 1
        if piece.piece_type != chess.PAWN:
            has_non_pawn_piece = True
    return non_king, (not has_non_pawn_piece)


def _is_forcing_move(board: chess.Board, move: chess.Move) -> bool:
    if board.is_capture(move) or move.promotion is not None:
        return True
    return board.gives_check(move)


def _pv_has_forcing_in_2ply(board: chess.Board, pv: list[chess.Move]) -> bool:
    if not pv:
        return False
    b = board.copy(stack=False)
    for mv in pv[:2]:
        if mv not in b.legal_moves:
            break
        if _is_forcing_move(b, mv):
            return True
        b.push(mv)
    return False


def _score_to_cp_and_mate(score: chess.PovScore) -> tuple[int, Optional[int]]:
    rel = score.relative
    if rel.is_mate():
        mate = rel.mate()
        assert mate is not None
        cp = (MATE_SCORE_BASE - abs(mate)) if mate > 0 else -(MATE_SCORE_BASE - abs(mate))
        return cp, mate
    cp = rel.score(mate_score=MATE_SCORE_BASE)
    return int(cp if cp is not None else 0), None


def _extract_game_records(game: chess.pgn.Game, my_is_white: bool) -> list[MoveRecord]:
    records: list[MoveRecord] = []
    board = game.board()
    for idx, node in enumerate(game.mainline(), start=1):
        mover_is_my = board.turn == (chess.WHITE if my_is_white else chess.BLACK)
        comment = node.comment or ""
        cp, raw = _parse_eval_cp(comment)
        records.append(
            MoveRecord(
                ply=idx,
                mover_is_my=mover_is_my,
                san=node.san(),
                uci=node.move.uci(),
                fen_before=board.fen(),
                eval_cp=cp,
                eval_raw=raw,
                depth=_parse_int(_DEPTH_RE, comment),
                nodes=_parse_int(_NODES_RE, comment),
                time_ms=_parse_int(_TIME_RE, comment),
                nps=_parse_int(_NPS_RE, comment),
            )
        )
        board.push(node.move)
    return records


def _build_tp(
    source: str,
    opponent: str,
    game: chess.pgn.Game,
    my_is_white: bool,
    outcome_type: str,
    tier: str,
    records: list[MoveRecord],
    my_idx: int,
    opp_idx: int,
    prev_opp_cp: Optional[int],
) -> TurningPoint:
    my_rec = records[my_idx]
    opp_rec = records[opp_idx]
    board_before = chess.Board(my_rec.fen_before)
    non_king, is_pawn_eg = _count_material(board_before)

    board_after_my = board_before.copy(stack=False)
    board_after_my.push(chess.Move.from_uci(my_rec.uci))
    opp_forcing = _is_forcing_move(board_after_my, chess.Move.from_uci(opp_rec.uci))

    prev_my_depths = [
        r.depth for r in records[:my_idx] if r.mover_is_my and r.depth is not None
    ][-6:]
    med_d = float(statistics.median(prev_my_depths)) if prev_my_depths else None
    d_drop = (med_d - my_rec.depth) if (med_d is not None and my_rec.depth is not None) else None

    prev_my_nodes = [
        r.nodes for r in records[:my_idx] if r.mover_is_my and r.nodes is not None
    ][-6:]
    med_n = float(statistics.median(prev_my_nodes)) if prev_my_nodes else None

    opp_jump = (
        (opp_rec.eval_cp - prev_opp_cp)
        if (opp_rec.eval_cp is not None and prev_opp_cp is not None)
        else None
    )
    eval_gap = (
        (opp_rec.eval_cp + my_rec.eval_cp)
        if (opp_rec.eval_cp is not None and my_rec.eval_cp is not None)
        else None
    )
    zero_anom = (
        my_rec.eval_cp is not None
        and abs(my_rec.eval_cp) <= 15
        and opp_rec.eval_cp is not None
        and opp_rec.eval_cp >= 300
    )

    return TurningPoint(
        source=source,
        opponent=opponent,
        round_id=game.headers.get("Round", "?"),
        result=game.headers.get("Result", "*"),
        outcome_type=outcome_type,
        my_is_white=my_is_white,
        termination=game.headers.get("Termination", "normal"),
        tier=tier,
        ply=my_rec.ply,
        fen_before=my_rec.fen_before,
        fen_key=_fen_key(my_rec.fen_before),
        my_move_uci=my_rec.uci,
        my_move_san=my_rec.san,
        opp_move_uci=opp_rec.uci,
        opp_move_san=opp_rec.san,
        my_eval_cp=my_rec.eval_cp,
        prev_opp_eval_cp=prev_opp_cp,
        opp_eval_cp=opp_rec.eval_cp,
        opp_jump_cp=opp_jump,
        eval_gap_cp=eval_gap,
        my_depth=my_rec.depth,
        my_median_depth=med_d,
        depth_drop=d_drop,
        my_time_ms=my_rec.time_ms,
        my_nodes=my_rec.nodes,
        my_median_nodes=med_n,
        opp_depth=opp_rec.depth,
        non_king_pieces=non_king,
        is_pawn_endgame=is_pawn_eg,
        opp_reply_is_forcing=opp_forcing,
        my_eval_zero_anomaly=zero_anom,
    )


def _find_loss_turning_point(
    source: str,
    opponent: str,
    game: chess.pgn.Game,
    my_is_white: bool,
    records: list[MoveRecord],
) -> TurningPoint:
    prev_opp_cp: Optional[int] = None
    first_strict: Optional[tuple[int, int, Optional[int]]] = None
    first_cross: Optional[tuple[int, int, Optional[int]]] = None
    first_halluc: Optional[tuple[int, int, Optional[int]]] = None
    first_any_opp_win: Optional[tuple[int, int, Optional[int]]] = None
    first_any_opp_jump: Optional[tuple[int, int, Optional[int]]] = None

    for i, rec in enumerate(records):
        if rec.mover_is_my:
            continue
        if rec.eval_cp is not None and i > 0 and records[i - 1].mover_is_my:
            my_rec = records[i - 1]
            my_cp = my_rec.eval_cp
            opp_cp = rec.eval_cp
            jump = (opp_cp - prev_opp_cp) if prev_opp_cp is not None else None
            if my_cp is not None and abs(my_cp) <= BLINDSPOT_MY_ABS_MAX:
                if jump is not None and jump >= OPP_JUMP_THRESHOLD and first_strict is None:
                    first_strict = (i - 1, i, prev_opp_cp)
                if opp_cp >= OPP_WIN_THRESHOLD and (prev_opp_cp is None or prev_opp_cp < OPP_WIN_THRESHOLD):
                    if first_cross is None:
                        first_cross = (i - 1, i, prev_opp_cp)
                if opp_cp >= OPP_WIN_THRESHOLD and first_halluc is None:
                    first_halluc = (i - 1, i, prev_opp_cp)
            if jump is not None and jump >= OPP_JUMP_THRESHOLD and first_any_opp_jump is None:
                first_any_opp_jump = (i - 1, i, prev_opp_cp)
            if opp_cp >= OPP_WIN_THRESHOLD and first_any_opp_win is None:
                first_any_opp_win = (i - 1, i, prev_opp_cp)
        if rec.eval_cp is not None:
            prev_opp_cp = rec.eval_cp

    if first_strict is not None:
        my_i, opp_i, p_opp = first_strict
        return _build_tp(source, opponent, game, my_is_white, "loss", "strict_jump", records, my_i, opp_i, p_opp)
    if first_cross is not None:
        my_i, opp_i, p_opp = first_cross
        return _build_tp(source, opponent, game, my_is_white, "loss", "cross_180", records, my_i, opp_i, p_opp)
    if first_halluc is not None:
        my_i, opp_i, p_opp = first_halluc
        return _build_tp(source, opponent, game, my_is_white, "loss", "hallucinated_180", records, my_i, opp_i, p_opp)
    if first_any_opp_jump is not None:
        my_i, opp_i, p_opp = first_any_opp_jump
        return _build_tp(source, opponent, game, my_is_white, "loss", "gradual_loss", records, my_i, opp_i, p_opp)
    if first_any_opp_win is not None:
        my_i, opp_i, p_opp = first_any_opp_win
        return _build_tp(source, opponent, game, my_is_white, "loss", "gradual_loss", records, my_i, opp_i, p_opp)

    # Fallback: last paired move in the game
    last_opp = len(records) - 1
    while last_opp > 0 and records[last_opp].mover_is_my:
        last_opp -= 1
    last_my = max(0, last_opp - 1)
    return _build_tp(source, opponent, game, my_is_white, "loss", "gradual_loss", records, last_my, last_opp, None)


def _find_blown_draw(
    source: str,
    opponent: str,
    game: chess.pgn.Game,
    my_is_white: bool,
    records: list[MoveRecord],
) -> Optional[TurningPoint]:
    max_my_so_far = -MATE_SCORE_BASE
    prev_opp_cp: Optional[int] = None
    for i, rec in enumerate(records):
        if rec.mover_is_my:
            if rec.eval_cp is not None and rec.eval_cp > max_my_so_far:
                max_my_so_far = rec.eval_cp
            continue
        if rec.eval_cp is not None and i > 0 and records[i - 1].mover_is_my:
            my_cp = records[i - 1].eval_cp
            if (
                max_my_so_far >= 200
                and prev_opp_cp is not None
                and (rec.eval_cp - prev_opp_cp) >= OPP_JUMP_THRESHOLD
                and rec.eval_cp >= -50
                and my_cp is not None
                and my_cp >= 80
            ):
                return _build_tp(
                    source, opponent, game, my_is_white, "blown_draw", "blown_draw",
                    records, i - 1, i, prev_opp_cp,
                )
        if rec.eval_cp is not None:
            prev_opp_cp = rec.eval_cp
    return None


def parse_pgns(pgn_specs: tuple[tuple[str, Path], ...]) -> tuple[dict[str, dict], list[TurningPoint], list[TurningPoint]]:
    stats: dict[str, dict] = {}
    loss_tps: list[TurningPoint] = []
    blown_draws: list[TurningPoint] = []

    for source, path in pgn_specs:
        games = wins = draws = losses = 0
        opp_name = source
        my_depths: list[int] = []
        opp_depths: list[int] = []
        my_nps: list[int] = []
        opp_nps: list[int] = []
        with path.open("r", encoding="utf-8", errors="replace") as fh:
            while True:
                game = chess.pgn.read_game(fh)
                if game is None:
                    break
                games += 1
                white = game.headers.get("White", "")
                black = game.headers.get("Black", "")
                my_is_white = white == "MyEngine"
                opp_name = black if my_is_white else white
                result = game.headers.get("Result", "*")
                is_win = (result == "1-0" and my_is_white) or (result == "0-1" and not my_is_white)
                is_loss = (result == "0-1" and my_is_white) or (result == "1-0" and not my_is_white)
                is_draw = result == "1/2-1/2"
                if is_win:
                    wins += 1
                elif is_draw:
                    draws += 1
                elif is_loss:
                    losses += 1
                if not (is_loss or is_draw):
                    continue
                records = _extract_game_records(game, my_is_white)
                if not records:
                    continue
                for r in records:
                    if r.mover_is_my:
                        if r.depth is not None:
                            my_depths.append(r.depth)
                        if r.nps is not None:
                            my_nps.append(r.nps)
                    else:
                        if r.depth is not None:
                            opp_depths.append(r.depth)
                        if r.nps is not None:
                            opp_nps.append(r.nps)
                if is_loss:
                    loss_tps.append(_find_loss_turning_point(source, opp_name, game, my_is_white, records))
                elif is_draw:
                    bd = _find_blown_draw(source, opp_name, game, my_is_white, records)
                    if bd is not None:
                        blown_draws.append(bd)

        stats[source] = {
            "path": str(path.relative_to(ROOT)).replace("\\", "/"),
            "opponent": opp_name,
            "games": games,
            "wins": wins,
            "draws": draws,
            "losses": losses,
            "my_avg_depth": round(statistics.fmean(my_depths), 2) if my_depths else 0.0,
            "opp_avg_depth": round(statistics.fmean(opp_depths), 2) if opp_depths else 0.0,
            "my_avg_nps": int(statistics.fmean(my_nps)) if my_nps else 0,
            "opp_avg_nps": int(statistics.fmean(opp_nps)) if opp_nps else 0,
        }
    return stats, loss_tps, blown_draws


def assign_bucket(tp: TurningPoint) -> tuple[str, str]:
    """Assign mutually exclusive primary root-cause bucket."""
    if tp.is_pawn_endgame or tp.non_king_pieces <= ENDGAME_NON_KING_MAX:
        sub = "pawn_endgame" if tp.is_pawn_endgame else "low_piece_endgame"
        if tp.outcome_type == "blown_draw":
            sub = "blown_conversion"
        elif tp.my_eval_zero_anomaly:
            sub = "endgame_zero_illusion"
        return "Endgame / conversion / fortress misjudgment", sub

    nodes_collapsed = (
        tp.my_nodes is not None
        and tp.my_median_nodes is not None
        and tp.my_median_nodes > 0
        and tp.my_nodes < 0.55 * tp.my_median_nodes
    )
    depth_dropped = tp.depth_drop is not None and tp.depth_drop >= 3.0
    huge_blunder = (
        tp.sf_played_loss_cp is not None and tp.sf_played_loss_cp >= 350 and not tp.my_eval_zero_anomaly
    ) or (
        tp.opp_jump_cp is not None and tp.opp_jump_cp >= 350 and tp.opp_reply_is_forcing
    )
    if depth_dropped or nodes_collapsed:
        sub = "depth_drop" if depth_dropped else "node_time_drop"
        return "Depth/time drop or sudden blunder", sub
    if huge_blunder and tp.my_eval_cp is not None and abs(tp.my_eval_cp) <= 120:
        return "Depth/time drop or sudden blunder", "sudden_blunder_350cp"

    is_tactical = tp.sf_bm_is_forcing or tp.sf_pv_forcing_2ply or tp.opp_reply_is_forcing
    if tp.sf_verified:
        if is_tactical or (tp.opp_jump_cp is not None and tp.opp_jump_cp >= OPP_JUMP_THRESHOLD and tp.opp_reply_is_forcing):
            return "Tactical / pruning blindspot", "forcing_sf_pv" if is_tactical else "forcing_opp_reply"
        return "Static HCE mis-evaluation", "quiet_positional_divergence"

    if tp.opp_reply_is_forcing or (tp.opp_jump_cp is not None and tp.opp_jump_cp >= OPP_JUMP_THRESHOLD):
        return "Tactical / pruning blindspot", "forcing_opp_reply_unverified"
    return "Static HCE mis-evaluation", "quiet_drift_unverified"


def verify_with_sf11(
    candidates: list[TurningPoint],
    sf_path: Path,
    sf_depth: int = 14,
    sf_time_cap: float = 0.45,
    workers: int = 4,
) -> None:
    tls = threading.local()
    engines: list[chess.engine.SimpleEngine] = []
    lock = threading.Lock()

    def _get_engine() -> chess.engine.SimpleEngine:
        eng = getattr(tls, "eng", None)
        if eng is None:
            eng = chess.engine.SimpleEngine.popen_uci(str(sf_path))
            eng.configure({"Threads": 1, "Hash": 32})
            with lock:
                engines.append(eng)
            tls.eng = eng
        return eng

    def _verify_one(tp: TurningPoint) -> None:
        eng = _get_engine()
        board = chess.Board(tp.fen_before)
        if board.is_game_over():
            return
        legal_count = board.legal_moves.count()
        mpv = 2 if legal_count >= 2 else 1
        info = eng.analyse(board, chess.engine.Limit(depth=sf_depth, time=sf_time_cap), multipv=mpv)
        if not info:
            return
        top1 = info[0]
        pv1 = top1.get("pv", [])
        if not pv1:
            return
        bm = pv1[0]
        top1_cp, top1_mate = _score_to_cp_and_mate(top1["score"])
        top2_cp: Optional[int] = None
        top2_mate: Optional[int] = None
        if len(info) >= 2:
            top2_cp, top2_mate = _score_to_cp_and_mate(info[1]["score"])
            gap = top1_cp - top2_cp
        else:
            gap = 9999

        played_mv = chess.Move.from_uci(tp.my_move_uci)
        played_cp: Optional[int] = None
        if played_mv == bm:
            played_cp = top1_cp
        elif len(info) >= 2 and info[1].get("pv") and info[1]["pv"][0] == played_mv:
            played_cp = top2_cp
        elif played_mv in board.legal_moves:
            p_info = eng.analyse(
                board,
                chess.engine.Limit(depth=sf_depth, time=0.35),
                root_moves=[played_mv],
            )
            played_cp, _ = _score_to_cp_and_mate(p_info["score"])

        tp.sf_verified = True
        tp.sf_bm_uci = bm.uci()
        tp.sf_bm_san = board.san(bm)
        tp.sf_top1_cp = top1_cp
        tp.sf_top2_cp = top2_cp
        tp.sf_top1_mate = top1_mate
        tp.sf_top2_mate = top2_mate
        tp.sf_gap_cp = gap
        tp.sf_played_cp = played_cp
        tp.sf_played_loss_cp = (top1_cp - played_cp) if played_cp is not None else None
        tp.sf_bm_is_forcing = _is_forcing_move(board, bm)
        tp.sf_pv_forcing_2ply = _pv_has_forcing_in_2ply(board, pv1)
        tp.sf_pv_uci = " ".join(m.uci() for m in pv1[:5])

        has_mate_gap = top1_mate is not None and top1_mate > 0 and (top2_mate is None or top2_mate <= 0)
        played_loss = (top1_cp - played_cp) if played_cp is not None else None
        played_is_mate_blunder = (
            played_cp is not None and played_cp <= -(MATE_SCORE_BASE - 200) and top1_cp > -(MATE_SCORE_BASE - 500)
        )
        if played_mv != bm and played_loss is not None:
            if (gap >= SF_GAP_THRESHOLD or has_mate_gap) and played_loss >= 100:
                tp.sf_qualifies = True
                tp.sf_qual_type = "gap100"
            elif played_loss >= 150 or played_is_mate_blunder:
                tp.sf_qualifies = True
                tp.sf_qual_type = "refut"
            else:
                tp.sf_qualifies = False
                tp.sf_qual_type = ""
        else:
            tp.sf_qualifies = False
            tp.sf_qual_type = ""

    try:
        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
            list(ex.map(_verify_one, candidates))
    finally:
        for eng in engines:
            try:
                eng.quit()
            except Exception:
                pass


def collect_epd_candidates(
    pgn_specs: tuple[tuple[str, Path], ...],
    loss_tps: list[TurningPoint],
    blown_draws: list[TurningPoint],
    max_candidates: int = 1200,
) -> list[TurningPoint]:
    """Collect unique MyEngine move FENs across all lost games & blown draws for SF11 verification."""
    tier_order = {
        "strict_jump": 0,
        "blown_draw": 1,
        "blind_2ply_jump": 2,
        "cross_180": 3,
        "blind_j120": 4,
        "hallucinated_180": 5,
        "blind_eval_gap180": 6,
        "blind_any_opp180": 7,
        "loss_jump180": 8,
        "gradual_loss": 9,
    }
    pool: list[TurningPoint] = [t for t in loss_tps if t.tier != "gradual_loss"] + list(blown_draws)

    # Scan ALL moves in lost games and drawn games for additional blindspot blunders
    for source, path in pgn_specs:
        with path.open("r", encoding="utf-8", errors="replace") as fh:
            while True:
                game = chess.pgn.read_game(fh)
                if game is None:
                    break
                white = game.headers.get("White", "")
                black = game.headers.get("Black", "")
                my_is_white = white == "MyEngine"
                opponent = black if my_is_white else white
                result = game.headers.get("Result", "*")
                is_loss = (result == "0-1" and my_is_white) or (result == "1-0" and not my_is_white)
                is_draw = result == "1/2-1/2"
                if not (is_loss or is_draw):
                    continue
                records = _extract_game_records(game, my_is_white)
                opp_cps: list[int] = []
                for i, rec in enumerate(records):
                    if rec.mover_is_my:
                        continue
                    if rec.eval_cp is not None and i > 0 and records[i - 1].mover_is_my:
                        my_rec = records[i - 1]
                        my_cp = my_rec.eval_cp
                        opp_cp = rec.eval_cp
                        prev_opp = opp_cps[-1] if opp_cps else None
                        jump1 = (opp_cp - prev_opp) if prev_opp is not None else None
                        jump2 = (opp_cp - opp_cps[-2]) if len(opp_cps) >= 2 else None
                        gap = (opp_cp + my_cp) if my_cp is not None else None
                        cand_tier: Optional[str] = None
                        if my_cp is not None and abs(my_cp) <= BLINDSPOT_MY_ABS_MAX:
                            if jump1 is not None and jump1 >= OPP_JUMP_THRESHOLD:
                                cand_tier = "strict_jump"
                            elif jump2 is not None and jump2 >= OPP_JUMP_THRESHOLD:
                                cand_tier = "blind_2ply_jump"
                            elif jump1 is not None and jump1 >= 120:
                                cand_tier = "blind_j120"
                            elif gap is not None and gap >= 180 and opp_cp >= 100:
                                cand_tier = "blind_eval_gap180"
                            elif is_loss and opp_cp >= OPP_WIN_THRESHOLD:
                                cand_tier = "blind_any_opp180"
                        elif is_loss and my_cp is not None and abs(my_cp) <= 350 and jump1 is not None and jump1 >= OPP_JUMP_THRESHOLD:
                            cand_tier = "loss_jump180"
                        if cand_tier is not None:
                            outcome = "loss" if is_loss else "blown_draw"
                            pool.append(
                                _build_tp(source, opponent, game, my_is_white, outcome, cand_tier, records, i - 1, i, prev_opp)
                            )
                    if rec.eval_cp is not None:
                        opp_cps.append(rec.eval_cp)

    pool.sort(
        key=lambda t: (
            tier_order.get(t.tier, 9),
            0 if t.source == "sf11" else (1 if t.source == "stash" else 2),
            -(t.opp_jump_cp or 0),
            -(t.eval_gap_cp or 0),
        )
    )
    seen: set[str] = set()
    unique: list[TurningPoint] = []
    for tp in pool:
        if tp.fen_key in seen:
            continue
        seen.add(tp.fen_key)
        unique.append(tp)
        if len(unique) >= max_candidates:
            break
    return unique


def select_epd_positions(verified: list[TurningPoint], target_epd: int) -> list[TurningPoint]:
    tier_rank = {
        "strict_jump": 0,
        "blown_draw": 1,
        "blind_2ply_jump": 2,
        "cross_180": 3,
        "blind_j120": 4,
        "hallucinated_180": 5,
        "blind_eval_gap180": 6,
        "blind_any_opp180": 7,
        "loss_jump180": 8,
        "gradual_loss": 9,
    }
    source_rank = {"sf11": 0, "stash": 1, "weiss": 2}
    qual = [tp for tp in verified if tp.sf_qualifies]
    seen_fens: set[str] = set()
    deduped: list[TurningPoint] = []

    def _sort_key(tp: TurningPoint):
        q_rank = 0 if tp.sf_qual_type == "gap100" else 1
        loss_w = tp.sf_played_loss_cp if tp.sf_played_loss_cp is not None else 0
        gap_w = tp.sf_gap_cp if tp.sf_gap_cp is not None else 0
        jump_w = tp.opp_jump_cp if tp.opp_jump_cp is not None else 0
        return (
            q_rank,
            tier_rank.get(tp.tier, 9),
            source_rank.get(tp.source, 9),
            -(min(gap_w, 600) + min(loss_w, 1200) + max(0, min(jump_w, 500))),
        )

    qual.sort(key=_sort_key)
    for tp in qual:
        if tp.fen_key in seen_fens:
            continue
        seen_fens.add(tp.fen_key)
        deduped.append(tp)
        if len(deduped) >= target_epd:
            break
    return deduped


def write_epd(selected: list[TurningPoint], epd_path: Path) -> None:
    epd_path.parent.mkdir(parents=True, exist_ok=True)
    bucket_slug = {
        "Tactical / pruning blindspot": "tactical",
        "Static HCE mis-evaluation": "hce_static",
        "Endgame / conversion / fortress misjudgment": "endgame",
        "Depth/time drop or sudden blunder": "depth_blunder",
    }
    lines: list[str] = []
    for idx, tp in enumerate(selected, start=1):
        board = chess.Board(tp.fen_before)
        bm_san = tp.sf_bm_san
        am_part = ""
        if tp.sf_played_loss_cp is not None and tp.sf_played_loss_cp >= 100 and tp.my_move_uci != tp.sf_bm_uci:
            am_san = board.san(chess.Move.from_uci(tp.my_move_uci))
            am_part = f" am {am_san};"
        b_tag = bucket_slug.get(tp.bucket, "other")
        epd_id = f"bs_{tp.source}_r{tp.round_id}_p{tp.ply}_{idx:02d}"
        c0 = (
            f"src={tp.source} qtype={tp.sf_qual_type} tier={tp.tier} bucket={b_tag} sub={tp.sub_reason} "
            f"my_cp={tp.my_eval_cp} opp_cp={tp.opp_eval_cp} jump={tp.opp_jump_cp} "
            f"sf_cp={tp.sf_top1_cp} sf_gap={tp.sf_gap_cp} loss={tp.sf_played_loss_cp} "
            f"d_my={tp.my_depth} d_opp={tp.opp_depth} nonk={tp.non_king_pieces}"
        )
        lines.append(f'{board.fen()}; bm {bm_san};{am_part} id "{epd_id}"; c0 "{c0}";')

    with epd_path.open("w", encoding="utf-8", newline="\n") as fh:
        fh.write("\n".join(lines) + "\n")


def benchmark_classical(
    epd_path: Path,
    nodes_limit: int = 100000,
    fixed_depth: int = 12,
    tt_mb: int = 32,
) -> dict:
    import numpy as np
    from chess_engine.classical import search as search_mod
    from chess_engine.classical.constants import (
        CORRECTION_COLOR_SIZE,
        CORRECTION_HISTORY_SIZE,
        MAX_PLY,
        NO_MOVE,
        PAWN_HISTORY_SIZE,
    )
    from chess_engine.classical.engine_types import SearchContext, reset_search_context
    from chess_engine.classical.fen_parser import parse_fen
    from chess_engine.classical.move import move_to_uci
    from chess_engine.classical.transposition_table import (
        clear_transposition_table,
        create_transposition_table,
    )

    positions = load_epd_file(epd_path, category="blindspot")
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

    def _run_suite(mode: str, max_d: int, n_lim: int) -> dict:
        t0 = time.perf_counter()
        solved = 0
        avoided_am = 0
        am_total = 0
        total_nodes = 0
        depths: list[int] = []
        per_pos: list[dict] = []
        tc = {"optimum_time": 0, "maximum_time": 0, "nodes_limit": n_lim}
        for pos in positions:
            clear_transposition_table(tt)
            reset_search_context(ctx)
            pb, ob, gs = parse_fen(pos.fen)
            mv, sc, ns, qs, _, d_done = search_mod.iterative_deepening_search(
                pb, ob, gs, max_d, tc, ctx,
                game_history_list=[int(gs[4])], tt_generation=0, verbose=False, num_threads=1,
            )
            uci = move_to_uci(int(mv)) if int(mv) != int(NO_MOVE) else ""
            is_hit = uci in pos.best_moves_uci
            hit_am = uci in pos.avoid_moves_uci
            if is_hit:
                solved += 1
            if pos.avoid_moves_uci:
                am_total += 1
                if not hit_am:
                    avoided_am += 1
            nodes = int(ns) + int(qs)
            total_nodes += nodes
            depths.append(int(d_done))
            per_pos.append({
                "id": pos.epd_id,
                "fen": pos.fen,
                "bm": list(pos.best_moves_uci),
                "am": list(pos.avoid_moves_uci),
                "engine_move": uci,
                "engine_score": int(sc),
                "depth": int(d_done),
                "nodes": nodes,
                "solved": is_hit,
                "hit_am": hit_am,
            })
        dt = time.perf_counter() - t0
        return {
            "mode": mode,
            "total": len(positions),
            "solved": solved,
            "solve_rate_pct": round(100.0 * solved / max(1, len(positions)), 1),
            "am_total": am_total,
            "avoided_am": avoided_am,
            "avoid_am_rate_pct": round(100.0 * avoided_am / max(1, am_total), 1),
            "avg_depth": round(statistics.fmean(depths), 2) if depths else 0.0,
            "total_nodes": total_nodes,
            "elapsed_sec": round(dt, 2),
            "nps": int(total_nodes / max(1e-9, dt)),
            "results": per_pos,
        }

    # Warm JIT once with a tiny search before timing both runs
    pb_w, ob_w, gs_w = parse_fen(positions[0].fen)
    clear_transposition_table(tt)
    reset_search_context(ctx)
    search_mod.iterative_deepening_search(
        pb_w, ob_w, gs_w, 4, {"optimum_time": 0, "maximum_time": 0}, ctx,
        game_history_list=[int(gs_w[4])], tt_generation=0, verbose=False, num_threads=1,
    )

    res_nodes = _run_suite(f"fixed_{nodes_limit}_nodes", 40, nodes_limit)
    res_depth = _run_suite(f"fixed_depth_{fixed_depth}", fixed_depth, 0)
    return {"fixed_nodes": res_nodes, "fixed_depth": res_depth}


def _fmt_cp(v: Optional[int]) -> str:
    if v is None:
        return "n/a"
    if abs(v) >= MATE_SCORE_BASE - 500:
        ply = MATE_SCORE_BASE - abs(v)
        return f"#{ply}" if v > 0 else f"#-{ply}"
    return f"{v:+d}"


def _fmt_delta(v: Optional[int]) -> str:
    if v is None:
        return "n/a"
    if abs(v) >= MATE_SCORE_BASE - 2000:
        return f"mate_swing ({v:+d} cp)"
    return f"{v:+d}"


def _pick_top10(selected: list[TurningPoint], bench_nodes_map: dict[str, dict]) -> list[TurningPoint]:
    # Diverse mix across all 4 buckets and all 3 opponents, prioritizing unsolved or dramatic blindspots
    buckets_order = [
        "Tactical / pruning blindspot",
        "Static HCE mis-evaluation",
        "Endgame / conversion / fortress misjudgment",
        "Depth/time drop or sudden blunder",
    ]
    picked: list[TurningPoint] = []
    used_keys: set[str] = set()

    def _impact(tp: TurningPoint) -> int:
        loss = tp.sf_played_loss_cp or 0
        gap = tp.sf_gap_cp or 0
        jump = max(0, tp.opp_jump_cp or 0)
        return min(loss, 900) + min(gap, 600) + min(jump, 500)

    # First pick top 2 from each bucket
    for b in buckets_order:
        pool = [tp for tp in selected if tp.bucket == b]
        pool.sort(key=lambda t: (_impact(t)), reverse=True)
        for tp in pool[:2]:
            if tp.fen_key not in used_keys:
                picked.append(tp)
                used_keys.add(tp.fen_key)

    # Fill up to 10 with highest-impact remaining, prioritizing Stash/Weiss coverage if absent
    remaining = [tp for tp in selected if tp.fen_key not in used_keys]
    remaining.sort(key=lambda t: (_impact(t)), reverse=True)
    for src in ("stash", "weiss"):
        if not any(tp.source == src for tp in picked):
            for tp in remaining:
                if tp.source == src and tp.fen_key not in used_keys:
                    picked.append(tp)
                    used_keys.add(tp.fen_key)
                    break
    for tp in remaining:
        if len(picked) >= 10:
            break
        if tp.fen_key not in used_keys:
            picked.append(tp)
            used_keys.add(tp.fen_key)
    return picked[:10]


def write_report(
    report_path: Path,
    pgn_stats: dict[str, dict],
    loss_tps: list[TurningPoint],
    blown_draws: list[TurningPoint],
    verified_pool: list[TurningPoint],
    selected: list[TurningPoint],
    epd_path: Path,
    bench: Optional[dict],
) -> None:
    report_path.parent.mkdir(parents=True, exist_ok=True)
    all_losses = len(loss_tps)
    all_games = sum(s["games"] for s in pgn_stats.values())
    all_wins = sum(s["wins"] for s in pgn_stats.values())
    all_draws = sum(s["draws"] for s in pgn_stats.values())

    tier_counts = Counter(tp.tier for tp in loss_tps)
    bucket_all = Counter(tp.bucket for tp in loss_tps)
    bucket_verified_sel = Counter(tp.bucket for tp in selected)
    sub_all = Counter(tp.sub_reason for tp in loss_tps)
    src_sel = Counter(tp.source for tp in selected)

    # Per-bucket baseline solve rates
    bucket_by_fen = { _fen_key(tp.fen_before): tp.bucket for tp in selected }
    epd_id_by_tp = { f"bs_{tp.source}_r{tp.round_id}_p{tp.ply}_{i:02d}": tp for i, tp in enumerate(selected, start=1) }

    lines: list[str] = []
    lines.append("# External Engine Loss Forensics & Blindspot EPD Report (`2026-12-20`)")
    lines.append("")
    lines.append("## 1. Executive Summary")
    lines.append("")
    lines.append(f"- **Analyzed PGNs**: `3` real external-engine matches (**{all_games:,} games**, MyEngine `{all_wins}` W / `{all_draws}` D / `{all_losses}` L).")
    lines.append(f"- **Turning-Point Coverage ({all_losses} Losses)**:")
    lines.append(f"  - `strict_jump` (1-ply opp jump `>= +180 cp` while `|my_eval| <= 120 cp`): **{tier_counts['strict_jump']}** ({100.0 * tier_counts['strict_jump'] / max(1, all_losses):.1f}%)")
    lines.append(f"  - `cross_180` (opp crosses `>= +180 cp` while `|my_eval| <= 120 cp`): **{tier_counts['cross_180']}** ({100.0 * tier_counts['cross_180'] / max(1, all_losses):.1f}%)")
    lines.append(f"  - `hallucinated_180` (opp already `>= +180 cp` while `|my_eval| <= 120 cp`): **{tier_counts['hallucinated_180']}** ({100.0 * tier_counts['hallucinated_180'] / max(1, all_losses):.1f}%)")
    lines.append(f"  - `gradual_loss` (MyEngine already `< -120 cp` before opp reached `+180 cp`): **{tier_counts['gradual_loss']}** ({100.0 * tier_counts['gradual_loss'] / max(1, all_losses):.1f}%)")
    lines.append(f"- **Blown Draws** (MyEngine reached `>= +200 cp`, then opp jumped `>= +180 cp` while `my_eval >= +80 cp` to hold draw): **{len(blown_draws)}** games.")
    n_gap100 = sum(1 for t in selected if t.sf_qual_type == "gap100")
    n_refut = sum(1 for t in selected if t.sf_qual_type == "refut")
    lines.append(f"- **SF11-Verified Blindspot EPD**: [`{epd_path.relative_to(ROOT).as_posix()}`](../../{epd_path.relative_to(ROOT).as_posix()}) — **{len(selected)} unique FENs** (`{n_gap100}` strict `top1-top2 gap >= 100 cp` + `{n_refut}` decisive refutations with `played_loss >= 150 cp` or mate blunder; `{src_sel['sf11']}` SF11, `{src_sel['stash']}` Stash, `{src_sel['weiss']}` Weiss).")
    if bench:
        bn = bench["fixed_nodes"]
        bd = bench["fixed_depth"]
        lines.append(
            f"- **Baseline `cf2579b` (`chess_engine.classical`) Solve Rate**: "
            f"**{bn['solved']}/{bn['total']} ({bn['solve_rate_pct']}%)** at fixed `100,000` nodes "
            f"(avg depth `{bn['avg_depth']}`, avoided `am` `{bn['avoided_am']}/{bn['am_total']}` = `{bn['avoid_am_rate_pct']}%`, `{bn['nps']:,}` NPS); "
            f"**{bd['solved']}/{bd['total']} ({bd['solve_rate_pct']}%)** at fixed `depth=12` "
            f"(avoided `am` `{bd['avoided_am']}/{bd['am_total']}` = `{bd['avoid_am_rate_pct']}%`, `{bd['nps']:,}` NPS)."
        )
    lines.append("")
    lines.append("> **Important provenance note**: The external PGNs are dated `2026.12.13` (prior to `cf2579b` / `0995a69`). Benchmarking `cf2579b` directly on `blindspot_sf11.epd` separates *still-live blindspots* from older regressions already fixed.")
    lines.append("")

    lines.append("## 2. Source Match Summary")
    lines.append("")
    lines.append("| Match Key | Opponent | PGN Path | Games | MyEngine W / D / L | My Avg D | Opp Avg D | My Avg NPS | Opp Avg NPS |")
    lines.append("| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |")
    for key, s in pgn_stats.items():
        lines.append(
            f"| `{key}` | {s['opponent']} | `{s['path']}` | {s['games']} | "
            f"{s['wins']} / {s['draws']} / {s['losses']} | {s['my_avg_depth']:.2f} | "
            f"{s['opp_avg_depth']:.2f} | {s['my_avg_nps']:,} | {s['opp_avg_nps']:,} |"
        )
    lines.append("")

    lines.append("## 3. Turning-Point Detection & Root-Cause Breakdown")
    lines.append("")
    lines.append(f"### 3.1 Blindspot Tiers (All {all_losses} Losses + Blown Draws)")
    lines.append("")
    lines.append("| Tier | SF11 | Stash | Weiss | Total | % of Losses |")
    lines.append("| :--- | :---: | :---: | :---: | :---: | :---: |")
    for tier in ("strict_jump", "cross_180", "hallucinated_180", "gradual_loss"):
        c_sf = sum(1 for t in loss_tps if t.source == "sf11" and t.tier == tier)
        c_st = sum(1 for t in loss_tps if t.source == "stash" and t.tier == tier)
        c_we = sum(1 for t in loss_tps if t.source == "weiss" and t.tier == tier)
        tot = c_sf + c_st + c_we
        lines.append(f"| `{tier}` | {c_sf} | {c_st} | {c_we} | **{tot}** | {100.0 * tot / max(1, all_losses):.1f}% |")
    bd_sf = sum(1 for t in blown_draws if t.source == "sf11")
    bd_st = sum(1 for t in blown_draws if t.source == "stash")
    bd_we = sum(1 for t in blown_draws if t.source == "weiss")
    lines.append(f"| `blown_draw` (separate) | {bd_sf} | {bd_st} | {bd_we} | **{len(blown_draws)}** | — |")
    lines.append("")

    lines.append("### 3.2 Root-Cause Buckets (Deterministic Primary Classification)")
    lines.append("")
    lines.append("Classification priority (mutually exclusive):")
    lines.append("1. **`Endgame / conversion / fortress misjudgment`**: `non_king_pieces <= 12` or pure pawn endgame.")
    lines.append("2. **`Depth/time drop or sudden blunder`**: depth drop `>= 3` plies vs preceding 6-move median, node collapse `< 55%` of median, or non-zero-anomaly single-move blunder losing `>= 350 cp` while `|my_eval| <= 120 cp`.")
    lines.append("3. **`Tactical / pruning blindspot`**: non-endgame, non-depth-drop, with forcing SF11 best move / forcing 2-ply SF11 PV / forcing opponent refutation (check, capture, or promotion).")
    lines.append("4. **`Static HCE mis-evaluation`**: quiet/positional divergence vs SF11 (non-forcing best move and PV start).")
    lines.append("")
    lines.append("| Root-Cause Bucket | All {n_all} Losses | % of Losses | Verified EPD ({n_epd}) | % of EPD | Blown Draws |".format(n_all=all_losses, n_epd=len(selected)))
    lines.append("| :--- | :---: | :---: | :---: | :---: | :---: |")
    bucket_order = [
        "Tactical / pruning blindspot",
        "Static HCE mis-evaluation",
        "Endgame / conversion / fortress misjudgment",
        "Depth/time drop or sudden blunder",
    ]
    for b in bucket_order:
        cl = bucket_all[b]
        ce = bucket_verified_sel[b]
        cb = sum(1 for t in blown_draws if t.bucket == b)
        lines.append(
            f"| **{b}** | {cl} | {100.0 * cl / max(1, all_losses):.1f}% | "
            f"{ce} | {100.0 * ce / max(1, len(selected)):.1f}% | {cb} |"
        )
    lines.append("")

    lines.append(f"### 3.3 Sub-Reason Detail (All {all_losses} Losses)")
    lines.append("")
    lines.append("| Sub-Reason | Count | % |")
    lines.append("| :--- | :---: | :---: |")
    for sub, cnt in sub_all.most_common():
        lines.append(f"| `{sub}` | {cnt} | {100.0 * cnt / max(1, all_losses):.1f}% |")
    lines.append("")

    # Also summarize zero-eval anomalies, bm==my_move on first crossing, & verification pool
    zero_anoms = [t for t in loss_tps if t.my_eval_zero_anomaly]
    ver_losses = [t for t in loss_tps if t.sf_verified]
    bm_match_cnt = sum(1 for t in ver_losses if t.sf_bm_uci == t.my_move_uci)
    lines.append(f"- **High-depth `eval≈0` anomalies** (`|my_eval| <= 15 cp` while `opp_eval >= +300 cp`): **{len(zero_anoms)}** losses (e.g., repetition/draw-score horizon or fortress illusion at d=25–31).")
    lines.append(f"- **First-crossing attribution check**: On `{bm_match_cnt}/{len(ver_losses)}` SF11-checked initial turning points, MyEngine's move matched SF11's `bm` (meaning the decisive mistake happened earlier as a quiet drift or later on a tactical shot); therefore EPD selection scans **all** unique blindspot moves across all lost games & blown draws.")
    lines.append(f"- **SF11 verification pool**: `{len(verified_pool)}` unique candidate FENs checked with `stockfish11.exe` MultiPV=2 depth 14 (and same-depth `root_moves=[played]` check); `{sum(1 for t in verified_pool if t.sf_qualifies)}` qualified (`gap100`: `gap >= 100 cp` or mate gap & `loss >= 100 cp`; `refut`: `loss >= 150 cp` or mate blunder, `bm != my_move`), top `{len(selected)}` deduplicated FENs written to EPD.")
    lines.append("")

    if bench:
        lines.append("## 4. Current Engine (`cf2579b`) Baseline on `blindspot_sf11.epd`")
        lines.append("")
        bn = bench["fixed_nodes"]
        bd = bench["fixed_depth"]
        lines.append("| Run Mode | Solved | Solve Rate | Avoided `am` | Avoid Rate | Avg Depth | Total Nodes | Elapsed (s) | Mean NPS |")
        lines.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
        for row in (bn, bd):
            lines.append(
                f"| `{row['mode']}` | **{row['solved']}/{row['total']}** | **{row['solve_rate_pct']}%** | "
                f"{row['avoided_am']}/{row['am_total']} | {row['avoid_am_rate_pct']}% | "
                f"{row['avg_depth']:.2f} | {row['total_nodes']:,} | {row['elapsed_sec']:.2f} | {row['nps']:,} |"
            )
        lines.append("")
        lines.append("### Per-Bucket `cf2579b` Solve Rate")
        lines.append("")
        lines.append("| Root-Cause Bucket | Count | `100k` Nodes Solved | `100k` Hit `am` | `depth=12` Solved | `depth=12` Hit `am` |")
        lines.append("| :--- | :---: | :---: | :---: | :---: | :---: |")
        bn_by_id = {r["id"]: r for r in bn["results"]}
        bd_by_id = {r["id"]: r for r in bd["results"]}
        for b in bucket_order:
            ids = [eid for eid, tp in epd_id_by_tp.items() if tp.bucket == b]
            n_b = len(ids)
            s_n = sum(1 for eid in ids if bn_by_id.get(eid, {}).get("solved"))
            a_n = sum(1 for eid in ids if bn_by_id.get(eid, {}).get("hit_am"))
            s_d = sum(1 for eid in ids if bd_by_id.get(eid, {}).get("solved"))
            a_d = sum(1 for eid in ids if bd_by_id.get(eid, {}).get("hit_am"))
            lines.append(
                f"| **{b}** | {n_b} | {s_n}/{n_b} ({100.0 * s_n / max(1, n_b):.1f}%) | {a_n} | "
                f"{s_d}/{n_b} ({100.0 * s_d / max(1, n_b):.1f}%) | {a_d} |"
            )
        lines.append("")
        lines.append("### By Qualification Subset (`gap100` vs `refut`)")
        lines.append("")
        lines.append("| Subset | Count | `100k` Nodes `bm` Hit | `100k` Avoid `am` | `depth=12` `bm` Hit | `depth=12` Avoid `am` |")
        lines.append("| :--- | :---: | :---: | :---: | :---: | :---: |")
        for qt in ("gap100", "refut"):
            ids = [eid for eid, tp in epd_id_by_tp.items() if tp.sf_qual_type == qt]
            n_q = len(ids)
            if not n_q:
                continue
            s_n = sum(1 for eid in ids if bn_by_id.get(eid, {}).get("solved"))
            av_n = sum(1 for eid in ids if not bn_by_id.get(eid, {}).get("hit_am"))
            s_d = sum(1 for eid in ids if bd_by_id.get(eid, {}).get("solved"))
            av_d = sum(1 for eid in ids if not bd_by_id.get(eid, {}).get("hit_am"))
            lines.append(
                f"| `{qt}` | {n_q} | {s_n}/{n_q} ({100.0 * s_n / n_q:.1f}%) | {av_n}/{n_q} ({100.0 * av_n / n_q:.1f}%) | "
                f"{s_d}/{n_q} ({100.0 * s_d / n_q:.1f}%) | {av_d}/{n_q} ({100.0 * av_d / n_q:.1f}%) |"
            )
        lines.append("")

    lines.append("## 5. Top 10 Representative Blindspot FENs")
    lines.append("")
    bn_map = {r["id"]: r for r in bench["fixed_nodes"]["results"]} if bench else {}
    bd_map = {r["id"]: r for r in bench["fixed_depth"]["results"]} if bench else {}
    id_lookup = {tp.fen_key: eid for eid, tp in epd_id_by_tp.items()}
    top10 = _pick_top10(selected, bn_map)
    for rank, tp in enumerate(top10, start=1):
        eid = id_lookup.get(tp.fen_key, "?")
        bn_r = bn_map.get(eid)
        bd_r = bd_map.get(eid)
        cf_str = ""
        if bn_r and bd_r:
            cf_str = (
                f" | `cf2579b@100k`: `{bn_r['engine_move']}` ({'HIT' if bn_r['solved'] else 'MISS'}, d={bn_r['depth']}, sc={bn_r['engine_score']:+d})"
                f" | `cf2579b@d12`: `{bd_r['engine_move']}` ({'HIT' if bd_r['solved'] else 'MISS'}, sc={bd_r['engine_score']:+d})"
            )
        lines.append(f"### {rank}. `{eid}` — {tp.bucket} (`{tp.tier}` / `{tp.sub_reason}`)")
        lines.append(f"- **FEN**: `{tp.fen_before}`")
        lines.append(
            f"- **Match**: `{tp.source}` Round `{tp.round_id}` ply `{tp.ply}` (`{'MyEngine=W' if tp.my_is_white else 'MyEngine=B'}`, Result `{tp.result}`, nonK=`{tp.non_king_pieces}`)"
        )
        lines.append(
            f"- **In-game evals**: MyEngine `{tp.my_move_san}` = `{_fmt_cp(tp.my_eval_cp)}` (d=`{tp.my_depth}`, med=`{tp.my_median_depth}`)"
            f" vs Opp `{tp.opp_move_san}` = `{_fmt_cp(tp.opp_eval_cp)}` (prev `{_fmt_cp(tp.prev_opp_eval_cp)}`, jump `{_fmt_delta(tp.opp_jump_cp)}`, d=`{tp.opp_depth}`)"
        )
        lines.append(
            f"- **SF11 D14**: `bm {tp.sf_bm_san}` (`{_fmt_cp(tp.sf_top1_cp)}`, gap `{_fmt_delta(tp.sf_gap_cp)}`, played loss `{_fmt_delta(tp.sf_played_loss_cp)}`, PV `{tp.sf_pv_uci}`){cf_str}"
        )
        lines.append("")

    lines.append("## 6. Concrete Actionable Takeaways for Wave 5-3 / HCE")
    lines.append("")
    # Generate data-grounded bullets using actual bucket & solve stats
    t_cnt = bucket_all["Tactical / pruning blindspot"]
    h_cnt = bucket_all["Static HCE mis-evaluation"]
    e_cnt = bucket_all["Endgame / conversion / fortress misjudgment"]
    d_cnt = bucket_all["Depth/time drop or sudden blunder"]
    lines.append(f"1. **Primary bottleneck by loss volume**: `Endgame / conversion / fortress misjudgment` accounts for **{e_cnt}/{all_losses} ({100.0 * e_cnt / max(1, all_losses):.1f}%)** losses, `Tactical / pruning blindspot` **{t_cnt}/{all_losses} ({100.0 * t_cnt / max(1, all_losses):.1f}%)**, `Static HCE mis-evaluation` **{h_cnt}/{all_losses} ({100.0 * h_cnt / max(1, all_losses):.1f}%)**, and `Depth/time drop or sudden blunder` **{d_cnt}/{all_losses} ({100.0 * d_cnt / max(1, all_losses):.1f}%)**.")
    lines.append("2. **Search NPS & depth deficit amplifies every tactical/endgame loss**: In the primary 500ms-vs-250ms match against SF11, MyEngine ran at roughly half SF11's NPS even with 2x time budget, and against Weiss/Stash MyEngine also ran significantly slower NPS. Zero-tree-change NPS wins directly convert into +1–2 plies of search depth in sharp endgames and tactical middlegames — making Item 2's NPS optimization the highest-leverage prerequisite before aggressive pruning changes.")
    lines.append("3. **Audit high-depth `eval≈0` anomalies (`hallucinated_180`)**: Several losses show MyEngine outputting `0.00` to `-0.14` at `d=23–31` while SF11/Weiss already evaluate `+4.0` to `+8.9`. Check any `cf2579b`-unsolved `hallucinated_180` cases from `blindspot_sf11.epd` first to distinguish genuine repetition/draw-score contamination (`draw_value`/TT cutoff) from static passed-pawn/fortress blindness.")
    lines.append("4. **Prioritize HCE threats & endgame scaling over global tuning noise**: Use the `Static HCE mis-evaluation` and `Endgame` subsets of `data/epd/blindspot_sf11.epd` as a regression gate alongside the standard `diagnostics.long_warm_bench` + `diagnostics.run_diagnostics` protocol for Wave 5-3 (`threats_core_v1`, passed-pawn/king-activity scaling, and fortress draw scaling). Specifically check whether `cf2579b` still hits the `am` blunder move on missed positions.")
    lines.append("5. **Use `blindspot_sf11.epd` as a permanent external-loss gate**: Every candidate Wave 5-3 search or HCE patch should report both `fixed_100k_nodes` and `fixed_depth_12` solve/avoid-`am` deltas on `data/epd/blindspot_sf11.epd` (in addition to Elo SPRT) so external-engine blindspots visibly shrink rather than drifting sideways.")
    lines.append("")

    with report_path.open("w", encoding="utf-8", newline="\n") as fh:
        fh.write("\n".join(lines) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description="Mine external engine PGN losses and build SF11-verified blindspot EPD.")
    parser.add_argument("--target-epd", type=int, default=75, help="Target unique EPD count (60-80 recommended).")
    parser.add_argument("--sf-path", type=Path, default=DEFAULT_SF11_PATH)
    parser.add_argument("--sf-depth", type=int, default=14)
    parser.add_argument("--sf-workers", type=int, default=4)
    parser.add_argument("--epd-out", type=Path, default=DEFAULT_EPD_OUT)
    parser.add_argument("--report-out", type=Path, default=DEFAULT_REPORT_OUT)
    parser.add_argument("--bench-nodes", type=int, default=100000)
    parser.add_argument("--bench-depth", type=int, default=12)
    parser.add_argument("--dump-json", type=Path, default=None, help="Optional scratch JSON output path.")
    parser.add_argument("--skip-sf", action="store_true")
    parser.add_argument("--skip-bench", action="store_true")
    args = parser.parse_args()

    print("[1/5] Parsing PGNs...")
    pgn_stats, loss_tps, blown_draws = parse_pgns(DEFAULT_PGNS)
    for k, s in pgn_stats.items():
        print(f"  {k}: {s['games']} games, W/D/L={s['wins']}/{s['draws']}/{s['losses']}, my_nps={s['my_avg_nps']:,}, opp_nps={s['opp_avg_nps']:,}")
    print(f"  Total losses={len(loss_tps)}, blown_draws={len(blown_draws)}")
    print("  Loss tiers:", dict(Counter(t.tier for t in loss_tps)))

    unique_cands = collect_epd_candidates(DEFAULT_PGNS, loss_tps, blown_draws, max_candidates=1200)
    print("  EPD candidate tiers:", dict(Counter(t.tier for t in unique_cands)))

    if not args.skip_sf:
        print(f"[2/5] Verifying {len(unique_cands)} unique candidate FENs with SF11 (d={args.sf_depth}, workers={args.sf_workers})...")
        t0 = time.perf_counter()
        verify_with_sf11(unique_cands, args.sf_path, sf_depth=args.sf_depth, workers=args.sf_workers)
        dt = time.perf_counter() - t0
        n_qual = sum(1 for t in unique_cands if t.sf_qualifies)
        n_g = sum(1 for t in unique_cands if t.sf_qual_type == "gap100")
        n_r = sum(1 for t in unique_cands if t.sf_qual_type == "refut")
        print(f"  Done in {dt:.1f}s: {n_qual}/{len(unique_cands)} qualified (gap100={n_g}, refut={n_r})")

    # Map SF11 verification back onto matching fen_key records so all 251 losses use verified flags when available
    ver_by_key = {t.fen_key: t for t in unique_cands if t.sf_verified}
    for tp in loss_tps + blown_draws:
        v = ver_by_key.get(tp.fen_key)
        if v is not None and tp is not v:
            tp.sf_verified = v.sf_verified
            tp.sf_bm_uci = v.sf_bm_uci
            tp.sf_bm_san = v.sf_bm_san
            tp.sf_top1_cp = v.sf_top1_cp
            tp.sf_top2_cp = v.sf_top2_cp
            tp.sf_top1_mate = v.sf_top1_mate
            tp.sf_top2_mate = v.sf_top2_mate
            tp.sf_gap_cp = v.sf_gap_cp
            tp.sf_played_cp = v.sf_played_cp
            tp.sf_played_loss_cp = v.sf_played_loss_cp
            tp.sf_bm_is_forcing = v.sf_bm_is_forcing
            tp.sf_pv_forcing_2ply = v.sf_pv_forcing_2ply
            tp.sf_pv_uci = v.sf_pv_uci
            tp.sf_qualifies = v.sf_qualifies
            tp.sf_qual_type = v.sf_qual_type
        tp.bucket, tp.sub_reason = assign_bucket(tp)
    for tp in unique_cands:
        tp.bucket, tp.sub_reason = assign_bucket(tp)

    print("  Loss buckets:", dict(Counter(t.bucket for t in loss_tps)))

    selected = select_epd_positions(unique_cands, args.target_epd)
    print(f"[3/5] Writing {len(selected)} unique FENs to {args.epd_out}...")
    write_epd(selected, args.epd_out)

    # Sanity verify load via epd_loader
    loaded = load_epd_file(args.epd_out, category="blindspot")
    assert len(loaded) == len(selected), f"EPD reload mismatch: {len(loaded)} != {len(selected)}"
    print(f"  epd_loader verified: {len(loaded)} positions loaded cleanly.")

    bench: Optional[dict] = None
    if not args.skip_bench and selected:
        print(f"[4/5] Benchmarking cf2579b on {len(selected)} FENs (nodes={args.bench_nodes}, depth={args.bench_depth})...")
        bench = benchmark_classical(args.epd_out, nodes_limit=args.bench_nodes, fixed_depth=args.bench_depth)
        bn, bd = bench["fixed_nodes"], bench["fixed_depth"]
        print(f"  fixed_{args.bench_nodes}_nodes: {bn['solved']}/{bn['total']} ({bn['solve_rate_pct']}%), am_avoid={bn['avoided_am']}/{bn['am_total']}, nps={bn['nps']:,}, dt={bn['elapsed_sec']}s")
        print(f"  fixed_depth_{args.bench_depth}: {bd['solved']}/{bd['total']} ({bd['solve_rate_pct']}%), am_avoid={bd['avoided_am']}/{bd['am_total']}, nps={bd['nps']:,}, dt={bd['elapsed_sec']}s")

    print(f"[5/5] Writing report to {args.report_out}...")
    write_report(args.report_out, pgn_stats, loss_tps, blown_draws, unique_cands, selected, args.epd_out, bench)

    if args.dump_json:
        args.dump_json.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "pgn_stats": pgn_stats,
            "loss_tps": [asdict(t) for t in loss_tps],
            "blown_draws": [asdict(t) for t in blown_draws],
            "selected": [asdict(t) for t in selected],
            "bench": bench,
        }
        with args.dump_json.open("w", encoding="utf-8", newline="\n") as fh:
            json.dump(payload, fh, indent=2)
    print("Done.")


if __name__ == "__main__":
    main()
