"""EPD dataset parser and stratified test-suite loader for HCE diagnostics."""
from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Optional

import chess

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
EPD_DIR = DATA_DIR / "epd"

_BM_AM_RE = re.compile(r"\b(bm|am)\s+([^;]+)")
_ID_RE = re.compile(r'\bid\s+(?:"([^"]+)"|([^;]+))')
_SAN_CLEAN_RE = re.compile(r"[!?+#]+$")


@dataclass(frozen=True)
class EpdPosition:
    """Parsed EPD or FEN test position with optional best/avoid moves in UCI."""

    fen: str
    epd_id: str
    category: str
    best_moves_uci: tuple[str, ...]
    avoid_moves_uci: tuple[str, ...]
    raw_line: str = ""


def _clean_san_token(tok: str) -> str:
    return _SAN_CLEAN_RE.sub("", tok.strip())


def _resolve_san_list(board: chess.Board, raw_moves: str) -> tuple[str, ...]:
    uci_list: list[str] = []
    for tok in raw_moves.strip().split():
        if tok in {"+", "-", "?", "!", "??", "!!", "!?", "?!"}:
            continue
        cleaned = _clean_san_token(tok)
        if not cleaned:
            continue
        try:
            mv = board.parse_san(cleaned)
            uci_list.append(mv.uci())
            continue
        except ValueError:
            pass
        # Fall back to matching raw UCI token if already in LAN/UCI
        try:
            mv = chess.Move.from_uci(cleaned.lower())
            if mv in board.legal_moves:
                uci_list.append(mv.uci())
        except ValueError:
            pass
    return tuple(dict.fromkeys(uci_list))


def parse_epd_line(line: str, category: str = "general", fallback_id: str = "") -> Optional[EpdPosition]:
    """Parse one EPD or 4/6-field FEN line into an EpdPosition."""
    stripped = line.replace("\x00", "").strip()
    if not stripped or stripped.startswith("#"):
        return None

    # Split placement+turn+castling+ep from optional halfmove/fullmove or opcodes
    # Some EPD lines use `fen_4 ; bm ...` without space before `;`
    semi_split = stripped.split(";", 1)
    head_part = semi_split[0].strip()
    toks = head_part.split()
    if len(toks) < 4:
        return None

    # Detect if tokens 4/5 are integers (6-field FEN) vs EPD opcode (e.g. bm/am/id)
    hmc = "0"
    fmv = "1"
    inline_ops = ""
    if len(toks) >= 6 and toks[4].isdigit() and toks[5].isdigit():
        hmc, fmv = toks[4], toks[5]
        if len(toks) > 6:
            inline_ops = " ".join(toks[6:])
    elif len(toks) > 4:
        inline_ops = " ".join(toks[4:])

    fen = f"{toks[0]} {toks[1]} {toks[2]} {toks[3]} {hmc} {fmv}"
    op_str = f"{inline_ops} ; {semi_split[1]}" if len(semi_split) > 1 else inline_ops

    try:
        board = chess.Board(fen)
    except ValueError:
        return None

    best_moves: list[str] = []
    avoid_moves: list[str] = []
    for match in _BM_AM_RE.finditer(op_str):
        opcode, moves_str = match.group(1), match.group(2)
        resolved = _resolve_san_list(board, moves_str)
        if opcode == "bm":
            best_moves.extend(resolved)
        else:
            avoid_moves.extend(resolved)

    id_match = _ID_RE.search(op_str)
    epd_id = (id_match.group(1) or id_match.group(2)).strip() if id_match else fallback_id
    return EpdPosition(
        fen=board.fen(),
        epd_id=epd_id or fallback_id,
        category=category,
        best_moves_uci=tuple(dict.fromkeys(best_moves)),
        avoid_moves_uci=tuple(dict.fromkeys(avoid_moves)),
        raw_line=stripped,
    )


def load_epd_file(path: Path, category: str = "general", limit: Optional[int] = None) -> list[EpdPosition]:
    """Load and parse EPD/FEN lines from disk."""
    positions: list[EpdPosition] = []
    prefix = path.stem
    for idx, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        parsed = parse_epd_line(line, category=category, fallback_id=f"{prefix}.{idx}")
        if parsed is not None:
            positions.append(parsed)
            if limit is not None and len(positions) >= limit:
                break
    return positions


def _sample_even(items: list[EpdPosition], count: Optional[int]) -> list[EpdPosition]:
    if count is None or len(items) <= count:
        return list(items)
    step = len(items) / count
    return [items[int(i * step)] for i in range(count)]


def _has_reachable_piece_counts(fen: str) -> bool:
    board = chess.Board(fen)
    for color in (chess.WHITE, chess.BLACK):
        pawns = len(board.pieces(chess.PAWN, color))
        queens = len(board.pieces(chess.QUEEN, color))
        rooks = len(board.pieces(chess.ROOK, color))
        bishops = len(board.pieces(chess.BISHOP, color))
        knights = len(board.pieces(chess.KNIGHT, color))
        kings = len(board.pieces(chess.KING, color))
        excess = max(0, queens - 1) + max(0, rooks - 2) + max(0, bishops - 2) + max(0, knights - 2)
        if kings != 1 or pawns > 8 or excess > (8 - pawns):
            return False
    return True


def _has_advanced_passed_pawn(fen: str, min_rel_rank: int = 4) -> bool:
    board = chess.Board(fen)
    for sq in board.pieces(chess.PAWN, chess.WHITE):
        rank = chess.square_rank(sq)
        if rank >= min_rel_rank:
            f = chess.square_file(sq)
            blockers = chess.BB_EMPTY
            for bf in range(max(0, f - 1), min(7, f + 1) + 1):
                for br in range(rank + 1, 7):
                    blockers |= chess.BB_SQUARES[chess.square(bf, br)]
            if not (int(board.pieces(chess.PAWN, chess.BLACK)) & blockers):
                return True
    for sq in board.pieces(chess.PAWN, chess.BLACK):
        rank = chess.square_rank(sq)
        rel_rank = 7 - rank
        if rel_rank >= min_rel_rank:
            f = chess.square_file(sq)
            blockers = chess.BB_EMPTY
            for bf in range(max(0, f - 1), min(7, f + 1) + 1):
                for br in range(1, rank):
                    blockers |= chess.BB_SQUARES[chess.square(bf, br)]
            if not (int(board.pieces(chess.PAWN, chess.WHITE)) & blockers):
                return True
    return False


def load_tactical_sacrifices(limit: Optional[int] = None) -> list[EpdPosition]:
    """Load tactical, sacrifice, and forcing suites from ChrisWhittington/Chess-EPDs."""
    sources: Iterable[tuple[Path, str]] = (
        (EPD_DIR / "nolot.epd", "tactical_sacrifices"),
        (EPD_DIR / "kaufman.epd", "tactical_sacrifices"),
        (EPD_DIR / "bratko-kopec.epd", "tactical_sacrifices"),
        (EPD_DIR / "hard-mates-blass-uri.epd", "tactical_sacrifices"),
        (EPD_DIR / "silent-but-deadly.epd", "tactical_sacrifices"),
    )
    all_pos: list[EpdPosition] = []
    for path, cat in sources:
        if path.exists():
            all_pos.extend(load_epd_file(path, category=cat))
    return _sample_even(all_pos, limit)


def load_endgame_passed_pawns(limit: Optional[int] = None) -> list[EpdPosition]:
    """Load passed-pawn, pawn-advancement, and endgame test positions."""
    candidates: list[EpdPosition] = []
    for path in (EPD_DIR / "lct2.epd", EPD_DIR / "fortresses.epd", DATA_DIR / "sts" / "STS1-STS15_LAN_v6.epd"):
        if not path.exists():
            continue
        for pos in load_epd_file(path, category="endgame_passed_pawns"):
            if not _has_reachable_piece_counts(pos.fen):
                continue
            if path.name == "STS1-STS15_LAN_v6.epd":
                is_pawn_theme = ("Advancement" in pos.epd_id) or ("Pawn" in pos.epd_id)
                if not is_pawn_theme and not _has_advanced_passed_pawn(pos.fen, min_rel_rank=4):
                    continue
            candidates.append(pos)
    return _sample_even(candidates, limit)


def load_general_balanced(limit: Optional[int] = None) -> list[EpdPosition]:
    """Load balanced opening and middlegame positions."""
    items: list[EpdPosition] = []
    for path in (DATA_DIR / "hist_diag_openings_500.epd", DATA_DIR / "hist_diag_puzzles_500.epd"):
        if path.exists():
            items.extend(load_epd_file(path, category="general_balanced"))
    return _sample_even(items, limit)
