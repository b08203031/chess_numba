#!/usr/bin/env python3
"""Build zero-leakage v12 raw position dataset (~3.0M positions) for 5,000-node NNUE D8 relabeling.

Combines four complementary, 100% zero-leakage sources with provenance tags stored in gs[5]:
  src=0 (onpol):  ~1.15M quiet positions from organized tournament_analysis/pgns/
                  (v11_hce + nnue_matches + external_engines + v10_hce + hce_redesign_v1_v9)
  src=1 (logs):   ~48k real-world human/online positions from logs/game_eval_*.log
                  (validated legal, not in check, quiet best move, |score|<=1500; wdl=-1.0 sentinel)
  src=2 (pgn1m):  ~1.02M disjoint real high-node engine games from v10_train_pgn1m.bin
  src=3 (epd):    ~800k stratified diverse positions from v10_train_epd9m.bin

Deduplicates internally across all sources (priority: logs > onpol > pgn1m > epd) and removes
any 64-bit signature match against bin_{holdout,val_pgn,val_zuri}_500k.bin (strict 0-leakage).
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import re
import time
from pathlib import Path
import chess
import numpy as np

BIN_DTYPE = np.dtype(
    [("pb", "<u8", (12,)), ("occ", "<u8", (3,)), ("gs", "<u8", (6,)), ("wdl", "<f4")],
    align=False,
)
assert BIN_DTYPE.itemsize == 172

SRC_ONPOL = 0
SRC_LOGS = 1
SRC_PGN1M = 2
SRC_EPD = 3


def pos_sig_u64(pb: np.ndarray, gs: np.ndarray) -> np.ndarray:
    h = np.uint64(0x9E3779B97F4A7C15) * np.ones(len(pb), dtype=np.uint64)
    mults = [
        0xBF58476D1CE4E5B9, 0x94D049BB133111EB, 0xD6E8FEB86659FD93, 0xA0761D6478BD642F,
        0xE7037ED1A0B428DB, 0x8EBC6AF09C88C6E3, 0x589965CC75374CC3, 0x1D8E4E27C47D124F,
        0xEB44ACCAB455D165, 0x8F3F73D5DF1B6C15, 0x2545F4914F6CDD1D, 0x6C62272E07BB0142,
    ]
    with np.errstate(over="ignore"):
        for k in range(12):
            h ^= pb[:, k] * np.uint64(mults[k])
            h ^= h >> np.uint64(27)
        h ^= (gs[:, 0] + (gs[:, 1] << np.uint64(4))) * np.uint64(0x9E3779B97F4A7C15)
    return h


def board_to_bin_row(board: chess.Board, wdl: float, src_tag: int, aux_u64: int = 0) -> tuple:
    pb = np.zeros(12, dtype=np.uint64)
    pb[0] = board.pieces_mask(chess.PAWN, chess.WHITE)
    pb[1] = board.pieces_mask(chess.KNIGHT, chess.WHITE)
    pb[2] = board.pieces_mask(chess.BISHOP, chess.WHITE)
    pb[3] = board.pieces_mask(chess.ROOK, chess.WHITE)
    pb[4] = board.pieces_mask(chess.QUEEN, chess.WHITE)
    pb[5] = board.pieces_mask(chess.KING, chess.WHITE)
    pb[6] = board.pieces_mask(chess.PAWN, chess.BLACK)
    pb[7] = board.pieces_mask(chess.KNIGHT, chess.BLACK)
    pb[8] = board.pieces_mask(chess.BISHOP, chess.BLACK)
    pb[9] = board.pieces_mask(chess.ROOK, chess.BLACK)
    pb[10] = board.pieces_mask(chess.QUEEN, chess.BLACK)
    pb[11] = board.pieces_mask(chess.KING, chess.BLACK)
    occ = np.array(
        [board.occupied_co[chess.WHITE], board.occupied_co[chess.BLACK], board.occupied],
        dtype=np.uint64,
    )
    cr = 0
    if board.has_kingside_castling_rights(chess.WHITE): cr |= 1
    if board.has_queenside_castling_rights(chess.WHITE): cr |= 2
    if board.has_kingside_castling_rights(chess.BLACK): cr |= 4
    if board.has_queenside_castling_rights(chess.BLACK): cr |= 8
    ep = board.ep_square if board.ep_square is not None else 64
    gs = np.array(
        [0 if board.turn == chess.WHITE else 1, cr, ep, min(255, board.halfmove_clock), aux_u64, src_tag],
        dtype=np.uint64,
    )
    return (pb, occ, gs, np.float32(wdl))


def extract_from_pgn_group(
    pgn_paths: list[Path],
    rng: np.random.Generator,
    max_per_game: int,
    label: str,
) -> np.ndarray:
    t0 = time.time()
    rows = []
    games_ok = 0
    move_tok_re = re.compile(r"\{[^}]*\}|\([^)]*\)|\$\d+|\d+\.+")
    for pgn_path in pgn_paths:
        if not pgn_path.is_file():
            continue
        txt = pgn_path.read_text(encoding="utf-8", errors="replace")
        blocks = [b for b in re.split(r"\n\n(?=\[Event )", txt.strip()) if b.strip()]
        for b in blocks:
            mr = re.search(r'\[Result "([^"]+)"\]', b)
            if not mr:
                continue
            res = mr.group(1)
            if res == "1-0":
                wdl = 1.0
            elif res == "0-1":
                wdl = 0.0
            elif res == "1/2-1/2":
                wdl = 0.5
            else:
                continue
            mf = re.search(r'\[FEN "([^"]+)"\]', b)
            try:
                board = chess.Board(mf.group(1)) if mf else chess.Board()
            except Exception:
                continue
            parts = b.split("\n\n", 1)
            if len(parts) < 2:
                continue
            mtxt = move_tok_re.sub(" ", parts[1])
            toks = [t for t in mtxt.split() if t not in ("1-0", "0-1", "1/2-1/2", "*")]
            cand_positions = []
            ply = 0
            for tok in toks:
                try:
                    mv = board.parse_san(tok)
                except Exception:
                    break
                is_cap = board.is_capture(mv) or (mv.promotion is not None)
                if 12 <= ply <= 180 and (not is_cap) and (not board.is_check()) and bin(board.occupied).count("1") >= 5:
                    cand_positions.append((ply, board.copy(stack=False)))
                board.push(mv)
                ply += 1
            if not cand_positions:
                continue
            games_ok += 1
            if len(cand_positions) > max_per_game:
                probs = np.array([1.5 if 55 <= p <= 135 else 1.0 for p, _ in cand_positions], dtype=np.float64)
                probs /= probs.sum()
                pick = rng.choice(len(cand_positions), size=max_per_game, replace=False, p=probs)
                for idx in pick:
                    rows.append(board_to_bin_row(cand_positions[idx][1], wdl, SRC_ONPOL))
            else:
                for _, bd in cand_positions:
                    rows.append(board_to_bin_row(bd, wdl, SRC_ONPOL))
    arr = np.array(rows, dtype=BIN_DTYPE) if rows else np.zeros(0, dtype=BIN_DTYPE)
    print(f"  [{label:18s}] {len(pgn_paths):2d} files, {games_ok:6,d} games -> {len(arr):8,d} quiet pos ({time.time()-t0:.1f}s)", flush=True)
    return arr


def extract_assistant_logs(logs_dir: Path) -> np.ndarray:
    t0 = time.time()
    fen_re = re.compile(r"^FEN:\s*(.+)$")
    depth_re = re.compile(
        r"^Depth:\s*(\d+)\s*\|\s*SelDepth:\s*(\S+)\s*\|\s*Score:\s*([+-]?\d+|M[+-]?\d+|Mate\s*[+-]?\d+|#\S+)\s*(?:cp)?\s*\|\s*Time:\s*(\d+)\s*ms\s*\|\s*Nodes:\s*(\d+)\s*\|\s*NPS:\s*(\d+)\s*\|\s*Best Move:\s*(\S+)"
    )
    best_re = re.compile(r"^\[Best Move Chosen\]:\s*(\S+)")

    best_rec = {}
    for lf in sorted(logs_dir.glob("game_eval_*.log")):
        cur_fen = None
        last_info = None
        chosen = None

        def flush():
            if not cur_fen or not last_info:
                return
            d, sc_str, nodes, bm = last_info
            if not re.fullmatch(r"[+-]?\d+", sc_str):
                return
            sc = int(sc_str)
            parts = cur_fen.split()
            fkey = " ".join(parts[:4]) if len(parts) >= 4 else cur_fen
            prev = best_rec.get(fkey)
            if prev is None or nodes > prev[0]:
                best_rec[fkey] = (nodes, d, sc, chosen or bm, cur_fen)

        with open(lf, "r", encoding="utf-8", errors="replace") as f:
            for line in f:
                s = line.strip()
                if "分析盤面" in s:
                    flush()
                    cur_fen = None
                    last_info = None
                    chosen = None
                    continue
                m = fen_re.match(s)
                if m:
                    cur_fen = m.group(1).strip()
                    continue
                m = depth_re.match(s)
                if m:
                    last_info = (int(m.group(1)), m.group(3), int(m.group(5)), m.group(7))
                    continue
                m = best_re.match(s)
                if m:
                    chosen = m.group(1)
            flush()

    rows = []
    for nodes, d, sc_stm, bm, full_fen in best_rec.values():
        if abs(sc_stm) > 1500:
            continue
        try:
            board = chess.Board(full_fen)
        except Exception:
            continue
        if not board.is_valid() or board.is_check():
            continue
        if bin(board.occupied).count("1") < 6:
            continue
        try:
            mv = chess.Move.from_uci(bm)
            if mv not in board.legal_moves or board.is_capture(mv) or mv.promotion is not None:
                continue
        except Exception:
            continue
        sc_white = sc_stm if board.turn == chess.WHITE else -sc_stm
        sc_clamped = max(-30000, min(30000, sc_white))
        aux = (min(255, d) << 16) | ((sc_clamped + 32768) & 0xFFFF)
        # wdl = -1.0f sentinel indicates no game outcome (trainer uses pure NNUE D8 label!)
        rows.append(board_to_bin_row(board, -1.0, SRC_LOGS, aux_u64=aux))

    arr = np.array(rows, dtype=BIN_DTYPE) if rows else np.zeros(0, dtype=BIN_DTYPE)
    print(f"  [assistant_logs    ] parsed {len(best_rec):6,d} unique -> {len(arr):8,d} clean quiet pos ({time.time()-t0:.1f}s)", flush=True)
    return arr


def dedup_and_filter(arr: np.ndarray, forbidden: set[int] | np.ndarray, seen: set[int], label: str) -> np.ndarray:
    if len(arr) == 0:
        return arr
    sigs = pos_sig_u64(arr["pb"], arr["gs"])
    keep = np.zeros(len(arr), dtype=bool)
    forb_set = forbidden if isinstance(forbidden, set) else set(forbidden.tolist())
    for i, s in enumerate(sigs.tolist()):
        if s not in forb_set and s not in seen:
            seen.add(s)
            keep[i] = True
    out = arr[keep]
    print(f"  [dedup:{label:12s}] {len(arr):9,d} -> {len(out):9,d} unique 0-leak rows", flush=True)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--scratch-dir", type=Path, required=True)
    ap.add_argument("--pgns-dir", type=Path, default=Path("tournament_analysis/pgns"))
    ap.add_argument("--logs-dir", type=Path, default=Path("logs"))
    ap.add_argument("--epd-n", type=int, default=800_000)
    ap.add_argument("--seed", type=int, default=20261231)
    args = ap.parse_args()

    t0 = time.time()
    rng = np.random.default_rng(args.seed)
    sd = args.scratch_dir

    # Load forbidden validation signatures (holdout + val_pgn + val_zuri) for strict 0-leakage!
    forb_list = []
    for name in ("bin_holdout_500k.bin", "bin_val_pgn_500k.bin", "bin_val_zuri_500k.bin"):
        p = sd / name
        if p.is_file():
            a = np.fromfile(p, dtype=BIN_DTYPE)
            forb_list.append(pos_sig_u64(a["pb"], a["gs"]))
            del a
    forb_set = set(np.unique(np.concatenate(forb_list)).tolist()) if forb_list else set()
    print(f"[leakage-guard] {len(forb_set):,} unique validation signatures loaded", flush=True)

    seen: set[int] = set()

    # 1. Assistant real-world deep-search logs (highest diversity, priority 1)
    logs_arr = extract_assistant_logs(args.logs_dir)
    logs_arr = dedup_and_filter(logs_arr, forb_set, seen, "logs")

    # 2. Organized on-policy & external PGNs (priority 2: v11 > nnue > external > v10 > v1-v9)
    pgn_groups = [
        ("v11_hce", sorted((args.pgns_dir / "v11_hce").glob("*.pgn")), 36),
        ("nnue_matches", sorted((args.pgns_dir / "nnue_matches").glob("*.pgn")), 44),
        ("external_engines", sorted((args.pgns_dir / "external_engines").glob("*.pgn")), 36),
        ("v10_hce", sorted((args.pgns_dir / "v10_hce").glob("*.pgn")), 32),
        ("hce_redesign_v1_v9", sorted((args.pgns_dir / "hce_redesign_v1_v9").glob("*.pgn")), 24),
    ]
    onpol_chunks = []
    for gname, plist, mpg in pgn_groups:
        chunk = extract_from_pgn_group(plist, rng, max_per_game=mpg, label=gname)
        chunk = dedup_and_filter(chunk, forb_set, seen, gname)
        if len(chunk):
            onpol_chunks.append(chunk)
    onpol_arr = np.concatenate(onpol_chunks) if onpol_chunks else np.zeros(0, dtype=BIN_DTYPE)
    print(f"[onpol total] {len(onpol_arr):,} unique 0-leak quiet positions", flush=True)

    # 3. Disjoint real-game v10_train_pgn1m.bin (priority 3)
    pgn1m = np.fromfile(sd / "v10_train_pgn1m.bin", dtype=BIN_DTYPE)
    pgn1m["gs"][:, 5] = SRC_PGN1M
    pgn1m = dedup_and_filter(pgn1m, forb_set, seen, "pgn1m")

    # 4. Stratified sample from v10_train_epd9m.bin (priority 4)
    epd_mm = np.memmap(sd / "v10_train_epd9m.bin", dtype=BIN_DTYPE, mode="r")
    pick_epd = np.sort(rng.choice(len(epd_mm), size=min(args.epd_n + 40_000, len(epd_mm)), replace=False))
    epd_sub = np.array(epd_mm[pick_epd], dtype=BIN_DTYPE)
    del epd_mm
    epd_sub["gs"][:, 5] = SRC_EPD
    epd_sub = dedup_and_filter(epd_sub, forb_set, seen, "epd")
    if len(epd_sub) > args.epd_n:
        epd_sub = epd_sub[: args.epd_n]

    # Merge and SHUFFLE cleanly (source tags are preserved in gs[:, 5], so relabeler ETA & SGD are balanced!)
    parts = [logs_arr, onpol_arr, pgn1m, epd_sub]
    total = sum(len(a) for a in parts)
    out_path = sd / "v12_raw_train.bin"
    merged = np.empty(total, dtype=BIN_DTYPE)
    off = 0
    for nm, a in [("logs", logs_arr), ("onpol", onpol_arr), ("pgn1m", pgn1m), ("epd", epd_sub)]:
        merged[off : off + len(a)] = a
        print(f"  [merge] {nm:8s}: {len(a):9,d} ({100.0*len(a)/total:5.2f}%)", flush=True)
        off += len(a)
    perm = rng.permutation(total)
    merged[perm].tofile(out_path)
    print(f"[done] total v12_raw_train={total:,} -> {out_path} ({out_path.stat().st_size/1e6:.1f} MB) in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
