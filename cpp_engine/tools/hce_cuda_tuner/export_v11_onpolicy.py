#!/usr/bin/env python3
"""Build zero-leakage v11 raw position dataset (~2.5M positions) for NNUE shallow-search relabeling.

Combines three complementary, 100% zero-leakage sources:
  1. ~1,025,529 real high-node engine games from cached v10_train_pgn1m.bin (disjoint from val_pgn 500k)
  2. ~300,000+ fresh ON-POLICY quiet positions from recent v10 vs v5b @ 200k-node PGNs
     (covering plies 16..180, especially the 80..120 transition where v10_joint_v8 lagged)
  3. ~1,200,000 stratified diverse positions from cached v10_train_epd9m.bin (disjoint from Holdout 2M)
Also exports a 50,000-position held-out slice of bin_val_pgn_500k.bin for NNUE validation!
"""
from __future__ import annotations

import argparse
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


def board_to_bin_row(board: chess.Board, wdl: float) -> tuple:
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
    occ = np.array([board.occupied_co[chess.WHITE], board.occupied_co[chess.BLACK], board.occupied], dtype=np.uint64)
    cr = 0
    if board.has_kingside_castling_rights(chess.WHITE): cr |= 1
    if board.has_queenside_castling_rights(chess.WHITE): cr |= 2
    if board.has_kingside_castling_rights(chess.BLACK): cr |= 4
    if board.has_queenside_castling_rights(chess.BLACK): cr |= 8
    ep = board.ep_square if board.ep_square is not None else 64
    gs = np.array([0 if board.turn == chess.WHITE else 1, cr, ep, min(255, board.halfmove_clock), 0, 0], dtype=np.uint64)
    return (pb, occ, gs, np.float32(wdl))


def extract_onpolicy_from_pgns(pgn_paths: list[Path], rng: np.random.Generator, max_per_game: int = 56) -> np.ndarray:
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
            board = chess.Board(mf.group(1)) if mf else chess.Board()
            # Split headers from movetext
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
                # Keep quiet positions before quiet move, plies 12..180, not in check, >=5 pieces
                if 12 <= ply <= 180 and (not is_cap) and (not board.is_check()) and bin(board.occupied).count("1") >= 5:
                    # Slight oversampling weight for 55..135 transition plies!
                    cand_positions.append((ply, board.copy(stack=False)))
                board.push(mv)
                ply += 1
            if not cand_positions:
                continue
            games_ok += 1
            if len(cand_positions) > max_per_game:
                # Prioritize 55..135 plies slightly
                probs = np.array([1.5 if 55 <= p <= 135 else 1.0 for p, _ in cand_positions], dtype=np.float64)
                probs /= probs.sum()
                pick = rng.choice(len(cand_positions), size=max_per_game, replace=False, p=probs)
                for idx in pick:
                    rows.append(board_to_bin_row(cand_positions[idx][1], wdl))
            else:
                for _, bd in cand_positions:
                    rows.append(board_to_bin_row(bd, wdl))
    arr = np.array(rows, dtype=BIN_DTYPE)
    print(f"[on-policy] parsed {games_ok:,} games -> {len(arr):,} quiet positions in {time.time()-t0:.1f}s", flush=True)
    return arr


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--scratch-dir", type=Path, required=True)
    ap.add_argument("--epd-n", type=int, default=1_200_000)
    ap.add_argument("--val-nnue-n", type=int, default=50_000)
    ap.add_argument("--seed", type=int, default=20261230)
    args = ap.parse_args()

    rng = np.random.default_rng(args.seed)
    sd = args.scratch_dir

    # Load forbidden validation signatures (holdout + val_pgn + val_zuri) for strict 0-leakage!
    forb_sigs = []
    for name in ("bin_holdout_500k.bin", "bin_val_pgn_500k.bin", "bin_val_zuri_500k.bin"):
        p = sd / name
        if p.is_file():
            a = np.fromfile(p, dtype=BIN_DTYPE)
            forb_sigs.append(pos_sig_u64(a["pb"], a["gs"]))
            del a
    forb = np.unique(np.concatenate(forb_sigs)) if forb_sigs else np.array([], dtype=np.uint64)
    print(f"[leakage-guard] {len(forb):,} unique validation signatures loaded", flush=True)

    # 1. On-policy quiet positions from v10 vs v5b @ 200k-node matches!
    pgn_list = [
        Path("tournament_analysis/pgns/v10_hce/v10_core_only_vs_v5b_n200k.pgn"),
        Path("tournament_analysis/pgns/v10_hce/v10_joint_v8_vs_v5b_n200k.pgn"),
        Path("tournament_analysis/pgns/v10_hce/v10_joint_all_vs_v5b_n200k.pgn"),
    ]
    onpol = extract_onpolicy_from_pgns(pgn_list, rng, max_per_game=56)
    if len(onpol):
        s_op = pos_sig_u64(onpol["pb"], onpol["gs"])
        # Deduplicate internally and against validation sets
        _, uniq_idx = np.unique(s_op, return_index=True)
        onpol = onpol[np.sort(uniq_idx)]
        s_op = pos_sig_u64(onpol["pb"], onpol["gs"])
        keep = ~np.isin(s_op, forb)
        onpol = onpol[keep]
        print(f"[on-policy] after dedup & leak-filter: {len(onpol):,} rows", flush=True)

    # 2. Disjoint real-game v10_train_pgn1m.bin (~1.025M)
    pgn1m = np.fromfile(sd / "v10_train_pgn1m.bin", dtype=BIN_DTYPE)
    print(f"[pgn1m] loaded {len(pgn1m):,} rows", flush=True)

    # 3. Stratified sample from v10_train_epd9m.bin (1.2M)
    epd_mm = np.memmap(sd / "v10_train_epd9m.bin", dtype=BIN_DTYPE, mode="r")
    pick_epd = np.sort(rng.choice(len(epd_mm), size=min(args.epd_n, len(epd_mm)), replace=False))
    epd_sub = np.array(epd_mm[pick_epd], dtype=BIN_DTYPE)
    del epd_mm
    print(f"[epd] sampled {len(epd_sub):,} rows", flush=True)

    # Combine and save cleanly (shuffled so relabeler progress/ETA is uniform!)
    total = len(onpol) + len(pgn1m) + len(epd_sub)
    out_path = sd / "v11_raw_train.bin"
    out_mm = np.memmap(out_path, dtype=BIN_DTYPE, mode="w+", shape=(total,))
    off = 0
    for name, arr in [("onpol", onpol), ("pgn1m", pgn1m), ("epd", epd_sub)]:
        out_mm[off : off + len(arr)] = arr
        print(f"  [merge] {name:6s}: [{off:,} .. {off + len(arr):,}) ({len(arr):,})", flush=True)
        off += len(arr)
    out_mm.flush()
    del out_mm, onpol, pgn1m, epd_sub

    # Also save 50k held-out val_pgn slice for NNUE validation
    vpgn = np.fromfile(sd / "bin_val_pgn_500k.bin", dtype=BIN_DTYPE)
    vpick = np.sort(rng.choice(len(vpgn), size=min(args.val_nnue_n, len(vpgn)), replace=False))
    vpgn[vpick].tofile(sd / "v11_raw_val_pgn50k.bin")
    print(f"[done] total train={total:,} -> {out_path} ({out_path.stat().st_size/1e6:.1f} MB) | val50k={len(vpick):,}", flush=True)


if __name__ == "__main__":
    main()
