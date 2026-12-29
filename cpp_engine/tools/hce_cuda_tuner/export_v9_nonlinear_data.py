#!/usr/bin/env python3
"""Export zero-leakage real-game & on-policy v5b positions for v9 non-linear HCE tuning.

Produces two BinPos (172-byte) files in --out-dir:
  1. v9_train_real.bin : ~420k real high-node game positions (disjoint from bin_val_pgn_500k.bin
     + on-policy v5b self-play positions from tournament_analysis PGNs).
  2. v9_rank_mg.bin    : 45k middlegame positions (disjoint from both v9_train_real and
     bin_val_pgn_500k.bin) for MultiPV=4 deep-NNUE move-ranking distillation (40k train + 5k val).
"""
from __future__ import annotations

import argparse
import io
import re
import time
from pathlib import Path

import chess
import chess.pgn
import numpy as np

BIN_DTYPE = np.dtype(
    [
        ("pb", "<u8", (12,)),
        ("occ", "<u8", (3,)),
        ("gs", "<u8", (6,)),
        ("wdl", "<f4"),
    ],
    align=False,
)
assert BIN_DTYPE.itemsize == 172


def board_to_binpos(board: chess.Board, wdl: float) -> np.ndarray:
    row = np.zeros(1, dtype=BIN_DTYPE)
    pb = row["pb"][0]
    for pt_idx, pt in enumerate((chess.PAWN, chess.KNIGHT, chess.BISHOP, chess.ROOK, chess.QUEEN, chess.KING)):
        pb[pt_idx] = np.uint64(int(board.pieces_mask(pt, chess.WHITE)))
        pb[pt_idx + 6] = np.uint64(int(board.pieces_mask(pt, chess.BLACK)))
    w_occ = np.uint64(int(board.occupied_co[chess.WHITE]))
    b_occ = np.uint64(int(board.occupied_co[chess.BLACK]))
    row["occ"][0, 0] = w_occ
    row["occ"][0, 1] = b_occ
    row["occ"][0, 2] = w_occ | b_occ
    cr = 0
    if board.has_kingside_castling_rights(chess.WHITE): cr |= 1
    if board.has_queenside_castling_rights(chess.WHITE): cr |= 2
    if board.has_kingside_castling_rights(chess.BLACK): cr |= 4
    if board.has_queenside_castling_rights(chess.BLACK): cr |= 8
    ep = board.ep_square if board.ep_square is not None else 64
    row["gs"][0, 0] = 0 if board.turn == chess.WHITE else 1
    row["gs"][0, 1] = cr
    row["gs"][0, 2] = ep
    row["gs"][0, 3] = min(255, board.halfmove_clock)
    row["wdl"][0] = np.float32(wdl)
    return row[0]


def pos_sig_u64(pb: np.ndarray, gs: np.ndarray) -> np.ndarray:
    """Fast deterministic 64-bit signature of (piece_bbs[0..11], side, castling) for exact dedup."""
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


def sample_on_policy_pgns(pgn_paths: list[Path], max_pos: int, seed: int = 20261229) -> np.ndarray:
    rng = np.random.default_rng(seed)
    rows = []
    t0 = time.time()
    for p in pgn_paths:
        if not p.exists():
            continue
        with p.open("r", encoding="utf-8", errors="replace") as f:
            while len(rows) < max_pos * 2:
                game = chess.pgn.read_game(f)
                if game is None:
                    break
                res = game.headers.get("Result", "*")
                if res == "1-0": wdl = 1.0
                elif res == "0-1": wdl = 0.0
                elif res == "1/2-1/2": wdl = 0.5
                else: continue
                board = game.board()
                ply = 0
                for node in game.mainline():
                    board.push(node.move)
                    ply += 1
                    if ply < 8 or ply > 160:
                        continue
                    if board.is_check() or board.is_game_over():
                        continue
                    # Skip already completely decided blowout plies
                    cm = node.comment or ""
                    me = re.search(r"eval=([+-]?\d+\.\d+)", cm)
                    if me and abs(float(me.group(1))) > 6.5:
                        continue
                    # Sample every ~3rd ply to reduce autocorrelation
                    if (ply % 3) != 0:
                        continue
                    rows.append(board_to_binpos(board, wdl))
    if not rows:
        return np.empty(0, dtype=BIN_DTYPE)
    arr = np.array(rows, dtype=BIN_DTYPE)
    if len(arr) > max_pos:
        sel = rng.choice(len(arr), size=max_pos, replace=False)
        arr = arr[sel]
    print(f"[on-policy] Sampled {len(arr):,} quiet v5b/v8b self-play positions in {time.time()-t0:.1f}s")
    return arr


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--val-pgn-bin", type=Path, required=True)
    ap.add_argument("--val-pgn-npz", type=Path, default=Path("tuner/data/hce/val_pgn.npz"))
    ap.add_argument("--train-pgn-n", type=int, default=350_000)
    ap.add_argument("--on-policy-n", type=int, default=70_000)
    ap.add_argument("--rank-mg-n", type=int, default=45_000)
    ap.add_argument("--seed", type=int, default=20261229)
    args = ap.parse_args()

    t0 = time.time()
    # 1. Compute exact signatures of held-out bin_val_pgn_500k.bin (zero leakage!)
    val_bin = np.fromfile(args.val_pgn_bin, dtype=BIN_DTYPE)
    val_sigs = np.unique(pos_sig_u64(val_bin["pb"], val_bin["gs"]))
    print(f"[dedup] Loaded {len(val_bin):,} held-out val_pgn rows ({len(val_sigs):,} unique sigs)")

    # 2. Load full val_pgn.npz and exclude ALL held-out rows
    d = np.load(args.val_pgn_npz)
    pb_all = d["piece_bbs"]
    occ_all = d["occupancy_bbs"]
    gs_all = d["game_states"]
    wdl_all = d["results"].astype(np.float32)
    sigs_all = pos_sig_u64(pb_all, gs_all)
    is_fresh = ~np.isin(sigs_all, val_sigs)
    fresh_idx = np.nonzero(is_fresh)[0]
    print(f"[val_pgn.npz] {len(fresh_idx):,} / {len(wdl_all):,} 100% disjoint real-game rows available ({time.time()-t0:.1f}s)")

    # 3. Identify middlegame-rich rows (both sides have Queen OR total non-pawn pieces >= 6) for Move-Ranking
    pb_f = pb_all[fresh_idx]
    has_both_q = (pb_f[:, 4] != 0) & (pb_f[:, 10] != 0)
    # Count popcount roughly via queen+rook presence (both sides have Q or at least 2 heavy pieces)
    has_heavy = ((pb_f[:, 4] != 0) | (pb_f[:, 3] != 0)) & ((pb_f[:, 10] != 0) | (pb_f[:, 9] != 0))
    mg_local = np.nonzero(has_both_q | has_heavy)[0]

    rng = np.random.default_rng(args.seed)
    # Draw disjoint ranking positions first
    rank_local = rng.choice(mg_local, size=min(args.rank_mg_n, len(mg_local)), replace=False)
    rank_idx = fresh_idx[rank_local]
    rank_mask = np.zeros(len(fresh_idx), dtype=bool)
    rank_mask[rank_local] = True
    rem_idx = fresh_idx[~rank_mask]

    # Bias train draw slightly toward middlegames (50% MG/heavy + 50% all remaining) for strong KING_DANGER/THREAT/SPACE coverage
    rem_pb = pb_all[rem_idx]
    rem_mg = np.nonzero((rem_pb[:, 4] != 0) | (rem_pb[:, 10] != 0))[0]
    n_mg = min(args.train_pgn_n // 2, len(rem_mg))
    mg_pick = rng.choice(rem_mg, size=n_mg, replace=False)
    mg_used = np.zeros(len(rem_idx), dtype=bool)
    mg_used[mg_pick] = True
    other_pool = np.nonzero(~mg_used)[0]
    n_other = min(args.train_pgn_n - n_mg, len(other_pool))
    other_pick = rng.choice(other_pool, size=n_other, replace=False)
    tr_idx = np.sort(rem_idx[np.concatenate([mg_pick, other_pick])])

    tr_pgn = np.empty(len(tr_idx), dtype=BIN_DTYPE)
    tr_pgn["pb"] = pb_all[tr_idx]
    tr_pgn["occ"] = occ_all[tr_idx]
    tr_pgn["gs"] = gs_all[tr_idx]
    tr_pgn["wdl"] = wdl_all[tr_idx]

    # 4. Sample on-policy v5b/v8b self-play positions from our own high-node PGNs
    on_pol = sample_on_policy_pgns([
        Path("tournament_analysis/new_vs_old_hce_v5b_n100k.pgn"),
        Path("tournament_analysis/v8b_vs_v5b_n200k.pgn"),
        Path("tournament_analysis/v6_p1only_vs_v5b_n200k.pgn"),
    ], max_pos=args.on_policy_n, seed=args.seed + 1)

    tr_all = np.concatenate([tr_pgn, on_pol]) if len(on_pol) > 0 else tr_pgn
    rng.shuffle(tr_all)
    tr_out = args.out_dir / "v9_train_real.bin"
    tr_all.tofile(tr_out)
    print(f"[export] v9_train_real: {len(tr_all):,} positions ({len(tr_pgn):,} disjoint val_pgn + {len(on_pol):,} on-policy) -> {tr_out}")

    rk_arr = np.empty(len(rank_idx), dtype=BIN_DTYPE)
    rk_arr["pb"] = pb_all[rank_idx]
    rk_arr["occ"] = occ_all[rank_idx]
    rk_arr["gs"] = gs_all[rank_idx]
    rk_arr["wdl"] = wdl_all[rank_idx]
    rng.shuffle(rk_arr)
    rk_out = args.out_dir / "v9_rank_mg.bin"
    rk_arr.tofile(rk_out)
    print(f"[export] v9_rank_mg   : {len(rk_arr):,} middlegame ranking positions -> {rk_out} (total {time.time()-t0:.1f}s)")


if __name__ == "__main__":
    main()
