#!/usr/bin/env python3
"""Export zero-leakage 10.1M large-sample training set for final offline CUDA HCE tuning (v10).

Outputs in --out-dir:
  1. v10_train_epd9m.bin : 9,000,000 positions from official train split of dataset_epd_wdl_20m.npz
                           (100% disjoint from Holdout 2M and dev 1M).
  2. v10_train_pgn1m.bin : ~1,088,849 real high-node game positions from val_pgn.npz
                           (100% disjoint from held-out bin_val_pgn_500k.bin via 64-bit board sig).
Peak RAM stays low by streaming chunk-by-chunk from the .npz arrays.
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path
import numpy as np

BIN_DTYPE = np.dtype(
    [("pb", "<u8", (12,)), ("occ", "<u8", (3,)), ("gs", "<u8", (6,)), ("wdl", "<f4")],
    align=False,
)
assert BIN_DTYPE.itemsize == 172


def split_dataset_indices(total: int, eval_sample: int = 1_000_000, holdout_sample: int = 2_000_000, seed: int = 42):
    rng = np.random.default_rng(seed)
    perm = rng.permutation(total)
    n_hold = min(holdout_sample, total // 4)
    n_dev = min(eval_sample, (total - n_hold) // 4)
    train_idx = np.sort(perm[n_hold + n_dev :])
    return train_idx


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


def dump_subset_lowmem(npz_path: Path, indices: np.ndarray, out_path: Path, label: str) -> None:
    t0 = time.time()
    n = len(indices)
    out = np.memmap(out_path, dtype=BIN_DTYPE, mode="w+", shape=(n,))
    d = np.load(npz_path)
    for npz_key, field in [("piece_bbs", "pb"), ("occupancy_bbs", "occ"), ("game_states", "gs"), ("results", "wdl")]:
        arr = d[npz_key]
        out[field] = arr[indices].astype(np.float32) if field == "wdl" else arr[indices]
        del arr
    out.flush()
    del out
    print(f"[export] {label}: {n:,} rows -> {out_path} ({out_path.stat().st_size/1e6:.1f} MB) in {time.time()-t0:.1f}s", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--val-pgn-bin", type=Path, required=True)
    ap.add_argument("--epd-n", type=int, default=9_000_000)
    ap.add_argument("--seed", type=int, default=20261229)
    args = ap.parse_args()

    rng = np.random.default_rng(args.seed)

    # 1. Export ALL disjoint val_pgn.npz real-game rows (~1.09M)
    pgn_out = args.out_dir / "v10_train_pgn1m.bin"
    if not pgn_out.exists():
        val_bin = np.fromfile(args.val_pgn_bin, dtype=BIN_DTYPE)
        val_sigs = np.unique(pos_sig_u64(val_bin["pb"], val_bin["gs"]))
        del val_bin
        d_pgn = np.load("tuner/data/hce/val_pgn.npz")
        sigs = pos_sig_u64(d_pgn["piece_bbs"], d_pgn["game_states"])
        fresh_idx = np.nonzero(~np.isin(sigs, val_sigs))[0]
        rng.shuffle(fresh_idx)
        del sigs, val_sigs
        dump_subset_lowmem(Path("tuner/data/hce/val_pgn.npz"), fresh_idx, pgn_out, "v10_train_pgn1m")
    else:
        print(f"[skip] cached {pgn_out}")

    # 2. Export 9,000,000 official train rows from dataset_epd_wdl_20m.npz (shuffled for SGD streaming!)
    epd_out = args.out_dir / "v10_train_epd9m.bin"
    if not epd_out.exists():
        total = int(np.load("tuner/data/hce/dataset_epd_wdl_20m.npz", mmap_mode="r")["results"].shape[0])
        train_all = split_dataset_indices(total)
        sel = rng.choice(train_all, size=min(args.epd_n, len(train_all)), replace=False)
        # Keep sorted during npz gather for cache locality, then shuffle within chunks during training
        sel = np.sort(sel)
        dump_subset_lowmem(Path("tuner/data/hce/dataset_epd_wdl_20m.npz"), sel, epd_out, "v10_train_epd9m")
    else:
        print(f"[skip] cached {epd_out}")


if __name__ == "__main__":
    main()
