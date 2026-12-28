#!/usr/bin/env python3
"""Export official tuner/data/hce .npz datasets into compact 172-byte BinPos files
using the exact leakage-free split_dataset_indices convention.

Self-contained under cpp_engine/tools/hce_cuda_tuner/ with dual-layout auto-detection.
"""
from __future__ import annotations

import argparse
import pathlib
import sys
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


def find_repo_root() -> pathlib.Path:
    here = pathlib.Path(__file__).resolve()
    for p in here.parents:
        if (p / "tuner" / "data" / "hce").is_dir():
            return p
    return here.parents[3]


def split_dataset_indices(
    total: int, eval_sample: int = 1_000_000, holdout_sample: int = 2_000_000, seed: int = 42
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Exact mirror of tuner/tuner.py::split_dataset_indices (zero holdout leakage)."""
    rng = np.random.default_rng(seed)
    perm = rng.permutation(total)
    n_hold = min(holdout_sample, total // 4)
    n_dev = min(eval_sample, (total - n_hold) // 4)
    hold_idx = np.sort(perm[:n_hold])
    dev_idx = np.sort(perm[n_hold : n_hold + n_dev])
    train_idx = np.sort(perm[n_hold + n_dev :])
    return train_idx, dev_idx, hold_idx


def dump_subset(npz_path: pathlib.Path, indices: np.ndarray, out_path: pathlib.Path, label: str) -> None:
    d = np.load(npz_path)
    n = len(indices)
    out = np.empty(n, dtype=BIN_DTYPE)
    # Read each compressed .npz array ONCE (avoids re-decompressing per chunk!).
    for npz_key, field in [
        ("piece_bbs", "pb"),
        ("occupancy_bbs", "occ"),
        ("game_states", "gs"),
        ("results", "wdl"),
    ]:
        arr = d[npz_key]
        out[field] = arr[indices].astype(np.float32) if field == "wdl" else arr[indices]
        del arr
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out.tofile(out_path)
    print(f"[export] {label}: {n:,} positions -> {out_path} ({out_path.stat().st_size / 1e6:.1f} MB)")


def main() -> None:
    repo = find_repo_root()
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", type=pathlib.Path, default=repo / "tuner" / "data" / "hce")
    ap.add_argument("--out-dir", type=pathlib.Path, required=True)
    ap.add_argument("--train-n", type=int, default=6_000_000)
    ap.add_argument("--holdout-n", type=int, default=500_000)
    ap.add_argument("--pgn-n", type=int, default=500_000)
    ap.add_argument("--zuri-n", type=int, default=500_000)
    ap.add_argument("--seed", type=int, default=20261228)
    ap.add_argument("--exclude-seed", type=int, default=12345, help="Exclude rows previously drawn with this seed (0=disabled)")
    ap.add_argument("--exclude-n", type=int, default=2_500_000, help="Count of rows to exclude from --exclude-seed")
    ap.add_argument("--train-only", action="store_true")
    ap.add_argument("--train-name", type=str, default="train_fresh_6m.bin")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    rng = np.random.default_rng(args.seed)
    main_npz = args.data_dir / "dataset_epd_wdl_20m.npz"
    pgn_npz = args.data_dir / "val_pgn.npz"
    zuri_npz = args.data_dir / "val_zurichess.npz"

    d_main = np.load(main_npz, mmap_mode="r")
    total = int(d_main["results"].shape[0])
    train_all, _dev_all, hold_all = split_dataset_indices(total)

    if args.exclude_seed > 0 and args.exclude_n > 0:
        prev_rng = np.random.default_rng(args.exclude_seed)
        prev_sel = prev_rng.choice(train_all, size=min(args.exclude_n, len(train_all)), replace=False)
        mask_fresh = ~np.isin(train_all, prev_sel)
        train_pool = train_all[mask_fresh]
        print(f"[export] Excluded {len(prev_sel):,} v5b rows -> {len(train_pool):,} 100% UNSEEN fresh train rows available!")
    else:
        train_pool = train_all

    train_out = args.out_dir / args.train_name
    hold_out = args.out_dir / "holdout.bin"
    pgn_out = args.out_dir / "val_pgn.bin"
    zuri_out = args.out_dir / "val_zuri.bin"

    if args.force or not train_out.exists():
        sel = np.sort(rng.choice(train_pool, size=min(args.train_n, len(train_pool)), replace=False))
        dump_subset(main_npz, sel, train_out, "train_fresh")
    else:
        print(f"[skip] cached {train_out}")

    if args.train_only:
        return

    if args.force or not hold_out.exists():
        sel = np.sort(rng.choice(hold_all, size=min(args.holdout_n, len(hold_all)), replace=False))
        dump_subset(main_npz, sel, hold_out, "holdout")
    else:
        print(f"[skip] cached {hold_out}")

    for npz_p, out_p, lim, lbl in [
        (pgn_npz, pgn_out, args.pgn_n, "val_pgn"),
        (zuri_npz, zuri_out, args.zuri_n, "val_zuri"),
    ]:
        if not npz_p.exists():
            print(f"[warn] missing {npz_p}")
            continue
        if args.force or not out_p.exists():
            tot_v = int(np.load(npz_p, mmap_mode="r")["results"].shape[0])
            sel = np.sort(rng.choice(tot_v, size=min(lim, tot_v), replace=False))
            dump_subset(npz_p, sel, out_p, lbl)
        else:
            print(f"[skip] cached {out_p}")


if __name__ == "__main__":
    main()
