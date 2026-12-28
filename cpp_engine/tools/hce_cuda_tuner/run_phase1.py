#!/usr/bin/env python3
"""One-command Phase-1 CUDA Linear Fine-Tuning Pipeline for Official C++ HCE.

Usage (from repo root or cpp_engine/):
  python -u cpp_engine/tools/hce_cuda_tuner/run_phase1.py --work-dir <cache_dir>
"""
from __future__ import annotations

import argparse
import os
import pathlib
import shutil
import subprocess
import sys


def find_gxx() -> str:
    winlibs = pathlib.Path("C:/mingw_portable/mingw64/bin/g++.exe")
    if winlibs.exists():
        return str(winlibs)
    gxx = shutil.which("g++")
    if not gxx:
        raise RuntimeError("g++ not found (install WinLibs MinGW-w64 or g++)")
    return gxx


def find_nnue(cpp_dir: pathlib.Path) -> str:
    for cand in [
        cpp_dir / "net.nnue",
        cpp_dir.parent / "chess_engine" / "nnue" / "weights" / "net.nnue",
    ]:
        if cand.exists():
            return str(cand)
    return "none"


def main() -> None:
    here = pathlib.Path(__file__).resolve().parent
    cpp_dir = here.parents[1]
    src_dir = cpp_dir / "src"

    ap = argparse.ArgumentParser()
    ap.add_argument("--work-dir", type=pathlib.Path, required=True, help="Directory for cached .bin and extracted features")
    ap.add_argument("--data-dir", type=pathlib.Path, default=None, help="Path to tuner/data/hce (auto-detected if omitted)")
    ap.add_argument("--threads", type=int, default=min(12, os.cpu_count() or 8))
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--only-config", type=str, default="")
    ap.add_argument("--skip-extract", action="store_true")
    args = ap.parse_args()

    args.work_dir.mkdir(parents=True, exist_ok=True)
    exe_name = "extract_features.exe" if os.name == "nt" else "extract_features"
    ext_exe = here / exe_name

    # 1. Build extract_features if missing or older than sources
    src_files = [
        here / "extract_features.cpp",
        src_dir / "bitboard.cpp",
        src_dir / "position.cpp",
        src_dir / "movegen.cpp",
        src_dir / "see.cpp",
        src_dir / "pawns.cpp",
        src_dir / "material.cpp",
        src_dir / "endgame.cpp",
        src_dir / "eval.cpp",
        src_dir / "nnue.cpp",
        src_dir / "tt.cpp",
        src_dir / "heuristics.cpp",
        src_dir / "search.cpp",
    ]
    hdr_files = list(src_dir.glob("*.h"))
    newest_src = max(p.stat().st_mtime for p in src_files + hdr_files)
    if not ext_exe.exists() or ext_exe.stat().st_mtime < newest_src:
        gxx = find_gxx()
        env = os.environ.copy()
        if os.name == "nt" and pathlib.Path("C:/mingw_portable/mingw64/bin").exists():
            env["PATH"] = r"C:\mingw_portable\mingw64\bin;" + env.get("PATH", "")
        cmd = [
            gxx, "-std=c++17", "-march=native", "-pthread", "-O3", "-DNDEBUG",
            "-Wall", "-Wextra", "-Wshadow", f"-I{src_dir}",
            *[str(p) for p in src_files],
            "-o", str(ext_exe),
        ]
        if os.name == "nt":
            cmd.insert(cmd.index("-O3"), "-Wa,-muse-unaligned-vector-move")
            cmd += ["-static", "-pthread"]
        else:
            cmd += ["-pthread"]
        print("[1/4] Building extract_features...")
        subprocess.run(cmd, env=env, check=True)
    else:
        print(f"[1/4] Reusing up-to-date {ext_exe}")

    # 2. Export binary datasets if not cached
    export_cmd = [sys.executable, str(here / "export_datasets.py"), "--out-dir", str(args.work_dir)]
    if args.data_dir:
        export_cmd += ["--data-dir", str(args.data_dir)]
    if not args.skip_extract:
        print("[2/4] Ensuring binary datasets are exported...")
        subprocess.run(export_cmd, check=True)

        # 3. Self-check + extract all 4 splits
        hold_bin = args.work_dir / "holdout.bin"
        if not hold_bin.exists() and (args.work_dir / "bin_holdout_500k.bin").exists():
            hold_bin = args.work_dir / "bin_holdout_500k.bin"
        print("[3/4] Running 0-cp self-check & 12-thread feature extraction...")
        subprocess.run([str(ext_exe), "--self-check", str(hold_bin)], check=False)

        nnue_path = find_nnue(cpp_dir)
        splits = [
            ("train.bin", "p1_train", nnue_path),
            ("holdout.bin", "p1_holdout", "none"),
            ("val_pgn.bin", "p1_val_pgn", "none"),
            ("val_zuri.bin", "p1_val_zuri", "none"),
        ]
        for bin_name, prefix, nn in splits:
            bp = args.work_dir / bin_name
            if not bp.exists():
                continue
            subprocess.run([str(ext_exe), str(bp), str(args.work_dir / prefix), str(args.threads), nn], check=True)

    # 4. Run CUDA trainer
    print("[4/4] Running Phase-1 CUDA fine-tuning...")
    tr_cmd = [
        sys.executable, "-u", str(here / "train_phase1_cuda.py"),
        "--feat-dir", str(args.work_dir),
        "--epochs", str(args.epochs),
    ]
    if args.only_config:
        tr_cmd += ["--only-config", args.only_config]
    subprocess.run(tr_cmd, check=True)


if __name__ == "__main__":
    main()
