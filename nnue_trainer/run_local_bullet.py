"""Local Windows RTX CUDA runner for chess_numba Rust Bullet NNUE training.

Uses the minimal GNU Rust + NVRTC setup:
  - Toolchain / build : D:\\rust, D:\\bullet, D:\\cuda (NVMe SSD)
  - Data / checkpoints: E:\\nnue_work\\data, E:\\nnue_work\\checkpoints (HDD)

Examples:
  # 1. Download 8 GB of farseerT75.binpack to E:\\nnue_work\\data and trim to clean BINP boundary
  python nnue_trainer/run_local_bullet.py --download-only --download-mb 8192

  # 2. Train Stage 2 (10x768 HM -> 512)x2 -> 8 on local RTX 4050 (auto-downloads if missing)
  python nnue_trainer/run_local_bullet.py --stage 2 --superbatches 400 --download-mb 8192 --threads 6

  # 3. Resume from checkpoint
  python nnue_trainer/run_local_bullet.py --stage 2 --superbatches 400 --resume E:\\nnue_work\\checkpoints\\chess_numba_s2-120 --start-sb 121

  # 4. Pack a trained checkpoint to net.nnue and run 0-cp parity check
  python nnue_trainer/run_local_bullet.py --pack-only --stage 2 --ckpt-dir E:\\nnue_work\\checkpoints\\chess_numba_s2-400
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import shutil
import struct
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_BULLET_DIR = Path(r"D:\bullet")
DEFAULT_RUST_DIR = Path(r"D:\rust")
DEFAULT_CUDA_DIR = Path(r"D:\cuda")
DEFAULT_MINGW_BIN = Path(r"C:\mingw_portable\mingw64\bin")
DEFAULT_WORK_DIR = Path(r"E:\nnue_work")
DEFAULT_DATASET = "farseerT75.binpack"
DATASET_BASE_URL = "https://huggingface.co/datasets/official-stockfish/master-binpacks/resolve/main"


def _build_env(bullet_dir: Path, rust_dir: Path, cuda_dir: Path, mingw_bin: Path) -> dict[str, str]:
    env = os.environ.copy()
    env["RUSTUP_HOME"] = str(rust_dir / ".rustup")
    env["CARGO_HOME"] = str(rust_dir / ".cargo")
    env["CUDA_PATH"] = str(cuda_dir)
    env["RUSTFLAGS"] = "-C link-self-contained=yes"
    clean_parts = [
        p for p in env.get("PATH", "").split(os.pathsep)
        if p and "mingw" not in p.lower() and "perl" not in p.lower()
    ]
    path_parts = [str(rust_dir / ".cargo" / "bin"), str(cuda_dir / "bin"), *clean_parts]
    if mingw_bin.is_dir():
        path_parts.append(str(mingw_bin))
    env["PATH"] = os.pathsep.join(path_parts)
    return env


def trim_binpack_to_chunk_boundary(path: Path) -> None:
    """Truncate any incomplete trailing BINP chunk so SfBinpackLoader loops cleanly."""
    size = path.stat().st_size
    offset = 0
    chunks = 0
    with path.open("r+b") as f:
        while offset + 8 <= size:
            f.seek(offset)
            hdr = f.read(8)
            if len(hdr) < 8 or hdr[:4] != b"BINP":
                break
            chunk_len = struct.unpack("<I", hdr[4:8])[0]
            next_off = offset + 8 + chunk_len
            if next_off > size:
                break
            offset = next_off
            chunks += 1
        if offset == 0:
            raise ValueError(f"{path} does not start with a valid BINP chunk")
        if offset < size:
            f.truncate(offset)
            print(
                f"Trimmed trailing partial chunk: {size - offset:,} bytes dropped -> "
                f"{chunks} valid BINP chunks ({offset / (1024 * 1024):.2f} MiB)",
                flush=True,
            )
        else:
            print(
                f"Verified clean BINP boundary: {chunks} valid chunks ({size / (1024 * 1024):.2f} MiB)",
                flush=True,
            )


def ensure_binpack(data_path: Path, dataset_name: str, target_mb: int) -> None:
    data_path.parent.mkdir(parents=True, exist_ok=True)
    if not data_path.is_file() or data_path.stat().st_size == 0:
        import requests

        url = f"{DATASET_BASE_URL}/{dataset_name}"
        target_bytes = target_mb * 1024 * 1024 if target_mb > 0 else 0
        got = 0
        print(f"Downloading {url} -> {data_path} (target={target_mb} MiB, 0=full)...", flush=True)
        with requests.get(url, stream=True, timeout=60) as r:
            r.raise_for_status()
            with data_path.open("wb") as f:
                for chunk in r.iter_content(chunk_size=16 * 1024 * 1024):
                    if not chunk:
                        continue
                    f.write(chunk)
                    got += len(chunk)
                    print(f"Downloaded {got / (1024 * 1024):.1f} MiB", end="\r", flush=True)
                    if target_bytes > 0 and got >= target_bytes:
                        break
        print(f"\nSaved {data_path} ({data_path.stat().st_size / (1024 * 1024):.1f} MiB)", flush=True)
    else:
        print(f"Using cached {data_path} ({data_path.stat().st_size / (1024 * 1024):.1f} MiB)", flush=True)
    trim_binpack_to_chunk_boundary(data_path)


def rebuild_trainer(bullet_dir: Path, env: dict[str, str]) -> Path:
    src_rs = ROOT / "nnue_trainer" / "chess_numba_trainer.rs"
    dst_rs = bullet_dir / "examples" / "chess_numba_trainer.rs"
    shutil.copyfile(src_rs, dst_rs)

    cargo_toml = bullet_dir / "crates" / "bullet_lib" / "Cargo.toml"
    txt = cargo_toml.read_text(encoding="utf-8")
    entry = '\n[[example]]\nname = "chess_numba_trainer"\npath = "../../examples/chess_numba_trainer.rs"\n'
    if 'name = "chess_numba_trainer"' not in txt:
        cargo_toml.write_text(txt.rstrip() + "\n" + entry, encoding="utf-8")

    print("Building chess_numba_trainer (--release --features cuda)...", flush=True)
    subprocess.run(
        ["cargo", "build", "--release", "--features", "cuda", "--example", "chess_numba_trainer"],
        cwd=str(bullet_dir),
        env=env,
        check=True,
    )
    return bullet_dir / "target" / "release" / "examples" / "chess_numba_trainer.exe"


def pack_checkpoint(
    exe: Path,
    env: dict[str, str],
    stage: int,
    ckpt_dir: Path,
    out_nnue: Path,
) -> None:
    quant_bin = ckpt_dir / "quantised.bin"
    if not quant_bin.is_file():
        alt = ckpt_dir / f"{ckpt_dir.name}.bin"
        quant_bin = alt if alt.is_file() else quant_bin
    if not quant_bin.is_file():
        raise FileNotFoundError(f"Could not find quantised.bin inside {ckpt_dir}")

    parity_fens = ckpt_dir / "_parity_fens.txt"
    parity_out = ckpt_dir / "_parity_bullet_out.txt"
    parity_fens.write_text(
        "\n".join([
            "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
            "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
            "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",
            "r2q1rk1/ppp2ppp/2n1bn2/2b1p3/2B1P3/2N2N2/PPPP1PPP/R1BQ1RK1 b - - 4 7",
        ]) + "\n",
        encoding="utf-8",
    )

    env_p = env.copy()
    env_p.update({"STAGE": str(stage), "RESUME": str(ckpt_dir), "PARITY_FENS": str(parity_fens)})
    res = subprocess.run([str(exe)], env=env_p, capture_output=True, text=True)
    if res.returncode != 0:
        print(res.stdout)
        print(res.stderr)
        raise RuntimeError(f"Parity export failed with exit code {res.returncode}")
    parity_out.write_text(res.stdout, encoding="utf-8")

    subprocess.run(
        [
            sys.executable,
            str(ROOT / "nnue_trainer" / "pack_bullet_to_nnue.py"),
            str(quant_bin),
            str(out_nnue),
            "--stage",
            str(stage),
            "--verify-parity",
            str(parity_out),
        ],
        check=True,
    )
    print(f"Packed and verified: {out_nnue}", flush=True)


def main() -> int:
    parser = argparse.ArgumentParser(description="Run local Windows CUDA Bullet NNUE training.")
    parser.add_argument("--stage", type=int, choices=(1, 2), default=2)
    parser.add_argument("--superbatches", type=int, default=400)
    parser.add_argument("--start-sb", type=int, default=1)
    parser.add_argument("--bps", type=int, default=6104)
    parser.add_argument("--wdl", type=float, default=0.4)
    parser.add_argument("--save-rate", type=int, default=20)
    parser.add_argument("--threads", type=int, default=6, help="CPU loader threads (6-8 ideal for i5-12500H)")
    parser.add_argument("--buffer-mb", type=int, default=2048)
    parser.add_argument("--net-id", type=str, default=None)
    parser.add_argument("--resume", type=str, default="")
    parser.add_argument("--dataset", type=str, default=DEFAULT_DATASET)
    parser.add_argument("--data-path", type=str, default=None)
    parser.add_argument("--download-mb", type=int, default=8192, help="MiB to download if data-path missing (0=full)")
    parser.add_argument("--output-dir", type=str, default=str(DEFAULT_WORK_DIR / "checkpoints"))
    parser.add_argument("--bullet-dir", type=str, default=str(DEFAULT_BULLET_DIR))
    parser.add_argument("--rust-dir", type=str, default=str(DEFAULT_RUST_DIR))
    parser.add_argument("--cuda-dir", type=str, default=str(DEFAULT_CUDA_DIR))
    parser.add_argument("--rebuild", action="store_true", help="Sync chess_numba_trainer.rs and rebuild binary")
    parser.add_argument("--download-only", action="store_true")
    parser.add_argument("--pack-only", action="store_true")
    parser.add_argument("--ckpt-dir", type=str, default=None, help="Checkpoint dir for --pack-only")
    parser.add_argument("--out-nnue", type=str, default=None, help="Output .nnue path")
    args = parser.parse_args()

    bullet_dir = Path(args.bullet_dir)
    rust_dir = Path(args.rust_dir)
    cuda_dir = Path(args.cuda_dir)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    net_id = args.net_id or f"chess_numba_s{args.stage}"
    data_path = Path(args.data_path) if args.data_path else (DEFAULT_WORK_DIR / "data" / args.dataset)

    env = _build_env(bullet_dir, rust_dir, cuda_dir, DEFAULT_MINGW_BIN)
    exe = bullet_dir / "target" / "release" / "examples" / "chess_numba_trainer.exe"

    if args.download_only:
        ensure_binpack(data_path, args.dataset, args.download_mb)
        return 0

    if args.rebuild or not exe.is_file():
        exe = rebuild_trainer(bullet_dir, env)

    if args.pack_only:
        ckpt_dir = Path(args.ckpt_dir) if args.ckpt_dir else (out_dir / f"{net_id}-{args.superbatches}")
        out_nnue = Path(args.out_nnue) if args.out_nnue else (out_dir / f"net_s{args.stage}.nnue")
        pack_checkpoint(exe, env, args.stage, ckpt_dir, out_nnue)
        return 0

    ensure_binpack(data_path, args.dataset, args.download_mb)

    run_env = env.copy()
    run_env.update({
        "STAGE": str(args.stage),
        "DATA_FORMAT": "sfbinpack",
        "DATA_PATH": str(data_path),
        "OUTPUT_DIR": str(out_dir),
        "NET_ID": net_id,
        "SUPERBATCHES": str(args.superbatches),
        "START_SB": str(args.start_sb),
        "BPS": str(args.bps),
        "WDL": str(args.wdl),
        "SAVE_RATE": str(args.save_rate),
        "THREADS": str(args.threads),
        "BUFFER_MB": str(args.buffer_mb),
        "RESUME": args.resume,
    })

    log_path = out_dir / f"{net_id}_stdout.log"
    print(f"Launching {exe} (log -> {log_path})...", flush=True)
    with log_path.open("a", encoding="utf-8", newline="\n") as log_f:
        proc = subprocess.Popen(
            [str(exe)],
            env=run_env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        )
        assert proc.stdout is not None
        for line in proc.stdout:
            sys.stdout.write(line)
            sys.stdout.flush()
            log_f.write(line)
            log_f.flush()
        rc = proc.wait()
    if rc != 0:
        raise RuntimeError(f"chess_numba_trainer exited with code {rc}")

    ckpt_dir = out_dir / f"{net_id}-{args.superbatches}"
    out_nnue = Path(args.out_nnue) if args.out_nnue else (out_dir / f"net_s{args.stage}.nnue")
    pack_checkpoint(exe, env, args.stage, ckpt_dir, out_nnue)
    return 0


if __name__ == "__main__":
    sys.exit(main())
