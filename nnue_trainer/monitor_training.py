"""Standalone monitor and plotter for chess_numba Rust Bullet NNUE training.

Supports three input modes (can be combined):
  1. --notebook <path.ipynb>  Parse live Bullet stdout from a Colab/Jupyter notebook.
  2. --log <path.txt>         Parse a Bullet log.txt (CSV/text) or raw stdout log.
  3. --ckpt-dir <dir>         Inspect saved checkpoints (log.txt + quantized .bin health).

Examples:
  python nnue_trainer/monitor_training.py --notebook "nnue_trainer/bullet_colab_runner copy.ipynb"
  python nnue_trainer/monitor_training.py --ckpt-dir /content/drive/MyDrive/chess_numba_nnue --stage 1
  python nnue_trainer/monitor_training.py --notebook "nnue_trainer/bullet_colab_runner copy.ipynb" --out nnue_progress.png --watch 60
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import datetime as dt
import json
from pathlib import Path
import re
import statistics
import sys
import time
from typing import Optional

import numpy as np

ANSI_RE = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")
SB_LINE_RE = re.compile(
    r"superbatch\s+(\d+)\s*\|\s*time\s+([0-9.]+)s\s*\|\s*running loss\s+([0-9.eE+-]+)"
    r"\s*\|\s*(\d+)\s+pos/sec(?:\s*\|\s*total time\s+([0-9.]+)s)?"
)
LR_LINE_RE = re.compile(r"LR dropped to\s+([0-9.eE+-]+)")
END_SB_RE = re.compile(r"End Superbatch\s*:\s*(\d+)")
NET_NAME_RE = re.compile(r"Net Name\s*:\s*(\S+)")
CKPT_DIR_RE = re.compile(r"^(.+)-(\d+)$")


@dataclass
class SuperbatchPoint:
    superbatch: int
    time_s: Optional[float]
    loss: float
    pos_per_sec: Optional[int]
    total_time_s: Optional[float] = None
    lr: Optional[float] = None


@dataclass
class CheckpointStats:
    name: str
    superbatch: int
    bin_path: Path
    size_bytes: int
    mtime: float
    min_val: int
    max_val: int
    std_val: float
    near_sat_pct: float
    rms_delta: Optional[float] = None


def _strip_bullet_padding(raw: bytes) -> bytes:
    """Strip trailing 64-byte alignment padding (`b'bullet'` repeat or zeros) from quantised.bin."""
    best_pad = 0
    for pad_len in range(2, min(64, len(raw)), 2):
        tail = raw[-pad_len:]
        bullet_pad = (b"bullet" * ((pad_len + 5) // 6))[:pad_len]
        if tail == bullet_pad or not any(tail):
            best_pad = pad_len
    return raw[:-best_pad] if best_pad > 0 else raw


def strip_ansi(text: str) -> str:
    return ANSI_RE.sub("", text)


def parse_stdout_text(text: str) -> tuple[list[SuperbatchPoint], dict[str, str]]:
    """Extract superbatch metrics and preamble metadata from Bullet stdout text."""
    clean = strip_ansi(text)
    meta: dict[str, str] = {}
    if m := END_SB_RE.search(clean):
        meta["end_superbatch"] = m.group(1)
    if m := NET_NAME_RE.search(clean):
        meta["net_name"] = m.group(1)

    points_by_sb: dict[int, SuperbatchPoint] = {}
    last_sb: Optional[int] = None
    for raw_line in clean.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        if m := SB_LINE_RE.search(line):
            sb = int(m.group(1))
            pt = SuperbatchPoint(
                superbatch=sb,
                time_s=float(m.group(2)),
                loss=float(m.group(3)),
                pos_per_sec=int(m.group(4)),
                total_time_s=float(m.group(5)) if m.group(5) is not None else None,
            )
            points_by_sb[sb] = pt
            last_sb = sb
        elif (m := LR_LINE_RE.search(line)) and last_sb is not None:
            points_by_sb[last_sb].lr = float(m.group(1))

    points = [points_by_sb[k] for k in sorted(points_by_sb)]
    return points, meta


def parse_bullet_log_file(path: Path) -> tuple[list[SuperbatchPoint], dict[str, str]]:
    """Parse either Bullet stdout text or Bullet's numeric log.txt (sb, batch, loss)."""
    text = path.read_text(encoding="utf-8", errors="replace")
    points, meta = parse_stdout_text(text)
    if points:
        return points, meta

    # Fallback: Bullet's checkpoint log.txt stores `superbatch,batch,loss` lines.
    per_sb_losses: dict[int, list[float]] = {}
    for raw_line in text.splitlines():
        parts = [p.strip() for p in re.split(r"[,\s]+", raw_line.strip()) if p.strip()]
        if len(parts) < 2:
            continue
        try:
            sb = int(parts[0])
            loss = float(parts[-1])
        except ValueError:
            continue
        per_sb_losses.setdefault(sb, []).append(loss)

    points = [
        SuperbatchPoint(
            superbatch=sb,
            time_s=None,
            loss=sum(vals) / len(vals),
            pos_per_sec=None,
        )
        for sb, vals in sorted(per_sb_losses.items())
    ]
    return points, meta


def parse_notebook_file(path: Path) -> tuple[list[SuperbatchPoint], dict[str, str]]:
    """Extract Bullet stdout from all code cell outputs of a .ipynb notebook."""
    nb = json.loads(path.read_text(encoding="utf-8"))
    chunks: list[str] = []
    for cell in nb.get("cells", []):
        if cell.get("cell_type") != "code":
            continue
        for out in cell.get("outputs", []):
            txt = out.get("text")
            if isinstance(txt, list):
                chunks.append("".join(txt))
            elif isinstance(txt, str):
                chunks.append(txt)
    return parse_stdout_text("\n".join(chunks))


def scan_checkpoints(ckpt_dir: Path, net_prefix: Optional[str] = None) -> tuple[list[CheckpointStats], Optional[Path]]:
    """Scan a Bullet output directory for saved checkpoints and latest log.txt."""
    if not ckpt_dir.is_dir():
        return [], None

    stats: list[CheckpointStats] = []
    latest_log: Optional[Path] = None
    latest_log_sb = -1

    for entry in sorted(ckpt_dir.iterdir()):
        if not entry.is_dir():
            continue
        m = CKPT_DIR_RE.match(entry.name)
        if not m:
            continue
        prefix, sb_str = m.group(1), m.group(2)
        if net_prefix and prefix != net_prefix:
            continue
        sb = int(sb_str)

        log_candidate = entry / "log.txt"
        if log_candidate.is_file() and sb > latest_log_sb:
            latest_log = log_candidate
            latest_log_sb = sb

        bin_candidates = [entry / f"{entry.name}.bin", entry / "quantised.bin"]
        bin_path = next((p for p in bin_candidates if p.is_file()), None)
        if bin_path is None:
            bins = sorted(entry.glob("*.bin"))
            bin_path = bins[0] if bins else None
        if bin_path is None:
            continue

        raw_bytes = _strip_bullet_padding(bin_path.read_bytes())
        arr = np.frombuffer(raw_bytes[: (len(raw_bytes) // 2) * 2], dtype="<i2")
        if arr.size == 0:
            continue
        near_sat = float(np.mean(np.abs(arr.astype(np.int32)) >= 32000) * 100.0)
        st = bin_path.stat()
        stats.append(
            CheckpointStats(
                name=entry.name,
                superbatch=sb,
                bin_path=bin_path,
                size_bytes=st.st_size,
                mtime=st.st_mtime,
                min_val=int(arr.min()),
                max_val=int(arr.max()),
                std_val=float(arr.std()),
                near_sat_pct=near_sat,
            )
        )

    stats.sort(key=lambda s: s.superbatch)
    prev_arr: Optional[np.ndarray] = None
    for c in stats:
        raw_bytes = _strip_bullet_padding(c.bin_path.read_bytes())
        cur_arr = np.frombuffer(raw_bytes[: (len(raw_bytes) // 2) * 2], dtype="<i2")
        if prev_arr is not None and prev_arr.shape == cur_arr.shape:
            diff = cur_arr.astype(np.float32) - prev_arr.astype(np.float32)
            c.rms_delta = float(np.sqrt(np.mean(diff * diff)))
        prev_arr = cur_arr
    return stats, latest_log


def format_duration(seconds: float) -> str:
    sec = max(0, int(round(seconds)))
    h, rem = divmod(sec, 3600)
    m, s = divmod(rem, 60)
    if h > 0:
        return f"{h}h {m:02d}m {s:02d}s"
    return f"{m}m {s:02d}s"


def estimate_steady_sb_time(points: list[SuperbatchPoint]) -> Optional[float]:
    """Use median of recent superbatches (excluding SB 1 if SB >= 2 exist)."""
    timed = [p for p in points if p.time_s is not None]
    if not timed:
        return None
    if len(timed) > 1:
        timed = [p for p in timed if p.superbatch > 1] or timed
    recent = timed[-min(len(timed), 20):]
    return float(statistics.median(p.time_s for p in recent if p.time_s is not None))


def print_summary(
    points: list[SuperbatchPoint],
    ckpts: list[CheckpointStats],
    target_sb: Optional[int],
    net_name: Optional[str],
) -> None:
    now_str = dt.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    print(f"=== Bullet NNUE Training Monitor ({now_str}) ===")
    if net_name:
        print(f"Net Name        : {net_name}")

    if points:
        latest = points[-1]
        best = min(points, key=lambda p: p.loss)
        sb_sec = estimate_steady_sb_time(points)
        progress = f"{latest.superbatch}/{target_sb} ({latest.superbatch / target_sb * 100:.1f}%)" if target_sb else str(latest.superbatch)
        print(f"Progress        : superbatch {progress}")
        print(f"Latest Loss     : {latest.loss:.6f} (best: {best.loss:.6f} @ SB {best.superbatch})")
        if len(points) >= 2:
            prev = points[-2]
            print(f"Last SB Delta   : {latest.loss - prev.loss:+.6f}")
        if latest.lr is not None:
            print(f"Current LR      : {latest.lr:.8f}")
        if latest.pos_per_sec is not None:
            print(f"Latest Speed    : {latest.pos_per_sec / 1e6:.2f} M pos/sec ({latest.time_s:.1f}s/SB)")
        if sb_sec is not None and target_sb is not None and target_sb > latest.superbatch:
            rem_s = (target_sb - latest.superbatch) * sb_sec
            eta_dt = dt.datetime.now() + dt.timedelta(seconds=rem_s)
            print(f"Steady SB Time  : {sb_sec:.1f}s/SB (median recent)")
            print(f"Estimated ETA   : {format_duration(rem_s)} (finish ~ {eta_dt.strftime('%H:%M:%S')})")
    else:
        print("No superbatch metrics found yet.")

    if ckpts:
        print(f"\nCheckpoints ({len(ckpts)} found):")
        print(f"  {'Name':<22} {'Size':>9} {'i16 [min, max]':>16} {'std':>7} {'RMS Δw':>8} {'|w|>=32k':>9}  Updated")
        for c in ckpts:
            ts = dt.datetime.fromtimestamp(c.mtime).strftime("%m-%d %H:%M")
            size_kb = f"{c.size_bytes / 1024:.1f} KiB"
            rng = f"[{c.min_val}, {c.max_val}]"
            dw = f"{c.rms_delta:.2f}" if c.rms_delta is not None else "—"
            print(f"  {c.name:<22} {size_kb:>9} {rng:>16} {c.std_val:>7.1f} {dw:>8} {c.near_sat_pct:>8.3f}%  {ts}")


def save_plot(
    points: list[SuperbatchPoint],
    ckpts: list[CheckpointStats],
    out_path: Path,
    target_sb: Optional[int],
    net_name: Optional[str],
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    has_lr = any(p.lr is not None for p in points)
    has_speed = any(p.pos_per_sec is not None for p in points)
    has_panel4 = len(points) >= 10 or bool(ckpts)
    panels = 1 + int(has_speed) + int(has_lr) + int(has_panel4)
    cols = 2 if panels >= 2 else 1
    rows = (panels + cols - 1) // cols

    fig, axes = plt.subplots(rows, cols, figsize=(6.5 * cols, 4.2 * rows), squeeze=False)
    flat_axes = [ax for row in axes for ax in row]
    idx = 0

    sbs = [p.superbatch for p in points]
    losses = [p.loss for p in points]

    # 1. Loss curve
    ax = flat_axes[idx]
    idx += 1
    if points:
        ax.plot(sbs, losses, marker="o" if len(points) <= 30 else None, linewidth=1.8, color="#2563eb", label="Running Loss")
        best = min(points, key=lambda p: p.loss)
        ax.scatter([best.superbatch], [best.loss], color="#dc2626", zorder=5, label=f"Best {best.loss:.5f} @ SB {best.superbatch}")
        ax.legend(fontsize=8)
    ax.set_title("Running Loss vs Superbatch")
    ax.set_xlabel("Superbatch")
    ax.set_ylabel("WDL Loss")
    ax.grid(True, alpha=0.3)

    # 2. Throughput & SB Time
    if has_speed:
        ax = flat_axes[idx]
        idx += 1
        sp_pts = [p for p in points if p.pos_per_sec is not None and p.time_s is not None]
        sp_sbs = [p.superbatch for p in sp_pts]
        mpos = [p.pos_per_sec / 1e6 for p in sp_pts if p.pos_per_sec is not None]
        times = [p.time_s for p in sp_pts if p.time_s is not None]
        ax.plot(sp_sbs, mpos, marker="o" if len(sp_pts) <= 30 else None, color="#059669", label="M pos/sec")
        ax.set_title("Throughput & Time per Superbatch")
        ax.set_xlabel("Superbatch")
        ax.set_ylabel("M pos/sec", color="#059669")
        ax.grid(True, alpha=0.3)
        ax2 = ax.twinx()
        ax2.plot(sp_sbs, times, linestyle="--", color="#d97706", label="sec/SB")
        ax2.set_ylabel("sec / Superbatch", color="#d97706")

    # 3. Learning rate
    if has_lr:
        ax = flat_axes[idx]
        idx += 1
        lr_pts = [p for p in points if p.lr is not None]
        ax.plot([p.superbatch for p in lr_pts], [p.lr for p in lr_pts], color="#7c3aed", linewidth=1.8)
        ax.set_yscale("log")
        ax.set_title("Learning Rate Schedule")
        ax.set_xlabel("Superbatch")
        ax.set_ylabel("LR (log)")
        ax.grid(True, alpha=0.3)

    # 4. Zoomed Loss Convergence (20-SB Moving Avg) + Real Weight Drift (RMS delta)
    has_panel4 = len(points) >= 10 or bool(ckpts)
    if has_panel4 and idx < len(flat_axes):
        ax = flat_axes[idx]
        idx += 1
        if len(points) >= 10:
            # Zoom past initial steep warmup so subtle convergence is clearly visible
            start_i = min(len(points) - 10, max(0, len(points) // 6))
            z_sbs = np.array(sbs[start_i:], dtype=np.int64)
            z_losses = np.array(losses[start_i:], dtype=np.float64)
            ax.plot(z_sbs, z_losses, color="#93c5fd", linewidth=1.1, alpha=0.85, label="Raw SB Loss")
            win = min(20, max(3, len(z_losses) // 3))
            if len(z_losses) >= win:
                kernel = np.ones(win, dtype=np.float64) / win
                ma = np.convolve(z_losses, kernel, mode="valid")
                ma_sbs = z_sbs[win - 1 :]
                ax.plot(ma_sbs, ma, color="#1d4ed8", linewidth=2.2, label=f"{win}-SB Moving Avg")
                best_ma_i = int(np.argmin(ma))
                ax.scatter([ma_sbs[best_ma_i]], [ma[best_ma_i]], color="#dc2626", zorder=5,
                           label=f"Min MA {ma[best_ma_i]:.5f} @ SB {ma_sbs[best_ma_i]}")
            ax.set_ylabel("Zoomed WDL Loss", color="#1d4ed8")
            ax.legend(fontsize=8, loc="upper right")
        drift_ckpts = [c for c in ckpts if c.rms_delta is not None]
        if drift_ckpts:
            ax_r = ax.twinx() if len(points) >= 10 else ax
            d_sbs = [c.superbatch for c in drift_ckpts]
            d_vals = [c.rms_delta for c in drift_ckpts]
            ax_r.plot(d_sbs, d_vals, marker="s", markersize=4, linestyle="--", color="#dc2626", alpha=0.85, label="Ckpt RMS Δw (i16)")
            ax_r.set_ylabel("Weight Drift RMS Δw (i16)", color="#dc2626")
            if len(points) < 10:
                ax_r.legend(fontsize=8)
        ax.set_title("Zoomed Convergence (Moving Avg) & Weight Drift")
        ax.set_xlabel("Superbatch")
        ax.grid(True, alpha=0.3)

    for extra_ax in flat_axes[idx:]:
        extra_ax.set_visible(False)

    title_bits = [net_name or "chess_numba NNUE"]
    if points:
        title_bits.append(f"SB {points[-1].superbatch}" + (f"/{target_sb}" if target_sb else ""))
        title_bits.append(f"loss={points[-1].loss:.5f}")
    fig.suptitle(" | ".join(title_bits), fontsize=12, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=140)
    plt.close(fig)
    print(f"Saved plot: {out_path}")


def run_once(args: argparse.Namespace) -> None:
    points: list[SuperbatchPoint] = []
    meta: dict[str, str] = {}
    ckpts: list[CheckpointStats] = []

    if args.notebook:
        nb_pts, nb_meta = parse_notebook_file(Path(args.notebook))
        points.extend(nb_pts)
        meta.update(nb_meta)

    if args.log:
        log_pts, log_meta = parse_bullet_log_file(Path(args.log))
        if len(log_pts) >= len(points):
            points = log_pts
        meta.update(log_meta)

    if args.ckpt_dir:
        ckpts, latest_log = scan_checkpoints(Path(args.ckpt_dir), net_prefix=args.net_id)
        if latest_log is not None and not points:
            log_pts, log_meta = parse_bullet_log_file(latest_log)
            points = log_pts
            meta.update(log_meta)

    target_sb = args.target_sb or (int(meta["end_superbatch"]) if "end_superbatch" in meta else None)
    net_name = args.net_id or meta.get("net_name")
    print_summary(points, ckpts, target_sb, net_name)

    if args.out and (points or ckpts):
        save_plot(points, ckpts, Path(args.out), target_sb, net_name)


def main() -> int:
    parser = argparse.ArgumentParser(description="Monitor and plot Rust Bullet NNUE training progress.")
    parser.add_argument("--notebook", type=str, default=None, help="Path to .ipynb with Bullet stdout outputs")
    parser.add_argument("--log", type=str, default=None, help="Path to Bullet log.txt or raw stdout log")
    parser.add_argument("--ckpt-dir", type=str, default=None, help="Directory containing Bullet checkpoints")
    parser.add_argument("--net-id", type=str, default=None, help="Filter checkpoint prefix (e.g. chess_numba_s1)")
    parser.add_argument("--target-sb", type=int, default=None, help="Target end superbatch for ETA calculation")
    parser.add_argument("--out", type=str, default=None, help="Optional output PNG path for training curves")
    parser.add_argument("--watch", type=float, default=0.0, help="Refresh interval in seconds (0 = run once)")
    args = parser.parse_args()

    if not any((args.notebook, args.log, args.ckpt_dir)):
        parser.error("Provide at least one of --notebook, --log, or --ckpt-dir")

    try:
        while True:
            run_once(args)
            if args.watch <= 0:
                break
            time.sleep(args.watch)
    except KeyboardInterrupt:
        return 0
    return 0


if __name__ == "__main__":
    sys.exit(main())
