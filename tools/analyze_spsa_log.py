#!/usr/bin/env python3
"""Comprehensive statistical analyzer & visualizer for Async/Batch SPSA JSONL logs.

Pure Python + NumPy + SciPy + Matplotlib (no chess_engine/Numba JIT compilation).
Supports both HCE SPSA (``tune_eval_match``) and Search SPSA (``tune_search``) logs.

Key capabilities:
  * Google Drive FUSE fault-tolerant JSONL recovery + rollback deduplication.
  * True t0 anchoring from log start header (even if classical.constants changed).
  * Pentanomial POV verification/reconstruction from ``score_plus``.
  * Vectorized per-parameter drift_z, two-sided p-value, Benjamini-Hochberg FDR q-value,
    H1/H2 half-split reproducibility, schedule RW1sigma variance budget, and clipping audit.
  * Multivariate omnibus chi-square test, H1/H2 vector Pearson r & cosine similarity,
    and block-delta parameter correlation matrix.
  * 9 publication-grade statistical PNG charts (+ Stouffer consensus chart for multi-run).
"""
from __future__ import annotations

import argparse
import datetime
import json
import math
import os
import shutil
import statistics
import subprocess
import sys
import warnings
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.font_manager as fm  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from scipy import stats as sp_stats  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tune_eval_match.param_config import get_spec as get_hce_spec  # noqa: E402
from tune_search.search_param_registry import get_spec as get_search_spec  # noqa: E402
from tune_search.stats import merge_penta, penta_moments  # noqa: E402

plt.rcParams["font.sans-serif"] = [
    "Microsoft JhengHei",
    "Microsoft YaHei",
    "Noto Sans CJK TC",
    "Noto Sans CJK SC",
    "PingFang TC",
    "DejaVu Sans",
]
plt.rcParams["axes.unicode_minus"] = False

_CJK_FONTS_CONFIGURED = False
_CJK_FONT_KEYWORDS = (
    "Microsoft JhengHei",
    "Microsoft YaHei",
    "Noto Sans CJK",
    "Noto Serif CJK",
    "PingFang",
    "SimHei",
    "WenQuanYi",
)


def _ensure_cjk_fonts() -> None:
    """Install/register CJK fonts on Colab Linux and prevent missing-glyph warning spam."""
    global _CJK_FONTS_CONFIGURED
    if _CJK_FONTS_CONFIGURED:
        return
    _CJK_FONTS_CONFIGURED = True

    def _find_cjk_fonts() -> list[str]:
        return [
            f.name
            for f in fm.fontManager.ttflist
            if any(k in f.name for k in _CJK_FONT_KEYWORDS)
        ]

    avail = _find_cjk_fonts()
    if not avail and os.name == "posix" and Path("/content").exists() and shutil.which("apt-get"):
        try:
            subprocess.run(["apt-get", "-qq", "update"], check=False)
            subprocess.run(["apt-get", "-qq", "install", "-y", "fonts-noto-cjk"], check=False)
        except Exception:
            pass
        for font_dir in (Path("/usr/share/fonts/opentype/noto"), Path("/usr/share/fonts/truetype/noto")):
            if font_dir.exists():
                for fp in sorted(font_dir.rglob("*CJK*.ttc")) + sorted(font_dir.rglob("*CJK*.otf")):
                    try:
                        fm.fontManager.addfont(str(fp))
                    except Exception:
                        pass
        avail = _find_cjk_fonts()

    if avail:
        plt.rcParams["font.sans-serif"] = list(dict.fromkeys(avail)) + ["DejaVu Sans"]
        plt.rcParams["axes.unicode_minus"] = False
    else:
        warnings.filterwarnings(
            "ignore",
            message=r"Glyph .* missing from font.*",
            category=UserWarning,
        )

SCALE_DRIFT_PREFIXES = (
    "MAT_",
    "KING_DANGER_OUT_",
    "IMBALANCE_SCALE_",
    "SPACE_SCALE_",
    "EG_SAFETY_SCALE",
)


@dataclass(frozen=True)
class ParamMeta:
    name: str
    t0: float
    code_default: float
    minimum: float
    maximum: float
    step_c_end: float
    canonical_r_end: float
    source: str


def _format_ts(ts: float | None) -> str:
    if ts is None or not math.isfinite(ts):
        return "n/a"
    return datetime.datetime.fromtimestamp(ts).strftime("%Y-%m-%d %H:%M:%S")


def _short_ts(ts: float | None) -> str:
    if ts is None or not math.isfinite(ts):
        return "n/a"
    return datetime.datetime.fromtimestamp(ts).strftime("%m-%d %H:%M")


def _rolling_mean(arr: np.ndarray, win: int) -> np.ndarray:
    n = len(arr)
    if n == 0:
        return arr.copy()
    w = max(1, min(int(win), n))
    if w == 1:
        return arr.astype(np.float64, copy=True)
    csum = np.cumsum(np.insert(arr.astype(np.float64), 0, 0.0))
    out = np.empty(n, dtype=np.float64)
    for i in range(n):
        lo = max(0, i - w + 1)
        out[i] = (csum[i + 1] - csum[lo]) / float(i - lo + 1)
    return out


def _bh_fdr(p_values: Sequence[float]) -> list[float]:
    """Benjamini-Hochberg FDR adjusted q-values."""
    m = len(p_values)
    if m == 0:
        return []
    indexed = sorted(enumerate(p_values), key=lambda x: x[1])
    q_sorted = [0.0] * m
    prev = 1.0
    for rank_rev in range(m - 1, -1, -1):
        idx_orig, p = indexed[rank_rev]
        rank = rank_rev + 1
        q = min(prev, float(p) * m / float(rank))
        q_sorted[idx_orig] = min(1.0, max(0.0, q))
        prev = q_sorted[idx_orig]
    return q_sorted


def load_and_clean_log(path: Path, *, warn: bool = True) -> dict[str, Any]:
    """Recover valid JSON objects from FUSE-glitched JSONL and deduplicate by iteration."""
    rows: list[dict[str, Any]] = []
    bad_lines: list[int] = []
    decoder = json.JSONDecoder()
    raw_text = path.read_text(encoding="utf-8", errors="replace")
    for lineno, line in enumerate(raw_text.splitlines(), 1):
        s = line.strip()
        if not s:
            continue
        try:
            obj = json.loads(s)
            if isinstance(obj, dict):
                rows.append(obj)
                continue
        except json.JSONDecodeError:
            pass

        pos = 0
        recovered = False
        while pos < len(s):
            brace = s.find("{", pos)
            if brace < 0:
                break
            try:
                obj, end = decoder.raw_decode(s, brace)
                if isinstance(obj, dict):
                    rows.append(obj)
                    recovered = True
                pos = end
            except json.JSONDecodeError:
                pos = brace + 1
        if not recovered:
            bad_lines.append(lineno)

    if warn and bad_lines:
        preview = ", ".join(map(str, bad_lines[:5]))
        suffix = "..." if len(bad_lines) > 5 else ""
        print(
            f"[warn] {path.name}: skipped {len(bad_lines)} malformed/in-flight JSONL line(s) "
            f"(lines: {preview}{suffix})",
            flush=True,
        )

    starts = [r for r in rows if r.get("event") in ("start", "resume")]
    raw_iters = [r for r in rows if r.get("event") == "iteration"]
    if not raw_iters:
        raise ValueError(f"No iteration records found in {path}")

    dedup_map: dict[int, dict[str, Any]] = {}
    for idx, r in enumerate(raw_iters):
        it_num = int(r.get("iteration", idx + 1))
        dedup_map[it_num] = r

    sorted_iter_nums = sorted(dedup_map.keys())
    iters = [dedup_map[k] for k in sorted_iter_nums]
    max_iter = sorted_iter_nums[-1]
    min_iter = sorted_iter_nums[0]
    dedup_dropped = len(raw_iters) - len(iters)
    missing_iters = max(0, max_iter - len(iters))
    coverage_pct = 100.0 * len(iters) / max(1, max_iter)

    return {
        "path": path,
        "label": path.stem if path.parent.name in ("", ".") else f"{path.parent.name}/{path.stem}",
        "starts": starts,
        "iters": iters,
        "iter_nums": sorted_iter_nums,
        "raw_iter_count": len(raw_iters),
        "dedup_dropped": dedup_dropped,
        "bad_lines": bad_lines,
        "min_iter": min_iter,
        "max_iter": max_iter,
        "missing_iters": missing_iters,
        "coverage_pct": coverage_pct,
    }


def resolve_param_meta(
    name: str,
    iters: Sequence[dict[str, Any]],
    start_params: dict[str, Any],
    *,
    block: str | None = None,
    use_nnue: bool = False,
) -> ParamMeta:
    """Resolve parameter spec from HCE or Search registry, anchored on true log t0."""
    spec = None
    source = "fallback"
    try:
        spec = get_hce_spec(name, block=block)
        source = "hce"
    except KeyError:
        try:
            spec = get_search_spec(name)
            source = "search"
        except KeyError:
            spec = None

    first_row = iters[0]
    first_theta = first_row.get("theta") or first_row.get("updated_params") or {}
    first_raw = first_row.get("raw_updates") or {}

    default_val = None
    if spec is not None:
        if source == "search" and hasattr(spec, "default_for"):
            default_val = float(spec.default_for(use_nnue=use_nnue))
        else:
            default_val = float(spec.default)

    if name in start_params:
        t0 = float(start_params[name])
    elif name in first_theta and name in first_raw:
        t0 = float(first_theta[name]) - float(first_raw[name])
    elif default_val is not None:
        t0 = default_val
    else:
        t0 = float(first_theta.get(name, 0.0))

    if spec is not None and default_val is not None:
        return ParamMeta(
            name=name,
            t0=t0,
            code_default=default_val,
            minimum=float(spec.minimum),
            maximum=float(spec.maximum),
            step_c_end=float(spec.step),
            canonical_r_end=float(spec.canonical_r_end),
            source=source,
        )

    vals = [float((r.get("theta") or r.get("updated_params") or {})[name]) for r in iters]
    lo = min(vals + [t0])
    hi = max(vals + [t0])
    if hi <= lo:
        hi = lo + 1.0
    c_end = float((first_row.get("c_end") or {}).get(name, 1.0))
    r_end = float((first_row.get("r_end") or {}).get(name, 0.002))
    return ParamMeta(
        name=name,
        t0=t0,
        code_default=t0,
        minimum=lo,
        maximum=hi,
        step_c_end=c_end,
        canonical_r_end=r_end,
        source="fallback",
    )


def _segment_sessions(
    iters: Sequence[dict[str, Any]],
    starts: Sequence[dict[str, Any]],
    gap_threshold_s: float = 300.0,
) -> list[dict[str, Any]]:
    """Split log into continuous run segments separated by large time gaps or resumes."""
    resume_iters = {
        int(s.get("iteration", 0))
        for s in starts
        if s.get("event") == "resume" and s.get("iteration") is not None
    }
    ts_list = [float(r.get("timestamp", 0.0)) for r in iters]
    sessions: list[dict[str, Any]] = []
    seg_start_idx = 0
    for i in range(1, len(iters)):
        dt = ts_list[i] - ts_list[i - 1]
        prev_it = int(iters[i - 1].get("iteration", i))
        cur_it = int(iters[i].get("iteration", i + 1))
        crossed_resume = any(prev_it <= rit < cur_it for rit in resume_iters)
        if dt > gap_threshold_s or dt < 0.0 or crossed_resume:
            sessions.append(_build_session(len(sessions) + 1, iters[seg_start_idx:i]))
            seg_start_idx = i
    sessions.append(_build_session(len(sessions) + 1, iters[seg_start_idx:]))
    return sessions


def _build_session(idx: int, rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
    ts = [float(r["timestamp"]) for r in rows if "timestamp" in r]
    if len(ts) >= 2:
        wall_s = max(0.0, ts[-1] - ts[0])
        active_s = sum(dt for a, b in zip(ts, ts[1:]) if 0.0 <= (dt := b - a) <= 300.0)
    else:
        wall_s = 0.0
        active_s = 0.0
    n = len(rows)
    rate_ps = (n - 1) / active_s if active_s > 0 and n > 1 else 0.0
    scores = [float(r["score_plus"]) for r in rows]
    return {
        "session_id": idx,
        "pairs": n,
        "iter_start": int(rows[0].get("iteration", 1)),
        "iter_end": int(rows[-1].get("iteration", n)),
        "ts_start": ts[0] if ts else None,
        "ts_end": ts[-1] if ts else None,
        "wall_min": wall_s / 60.0,
        "active_min": active_s / 60.0,
        "rate_ps": rate_ps,
        "rate_ph": rate_ps * 3600.0,
        "mean_score": sum(scores) / n if n else 0.5,
    }


def _runs_test_binary(seq: np.ndarray) -> tuple[float, float]:
    """Two-sided Wald-Wolfowitz runs test on a boolean sequence."""
    n = len(seq)
    if n < 10:
        return 0.0, 1.0
    n1 = int(np.sum(seq))
    n0 = n - n1
    if n0 == 0 or n1 == 0:
        return 0.0, 1.0
    runs = 1 + int(np.sum(seq[1:] != seq[:-1]))
    mu = 1.0 + (2.0 * n0 * n1) / float(n)
    denom = float(n * n * (n - 1))
    var = (2.0 * n0 * n1 * (2.0 * n0 * n1 - n)) / denom if denom > 0 else 0.0
    if var <= 0.0:
        return 0.0, 1.0
    z = (runs - mu) / math.sqrt(var)
    p = float(2.0 * sp_stats.norm.sf(abs(z)))
    return float(z), p


def _schedule_rw_variance(
    *,
    N: int,
    k_now: int,
    A: float,
    alpha: float,
    gamma: float,
    r_scale: float,
    c_end: float,
    canonical_r_end: float,
    var_wl: float,
    obs_sum_step2: float | None = None,
) -> tuple[float, float, float, float]:
    """Return ``(rw1s_so_far, rw1s_full, sum_s2_so_far, sum_s2_full)``."""
    total_N = max(1, int(N))
    k_eff = max(1, min(int(k_now), total_N))
    k_arr = np.arange(1, total_N + 1, dtype=np.float64)
    c_arr = c_end * np.power(total_N / k_arr, gamma)
    r_eff = canonical_r_end * r_scale
    a_base = (r_eff * (c_end ** 2)) * ((A + total_N) ** alpha)
    a_arr = a_base / np.power(A + k_arr, alpha)
    s_arr = a_arr / np.maximum(1e-12, c_arr)
    s2_arr = s_arr * s_arr
    sum_s2_full = float(np.sum(s2_arr))
    sum_s2_so_far = float(obs_sum_step2) if obs_sum_step2 is not None and obs_sum_step2 > 0 else float(np.sum(s2_arr[:k_eff]))
    rw1s_so_far = math.sqrt(max(0.0, var_wl) * sum_s2_so_far)
    rw1s_full = math.sqrt(max(0.0, var_wl) * sum_s2_full)
    return rw1s_so_far, rw1s_full, sum_s2_so_far, sum_s2_full


def classify_early_stop_verdict(
    *,
    rw_budget_spent: float,
    chi2_ratio: float,
    sig_z20_count: int,
    half_split_r: float,
    fdr_q10_count: int = 0,
    dof: int = 0,
) -> dict[str, Any]:
    """Classify SPSA run health into an explicit early-stop verdict (README §6).

    Thresholds (``rw_budget_spent`` is a fraction in ``[0, 1]``):
      * ``STOP_PLATEAU`` (red): ``rw_budget_spent >= 0.65`` AND ``chi2_ratio <= 1.0``
        AND ``sig_z20_count == 0`` AND ``half_split_r <= 0.10``.
      * ``WARN_WEAK_SIGNAL`` (yellow): ``rw_budget_spent >= 0.50`` AND
        ``chi2_ratio <= 1.1`` AND ``sig_z20_count == 0``.
      * ``CONVERGED_SIGNAL`` (green): clear signal (``sig_z20_count >= 1`` OR
        (``chi2_ratio >= 1.35`` AND ``half_split_r >= 0.25``)) AND
        ``rw_budget_spent >= 0.65``.
      * ``CONTINUE_PROMISING`` (green): clear signal with ``rw_budget_spent < 0.65``,
        OR early phase (``rw_budget_spent < 0.40``).
      * ``CONTINUE_MONITOR`` (blue): mid-phase or borderline omnibus ratio between
        early, warning, and promising bands.
    """
    budget = float(rw_budget_spent)
    budget_pct = 100.0 * budget
    ratio = float(chi2_ratio)
    sig_cnt = int(sig_z20_count)
    r_val = float(half_split_r)
    fdr_cnt = int(fdr_q10_count)
    notes: list[str] = []
    triggered: list[str] = []

    if dof > 0 and dof < 3:
        notes.append(f"dof={dof} < 3: H1/H2 Pearson r is fixed at 0.0 (too few dimensions).")

    # Multiple-testing-guarded signal criterion:
    # A single |z|>=2.0 axis has 1 - 0.9545^16 = 52.5% false-positive rate on 16 dims,
    # so require BH-FDR q<0.10, OR strong omnibus+replication (chi2/dof>=1.55 & r>=0.30),
    # OR >=2 significant axes with positive omnibus & H1/H2 replication.
    has_clear_signal = (
        (fdr_cnt >= 1)
        or (ratio >= 1.55 and r_val >= 0.30)
        or (sig_cnt >= 2 and ratio >= 1.25 and r_val >= 0.20)
    )

    if budget >= 0.65 and ratio <= 1.0 and sig_cnt == 0 and r_val <= 0.10:
        code = "STOP_PLATEAU"
        level = "red"
        severity = "ALERT"
        tag = "[STOP / RED ALERT]"
        title = "平頂停損警示 — 建議立即停止並切換參數區塊"
        recommendation = (
            "Stop immediately and switch to the next curated block "
            "(per tune_eval_match/README.md §6)."
        )
        triggered = [
            f"rw_budget_spent={budget_pct:.1f}% >= 65%",
            f"chi2_ratio={ratio:.2f} <= 1.00",
            "sig_z20_count=0",
            f"half_split_r={r_val:+.3f} <= +0.10",
        ]
    elif budget >= 0.50 and ratio <= 1.1 and sig_cnt == 0:
        code = "WARN_WEAK_SIGNAL"
        level = "yellow"
        severity = "CAUTION"
        tag = "[WARN / YELLOW CAUTION]"
        title = "弱訊號警戒 — 請於下一個檢查點密切觀察"
        recommendation = (
            "Watch closely at the next checkpoint; prepare to stop early if "
            "RW budget reaches 65% without signal recovery."
        )
        triggered = [
            f"rw_budget_spent={budget_pct:.1f}% >= 50%",
            f"chi2_ratio={ratio:.2f} <= 1.10",
            "sig_z20_count=0",
        ]
    elif has_clear_signal and budget >= 0.65:
        code = "CONVERGED_SIGNAL"
        level = "green"
        severity = "OK"
        tag = "[OK / GREEN SIGNAL]"
        title = "訊號收斂明確 — 建議完成後整包送測 SPRT 驗證"
        recommendation = (
            "Clear signal in late budget phase; keep running to schedule end "
            "or run full-vector latest_candidate SPRT verification (>= 1,000-2,000 games)."
        )
        if fdr_cnt >= 1:
            triggered.append(f"fdr_q10_count={fdr_cnt} >= 1")
        if ratio >= 1.55 and r_val >= 0.30:
            triggered.append(f"chi2_ratio={ratio:.2f} >= 1.55 & half_split_r={r_val:+.3f} >= +0.30")
        if sig_cnt >= 2 and ratio >= 1.25 and r_val >= 0.20:
            triggered.append(f"sig_z20_count={sig_cnt} >= 2 & chi2_ratio={ratio:.2f} >= 1.25 & r={r_val:+.3f} >= +0.20")
        triggered.append(f"rw_budget_spent={budget_pct:.1f}% >= 65%")
        if sig_cnt >= 1 and r_val <= 0.0 and dof >= 3:
            notes.append(
                f"Caution: half_split_r={r_val:+.3f} <= 0 despite |z|>=2.0 axis; verify H1/H2 stability."
            )
    elif has_clear_signal:
        code = "CONTINUE_PROMISING"
        level = "green"
        severity = "OK"
        tag = "[OK / GREEN PROMISING]"
        title = "具備正向訊號 — 建議繼續執行累積統計精度"
        recommendation = (
            "Continue running; clear signal detected before 65% RW budget."
        )
        if sig_cnt >= 1:
            triggered.append(f"sig_z20_count={sig_cnt} >= 1")
        if ratio >= 1.35 and r_val >= 0.25:
            triggered.append(f"chi2_ratio={ratio:.2f} >= 1.35 & half_split_r={r_val:+.3f} >= +0.25")
        if sig_cnt >= 1 and r_val <= 0.0 and dof >= 3:
            notes.append(
                f"Caution: half_split_r={r_val:+.3f} <= 0 despite |z|>=2.0 axis; verify H1/H2 stability."
            )
    elif budget < 0.40:
        code = "CONTINUE_PROMISING"
        level = "green"
        severity = "OK"
        tag = "[OK / GREEN EARLY]"
        title = "早期探索階段 — 建議繼續執行（RW 能量預算 < 40%）"
        recommendation = (
            "Continue running; RW budget is still below 40% (too early to judge plateau)."
        )
        triggered = [f"rw_budget_spent={budget_pct:.1f}% < 40%"]
    else:
        code = "CONTINUE_MONITOR"
        level = "blue"
        severity = "INFO"
        tag = "[INFO / MONITOR]"
        title = "中段觀察期 — 訊號未定，建議持續監控下一檢查點"
        recommendation = (
            "Continue to the next checkpoint and monitor chi2/dof, |drift_z|>=2.0 count, "
            "and H1/H2 Pearson r."
        )
        triggered = [
            f"rw_budget_spent={budget_pct:.1f}%",
            f"chi2_ratio={ratio:.2f}",
            f"sig_z20_count={sig_cnt}",
            f"half_split_r={r_val:+.3f}",
        ]

    banner = (
        f"{tag} {code} | RW={budget_pct:.1f}% | chi2/dof={ratio:.2f} | "
        f"|z|>=2.0: {sig_cnt} (q<0.10: {fdr_cnt}) | H1/H2 r={r_val:+.3f} | {recommendation}"
    )
    return {
        "code": code,
        "level": level,
        "severity": severity,
        "title": title,
        "recommendation": recommendation,
        "should_stop": code == "STOP_PLATEAU",
        "metrics": {
            "rw_budget_spent": round(budget, 6),
            "rw_budget_spent_pct": round(budget_pct, 2),
            "chi2_ratio": round(ratio, 4),
            "sig_z20_count": sig_cnt,
            "fdr_q10_count": fdr_cnt,
            "half_split_r": round(r_val, 4),
            "dof": int(dof),
        },
        "triggered_rules": triggered,
        "notes": notes,
        "banner": banner,
    }


def compute_deep_stats(
    cleaned: dict[str, Any],
    *,
    tail_fraction: float = 0.5,
    weight_mode: str = "linear",
    z_threshold: float = 2.0,
    rolling_window: int = 0,
) -> dict[str, Any]:
    """Compute deep telemetry, per-parameter inference, and global multivariate stats."""
    starts = cleaned["starts"]
    iters = cleaned["iters"]
    iter_nums = np.array(cleaned["iter_nums"], dtype=np.int64)
    T = len(iters)
    hdr_first = starts[0] if starts else {}
    hdr_last = starts[-1] if starts else hdr_first

    raw_names = iters[0].get("params") or hdr_first.get("params") or hdr_last.get("params")
    if not raw_names:
        theta_obj = iters[0].get("theta") or iters[0].get("updated_params") or {}
        raw_names = list(theta_obj.keys())
    names = list(raw_names)
    D = len(names)
    start_params = hdr_first.get("start_params") or hdr_first.get("current_params") or hdr_first.get("theta") or {}
    block_name = hdr_first.get("block") or hdr_last.get("block")
    eval_mode = str(
        hdr_first.get("eval_mode")
        or hdr_last.get("eval_mode")
        or iters[0].get("eval_mode")
        or "hce"
    ).strip().lower()
    use_nnue = eval_mode == "nnue"
    metas = {
        n: resolve_param_meta(n, iters, start_params, block=block_name, use_nnue=use_nnue)
        for n in names
    }

    if rolling_window <= 0:
        rolling_window = max(50, min(1000, max(10, T // 20)))

    # --- Extract time-series vectors ---
    scores = np.array([float(r["score_plus"]) for r in iters], dtype=np.float64)
    signals = np.array([float(r.get("signal", (float(r["score_plus"]) - 0.5))) for r in iters], dtype=np.float64)
    sample_signals = np.array([float(r.get("sample_signal", (float(r["score_plus"]) - 0.5) * 4.0)) for r in iters], dtype=np.float64)
    ts_arr = np.array([float(r.get("timestamp", 0.0)) for r in iters], dtype=np.float64)
    pairs_per_batch = int(iters[0].get("match_pairs", max(1, int(iters[0].get("games", 2)) // 2)))

    # --- Pentanomial POV reconstruction & audit ---
    penta = [0, 0, 0, 0, 0]
    penta_pov_mismatch = 0
    if pairs_per_batch == 1:
        for r in iters:
            sc = float(r["score_plus"])
            idx = min(4, max(0, int(round(sc * 4.0))))
            penta[idx] += 1
            mp = r.get("match", {}).get("penta")
            if mp and len(mp) == 5 and int(mp[idx]) != 1:
                penta_pov_mismatch += 1
    else:
        parts = [r["match"]["penta"] for r in iters if r.get("match", {}).get("penta")]
        if parts:
            penta = merge_penta(parts)

    tot_p = sum(penta)
    if tot_p > 0:
        _, _, var_pair = penta_moments(penta)
        var_wl = sum(c * (v ** 2) for c, v in zip(penta, (-2, -1, 0, 1, 2))) / float(tot_p)
    else:
        var_pair = 0.08
        var_wl = 0.80

    mean_score = float(np.mean(scores))
    expected_sd = math.sqrt(max(1e-12, var_pair / float(pairs_per_batch)))
    observed_sd = float(np.std(scores, ddof=0)) if T > 1 else float("nan")
    sd_ratio = observed_sd / expected_sd if expected_sd > 0 and math.isfinite(observed_sd) else float("nan")
    score_se = math.sqrt(max(1e-12, var_pair / float(max(1, T))))
    score_z = (mean_score - 0.5) / score_se if score_se > 0 else 0.0
    score_p = float(2.0 * sp_stats.norm.sf(abs(score_z)))

    if T > 2 and np.std(scores) > 1e-12:
        lag1_score_acf = float(np.corrcoef(scores[:-1], scores[1:])[0, 1])
    else:
        lag1_score_acf = 0.0
    non_tie = scores[np.abs(scores - 0.5) > 1e-9]
    runs_z, runs_p = _runs_test_binary(non_tie > 0.5)
    decisive_count = int(np.sum(np.abs(scores - 0.5) > 1e-9))

    # --- Quartiles breakdown ---
    quartiles = []
    if T >= 4:
        edges = np.linspace(0, T, 5, dtype=int)
        for qi in range(4):
            s_slice = scores[edges[qi]:edges[qi + 1]]
            it_lo = int(iter_nums[edges[qi]])
            it_hi = int(iter_nums[edges[qi + 1] - 1])
            q_penta = [0, 0, 0, 0, 0]
            if pairs_per_batch == 1:
                for sc in s_slice:
                    q_penta[min(4, max(0, int(round(sc * 4.0))))] += 1
                q_n = len(s_slice)
                q_var_wl = sum(c * (v ** 2) for c, v in zip(q_penta, (-2, -1, 0, 1, 2))) / float(max(1, q_n))
            else:
                q_n = len(s_slice)
                q_var_wl = var_wl
            quartiles.append(
                {
                    "label": f"Q{qi + 1}",
                    "iter_range": f"{it_lo}..{it_hi}",
                    "pairs": q_n,
                    "mean_score": float(np.mean(s_slice)),
                    "decisive_pct": 100.0 * float(np.mean(np.abs(s_slice - 0.5) > 1e-9)),
                    "var_wl": q_var_wl,
                    "penta": q_penta,
                }
            )

    # --- Sessions & telemetry ---
    sessions = _segment_sessions(iters, starts)
    active_wall_s = sum(dt for a, b in zip(ts_arr, ts_arr[1:]) if 0.0 <= (dt := b - a) <= 300.0)
    total_wall_s = max(0.0, float(ts_arr[-1] - ts_arr[0])) if T >= 2 else 0.0
    elapseds = np.array([float(r["match"]["elapsed_s"]) for r in iters if "elapsed_s" in r.get("match", {})], dtype=np.float64)
    if active_wall_s > 0 and T > 1:
        rate_ps = (T - 1) / active_wall_s
    elif len(elapseds) > 0:
        conc_est = max(1, int(hdr_last.get("concurrency", 1)))
        rate_ps = conc_est / max(1e-6, float(np.mean(elapseds)))
    else:
        rate_ps = 0.0

    speedup = float(np.mean(elapseds)) * rate_ps if len(elapseds) > 0 and rate_ps > 0 else 0.0
    workers = Counter(r.get("match", {}).get("worker_id") for r in iters if "worker_id" in r.get("match", {}))
    openings = [r.get("match", {}).get("opening_idx") for r in iters if "opening_idx" in r.get("match", {})]
    lags = np.array(
        [abs(int(r.get("spsa_iteration", r.get("iteration", i + 1))) - int(r.get("probe_k", r.get("spsa_iteration", r.get("iteration", i + 1))))) for i, r in enumerate(iters)],
        dtype=np.float64,
    )

    # --- Vectorized Parameter Matrices ---
    theta_mat = np.empty((T, D), dtype=np.float64)
    raw_upd_mat = np.zeros((T, D), dtype=np.float64)
    app_upd_mat = np.zeros((T, D), dtype=np.float64)
    a_k_mat = np.zeros((T, D), dtype=np.float64)
    c_k_mat = np.ones((T, D), dtype=np.float64)

    has_raw = all("raw_updates" in r for r in iters)
    has_app = all("applied_updates" in r for r in iters)
    has_ak = all("a_k" in r and "c_k" in r for r in iters)

    name_to_col = {n: j for j, n in enumerate(names)}
    for i, r in enumerate(iters):
        th = r.get("theta") or r.get("updated_params") or {}
        ru = r.get("raw_updates")
        au = r.get("applied_updates")
        ak = r.get("a_k")
        ck = r.get("c_k")
        for j, n in enumerate(names):
            theta_mat[i, j] = float(th[n])
            if ru is not None and n in ru:
                raw_upd_mat[i, j] = float(ru[n])
            if au is not None and n in au:
                app_upd_mat[i, j] = float(au[n])
            elif ru is not None and n in ru:
                app_upd_mat[i, j] = float(ru[n])
            if ak is not None and ck is not None and n in ak and n in ck:
                a_k_mat[i, j] = float(ak[n])
                c_k_mat[i, j] = float(ck[n])

    # --- Schedule & Run Hyperparams ---
    last_row = iters[-1]
    N_total = int(last_row.get("total_pairs", hdr_last.get("schedule_total_pairs", T)))
    A_val = float(last_row.get("A", hdr_last.get("A", 0.1 * N_total)))
    alpha_val = float(last_row.get("alpha", hdr_last.get("alpha", 0.602)))
    gamma_val = float(last_row.get("gamma", hdr_last.get("gamma", 0.101)))
    r_scale_val = float(last_row.get("r_scale", hdr_last.get("r_scale", 1.0)))
    k_now = int(iter_nums[-1])

    spsa_algo_val = str(
        last_row.get("spsa_algo", hdr_last.get("spsa_algo", "classic")) or "classic"
    ).strip().lower()
    algo_tag = str(last_row.get("algo", "") or "").strip().lower()
    is_adam_spsa = (
        spsa_algo_val in ("adam", "adam_ortho")
        or algo_tag.startswith("adam_")
        or ("lr_k" in last_row and not has_ak)
    )
    adam_beta1 = float(last_row.get("beta1", hdr_last.get("beta1", 0.85))) if is_adam_spsa else 0.0
    adam_lr0 = float(last_row.get("lr", hdr_last.get("lr", 0.014))) if is_adam_spsa else 0.0
    adam_lr_exp = (
        float(
            last_row.get(
                "lr_exp",
                hdr_last.get(
                    "lr_exp",
                    0.5 * alpha_val if algo_tag == "adam_ortho_spsa_v1" else 0.85 * alpha_val,
                ),
            )
        )
        if is_adam_spsa
        else 0.0
    )
    # Exact AR(1) long-run variance factor for Adam momentum m_t = b1*m_{t-1} + (1-b1)*g_t:
    # Var(sum_t step_t) = ((1 + b1) / (1 - b1)) * sum_t Var(step_t).
    # Without this factor, drift_z is inflated by sqrt((1+b1)/(1-b1)) (~3.51x at b1=0.85)!
    lrv_factor = ((1.0 + adam_beta1) / max(1e-6, 1.0 - adam_beta1)) if is_adam_spsa else 1.0

    tail_n = max(1, int(round(T * float(tail_fraction))))
    tail_slice = theta_mat[-tail_n:, :]
    if weight_mode == "linear":
        w = np.arange(1, tail_n + 1, dtype=np.float64)
        tail_avgs = np.average(tail_slice, axis=0, weights=w)
    else:
        tail_avgs = np.mean(tail_slice, axis=0)

    mid_idx = max(1, T // 2)
    sum_raw = np.sum(raw_upd_mat, axis=0)
    sum_raw2 = np.sum(raw_upd_mat * raw_upd_mat, axis=0)
    with np.errstate(divide="ignore", invalid="ignore"):
        dz_full = np.where(sum_raw2 > 0.0, sum_raw / np.sqrt(lrv_factor * sum_raw2), 0.0)
        sum_h1 = np.sum(raw_upd_mat[:mid_idx], axis=0)
        sum_h1_2 = np.sum(raw_upd_mat[:mid_idx] ** 2, axis=0)
        dz_h1 = np.where(sum_h1_2 > 0.0, sum_h1 / np.sqrt(lrv_factor * sum_h1_2), 0.0)
        sum_h2 = np.sum(raw_upd_mat[mid_idx:], axis=0)
        sum_h2_2 = np.sum(raw_upd_mat[mid_idx:] ** 2, axis=0)
        dz_h2 = np.where(sum_h2_2 > 0.0, sum_h2 / np.sqrt(lrv_factor * sum_h2_2), 0.0)

    p_vals = [float(2.0 * sp_stats.norm.sf(abs(float(z)))) for z in dz_full]
    q_vals = _bh_fdr(p_vals)

    param_rows: list[dict[str, Any]] = []
    latest_params: dict[str, int] = {}
    latest_sig_params: dict[str, int] = {}
    averaged_params: dict[str, int] = {}
    significant_params: dict[str, int] = {}
    ema_params: dict[str, int] = {}
    last_theta_ema = last_row.get("theta_ema") if isinstance(last_row.get("theta_ema"), dict) else {}
    scale_moves: list[tuple[str, float]] = []

    for j, name in enumerate(names):
        meta = metas[name]
        span = float(meta.maximum - meta.minimum) or 1.0
        t0 = meta.t0
        last_v = float(theta_mat[-1, j])
        tavg_v = float(tail_avgs[j])
        last_i = int(round(min(meta.maximum, max(meta.minimum, last_v))))
        tavg_i = int(round(min(meta.maximum, max(meta.minimum, tavg_v))))
        dz = float(dz_full[j])
        sig_ok = abs(dz) >= float(z_threshold)

        latest_params[name] = last_i
        latest_sig_params[name] = last_i if sig_ok else int(round(t0))
        averaged_params[name] = tavg_i
        significant_params[name] = tavg_i if sig_ok else int(round(t0))
        if name in last_theta_ema:
            ev = float(last_theta_ema[name])
            ema_params[name] = int(round(min(meta.maximum, max(meta.minimum, ev))))

        if is_adam_spsa:
            k_arr = np.arange(1, max(1, N_total) + 1, dtype=np.float64)
            lr_arr = adam_lr0 * np.power((A_val + 1.0) / (A_val + k_arr), adam_lr_exp)
            s2_full_arr = (lr_arr * meta.step_c_end) ** 2
            s2_full = float(np.sum(s2_full_arr))
            obs_lr_arr = np.array([float(r.get("lr_k", 0.0)) for r in iters], dtype=np.float64)
            if np.all(obs_lr_arr > 0.0):
                s2_now = float(np.sum((obs_lr_arr * meta.step_c_end) ** 2))
            else:
                k_eff = max(1, min(k_now, len(s2_full_arr)))
                s2_now = float(np.sum(s2_full_arr[:k_eff]))
            rw1s_now = math.sqrt(max(0.0, s2_now))
            rw1s_full = math.sqrt(max(0.0, s2_full))
        else:
            obs_step2 = float(np.sum((a_k_mat[:, j] / np.maximum(1e-12, c_k_mat[:, j])) ** 2)) if has_ak else None
            rw1s_now, rw1s_full, s2_now, s2_full = _schedule_rw_variance(
                N=N_total,
                k_now=k_now,
                A=A_val,
                alpha=alpha_val,
                gamma=gamma_val,
                r_scale=r_scale_val,
                c_end=meta.step_c_end,
                canonical_r_end=meta.canonical_r_end,
                var_wl=var_wl,
                obs_sum_step2=obs_step2,
            )
        rw1s_now_pct = 100.0 * rw1s_now / span
        rw1s_full_pct = 100.0 * rw1s_full / span
        budget_pct = 100.0 * s2_now / max(1e-12, s2_full)
        delta_t0 = last_v - t0
        norm_rw = abs(delta_t0) / rw1s_now if rw1s_now > 1e-12 else 0.0
        conv_ratio = abs(last_v - tavg_v) / rw1s_now if rw1s_now > 1e-12 else 0.0

        clip_hits = int(np.sum(np.abs(app_upd_mat[:, j] - raw_upd_mat[:, j]) > 1e-9)) if (has_raw and has_app) else 0
        bound_hits = int(np.sum((theta_mat[:, j] <= meta.minimum + 1e-6) | (theta_mat[:, j] >= meta.maximum - 1e-6)))
        bflag = "MIN" if last_v <= meta.minimum + 1e-6 else ("MAX" if last_v >= meta.maximum - 1e-6 else "")

        raw_rms = float(np.sqrt(np.mean(raw_upd_mat[:, j] ** 2))) if has_raw else 0.0
        if is_adam_spsa:
            step_last = abs(float(last_row.get("lr_k", 0.0)) * meta.step_c_end)
        else:
            step_last = abs(float(a_k_mat[-1, j] / max(1e-12, c_k_mat[-1, j]))) if has_ak else 0.0
        traj_sum_app = float(np.sum(app_upd_mat[:, j]))
        traj_discrepancy = delta_t0 - traj_sum_app

        if name.startswith(SCALE_DRIFT_PREFIXES) and abs(t0) > 0:
            scale_moves.append((name, 100.0 * (last_v - t0) / abs(t0)))

        param_rows.append(
            {
                "name": name,
                "source": meta.source,
                "t0": t0,
                "code_default": meta.code_default,
                "minimum": meta.minimum,
                "maximum": meta.maximum,
                "span": span,
                "last": last_v,
                "tail_avg": tavg_v,
                "delta_t0": delta_t0,
                "moved_pct_of_range": 100.0 * delta_t0 / span,
                "drift_z": dz,
                "p_val": p_vals[j],
                "q_val": q_vals[j],
                "dz_h1": float(dz_h1[j]),
                "dz_h2": float(dz_h2[j]),
                "h1_h2_same": bool((dz_h1[j] * dz_h2[j]) > 0.0),
                "c_k_last": float(c_k_mat[-1, j]) if has_ak else meta.step_c_end,
                "a_k_last": float(a_k_mat[-1, j]) if has_ak else 0.0,
                "step_last": step_last,
                "raw_rms": raw_rms,
                "rw1s_now": rw1s_now,
                "rw1s_now_pct": rw1s_now_pct,
                "rw1s_full": rw1s_full,
                "rw1s_full_pct": rw1s_full_pct,
                "budget_spent_pct": budget_pct,
                "norm_rw_dist": norm_rw,
                "conv_ratio": conv_ratio,
                "clip_hit_pct": 100.0 * clip_hits / max(1, T),
                "bound_hit_pct": 100.0 * bound_hits / max(1, T),
                "bound_flag": bflag,
                "traj_sum_applied": traj_sum_app,
                "traj_discrepancy": traj_discrepancy,
            }
        )

    param_rows.sort(key=lambda r: abs(r["drift_z"]), reverse=True)

    # --- Multivariate Global Signal Tests ---
    chi2_stat = float(np.sum(dz_full ** 2))
    chi2_p = float(sp_stats.chi2.sf(chi2_stat, D)) if D > 0 else 1.0
    chi2_ratio = chi2_stat / float(max(1, D))

    if D >= 3 and np.std(dz_h1) > 1e-12 and np.std(dz_h2) > 1e-12:
        h1_h2_r, h1_h2_r_p = sp_stats.pearsonr(dz_h1, dz_h2)
        h1_h2_r = float(h1_h2_r)
        h1_h2_r_p = float(h1_h2_r_p)
    else:
        h1_h2_r, h1_h2_r_p = 0.0, 1.0

    t0_vec = np.array([metas[n].t0 for n in names], dtype=np.float64)
    span_vec = np.array([float(metas[n].maximum - metas[n].minimum) or 1.0 for n in names], dtype=np.float64)
    d1_vec = (theta_mat[mid_idx - 1] - t0_vec) / span_vec
    d2_vec = (theta_mat[-1] - theta_mat[mid_idx - 1]) / span_vec
    n1, n2 = float(np.linalg.norm(d1_vec)), float(np.linalg.norm(d2_vec))
    h1_h2_cos = float(np.dot(d1_vec, d2_vec) / (n1 * n2)) if (n1 > 1e-12 and n2 > 1e-12) else 0.0

    nz_mask = (np.abs(dz_h1) > 1e-12) & (np.abs(dz_h2) > 1e-12)
    n_sign_tested = int(np.sum(nz_mask))
    n_sign_agree = int(np.sum((dz_h1[nz_mask] * dz_h2[nz_mask]) > 0.0))
    sign_agree_p = float(sp_stats.binomtest(n_sign_agree, n_sign_tested, 0.5).pvalue) if n_sign_tested > 0 else 1.0

    # --- Block-Delta Correlation Matrix ---
    n_blocks_target = min(80, max(5, T // 25))
    if T >= 30 and D >= 2 and n_blocks_target >= 5:
        b_edges = np.linspace(0, T - 1, n_blocks_target + 1, dtype=int)
        block_diffs = theta_mat[b_edges[1:], :] - theta_mat[b_edges[:-1], :]
        col_std = np.std(block_diffs, axis=0)
        corr_mat = np.eye(D, dtype=np.float64)
        valid_cols = col_std > 1e-12
        if int(np.sum(valid_cols)) >= 2:
            sub_corr = np.corrcoef(block_diffs[:, valid_cols], rowvar=False)
            sub_corr = np.nan_to_num(sub_corr, nan=0.0)
            v_idx = np.where(valid_cols)[0]
            for ii, gi in enumerate(v_idx):
                for jj, gj in enumerate(v_idx):
                    corr_mat[gi, gj] = float(sub_corr[ii, jj])
    else:
        corr_mat = np.eye(D, dtype=np.float64)

    corr_pairs = []
    for i in range(D):
        for j in range(i + 1, D):
            corr_pairs.append((abs(corr_mat[i, j]), corr_mat[i, j], names[i], names[j]))
    corr_pairs.sort(reverse=True)
    top_corr_pairs = [{"a": a, "b": b, "r": float(r)} for _, r, a, b in corr_pairs[:10]]

    # --- Cumulative Signal Evolution Checkpoints ---
    n_eval = min(T, 220)
    eval_indices = np.unique(np.linspace(0, T - 1, n_eval, dtype=int))
    cum_raw = np.cumsum(raw_upd_mat, axis=0)
    cum_raw2 = np.cumsum(raw_upd_mat * raw_upd_mat, axis=0)
    with np.errstate(divide="ignore", invalid="ignore"):
        cum_dz_eval = np.where(
            cum_raw2[eval_indices] > 0.0,
            cum_raw[eval_indices] / np.sqrt(lrv_factor * cum_raw2[eval_indices]),
            0.0,
        )
    cum_chi2_eval = np.sum(cum_dz_eval ** 2, axis=1)
    cum_chi2_ratio_eval = cum_chi2_eval / float(max(1, D))
    cum_chi2_p_eval = np.array([max(1e-300, float(sp_stats.chi2.sf(c2, D))) for c2 in cum_chi2_eval])
    cum_neglog10p_eval = -np.log10(cum_chi2_p_eval)
    eval_iters = iter_nums[eval_indices]

    # --- Resume markers inside iter axis ---
    resume_markers = sorted(
        {
            int(s["iteration"])
            for s in starts
            if s.get("event") == "resume" and s.get("iteration") is not None
        }
    )

    # --- Theoretical RW1sigma trajectory along iter_nums ---
    k_arr_full = np.arange(1, N_total + 1, dtype=np.float64)
    k_now_clamped = np.clip(iter_nums, 1, N_total)
    s2_cum_by_axis = np.zeros((T, D), dtype=np.float64)
    if is_adam_spsa:
        lr_arr_full = adam_lr0 * np.power((A_val + 1.0) / (A_val + k_arr_full), adam_lr_exp)
        lr2_cum = np.cumsum(lr_arr_full * lr_arr_full)
        lr_env = np.sqrt(lr2_cum[k_now_clamped - 1])
        for j, n in enumerate(names):
            s2_cum_by_axis[:, j] = lr_env * metas[n].step_c_end
    else:
        for j, n in enumerate(names):
            meta = metas[n]
            c_arr = meta.step_c_end * np.power(N_total / k_arr_full, gamma_val)
            r_eff = meta.canonical_r_end * r_scale_val
            a_base = (r_eff * (meta.step_c_end ** 2)) * ((A_val + N_total) ** alpha_val)
            a_arr = a_base / np.power(A_val + k_arr_full, alpha_val)
            s2_arr = (a_arr / np.maximum(1e-12, c_arr)) ** 2
            s2_cum = np.cumsum(s2_arr)
            s2_cum_by_axis[:, j] = np.sqrt(var_wl * s2_cum[k_now_clamped - 1])

    global_budget_pct = float(np.mean([r["budget_spent_pct"] for r in param_rows])) if param_rows else 0.0
    sig_z20_count = sum(1 for r in param_rows if abs(r["drift_z"]) >= 2.0)
    sig_z25_count = sum(1 for r in param_rows if abs(r["drift_z"]) >= 2.5)
    sig_z30_count = sum(1 for r in param_rows if abs(r["drift_z"]) >= 3.0)
    fdr_q10_count = sum(1 for r in param_rows if r["q_val"] < 0.10)
    fdr_q05_count = sum(1 for r in param_rows if r["q_val"] < 0.05)
    early_stop_verdict = classify_early_stop_verdict(
        rw_budget_spent=global_budget_pct / 100.0,
        chi2_ratio=chi2_ratio,
        sig_z20_count=sig_z20_count,
        half_split_r=h1_h2_r,
        fdr_q10_count=fdr_q10_count,
        dof=D,
    )
    status_banner = early_stop_verdict["banner"]
    eta_h = ((N_total - k_now) / (rate_ps * 3600.0)) if (rate_ps > 0 and k_now < N_total) else 0.0

    w_vals = list(workers.values())
    worker_cv = (statistics.pstdev(w_vals) / max(1e-9, statistics.mean(w_vals))) if len(w_vals) > 1 else 0.0

    # --- Sort names in canonical param_rows order for convenience ---
    ordered_names = [r["name"] for r in param_rows]

    return {
        "cleaned": cleaned,
        "hdr_first": hdr_first,
        "hdr_last": hdr_last,
        "eval_mode": eval_mode,
        "names": names,
        "ordered_names": ordered_names,
        "name_to_col": name_to_col,
        "metas": metas,
        "T": T,
        "D": D,
        "N_total": N_total,
        "k_now": k_now,
        "A": A_val,
        "alpha": alpha_val,
        "gamma": gamma_val,
        "r_scale": r_scale_val,
        "rolling_window": rolling_window,
        "tail_n": tail_n,
        "weight_mode": weight_mode,
        "z_threshold": float(z_threshold),
        "iter_nums": iter_nums,
        "scores": scores,
        "signals": signals,
        "sample_signals": sample_signals,
        "ts_arr": ts_arr,
        "elapseds": elapseds,
        "lags": lags,
        "workers": workers,
        "worker_cv": worker_cv,
        "unique_openings": len(set(openings)),
        "total_openings": len(openings),
        "sessions": sessions,
        "resume_markers": resume_markers,
        "active_wall_s": active_wall_s,
        "total_wall_s": total_wall_s,
        "rate_ps": rate_ps,
        "speedup": speedup,
        "eta_h": eta_h,
        "penta": penta,
        "penta_pov_mismatch": penta_pov_mismatch,
        "decisive_count": decisive_count,
        "var_wl": var_wl,
        "var_pair": var_pair,
        "mean_score": mean_score,
        "score_se": score_se,
        "score_z": score_z,
        "score_p": score_p,
        "observed_sd": observed_sd,
        "expected_sd": expected_sd,
        "sd_ratio": sd_ratio,
        "lag1_score_acf": lag1_score_acf,
        "runs_z": runs_z,
        "runs_p": runs_p,
        "quartiles": quartiles,
        "theta_mat": theta_mat,
        "raw_upd_mat": raw_upd_mat,
        "app_upd_mat": app_upd_mat,
        "a_k_mat": a_k_mat,
        "c_k_mat": c_k_mat,
        "has_ak": has_ak,
        "rw1s_curve": s2_cum_by_axis,
        "param_rows": param_rows,
        "global_budget_pct": global_budget_pct,
        "sig_z20_count": sig_z20_count,
        "sig_z25_count": sig_z25_count,
        "sig_z30_count": sig_z30_count,
        "fdr_q10_count": fdr_q10_count,
        "fdr_q05_count": fdr_q05_count,
        "early_stop_verdict": early_stop_verdict,
        "status_banner": status_banner,
        "chi2_stat": chi2_stat,
        "chi2_p": chi2_p,
        "chi2_ratio": chi2_ratio,
        "h1_h2_r": h1_h2_r,
        "h1_h2_r_p": h1_h2_r_p,
        "h1_h2_cos": h1_h2_cos,
        "n_sign_agree": n_sign_agree,
        "n_sign_tested": n_sign_tested,
        "sign_agree_p": sign_agree_p,
        "corr_mat": corr_mat,
        "top_corr_pairs": top_corr_pairs,
        "eval_iters": eval_iters,
        "cum_dz_eval": cum_dz_eval,
        "cum_chi2_ratio_eval": cum_chi2_ratio_eval,
        "cum_neglog10p_eval": cum_neglog10p_eval,
        "latest_params": latest_params,
        "latest_significant_params": latest_sig_params,
        "averaged_params": averaged_params,
        "significant_params": significant_params,
        "ema_params": ema_params,
        "scale_shift_pct": (sum(v for _, v in scale_moves) / len(scale_moves)) if scale_moves else 0.0,
    }


def compute_multirun_consensus(infos: Sequence[dict[str, Any]], *, z_threshold: float = 2.0) -> dict[str, Any]:
    """Compute sample-weighted Stouffer meta_z consensus across sibling SPSA logs."""
    ref_names = infos[0]["names"]
    for info in infos[1:]:
        if info["names"] != ref_names:
            raise ValueError("All logs for multi-run consensus must share identical parameter names")

    weights_n = [max(1, r["T"]) for r in infos]
    denom_z = math.sqrt(sum(weights_n))
    sum_n = float(sum(weights_n))
    by_name = [{row["name"]: row for row in r["param_rows"]} for r in infos]

    rows = []
    meta_latest: dict[str, int] = {}
    meta_latest_sig: dict[str, int] = {}
    for name in ref_names:
        meta = infos[0]["metas"][name]
        zs = [float(m[name]["drift_z"]) for m in by_name]
        mz = sum(math.sqrt(n) * z for n, z in zip(weights_n, zs)) / denom_z
        mp = float(2.0 * sp_stats.norm.sf(abs(mz)))
        sgn = "ALL+" if all(z > 0 for z in zs) else ("ALL-" if all(z < 0 for z in zs) else "mix")
        w_last = sum(n * float(m[name]["last"]) for n, m in zip(weights_n, by_name)) / sum_n
        last_i = int(round(min(meta.maximum, max(meta.minimum, w_last))))
        meta_latest[name] = last_i
        meta_latest_sig[name] = last_i if abs(mz) >= z_threshold else int(round(meta.t0))
        rows.append({"name": name, "zs": zs, "sign": sgn, "meta_z": mz, "meta_p": mp, "meta_last": w_last})

    rows.sort(key=lambda r: abs(r["meta_z"]), reverse=True)
    return {
        "labels": [r["cleaned"]["label"] for r in infos],
        "counts": weights_n,
        "rows": rows,
        "meta_latest_params": meta_latest,
        "meta_latest_significant_params": meta_latest_sig,
    }


def _short_param_name(name: str, max_len: int = 24) -> str:
    if len(name) <= max_len:
        return name
    return name[: max_len - 2] + ".."


def generate_charts(
    info: dict[str, Any],
    out_dir: Path,
    *,
    top_k: int = 12,
    dpi: int = 150,
    consensus: dict[str, Any] | None = None,
    extra_infos: Sequence[dict[str, Any]] = (),
) -> list[Path]:
    """Render 9 (or 10 if multi-run) statistical diagnostic charts into ``out_dir``."""
    _ensure_cjk_fonts()
    out_dir.mkdir(parents=True, exist_ok=True)
    generated: list[Path] = []

    rows = info["param_rows"]
    D = info["D"]
    T = info["T"]
    N_total = info["N_total"]
    k_now = info["k_now"]
    iter_nums = info["iter_nums"]
    theta_mat = info["theta_mat"]
    rw1s_curve = info["rw1s_curve"]
    name_to_col = info["name_to_col"]
    metas = info["metas"]
    win = info["rolling_window"]
    resumes = info["resume_markers"]
    label = info["cleaned"]["label"]

    def _add_resumes(ax: plt.Axes) -> None:
        for rm in resumes:
            ax.axvline(rm, color="#8e44ad", linestyle=":", linewidth=1.0, alpha=0.65)

    # ------------------------------------------------------------------
    # Chart 01: Executive 2x2 Dashboard Overview
    # ------------------------------------------------------------------
    fig, axes = plt.subplots(2, 2, figsize=(16, 11), constrained_layout=True)
    fig.suptitle(
        f"SPSA 總覽儀表板 — {label}  ({T:,}/{N_total:,} pairs, {2*T:,} games, nodes={info['hdr_first'].get('nodes', '?')})",
        fontsize=14,
        fontweight="bold",
    )

    # Panel A: % of range moved + RW1s% error bracket
    ax = axes[0, 0]
    rows_by_pct = sorted(rows, key=lambda r: r["moved_pct_of_range"])
    y_pos = np.arange(D)
    pct_vals = [r["moved_pct_of_range"] for r in rows_by_pct]
    rw_pct_vals = [r["rw1s_now_pct"] for r in rows_by_pct]
    colors_a = ["#c0392b" if v < 0 else "#2980b9" for v in pct_vals]
    ax.barh(y_pos, pct_vals, color=colors_a, alpha=0.85, height=0.72, label="Net drift (%rng)")
    ax.errorbar(
        [0.0] * D, y_pos, xerr=rw_pct_vals, fmt="none", ecolor="#555555",
        elinewidth=1.0, capsize=2.5, alpha=0.7, label="±1σ RW (so far)",
    )
    ax.axvline(0.0, color="black", linewidth=0.9)
    ax.set_yticks(y_pos)
    ax.set_yticklabels([_short_param_name(r["name"], 26) for r in rows_by_pct], fontsize=7.5)
    ax.set_xlabel("相對於 t0 的移動幅度 (% of parameter range)")
    ax.set_title("參數淨漂移 (%rng) 與 ±1σ 隨機遊走雜訊區間")
    ax.grid(axis="x", alpha=0.25)
    ax.legend(loc="lower right", fontsize=8)

    # Panel B: drift_z lollipop sorted by |drift_z|
    ax = axes[0, 1]
    rows_asc_z = list(reversed(rows))
    y_b = np.arange(D)
    z_vals = [r["drift_z"] for r in rows_asc_z]
    c_b = [
        "#c0392b" if abs(z) >= 2.58 else ("#e67e22" if abs(z) >= 1.96 else "#7f8c8d")
        for z in z_vals
    ]
    ax.hlines(y_b, 0.0, z_vals, color=c_b, linewidth=1.8, alpha=0.85)
    ax.scatter(z_vals, y_b, color=c_b, s=36, zorder=3)
    for zv in (-2.58, -1.96, 1.96, 2.58):
        ls = "--" if abs(zv) < 2.1 else ":"
        col = "#e67e22" if abs(zv) < 2.1 else "#c0392b"
        ax.axvline(zv, color=col, linestyle=ls, linewidth=1.1, alpha=0.8)
    ax.axvline(0.0, color="black", linewidth=0.9)
    ax.set_yticks(y_b)
    ax.set_yticklabels([_short_param_name(r["name"], 26) for r in rows_asc_z], fontsize=7.5)
    ax.set_xlabel("drift_z  (ΣΔ / √ΣΔ²)")
    ax.set_title(
        f"參數漂移顯著性 drift_z  |  Omnibus χ²={info['chi2_stat']:.1f} (df={D}, p={info['chi2_p']:.2e})"
    )
    ax.grid(axis="x", alpha=0.25)

    # Panel C: Rolling & cumulative score_plus
    ax = axes[1, 0]
    roll_sc = _rolling_mean(info["scores"], win)
    cum_sc = np.cumsum(info["scores"]) / np.arange(1, T + 1, dtype=np.float64)
    ax.plot(iter_nums, roll_sc, color="#2980b9", linewidth=1.4, label=f"Rolling score (win={win})")
    ax.plot(iter_nums, cum_sc, color="#16a085", linewidth=1.6, label=f"Cumulative mean = {info['mean_score']:.4f}")
    ax.axhline(0.5, color="#333333", linestyle="--", linewidth=1.0)
    _add_resumes(ax)
    ax.set_xlabel("Iteration (pairs)")
    ax.set_ylabel("score_plus")
    ax.set_title(f"對局得分穩定性 (z={info['score_z']:+.2f}, SD ratio={info['sd_ratio']:.3f}, lag1 ACF={info['lag1_score_acf']:+.3f})")
    ax.set_ylim(max(0.35, min(0.45, float(np.min(roll_sc)) - 0.02)), min(0.65, max(0.55, float(np.max(roll_sc)) + 0.02)))
    ax.grid(alpha=0.25)
    ax.legend(loc="best", fontsize=8)

    # Panel D: Pentanomial distribution
    ax = axes[1, 1]
    p_labels = ["LL\n(0.00)", "LD\n(0.25)", "DD/WL\n(0.50)", "WD\n(0.75)", "WW\n(1.00)"]
    p_cnts = info["penta"]
    p_tot = max(1, sum(p_cnts))
    p_pcts = [100.0 * c / p_tot for c in p_cnts]
    p_cols = ["#c0392b", "#e67e22", "#95a5a6", "#2ecc71", "#27ae60"]
    bars = ax.bar(p_labels, p_pcts, color=p_cols, edgecolor="#333333", linewidth=0.7)
    for bar, cnt, pct in zip(bars, p_cnts, p_pcts):
        ax.text(
            bar.get_x() + bar.get_width() / 2.0,
            bar.get_height() + 0.8,
            f"{cnt:,}\n({pct:.1f}%)",
            ha="center",
            va="bottom",
            fontsize=8.5,
        )
    ax.set_ylim(0, max(p_pcts) * 1.22 if p_pcts else 10)
    ax.set_ylabel("比例 (%)")
    ax.set_title(
        f"Pentanomial 成對勝負分佈 (決戰率={100.0 * info['decisive_count'] / max(1, T):.1f}%, Var(W-L)={info['var_wl']:.3f})"
    )
    ax.grid(axis="y", alpha=0.25)

    p1 = out_dir / "01_dashboard_overview.png"
    fig.savefig(p1, dpi=dpi)
    plt.close(fig)
    generated.append(p1)

    # ------------------------------------------------------------------
    # Chart 02: Top-K Parameter Trajectories with ±1σ RW Fan
    # ------------------------------------------------------------------
    k_show = min(max(1, top_k), D)
    ncols = 3
    nrows = math.ceil(k_show / ncols)
    fig, axes_g = plt.subplots(nrows, ncols, figsize=(16, 3.5 * nrows), constrained_layout=True)
    axes_flat = np.atleast_1d(axes_g).ravel()
    fig.suptitle(
        f"Top-{k_show} 最高 |drift_z| 參數軌跡與 ±1σ 隨機遊走包絡線 (win={win})",
        fontsize=13,
        fontweight="bold",
    )

    for idx in range(len(axes_flat)):
        ax = axes_flat[idx]
        if idx >= k_show:
            ax.axis("off")
            continue
        row = rows[idx]
        name = row["name"]
        col = name_to_col[name]
        y_raw = theta_mat[:, col]
        y_smooth = _rolling_mean(y_raw, max(20, win // 2))
        rw_band = rw1s_curve[:, col]
        t0 = row["t0"]
        cur = row["code_default"]

        ax.fill_between(
            iter_nums,
            t0 - rw_band,
            t0 + rw_band,
            color="#bdc3c7",
            alpha=0.35,
            label="±1σ RW" if idx == 0 else None,
        )
        ax.plot(iter_nums, y_raw, color="#7fb3d5", linewidth=0.7, alpha=0.55)
        ax.plot(iter_nums, y_smooth, color="#1f618d", linewidth=1.6, label="Smoothed" if idx == 0 else None)
        ax.axhline(t0, color="#2c3e50", linestyle="--", linewidth=1.0, label="t0 (Start)" if idx == 0 else None)
        if abs(cur - t0) > 1e-6:
            ax.axhline(cur, color="#27ae60", linestyle=":", linewidth=1.2, label="constants.py" if idx == 0 else None)
        _add_resumes(ax)
        ax.set_title(
            f"{name}\nz={row['drift_z']:+.2f} (q={row['q_val']:.3f}) | H1/H2={row['dz_h1']:+.1f}/{row['dz_h2']:+.1f}",
            fontsize=9.5,
            fontweight="bold",
        )
        ax.text(
            0.02,
            0.05,
            f"t0={t0:.0f} -> last={row['last']:.1f} ({row['moved_pct_of_range']:+.1f}%)",
            transform=ax.transAxes,
            fontsize=8,
            bbox={"boxstyle": "round,pad=0.2", "facecolor": "white", "alpha": 0.78, "edgecolor": "#cccccc"},
        )
        ax.grid(alpha=0.22)
        if idx == 0:
            ax.legend(loc="upper left", fontsize=7.5)

    p2 = out_dir / "02_top_param_trajectories.png"
    fig.savefig(p2, dpi=dpi)
    plt.close(fig)
    generated.append(p2)

    # ------------------------------------------------------------------
    # Chart 03: All-Parameters Normalized %rng Small-Multiples Grid
    # ------------------------------------------------------------------
    g_cols = 5 if D > 16 else (4 if D > 9 else 3)
    g_rows = math.ceil(D / g_cols)
    fig, axes_all = plt.subplots(g_rows, g_cols, figsize=(3.4 * g_cols, 2.3 * g_rows), constrained_layout=True)
    axes_all_flat = np.atleast_1d(axes_all).ravel()
    fig.suptitle(
        f"全體 {D} 維參數標準化軌跡總覽 (% of range vs t0，灰帶為 ±1σ RW)",
        fontsize=13,
        fontweight="bold",
    )
    for idx in range(len(axes_all_flat)):
        ax = axes_all_flat[idx]
        if idx >= D:
            ax.axis("off")
            continue
        row = rows[idx]
        col = name_to_col[row["name"]]
        span = row["span"]
        y_pct = 100.0 * (theta_mat[:, col] - row["t0"]) / span
        rw_pct = 100.0 * rw1s_curve[:, col] / span
        color_line = "#c0392b" if abs(row["drift_z"]) >= 2.0 else ("#2980b9" if abs(row["drift_z"]) >= 1.2 else "#5d6d7e")
        ax.fill_between(iter_nums, -rw_pct, rw_pct, color="#d5dbdb", alpha=0.5)
        ax.plot(iter_nums, y_pct, color=color_line, linewidth=1.25)
        ax.axhline(0.0, color="#2c3e50", linestyle="--", linewidth=0.8)
        ax.set_title(f"{_short_param_name(row['name'], 22)}\nz={row['drift_z']:+.2f} ({row['moved_pct_of_range']:+.1f}%)", fontsize=8)
        ax.tick_params(labelsize=7)
        ax.grid(alpha=0.2)

    p3 = out_dir / "03_all_params_grid.png"
    fig.savefig(p3, dpi=dpi)
    plt.close(fig)
    generated.append(p3)

    # ------------------------------------------------------------------
    # Chart 04: Cumulative drift_z(k) & Omnibus chi2/D Evolution
    # ------------------------------------------------------------------
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 9.5), sharex=True, constrained_layout=True)
    fig.suptitle(f"累積信號演化曲線 — {label}", fontsize=13, fontweight="bold")
    n_evo = min(10, D)
    cmap = plt.get_cmap("tab10")
    eval_iters = info["eval_iters"]
    cum_dz_eval = info["cum_dz_eval"]
    for idx in range(n_evo):
        row = rows[idx]
        col = name_to_col[row["name"]]
        ax1.plot(
            eval_iters,
            cum_dz_eval[:, col],
            color=cmap(idx % 10),
            linewidth=1.6,
            label=f"{row['name']} ({row['drift_z']:+.2f})",
        )
    ax1.axhline(0.0, color="black", linewidth=0.9)
    for zv, col_z in ((1.96, "#e67e22"), (-1.96, "#e67e22"), (2.58, "#c0392b"), (-2.58, "#c0392b")):
        ax1.axhline(zv, color=col_z, linestyle="--", linewidth=1.0, alpha=0.8)
    _add_resumes(ax1)
    ax1.set_ylabel("Cumulative drift_z(k)")
    ax1.set_title(f"Top-{n_evo} 參數累積 drift_z 隨迭代次數變化")
    ax1.grid(alpha=0.25)
    ax1.legend(loc="upper left", bbox_to_anchor=(1.01, 1.0), fontsize=8)

    ax2.plot(eval_iters, info["cum_chi2_ratio_eval"], color="#1f618d", linewidth=1.8, label="χ² / dof (純雜訊期望 = 1.0)")
    ax2.axhline(1.0, color="#555555", linestyle="--", linewidth=1.0)
    crit_95 = float(sp_stats.chi2.ppf(0.95, D)) / float(max(1, D))
    crit_99 = float(sp_stats.chi2.ppf(0.99, D)) / float(max(1, D))
    ax2.axhline(crit_95, color="#e67e22", linestyle=":", linewidth=1.1, label=f"p=0.05 門檻 ({crit_95:.2f})")
    ax2.axhline(crit_99, color="#c0392b", linestyle=":", linewidth=1.1, label=f"p=0.01 門檻 ({crit_99:.2f})")
    _add_resumes(ax2)
    ax2.set_xlabel("Iteration (pairs)")
    ax2.set_ylabel("Omnibus χ² / dof")
    ax2.set_title("全局多變量檢定 Omnibus χ² / dof 演化（>1.0 代表全向量含真實梯度信號）")
    ax2.grid(alpha=0.25)
    ax2_r = ax2.twinx()
    ax2_r.plot(eval_iters, info["cum_neglog10p_eval"], color="#8e44ad", linewidth=1.3, alpha=0.75, linestyle="-.", label="-log10(p)")
    ax2_r.set_ylabel("-log10(p)", color="#8e44ad")
    h1, l1 = ax2.get_legend_handles_labels()
    h2, l2 = ax2_r.get_legend_handles_labels()
    ax2.legend(h1 + h2, l1 + l2, loc="upper left", fontsize=8)

    p4 = out_dir / "04_drift_z_evolution.png"
    fig.savefig(p4, dpi=dpi)
    plt.close(fig)
    generated.append(p4)

    # ------------------------------------------------------------------
    # Chart 05: Half-Split Reproducibility Scatter (H1 vs H2)
    # ------------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(10.5, 9), constrained_layout=True)
    x_h1 = np.array([r["dz_h1"] for r in rows], dtype=np.float64)
    y_h2 = np.array([r["dz_h2"] for r in rows], dtype=np.float64)
    lim = max(3.0, float(np.max(np.abs(np.concatenate([x_h1, y_h2])))) + 0.5)

    ax.axhspan(0, lim, xmin=0.5, xmax=1.0, color="#eafaf1", alpha=0.5)
    ax.axhspan(-lim, 0, xmin=0.0, xmax=0.5, color="#eafaf1", alpha=0.5)
    ax.axhspan(0, lim, xmin=0.0, xmax=0.5, color="#fdedec", alpha=0.45)
    ax.axhspan(-lim, 0, xmin=0.5, xmax=1.0, color="#fdedec", alpha=0.45)
    ax.axhline(0.0, color="#444444", linewidth=0.9)
    ax.axvline(0.0, color="#444444", linewidth=0.9)
    ax.plot([-lim, lim], [-lim, lim], color="#7f8c8d", linestyle="--", linewidth=1.0, label="y = x")

    same_mask = (x_h1 * y_h2) > 0
    ax.scatter(x_h1[same_mask], y_h2[same_mask], color="#27ae60", s=55, edgecolor="black", linewidth=0.6, label=f"同向 ({int(np.sum(same_mask))}/{D})", zorder=4)
    ax.scatter(x_h1[~same_mask], y_h2[~same_mask], color="#c0392b", s=55, marker="X", edgecolor="black", linewidth=0.6, label=f"反向 ({int(np.sum(~same_mask))}/{D})", zorder=4)

    for r in rows:
        if abs(r["drift_z"]) >= 1.0 or abs(r["dz_h1"]) >= 1.2 or abs(r["dz_h2"]) >= 1.2:
            ax.annotate(
                _short_param_name(r["name"], 22),
                (r["dz_h1"], r["dz_h2"]),
                textcoords="offset points",
                xytext=(5, 4),
                fontsize=7.5,
            )

    ax.set_xlim(-lim, lim)
    ax.set_ylim(-lim, lim)
    ax.set_xlabel("前半段 drift_z (H1)")
    ax.set_ylabel("後半段 drift_z (H2)")
    ax.set_title(
        f"前後半段可重複性檢驗 (H1 vs H2) — Pearson r={info['h1_h2_r']:+.3f} (p={info['h1_h2_r_p']:.3f}), "
        f"Cosine={info['h1_h2_cos']:+.3f}, 同號={info['n_sign_agree']}/{info['n_sign_tested']} (p={info['sign_agree_p']:.3f})",
        fontsize=11,
        fontweight="bold",
    )
    ax.grid(alpha=0.25)
    ax.legend(loc="upper left", fontsize=9)

    p5 = out_dir / "05_half_split_consistency.png"
    fig.savefig(p5, dpi=dpi)
    plt.close(fig)
    generated.append(p5)

    # ------------------------------------------------------------------
    # Chart 06: SPSA Schedule Decay & Random-Walk Variance Budget
    # ------------------------------------------------------------------
    fig, axes6 = plt.subplots(2, 2, figsize=(15, 10), constrained_layout=True)
    fig.suptitle(f"SPSA 排程衰減與隨機遊走能量預算 — {label}", fontsize=13, fontweight="bold")

    # A: normalized schedule curves
    ax = axes6[0, 0]
    k_grid = np.linspace(1, max(2, N_total), 400)
    c_ratio = np.power(N_total / k_grid, info["gamma"])
    c_norm = c_ratio / c_ratio[0]
    a_ratio = ((info["A"] + 1.0) / (info["A"] + k_grid)) ** info["alpha"]
    step_norm = a_ratio / np.maximum(1e-12, c_norm)
    step_norm = step_norm / step_norm[0]
    ax.plot(k_grid, c_norm, color="#2980b9", linewidth=1.8, label="c_k / c_1 (擾動半徑)")
    ax.plot(k_grid, a_ratio, color="#27ae60", linewidth=1.8, label="a_k / a_1 (學習率)")
    ax.plot(k_grid, step_norm, color="#c0392b", linewidth=1.8, label="step_k / step_1 (步長 a_k/c_k)")
    ax.axvline(k_now, color="#8e44ad", linestyle="--", linewidth=1.5, label=f"目前 k={k_now:,} ({100.0*k_now/max(1,N_total):.1f}%)")
    ax.set_xlabel("Iteration k")
    ax.set_ylabel("相對於 k=1 之倍率")
    ax.set_title(f"Fishtest 排程曲線 (A={info['A']:.0f}, α={info['alpha']}, γ={info['gamma']})")
    ax.grid(alpha=0.25)
    ax.legend(loc="best", fontsize=8)

    # B: cumulative RW variance budget
    ax = axes6[0, 1]
    k_int = np.arange(1, max(2, N_total) + 1, dtype=np.float64)
    s_all = (1.0 / np.power(info["A"] + k_int, info["alpha"])) / np.power(N_total / k_int, info["gamma"])
    s2_cum_pct = 100.0 * np.cumsum(s_all * s_all) / max(1e-12, float(np.sum(s_all * s_all)))
    idx_sub = np.linspace(0, len(k_int) - 1, 400, dtype=int)
    ax.plot(k_int[idx_sub], s2_cum_pct[idx_sub], color="#1f618d", linewidth=2.0, label="累積 RW² 能量消耗 (%)")
    ax.axvline(k_now, color="#8e44ad", linestyle="--", linewidth=1.5)
    spent_pct = float(s2_cum_pct[min(len(s2_cum_pct) - 1, max(0, k_now - 1))])
    ax.axhline(spent_pct, color="#8e44ad", linestyle=":", linewidth=1.2)
    ax.scatter([k_now], [spent_pct], color="#8e44ad", s=60, zorder=5)
    ax.text(
        k_now,
        spent_pct,
        f"  已跑 {100.0*k_now/max(1,N_total):.1f}% 局數\n  已消耗 {spent_pct:.1f}% 步長能量",
        va="top" if spent_pct > 55 else "bottom",
        fontsize=8.5,
        bbox={"boxstyle": "round,pad=0.2", "facecolor": "white", "alpha": 0.85},
    )
    ax.set_xlabel("Iteration k")
    ax.set_ylabel("累積 RW 變異數比例 (%)")
    ax.set_title(f"隨機遊走步長能量消耗進度 (剩餘能量 {100.0 - spent_pct:.1f}%)")
    ax.grid(alpha=0.25)
    ax.legend(loc="upper left", fontsize=8)

    # C: Actual |Δθ| / RW1σ_now bar chart
    ax = axes6[1, 0]
    rows_rw = sorted(rows, key=lambda r: r["norm_rw_dist"])
    y_rw = np.arange(D)
    nrw_vals = [r["norm_rw_dist"] for r in rows_rw]
    c_rw = ["#c0392b" if v >= 2.0 else ("#2980b9" if v >= 1.0 else "#95a5a6") for v in nrw_vals]
    ax.barh(y_rw, nrw_vals, color=c_rw, height=0.72)
    ax.axvline(1.0, color="#555555", linestyle="--", linewidth=1.0, label="1.0σ RW")
    ax.axvline(2.0, color="#c0392b", linestyle=":", linewidth=1.2, label="2.0σ RW")
    ax.set_yticks(y_rw)
    ax.set_yticklabels([_short_param_name(r["name"], 24) for r in rows_rw], fontsize=7.5)
    ax.set_xlabel("|last - t0| / RW1σ_now")
    ax.set_title("實際位移相對於理論 1σ 隨機遊走標準差之倍數")
    ax.grid(axis="x", alpha=0.25)
    ax.legend(loc="lower right", fontsize=8)

    # D: Theoretical step_last vs actual raw_rms (% of range)
    ax = axes6[1, 1]
    rows_rms = sorted(rows, key=lambda r: r["raw_rms"] / r["span"])
    y_r = np.arange(D)
    obs_rms_pct = [100.0 * r["raw_rms"] / r["span"] for r in rows_rms]
    theo_step_pct = [100.0 * r["step_last"] / r["span"] for r in rows_rms]
    ax.barh(y_r - 0.17, obs_rms_pct, height=0.34, color="#2980b9", label="實際單步 RMS (%rng)")
    ax.barh(y_r + 0.17, theo_step_pct, height=0.34, color="#e67e22", label="末段理論步長 |a_k/c_k| (%rng)")
    ax.set_yticks(y_r)
    ax.set_yticklabels([_short_param_name(r["name"], 24) for r in rows_rms], fontsize=7.5)
    ax.set_xlabel("% of parameter range per pair")
    ax.set_title("實際單步震盪 RMS 與末段理論步長對比")
    ax.grid(axis="x", alpha=0.25)
    ax.legend(loc="lower right", fontsize=8)

    p6 = out_dir / "06_schedule_and_budget.png"
    fig.savefig(p6, dpi=dpi)
    plt.close(fig)
    generated.append(p6)

    # ------------------------------------------------------------------
    # Chart 07: Parallel Match Telemetry & Throughput
    # ------------------------------------------------------------------
    fig, axes7 = plt.subplots(2, 2, figsize=(15, 10), constrained_layout=True)
    fig.suptitle(f"平行對局遙測與效能統計 — {label}", fontsize=13, fontweight="bold")

    # A: Rolling throughput (pairs/h)
    ax = axes7[0, 0]
    if T >= 5:
        dt_arr = np.diff(info["ts_arr"])
        valid_dt = np.where((dt_arr > 0.0) & (dt_arr <= 300.0), dt_arr, np.nan)
        t_win = max(20, min(300, T // 15))
        tp_list = []
        tp_x = []
        for i in range(t_win, len(valid_dt), max(1, len(valid_dt) // 250)):
            seg = valid_dt[i - t_win:i]
            ok = seg[~np.isnan(seg)]
            if len(ok) > 3 and np.sum(ok) > 0:
                tp_list.append(3600.0 * len(ok) / float(np.sum(ok)))
                tp_x.append(int(iter_nums[i]))
        if tp_list:
            ax.plot(tp_x, tp_list, color="#16a085", linewidth=1.6, label=f"Rolling throughput (win={t_win})")
            ax.axhline(info["rate_ps"] * 3600.0, color="#2c3e50", linestyle="--", linewidth=1.1, label=f"平均 = {info['rate_ps']*3600:.0f} pairs/h")
    _add_resumes(ax)
    ax.set_xlabel("Iteration (pairs)")
    ax.set_ylabel("pairs / hour")
    ax.set_title(f"即時吞吐率與加速比 ({info['speedup']:.2f}x, active={info['active_wall_s']/3600:.2f}h)")
    ax.grid(alpha=0.25)
    ax.legend(loc="best", fontsize=8)

    # B: Match pair elapsed_s distribution
    ax = axes7[0, 1]
    elapseds = info["elapseds"]
    if len(elapseds) > 0:
        p50 = float(np.median(elapseds))
        p90 = float(np.percentile(elapseds, 90))
        p99 = float(np.percentile(elapseds, 99))
        clipped = np.clip(elapseds, 0.0, max(p99 * 1.15, p50 * 2.5))
        ax.hist(clipped, bins=40, color="#3498db", edgecolor="white", alpha=0.85)
        ax.axvline(p50, color="#2c3e50", linestyle="--", linewidth=1.3, label=f"Median = {p50:.1f}s")
        ax.axvline(p90, color="#e67e22", linestyle=":", linewidth=1.3, label=f"p90 = {p90:.1f}s")
        ax.axvline(p99, color="#c0392b", linestyle="-.", linewidth=1.3, label=f"p99 = {p99:.1f}s")
        ax.legend(loc="best", fontsize=8)
    else:
        ax.text(0.5, 0.5, "無 match.elapsed_s 欄位", ha="center", va="center", transform=ax.transAxes)
    ax.set_xlabel("Pair elapsed time (s)")
    ax.set_ylabel("Count")
    ax.set_title("單組換色對弈耗時分佈")
    ax.grid(alpha=0.25)

    # C: Async lag distribution
    ax = axes7[1, 0]
    lags = info["lags"]
    if len(lags) > 0 and int(np.max(lags)) > 0:
        max_lag = int(np.max(lags))
        bins_l = np.arange(-0.5, min(50, max_lag) + 1.5, 1.0)
        ax.hist(np.clip(lags, 0, 50), bins=bins_l, color="#9b59b6", edgecolor="white", alpha=0.85)
        ax.axvline(float(np.mean(lags)), color="#2c3e50", linestyle="--", linewidth=1.2, label=f"mean={np.mean(lags):.2f}, p95={np.percentile(lags,95):.1f}, max={max_lag}")
        ax.legend(loc="best", fontsize=8)
    else:
        ax.text(0.5, 0.5, "Synchronous / Zero-lag (lag = 0)", ha="center", va="center", transform=ax.transAxes)
    ax.set_xlabel("Async staleness lag |spsa_iteration - probe_k|")
    ax.set_ylabel("Count")
    ax.set_title("非同步陳舊度 (Async Gradient Lag) 分佈")
    ax.grid(alpha=0.25)

    # D: Rolling decisive rate + worker balance info
    ax = axes7[1, 1]
    decisive_arr = (np.abs(info["scores"] - 0.5) > 1e-9).astype(np.float64) * 100.0
    roll_dec = _rolling_mean(decisive_arr, win)
    ax.plot(iter_nums, roll_dec, color="#e67e22", linewidth=1.5, label=f"Rolling 決戰率 (win={win})")
    ax.axhline(100.0 * info["decisive_count"] / max(1, T), color="#2c3e50", linestyle="--", linewidth=1.1, label=f"平均決戰率 = {100.0*info['decisive_count']/max(1,T):.1f}%")
    if info["workers"]:
        w_vals = list(info["workers"].values())
        ax.text(
            0.02,
            0.06,
            f"Workers={len(w_vals)} | pairs/worker: {min(w_vals)}..{max(w_vals)} (CV={100*info['worker_cv']:.1f}%)\nOpenings={info['unique_openings']:,}/{info['total_openings']:,}",
            transform=ax.transAxes,
            fontsize=8,
            bbox={"boxstyle": "round,pad=0.25", "facecolor": "white", "alpha": 0.85, "edgecolor": "#cccccc"},
        )
    _add_resumes(ax)
    ax.set_xlabel("Iteration (pairs)")
    ax.set_ylabel("Decisive pairs (%)")
    ax.set_title("對局決戰率趨勢與 Worker 負載均衡")
    ax.grid(alpha=0.25)
    ax.legend(loc="upper right", fontsize=8)

    p7 = out_dir / "07_match_telemetry.png"
    fig.savefig(p7, dpi=dpi)
    plt.close(fig)
    generated.append(p7)

    # ------------------------------------------------------------------
    # Chart 08: Block-Delta Parameter Correlation Heatmap
    # ------------------------------------------------------------------
    fig_dim = max(8.0, min(16.0, 0.42 * D + 3.0))
    fig, ax = plt.subplots(figsize=(fig_dim, fig_dim * 0.88), constrained_layout=True)
    order_idx = [name_to_col[r["name"]] for r in rows]
    corr_ord = info["corr_mat"][np.ix_(order_idx, order_idx)]
    im = ax.imshow(corr_ord, cmap="RdBu_r", vmin=-1.0, vmax=1.0, aspect="auto")
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("Block-Δθ Pearson Correlation r")
    labels_ord = [_short_param_name(r["name"], 22) for r in rows]
    ax.set_xticks(np.arange(D))
    ax.set_yticks(np.arange(D))
    ax.set_xticklabels(labels_ord, rotation=55, ha="right", fontsize=7.5)
    ax.set_yticklabels(labels_ord, fontsize=7.5)
    if D <= 30:
        for i in range(D):
            for j in range(D):
                val = corr_ord[i, j]
                if i != j and abs(val) >= 0.25:
                    ax.text(j, i, f"{val:.2f}", ha="center", va="center", fontsize=6.2, color="white" if abs(val) > 0.55 else "black")
    ax.set_title(f"參數區塊更新相關性矩陣 (依 |drift_z| 排序) — {label}", fontsize=12, fontweight="bold")

    p8 = out_dir / "08_param_correlation_heatmap.png"
    fig.savefig(p8, dpi=dpi)
    plt.close(fig)
    generated.append(p8)

    # ------------------------------------------------------------------
    # Chart 09: t0 (Start) vs constants.py (Code) vs Latest vs Tail Avg
    # ------------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(13.5, max(6.5, 0.34 * D + 1.8)), constrained_layout=True)
    rows_asc = list(reversed(rows))
    y_c = np.arange(D)
    code_pct = [100.0 * (r["code_default"] - r["t0"]) / r["span"] for r in rows_asc]
    last_pct = [r["moved_pct_of_range"] for r in rows_asc]
    tavg_pct = [100.0 * (r["tail_avg"] - r["t0"]) / r["span"] for r in rows_asc]
    rw_pct_c = [r["rw1s_now_pct"] for r in rows_asc]

    ax.barh(y_c, [2.0 * v for v in rw_pct_c], left=[-v for v in rw_pct_c], height=0.55, color="#ecf0f1", edgecolor="#bdc3c7", linewidth=0.7, label="±1σ RW (t0 基準)")
    ax.axvline(0.0, color="#2c3e50", linestyle="--", linewidth=1.1, label="t0 (Log Start)")
    for y_i, cp, lp, tp in zip(y_c, code_pct, last_pct, tavg_pct):
        ax.plot([0.0, lp], [y_i, y_i], color="#85c1e9", linewidth=2.0, zorder=2)
    ax.scatter(code_pct, y_c, marker="D", s=46, color="#27ae60", edgecolor="black", linewidth=0.5, label="constants.py (Current Code)", zorder=4)
    ax.scatter(tavg_pct, y_c, marker="s", s=38, color="#e67e22", edgecolor="black", linewidth=0.5, label="tail_avg", zorder=4)
    ax.scatter(last_pct, y_c, marker="o", s=54, color="#c0392b", edgecolor="black", linewidth=0.6, label=f"latest (iter {k_now:,})", zorder=5)

    ax.set_yticks(y_c)
    ax.set_yticklabels([f"{_short_param_name(r['name'], 24)} (z={r['drift_z']:+.1f})" for r in rows_asc], fontsize=8)
    ax.set_xlabel("相對於 Log 起始值 t0 的位移 (% of parameter range)")
    ax.set_title("基準線對比：Log 起點 (t0) vs 現行程式碼 (constants.py) vs 最新迭代 (latest) vs 尾段平均", fontsize=12, fontweight="bold")
    ax.grid(axis="x", alpha=0.25)
    ax.legend(loc="lower right", fontsize=8.5)

    p9 = out_dir / "09_start_vs_code_vs_latest.png"
    fig.savefig(p9, dpi=dpi)
    plt.close(fig)
    generated.append(p9)

    # ------------------------------------------------------------------
    # Optional Chart 10: Multi-Run Stouffer Consensus
    # ------------------------------------------------------------------
    if consensus is not None and len(extra_infos) > 0:
        c_rows = list(reversed(consensus["rows"]))
        fig, (ax_l, ax_r) = plt.subplots(1, 2, figsize=(15, max(6.5, 0.34 * D + 1.8)), constrained_layout=True)
        fig.suptitle("多輪平行 SPSA Stouffer Meta-Z 共識分析", fontsize=13, fontweight="bold")

        yc = np.arange(len(c_rows))
        mzs = [r["meta_z"] for r in c_rows]
        cols_m = ["#27ae60" if r["sign"] in ("ALL+", "ALL-") and abs(r["meta_z"]) >= 2.0 else ("#2980b9" if abs(r["meta_z"]) >= 2.0 else "#95a5a6") for r in c_rows]
        ax_l.barh(yc, mzs, color=cols_m, height=0.7)
        ax_l.axvline(0.0, color="black", linewidth=0.9)
        ax_l.axvline(1.96, color="#e67e22", linestyle="--", linewidth=1.0)
        ax_l.axvline(-1.96, color="#e67e22", linestyle="--", linewidth=1.0)
        ax_l.set_yticks(yc)
        ax_l.set_yticklabels([_short_param_name(r["name"], 24) for r in c_rows], fontsize=8)
        ax_l.set_xlabel("Stouffer meta_z")
        ax_l.set_title("跨 Run 合併顯著性 (綠色 = 全體同號且 |z|>=2)")
        ax_l.grid(axis="x", alpha=0.25)

        z_mat = np.array([r["zs"] for r in c_rows], dtype=np.float64)
        z_lim = max(3.0, float(np.max(np.abs(z_mat))))
        im_m = ax_r.imshow(z_mat, cmap="RdBu_r", vmin=-z_lim, vmax=z_lim, aspect="auto")
        fig.colorbar(im_m, ax=ax_r, fraction=0.046, pad=0.04, label="Per-Run drift_z")
        ax_r.set_xticks(np.arange(len(consensus["labels"])))
        ax_r.set_xticklabels([lbl[-16:] for lbl in consensus["labels"]], rotation=25, ha="right", fontsize=8)
        ax_r.set_yticks(yc)
        ax_r.set_yticklabels([r["sign"] for r in c_rows], fontsize=8)
        for ii in range(z_mat.shape[0]):
            for jj in range(z_mat.shape[1]):
                ax_r.text(jj, ii, f"{z_mat[ii, jj]:+.2f}", ha="center", va="center", fontsize=7.5, color="white" if abs(z_mat[ii, jj]) > 0.6 * z_lim else "black")
        ax_r.set_title("各 Run drift_z 與方向一致性")

        p10 = out_dir / "10_multirun_consensus.png"
        fig.savefig(p10, dpi=dpi)
        plt.close(fig)
        generated.append(p10)

    return generated


def format_text_report(
    info: dict[str, Any],
    *,
    consensus: dict[str, Any] | None = None,
) -> str:
    """Format comprehensive plain-text statistical report."""
    c = info["cleaned"]
    T = info["T"]
    N = info["N_total"]
    D = info["D"]
    hdr = info["hdr_first"]
    verdict = info["early_stop_verdict"]
    banner_rule = "=" * 88
    lines = [
        f"=== Deep SPSA Statistical Analysis: {c['label']} ({hdr.get('block', hdr.get('profile', '?'))}, eval_mode={info.get('eval_mode', 'hce')}) ===",
        banner_rule,
        f"STATUS BANNER : {info['status_banner']}",
        f"Verdict       : {verdict['code']} ({verdict['level'].upper()}) — {verdict['title']}",
        f"Triggered     : {', '.join(verdict['triggered_rules'])}",
    ]
    for note in verdict["notes"]:
        lines.append(f"Note          : {note}")
    lines += [
        banner_rule,
        f"Source Log : {c['path']} ({c['path'].stat().st_size / (1024*1024):.1f} MB)",
        (
            f"Data Clean : unique={T:,} iters (iter {c['min_iter']}..{c['max_iter']}, "
            f"coverage={c['coverage_pct']:.2f}%, missing={c['missing_iters']}, "
            f"dedup_dropped={c['dedup_dropped']}, malformed_lines={len(c['bad_lines'])})"
        ),
        (
            f"Progress   : {T:,}/{N:,} pairs ({2*T:,} games, {100.0*T/max(1,N):.2f}%) | "
            f"nodes={hdr.get('nodes', '?')} | r_scale={info['r_scale']} | "
            f"A={info['A']:.0f}, alpha={info['alpha']}, gamma={info['gamma']}"
        ),
        (
            f"Timing     : span {_format_ts(info['ts_arr'][0])} -> {_format_ts(info['ts_arr'][-1])} | "
            f"active={info['active_wall_s']/3600:.2f}h (wall={info['total_wall_s']/3600:.2f}h) | "
            f"rate={info['rate_ps']:.4f} pairs/s ({info['rate_ps']*3600:.0f} pairs/h, {info['rate_ps']*7200:.0f} games/h) | "
            f"ETA={info['eta_h']:.1f}h"
        ),
    ]
    if len(info["elapseds"]) > 0:
        w_vals = list(info["workers"].values())
        w_span = f"{min(w_vals)}..{max(w_vals)} (CV={100*info['worker_cv']:.1f}%)" if w_vals else "n/a"
        lines.append(
            f"Parallel   : elapsed mean={np.mean(info['elapseds']):.2f}s med={np.median(info['elapseds']):.2f}s "
            f"p90={np.percentile(info['elapseds'], 90):.2f}s p99={np.percentile(info['elapseds'], 99):.2f}s | "
            f"speedup={info['speedup']:.2f}x | workers={w_span} | "
            f"lag mean={np.mean(info['lags']):.2f} p95={np.percentile(info['lags'], 95):.1f} max={int(np.max(info['lags']))}"
        )
    lines.append(
        f"Match/Noise: openings={info['unique_openings']:,}/{info['total_openings']:,} | "
        f"penta[LL,LD,DD/WL,WD,WW]={info['penta']} (pov_mismatch_repaired={info['penta_pov_mismatch']}) | "
        f"decisive={100.0*info['decisive_count']/max(1,T):.1f}% | Var(W-L)={info['var_wl']:.4f}"
    )
    lines.append(
        f"Score Audit: mean_score={info['mean_score']:.5f} (SE={info['score_se']:.5f}, z={info['score_z']:+.2f}, p={info['score_p']:.4f}) | "
        f"sd_ratio={info['sd_ratio']:.4f} | lag1_ACF={info['lag1_score_acf']:+.4f} | runs_z={info['runs_z']:+.2f} (p={info['runs_p']:.4f})"
    )

    sig_20 = info["sig_z20_count"]
    sig_25 = info["sig_z25_count"]
    sig_30 = info["sig_z30_count"]
    fdr_10 = info["fdr_q10_count"]
    fdr_05 = info["fdr_q05_count"]
    lines.append(
        f"Global Test: Omnibus chi2={info['chi2_stat']:.2f} (dof={D}, ratio={info['chi2_ratio']:.2f}, p={info['chi2_p']:.3e}) | "
        f"|z|>=2.0/2.5/3.0: {sig_20}/{sig_25}/{sig_30} axes | BH-FDR q<0.10/0.05: {fdr_10}/{fdr_05} axes"
    )
    lines.append(
        f"Half-Split : H1 vs H2 drift_z Pearson r={info['h1_h2_r']:+.3f} (p={info['h1_h2_r_p']:.4f}) | "
        f"disp_cos={info['h1_h2_cos']:+.3f} | sign_agree={info['n_sign_agree']}/{info['n_sign_tested']} (p={info['sign_agree_p']:.4f}) | "
        f"RW_budget_spent={info['global_budget_pct']:.1f}% | scale_shift={info['scale_shift_pct']:+.2f}%"
    )

    lines.append("\n--- Sessions Breakdown ---")
    for s in info["sessions"]:
        lines.append(
            f"  S{s['session_id']}: iter {s['iter_start']:>6d}..{s['iter_end']:<6d} ({s['pairs']:>5d} pairs) | "
            f"{_short_ts(s['ts_start'])} -> {_short_ts(s['ts_end'])} | "
            f"active={s['active_min']:5.1f}m (wall={s['wall_min']:5.1f}m) | {s['rate_ph']:5.0f} pairs/h | score={s['mean_score']:.4f}"
        )

    if info["quartiles"]:
        lines.append("\n--- Quartile Match Progression ---")
        for q in info["quartiles"]:
            lines.append(
                f"  {q['label']} ({q['iter_range']:>13s}): pairs={q['pairs']:>5d} | "
                f"mean_score={q['mean_score']:.4f} | decisive={q['decisive_pct']:4.1f}% | "
                f"Var(W-L)={q['var_wl']:.3f} | penta={q['penta']}"
            )

    lines.append(
        f"\n{'param':29s} {'t0':>6s} {'code':>6s} {'last':>8s} {'t_avg':>8s} {'d_t0':>8s} {'%rng':>7s} "
        f"{'drift_z':>8s} {'q_FDR':>7s} {'dz_H1':>6s} {'dz_H2':>6s} {'RW1s%':>6s} {'|d|/RW':>6s} {'conv':>5s} {'flag':>5s}"
    )
    for r in info["param_rows"]:
        sig = "***" if abs(r["drift_z"]) >= 3.0 else ("**" if abs(r["drift_z"]) >= 2.5 else ("*" if abs(r["drift_z"]) >= 2.0 else ""))
        flag = f"{r['bound_flag']}{sig}".strip()
        lines.append(
            f"{r['name']:29s} {r['t0']:6.0f} {r['code_default']:6.0f} {r['last']:8.2f} {r['tail_avg']:8.2f} "
            f"{r['delta_t0']:+8.2f} {r['moved_pct_of_range']:+6.2f}% {r['drift_z']:+8.2f} {r['q_val']:7.3f} "
            f"{r['dz_h1']:+6.2f} {r['dz_h2']:+6.2f} {r['rw1s_now_pct']:5.1f}% {r['norm_rw_dist']:5.2f} {r['conv_ratio']:5.2f} {flag:>5s}"
        )

    if info["top_corr_pairs"]:
        lines.append("\n--- Top Block-Delta Parameter Correlations ---")
        for cp in info["top_corr_pairs"][:8]:
            lines.append(f"  {cp['a']:29s} <-> {cp['b']:29s} : r={cp['r']:+.3f}")

    if consensus is not None:
        lines.append(f"\n=== Multi-Run Consensus ({len(consensus['labels'])} runs, Stouffer meta_z) ===")
        for crow in consensus["rows"]:
            z_cols = " ".join(f"{z:+7.2f}" for z in crow["zs"])
            lines.append(f"  {crow['name']:29s} {z_cols}  {crow['sign']:>4s}  meta_z={crow['meta_z']:+7.2f} (p={crow['meta_p']:.4f})")

    lines.append(f"\nLatest candidate (SF style) : {info['latest_params']}")
    sig_only = {k: v for k, v in info["latest_significant_params"].items() if v != int(round(info["metas"][k].t0))}
    lines.append(f"Latest significant (|z|>={info['z_threshold']:.1f} vs t0): {sig_only}")
    lines.append(f"Averaged candidate (tail)   : {info['averaged_params']}")
    return "\n".join(lines)


def format_markdown_report(
    info: dict[str, Any],
    charts: Sequence[Path],
    *,
    consensus: dict[str, Any] | None = None,
) -> str:
    """Format rich Markdown report referencing generated PNG charts."""
    c = info["cleaned"]
    T = info["T"]
    N = info["N_total"]
    D = info["D"]
    hdr = info["hdr_first"]
    verdict = info["early_stop_verdict"]
    alert_map = {"red": "CAUTION", "yellow": "WARNING", "green": "TIP", "blue": "NOTE"}
    alert_kind = alert_map.get(verdict["level"], "NOTE")
    lines = [
        f"# SPSA 深度統計分析報告 — `{c['label']}`",
        "",
        f"> [!{alert_kind}] **{verdict['code']}** — {verdict['title']}",
        f"> `{info['status_banner']}`",
        f"> - **觸發條件**：{', '.join(f'`{t}`' for t in verdict['triggered_rules'])}",
        f"> - **建議處置**：{verdict['recommendation']}",
    ]
    for note in verdict["notes"]:
        lines.append(f"> - **備註**：{note}")
    lines += [
        "",
        "## 1. 執行摘要與資料清洗",
        "",
        "| 項目 | 數值 |",
        "| :--- | :--- |",
        f"| **Profile / Block** | `{hdr.get('profile', '?')}` / `{hdr.get('block', '?')}` |",
        f"| **進度** | **{T:,} / {N:,} pairs**（{2*T:,} 局，{100.0*T/max(1,N):.2f}%） |",
        f"| **資料清洗** | 原始 {c['raw_iter_count']:,} 筆，回滾去重 {c['dedup_dropped']} 筆，壞行略過 {len(c['bad_lines'])} 行，缺漏 {c['missing_iters']} 筆（覆蓋率 {c['coverage_pct']:.2f}%） |",
        f"| **時間範圍** | `{_format_ts(info['ts_arr'][0])}` → `{_format_ts(info['ts_arr'][-1])}` |",
        f"| **實際計算 / 總跨度** | **{info['active_wall_s']/3600:.2f} h** / {info['total_wall_s']/3600:.2f} h（ETA 剩餘 {info['eta_h']:.1f} h） |",
        f"| **吞吐效能** | {info['rate_ps']:.4f} pairs/s（**{info['rate_ps']*3600:.0f} pairs/h**，{info['rate_ps']*7200:.0f} games/h），平行加速比 **{info['speedup']:.2f}x** |",
        f"| **Pentanomial `[LL,LD,DD/WL,WD,WW]`** | `{info['penta']}`（決戰率 **{100.0*info['decisive_count']/max(1,T):.1f}%**，Var(W-L)={info['var_wl']:.4f}，修復 POV 錯位 {info['penta_pov_mismatch']:,} 筆） |",
        f"| **Score 檢定** | `mean={info['mean_score']:.5f}`（`z={info['score_z']:+.2f}`, `p={info['score_p']:.4f}`），`sd_ratio={info['sd_ratio']:.4f}`，`lag1_ACF={info['lag1_score_acf']:+.4f}` |",
        f"| **全局多變量檢定 (Omnibus)** | **$\\chi^2 = {info['chi2_stat']:.2f}$**（dof={D}，**ratio={info['chi2_ratio']:.2f}**，**p={info['chi2_p']:.3e}**） |",
        f"| **前後半段一致性 (H1 vs H2)** | `r={info['h1_h2_r']:+.3f}`（`p={info['h1_h2_r_p']:.4f}`），位移餘弦 `cos={info['h1_h2_cos']:+.3f}`，同向 **{info['n_sign_agree']}/{info['n_sign_tested']}**（`p={info['sign_agree_p']:.4f}`） |",
        f"| **SPSA 能量預算消耗** | 已消耗 **{info['global_budget_pct']:.1f}%**（剩餘 **{100.0-info['global_budget_pct']:.1f}%** 隨機遊走變異數預算） |",
        "",
        "## 2. 分段執行紀錄",
        "",
        "| Session | Iteration 區間 | Pairs | 起訖時間 | Active (min) | 速率 (pairs/h) | Mean Score |",
        "| :--- | :--- | ---: | :--- | ---: | ---: | ---: |",
    ]
    for s in info["sessions"]:
        lines.append(
            f"| S{s['session_id']} | {s['iter_start']:,}..{s['iter_end']:,} | {s['pairs']:,} | "
            f"{_short_ts(s['ts_start'])} → {_short_ts(s['ts_end'])} | {s['active_min']:.1f} | {s['rate_ph']:.0f} | {s['mean_score']:.4f} |"
        )

    lines += [
        "",
        "## 3. 參數詳表（依 `|drift_z|` 排序，全部錨定於起始 `t0`）",
        "",
        "| 參數 | t0 | constants.py | latest | tail_avg | Δ(t0) | %rng | drift_z | q(FDR) | H1 | H2 | RW1σ% | |Δ|/RW | Flag |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |",
    ]
    for r in info["param_rows"]:
        sig = "***" if abs(r["drift_z"]) >= 3.0 else ("**" if abs(r["drift_z"]) >= 2.5 else ("*" if abs(r["drift_z"]) >= 2.0 else ""))
        flag = f"{r['bound_flag']}{sig}".strip() or "—"
        lines.append(
            f"| `{r['name']}` | {r['t0']:.0f} | {r['code_default']:.0f} | {r['last']:.2f} | {r['tail_avg']:.2f} | "
            f"{r['delta_t0']:+.2f} | {r['moved_pct_of_range']:+.2f}% | {r['drift_z']:+.2f} | {r['q_val']:.3f} | "
            f"{r['dz_h1']:+.2f} | {r['dz_h2']:+.2f} | {r['rw1s_now_pct']:.1f}% | {r['norm_rw_dist']:.2f} | {flag} |"
        )

    if consensus is not None:
        lines += ["", "## 4. 多輪 Stouffer Meta-Z 共識", "", "| 參數 | Sign | Meta-Z | Meta-P |", "| :--- | :---: | ---: | ---: |"]
        for crow in consensus["rows"][:15]:
            lines.append(f"| `{crow['name']}` | {crow['sign']} | {crow['meta_z']:+.2f} | {crow['meta_p']:.4f} |")

    lines += ["", "## 5. 統計圖表", ""]
    for cp in charts:
        lines.append(f"### `{cp.name}`")
        lines.append(f"![{cp.stem}]({cp.name})")
        lines.append("")
    return "\n".join(lines)


def _json_safe_summary(info: dict[str, Any], consensus: dict[str, Any] | None = None) -> dict[str, Any]:
    c = info["cleaned"]
    out: dict[str, Any] = {
        "label": c["label"],
        "source_log": str(c["path"]),
        "profile": info["hdr_first"].get("profile"),
        "block": info["hdr_first"].get("block"),
        "nodes": info["hdr_first"].get("nodes"),
        "status_banner": info["status_banner"],
        "early_stop_verdict": info["early_stop_verdict"],
        "progress": {
            "unique_pairs": info["T"],
            "total_pairs": info["N_total"],
            "games": 2 * info["T"],
            "k_now": info["k_now"],
            "raw_iter_count": c["raw_iter_count"],
            "dedup_dropped": c["dedup_dropped"],
            "bad_lines": len(c["bad_lines"]),
            "missing_iters": c["missing_iters"],
            "coverage_pct": round(c["coverage_pct"], 4),
        },
        "telemetry": {
            "active_wall_s": round(info["active_wall_s"], 2),
            "total_wall_s": round(info["total_wall_s"], 2),
            "rate_ps": round(info["rate_ps"], 6),
            "speedup": round(info["speedup"], 3),
            "eta_h": round(info["eta_h"], 3),
            "penta": info["penta"],
            "penta_pov_mismatch_repaired": info["penta_pov_mismatch"],
            "var_wl": round(info["var_wl"], 6),
            "var_pair": round(info["var_pair"], 6),
            "mean_score": round(info["mean_score"], 6),
            "score_z": round(info["score_z"], 4),
            "score_p": info["score_p"],
            "sd_ratio": round(info["sd_ratio"], 6) if math.isfinite(info["sd_ratio"]) else None,
            "lag1_score_acf": round(info["lag1_score_acf"], 6),
            "runs_z": round(info["runs_z"], 4),
            "runs_p": info["runs_p"],
            "sessions": info["sessions"],
            "quartiles": info["quartiles"],
        },
        "global_tests": {
            "omnibus_chi2": round(info["chi2_stat"], 4),
            "dof": info["D"],
            "chi2_ratio": round(info["chi2_ratio"], 4),
            "chi2_p": info["chi2_p"],
            "h1_h2_pearson_r": round(info["h1_h2_r"], 4),
            "h1_h2_pearson_p": info["h1_h2_r_p"],
            "h1_h2_cosine": round(info["h1_h2_cos"], 4),
            "sign_agree": info["n_sign_agree"],
            "sign_tested": info["n_sign_tested"],
            "sign_agree_p": info["sign_agree_p"],
            "rw_budget_spent_pct": round(info["global_budget_pct"], 2),
            "sig_z20_count": info["sig_z20_count"],
            "fdr_q10_count": info["fdr_q10_count"],
            "scale_shift_pct": round(info["scale_shift_pct"], 4),
        },
        "params": info["param_rows"],
        "top_corr_pairs": info["top_corr_pairs"],
        "latest_params": info["latest_params"],
        "latest_significant_params": info["latest_significant_params"],
        "averaged_params": info["averaged_params"],
        "significant_params": info["significant_params"],
    }
    if info.get("ema_params"):
        out["ema_params"] = info["ema_params"]
    if consensus is not None:
        out["consensus"] = consensus
    return out


def analyze_and_plot(
    log_path: Path | str,
    *,
    out_dir: Path | str | None = None,
    tail_fraction: float = 0.5,
    weight_mode: str = "linear",
    z_threshold: float = 2.0,
    rolling_window: int = 0,
    top_k: int = 12,
    dpi: int = 150,
    no_charts: bool = False,
    extra_log_paths: Sequence[Path | str] | None = None,
    warn: bool = True,
) -> dict[str, Any]:
    """Load, compute deep SPSA stats, optionally generate charts/reports, and return results."""
    primary_path = Path(log_path)
    log_paths: list[Path] = [primary_path]
    if extra_log_paths:
        for p in extra_log_paths:
            ep = Path(p)
            if ep.exists():
                log_paths.append(ep)

    cleaned_all = [load_and_clean_log(p, warn=warn) for p in log_paths]
    infos = [
        compute_deep_stats(
            cl,
            tail_fraction=tail_fraction,
            weight_mode=weight_mode,
            z_threshold=z_threshold,
            rolling_window=rolling_window,
        )
        for cl in cleaned_all
    ]
    primary = infos[0]
    extras = infos[1:]
    consensus = compute_multirun_consensus(infos, z_threshold=z_threshold) if len(infos) > 1 else None

    out_dir_path: Path | None = None
    charts: list[Path] = []
    if out_dir is not None:
        out_dir_path = Path(out_dir)
        out_dir_path.mkdir(parents=True, exist_ok=True)
        if not no_charts:
            charts = generate_charts(
                primary,
                out_dir_path,
                top_k=top_k,
                dpi=dpi,
                consensus=consensus,
                extra_infos=extras,
            )
        txt_report = format_text_report(primary, consensus=consensus)
        (out_dir_path / "spsa_report.txt").write_text(txt_report + "\n", encoding="utf-8", newline="\n")
        md_report = format_markdown_report(primary, charts, consensus=consensus)
        (out_dir_path / "spsa_report.md").write_text(md_report + "\n", encoding="utf-8", newline="\n")

    return {
        "primary": primary,
        "extras": extras,
        "consensus": consensus,
        "charts": charts,
        "out_dir": out_dir_path,
    }


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("logs", nargs="+", type=Path, help="One or more SPSA JSONL logs (first is primary)")
    ap.add_argument("--out-dir", type=Path, default=None, help="Output directory for report & charts")
    ap.add_argument("--tail", type=float, default=0.5, help="Tail fraction for Polyak-Ruppert average")
    ap.add_argument("--weight-mode", choices=["linear", "uniform"], default="linear")
    ap.add_argument("--z-threshold", type=float, default=2.0, help="Significance threshold for |drift_z|")
    ap.add_argument("--rolling-window", type=int, default=0, help="Rolling window (0 = auto)")
    ap.add_argument("--top-k", type=int, default=12, help="Top parameters in detailed trajectory grid")
    ap.add_argument("--dpi", type=int, default=150, help="PNG chart DPI")
    ap.add_argument("--no-charts", action="store_true", help="Skip PNG generation and emit text/JSON only")
    args = ap.parse_args(list(argv) if argv is not None else None)

    primary_path: Path = args.logs[0]
    out_dir = args.out_dir or (ROOT / "tournament_analysis" / f"spsa_report_{primary_path.stem}")
    out_dir.mkdir(parents=True, exist_ok=True)

    cleaned_all = [load_and_clean_log(p, warn=True) for p in args.logs]
    infos = [
        compute_deep_stats(
            cl,
            tail_fraction=args.tail,
            weight_mode=args.weight_mode,
            z_threshold=args.z_threshold,
            rolling_window=args.rolling_window,
        )
        for cl in cleaned_all
    ]
    primary = infos[0]
    extras = infos[1:]
    consensus = compute_multirun_consensus(infos, z_threshold=args.z_threshold) if len(infos) > 1 else None

    charts: list[Path] = []
    if not args.no_charts:
        charts = generate_charts(
            primary,
            out_dir,
            top_k=args.top_k,
            dpi=args.dpi,
            consensus=consensus,
            extra_infos=extras,
        )

    txt_report = format_text_report(primary, consensus=consensus)
    print(txt_report, flush=True)

    (out_dir / "spsa_report.txt").write_text(txt_report + "\n", encoding="utf-8", newline="\n")
    md_report = format_markdown_report(primary, charts, consensus=consensus)
    (out_dir / "spsa_report.md").write_text(md_report + "\n", encoding="utf-8", newline="\n")
    summary_obj = _json_safe_summary(primary, consensus=consensus)
    (out_dir / "spsa_summary.json").write_text(
        json.dumps(summary_obj, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    (out_dir / "latest_candidate.json").write_text(
        json.dumps(primary["latest_params"], indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    print(f"\n[ok] Wrote report, summary JSON, and {len(charts)} PNG charts -> {out_dir}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
