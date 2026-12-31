#!/usr/bin/env python3
"""Summarise an Async HCE-SPSA JSONL log with fault-tolerant parsing and meta-analysis.

Pure Python (no engine import, no JIT):
  * Recovers complete JSON objects across Google Drive FUSE concatenated/partial lines.
  * Computes Polyak-Ruppert tail averages (linear or uniform) + significance-gated
    candidates (`significant_params` where |drift_z| >= z_threshold).
  * Reports random-walk 1-sigma bounds (RW1s%), boundary hits, and eval scale drift.
  * Supports multi-run sample-weighted Stouffer meta_z consensus across sibling runs.
"""
from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Sequence

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tune_eval_match.param_config import get_spec  # noqa: E402
from tune_search.stats import drift_z, merge_penta, penta_moments  # noqa: E402

SCALE_DRIFT_PREFIXES = (
    "MAT_",
    "KING_DANGER_OUT_",
    "IMBALANCE_SCALE_",
    "SPACE_SCALE_",
    "EG_SAFETY_SCALE",
)


def load_records(path: Path, *, warn: bool = True) -> tuple[list[dict], list[dict], list[int]]:
    """Load start/resume headers and iteration rows, recovering FUSE-glitched lines."""
    rows: list[dict] = []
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
    iters = [r for r in rows if r.get("event") == "iteration"]
    return starts, iters, bad_lines


def load_iterations(path: Path, *, warn: bool = False) -> list[dict]:
    """Return all recovered ``event=='iteration'`` rows from ``path``."""
    _starts, iters, _bad = load_records(path, warn=warn)
    return iters


def _theta_of(row: dict, names: Sequence[str]) -> dict[str, float]:
    theta = row.get("theta")
    if theta:
        return {n: float(theta[n]) for n in names}
    return {n: float(row["updated_params"][n]) for n in names}


def _bound_flag(val: float, minimum: float, maximum: float) -> str:
    if val <= minimum + 1e-6:
        return "MIN"
    if val >= maximum - 1e-6:
        return "MAX"
    return ""


def summarize(
    iterations: Sequence[dict],
    tail_fraction: float = 0.5,
    weight_mode: str = "linear",
    z_threshold: float = 2.0,
    *,
    block: str | None = None,
) -> dict[str, Any]:
    """Summarize iteration rows into drift statistics and Polyak-Ruppert candidates."""
    if not iterations:
        raise ValueError("log contains no iteration records")
    first_row = iterations[0]
    last_row = iterations[-1]
    raw_names = first_row.get("params")
    if not raw_names:
        theta_obj = first_row.get("theta") or first_row.get("updated_params") or {}
        raw_names = list(theta_obj.keys())
    names = list(raw_names)
    scores = [float(r["score_plus"]) for r in iterations]
    pairs_per_batch = int(first_row.get("match_pairs", max(1, int(first_row["games"]) // 2)))

    # Detect Adam-SPSA momentum and apply exact AR(1) long-run variance factor:
    # Var(sum_t step_t) = ((1 + beta1) / (1 - beta1)) * sum_t Var(step_t).
    # Without this factor, drift_z is inflated by sqrt((1+b1)/(1-b1)) (~3.51x at b1=0.85).
    algo_tag = str(last_row.get("algo", "") or first_row.get("algo", "") or "").strip().lower()
    spsa_algo_val = str(last_row.get("spsa_algo", "") or first_row.get("spsa_algo", "") or "").strip().lower()
    is_adam_spsa = (
        spsa_algo_val in ("adam", "adam_ortho")
        or algo_tag.startswith("adam_")
        or ("lr_k" in last_row and "a_k" not in last_row)
    )
    adam_beta1 = float(last_row.get("beta1", first_row.get("beta1", 0.85))) if is_adam_spsa else 0.0
    lrv_sqrt = math.sqrt((1.0 + adam_beta1) / max(1e-6, 1.0 - adam_beta1)) if is_adam_spsa else 1.0

    penta_parts = [r["match"]["penta"] for r in iterations if r.get("match", {}).get("penta")]
    if penta_parts:
        total_penta = merge_penta(penta_parts)
        _, _, var_pair = penta_moments(total_penta)
    else:
        total_penta = None
        var_pair = 0.08
    expected_sd = math.sqrt(var_pair / pairs_per_batch)
    observed_sd = statistics.pstdev(scores) if len(scores) > 1 else float("nan")

    tail_n = max(1, int(round(len(iterations) * float(tail_fraction))))
    tail = iterations[-tail_n:]
    averaged: dict[str, int] = {}
    significant: dict[str, int] = {}
    latest: dict[str, int] = {}
    latest_sig: dict[str, int] = {}
    ema_out: dict[str, int] = {}
    has_theta_ema = isinstance(last_row.get("theta_ema"), dict)
    report: list[dict[str, Any]] = []
    scale_moves: list[tuple[str, float]] = []

    for name in names:
        spec = get_spec(name, block=block)
        tail_values = [_theta_of(r, names)[name] for r in tail]
        if weight_mode == "linear":
            weights = list(range(1, len(tail_values) + 1))
            avg = sum(v * w for v, w in zip(tail_values, weights)) / sum(weights)
        else:
            avg = sum(tail_values) / len(tail_values)

        avg_i = int(round(min(spec.maximum, max(spec.minimum, avg))))
        averaged[name] = avg_i

        updates = [float(r["raw_updates"][name]) for r in iterations if "raw_updates" in r]
        dz = (drift_z(updates) / lrv_sqrt) if updates else 0.0

        first = (
            _theta_of(first_row, names)[name] - float(first_row["raw_updates"][name])
            if "raw_updates" in first_row
            else float(spec.default)
        )
        t0_i = int(round(min(spec.maximum, max(spec.minimum, first))))
        significant[name] = avg_i if abs(dz) >= float(z_threshold) else t0_i

        last = _theta_of(last_row, names)[name]
        last_i = int(round(min(spec.maximum, max(spec.minimum, last))))
        latest[name] = last_i
        latest_sig[name] = last_i if abs(dz) >= float(z_threshold) else t0_i
        if has_theta_ema and name in last_row["theta_ema"]:
            ev = float(last_row["theta_ema"][name])
            ema_out[name] = int(round(min(spec.maximum, max(spec.minimum, ev))))
        span = float(spec.maximum - spec.minimum) or 1.0
        bflag = _bound_flag(last, spec.minimum, spec.maximum)

        if name.startswith(SCALE_DRIFT_PREFIXES) and abs(first) > 0:
            scale_moves.append((name, 100.0 * (avg - float(first)) / abs(float(first))))

        report.append(
            {
                "name": name,
                "default": spec.default,
                "start": first,
                "last": last,
                "tail_avg": avg,
                "moved_pct_of_range": 100.0 * (last - first) / span,
                "drift_z": dz,
                "c_end": spec.step,
                "bound_flag": bflag,
            }
        )

    games = sum(int(r.get("match", {}).get("games", r.get("games", 0))) for r in iterations)
    max_abs_drift_z = max((abs(r["drift_z"]) for r in report), default=0.0)
    scale_summary = {
        "axes": {k: round(v, 2) for k, v in scale_moves},
        "mean_pct_shift": (sum(v for _, v in scale_moves) / len(scale_moves)) if scale_moves else 0.0,
    }
    out_summary = {
        "iterations": len(iterations),
        "games": games,
        "mean_score": sum(scores) / len(scores),
        "observed_score_sd": observed_sd,
        "expected_noise_sd": expected_sd,
        "sd_ratio": observed_sd / expected_sd if expected_sd > 0 else float("nan"),
        "max_abs_drift_z": max_abs_drift_z,
        "tail_iterations": tail_n,
        "weight_mode": weight_mode,
        "z_threshold": float(z_threshold),
        "is_adam_spsa": is_adam_spsa,
        "ar1_lrv_factor": round(lrv_sqrt * lrv_sqrt, 4),
        "averaged_params": averaged,
        "significant_params": significant,
        "latest_params": latest,
        "latest_significant_params": latest_sig,
        "scale_drift_summary": scale_summary,
        "params": report,
        "penta_total": total_penta,
    }
    if ema_out:
        out_summary["ema_params"] = ema_out
    return out_summary


def analyze_run(
    path: Path,
    tail_fraction: float = 0.5,
    weight_mode: str = "linear",
    z_threshold: float = 2.0,
    *,
    warn: bool = True,
) -> dict[str, Any]:
    """Full run telemetry + RW1s% theoretical dispersion + SPSA summary."""
    starts, iters, bad_lines = load_records(path, warn=warn)
    if not iters:
        raise ValueError(f"No iteration records in {path}")
    hdr = starts[0] if starts else {}
    last_hdr = starts[-1] if starts else hdr
    block_name = last_hdr.get("block") or hdr.get("block")
    res = summarize(
        iters,
        tail_fraction=tail_fraction,
        weight_mode=weight_mode,
        z_threshold=z_threshold,
        block=block_name,
    )

    ts = [float(r["timestamp"]) for r in iters if "timestamp" in r]
    active_wall = sum(dt for a, b in zip(ts, ts[1:]) if 0.0 <= (dt := b - a) <= 300.0)
    resumes = max(0, len(starts) - 1)
    elapseds = [float(r["match"]["elapsed_s"]) for r in iters if "elapsed_s" in r.get("match", {})]
    if active_wall > 0 and len(iters) > 1:
        rate_ps = (len(iters) - 1) / active_wall
    elif elapseds:
        conc_est = max(1, int(last_hdr.get("concurrency", 1)))
        rate_ps = conc_est / max(1e-6, statistics.mean(elapseds))
    else:
        rate_ps = 0.0

    workers = Counter(r.get("match", {}).get("worker_id") for r in iters if "worker_id" in r.get("match", {}))
    openings = [r.get("match", {}).get("opening_idx") for r in iters if "opening_idx" in r.get("match", {})]
    penta = [0, 0, 0, 0, 0]
    for r in iters:
        for i, v in enumerate(r.get("match", {}).get("penta", ())):
            penta[i] += int(v)
    tot_p = sum(penta)
    var_wl = sum(c * (v ** 2) for c, v in zip(penta, (-2, -1, 0, 1, 2))) / tot_p if tot_p else 0.0
    var_pair = sum(c * (v ** 2) for c, v in zip(penta, (-0.5, -0.25, 0.0, 0.25, 0.5))) / tot_p if tot_p else 0.08
    decisive = sum(1 for r in iters if abs(float(r.get("sample_signal", 0.0))) > 1e-9)
    lags = [abs(int(r["spsa_iteration"]) - int(r.get("probe_k", r["spsa_iteration"]))) for r in iters]

    last_row = iters[-1]
    N = int(last_row["total_pairs"])
    A = float(last_row["A"])
    alpha = float(last_row["alpha"])
    gamma = float(last_row["gamma"])
    r_scale = float(last_row.get("r_scale", last_hdr.get("r_scale", 1.0)))

    rw_sd_pct: dict[str, float] = {}
    for row in res["params"]:
        name = row["name"]
        spec = get_spec(name, block=block_name)
        c_end = float(spec.step)
        r_eff = spec.canonical_r_end * r_scale
        a_base = (r_eff * (c_end ** 2)) * ((A + N) ** alpha)
        sum_s2 = sum((a_base / ((A + k) ** alpha) / (c_end * ((N / k) ** gamma))) ** 2 for k in range(1, N + 1))
        span = float(spec.maximum - spec.minimum) or 1.0
        rw_sd_pct[name] = 100.0 * math.sqrt(var_wl * sum_s2) / span

    score_se = math.sqrt(var_pair / len(iters)) if len(iters) > 0 else float("nan")
    score_z = (res["mean_score"] - 0.5) / score_se if score_se > 0 else 0.0
    return {
        "label": path.parent.name or path.stem,
        "hdr": last_hdr,
        "iters": iters,
        "bad_lines": bad_lines,
        "res": res,
        "resumes": resumes,
        "active_wall": active_wall,
        "rate_ps": rate_ps,
        "elapseds": elapseds,
        "workers": workers,
        "unique_openings": len(set(openings)),
        "total_openings": len(openings),
        "penta": penta,
        "var_wl": var_wl,
        "decisive": decisive,
        "lags": lags,
        "N": N,
        "A": A,
        "alpha": alpha,
        "gamma": gamma,
        "r_scale": r_scale,
        "score_z": score_z,
        "rw_sd_pct": rw_sd_pct,
    }


def multi_run_consensus(run_infos: Sequence[dict[str, Any]], *, z_threshold: float = 2.0) -> dict[str, Any]:
    """Compute sample-weighted Stouffer meta_z and consensus candidate across sibling runs."""
    if not run_infos:
        raise ValueError("run_infos cannot be empty")
    ref = run_infos[0]
    ref_names = [row["name"] for row in ref["res"]["params"]]
    for info in run_infos[1:]:
        cur_names = [row["name"] for row in info["res"]["params"]]
        if cur_names != ref_names:
            raise ValueError("All consensus runs must share identical parameter names")

    weights_n = [max(1, len(r["iters"])) for r in run_infos]
    denom_z = math.sqrt(sum(weights_n))
    sum_n = float(sum(weights_n))
    by_name = [{row["name"]: row for row in r["res"]["params"]} for r in run_infos]

    rows = []
    meta_avg: dict[str, int] = {}
    meta_sig: dict[str, int] = {}
    meta_last: dict[str, int] = {}
    meta_last_sig: dict[str, int] = {}
    ref_block = ref.get("hdr", {}).get("block")
    for name in ref_names:
        spec = get_spec(name, block=ref_block)
        zs = [float(m[name]["drift_z"]) for m in by_name]
        mz = sum(math.sqrt(n) * z for n, z in zip(weights_n, zs)) / denom_z
        sgn = "ALL+" if all(z > 0 for z in zs) else ("ALL-" if all(z < 0 for z in zs) else "mix")
        w_avg = sum(n * float(m[name]["tail_avg"]) for n, m in zip(weights_n, by_name)) / sum_n
        avg_i = int(round(min(spec.maximum, max(spec.minimum, w_avg))))
        w_last = sum(n * float(m[name]["last"]) for n, m in zip(weights_n, by_name)) / sum_n
        last_i = int(round(min(spec.maximum, max(spec.minimum, w_last))))
        meta_avg[name] = avg_i
        meta_sig[name] = avg_i if abs(mz) >= float(z_threshold) else int(spec.default)
        meta_last[name] = last_i
        meta_last_sig[name] = last_i if abs(mz) >= float(z_threshold) else int(spec.default)
        rows.append(
            {
                "name": name,
                "zs": zs,
                "sign": sgn,
                "meta_z": mz,
                "meta_tail_avg": w_avg,
                "meta_last": w_last,
                "default": spec.default,
            }
        )
    rows.sort(key=lambda r: abs(r["meta_z"]), reverse=True)
    return {
        "labels": [r["label"] for r in run_infos],
        "counts": weights_n,
        "rows": rows,
        "meta_averaged_params": meta_avg,
        "meta_significant_params": meta_sig,
        "meta_latest_params": meta_last,
        "meta_latest_significant_params": meta_last_sig,
    }


def format_diagnostics(info: dict[str, Any], *, extra_infos: Sequence[dict[str, Any]] = ()) -> str:
    """Format full Fishtest-style diagnostic report string."""
    res = info["res"]
    iters = info["iters"]
    r_last = iters[-1]
    n_done = len(iters)
    N = info["N"]
    eta_h = (N - n_done) / (info["rate_ps"] * 3600.0) if info["rate_ps"] > 0 and n_done < N else 0.0
    speedup = statistics.mean(info["elapseds"]) * info["rate_ps"] if info["elapseds"] and info["rate_ps"] > 0 else 0.0
    w_vals = list(info["workers"].values())
    sig_20 = sum(1 for row in res["params"] if abs(row["drift_z"]) >= 2.0)
    sig_25 = sum(1 for row in res["params"] if abs(row["drift_z"]) >= 2.5)
    sig_30 = sum(1 for row in res["params"] if abs(row["drift_z"]) >= 3.0)

    lines = [
        f"=== HCE Async SPSA Diagnostics: {info['label']} ({info['hdr'].get('block', info['hdr'].get('profile', '?'))}) ===",
        (
            f"Progress   : {n_done}/{N} pairs ({2 * n_done} games, {100.0 * n_done / max(1, N):.2f}%) | "
            f"nodes={info['hdr'].get('nodes', '?')} | r_scale={info['r_scale']} | resumes={info['resumes']}"
        ),
        (
            f"Throughput : {info['rate_ps']:.3f} pairs/s ({info['rate_ps'] * 3600:.0f} pairs/h, "
            f"{info['rate_ps'] * 7200:.0f} games/h) | active={info['active_wall'] / 60:.1f}m | ETA={eta_h:.1f}h"
        ),
    ]
    if info["elapseds"]:
        w_span = f"{min(w_vals)}..{max(w_vals)}" if w_vals else "n/a"
        lines.append(
            f"Parallel   : pair_s mean={statistics.mean(info['elapseds']):.2f}s "
            f"med={statistics.median(info['elapseds']):.2f}s speedup={speedup:.2f}x | "
            f"workers={w_span} | lag mean={statistics.mean(info['lags']):.2f} (max={max(info['lags'])})"
        )
    lines.append(
        f"Match/Noise: openings={info['unique_openings']}/{info['total_openings']} | "
        f"penta[LL,LD,DD/WL,WD,WW]={info['penta']} | "
        f"decisive={100.0 * info['decisive'] / n_done:.1f}% | Var(W-L)={info['var_wl']:.3f}"
    )
    lines.append(
        f"Signal     : mean_score={res['mean_score']:.4f} (z={info['score_z']:+.2f}) | "
        f"sd_ratio={res['sd_ratio']:.3f} | max|drift_z|={res['max_abs_drift_z']:.2f} | "
        f"|z|>=2.0/2.5/3.0: {sig_20}/{sig_25}/{sig_30} axes | "
        f"scale_shift={res['scale_drift_summary']['mean_pct_shift']:+.2f}%"
    )
    lines.append(
        f"\n{'param':30s} {'def':>6s} {'last':>8s} {'t_avg':>8s} {'delta':>7s} {'%rng':>7s} "
        f"{'drift_z':>8s} {'c_k':>6s} {'|step|':>6s} {'RW1s%':>6s} {'flag':>6s}"
    )
    for row in sorted(res["params"], key=lambda x: abs(x["drift_z"]), reverse=True):
        name = row["name"]
        ck = float(r_last["c_k"][name])
        step_mag = abs(float(r_last["a_k"][name]) / ck)
        z = float(row["drift_z"])
        sig = "***" if abs(z) >= 3.0 else ("**" if abs(z) >= 2.5 else ("*" if abs(z) >= 2.0 else ""))
        flag = f"{row['bound_flag']}{sig}".strip()
        lines.append(
            f"{name:30s} {row['default']:6d} {row['last']:8.2f} {row['tail_avg']:8.2f} "
            f"{row['last'] - row['default']:+7.2f} {row['moved_pct_of_range']:+6.2f}% "
            f"{z:+8.2f} {ck:6.1f} {step_mag:6.3f} {info['rw_sd_pct'][name]:5.1f}% {flag:>6s}"
        )

    all_runs = [info, *extra_infos]
    if len(all_runs) > 1:
        cons = multi_run_consensus(all_runs, z_threshold=res["z_threshold"])
        headers = " ".join(f"{lbl[-8:]:>8s}" for lbl in cons["labels"])
        lines.append(f"\n=== Multi-Run Consensus ({len(all_runs)} runs, Stouffer meta_z) ===")
        lines.append(f"{'param':30s} {headers} {'sign':>5s} {'meta_z':>8s}")
        for crow in cons["rows"]:
            z_cols = " ".join(f"{z:+8.2f}" for z in crow["zs"])
            lines.append(f"{crow['name']:30s} {z_cols} {crow['sign']:>5s} {crow['meta_z']:+8.2f}")

    info_block = info.get("hdr", {}).get("block")
    lines.append(f"\nLatest candidate (SF style) : {res['latest_params']}")
    latest_sig_only = {
        k: v for k, v in res["latest_significant_params"].items()
        if v != get_spec(k, block=info_block).default
    }
    lines.append(f"Latest significant (|z|>={res['z_threshold']:.1f}): {latest_sig_only}")
    lines.append(f"Averaged candidate (tail)   : {res['averaged_params']}")
    if len(all_runs) > 1:
        cons_sig_only = {
            k: v for k, v in cons["meta_latest_significant_params"].items()
            if v != get_spec(k, block=info_block).default
        }
        lines.append(f"Consensus latest (SF style) : {cons['meta_latest_params']}")
        lines.append(f"Consensus latest sig (|z|>={res['z_threshold']:.1f}): {cons_sig_only}")
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("log", type=Path, help="JSONL written by tune_eval_match.spsa_match --async-spsa")
    ap.add_argument("--extra-log", action="append", default=[], type=Path,
                    help="Additional sibling spsa_log.jsonl paths for Stouffer meta_z consensus")
    ap.add_argument("--tail", type=float, default=0.5, help="Fraction of final pairs to average")
    ap.add_argument("--weight-mode", choices=["uniform", "linear"], default="linear")
    ap.add_argument("--z-threshold", type=float, default=2.0, help="Cutoff for significant params")
    ap.add_argument("--candidate-mode", choices=["latest", "averaged"], default="latest",
                    help="Primary candidate style for --out-candidate/--out-sig (default: latest / SF style)")
    ap.add_argument("--out", type=Path, default=None, help="Write summary JSON here")
    ap.add_argument("--out-candidate", type=Path, default=None, help="Write primary candidate JSON here")
    ap.add_argument("--out-sig", type=Path, default=None, help="Write z-gated candidate JSON here")
    args = ap.parse_args(list(argv) if argv is not None else None)

    info = analyze_run(
        args.log,
        tail_fraction=args.tail,
        weight_mode=args.weight_mode,
        z_threshold=args.z_threshold,
    )
    extras = [
        analyze_run(p, tail_fraction=args.tail, weight_mode=args.weight_mode, z_threshold=args.z_threshold)
        for p in args.extra_log
        if p.exists()
    ]
    print(format_diagnostics(info, extra_infos=extras), flush=True)

    res = info["res"]
    cand_key = "latest_params" if args.candidate_mode == "latest" else "averaged_params"
    sig_key = "latest_significant_params" if args.candidate_mode == "latest" else "significant_params"
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        with args.out.open("w", encoding="utf-8", newline="\n") as f:
            json.dump(res, f, indent=2, ensure_ascii=False)
            f.write("\n")
    if args.out_candidate:
        args.out_candidate.parent.mkdir(parents=True, exist_ok=True)
        with args.out_candidate.open("w", encoding="utf-8", newline="\n") as f:
            json.dump(res[cand_key], f, indent=2, ensure_ascii=False)
            f.write("\n")
    if args.out_sig:
        args.out_sig.parent.mkdir(parents=True, exist_ok=True)
        with args.out_sig.open("w", encoding="utf-8", newline="\n") as f:
            json.dump(res[sig_key], f, indent=2, ensure_ascii=False)
            f.write("\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
