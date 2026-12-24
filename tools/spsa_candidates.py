"""Extract a *pre-registered* candidate ladder from an Async HCE SPSA log.

SPSA's final iterate is noisy, the cumulative-signal (Omnibus chi2/dof) peak is
selection-biased, and mid-run snapshots may simply be better.  The log alone
cannot say which is best -- only matches can.  This tool turns one log into a
small, fixed set of candidate parameter vectors so they can be screened by
head-to-head matches under a pre-declared protocol.

Candidates (all rounded to int, de-duplicated by value):
  final        last theta
  tail50       linear-weighted Polyak average of the last 50 % iterations
  tail25       uniform average of the last 25 %
  omni_peak    theta at the max cumulative chi2/dof iteration (>= --min-iter)
  omni_win     uniform mean of theta in +-W iterations around omni_peak
  snap25/50/75 uniform +-W mean around 25 / 50 / 75 % of the run

Usage:
  python -m tools.spsa_candidates "spsa_log (5).jsonl" [--window 500] [--out-dir DIR]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Sequence

import numpy as np

from tools.analyze_spsa_log import load_and_clean_log


def _round_vec(v: np.ndarray, names: Sequence[str]) -> dict[str, int]:
    return {n: int(round(float(x))) for n, x in zip(names, v)}


def build_candidates(path: Path, window: int = 500, min_iter: int = 1000) -> dict:
    data = load_and_clean_log(path, warn=False)
    iters = data["iters"]
    names = list(iters[0]["params"]) if isinstance(iters[0].get("params"), list) else list(iters[0]["theta"])
    T, D = len(iters), len(names)
    it_nums = np.array(data["iter_nums"], dtype=np.int64)
    theta = np.array([[float(r["theta"][n]) for n in names] for r in iters])
    raw = np.array([[float(r.get("raw_updates", {}).get(n, 0.0)) for n in names] for r in iters])

    cum = np.cumsum(raw, axis=0)
    cum2 = np.cumsum(raw * raw, axis=0)
    with np.errstate(divide="ignore", invalid="ignore"):
        dz = np.where(cum2 > 0.0, cum / np.sqrt(cum2), 0.0)
    ratio = np.sum(dz * dz, axis=1) / D

    valid = it_nums >= min_iter
    if not valid.any():
        valid = np.ones(T, dtype=bool)
    peak_i = int(np.argmax(np.where(valid, ratio, -np.inf)))

    def win_mean(center: int) -> np.ndarray:
        lo, hi = max(0, center - window), min(T, center + window + 1)
        return theta[lo:hi].mean(axis=0)

    n50, n25 = max(1, T // 2), max(1, T // 4)
    w = np.arange(1, n50 + 1, dtype=np.float64)
    raw_cands: list[tuple[str, np.ndarray, str]] = [
        ("final", theta[-1], f"iter={int(it_nums[-1])}"),
        ("tail50", np.average(theta[-n50:], axis=0, weights=w), "linear avg last 50%"),
        ("tail25", theta[-n25:].mean(axis=0), "uniform avg last 25%"),
        ("omni_peak", theta[peak_i], f"iter={int(it_nums[peak_i])} chi2/dof={ratio[peak_i]:.3f}"),
        ("omni_win", win_mean(peak_i), f"+-{window} around iter={int(it_nums[peak_i])}"),
    ]
    for frac in (0.25, 0.50, 0.75):
        c = min(T - 1, int(round(frac * T)) - 1)
        raw_cands.append((f"snap{int(frac * 100)}", win_mean(c), f"+-{window} around iter={int(it_nums[c])}"))

    cands: list[dict] = []
    seen: dict[tuple, str] = {}
    for label, vec, note in raw_cands:
        params = _round_vec(vec, names)
        key = tuple(params[n] for n in names)
        if key in seen:
            cands[[c["label"] for c in cands].index(seen[key])]["aliases"].append(label)
            continue
        seen[key] = label
        cands.append({"label": label, "note": note, "params": params, "aliases": []})

    final_p = cands[0]["params"]
    for c in cands:
        c["n_diff_vs_final"] = sum(1 for n in names if c["params"][n] != final_p[n])
    return {
        "log": str(path),
        "block": iters[-1].get("block"),
        "iterations": T,
        "names": names,
        "omnibus_peak_iter": int(it_nums[peak_i]),
        "omnibus_peak_ratio": float(ratio[peak_i]),
        "omnibus_final_ratio": float(ratio[-1]),
        "candidates": cands,
    }


def format_report(res: dict) -> str:
    names, cands = res["names"], res["candidates"]
    lines = [
        f"# SPSA candidate ladder — {res['block']} ({res['iterations']} updates)",
        f"Omnibus peak: iter={res['omnibus_peak_iter']} chi2/dof={res['omnibus_peak_ratio']:.3f}; "
        f"final chi2/dof={res['omnibus_final_ratio']:.3f}",
        "",
        "| param | " + " | ".join(c["label"] for c in cands) + " |",
        "|---|" + "---|" * len(cands),
    ]
    for n in names:
        lines.append(f"| {n} | " + " | ".join(str(c["params"][n]) for c in cands) + " |")
    lines.append("")
    for c in cands:
        al = f" (= {', '.join(c['aliases'])})" if c["aliases"] else ""
        lines.append(f"- **{c['label']}**{al}: {c['note']}; {c['n_diff_vs_final']}/{len(names)} params differ from final")
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("log", type=Path)
    ap.add_argument("--window", type=int, default=500, help="half-width (iters) for windowed means")
    ap.add_argument("--min-iter", type=int, default=1000, help="ignore warmup before this iteration for Omnibus peak")
    ap.add_argument("--out-dir", type=Path, default=None)
    args = ap.parse_args(argv)
    res = build_candidates(args.log, args.window, args.min_iter)
    text = format_report(res)
    print(text)
    if args.out_dir:
        args.out_dir.mkdir(parents=True, exist_ok=True)
        (args.out_dir / "spsa_candidates.json").write_text(
            json.dumps(res, indent=1, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")
        (args.out_dir / "spsa_candidates.md").write_text(text + "\n", encoding="utf-8", newline="\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
