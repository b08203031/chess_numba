"""Module 5: Stratified HCE diagnostic pipeline & JSON/Markdown report generator."""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from datetime import datetime
from pathlib import Path

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from diagnostics.concept_analyzer import analyze_concept_preferences, diff_profiles
from diagnostics.epd_loader import (
    load_endgame_passed_pawns,
    load_general_balanced,
    load_tactical_sacrifices,
)
from diagnostics.eval_breakdown import CONCEPT_KEYS, CORE_CONCEPT_KEYS
from diagnostics.forgotten_detector import detect_forgotten_solutions
from diagnostics.policy_extractor import StockfishOracle


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Run HCE Concept Preference & Forgotten Solution diagnostics.")
    p.add_argument("--depth", type=int, default=8, help="Max search depth D_max (default: 8).")
    p.add_argument("--depths", type=str, default="", help="Comma-separated depth schedule (default: 1,2,4,...,D_max).")
    p.add_argument("--multipv", type=int, default=5, help="Top-K candidate moves per position (default: 5).")
    p.add_argument("--temperature", type=float, default=50.0, help="Softmax temperature in cp (default: 50.0; <=0 for hard argmax).")
    p.add_argument("--limit", type=int, default=60, help="Max positions per stratum (default: 60).")
    p.add_argument("--compare-old", action="store_true", help="Also run classical_old and emit Dev-vs-Base diffs.")
    p.add_argument("--oracle", action="store_true", help="Run Stockfish Reference Oracle on the same positions.")
    p.add_argument("--oracle-depth", type=int, default=10, help="Stockfish Oracle MultiPV depth (default: 10).")
    p.add_argument("--workers", type=int, default=8, help="Worker threads for position analysis (default: 8).")
    p.add_argument("--min-shallow-depth", type=int, default=2, help="Min shallow depth for forgotten-solution hits (default: 2).")
    p.add_argument("--version", type=str, default="classical", help="Version tag in output filenames.")
    p.add_argument("--out-dir", type=str, default="tournament_analysis/diagnostics", help="Output report directory.")
    return p


def _parse_depths(raw: str, max_depth: int) -> tuple[int, ...]:
    if raw.strip():
        vals = tuple(sorted({int(x.strip()) for x in raw.split(",") if x.strip()}))
        if vals:
            return vals
    base = [d for d in (1, 2, 4, 6, 8, 10, 12) if d < max_depth]
    if 1 not in base and max_depth > 1:
        base.insert(0, 1)
    base.append(max_depth)
    return tuple(base)


def render_markdown_report(payload: dict) -> str:
    """Format diagnostic payload into human/agent-readable Markdown."""
    lines: list[str] = [
        f"# HCE Engine Diagnostic Report (`{payload['version']}`)",
        "",
        f"* **Timestamp**: `{payload['timestamp']}`",
        f"* **Depth Schedule**: `{payload['depths']}` (`MultiPV = {payload['multipv']}`, `T = {payload['temperature']} cp`)",
        f"* **Positions**: tactical=`{payload['counts']['tactical']}`, endgame_passed=`{payload['counts']['endgame_passed']}`, general=`{payload['counts']['general']}`",
        "",
    ]

    for stratum_name, s_data in payload["strata"].items():
        d_max = str(payload["depths"][-1])
        d_base = str(payload["depths"][0])
        dev_max = s_data["dev"]["by_depth"][d_max]
        dev_shift = s_data["dev"]["shift"]
        lines.append(f"## Stratum: `{stratum_name}` (n={s_data['n']})")
        lines.append("")

        # Top 5 Search-Eval shift alerts
        ranked_shifts = sorted(
            ((c, dev_shift[c]) for c in CONCEPT_KEYS if c not in ("total", "taper_rounding")),
            key=lambda kv: abs(kv[1]),
            reverse=True,
        )[:5]
        lines.append("**Top 5 Search-Eval Shift Alerts (`Δc_Dmax - Δc_Dmin`)**: " + ", ".join(
            f"`{c}` `{val:+.2f} cp`" for c, val in ranked_shifts
        ))
        lines.append("")

        has_base = "base" in s_data
        has_oracle = "oracle" in s_data and s_data["oracle"]
        hdr = f"| Concept | Dev D={d_base} | Dev D={d_max} ± CI | Shift |"
        sep = "| :--- | :---: | :---: | :---: |"
        if has_base:
            hdr += " Base | Dev-Base Diff | Shift Diff |"
            sep += " :---: | :---: | :---: |"
        if has_oracle:
            hdr += " SF Oracle | Bias (Dev-SF) |"
            sep += " :---: | :---: |"
        lines.extend([hdr, sep])

        dev_d1 = s_data["dev"]["by_depth"][d_base]
        for c in CORE_CONCEPT_KEYS + ("coordination", "outpost", "initiative", "tempo"):
            row = (
                f"| `{c}` | `{dev_d1[c]['mean']:+.2f}` | "
                f"`{dev_max[c]['mean']:+.2f} ± {dev_max[c]['ci95']:.2f}` | `{dev_shift[c]:+.2f}` |"
            )
            if has_base:
                b_mean = s_data["base"]["by_depth"][d_max][c]["mean"]
                d_diff, s_diff = s_data["dev_vs_base"][c]
                row += f" `{b_mean:+.2f}` | `{d_diff:+.2f}` | `{s_diff:+.2f}` |"
            if has_oracle:
                o_mean = s_data["oracle"][c]["mean"]
                bias = s_data["oracle_bias"][c]
                row += f" `{o_mean:+.2f}` | `{bias:+.2f}` |"
            lines.append(row)
        lines.append("")

    # Forgotten Solutions Summary
    fg = payload["forgotten"]
    fg_lines = [
        "## Forgotten Solutions & Pruning Audit",
        "",
        f"* Checked puzzles with `bm`: `{fg['summary']['total_with_bm']}` (`min_shallow_depth = {fg.get('min_shallow_depth', 2)}`)",
        f"* Solved at `D_max`: `{fg['summary']['solved_at_d_max']}`",
        f"* Never solved in scan: `{fg['summary']['never_solved']}`",
        f"* **Forgotten Solutions**: `{fg['summary']['forgotten']}` "
        f"(child signals in `{fg.get('with_child_signals', 0)}` traces; "
        f"neutral-TT noise in `{fg.get('neutral_restored_noise', 0)}` traces; "
        f"determinism ok `{fg.get('determinism_ok_count', 0)}/{fg['summary']['forgotten']}`)",
    ]
    if "base_summary" in fg and fg["base_summary"]:
        bs = fg["base_summary"]
        fg_lines.append(
            f"* Base (`classical_old`): forgotten=`{bs['forgotten']}` / "
            f"solved=`{bs['solved_at_d_max']}` / never=`{bs['never_solved']}`"
        )
    fg_lines.append("")
    lines.extend(fg_lines)
    if fg["by_category"]:
        lines.append("| Move Category | Forgotten Count | Top Toggle Fixes | Top Child Pruning Signals |")
        lines.append("| :--- | :---: | :--- | :--- |")
        for cat, info in sorted(fg["by_category"].items()):
            togs = ", ".join(f"`{k}`({v})" for k, v in info["toggles"].most_common(3)) or "—"
            sigs = ", ".join(f"`{k}`({v})" for k, v in info["reasons"].most_common(3)) or "—"
            lines.append(f"| `{cat}` | `{info['count']}` | {togs} | {sigs} |")
        lines.append("")

    if fg["traces"]:
        lines.append("| ID | Category | Best@Shallow | Chosen@Dmax | Scores (Shal→Dmax vs Win) | Rank | LMR | Restored By |")
        lines.append("| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :--- |")
        for tr in fg["traces"][:25]:
            lines.append(
                f"| `{tr['epd_id']}` | `{tr['move_category']}` | `{tr['solution_uci']}`@D{tr['best_shallow_depth']} | "
                f"`{tr['d_max_best_uci']}`@D{tr['d_max']} | `{tr['score_at_shallow']:+.0f}→{tr['score_at_d_max']:+.0f}` vs `{tr['winner_score_at_d_max']:+.0f}` | "
                f"`{tr['move_picker_rank']}` | `{tr['lmr_reduction_1024']}` | `{','.join(tr['restored_by_toggles']) or '—'}` |"
            )
        lines.append("")

    return "\n".join(lines) + "\n"


def run_pipeline(args: argparse.Namespace) -> tuple[Path, Path, dict]:
    depths = _parse_depths(args.depths, args.depth)
    d_max = depths[-1]

    tac = load_tactical_sacrifices(limit=args.limit)
    endg = load_endgame_passed_pawns(limit=args.limit)
    gen = load_general_balanced(limit=args.limit)

    strata_inputs = [
        ("tactical_sacrifices", tac),
        ("endgame_passed_pawns", endg),
        ("general_balanced", gen),
    ]

    oracle = StockfishOracle() if args.oracle else None
    try:
        strata_out: dict = {}
        for name, items in strata_inputs:
            if not items:
                continue
            dev_prof = analyze_concept_preferences(
                items, depths=depths, multipv=args.multipv, temperature=args.temperature,
                engine="classical", oracle=oracle, oracle_depth=args.oracle_depth,
                workers=args.workers,
            )
            s_entry: dict = {
                "n": len(items),
                "dev": {
                    "by_depth": {
                        str(d): {c: {"mean": st.mean, "ci95": st.ci95, "n": st.n} for c, st in cdict.items()}
                        for d, cdict in dev_prof.by_depth.items()
                    },
                    "shift": dev_prof.shift_from_d1(d_max),
                },
            }
            if dev_prof.oracle_means:
                s_entry["oracle"] = {
                    c: {"mean": st.mean, "ci95": st.ci95, "n": st.n} for c, st in dev_prof.oracle_means.items()
                }
                s_entry["oracle_bias"] = dev_prof.oracle_bias(d_max)

            if args.compare_old:
                base_prof = analyze_concept_preferences(
                    items, depths=depths, multipv=args.multipv, temperature=args.temperature,
                    engine="classical_old", oracle=None, workers=args.workers,
                )
                s_entry["base"] = {
                    "by_depth": {
                        str(d): {c: {"mean": st.mean, "ci95": st.ci95, "n": st.n} for c, st in cdict.items()}
                        for d, cdict in base_prof.by_depth.items()
                    },
                    "shift": base_prof.shift_from_d1(d_max),
                }
                s_entry["dev_vs_base"] = diff_profiles(dev_prof, base_prof, d_max)

            strata_out[name] = s_entry
    finally:
        if oracle is not None:
            oracle.close()

    bm_pool = [p for p in (tac + endg) if p.best_moves_uci]
    traces, fg_summary = detect_forgotten_solutions(
        bm_pool, depths=depths, engine="classical",
        workers=args.workers, min_shallow_depth=args.min_shallow_depth,
    )
    base_fg_summary = None
    if args.compare_old:
        _, base_fg_summary = detect_forgotten_solutions(
            bm_pool, depths=depths, engine="classical_old",
            workers=args.workers, min_shallow_depth=args.min_shallow_depth,
        )

    by_cat: dict[str, dict] = {}
    with_child_signals = 0
    neutral_restored_noise = 0
    determinism_ok_count = 0
    for tr in traces:
        slot = by_cat.setdefault(tr.move_category, {"count": 0, "toggles": Counter(), "reasons": Counter()})
        slot["count"] += 1
        if tr.determinism_ok:
            determinism_ok_count += 1
        if tr.neutral_restored:
            neutral_restored_noise += 1
        else:
            slot["toggles"].update(tr.restored_by_toggles)
        if tr.pruned_reasons:
            with_child_signals += 1
        for r in tr.pruned_reasons:
            slot["reasons"][r.split(":", 1)[0]] += 1

    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    payload = {
        "version": args.version,
        "timestamp": ts,
        "depths": list(depths),
        "multipv": args.multipv,
        "temperature": args.temperature,
        "counts": {"tactical": len(tac), "endgame_passed": len(endg), "general": len(gen)},
        "strata": strata_out,
        "forgotten": {
            "min_shallow_depth": args.min_shallow_depth,
            "summary": fg_summary,
            "base_summary": base_fg_summary,
            "with_child_signals": with_child_signals,
            "neutral_restored_noise": neutral_restored_noise,
            "determinism_ok_count": determinism_ok_count,
            "by_category": by_cat,
            "traces": [
                {
                    "epd_id": t.epd_id,
                    "fen": t.fen,
                    "category": t.category,
                    "solution_uci": t.solution_uci,
                    "best_shallow_depth": t.best_shallow_depth,
                    "d_max": t.d_max,
                    "d_max_best_uci": t.d_max_best_uci,
                    "score_at_shallow": t.score_at_shallow,
                    "score_at_d_max": t.score_at_d_max,
                    "winner_score_at_d_max": t.winner_score_at_d_max,
                    "move_category": t.move_category,
                    "move_picker_rank": t.move_picker_rank,
                    "lmr_reduction_1024": t.lmr_reduction_1024,
                    "pruned_reasons": list(t.pruned_reasons),
                    "restored_by_toggles": list(t.restored_by_toggles),
                    "determinism_ok": t.determinism_ok,
                    "neutral_restored": t.neutral_restored,
                }
                for t in traces
            ],
        },
    }

    md_text = render_markdown_report(payload)
    # Convert Counter objects to plain dicts for JSON serialization
    json_payload = json.loads(json.dumps(payload, default=lambda o: dict(o)))

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / f"report_{args.version}_{ts}.json"
    md_path = out_dir / f"report_{args.version}_{ts}.md"
    json_path.write_text(json.dumps(json_payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")
    md_path.write_text(md_text, encoding="utf-8", newline="\n")
    return json_path, md_path, json_payload


def main() -> None:
    args = _build_parser().parse_args()
    json_path, md_path, _ = run_pipeline(args)
    print(f"Wrote JSON: {json_path}")
    print(f"Wrote Markdown: {md_path}")


if __name__ == "__main__":
    main()
