#!/usr/bin/env python3
"""Parse and patch `DEFAULT_EVAL_WEIGHTS[128]` in C++ HCE parameter headers.

Allows Match-SPSA and CMA-ES tuners to initialize directly from the exact compiled
C++ binary's header (e.g. `v11_kb_lam80`, `v12_kb_lam80`, or official `v5b`)
instead of legacy Python `constants.py`, and export patched C++ headers with
zero CRCRLF corruption and full `static_assert` consistency.
"""
from __future__ import annotations

import re
from pathlib import Path
from typing import Mapping, Sequence

from tune_eval_match.eval_weights import EVAL_PARAM_INDEX, EW_SIZE

_EW_ARRAY_RE = re.compile(
    r"(inline\s+constexpr\s+int32_t\s+DEFAULT_EVAL_WEIGHTS\[128\]\s*=\s*\{)(.*?)(\};)",
    re.S,
)


def parse_ew_from_header(header_path: str | Path) -> list[int]:
    """Read the 128-element `DEFAULT_EVAL_WEIGHTS` array from a C++ header."""
    p = Path(header_path)
    if not p.is_file():
        raise FileNotFoundError(f"C++ HCE header not found: {p}")
    txt = p.read_text(encoding="utf-8")
    m = _EW_ARRAY_RE.search(txt)
    if m is None:
        raise ValueError(f"Could not find DEFAULT_EVAL_WEIGHTS[128] in {p}")
    vals = [int(x) for x in re.findall(r"-?\d+", m.group(2))]
    if len(vals) != EW_SIZE:
        raise ValueError(f"Expected {EW_SIZE} weights in {p}, found {len(vals)}")
    return vals


def params_from_header(
    header_path: str | Path,
    names: Sequence[str],
) -> dict[str, float]:
    """Extract live parameter defaults for ``names`` directly from a C++ header."""
    ew = parse_ew_from_header(header_path)
    out: dict[str, float] = {}
    for name in names:
        if name not in EVAL_PARAM_INDEX:
            raise KeyError(f"Unknown eval param: {name!r}")
        out[name] = float(ew[EVAL_PARAM_INDEX[name]])
    return out


def format_ew_diff(
    base_params: Mapping[str, float | int],
    new_params: Mapping[str, float | int],
) -> str:
    """Format concise human-readable diff between baseline and tuned weights."""
    lines = []
    for k, nv in new_params.items():
        bv = int(round(float(base_params[k])))
        iv = int(round(float(nv)))
        if iv != bv:
            lines.append(f"  {k:<32s}: {bv:6d} -> {iv:6d} ({iv - bv:+d})")
    return "\n".join(lines) if lines else "  (no integer changes)"


def export_patched_header(
    base_header: str | Path,
    updated_params: Mapping[str, float | int],
    out_header: str | Path,
    *,
    banner_note: str = "",
) -> Path:
    """Patch ``DEFAULT_EVAL_WEIGHTS[128]`` in ``base_header`` and write ``out_header``.

    Refuses to silently break ``static_assert`` invariants for ``MG_MATERIAL_VALUES``
    (indices 36..43) or ``PASSED_PAWN_BONUS`` (indices 46..53) if those slots are
    modified without updating their companion tables.
    """
    src_path = Path(base_header)
    dst_path = Path(out_header)
    txt = src_path.read_text(encoding="utf-8")
    ew = parse_ew_from_header(src_path)

    coupled_guard = set(range(36, 44)) | set(range(46, 54))
    changed = 0
    for name, val in updated_params.items():
        if name not in EVAL_PARAM_INDEX:
            raise KeyError(f"Unknown eval param: {name!r}")
        idx = EVAL_PARAM_INDEX[name]
        iv = int(round(float(val)))
        if iv != ew[idx]:
            if idx in coupled_guard:
                raise ValueError(
                    f"Param {name} (EW[{idx}]) is static_assert-coupled to material/passed tables; "
                    "keep material/passed rank tables frozen or update companion arrays too."
                )
            ew[idx] = iv
            changed += 1

    body_lines = []
    for i in range(0, EW_SIZE, 8):
        body_lines.append("    " + ", ".join(f"{int(v):5d}" for v in ew[i : i + 8]) + ",")
    new_block = "\n" + "\n".join(body_lines) + "\n"

    def _repl(m: re.Match) -> str:
        return m.group(1) + new_block + m.group(3)

    patched, n_sub = _EW_ARRAY_RE.subn(_repl, txt, count=1)
    if n_sub != 1:
        raise RuntimeError(f"Failed to patch DEFAULT_EVAL_WEIGHTS in {src_path}")

    if banner_note:
        note_line = f"// Patched by match tuner ({changed} weights changed): {banner_note}\n"
        patched = note_line + patched

    dst_path.parent.mkdir(parents=True, exist_ok=True)
    # Normalize strictly to LF to prevent CRCRLF on Windows
    dst_path.write_bytes(patched.replace("\r\n", "\n").encode("utf-8"))
    return dst_path


def default_cpp_header(repo_root: Path | None = None) -> Path:
    """Return the official default C++ HCE parameter header (`hce_params_redesign.h`)."""
    root = repo_root if repo_root is not None else Path(__file__).resolve().parents[1]
    return root / "cpp_engine" / "src" / "hce_params_redesign.h"


def resolve_default_openings_path(
    path: str | Path | None = None,
    *,
    prefer_uho: bool = True,
    repo_root: Path | None = None,
) -> Path:
    """Resolve openings EPD path, preferring Stockfish UHO_Lichess_4852_v1.epd when present."""
    if path is not None and str(path).strip() != "":
        p = Path(path)
        if not p.is_file():
            raise FileNotFoundError(f"Openings EPD file not found: {p}")
        return p
    root = repo_root if repo_root is not None else Path(__file__).resolve().parents[1]
    candidates = (
        [
            root / "data" / "UHO_Lichess_4852_v1.epd",
            root / "data" / "uho_30k.epd",
            root / "data" / "openings.epd",
        ]
        if prefer_uho
        else [root / "data" / "openings.epd"]
    )
    for cand in candidates:
        if cand.is_file():
            return cand
    raise FileNotFoundError(f"No openings EPD found in {[str(c) for c in candidates]}")


def load_openings_epd(
    path: str | Path | None = None,
    *,
    limit: int = 0,
    prefer_uho: bool = True,
    repo_root: Path | None = None,
) -> list[str]:
    """Pure-Python EPD/FEN opening loader (zero Numba / chess_engine import overhead).

    Defaults to `data/UHO_Lichess_4852_v1.epd` when available (Stockfish Fishtest UHO
    book for lower draw rate and ~1.6-2x higher SPSA/CMA-ES SNR), falling back cleanly
    to `data/openings.epd`.
    """
    epd_path = resolve_default_openings_path(path, prefer_uho=prefer_uho, repo_root=repo_root)
    # Guard memory when loading huge multi-million-line UHO books without explicit limit
    eff_limit = int(limit) if int(limit) > 0 else 200_000

    fens: list[str] = []
    with epd_path.open("r", encoding="utf-8", errors="replace") as f:
        for line in f:
            s = line.strip()
            if not s or s.startswith("#"):
                continue
            # Strip trailing EPD operations after ';' if present
            if ";" in s:
                s = s.split(";", 1)[0].strip()
            parts = s.split()
            if len(parts) < 4:
                continue
            if len(parts) >= 6 and parts[4].isdigit() and parts[5].isdigit():
                fen = " ".join(parts[:6])
            else:
                fen = " ".join(parts[:4]) + " 0 1"
            fens.append(fen)
            if eff_limit > 0 and len(fens) >= eff_limit:
                break
    if not fens:
        raise ValueError(f"No valid FEN/EPD lines found in {epd_path}")
    return fens
