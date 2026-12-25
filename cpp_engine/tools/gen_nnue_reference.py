#!/usr/bin/env python3
"""Generate bit-exact SCReLU NNUE parity references from chess_engine/nnue/.

Builds deterministic Stage 1 (`1x768->256x2->8, flags=0`), Stage 2
(`10x768 HM->512x2->8, flags=1, STAGE2_LAYOUT32`), and built-in `fallback`
networks and computes ground-truth static (`S|...`) and multi-ply lazy
incremental (`Q|...`) reference lines using `evaluate_numpy_reference` and
`chess_engine.nnue.evaluation.evaluate_position`.

Reference file line formats:
  S|<fen>|<exp_raw>|<exp_eval>
  Q|<start_fen>|<space_sep_uci_moves_with_optional_null>|<comma_sep_exp_evals>

Usage:
  python cpp_engine/tools/gen_nnue_reference.py --run-parity
  python cpp_engine/tools/gen_nnue_reference.py --out-dir /tmp/nnue_refs --run-parity
"""
from __future__ import annotations

import argparse
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple


def _detect_default_repo(root: str) -> str:
    """Dual-layout auto-detection for embedded (`chess_numba/cpp_engine`) or standalone."""
    for cand in (
        os.path.dirname(root),
        os.path.join(root, "..", "chess_numba", "chess_numba"),
        os.path.join(root, "..", "chess_numba"),
    ):
        norm = os.path.normpath(cand)
        if os.path.isfile(os.path.join(norm, "chess_engine", "nnue", "nnue_net.py")):
            return norm
    return os.path.normpath(os.path.join(root, "..", "chess_numba"))


HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
DEFAULT_REPO = _detect_default_repo(ROOT)


def _ensure_repo_on_path(repo: Optional[str] = None) -> str:
    target = os.path.abspath(repo) if repo else DEFAULT_REPO
    if target not in sys.path:
        sys.path.insert(0, target)
    return target


def resolve_cpp_exe(exe_path: Optional[str | Path] = None) -> Path:
    """Locate the compiled `chess_cpp` / `chess_cpp.exe` binary."""
    if exe_path:
        p = Path(exe_path)
        if not p.is_file():
            raise FileNotFoundError(f"C++ engine executable not found: {p}")
        return p.resolve()
    name = "chess_cpp.exe" if os.name == "nt" else "chess_cpp"
    cand = Path(ROOT) / name
    if cand.is_file():
        return cand.resolve()
    raise FileNotFoundError(
        f"C++ engine executable not found at {cand}; build it first with make / mingw32-make."
    )


def flip_fen_colors(fen: str) -> str:
    """Vertically mirror board and swap piece colors & side to move (preserving halfmove)."""
    parts = fen.split()
    ranks = parts[0].split("/")
    flipped_ranks = [r.swapcase() for r in reversed(ranks)]
    stm = "b" if parts[1] == "w" else "w"
    hm = parts[4] if len(parts) >= 5 and parts[4].isdigit() else "0"
    fm = parts[5] if len(parts) >= 6 and parts[5].isdigit() else "1"
    return f"{'/'.join(flipped_ranks)} {stm} - - {hm} {fm}"


# Base static positions covering startpos, Kiwipete, Pos 3/4/5, tactical middlegames,
# all 8 output buckets, all 10 king buckets + left/right HM mirroring, high-rule50
# damping (positive & negative scores), and specialized endgames.
BASE_STATIC_FENS: List[str] = [
    # Standard / Perft suite
    "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
    "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR b KQkq - 0 1",
    "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
    "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R b KQkq - 0 1",
    "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",
    "r3k2r/Pppp1ppp/1b3nbN/nP6/BBP1P3/q4N2/Pp1P2PP/R2Q1RK1 w kq - 0 1",
    "rnbq1k1r/pp1Pbppp/2p5/8/2B5/8/PPP1NnPP/RNBQK2R w KQ - 1 8",
    # Tactical middlegames & diverse piece counts (output buckets 1..7)
    "r4rk1/1pp1qppp/p1np1n2/2b1p1B1/2B1P1b1/P1NP1N2/1PP1QPPP/R4RK1 w - - 0 10",
    "r2q1rk1/ppp2ppp/2n1bn2/2b1p3/2B1P3/2N2N2/PPPP1PPP/R1BQ1RK1 b - - 4 7",
    "2rq1rk1/1b1nbppp/p2ppn2/1p6/3NP3/1BN1B3/PPP1QPPP/2RR2K1 w - - 6 12",
    "r1b2rk1/2q1bppp/p2p1n2/np2p3/3PP3/1BN2N2/PP3PPP/R1BQR1K1 b - - 0 13",
    "r3r1k1/pp3pbp/1qp3p1/2B5/2BP2b1/Q1n2N2/P4PPP/3R1RK1 w - - 0 17",
    "4rrk1/ppq3pp/2p2n2/3p4/3P4/2NB2Q1/PPP3PP/R4RK1 w - - 2 18",
    "1r3rk1/2p2ppp/p1n5/1p1pP3/3P4/P1P2N2/2Q2PPP/R3R1K1 b - - 0 19",
    "3r2k1/1p3ppp/p3p3/3q4/3P4/P3PN2/1P3PPP/2R3K1 b - - 0 22",
    "6k1/5ppp/8/8/8/8/5PPP/6K1 w - - 0 1",
    "8/8/4kpp1/3p1b2/p6P/2B5/6P1/6K1 b - - 0 40",
    "8/k7/3p4/p2P1p2/P2P1P2/8/8/K7 w - - 0 1",
    # King placements spanning all 8 files (a..h) and ranks (1..8) for Stage 2 KB + HM
    "1k6/1pp5/8/4p3/4P3/8/5PP1/6K1 w - - 0 1",
    "2k5/2pp4/8/3p4/3P4/8/4PP2/5K2 b - - 0 1",
    "3k4/2p2p2/8/8/8/8/2P2P2/4K3 w - - 0 1",
    "7k/5ppp/8/3r4/3R4/8/PPP5/K7 b - - 0 1",
    "8/1p4p1/2k5/3n4/3N4/5K2/1P4P1/8 w - - 0 1",
    "8/2p2p2/8/2K2k2/8/8/2P2P2/8 w - - 0 1",
    "8/3K4/2p2p2/8/8/2P2P2/3k4/8 b - - 0 1",
    "5K2/2p2p2/8/8/8/8/2P2P2/2k5 w - - 0 1",
    "3rk3/8/8/8/8/8/8/3RK3 w - - 0 1",
    "4rk2/8/8/8/8/8/8/4RK2 w - - 0 1",
    "2r2k2/4p3/8/8/8/8/4P3/2R2K2 w - - 0 1",
    # High-rule50 damped positions (positive & negative material imbalance + quiet positions)
    "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 50 30",
    "r1bqkb1r/pppp1ppp/2n2n2/4p3/2B1P3/5N2/PPPP1PPP/RNBQK2R w KQkq - 24 12",
    "4k3/2r2p2/8/3r4/3R4/8/2R1PP2/4K3 w - - 60 40",
    "4k3/2r2p2/8/3r4/3R4/8/2R1PP2/4K3 b - - 90 55",
    "rnbqkbnr/1ppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 95 50",
    "rnbqkbnr/1ppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR b KQkq - 95 50",
    "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 99 60",
    "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 b - - 1 60",
    # Specialized endgames (KQK, KRK, KPK, KNNK, KBNK, KRKP, KRKB, KRKN, KQKP, KQKR, KNNKP)
    "7k/8/6K1/8/8/8/8/7Q w - - 0 1",
    "7k/8/6K1/8/8/8/8/7Q b - - 0 1",
    "k7/8/1Q6/8/8/8/8/4K3 b - - 0 1",
    "k7/8/2K5/8/8/8/8/4R3 w - - 0 1",
    "4k3/8/8/8/8/2k5/8/4r2K b - - 0 1",
    "8/8/8/8/8/4k3/4P3/4K3 w - - 0 1",
    "8/8/8/4k3/8/4K3/4P3/8 b - - 0 1",
    "8/4p3/4k3/8/8/8/8/4K3 b - - 0 1",
    "4k3/8/8/8/8/4NN2/8/4K3 w - - 0 1",
    "k7/8/2K5/8/8/4B3/4N3/8 w - - 0 1",
    "8/8/3k4/3p4/8/3R4/4K3/8 w - - 0 1",
    "8/8/3k4/3b4/8/3R4/4K3/8 w - - 0 1",
    "8/8/3k4/3n4/8/3R4/4K3/8 w - - 0 1",
    "8/8/3k4/3p4/8/3Q4/4K3/8 w - - 0 1",
    "8/8/3k4/3r4/8/3Q4/4K3/8 w - - 0 1",
    "8/8/3k4/3p4/8/3NN3/4K3/8 w - - 0 1",
]

# Asymmetric positions whose color-swapped mirrors are also appended to verify Negamax symmetry.
COLOR_SWAP_SEEDS: List[str] = [
    "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
    "r2q1rk1/ppp2ppp/2n1bn2/2b1p3/2B1P3/2N2N2/PPPP1PPP/R1BQ1RK1 b - - 4 7",
    "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",
    "1k6/1pp5/8/4p3/4P3/8/5PP1/6K1 w - - 0 1",
    "4k3/2r2p2/8/3r4/3R4/8/2R1PP2/4K3 w - - 60 40",
    "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
]

# Multi-ply sequences exercising castling, en passant (W & B), promotions & capture-promotions
# (Q/R/B/N), null moves, king moves crossing d<->e (HM mirror & king bucket transitions),
# high-rule50 reset on capture, and mid-sequence specialized endgame entry.
LAZY_SEQUENCES: List[Tuple[str, List[str]]] = [
    # 1. Kingside castling both sides + captures + null moves
    (
        "r3k2r/pppp1ppp/2n2n2/2b1p3/2B1P3/2N2N2/PPPP1PPP/R1BQK2R w KQkq - 4 4",
        ["e1g1", "e8g8", "null", "c4f7", "f8f7", "d2d3", "d7d6", "null", "f3g5", "f7f8"],
    ),
    # 2. White en passant + Black queenside castling + king crossing d<->e (HM flip & KB change)
    (
        "r3k2r/ppp1pppp/8/3pP3/8/8/PPPP1PPP/R3K2R w KQkq d6 0 1",
        ["e5d6", "e8c8", "e1d1", "c8b8", "d1e1", "d8d6", "e1e2", "b8c8", "null", "e2d1", "c8d7"],
    ),
    # 3. Black en passant + White queenside castling + king crossing d<->e + null move
    (
        "r3k2r/pppp1ppp/8/8/3Pp3/8/PPP1PPPP/R3K2R b KQkq d3 0 1",
        ["e4d3", "e1c1", "e8d8", "c1b1", "d8e8", "d1d3", "e8e7", "b1c1", "null", "e7d8", "c1d1"],
    ),
    # 4. White capture-promotion (Q) + quiet underpromotion (N) + king moves
    (
        "1n1rk3/P1P5/8/8/8/8/8/4K3 w - - 0 1",
        ["a7b8q", "e8d7", "c7c8n", "d7e8", "e1f1", "e8d7", "null", "f1e1", "d7c6"],
    ),
    # 5. Black capture-promotion (R) + quiet underpromotion (B) + king moves crossing d<->e
    (
        "4k3/8/8/8/8/8/p1p5/1N1RK3 b - - 0 1",
        ["a2b1r", "e1d2", "c2c1b", "d2e1", "e8f7", "e1f2", "null", "f7e7"],
    ),
    # 6. Kiwipete captures, castling, king moves, null move
    (
        "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
        ["e1g1", "e8g8", "e2a6", "b4c3", "d5e6", "d7e6", "d2c3", "g8h8", "null", "g1h1", "h8g8"],
    ),
    # 7. High-rule50 quiet plies -> capture resetting rule50 -> null move -> king crossing d<->e
    (
        "4k3/2r2p2/8/3p4/3P4/8/2R2P2/4K3 w - - 88 50",
        ["e1d2", "e8d7", "null", "c2c7", "d7c7", "d2e3", "c7d6"],
    ),
    # 8. Mid-sequence transition into specialized endgame (KRK)
    (
        "7k/8/4K3/8/8/5rq1/6RQ/8 w - - 0 1",
        ["h2g3", "f3g3", "g2g3", "h8h7", "null", "e6f5", "h7h6"],
    ),
]


def get_static_fens() -> List[str]:
    """Return deduplicated static FENs including color-swapped mirror pairs."""
    out: List[str] = []
    seen = set()
    for fen in BASE_STATIC_FENS:
        if fen not in seen:
            seen.add(fen)
            out.append(fen)
    for fen in COLOR_SWAP_SEEDS:
        for cand in (fen, flip_fen_colors(fen)):
            if cand not in seen:
                seen.add(cand)
                out.append(cand)
    return out


def build_stage1_network(seed: int = 101):
    """Build deterministic Stage 1 (`1x768->256x2->8, flags=0`) test network."""
    from chess_engine.nnue.nnue_net import create_random_network

    return create_random_network(
        input_buckets=1,
        hidden_size=256,
        output_buckets=8,
        flags=0,
        seed=seed,
    )


def build_stage2_network(seed: int = 202):
    """Build deterministic Stage 2 (`10x768 HM->512x2->8, flags=1, STAGE2_LAYOUT32`) network."""
    from chess_engine.nnue.nnue_net import (
        NNUE_FLAG_HORIZONTAL_MIRROR,
        STAGE2_LAYOUT32,
        create_random_network,
    )

    return create_random_network(
        input_buckets=10,
        hidden_size=512,
        output_buckets=8,
        flags=NNUE_FLAG_HORIZONTAL_MIRROR,
        layout32=STAGE2_LAYOUT32,
        seed=seed,
    )


def build_fallback_network():
    """Build built-in deterministic material fallback network."""
    from chess_engine.nnue.nnue_net import create_fallback_network

    return create_fallback_network()


def generate_reference_lines(
    net,
    static_fens: Optional[Sequence[str]] = None,
    sequences: Optional[Sequence[Tuple[str, Sequence[str]]]] = None,
) -> List[str]:
    """Generate `S|...` and `Q|...` reference lines using Python/Numba ground truth."""
    import numpy as np

    from chess_engine.classical.board_operations import make_move_undo, make_null_move
    from chess_engine.classical.constants import MAX_PLY
    from chess_engine.classical.core import generate_legal_moves
    from chess_engine.classical.engine_types import (
        create_default_search_context,
        undo_entry_dtype,
    )
    from chess_engine.classical.fen_parser import parse_fen
    from chess_engine.classical.move import move_to_uci
    from chess_engine.nnue.evaluation import evaluate_position
    from chess_engine.nnue.nnue_net import evaluate_numpy_reference

    fens = list(get_static_fens() if static_fens is None else static_fens)
    seqs = list(LAZY_SEQUENCES if sequences is None else sequences)

    ctx = create_default_search_context(tt_mb=1, net=net, use_simd=True)
    lines: List[str] = [
        f"# NNUE parity reference: {net.summary()}",
        "# S|<fen>|<exp_raw>|<exp_eval>",
        "# Q|<start_fen>|<space_sep_uci_moves_with_optional_null>|<comma_sep_exp_evals>",
    ]

    for fen in fens:
        p_bbs, o_bbs, g_state = parse_fen(fen)
        exp_raw = int(evaluate_numpy_reference(p_bbs, int(g_state[0]), net))
        exp_eval = int(evaluate_position(p_bbs, o_bbs, g_state, ctx=ctx)[0])
        lines.append(f"S|{fen}|{exp_raw}|{exp_eval}")

    undo = np.zeros(MAX_PLY + 4, dtype=undo_entry_dtype)
    for start_fen, moves in seqs:
        p_bbs, o_bbs, g_state = parse_fen(start_fen)
        ply = 0
        evals: List[int] = []
        for tok in moves:
            if tok == "null":
                s_side = g_state[0]
                s_ep = g_state[2]
                s_hm = g_state[3]
                s_key = g_state[4]
                make_null_move(g_state)
                evals.append(int(evaluate_position(p_bbs, o_bbs, g_state, ctx=ctx)[0]))
                g_state[0] = s_side
                g_state[2] = s_ep
                g_state[3] = s_hm
                g_state[4] = s_key
                continue

            legal = generate_legal_moves(p_bbs, o_bbs, g_state)
            target = None
            for mv in legal:
                if move_to_uci(mv) == tok:
                    target = mv
                    break
            if target is None:
                raise ValueError(
                    f"Illegal move {tok!r} at ply {ply} in sequence starting from {start_fen!r}"
                )
            make_move_undo(p_bbs, o_bbs, g_state, target, undo, ply)
            ply += 1
            evals.append(int(evaluate_position(p_bbs, o_bbs, g_state, ctx=ctx)[0]))

        lines.append(
            f"Q|{start_fen}|{' '.join(moves)}|{','.join(str(v) for v in evals)}"
        )

    return lines


def write_reference_file(
    ref_path: str | Path,
    net,
    static_fens: Optional[Sequence[str]] = None,
    sequences: Optional[Sequence[Tuple[str, Sequence[str]]]] = None,
) -> Tuple[int, int]:
    """Write `S|` and `Q|` reference lines with strict LF endings; returns (n_static, n_seq)."""
    lines = generate_reference_lines(net, static_fens=static_fens, sequences=sequences)
    out = Path(ref_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(lines) + "\n")
    n_s = sum(1 for ln in lines if ln.startswith("S|"))
    n_q = sum(1 for ln in lines if ln.startswith("Q|"))
    return n_s, n_q


def run_parity_check(
    exe_path: Path,
    net_spec: str,
    ref_path: Path,
    timeout_s: float = 120.0,
) -> subprocess.CompletedProcess:
    """Invoke `chess_cpp nnue-parity <net_spec> <ref_path>`."""
    return subprocess.run(
        [str(exe_path), "nnue-parity", str(net_spec), str(ref_path)],
        cwd=str(exe_path.parent),
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=timeout_s,
    )


def _output_reports_zero_diff(stdout: str) -> bool:
    return bool(re.search(r"max_diff\s*=\s*0\b", stdout))


def _generate_and_optionally_verify(
    work_dir: Path,
    net_names: Sequence[str],
    run_parity: bool,
    exe_path: Optional[Path],
) -> int:
    from chess_engine.nnue.nnue_net import save_nnue_network

    builders = {
        "stage1": build_stage1_network,
        "stage2": build_stage2_network,
        "fallback": build_fallback_network,
    }
    all_ok = True
    for name in net_names:
        if name not in builders:
            raise ValueError(f"Unknown network preset: {name!r} (expected stage1, stage2, fallback)")
        net = builders[name]()
        ref_path = work_dir / f"nnue_ref_{name}.txt"
        n_s, n_q = write_reference_file(ref_path, net)
        if name == "fallback":
            net_spec = "fallback"
        else:
            net_path = work_dir / f"nnue_{name}.nnue"
            save_nnue_network(net_path, net)
            net_spec = str(net_path.resolve())
        print(
            f"[gen-nnue-ref] {name}: {n_s} static + {n_q} sequences -> {ref_path} ({net.summary()})",
            flush=True,
        )
        if run_parity:
            assert exe_path is not None
            proc = run_parity_check(exe_path, net_spec, ref_path)
            out_s = (proc.stdout or "").strip()
            err_s = (proc.stderr or "").strip()
            zero_ok = proc.returncode == 0 and _output_reports_zero_diff(out_s)
            status = "PASS" if zero_ok else "FAIL"
            print(f"[nnue-parity] {name}: {status} (rc={proc.returncode})", flush=True)
            if out_s:
                for ln in out_s.splitlines():
                    print(f"  {ln}", flush=True)
            if err_s:
                for ln in err_s.splitlines():
                    print(f"  [stderr] {ln}", flush=True)
            if not zero_ok:
                all_ok = False
    return 0 if all_ok else 1


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Generate & verify C++ vs Python NNUE parity references")
    ap.add_argument("--repo", default=DEFAULT_REPO, help="Path to chess_numba repo (auto-detected)")
    ap.add_argument("--exe", default="", help="Path to chess_cpp binary (auto-detected)")
    ap.add_argument(
        "--out-dir",
        default="",
        help="Optional directory to write generated .nnue and reference files",
    )
    ap.add_argument(
        "--run-parity",
        action="store_true",
        help="Run `chess_cpp nnue-parity` for Stage 1, Stage 2, and fallback (exit 0 iff max_diff=0)",
    )
    ap.add_argument(
        "--nets",
        default="stage1,stage2,fallback",
        help="Comma-separated network presets to generate/check (default: stage1,stage2,fallback)",
    )
    args = ap.parse_args(argv)

    _ensure_repo_on_path(args.repo)
    net_names = [x.strip().lower() for x in args.nets.split(",") if x.strip()]
    if not net_names:
        raise ValueError("--nets must specify at least one network preset")

    run_parity = bool(args.run_parity) or (not args.out_dir)
    exe_path = resolve_cpp_exe(args.exe or None) if run_parity else None

    if args.out_dir:
        out_dir = Path(args.out_dir).resolve()
        out_dir.mkdir(parents=True, exist_ok=True)
        return _generate_and_optionally_verify(out_dir, net_names, run_parity, exe_path)

    with tempfile.TemporaryDirectory(prefix="cpp_nnue_parity_") as tmp:
        return _generate_and_optionally_verify(Path(tmp), net_names, run_parity, exe_path)


if __name__ == "__main__":
    raise SystemExit(main())
