"""Generate bit-exact HCE evaluation and SEE parity references from chess_numba.

Outputs:
  tests/eval_reference.txt   name|score_full|pin_w_hex|pin_b_hex|score_lazy|fen
  tests/see_reference.txt    fen|move_u16|see_val|ge_0|ge_neg100|ge_pos100

Also benchmarks Numba static eval (warm pawn/material tables, direct JIT call
without Python wrapper invalidation) for an apples-to-apples comparison with
`chess_cpp.exe eval-bench`.

    python tools/gen_eval_reference.py [--repo ../chess_numba/chess_numba]
"""
import argparse
import os
import sys
import time

def _detect_default_repo(root):
    for cand in (
        os.path.dirname(root),
        os.path.join(root, "..", "chess_numba", "chess_numba"),
        os.path.join(root, "..", "chess_numba"),
    ):
        norm = os.path.normpath(cand)
        if os.path.isdir(os.path.join(norm, "chess_engine", "classical")):
            return norm
    return os.path.normpath(os.path.join(root, "..", "chess_numba", "chess_numba"))


HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
DEFAULT_REPO = _detect_default_repo(ROOT)
EVAL_OUT = os.path.join(ROOT, "tests", "eval_reference.txt")
SEE_OUT = os.path.join(ROOT, "tests", "see_reference.txt")

HANDCRAFTED = [
    ("startpos", "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"),
    ("startpos-b", "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR b KQkq - 0 1"),
    ("kiwipete", "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1"),
    ("kiwipete-b", "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R b KQkq - 0 1"),
    ("pos3", "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1"),
    ("pos4", "r3k2r/Pppp1ppp/1b3nbN/nP6/BBP1P3/q4N2/Pp1P2PP/R2Q1RK1 w kq - 0 1"),
    ("pos5", "rnbq1k1r/pp1Pbppp/2p5/8/2B5/8/PPP1NnPP/RNBQK2R w KQ - 1 8"),
    # Rule50 damping / scale decay
    ("r50-24", "r1bqkb1r/pppp1ppp/2n2n2/4p3/2B1P3/5N2/PPPP1PPP/RNBQK2R w KQkq - 24 12"),
    ("r50-60", "4k3/8/8/3r4/3R4/8/4PP2/4K3 w - - 60 40"),
    ("r50-90", "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 90 50"),
    # Lazy eval cutoff (large material imbalance)
    ("lazy-cut-w", "4k3/8/8/8/8/8/PPPPPPPP/RNBQKBNR w KQ - 0 1"),
    ("lazy-cut-b", "rnbqkbnr/pppppppp/8/8/8/8/8/4K3 b kq - 0 1"),
    # Specialized endgames (10 types)
    ("eg-knnk-w", "4k3/8/8/8/8/4NN2/8/4K3 w - - 0 1"),
    ("eg-knnk-b", "4k3/4nn2/8/8/8/8/8/4K3 b - - 0 1"),
    ("eg-kbnk-w", "k7/8/2K5/8/8/4B3/4N3/8 w - - 0 1"),
    ("eg-kbnk-b", "8/8/8/8/3bn3/2k5/8/K7 b - - 0 1"),
    ("eg-kbnk-stale", "k7/2N5/1K6/8/8/8/8/2B5 b - - 0 1"),
    ("eg-kpk-win", "8/8/8/8/8/4k3/4P3/4K3 w - - 0 1"),
    ("eg-kpk-draw", "8/8/8/4k3/8/4K3/4P3/8 b - - 0 1"),
    ("eg-kpk-b", "8/4p3/4k3/8/8/8/8/4K3 b - - 0 1"),
    ("eg-krkp-w", "8/8/3k4/3p4/8/3R4/4K3/8 w - - 0 1"),
    ("eg-krkp-b", "8/4k3/3r4/8/3P4/3K4/8/8 b - - 0 1"),
    ("eg-krkb", "8/8/3k4/3b4/8/3R4/4K3/8 w - - 0 1"),
    ("eg-krkn", "8/8/3k4/3n4/8/3R4/4K3/8 w - - 0 1"),
    ("eg-kqkp-a7", "k7/P7/1K6/8/8/8/8/4q3 w - - 0 1"),
    ("eg-kqkp-win", "8/8/3k4/3p4/8/3Q4/4K3/8 w - - 0 1"),
    ("eg-kqkr", "8/8/3k4/3r4/8/3Q4/4K3/8 w - - 0 1"),
    ("eg-knnkp", "8/8/3k4/3p4/8/3NN3/4K3/8 w - - 0 1"),
    ("eg-kxk-q", "k7/8/2K5/8/8/8/8/4Q3 w - - 0 1"),
    ("eg-kxk-stale", "k7/8/1Q6/8/8/8/8/4K3 b - - 0 1"),
    ("eg-kxk-bb", "k7/8/2K5/8/8/3BB3/8/8 w - - 0 1"),
    ("eg-kxk-b", "k7/8/2K5/8/8/3B4/8/8 w - - 0 1"),
    # Specialized scale factors
    ("sf-kbps-wrong", "k7/P7/8/8/8/5B2/8/4K3 w - - 0 1"),
    ("sf-kbps-right", "7k/7P/8/8/8/5B2/8/4K3 w - - 0 1"),
    ("sf-kbpkb-ocb", "8/8/4k3/4P3/4K3/8/3B1b2/8 w - - 0 1"),
    ("sf-kbpkb-scb", "8/4k3/4P3/8/4K3/8/3B2b1/8 w - - 0 1"),
    ("sf-kpsk", "1k6/P7/P7/8/8/8/8/4K3 w - - 0 1"),
    ("sf-kpkp", "8/8/4k3/4p3/4P3/4K3/8/8 w - - 0 1"),
    ("sf-knpkb", "8/8/4k3/4P3/8/4K3/3N1b2/8 w - - 0 1"),
    ("sf-kbppkb", "8/4k3/4PP2/8/8/3B1b2/4K3/8 w - - 0 1"),
    ("sf-krppkrp", "8/3k4/3p4/3PP3/8/3R1r2/4K3/8 w - - 0 1"),
    ("sf-kbpkn", "8/4k3/4P3/8/8/3B2n1/4K3/8 w - - 0 1"),
    ("sf-knpk", "k7/P7/8/8/8/5N2/8/4K3 w - - 0 1"),
    ("sf-krpkb-a", "k7/8/8/P7/8/3b4/8/R3K3 w - - 0 1"),
    ("sf-krpkr-phil", "8/8/3k4/8/4P3/3rK3/8/4R3 b - - 0 1"),
    ("sf-krpkr-luc", "4k3/4P3/8/8/8/4K3/4R3/3r4 w - - 0 1"),
    ("sf-kqkrps", "8/4k3/3p4/4r3/8/2K5/8/Q7 w - - 0 1"),
    ("sf-ocb-pure", "8/2p2p2/4k3/8/2P2P2/4K3/3B2b1/8 w - - 0 1"),
    ("sf-no-pawn", "8/8/4k3/8/4r3/3B4/4K3/5R2 w - - 0 1"),
    # SEE edge cases (pins, x-rays, EP, promotions)
    ("see-ep-pin", "8/8/8/KPp4r/8/8/8/6k1 w - c6 0 2"),
    ("see-promo", "n1n5/PPPk4/8/8/8/8/4Kppp/5N1N w - - 0 1"),
    ("see-xray", "4k3/4r3/4r3/4q3/4p3/4R3/4R3/4Q1K1 w - - 0 1"),
    ("see-pin-def", "4k3/8/4r3/8/4p3/4N3/4K3/3R4 w - - 0 1"),
    ("see-complex", "1k1r4/1pp4p/p7/4p3/8/P5P1/1PP4P/2K1R3 w - - 0 1"),
    ("see-promo-b", "n1n5/PPPk4/8/8/8/8/4Kppp/5N1N b - - 0 1"),
]

EPD_SOURCES = [
    ("fortresses", "data/epd/fortresses.epd", None),
    ("bk", "data/epd/bratko-kopec.epd", None),
    ("kaufman", "data/epd/kaufman.epd", None),
    ("lct2", "data/epd/lct2.epd", None),
    ("nolot", "data/epd/nolot.epd", None),
    ("sbd", "data/epd/silent-but-deadly.epd", None),
    ("blindspot", "data/epd/blindspot_sf11.epd", 100),
    ("openings", "data/hist_diag_openings_500.epd", 100),
    ("puzzles", "data/hist_diag_puzzles_500.epd", 100),
]


def load_epd_fens(repo, rel_path, prefix, limit):
    full = os.path.join(repo, rel_path)
    out = []
    if not os.path.exists(full):
        return out
    with open(full, "r", encoding="utf-8", errors="ignore") as f:
        for i, line in enumerate(f):
            s = line.strip()
            if not s or s.startswith("#"):
                continue
            toks = s.split()
            if len(toks) < 4:
                continue
            # Preserve halfmove clock if present before EPD opcodes.
            hm = "0"
            fm = "1"
            if len(toks) >= 5 and toks[4].isdigit():
                hm = toks[4]
                if len(toks) >= 6 and toks[5].rstrip(";").isdigit():
                    fm = toks[5].rstrip(";")
            fen = f"{toks[0]} {toks[1]} {toks[2]} {toks[3]} {hm} {fm}"
            out.append((f"{prefix}-{len(out)}", fen))
            if limit is not None and len(out) >= limit:
                break
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", default=DEFAULT_REPO)
    ap.add_argument("--bench-iters", type=int, default=50)
    args = ap.parse_args()
    repo = os.path.abspath(args.repo)
    sys.path.insert(0, repo)

    import numpy as np
    from chess_engine.classical.fen_parser import parse_fen
    from chess_engine.classical.engine_types import create_default_search_context
    from chess_engine.classical.evaluation import evaluate_position, _evaluate_position_jit
    from chess_engine.classical.move_generator import generate_legal_moves, get_pinned_pieces
    from chess_engine.classical.move import get_from_square, get_to_square, get_special_move_flag, get_promotion_piece, SPECIAL_MOVE_FLAG_PROMOTION
    from chess_engine.classical.see import see, see_ge

    cases = list(HANDCRAFTED)
    seen_fens = {fen for _, fen in cases}
    for prefix, rel, lim in EPD_SOURCES:
        for name, fen in load_epd_fens(repo, rel, prefix, lim):
            if fen not in seen_fens:
                seen_fens.add(fen)
                cases.append((name, fen))

    print(f"Loaded {len(cases)} unique positions", flush=True)

    # Generate eval_reference.txt
    parsed = []
    lines = ["# name|score_full|pin_w_hex|pin_b_hex|score_lazy|fen"]
    for name, fen in cases:
        try:
            pb, ob, gs = parse_fen(fen)
        except Exception as e:
            print(f"Skipping bad FEN {name}: {e}")
            continue
        sc_f, pin_w, pin_b = evaluate_position(pb, ob, gs, lazy=False)
        sc_l, _, _ = evaluate_position(pb, ob, gs, lazy=True)
        lines.append(f"{name}|{int(sc_f)}|{int(pin_w):016x}|{int(pin_b):016x}|{int(sc_l)}|{fen}")
        parsed.append((pb, ob, gs))

    os.makedirs(os.path.dirname(EVAL_OUT), exist_ok=True)
    with open(EVAL_OUT, "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(lines) + "\n")
    print(f"Wrote {EVAL_OUT} ({len(parsed)} positions)", flush=True)

    # Benchmark Numba warm static eval (direct _evaluate_position_jit with warm SearchContext)
    ctx = create_default_search_context(tt_mb=1)
    for pb, ob, gs in parsed:
        _evaluate_position_jit(pb, ob, gs, False, ctx)
    sink = 0
    t0 = time.perf_counter()
    for _ in range(args.bench_iters):
        for pb, ob, gs in parsed:
            sink += int(_evaluate_position_jit(pb, ob, gs, False, ctx)[0])
    dt = time.perf_counter() - t0
    n_evals = len(parsed) * args.bench_iters
    print(f"Numba warm eval bench: {n_evals} evals in {dt:.4f}s -> {n_evals / dt:.0f} evals/s ({1e9 * dt / n_evals:.1f} ns/eval) [sink={sink}]", flush=True)

    # Generate see_reference.txt (captures, EP, promotions + sample quiet moves)
    see_fens = [fen for name, fen in HANDCRAFTED if name.startswith(("see-", "kiwipete", "pos3", "pos4", "pos5"))]
    see_fens += [fen for name, fen in cases if name.startswith(("puzzles-", "sbd-"))][:40]
    see_lines = ["# fen|move_u16|see_val|ge_0|ge_neg100|ge_pos100"]
    see_count = 0
    for fen in see_fens:
        try:
            pb, ob, gs = parse_fen(fen)
        except Exception:
            continue
        pw = int(get_pinned_pieces(pb, ob, 0))
        pb_m = int(get_pinned_pieces(pb, ob, 1))
        moves = generate_legal_moves(pb, ob, gs).tolist()
        for idx, m in enumerate(moves):
            mv = np.uint16(m)
            frm = int(get_from_square(mv))
            to = int(get_to_square(mv))
            flag = int(get_special_move_flag(mv))
            is_cap = bool(int(ob[2]) & (1 << to)) or flag == 2
            is_promo = flag == int(SPECIAL_MOVE_FLAG_PROMOTION)
            if not (is_cap or is_promo or idx % 8 == 0):
                continue
            promo = (int(get_promotion_piece(mv)) + 1) if is_promo else 4
            s_val = int(see(pb, ob, int(gs[0]), frm, to, pw, pb_m, -1, -1, promo))
            ge0 = int(bool(see_ge(pb, ob, int(gs[0]), frm, to, 0, pw, pb_m, -1, -1, promo)))
            gen = int(bool(see_ge(pb, ob, int(gs[0]), frm, to, -100, pw, pb_m, -1, -1, promo)))
            gep = int(bool(see_ge(pb, ob, int(gs[0]), frm, to, 100, pw, pb_m, -1, -1, promo)))
            see_lines.append(f"{fen}|{int(m)}|{s_val}|{ge0}|{gen}|{gep}")
            see_count += 1

    with open(SEE_OUT, "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(see_lines) + "\n")
    print(f"Wrote {SEE_OUT} ({see_count} moves)", flush=True)


if __name__ == "__main__":
    main()
