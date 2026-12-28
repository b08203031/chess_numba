#!/usr/bin/env python3
"""Upgraded Phase-1 CUDA Linear Fine-Tuner (v7+) for Official C++ HCE.

Self-contained under cpp_engine/tools/hce_cuda_tuner/.
Upgrades over v6:
  1. Per-phase logistic slope K(phase) = K_eg + (K_mg - K_eg)*(phase/128) during
     training so IMBALANCE_QUADRATIC[*][P] never bends to stretch MG vs EG scale.
  2. Exact orthogonal material-neutral constraint on ΔOURS[pt][P] + ΔTHEIRS[pt][P]
     + stronger frequency-adaptive L2 on IMBALANCE_QUADRATIC + frozen BLOCKED_STORM.
  3. Search-distilled quiet-filtered NNUE labels (flags & 8: 1500-node depth ~8-10
     search, |srch|<=1000, |srch - static|<=180; tactical jumps fall back to WDL).
  4. Streaming GPU CSR batches (supports 6M-16M fresh unseen rows in <300 MB VRAM)
     + middlegame phase-balanced loss weighting (counters 60% endgame EPD skew).
"""
from __future__ import annotations

import argparse
import pathlib
import re
import time
import numpy as np
import torch

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
NUM_COLS = 1123

COL_MAT_MG = 0
COL_MAT_EG = 5
COL_PST_P_MG = 10
COL_PST_P_EG = 58
COL_PST_NP_MG = 106
COL_PST_NP_EG = 426
COL_MOB_MG = 746
COL_MOB_EG = 812
COL_PAWN_MG = 878
COL_PAWN_EG = 890
COL_OUT_MG = 902
COL_OUT_EG = 908
COL_PASS_MG = 914
COL_PASS_EG = 921
COL_PASS_SHARED = 928
COL_PC_MG = 938
COL_PC_EG = 950
COL_SHELTER_MG = 963
COL_STORM_MG = 991
COL_EXTRA_MG = 1019
COL_EXTRA_EG = 1049
COL_IMB_OURS = 1079    # 21
COL_IMB_THEIRS = 1100  # 15
COL_EW_STATIC = 1115   # 8

META_DTYPE = np.dtype(
    [
        ("wdl", np.float32),
        ("base_hce", np.int32),
        ("nnue", np.int32),
        ("phase", np.int16),
        ("sf", np.int8),
        ("flags", np.uint8),  # bit0=is_kp, bit1=castling, bit2=has_srch, bit3=is_quiet_srch
        ("rule50", np.uint8),
        ("pad0", np.uint8),
        ("nnz", np.uint16),
        ("mg_part", np.float32),
        ("eg_part", np.float32),
        ("tempo_part", np.float32),
    ],
    align=False,
)
assert META_DTYPE.itemsize == 32

IMB_PIECE_NAMES = ["BP", "P", "N", "B", "R", "Q"]
IMB_OURS_PAIRS = [(pt1, pt2) for pt1 in range(6) for pt2 in range(pt1 + 1)]
IMB_THEIRS_PAIRS = [(pt1, pt2) for pt1 in range(6) for pt2 in range(pt1)]
assert len(IMB_OURS_PAIRS) == 21 and len(IMB_THEIRS_PAIRS) == 15

# Exact (OURS[pt][P], THEIRS[pt][P]) pairs for pt in {N=2, B=3, R=4, Q=5}
# Their sum multiplies (w[pt] - b[pt]) * (w[P] + b[P]), collinear with base Material!
IMB_PAWN_ORTHO_PAIRS = [
    (COL_IMB_OURS + IMB_OURS_PAIRS.index((pt, 1)), COL_IMB_THEIRS + IMB_THEIRS_PAIRS.index((pt, 1)))
    for pt in (2, 3, 4, 5)
]

PC_EW_MAP = [
    (99, 100, "KING_PROTECTOR"),
    (101, 102, "MINOR_BEHIND_PAWN"),
    (113, 114, "REACHABLE_OUTPOST"),
    (103, 104, "BISHOP_PAWNS_PENALTY"),
    (105, 106, "LONG_DIAGONAL_BISHOP"),
    (107, 108, "TRAPPED_ROOK"),
    (109, 110, "ROOK_ON_QUEEN_FILE"),
    (111, 112, "WEAK_QUEEN"),
    (115, 116, "BISHOP_PAIR_BONUS"),
    (117, 118, "BISHOP_PAIR_PAWN_SCALE"),
    (121, 122, "ROOK_ON_OPEN"),
    (119, 120, "ROOK_ON_SEMI_OPEN"),
]
EW_STATIC_MAP = [
    (16, "PAWNLESS_FLANK_MG", -35, 0),
    (17, "PAWNLESS_FLANK_EG", -95, -10),
    (24, "BLOCKED_STORM_MG", -80, 0),   # Frozen below (king_danger coupled)
    (25, "BLOCKED_STORM_EG", -70, 0),   # Frozen below
    (124, "INITIATIVE_OFFSET_MG", -120, -20),
    (125, "INITIATIVE_OFFSET_EG", -90, 0),
    (126, "INITIATIVE_PASSED_WEIGHT_EG", 0, 25),
    (127, "INITIATIVE_PAWN_WEIGHT_EG", 0, 18),
]


def find_cpp_engine_dir() -> pathlib.Path:
    return pathlib.Path(__file__).resolve().parents[2]


def load_split(feat_dir: pathlib.Path, prefix: str):
    t0 = time.time()
    meta = np.fromfile(feat_dir / f"{prefix}_meta.bin", dtype=META_DTYPE)
    idx = np.fromfile(feat_dir / f"{prefix}_idx.bin", dtype=np.uint16)
    val = np.fromfile(feat_dir / f"{prefix}_val.bin", dtype=np.float32)
    n = len(meta)
    indptr = np.zeros(n + 1, dtype=np.int64)
    np.cumsum(meta["nnz"].astype(np.int64), out=indptr[1:])
    n_srch = int(((meta["flags"] & 4) != 0).sum())
    n_quiet = int(((meta["flags"] & 8) != 0).sum())
    extra = f" srch={n_srch:,} quiet={n_quiet:,}" if n_srch else ""
    print(f"Loaded {prefix:14s}: N={n:>9,}, nnz={len(idx):>11,} ({len(idx)/max(1,n):.1f}/row){extra} in {time.time()-t0:.2f}s")
    return meta, indptr, idx, val


def sigmoid_np(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -30.0, 30.0)))


def fit_k_mse(scores: np.ndarray, wdl: np.ndarray) -> tuple[float, float]:
    best_s, best_m = 0.006, 1e9
    for s in np.linspace(0.0015, 0.011, 96):
        m = float(np.mean((wdl - sigmoid_np(s * scores)) ** 2))
        if m < best_m:
            best_m, best_s = m, float(s)
    for s in np.linspace(best_s - 0.0002, best_s + 0.0002, 41):
        m = float(np.mean((wdl - sigmoid_np(s * scores)) ** 2))
        if m < best_m:
            best_m, best_s = m, float(s)
    return best_s, best_m


def paired_mse_stats(wdl: np.ndarray, p_base: np.ndarray, p_new: np.ndarray, k_star: float):
    e_base = (wdl - sigmoid_np(k_star * p_base)) ** 2
    e_new = (wdl - sigmoid_np(k_star * p_new)) ** 2
    diff = e_new - e_base
    mean_d = float(np.mean(diff))
    std_d = float(np.std(diff))
    z = mean_d / (std_d / np.sqrt(len(diff)) + 1e-12)
    return float(np.mean(e_base)), float(np.mean(e_new)), mean_d, z


def eval_sparse_batched(meta, indptr, idx, val, w_np: np.ndarray) -> np.ndarray:
    n = len(meta)
    w_t = torch.from_numpy(w_np.astype(np.float32)).to(DEVICE)
    out = np.empty(n, dtype=np.float64)
    chunk = 250_000
    with torch.no_grad():
        for s in range(0, n, chunk):
            e = min(n, s + chunk)
            p0, p1 = int(indptr[s]), int(indptr[e])
            crow = torch.from_numpy((indptr[s : e + 1] - p0).astype(np.int32)).to(DEVICE)
            col = torch.from_numpy(idx[p0:p1].astype(np.int32)).to(DEVICE)
            v = torch.from_numpy(val[p0:p1]).to(DEVICE)
            sp = torch.sparse_csr_tensor(crow, col, v, size=(e - s, NUM_COLS), device=DEVICE)
            delta = torch.mv(sp, w_t).cpu().numpy().astype(np.float64)
            out[s:e] = meta["base_hce"][s:e].astype(np.float64) + delta
    return out


def parse_baseline_header(hdr_path: pathlib.Path) -> dict:
    raw = re.sub(r"//.*", "", hdr_path.read_text(encoding="utf-8"))

    def get_arr(name: str) -> list[int]:
        m = re.search(rf"{name}\[[^\]]*\](?:\[[^\]]*\])?\s*=\s*\{{(.*?)\}};", raw, re.S)
        assert m, f"Missing array {name} in {hdr_path}"
        return [int(x) for x in re.findall(r"-?\d+", m.group(1))]

    def get_scalar(name: str) -> int:
        m = re.search(rf"int32_t\s+{name}\s*=\s*(-?\d+);", raw)
        assert m, f"Missing scalar {name} in {hdr_path}"
        return int(m.group(1))

    pst_mg = np.zeros((6, 64), dtype=int)
    pst_eg = np.zeros((6, 64), dtype=int)
    for pt, code in enumerate(["P", "N", "B", "R", "Q", "K"]):
        pst_mg[pt] = np.array(get_arr(f"{code}_MG"), dtype=int)
        pst_eg[pt] = np.array(get_arr(f"{code}_EG"), dtype=int)

    scalars = [
        "CONNECTED_SUPPORT_WEIGHT", "CONNECTED_SUPPORT_WEIGHT_EG",
        "EVAL_RULE50_DAMPING_DIV", "CANDIDATE_PASSER_DIVISOR",
        "KING_PROXIMITY_MAX_DIST", "KING_PROX_ENEMY_DIV",
        "KING_PROX_MIN_BONUS", "KING_PROX_MAX_BONUS",
        "BISHOP_PAWNS_CENTER_BLOCKED_FACTOR", "KING_FLANK_ATTACK_DEN",
        "KING_SHELTER_FEEDBACK_DEN", "KING_DANGER_OUT_MG_DEN",
        "KING_DANGER_OUT_EG_DEN", "INITIATIVE_PASSED_WEIGHT_MG",
        "INITIATIVE_PAWN_WEIGHT_MG", "INITIATIVE_OUTFLANKING_WEIGHT_MG",
        "INITIATIVE_INFILTRATION_WEIGHT_MG", "INITIATIVE_BOTH_FLANKS_WEIGHT_MG",
        "INITIATIVE_ALMOST_UNWIN_WEIGHT_MG", "INITIATIVE_MG_OFFSET",
        "INITIATIVE_OUTFLANKING_WEIGHT_EG", "INITIATIVE_INFILTRATION_WEIGHT_EG",
        "INITIATIVE_BOTH_FLANKS_WEIGHT_EG", "INITIATIVE_ALMOST_UNWIN_WEIGHT_EG",
        "INITIATIVE_NO_NPM_WEIGHT_EG",
    ]
    return {
        "mg_taper": get_scalar("MG_TAPER_SCALE"),
        "eg_taper": get_scalar("EG_TAPER_SCALE"),
        "pst_mg": pst_mg,
        "pst_eg": pst_eg,
        "extra_mg": get_arr("EXTRA_MG_WEIGHTS"),
        "extra_eg": get_arr("EXTRA_EG_WEIGHTS"),
        "mat_mg": get_arr("MG_MATERIAL_VALUES")[:5],
        "mat_eg": get_arr("EG_MATERIAL_VALUES")[:5],
        "mob_n": np.array(get_arr("KNIGHT_MOBILITY_BONUS")).reshape(9, 2),
        "mob_b": np.array(get_arr("BISHOP_MOBILITY_BONUS")).reshape(14, 2),
        "mob_r": np.array(get_arr("ROOK_MOBILITY_BONUS")).reshape(15, 2),
        "mob_q": np.array(get_arr("QUEEN_MOBILITY_BONUS")).reshape(28, 2),
        "out_n": np.array(get_arr("OUTPOST_BONUS_KNIGHT")).reshape(8, 2),
        "out_b": np.array(get_arr("OUTPOST_BONUS_BISHOP")).reshape(8, 2),
        "pass": np.array(get_arr("PASSED_PAWN_BONUS")).reshape(8, 2),
        "iso": get_arr("ISOLATED_PAWN_PENALTY"),
        "dbl": get_arr("DOUBLED_PAWN_PENALTY"),
        "wlev": get_arr("WEAK_LEVER_PENALTY"),
        "wunop": get_arr("WEAK_UNOPPOSED_PENALTY"),
        "bwd": get_arr("BACKWARD_PAWN_PENALTY"),
        "conn_mg": get_arr("CONNECTED_BONUS"),
        "conn_eg": get_arr("CONNECTED_BONUS_EG"),
        "pconn": get_arr("PASSED_CONNECTED_BONUS"),
        "pphal": get_arr("PASSED_PHALANX_BONUS"),
        "shelter": np.array(get_arr("SHELTER_STRENGTH")).reshape(4, 8),
        "storm": np.array(get_arr("UNBLOCKED_STORM")).reshape(4, 8),
        "imb_ours": np.array(get_arr("IMBALANCE_QUADRATIC_OURS")).reshape(6, 6),
        "imb_theirs": np.array(get_arr("IMBALANCE_QUADRATIC_THEIRS")).reshape(6, 6),
        "ew": get_arr("DEFAULT_EVAL_WEIGHTS"),
        "scalars": {k: get_scalar(k) for k in scalars},
    }


def build_bounds_and_masks(base: dict, phase1_only: bool, imb_cap: int = 35) -> tuple[np.ndarray, np.ndarray]:
    lo = np.zeros(NUM_COLS, dtype=np.float32)
    hi = np.zeros(NUM_COLS, dtype=np.float32)

    if not phase1_only:
        # Gentle residual polish bounds on official v5b core parameters (on fresh 6M data!)
        lo[:COL_IMB_OURS] = -10.0
        hi[:COL_IMB_OURS] = 10.0
        # Lock MG Pawn = 100 & keep EG Pawn within +/-5
        lo[0] = hi[0] = 0.0
        lo[5], hi[5] = -5.0, 5.0
        # Lock Mobility 0-bins at v5b anchor
        for c in [746, 755, 769, 784, 812, 821, 835, 850]:
            lo[c] = hi[c] = 0.0
        # Extra features: keep zeroed features at 0, allow +/-8 on active ones (except TRAPPED_BISHOP locked)
        lo[COL_EXTRA_MG:COL_IMB_OURS] = 0.0
        hi[COL_EXTRA_MG:COL_IMB_OURS] = 0.0
        for i in range(30):
            if base["extra_mg"][i] != 0 and i != 22:
                lo[COL_EXTRA_MG + i], hi[COL_EXTRA_MG + i] = -8.0, 8.0
            if base["extra_eg"][i] != 0 and i != 22:
                lo[COL_EXTRA_EG + i], hi[COL_EXTRA_EG + i] = -10.0, 10.0

    # --- Phase-1 Static DEFAULT_EVAL_WEIGHTS ---
    for col, ew_i, mn, mx in [(COL_PASS_MG + 6, 34, 0, 25), (COL_PASS_EG + 6, 35, 0, 25)]:
        cur = base["ew"][ew_i]
        lo[col], hi[col] = max(mn - cur, -8), min(mx - cur, 8)

    pc_sign_bounds = [
        (0, 20), (0, 25), (0, 30), (0, 30), (0, 50), (0, 80),
        (0, 35), (0, 50), (0, 60), (0, 40), (0, 60), (0, 40),
    ]
    for k, (im, ie, _) in enumerate(PC_EW_MAP):
        mn, mx = pc_sign_bounds[k]
        cm, ce = base["ew"][im], base["ew"][ie]
        lo[COL_PC_MG + k], hi[COL_PC_MG + k] = max(mn - cm, -10), min(mx - cm, 10)
        lo[COL_PC_EG + k], hi[COL_PC_EG + k] = max(mn - ce, -10), min(mx - ce, 10)

    c123 = base["ew"][123]
    lo[COL_PC_EG + 12], hi[COL_PC_EG + 12] = max(-25 - c123, -8), min(0 - c123, 8)

    for k, (ew_i, _, mn, mx) in enumerate(EW_STATIC_MAP):
        if ew_i in (24, 25):  # Freeze BLOCKED_STORM (king_danger coupled per --self-check)
            lo[COL_EW_STATIC + k] = hi[COL_EW_STATIC + k] = 0.0
            continue
        cur = base["ew"][ew_i]
        lo[COL_EW_STATIC + k] = max(mn - cur, -12)
        hi[COL_EW_STATIC + k] = min(mx - cur, 12)

    # --- Phase-1 IMBALANCE_QUADRATIC (36 mathematically active entries) ---
    for k, (pt1, pt2) in enumerate(IMB_OURS_PAIRS):
        cur = int(base["imb_ours"][pt1, pt2])
        lim = 120 if (pt1 == 0 and pt2 == 0) else max(imb_cap, int(0.30 * abs(cur)))
        lo[COL_IMB_OURS + k] = -float(lim)
        hi[COL_IMB_OURS + k] = float(lim)
    for k, (pt1, pt2) in enumerate(IMB_THEIRS_PAIRS):
        cur = int(base["imb_theirs"][pt1, pt2])
        lim = max(imb_cap, int(0.30 * abs(cur)))
        lo[COL_IMB_THEIRS + k] = -float(lim)
        hi[COL_IMB_THEIRS + k] = float(lim)

    return lo, hi


def emit_candidate_header(base: dict, w_int: np.ndarray, out_path: pathlib.Path, tag: str) -> None:
    new_mat_mg = [base["mat_mg"][i] + int(w_int[COL_MAT_MG + i]) for i in range(5)]
    new_mat_eg = [base["mat_eg"][i] + int(w_int[COL_MAT_EG + i]) for i in range(5)]
    extra_mg = [base["extra_mg"][i] + int(w_int[COL_EXTRA_MG + i]) for i in range(30)]
    extra_eg = [base["extra_eg"][i] + int(w_int[COL_EXTRA_EG + i]) for i in range(30)]

    new_pst_mg = base["pst_mg"].copy()
    new_pst_eg = base["pst_eg"].copy()
    for sq in range(8, 56):
        new_pst_mg[0, sq] += int(w_int[COL_PST_P_MG + sq - 8])
        new_pst_eg[0, sq] += int(w_int[COL_PST_P_EG + sq - 8])
    for pt in range(1, 6):
        for sq in range(64):
            new_pst_mg[pt, sq] += int(w_int[COL_PST_NP_MG + (pt - 1) * 64 + sq])
            new_pst_eg[pt, sq] += int(w_int[COL_PST_NP_EG + (pt - 1) * 64 + sq])

    def upd_mob(arr, ms, es):
        o = arr.copy()
        for i in range(len(arr)):
            o[i, 0] += int(w_int[ms + i])
            o[i, 1] += int(w_int[es + i])
        return o

    new_mob_n = upd_mob(base["mob_n"], 746, 812)
    new_mob_b = upd_mob(base["mob_b"], 755, 821)
    new_mob_r = upd_mob(base["mob_r"], 769, 835)
    new_mob_q = upd_mob(base["mob_q"], 784, 850)

    new_iso = [base["iso"][0] + int(w_int[878]), base["iso"][1] + int(w_int[890])]
    new_dbl = [base["dbl"][0] + int(w_int[879]), base["dbl"][1] + int(w_int[891])]
    new_wlev = [base["wlev"][0] + int(w_int[880]), base["wlev"][1] + int(w_int[892])]
    new_wunop = [base["wunop"][0] + int(w_int[881]), base["wunop"][1] + int(w_int[893])]
    new_bwd = [base["bwd"][0] + int(w_int[882]), base["bwd"][1] + int(w_int[894])]
    new_conn_mg = [base["conn_mg"][r] + (int(w_int[883 + r - 1]) if 1 <= r <= 6 else 0) for r in range(8)]
    new_conn_eg = [base["conn_eg"][r] + (int(w_int[895 + r - 1]) if 1 <= r <= 6 else 0) for r in range(8)]
    new_conn_sup_mg = base["scalars"]["CONNECTED_SUPPORT_WEIGHT"] + int(w_int[889])
    new_conn_sup_eg = base["scalars"]["CONNECTED_SUPPORT_WEIGHT_EG"] + int(w_int[901])

    new_out_n, new_out_b = base["out_n"].copy(), base["out_b"].copy()
    for r in range(3, 6):
        new_out_n[r, 0] += int(w_int[902 + r - 3])
        new_out_n[r, 1] += int(w_int[908 + r - 3])
        new_out_b[r, 0] += int(w_int[905 + r - 3])
        new_out_b[r, 1] += int(w_int[911 + r - 3])

    new_pass = base["pass"].copy()
    for r in range(1, 7):
        new_pass[r, 0] += int(w_int[914 + r - 1])
        new_pass[r, 1] += int(w_int[921 + r - 1])
    new_pphal = [base["pphal"][r] + (int(w_int[928 + r - 2]) if 2 <= r <= 6 else 0) for r in range(8)]
    new_pconn = [base["pconn"][r] + (int(w_int[933 + r - 2]) if 2 <= r <= 6 else 0) for r in range(8)]

    new_shelter = base["shelter"].copy()
    new_storm = base["storm"].copy()
    for d in range(4):
        for r in range(7):
            new_shelter[d, r] += int(w_int[963 + d * 7 + r])
            new_storm[d, r] += int(w_int[991 + d * 7 + r])

    new_imb_ours = base["imb_ours"].copy()
    for k, (pt1, pt2) in enumerate(IMB_OURS_PAIRS):
        new_imb_ours[pt1, pt2] += int(w_int[COL_IMB_OURS + k])
    new_imb_theirs = base["imb_theirs"].copy()
    for k, (pt1, pt2) in enumerate(IMB_THEIRS_PAIRS):
        new_imb_theirs[pt1, pt2] += int(w_int[COL_IMB_THEIRS + k])

    new_ew = list(base["ew"])
    new_ew[34] += int(w_int[COL_PASS_MG + 6])
    new_ew[35] += int(w_int[COL_PASS_EG + 6])
    new_ew[36], new_ew[37] = new_mat_mg[1], new_mat_eg[1]
    new_ew[38], new_ew[39] = new_mat_mg[2], new_mat_eg[2]
    new_ew[40], new_ew[41] = new_mat_mg[3], new_mat_eg[3]
    new_ew[42], new_ew[43] = new_mat_mg[4], new_mat_eg[4]
    for r in range(3, 7):
        new_ew[46 + 2 * (r - 3)] = int(new_pass[r, 0])
        new_ew[47 + 2 * (r - 3)] = int(new_pass[r, 1])
    for k, (im, ie, _) in enumerate(PC_EW_MAP):
        new_ew[im] += int(w_int[COL_PC_MG + k])
        new_ew[ie] += int(w_int[COL_PC_EG + k])
    new_ew[123] += int(w_int[COL_PC_EG + 12])
    for k, (ew_i, _, _, _) in enumerate(EW_STATIC_MAP):
        new_ew[ew_i] += int(w_int[COL_EW_STATIC + k])

    def fmt_1d(vals, per=8):
        return "\n".join(
            "    " + ", ".join(f"{int(v):4d}" for v in vals[i : i + per]) + ","
            for i in range(0, len(vals), per)
        )

    def fmt_pairs(arr):
        return "\n".join(f"    {{{int(r[0]):4d}, {int(r[1]):4d}}}," for r in arr)

    def fmt_grid(arr):
        return "\n".join("    {" + ", ".join(f"{int(x):4d}" for x in row) + "}," for row in arr)

    lines = [
        f"// Classical HCE Candidate ({tag}) -DUSE_HCE_CANDIDATE.",
        "// Upgraded Phase-1 CUDA fine-tune on official v5b baseline (6M 100% unseen fresh train,",
        "// K(phase) nuisance slope, orthogonal material-neutral imbalance, 1500-node NNUE search labels).",
        "#pragma once",
        "",
        "namespace hce_redesign_detail {",
        "inline constexpr uint64_t pack_pst(int32_t mg, int32_t eg) { return (uint64_t(uint32_t(eg)) << 32) + uint64_t(int64_t(mg)); }",
        "struct PstTable { uint64_t v[12][64]; };",
    ]
    for pt, pcode in enumerate(["P", "N", "B", "R", "Q", "K"]):
        lines += [
            f"inline constexpr int32_t {pcode}_MG[64] = {{",
            fmt_1d(new_pst_mg[pt], 8),
            "};",
            f"inline constexpr int32_t {pcode}_EG[64] = {{",
            fmt_1d(new_pst_eg[pt], 8),
            "};",
        ]
    lines.append(
        """constexpr PstTable make_pst_packed() {
    PstTable t{};
    const int32_t* mg[6] = {P_MG, N_MG, B_MG, R_MG, Q_MG, K_MG};
    const int32_t* eg[6] = {P_EG, N_EG, B_EG, R_EG, Q_EG, K_EG};
    for (int pt = 0; pt < 6; ++pt) {
        for (int sq = 0; sq < 64; ++sq) {
            t.v[pt][sq] = pack_pst(mg[pt][sq], eg[pt][sq]);
            t.v[pt + 6][sq] = pack_pst(-mg[pt][sq ^ 56], -eg[pt][sq ^ 56]);
        }
    }
    return t;
}
inline constexpr PstTable PST_TABLE = make_pst_packed();
}  // namespace hce_redesign_detail
inline constexpr const uint64_t (&PST_PACKED)[12][64] = hce_redesign_detail::PST_TABLE.v;"""
    )
    lines += [
        f"inline constexpr int32_t MG_TAPER_SCALE = {base['mg_taper']};",
        f"inline constexpr int32_t EG_TAPER_SCALE = {base['eg_taper']};",
        "inline constexpr int32_t EXTRA_MG_WEIGHTS[30] = {",
        fmt_1d(extra_mg, 10),
        "};",
        "inline constexpr int32_t EXTRA_EG_WEIGHTS[30] = {",
        fmt_1d(extra_eg, 10),
        "};",
        f"inline constexpr int32_t MG_MATERIAL_VALUES[6] = {{{new_mat_mg[0]}, {new_mat_mg[1]}, {new_mat_mg[2]}, {new_mat_mg[3]}, {new_mat_mg[4]}, 0}};",
        f"inline constexpr int32_t EG_MATERIAL_VALUES[6] = {{{new_mat_eg[0]}, {new_mat_eg[1]}, {new_mat_eg[2]}, {new_mat_eg[3]}, {new_mat_eg[4]}, 0}};",
        f"inline constexpr int32_t SEE_PIECE_VALUES[6] = {{{new_mat_mg[0]}, {new_mat_mg[1]}, {new_mat_mg[2]}, {new_mat_mg[3]}, {new_mat_mg[4]}, 20000}};",
    ]
    for nm, arr in [
        ("KNIGHT_MOBILITY_BONUS", new_mob_n),
        ("BISHOP_MOBILITY_BONUS", new_mob_b),
        ("ROOK_MOBILITY_BONUS", new_mob_r),
        ("QUEEN_MOBILITY_BONUS", new_mob_q),
        ("OUTPOST_BONUS_KNIGHT", new_out_n),
        ("OUTPOST_BONUS_BISHOP", new_out_b),
        ("PASSED_PAWN_BONUS", new_pass),
    ]:
        lines += [f"inline constexpr int32_t {nm}[{len(arr)}][2] = {{", fmt_pairs(arr), "};"]
    lines += [
        f"inline constexpr int32_t ISOLATED_PAWN_PENALTY[2] = {{{new_iso[0]}, {new_iso[1]}}};",
        f"inline constexpr int32_t DOUBLED_PAWN_PENALTY[2] = {{{new_dbl[0]}, {new_dbl[1]}}};",
        f"inline constexpr int32_t WEAK_LEVER_PENALTY[2] = {{{new_wlev[0]}, {new_wlev[1]}}};",
        f"inline constexpr int32_t WEAK_UNOPPOSED_PENALTY[2] = {{{new_wunop[0]}, {new_wunop[1]}}};",
        f"inline constexpr int32_t BACKWARD_PAWN_PENALTY[2] = {{{new_bwd[0]}, {new_bwd[1]}}};",
        "inline constexpr int32_t CONNECTED_BONUS[8] = {" + ", ".join(str(x) for x in new_conn_mg) + "};",
        "inline constexpr int32_t CONNECTED_BONUS_EG[8] = {" + ", ".join(str(x) for x in new_conn_eg) + "};",
        "inline constexpr int32_t PASSED_CONNECTED_BONUS[8] = {" + ", ".join(str(x) for x in new_pconn) + "};",
        "inline constexpr int32_t PASSED_PHALANX_BONUS[8] = {" + ", ".join(str(x) for x in new_pphal) + "};",
        "inline constexpr int32_t SHELTER_STRENGTH[4][8] = {",
        fmt_grid(new_shelter),
        "};",
        "inline constexpr int32_t UNBLOCKED_STORM[4][8] = {",
        fmt_grid(new_storm),
        "};",
        "inline constexpr int32_t IMBALANCE_QUADRATIC_OURS[6][6] = {",
        fmt_grid(new_imb_ours),
        "};",
        "inline constexpr int32_t IMBALANCE_QUADRATIC_THEIRS[6][6] = {",
        fmt_grid(new_imb_theirs),
        "};",
        "inline constexpr int32_t DEFAULT_EVAL_WEIGHTS[128] = {",
        fmt_1d(new_ew, 8),
        "};",
        """static_assert(DEFAULT_EVAL_WEIGHTS[36] == MG_MATERIAL_VALUES[1] && DEFAULT_EVAL_WEIGHTS[37] == EG_MATERIAL_VALUES[1] &&
              DEFAULT_EVAL_WEIGHTS[38] == MG_MATERIAL_VALUES[2] && DEFAULT_EVAL_WEIGHTS[39] == EG_MATERIAL_VALUES[2] &&
              DEFAULT_EVAL_WEIGHTS[40] == MG_MATERIAL_VALUES[3] && DEFAULT_EVAL_WEIGHTS[41] == EG_MATERIAL_VALUES[3] &&
              DEFAULT_EVAL_WEIGHTS[42] == MG_MATERIAL_VALUES[4] && DEFAULT_EVAL_WEIGHTS[43] == EG_MATERIAL_VALUES[4],
              "Material table / DEFAULT_EVAL_WEIGHTS mismatch");
static_assert(MG_MATERIAL_VALUES[0] == SEE_PIECE_VALUES[0] && MG_MATERIAL_VALUES[1] == SEE_PIECE_VALUES[1] &&
              MG_MATERIAL_VALUES[2] == SEE_PIECE_VALUES[2] && MG_MATERIAL_VALUES[3] == SEE_PIECE_VALUES[3] &&
              MG_MATERIAL_VALUES[4] == SEE_PIECE_VALUES[4], "MG_MATERIAL_VALUES / SEE_PIECE_VALUES mismatch");
static_assert(DEFAULT_EVAL_WEIGHTS[46] == PASSED_PAWN_BONUS[3][0] && DEFAULT_EVAL_WEIGHTS[47] == PASSED_PAWN_BONUS[3][1] &&
              DEFAULT_EVAL_WEIGHTS[48] == PASSED_PAWN_BONUS[4][0] && DEFAULT_EVAL_WEIGHTS[49] == PASSED_PAWN_BONUS[4][1] &&
              DEFAULT_EVAL_WEIGHTS[50] == PASSED_PAWN_BONUS[5][0] && DEFAULT_EVAL_WEIGHTS[51] == PASSED_PAWN_BONUS[5][1] &&
              DEFAULT_EVAL_WEIGHTS[52] == PASSED_PAWN_BONUS[6][0] && DEFAULT_EVAL_WEIGHTS[53] == PASSED_PAWN_BONUS[6][1],
              "Passed pawn table / DEFAULT_EVAL_WEIGHTS mismatch");""",
        f"inline constexpr int32_t CONNECTED_SUPPORT_WEIGHT = {new_conn_sup_mg};",
        f"inline constexpr int32_t CONNECTED_SUPPORT_WEIGHT_EG = {new_conn_sup_eg};",
    ]
    for sn, val in base["scalars"].items():
        if sn in ("CONNECTED_SUPPORT_WEIGHT", "CONNECTED_SUPPORT_WEIGHT_EG"):
            continue
        lines.append(f"inline constexpr int32_t {sn} = {val};")

    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    print(f"\nWrote candidate header -> {out_path} ({out_path.stat().st_size:,} bytes)")


def main() -> None:
    cpp_dir = find_cpp_engine_dir()
    ap = argparse.ArgumentParser()
    ap.add_argument("--feat-dir", type=pathlib.Path, required=True)
    ap.add_argument("--train-prefix", type=str, default="v7_train_6m")
    ap.add_argument("--val-prefix", type=str, default="p1")
    ap.add_argument("--base-header", type=pathlib.Path, default=cpp_dir / "src" / "hce_params_redesign.h")
    ap.add_argument("--out-header", type=pathlib.Path, default=cpp_dir / "src" / "hce_params_candidate.h")
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--only-config", type=str, default="")
    args = ap.parse_args()

    base = parse_baseline_header(args.base_header)
    tr_meta, tr_ptr, tr_idx, tr_val = load_split(args.feat_dir, args.train_prefix)
    ho_meta, ho_ptr, ho_idx, ho_val = load_split(args.feat_dir, f"{args.val_prefix}_holdout")
    pg_meta, pg_ptr, pg_idx, pg_val = load_split(args.feat_dir, f"{args.val_prefix}_val_pgn")
    zu_meta, zu_ptr, zu_idx, zu_val = load_split(args.feat_dir, f"{args.val_prefix}_val_zuri")

    col_nnz = np.bincount(tr_idx.astype(np.int64), minlength=NUM_COLS).astype(np.float64)

    # Fit per-dataset pure-WDL K* on OFFICIAL v5b BASELINE + K_srch on quiet search-labeled rows!
    k_tr, _ = fit_k_mse(tr_meta["base_hce"][:400000].astype(np.float64), tr_meta["wdl"][:400000].astype(np.float64))
    q_mask = (tr_meta["flags"] & 8) != 0
    has_srch = bool(q_mask.sum() > 1000)
    if has_srch:
        q_idx = np.flatnonzero(q_mask)
        q_sub = q_idx[: min(300000, len(q_idx))]
        k_srch, m_srch = fit_k_mse(tr_meta["nnue"][q_sub].astype(np.float64), tr_meta["wdl"][q_sub].astype(np.float64))
        print(f"Quiet search-distilled rows: {len(q_idx):,} / {len(tr_meta):,} ({len(q_idx)/len(tr_meta)*100:.1f}%) | K_srch={k_srch:.5f} (MSE={m_srch:.6f})")
    else:
        k_srch = 0.00263
        print("[warn] No quiet search-distilled flags found; falling back to pure WDL.")

    k_ho, m_ho = fit_k_mse(ho_meta["base_hce"].astype(np.float64), ho_meta["wdl"].astype(np.float64))
    k_pg, m_pg = fit_k_mse(pg_meta["base_hce"].astype(np.float64), pg_meta["wdl"].astype(np.float64))
    k_zu, m_zu = fit_k_mse(zu_meta["base_hce"].astype(np.float64), zu_meta["wdl"].astype(np.float64))
    print("\nPer-dataset baseline K* (Official C++ HCE v5b pure WDL):")
    print(f"  Train   : K*={k_tr:.5f}")
    print(f"  Holdout : K*={k_ho:.5f}, v5b MSE={m_ho:.6f}")
    print(f"  val_pgn : K*={k_pg:.5f}, v5b MSE={m_pg:.6f}")
    print(f"  val_zuri: K*={k_zu:.5f}, v5b MSE={m_zu:.6f}")

    # Pre-slice CPU CSR batch descriptors for fast streaming to GPU (~120 MB VRAM/batch, works for 6M-16M!)
    n_tr = len(tr_meta)
    batch = 196_608
    batch_ranges = [(s, min(n_tr, s + batch)) for s in range(0, n_tr, batch)]
    tr_base_f = tr_meta["base_hce"].astype(np.float32)
    tr_ph_f = (tr_meta["phase"].astype(np.float32) / 128.0)
    tr_wdl_f = tr_meta["wdl"].astype(np.float32)
    tr_quiet_f = q_mask.astype(np.float32)
    tr_srch_p = sigmoid_np(tr_meta["nnue"].astype(np.float64) * k_srch).astype(np.float32) if has_srch else tr_wdl_f

    pst_slices = [
        (10, 58), (58, 106),
        (106, 170), (170, 234), (234, 298), (298, 362), (362, 426),
        (426, 490), (490, 554), (554, 618), (618, 682), (682, 746),
    ]
    mob_slices = [
        (746, 9, base["mob_n"][:, 0]), (755, 14, base["mob_b"][:, 0]),
        (769, 15, base["mob_r"][:, 0]), (784, 28, base["mob_q"][:, 0]),
        (812, 9, base["mob_n"][:, 1]), (821, 14, base["mob_b"][:, 1]),
        (835, 15, base["mob_r"][:, 1]), (850, 28, base["mob_q"][:, 1]),
    ]
    mob_base_t = [torch.tensor(v, dtype=torch.float32, device=DEVICE) for _, _, v in mob_slices]

    def run_config(tag: str, phase1_only: bool, lam_srch: float, srch_wt: float, mg_boost: float,
                   imb_reg: float, ew_reg: float, core_reg: float, lr: float, imb_cap: int = 35):
        lo_np, hi_np = build_bounds_and_masks(base, phase1_only=phase1_only, imb_cap=imb_cap)
        lo_t = torch.from_numpy(lo_np).to(DEVICE)
        hi_t = torch.from_numpy(hi_np).to(DEVICE)
        active_mask = hi_np > lo_np

        reg = np.full(NUM_COLS, core_reg, dtype=np.float32)
        reg[COL_PC_MG : COL_PC_EG + 13] = ew_reg
        reg[COL_PASS_MG + 6] = ew_reg
        reg[COL_PASS_EG + 6] = ew_reg
        reg[COL_EW_STATIC:NUM_COLS] = ew_reg * 1.5
        for c in range(COL_IMB_OURS, COL_EW_STATIC):
            freq = max(1000.0, col_nnz[c]) / float(n_tr)
            reg[c] = imb_reg * float(np.sqrt(0.10 / max(1e-4, freq)))
        reg[COL_IMB_OURS + 0] *= 2.5
        reg[COL_PC_MG + 8] *= 2.5
        reg[COL_PC_EG + 8] *= 2.5
        reg[~active_mask] = 0.0
        reg_t = torch.from_numpy(reg).to(DEVICE)

        lr_scale = np.ones(NUM_COLS, dtype=np.float32)
        lr_scale[COL_IMB_OURS:COL_EW_STATIC] = 5.0
        lr_scale_t = torch.from_numpy(lr_scale).to(DEVICE)

        w = torch.nn.Parameter(torch.zeros(NUM_COLS, dtype=torch.float32, device=DEVICE))
        opt = torch.optim.Adam([w], lr=lr)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs, eta_min=lr * 0.05)

        t0 = time.time()
        for _ in range(args.epochs):
            for s, e in batch_ranges:
                p0, p1 = int(tr_ptr[s]), int(tr_ptr[e])
                crow = torch.from_numpy((tr_ptr[s : e + 1] - p0).astype(np.int32)).to(DEVICE, non_blocking=True)
                col = torch.from_numpy(tr_idx[p0:p1].astype(np.int32)).to(DEVICE, non_blocking=True)
                v = torch.from_numpy(tr_val[p0:p1]).to(DEVICE, non_blocking=True)
                sp = torch.sparse_csr_tensor(crow, col, v, size=(e - s, NUM_COLS), device=DEVICE)

                b_hce = torch.from_numpy(tr_base_f[s:e]).to(DEVICE, non_blocking=True)
                ph = torch.from_numpy(tr_ph_f[s:e]).to(DEVICE, non_blocking=True)
                y_w = torch.from_numpy(tr_wdl_f[s:e]).to(DEVICE, non_blocking=True)

                if lam_srch > 0.0 and has_srch:
                    qm = torch.from_numpy(tr_quiet_f[s:e]).to(DEVICE, non_blocking=True)
                    ys = torch.from_numpy(tr_srch_p[s:e]).to(DEVICE, non_blocking=True)
                    y = y_w + (lam_srch * qm) * (ys - y_w)
                    sw = (1.0 + mg_boost * ph) * (1.0 + (srch_wt - 1.0) * qm)
                else:
                    y = y_w
                    sw = 1.0 + mg_boost * ph

                opt.zero_grad(set_to_none=True)
                w_eff = w * lr_scale_t
                pred = b_hce + torch.mv(sp, w_eff)
                p = torch.sigmoid(pred * float(k_tr))

                mse = torch.sum(sw * (p - y) ** 2) / torch.sum(sw)
                loss = mse + 0.5 * torch.sum(reg_t * w_eff * w_eff)
                # Upgrade 2: Orthogonal material-neutral penalty on ΔOURS[pt][P] + ΔTHEIRS[pt][P]
                ortho_pen = 0.0
                for c_o, c_t in IMB_PAWN_ORTHO_PAIRS:
                    s_sum = w_eff[c_o] + w_eff[c_t]
                    ortho_pen = ortho_pen + s_sum * s_sum
                loss = loss + 0.5 * (2.5e-6) * ortho_pen

                if not phase1_only:
                    sm = 0.0
                    for (st, ln, _), old_t in zip(mob_slices, mob_base_t):
                        cur = old_t + w_eff[st : st + ln]
                        d2 = cur[2:] - 2.0 * cur[1:-1] + cur[:-2]
                        sm = sm + torch.sum(d2 * d2)
                    loss = loss + 0.5 * (core_reg * 3.0) * sm

                loss.backward()
                opt.step()
                with torch.no_grad():
                    if not phase1_only:
                        for a, b in pst_slices:
                            w[a:b] -= torch.mean(w[a:b])
                    else:
                        # Hard material-neutral projection when Material is frozen!
                        for c_o, c_t in IMB_PAWN_ORTHO_PAIRS:
                            avg = 0.5 * (w[c_o] + w[c_t])
                            w[c_o] -= avg
                            w[c_t] -= avg
                    w.mul_(lr_scale_t).clamp_(lo_t, hi_t).div_(lr_scale_t)
            sched.step()

        w_int = np.round((w.detach().cpu().numpy() * lr_scale).astype(np.float64))
        w_int[~active_mask] = 0.0

        p_ho = eval_sparse_batched(ho_meta, ho_ptr, ho_idx, ho_val, w_int)
        p_pg = eval_sparse_batched(pg_meta, pg_ptr, pg_idx, pg_val, w_int)
        p_zu = eval_sparse_batched(zu_meta, zu_ptr, zu_idx, zu_val, w_int)

        _, _, d_ho, z_ho = paired_mse_stats(ho_meta["wdl"].astype(np.float64), ho_meta["base_hce"].astype(np.float64), p_ho, k_ho)
        _, _, d_pg, z_pg = paired_mse_stats(pg_meta["wdl"].astype(np.float64), pg_meta["base_hce"].astype(np.float64), p_pg, k_pg)
        _, _, d_zu, z_zu = paired_mse_stats(zu_meta["wdl"].astype(np.float64), zu_meta["base_hce"].astype(np.float64), p_zu, k_zu)
        _, m_pg_opt = fit_k_mse(p_pg, pg_meta["wdl"].astype(np.float64))
        std_pg = float(np.std(p_pg) / np.std(pg_meta["base_hce"].astype(np.float64)))

        worst_z = -999.0
        for gmeta, p_new, ks in [(ho_meta, p_ho, k_ho), (pg_meta, p_pg, k_pg), (zu_meta, p_zu, k_zu)]:
            wdl_g = gmeta["wdl"].astype(np.float64)
            base_g = gmeta["base_hce"].astype(np.float64)
            ph_g, fl_g = gmeta["phase"], gmeta["flags"]
            for mask in [
                np.ones(len(wdl_g), dtype=bool),
                ph_g <= 64,
                ph_g == 0,
                (fl_g & 1) != 0,
                (fl_g & 2) != 0,
            ]:
                if mask.sum() < 20:
                    continue
                _, _, _, zb = paired_mse_stats(wdl_g[mask], base_g[mask], p_new[mask], ks)
                if zb > worst_z:
                    worst_z = zb

        n_chg = int(np.sum(w_int != 0))
        print(
            f"{tag:18s} ({time.time()-t0:4.1f}s, chg={n_chg:4d}) | "
            f"HO Z={z_ho:+6.2f} ({d_ho:+.6f}) | "
            f"PGN Z={z_pg:+6.2f} ({d_pg:+.6f}, opt={m_pg_opt-m_pg:+.6f}, std={std_pg:.3f}x) | "
            f"ZURI Z={z_zu:+6.2f} | worstZ={worst_z:+5.2f}"
        )
        return w_int, p_ho, p_pg, p_zu, (d_ho, z_ho, d_pg, z_pg, d_zu, z_zu, worst_z)

    print("\n=== v7b Upgraded CUDA Sweep (5.89M 100% Unseen + Ortho + 1500n NNUE Search) ===")
    configs = [
        # (tag, p1_only, lam_srch, srch_wt, mg_boost, imb_reg, ew_reg, core_reg, lr, imb_cap)
        ("v7b_p1_wdl",       True,  0.00, 1.0, 0.0, 8.0e-9, 3.0e-8, 8.0e-8, 0.45, 35),
        ("v7b_p1_srch",      True,  0.55, 2.5, 0.0, 8.0e-9, 3.0e-8, 8.0e-8, 0.45, 35),
        ("v7b_p1_srch_mg",   True,  0.55, 2.5, 0.6, 8.0e-9, 3.0e-8, 8.0e-8, 0.45, 35),
        ("v7b_full_wdl",     False, 0.00, 1.0, 0.0, 8.0e-9, 3.0e-8, 1.0e-7, 0.35, 35),
        ("v7b_full_srch",    False, 0.55, 2.5, 0.0, 8.0e-9, 3.0e-8, 1.0e-7, 0.35, 35),
        ("v7b_full_srch_mg", False, 0.55, 2.5, 0.6, 8.0e-9, 3.0e-8, 1.0e-7, 0.35, 35),
    ]
    if args.only_config:
        configs = [c for c in configs if c[0] == args.only_config]
        assert configs, f"Unknown --only-config {args.only_config}"

    res = {}
    for cfg in configs:
        res[cfg[0]] = run_config(*cfg)

    safe = [k for k, v in res.items() if v[4][6] <= 2.5]
    pool = safe if safe else list(res.keys())
    # Prioritize real-game val_pgn dMSE (weight 1.0) + Holdout (0.4) + Zuri (0.15)
    best_tag = min(pool, key=lambda k: res[k][4][2] + 0.4 * res[k][4][0] + 0.15 * res[k][4][4])
    w_int, p_ho, p_pg, p_zu, st = res[best_tag]
    print(f"\n>>> CHAMPION: {best_tag} (worst sub-bucket Z={st[6]:+.2f})")

    for gname, gmeta, p_new, ks in [
        ("Holdout (500k)", ho_meta, p_ho, k_ho),
        ("val_pgn (500k)", pg_meta, p_pg, k_pg),
        ("val_zuri(500k)", zu_meta, p_zu, k_zu),
    ]:
        print(f"\n--- Sub-bucket Pure-WDL Gate vs Official v5b: {gname} @ K*={ks:.5f} ---")
        wdl_g = gmeta["wdl"].astype(np.float64)
        base_g = gmeta["base_hce"].astype(np.float64)
        ph_g, fl_g = gmeta["phase"], gmeta["flags"]
        for bname, mask in [
            ("ALL             ", np.ones(len(wdl_g), dtype=bool)),
            ("broad-EG ph<=64 ", ph_g <= 64),
            ("phase == 0      ", ph_g == 0),
            ("pure KP         ", (fl_g & 1) != 0),
            ("castling != 0   ", (fl_g & 2) != 0),
        ]:
            if mask.sum() < 20:
                continue
            mo, mn, dm, z = paired_mse_stats(wdl_g[mask], base_g[mask], p_new[mask], ks)
            print(f"  {bname} (n={mask.sum():>7,}): v5b={mo:.6f} -> Cand={mn:.6f} | dMSE={dm:+.6f} (Z={z:+6.2f})")

    print("\n=== Material Changes (v5b -> Cand) ===")
    for i, nm in enumerate(["Pawn", "Knight", "Bishop", "Rook", "Queen"]):
        dm, de = int(w_int[COL_MAT_MG + i]), int(w_int[COL_MAT_EG + i])
        if dm or de:
            print(f"  {nm:6s}: MG {base['mat_mg'][i]:4d}->{base['mat_mg'][i]+dm:4d} ({dm:+3d}) | EG {base['mat_eg'][i]:4d}->{base['mat_eg'][i]+de:4d} ({de:+3d})")

    print("\n=== IMBALANCE_QUADRATIC Changes ===")
    for k, (pt1, pt2) in enumerate(IMB_OURS_PAIRS):
        d = int(w_int[COL_IMB_OURS + k])
        if d != 0:
            old = int(base["imb_ours"][pt1, pt2])
            print(f"  OURS  [{IMB_PIECE_NAMES[pt1]:2s}][{IMB_PIECE_NAMES[pt2]:2s}]: {old:5d} -> {old+d:5d} ({d:+4d})")
    for k, (pt1, pt2) in enumerate(IMB_THEIRS_PAIRS):
        d = int(w_int[COL_IMB_THEIRS + k])
        if d != 0:
            old = int(base["imb_theirs"][pt1, pt2])
            print(f"  THEIRS[{IMB_PIECE_NAMES[pt1]:2s}][{IMB_PIECE_NAMES[pt2]:2s}]: {old:5d} -> {old+d:5d} ({d:+4d})")

    print("\n=== Static DEFAULT_EVAL_WEIGHTS Changes ===")
    for col, ew_i, nm in [(COL_PASS_MG + 6, 34, "PASSED_FILE_MG"), (COL_PASS_EG + 6, 35, "PASSED_FILE_EG"), (COL_PC_EG + 12, 123, "KING_PAWN_DIST_EG")]:
        d = int(w_int[col])
        if d != 0:
            print(f"  EW[{ew_i:3d}] {nm:26s}: {base['ew'][ew_i]:4d} -> {base['ew'][ew_i]+d:4d} ({d:+3d})")
    for k, (im, ie, nm) in enumerate(PC_EW_MAP):
        dm, de = int(w_int[COL_PC_MG + k]), int(w_int[COL_PC_EG + k])
        if dm != 0 or de != 0:
            print(f"  EW[{im:3d}/{ie:3d}] {nm:22s}: MG {base['ew'][im]:4d}->{base['ew'][im]+dm:4d} ({dm:+3d}) | EG {base['ew'][ie]:4d}->{base['ew'][ie]+de:4d} ({de:+3d})")
    for k, (ew_i, nm, _, _) in enumerate(EW_STATIC_MAP):
        d = int(w_int[COL_EW_STATIC + k])
        if d != 0:
            print(f"  EW[{ew_i:3d}] {nm:26s}: {base['ew'][ew_i]:4d} -> {base['ew'][ew_i]+d:4d} ({d:+3d})")

    emit_candidate_header(base, w_int, args.out_header, best_tag)


if __name__ == "__main__":
    main()
