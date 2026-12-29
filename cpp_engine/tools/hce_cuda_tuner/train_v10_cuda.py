#!/usr/bin/env python3
"""Final Large-Sample Unified Offline CUDA Trainer (v10) on 10.1M Zero-Leakage Positions.

Jointly co-adapts ALL offline-safe static/linear HCE parameters on top of official v5b:
  - Core v5b static tables (1,085 cols: Material, full 736 asymmetric PST, Mobility w/ smoothing,
    Pawn, Outpost, Passed, static Pieces/Coord EW, Shelter/Storm, Extra A1-A5, Initiative/Flank)
  - Clean THREAT_* linear weights (34 cols: DEFAULT_EVAL_WEIGHTS[64..97], ablated ON/OFF)
  - Verified v8b Structural features (1,552 cols: Tier-1 Mini-HalfKP zero-mean + 8 pruned Tier-2)

Strictly freezes search-coupled / regression-prone blocks for the upcoming Match-SPSA phase:
  KING_DANGER_* (25), IMBALANCE_QUADRATIC (36), PASSED_PATH_* (8), SPACE_* (3), TEMPO_BONUS (1).

Uses low-RAM np.memmap streaming CSR (4 bytes/nnz: uint16 idx + int16 qval/256) so 10.1M rows
train on GPU in <1 GB RAM and <400 MB VRAM.
"""
from __future__ import annotations

import argparse
import math
import pathlib
import time

import numpy as np
import torch

from train_phase1_cuda import (
    PC_EW_MAP,
    fit_k_mse,
    paired_mse_stats,
    parse_baseline_header,
)

V10_META_DTYPE = np.dtype([
    ("wdl", "<f4"),
    ("base_hce", "<i4"),
    ("phase", "<i2"),
    ("sf", "<i1"),
    ("flags", "<u1"),
    ("nnz", "<u2"),
    ("pad0", "<u2"),
], align=False)
assert V10_META_DTYPE.itemsize == 16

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
COL_EW_STATIC = 1079   # 6: PAWNLESS_FLANK_{MG,EG}, INIT_{OFF_MG,OFF_EG,PASS_EG,PAWN_EG}
COL_THR_MG = 1085      # 17
COL_THR_EG = 1102      # 17
COL_OWN_P_MG = 1119    # 96
COL_OWN_P_EG = 1215    # 96
COL_ENE_P_MG = 1311    # 96
COL_ENE_P_EG = 1407    # 96
COL_OWN_NP_MG = 1503   # 256
COL_OWN_NP_EG = 1759   # 256
COL_ENE_NP_MG = 2015   # 256
COL_ENE_NP_EG = 2271   # 256
COL_KREL_MG = 2527     # 64
COL_KREL_EG = 2591     # 64
COL_V8T2_MG = 2655     # 8
COL_V8T2_EG = 2663     # 8
V10_NUM_COLS = 2671

EW_STATIC_V10 = [
    (16, "PAWNLESS_FLANK_MG", -60, 10),
    (17, "PAWNLESS_FLANK_EG", -90, 0),
    (124, "INITIATIVE_OFFSET_MG", -120, -20),
    (125, "INITIATIVE_OFFSET_EG", -90, 0),
    (126, "INITIATIVE_PASSED_WEIGHT_EG", 0, 25),
    (127, "INITIATIVE_PAWN_WEIGHT_EG", 0, 20),
]

V8T2_IDS = [12, 20, 23, 26, 30, 37, 39, 44]
V8T2_NAMES = [
    "PASS_FREE_SAFE_R6", "PASS_BLOCKED_R6", "UNCONTESTED_OUTPOST_N", "CENTRAL_OUTPOST_B",
    "ROOK_ON_WEAK_PAWN", "EARLY_QUEEN_OUT", "DOUBLED_ISOLATED", "BISHOP_PAIR_VS_NO_B",
]

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def open_v10_memmap(feat_dir: pathlib.Path, prefix: str) -> dict:
    t0 = time.time()
    meta = np.fromfile(feat_dir / f"{prefix}_meta.bin", dtype=V10_META_DTYPE)
    nnz = meta["nnz"].astype(np.int64)
    crow = np.zeros(len(meta) + 1, dtype=np.int64)
    np.cumsum(nnz, out=crow[1:])
    idx = np.memmap(feat_dir / f"{prefix}_idx.bin", dtype=np.uint16, mode="r")
    valq = np.memmap(feat_dir / f"{prefix}_valq.bin", dtype=np.int16, mode="r")
    assert crow[-1] == len(idx) == len(valq), f"CSR mismatch in {prefix}: {crow[-1]} vs {len(idx)}"
    print(f"Mapped {prefix:16s}: N={len(meta):9,d}, nnz={len(idx):12,d} ({len(idx)/len(meta):.1f}/row) in {time.time()-t0:.2f}s", flush=True)
    return {
        "meta": meta,
        "crow": crow,
        "idx": idx,
        "valq": valq,
        "wdl": meta["wdl"].astype(np.float32),
        "base": meta["base_hce"].astype(np.float32),
        "phase": meta["phase"],
        "flags": meta["flags"],
    }


def eval_v10_batched(ds: dict, w_np: np.ndarray, chunk: int = 250_000) -> np.ndarray:
    n = len(ds["wdl"])
    w_t = torch.from_numpy(w_np.astype(np.float32)).to(DEVICE)
    out = np.empty(n, dtype=np.float64)
    crow, idx, valq = ds["crow"], ds["idx"], ds["valq"]
    with torch.no_grad():
        for s in range(0, n, chunk):
            e = min(n, s + chunk)
            p0, p1 = int(crow[s]), int(crow[e])
            cr = torch.from_numpy((crow[s : e + 1] - p0).astype(np.int32)).to(DEVICE)
            ci = torch.from_numpy(np.array(idx[p0:p1], dtype=np.int32)).to(DEVICE)
            cv = torch.from_numpy(np.array(valq[p0:p1], dtype=np.float32) * (1.0 / 256.0)).to(DEVICE)
            sp = torch.sparse_csr_tensor(cr, ci, cv, size=(e - s, V10_NUM_COLS), device=DEVICE)
            delta = torch.mv(sp, w_t).cpu().numpy().astype(np.float64)
            out[s:e] = ds["base"][s:e].astype(np.float64) + delta
    return out


def compute_col_freq(ds: dict, sample_step: int = 10) -> np.ndarray:
    """Fast approximate column frequency over every `sample_step`-th block (low RAM)."""
    freq = np.zeros(V10_NUM_COLS, dtype=np.float64)
    n = len(ds["wdl"])
    crow, idx = ds["crow"], ds["idx"]
    blk = 200_000
    for b_i, s in enumerate(range(0, n, blk)):
        if b_i % sample_step != 0:
            continue
        e = min(n, s + blk)
        p0, p1 = int(crow[s]), int(crow[e])
        freq += np.bincount(np.array(idx[p0:p1], dtype=np.int32), minlength=V10_NUM_COLS) * sample_step
    return freq.astype(np.float32)


def make_bounds_v10(base: dict, use_core: bool, use_thr: bool, use_v8: bool) -> tuple[np.ndarray, np.ndarray]:
    lo = np.zeros(V10_NUM_COLS, dtype=np.float32)
    hi = np.zeros(V10_NUM_COLS, dtype=np.float32)

    if use_core:
        # Core v5b residual polish bounds (generous on PST/Mob/Pawn/Shelter, tight on Material)
        lo[:COL_EW_STATIC] = -25.0
        hi[:COL_EW_STATIC] = 25.0
        # Lock Pawn MG = 100, keep Material tight to avoid trade-boundary drift!
        lo[0] = hi[0] = 0.0
        lo[1:5], hi[1:5] = -12.0, 12.0
        lo[5], hi[5] = -8.0, 8.0
        lo[6:10], hi[6:10] = -15.0, 15.0
        # Lock Mobility 0-bins at v5b anchor
        for c in [746, 755, 769, 784, 812, 821, 835, 850]:
            lo[c] = hi[c] = 0.0
        # Extra A1-A5: keep zeroed features at 0, allow +/-12 on active ones (lock TRAPPED_BISHOP=22)
        lo[COL_EXTRA_MG:COL_EW_STATIC] = 0.0
        hi[COL_EXTRA_MG:COL_EW_STATIC] = 0.0
        for i in range(30):
            if base["extra_mg"][i] != 0 and i != 22:
                lo[COL_EXTRA_MG + i], hi[COL_EXTRA_MG + i] = -12.0, 12.0
            if base["extra_eg"][i] != 0 and i != 22:
                lo[COL_EXTRA_EG + i], hi[COL_EXTRA_EG + i] = -15.0, 15.0
        # Static Pieces/Coord EW bounds
        for col, ew_i, mn, mx in [(COL_PASS_MG + 6, 34, 0, 25), (COL_PASS_EG + 6, 35, 0, 25)]:
            cur = base["ew"][ew_i]
            lo[col], hi[col] = max(mn - cur, -8), min(mx - cur, 8)
        pc_bounds = [(0, 20), (0, 25), (0, 30), (0, 30), (0, 50), (0, 80),
                     (0, 35), (0, 50), (0, 60), (0, 40), (0, 60), (0, 40)]
        for k, (im, ie, _) in enumerate(PC_EW_MAP):
            mn, mx = pc_bounds[k]
            lo[COL_PC_MG + k], hi[COL_PC_MG + k] = max(mn - base["ew"][im], -12), min(mx - base["ew"][im], 12)
            lo[COL_PC_EG + k], hi[COL_PC_EG + k] = max(mn - base["ew"][ie], -12), min(mx - base["ew"][ie], 12)
        c123 = base["ew"][123]
        lo[COL_PC_EG + 12], hi[COL_PC_EG + 12] = max(-25 - c123, -8), min(0 - c123, 8)
        for k, (ew_i, _, mn, mx) in enumerate(EW_STATIC_V10):
            cur = base["ew"][ew_i]
            lo[COL_EW_STATIC + k] = max(mn - cur, -12)
            hi[COL_EW_STATIC + k] = min(mx - cur, 12)

    if use_thr:
        for k in range(17):
            cm = base["ew"][64 + 2 * k]
            ce = base["ew"][65 + 2 * k]
            # Keep non-negative and gentle (+/-10 cp max, HANG_MG floor 24)
            floor_m = 24 if (64 + 2 * k == 92) else 0
            lo[COL_THR_MG + k] = max(floor_m - cm, -10)
            hi[COL_THR_MG + k] = 10.0
            lo[COL_THR_EG + k] = max(0 - ce, -10)
            hi[COL_THR_EG + k] = 10.0

    if use_v8:
        lo[COL_OWN_P_MG:COL_V8T2_MG] = -30.0
        hi[COL_OWN_P_MG:COL_V8T2_MG] = 30.0
        lo[COL_V8T2_MG:V10_NUM_COLS] = -35.0
        hi[COL_V8T2_MG:V10_NUM_COLS] = 35.0
        # EARLY_QUEEN_OUT (idx 5) is MG-only!
        lo[COL_V8T2_EG + 5] = hi[COL_V8T2_EG + 5] = 0.0

    return lo, hi


def zero_mean_slices(use_core: bool, use_v8: bool) -> list[tuple[int, int]]:
    out = []
    if use_core:
        out += [(COL_PST_P_MG, COL_PST_P_MG + 48), (COL_PST_P_EG, COL_PST_P_EG + 48)]
        for pt in range(5):
            out.append((COL_PST_NP_MG + pt * 64, COL_PST_NP_MG + (pt + 1) * 64))
            out.append((COL_PST_NP_EG + pt * 64, COL_PST_NP_EG + (pt + 1) * 64))
    if use_v8:
        for b in (COL_OWN_P_MG, COL_OWN_P_EG, COL_ENE_P_MG, COL_ENE_P_EG):
            out += [(b, b + 48), (b + 48, b + 96)]
        for b in (COL_OWN_NP_MG, COL_OWN_NP_EG, COL_ENE_NP_MG, COL_ENE_NP_EG):
            for pt in range(4):
                out.append((b + pt * 64, b + (pt + 1) * 64))
        out += [(COL_KREL_MG, COL_KREL_MG + 64), (COL_KREL_EG, COL_KREL_EG + 64)]
    return out


def emit_v10_header(base: dict, w_int: np.ndarray, out_path: pathlib.Path, tag: str, use_v8: bool) -> None:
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
    for k, (ew_i, _, _, _) in enumerate(EW_STATIC_V10):
        new_ew[ew_i] += int(w_int[COL_EW_STATIC + k])
    for k in range(17):
        new_ew[64 + 2 * k] += int(w_int[COL_THR_MG + k])
        new_ew[65 + 2 * k] += int(w_int[COL_THR_EG + k])

    def fmt_1d(vals, per=8, w=4):
        return "\n".join(
            "    " + ", ".join(f"{int(v):{w}d}" for v in vals[i : i + per]) + ","
            for i in range(0, len(vals), per)
        )

    def fmt_pairs(arr):
        return "\n".join(f"    {{{int(r[0]):4d}, {int(r[1]):4d}}}," for r in arr)

    def fmt_grid(arr):
        return "\n".join("    {" + ", ".join(f"{int(x):4d}" for x in row) + "}," for row in arr)

    lines = [
        f"// Classical HCE Candidate v10 ({tag}) -DUSE_HCE_CANDIDATE.",
        "// Final Large-Sample Offline CUDA Joint Optimization (10.1M zero-leakage positions:",
        "// 9.0M dataset_epd_wdl_20m train + 1.09M disjoint real-game val_pgn). Freezes KING_DANGER,",
        "// IMBALANCE_QUADRATIC, PASSED_PATH, SPACE, and TEMPO for the upcoming Match-SPSA phase.",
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
        fmt_grid(base["imb_ours"]),
        "};",
        "inline constexpr int32_t IMBALANCE_QUADRATIC_THEIRS[6][6] = {",
        fmt_grid(base["imb_theirs"]),
        "};",
        "inline constexpr int32_t DEFAULT_EVAL_WEIGHTS[128] = {",
        fmt_1d(new_ew, 8, 5),
        "};",
        'static_assert(DEFAULT_EVAL_WEIGHTS[36] == MG_MATERIAL_VALUES[1] && DEFAULT_EVAL_WEIGHTS[37] == EG_MATERIAL_VALUES[1] &&',
        '              DEFAULT_EVAL_WEIGHTS[38] == MG_MATERIAL_VALUES[2] && DEFAULT_EVAL_WEIGHTS[39] == EG_MATERIAL_VALUES[2] &&',
        '              DEFAULT_EVAL_WEIGHTS[40] == MG_MATERIAL_VALUES[3] && DEFAULT_EVAL_WEIGHTS[41] == EG_MATERIAL_VALUES[3] &&',
        '              DEFAULT_EVAL_WEIGHTS[42] == MG_MATERIAL_VALUES[4] && DEFAULT_EVAL_WEIGHTS[43] == EG_MATERIAL_VALUES[4],',
        '              "Material table / DEFAULT_EVAL_WEIGHTS mismatch");',
        'static_assert(MG_MATERIAL_VALUES[0] == SEE_PIECE_VALUES[0] && MG_MATERIAL_VALUES[1] == SEE_PIECE_VALUES[1] &&',
        '              MG_MATERIAL_VALUES[2] == SEE_PIECE_VALUES[2] && MG_MATERIAL_VALUES[3] == SEE_PIECE_VALUES[3] &&',
        '              MG_MATERIAL_VALUES[4] == SEE_PIECE_VALUES[4], "MG_MATERIAL_VALUES / SEE_PIECE_VALUES mismatch");',
        'static_assert(DEFAULT_EVAL_WEIGHTS[46] == PASSED_PAWN_BONUS[3][0] && DEFAULT_EVAL_WEIGHTS[47] == PASSED_PAWN_BONUS[3][1] &&',
        '              DEFAULT_EVAL_WEIGHTS[48] == PASSED_PAWN_BONUS[4][0] && DEFAULT_EVAL_WEIGHTS[49] == PASSED_PAWN_BONUS[4][1] &&',
        '              DEFAULT_EVAL_WEIGHTS[50] == PASSED_PAWN_BONUS[5][0] && DEFAULT_EVAL_WEIGHTS[51] == PASSED_PAWN_BONUS[5][1] &&',
        '              DEFAULT_EVAL_WEIGHTS[52] == PASSED_PAWN_BONUS[6][0] && DEFAULT_EVAL_WEIGHTS[53] == PASSED_PAWN_BONUS[6][1],',
        '              "Passed pawn table / DEFAULT_EVAL_WEIGHTS mismatch");',
    ]
    for k, v in base["scalars"].items():
        if k == "CONNECTED_SUPPORT_WEIGHT":
            v = new_conn_sup_mg
        elif k == "CONNECTED_SUPPORT_WEIGHT_EG":
            v = new_conn_sup_eg
        lines.append(f"inline constexpr int32_t {k} = {int(v)};")

    if use_v8:
        lines += [
            "",
            f"// === HCE v8 Structural Architecture ({tag}) ===",
            "#define HAS_HCE_V8_STRUCTURAL 1",
            "",
            "namespace hce_v8_detail {",
            "inline constexpr uint64_t pack_v8(int32_t mg, int32_t eg) {",
            "    return (uint64_t(uint32_t(eg)) << 32) + uint64_t(int64_t(mg));",
            "}",
        ]

        def emit_swar_2d(name: str, mg_off: int, eg_off: int, d0: int, d1: int):
            lines.append(f"struct {name}_T {{ uint64_t v[{d0}][{d1}]; }};")
            for suf, off in [("MG", mg_off), ("EG", eg_off)]:
                lines.append(f"inline constexpr int32_t {name}_{suf}[{d0}][{d1}] = {{")
                for i in range(d0):
                    s = off + i * d1
                    lines.append("    {")
                    for j in range(0, d1, 8):
                        chunk = ", ".join(f"{int(w_int[s + j + k]):4d}" for k in range(min(8, d1 - j)))
                        lines.append(f"        {chunk},")
                    lines.append("    },")
                lines.append("};")
            lines.extend([
                f"constexpr {name}_T make_{name}() {{",
                f"    {name}_T t{{}};",
                f"    for (int i = 0; i < {d0}; ++i)",
                f"        for (int j = 0; j < {d1}; ++j)",
                f"            t.v[i][j] = pack_v8({name}_MG[i][j], {name}_EG[i][j]);",
                "    return t;",
                "}",
                f"inline constexpr {name}_T {name}_TBL = make_{name}();",
            ])

        emit_swar_2d("OWN_P", COL_OWN_P_MG, COL_OWN_P_EG, 2, 48)
        emit_swar_2d("ENE_P", COL_ENE_P_MG, COL_ENE_P_EG, 2, 48)
        emit_swar_2d("OWN_NP", COL_OWN_NP_MG, COL_OWN_NP_EG, 4, 64)
        emit_swar_2d("ENE_NP", COL_ENE_NP_MG, COL_ENE_NP_EG, 4, 64)
        lines += [
            "struct KREL_T { uint64_t v[64]; };",
            "inline constexpr int32_t KREL_MG[64] = {",
            fmt_1d(w_int[COL_KREL_MG : COL_KREL_MG + 64], 8, 4),
            "};",
            "inline constexpr int32_t KREL_EG[64] = {",
            fmt_1d(w_int[COL_KREL_EG : COL_KREL_EG + 64], 8, 4),
            "};",
            "constexpr KREL_T make_KREL() {",
            "    KREL_T t{};",
            "    for (int j = 0; j < 64; ++j) t.v[j] = pack_v8(KREL_MG[j], KREL_EG[j]);",
            "    return t;",
            "}",
            "inline constexpr KREL_T KREL_TBL = make_KREL();",
            "}  // namespace hce_v8_detail",
            "",
            "inline constexpr const uint64_t (&V8_OWN_KPST_P_SWAR)[2][48] = hce_v8_detail::OWN_P_TBL.v;",
            "inline constexpr const uint64_t (&V8_ENE_KPST_P_SWAR)[2][48] = hce_v8_detail::ENE_P_TBL.v;",
            "inline constexpr const uint64_t (&V8_OWN_KPST_NP_SWAR)[4][64] = hce_v8_detail::OWN_NP_TBL.v;",
            "inline constexpr const uint64_t (&V8_ENE_KPST_NP_SWAR)[4][64] = hce_v8_detail::ENE_NP_TBL.v;",
            "inline constexpr const uint64_t (&V8_KING_REL_K_SWAR)[64] = hce_v8_detail::KREL_TBL.v;",
        ]
        v8_mg = [0] * 45
        v8_eg = [0] * 45
        for k, fid in enumerate(V8T2_IDS):
            v8_mg[fid] = int(w_int[COL_V8T2_MG + k])
            v8_eg[fid] = int(w_int[COL_V8T2_EG + k])
        lines += [
            "inline constexpr int32_t V8_STRUCT_MG[45] = {",
            fmt_1d(v8_mg, 9, 4),
            "};",
            "inline constexpr int32_t V8_STRUCT_EG[45] = {",
            fmt_1d(v8_eg, 9, 4),
            "};",
        ]

    txt = "\n".join(lines) + "\n"
    out_path.write_bytes(txt.replace("\r\n", "\n").encode("utf-8"))
    print(f"\nWrote v10 candidate header -> {out_path} ({len(txt):,} bytes)", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--feat-dir", type=pathlib.Path, required=True)
    ap.add_argument("--base-header", type=pathlib.Path, default=pathlib.Path("cpp_engine/src/hce_params_redesign.h"))
    ap.add_argument("--out-header", type=pathlib.Path, default=pathlib.Path("cpp_engine/src/hce_params_candidate.h"))
    ap.add_argument("--epochs", type=int, default=14)
    args = ap.parse_args()

    print(f"Device: {DEVICE}", flush=True)
    base = parse_baseline_header(args.base_header)

    epd = open_v10_memmap(args.feat_dir, "v10_train_epd9m")
    pgn_tr = open_v10_memmap(args.feat_dir, "v10_train_pgn1m")
    ho = open_v10_memmap(args.feat_dir, "v10_holdout")
    pgn = open_v10_memmap(args.feat_dir, "v10_val_pgn")
    zuri = open_v10_memmap(args.feat_dir, "v10_val_zuri")

    k_epd, _ = fit_k_mse(epd["base"][::20].astype(np.float64), epd["wdl"][::20].astype(np.float64))
    k_pgtr, _ = fit_k_mse(pgn_tr["base"][::4].astype(np.float64), pgn_tr["wdl"][::4].astype(np.float64))
    k_ho, m_ho = fit_k_mse(ho["base"].astype(np.float64), ho["wdl"].astype(np.float64))
    k_pg, m_pg = fit_k_mse(pgn["base"].astype(np.float64), pgn["wdl"].astype(np.float64))
    k_zu, m_zu = fit_k_mse(zuri["base"].astype(np.float64), zuri["wdl"].astype(np.float64))

    print(f"\nOfficial v5b Pure-WDL Baselines:")
    print(f"  Train   : EPD9M K*={k_epd:.5f} (N={len(epd['wdl']):,}) | PGN1M K*={k_pgtr:.5f} (N={len(pgn_tr['wdl']):,})")
    print(f"  Holdout : K*={k_ho:.5f}, MSE={m_ho:.6f}")
    print(f"  val_pgn : K*={k_pg:.5f}, MSE={m_pg:.6f}")
    print(f"  val_zuri: K*={k_zu:.5f}, MSE={m_zu:.6f}", flush=True)

    col_freq = compute_col_freq(epd, 10) + 2.5 * compute_col_freq(pgn_tr, 2)

    mob_slices = [
        (746, 9, base["mob_n"][:, 0]), (755, 14, base["mob_b"][:, 0]),
        (769, 15, base["mob_r"][:, 0]), (784, 28, base["mob_q"][:, 0]),
        (812, 9, base["mob_n"][:, 1]), (821, 14, base["mob_b"][:, 1]),
        (835, 15, base["mob_r"][:, 1]), (850, 28, base["mob_q"][:, 1]),
    ]
    mob_base_t = [torch.tensor(b, dtype=torch.float32, device=DEVICE) for _, _, b in mob_slices]

    def run_cfg(tag: str, use_core: bool, use_thr: bool, use_v8: bool,
                pgn_wt: float, l2_core: float, l2_thr: float, l2_v8: float, lr: float):
        t0 = time.time()
        lo_np, hi_np = make_bounds_v10(base, use_core, use_thr, use_v8)
        active = (hi_np > lo_np)
        lo_t = torch.from_numpy(lo_np).to(DEVICE)
        hi_t = torch.from_numpy(hi_np).to(DEVICE)
        act_t = torch.from_numpy(active.astype(np.float32)).to(DEVICE)

        # Frequency-adaptive L2 anchored to official v5b (prevents rare-square/rare-piece noise)
        reg = np.zeros(V10_NUM_COLS, dtype=np.float32)
        inv_sqrt = 1.0 / np.sqrt(np.maximum(col_freq, 500.0) / 200_000.0)
        reg[:COL_THR_MG] = l2_core * inv_sqrt[:COL_THR_MG]
        reg[COL_THR_MG:COL_OWN_P_MG] = l2_thr * inv_sqrt[COL_THR_MG:COL_OWN_P_MG]
        reg[COL_OWN_P_MG:] = l2_v8 * inv_sqrt[COL_OWN_P_MG:]
        reg_t = torch.from_numpy(reg).to(DEVICE)

        w = torch.zeros(V10_NUM_COLS, dtype=torch.float32, device=DEVICE, requires_grad=True)
        opt = torch.optim.Adam([w], lr=lr)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs, eta_min=lr * 0.05)
        zm_slices = zero_mean_slices(use_core, use_v8)

        # Build interleaved batch schedule across epd9m (weight 1.0) + pgn1m (weight pgn_wt)
        bs = 262_144
        n_epd_b = (len(epd["wdl"]) + bs - 1) // bs
        n_pgn_b = (len(pgn_tr["wdl"]) + bs - 1) // bs
        rng = np.random.default_rng(20261229)

        for ep in range(args.epochs):
            # Each epoch visits ALL epd9m batches + 3 passes of pgn1m batches interleaved!
            pgn_reps = 3 if pgn_wt >= 2.0 else 1
            tasks = [("epd", bi) for bi in rng.permutation(n_epd_b)]
            for _ in range(pgn_reps):
                tasks += [("pgn", bi) for bi in rng.permutation(n_pgn_b)]
            rng.shuffle(tasks)

            for src, bi in tasks:
                ds = epd if src == "epd" else pgn_tr
                k_use = k_epd if src == "epd" else k_pgtr
                w_loss = 1.0 if src == "epd" else (pgn_wt / pgn_reps)
                s = int(bi * bs)
                e = min(len(ds["wdl"]), s + bs)
                p0, p1 = int(ds["crow"][s]), int(ds["crow"][e])
                cr = torch.from_numpy((ds["crow"][s : e + 1] - p0).astype(np.int32)).to(DEVICE)
                ci = torch.from_numpy(np.array(ds["idx"][p0:p1], dtype=np.int32)).to(DEVICE)
                cv = torch.from_numpy(np.array(ds["valq"][p0:p1], dtype=np.float32) * (1.0 / 256.0)).to(DEVICE)
                sp = torch.sparse_csr_tensor(cr, ci, cv, size=(e - s, V10_NUM_COLS), device=DEVICE)

                y_t = torch.from_numpy(ds["wdl"][s:e]).to(DEVICE)
                b_t = torch.from_numpy(ds["base"][s:e]).to(DEVICE)

                opt.zero_grad(set_to_none=True)
                w_eff = w * act_t
                pred = b_t + torch.mv(sp, w_eff)
                p = torch.sigmoid(k_use * pred)
                loss = w_loss * torch.mean((p - y_t) ** 2) + 0.5 * torch.sum(reg_t * w_eff * w_eff)

                if use_core:
                    sm = torch.tensor(0.0, device=DEVICE)
                    for (st, ln, _), old_t in zip(mob_slices, mob_base_t):
                        cur = old_t + w_eff[st : st + ln]
                        d2 = cur[2:] - 2.0 * cur[1:-1] + cur[:-2]
                        sm = sm + torch.sum(d2 * d2)
                    loss = loss + 0.5 * (l2_core * 4.0) * sm

                loss.backward()
                opt.step()
                with torch.no_grad():
                    for a, b in zm_slices:
                        w[a:b] -= torch.mean(w[a:b])
                    w.mul_(act_t).clamp_(lo_t, hi_t)
            sched.step()

        w_out = w.detach().cpu().numpy()
        for a, b in zm_slices:
            w_out[a:b] -= np.mean(w_out[a:b])
        w_int = np.rint(w_out).astype(np.int32)
        w_int[~active] = 0

        p_ho = eval_v10_batched(ho, w_int)
        p_pg = eval_v10_batched(pgn, w_int)
        p_zu = eval_v10_batched(zuri, w_int)

        _, _, d_ho, z_ho = paired_mse_stats(ho["wdl"].astype(np.float64), ho["base"].astype(np.float64), p_ho, k_ho)
        _, _, d_pg, z_pg = paired_mse_stats(pgn["wdl"].astype(np.float64), pgn["base"].astype(np.float64), p_pg, k_pg)
        _, _, d_zu, z_zu = paired_mse_stats(zuri["wdl"].astype(np.float64), zuri["base"].astype(np.float64), p_zu, k_zu)
        _, m_pg_opt = fit_k_mse(p_pg, pgn["wdl"].astype(np.float64))
        std_pg = float(np.std(p_pg) / np.std(pgn["base"].astype(np.float64)))

        worst_z = -999.0
        for gds, p_new, ks in [(ho, p_ho, k_ho), (pgn, p_pg, k_pg), (zuri, p_zu, k_zu)]:
            wg = gds["wdl"].astype(np.float64)
            bg = gds["base"].astype(np.float64)
            ph, fl = gds["phase"], gds["flags"]
            for m in [np.ones(len(wg), dtype=bool), ph <= 64, ph == 0, (fl & 1) != 0, (fl & 2) != 0]:
                if m.sum() < 20:
                    continue
                _, _, _, zb = paired_mse_stats(wg[m], bg[m], p_new[m], ks)
                if zb > worst_z:
                    worst_z = zb

        n_chg = int(np.count_nonzero(w_int))
        print(
            f"{tag:18s} ({time.time()-t0:5.1f}s, nz={n_chg:4d}) | "
            f"HO Z={z_ho:+6.2f} ({d_ho:+.6f}) | "
            f"PGN Z={z_pg:+6.2f} ({d_pg:+.6f}, opt={m_pg_opt-m_pg:+.6f}, std={std_pg:.3f}x) | "
            f"ZURI Z={z_zu:+6.2f} ({d_zu:+.6f}) | wZ={worst_z:+5.2f}",
            flush=True,
        )
        return (tag, use_v8, w_int, p_ho, p_pg, p_zu, (d_ho, z_ho, d_pg, z_pg, d_zu, z_zu, worst_z, std_pg))

    print(f"\n=== HCE v10 Final Large-Sample Unified CUDA Sweep (10.1M Zero-Leakage, {args.epochs} epochs) ===", flush=True)
    configs = [
        # (tag, use_core, use_thr, use_v8, pgn_wt, l2_core, l2_thr, l2_v8, lr)
        ("v10_core_only",    True,  False, False, 3.0, 2.5e-8, 0.0,    0.0,    1.2),
        ("v10_core_thr",     True,  True,  False, 3.0, 2.5e-8, 1.5e-8, 0.0,    1.2),
        ("v10_joint_v8",     True,  False, True,  3.0, 2.5e-8, 0.0,    2.0e-9, 1.4),
        ("v10_joint_all",    True,  True,  True,  3.0, 2.5e-8, 1.5e-8, 2.0e-9, 1.4),
        ("v10_joint_all_1x", True,  True,  True,  1.0, 2.5e-8, 1.5e-8, 2.0e-9, 1.4),
    ]

    results = [run_cfg(*c) for c in configs]
    for tag, _, w_int, *_ in results:
        np.save(args.feat_dir / f"{tag}_weights.npy", w_int)

    def rank_key(r):
        _, _, _, _, _, _, (d_ho, z_ho, d_pg, z_pg, d_zu, z_zu, wz, std_pg) = r
        pen = max(0.0, wz - 0.0) * 5.0 + max(0.0, abs(std_pg - 1.0) - 0.02) * 200.0
        return z_pg + 0.30 * z_zu + 0.25 * z_ho + pen

    champ = min(results, key=rank_key)
    tag, use_v8, w_int, p_ho, p_pg, p_zu, st = champ
    print(f"\n>>> CHAMPION: {tag} (PGN Z={st[3]:+.2f} dMSE={st[2]:+.6f}, HO Z={st[1]:+.2f}, ZURI Z={st[5]:+.2f}, wZ={st[6]:+.2f}, std={st[7]:.3f}x)")

    for gname, gds, p_new, ks in [("Holdout (490k)", ho, p_ho, k_ho), ("val_pgn (470k)", pgn, p_pg, k_pg), ("val_zuri (427k)", zuri, p_zu, k_zu)]:
        print(f"\n--- Pure-WDL Gate vs Official v5b: {gname} @ K*={ks:.5f} ---")
        wg, bg, ph, fl = gds["wdl"].astype(np.float64), gds["base"].astype(np.float64), gds["phase"], gds["flags"]
        for bn, m in [("ALL", np.ones(len(wg), dtype=bool)), ("MG ph>=64", ph >= 64), ("broad-EG", ph <= 64), ("phase==0", ph == 0), ("pure KP", (fl & 1) != 0), ("castling", (fl & 2) != 0)]:
            if m.sum() < 20: continue
            mo, mn, dm, z = paired_mse_stats(wg[m], bg[m], p_new[m], ks)
            print(f"  {bn:10s} (n={m.sum():7,d}): v5b={mo:.6f} -> v10={mn:.6f} | dMSE={dm:+.6f} (Z={z:+6.2f})")

    print("\n=== Material Changes (v5b -> v10) ===")
    for i, nm in enumerate(["Pawn", "Knight", "Bishop", "Rook", "Queen"]):
        dm, de = int(w_int[COL_MAT_MG + i]), int(w_int[COL_MAT_EG + i])
        print(f"  {nm:6s}: MG {base['mat_mg'][i]:4d}->{base['mat_mg'][i]+dm:4d} ({dm:+3d}) | EG {base['mat_eg'][i]:4d}->{base['mat_eg'][i]+de:4d} ({de:+3d})")

    if use_v8:
        print("\n=== Learned Tier-2 Pruned Structural Weights ===")
        for k, nm in enumerate(V8T2_NAMES):
            print(f"  {nm:24s}: MG={int(w_int[COL_V8T2_MG+k]):+4d} | EG={int(w_int[COL_V8T2_EG+k]):+4d}")

    emit_v10_header(base, w_int, args.out_header, tag, use_v8)


if __name__ == "__main__":
    main()
