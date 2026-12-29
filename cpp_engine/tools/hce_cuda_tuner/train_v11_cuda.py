#!/usr/bin/env python3
"""HCE v11 NNUE Shallow-Search Distillation + 4-Bucket King-Relative PST CUDA Trainer.

Distills our strong net.nnue (SCReLU 10x768->512x2->8, ~depth 7 @ 2,500 nodes) together with
real game WDL outcomes across a clean lambda sweep:
    target = lambda * sigmoid(K_nnue * score_nnue_d7) + (1 - lambda) * WDL
    lambda in {0.95, 0.80, 0.65, 0.50, 0.35, 0.20}

Architecture upgrade over v10_joint_v8:
  - Core v5b static tables (1,085 cols, strictly freezing KING_DANGER, THREAT, IMBALANCE_QUADRATIC,
    PASSED_PATH, SPACE, and TEMPO for Match-SPSA!)
  - 4-Bucket King-Relative Mirrored PSTs (5,376 cols, 21.5 KB L1 SWAR, ~0% extra NPS vs v10_joint_v8):
      Bucket 0: Castled back-rank wing (rank 1-2, file g/h or a/b)
      Bucket 1: Center / uncastled back-rank (rank 1-2, file c/d/e/f)
      Bucket 2: Mid-active king (rank 3-4, targeting the 80-110p transition!)
      Bucket 3: Deep endgame king (rank 5-8)
  - 8 Pruned Lean Tier-2 Structural features (16 cols)
  - Plus a 1-bucket ablation control (v11_1b_lam80) to quantify exact gain from 4-bucket vs 1-bucket.
"""
from __future__ import annotations

import argparse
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

V11_META_DTYPE = np.dtype([
    ("wdl", "<f4"),
    ("base_hce", "<i4"),
    ("nnue_srch_w", "<i4"),
    ("nnue_stat_w", "<i4"),
    ("phase", "<i2"),
    ("sf", "<i1"),
    ("flags", "<u1"),       # bit0=is_kp, bit1=has_castling, bit2=valid_nnue, bit3=quiet_best, bit4=is_mate
    ("nnz", "<u2"),
    ("nnue_depth", "<u2"),
], align=False)
assert V11_META_DTYPE.itemsize == 24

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
COL_EW_STATIC = 1079   # 6
COL_THR_MG = 1085      # 17 (FROZEN at 0!)
COL_THR_EG = 1102      # 17 (FROZEN at 0!)
COL_OWN_P_MG = 1119    # 4 * 48 = 192
COL_OWN_P_EG = 1311    # 192
COL_ENE_P_MG = 1503    # 192
COL_ENE_P_EG = 1695    # 192
COL_OWN_NP_MG = 1887   # 4 * 4 * 64 = 1024
COL_OWN_NP_EG = 2911   # 1024
COL_ENE_NP_MG = 3935   # 1024
COL_ENE_NP_EG = 4959   # 1024
COL_KREL_MG = 5983     # 4 * 64 = 256
COL_KREL_EG = 6239     # 256
COL_V8T2_MG = 6495     # 8
COL_V8T2_EG = 6503     # 8
V11_NUM_COLS = 6511

EW_STATIC_V11 = [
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


def open_v11_memmap(feat_dir: pathlib.Path, prefix: str) -> dict:
    t0 = time.time()
    meta = np.fromfile(feat_dir / f"{prefix}_meta.bin", dtype=V11_META_DTYPE)
    nnz = meta["nnz"].astype(np.int64)
    crow = np.zeros(len(meta) + 1, dtype=np.int64)
    np.cumsum(nnz, out=crow[1:])
    idx = np.memmap(feat_dir / f"{prefix}_idx.bin", dtype=np.uint16, mode="r")
    valq = np.memmap(feat_dir / f"{prefix}_valq.bin", dtype=np.int16, mode="r")
    assert crow[-1] == len(idx) == len(valq), f"CSR mismatch in {prefix}: {crow[-1]} vs {len(idx)}"
    print(f"Mapped {prefix:18s}: N={len(meta):9,d}, nnz={len(idx):12,d} ({len(idx)/len(meta):.1f}/row) in {time.time()-t0:.2f}s", flush=True)
    return {
        "meta": meta,
        "crow": crow,
        "idx": idx,
        "valq": valq,
        "wdl": meta["wdl"].astype(np.float32),
        "base": meta["base_hce"].astype(np.float32),
        "nnue_srch": meta["nnue_srch_w"].astype(np.float32),
        "nnue_stat": meta["nnue_stat_w"].astype(np.float32),
        "phase": meta["phase"],
        "flags": meta["flags"],
        "depth": meta["nnue_depth"],
    }


def eval_v11_batched(ds: dict, w_np: np.ndarray, chunk: int = 250_000) -> np.ndarray:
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
            sp = torch.sparse_csr_tensor(cr, ci, cv, size=(e - s, V11_NUM_COLS), device=DEVICE)
            delta = torch.mv(sp, w_t).cpu().numpy().astype(np.float64)
            out[s:e] = ds["base"][s:e].astype(np.float64) + delta
    return out


def compute_col_freq(ds: dict, sample_step: int = 4) -> np.ndarray:
    freq = np.zeros(V11_NUM_COLS, dtype=np.float64)
    n = len(ds["wdl"])
    crow, idx = ds["crow"], ds["idx"]
    blk = 100_000
    for b_i, s in enumerate(range(0, n, blk)):
        if b_i % sample_step != 0:
            continue
        e = min(n, s + blk)
        p0, p1 = int(crow[s]), int(crow[e])
        freq += np.bincount(np.array(idx[p0:p1], dtype=np.int32), minlength=V11_NUM_COLS) * sample_step
    return freq.astype(np.float32)


def make_bounds_v11(base: dict) -> tuple[np.ndarray, np.ndarray]:
    lo = np.zeros(V11_NUM_COLS, dtype=np.float32)
    hi = np.zeros(V11_NUM_COLS, dtype=np.float32)

    # Core v5b static tables (THREAT_MG/EG [1085..1119) STRICTLY FROZEN AT 0!)
    lo[:COL_EW_STATIC] = -28.0
    hi[:COL_EW_STATIC] = 28.0
    lo[0] = hi[0] = 0.0  # Lock Pawn MG = 100
    lo[1:5], hi[1:5] = -14.0, 14.0
    lo[5], hi[5] = -8.0, 8.0
    lo[6:10], hi[6:10] = -16.0, 16.0
    for c in [746, 755, 769, 784, 812, 821, 835, 850]:
        lo[c] = hi[c] = 0.0
    lo[COL_EXTRA_MG:COL_EW_STATIC] = 0.0
    hi[COL_EXTRA_MG:COL_EW_STATIC] = 0.0
    for i in range(30):
        if base["extra_mg"][i] != 0 and i != 22:
            lo[COL_EXTRA_MG + i], hi[COL_EXTRA_MG + i] = -14.0, 14.0
        if base["extra_eg"][i] != 0 and i != 22:
            lo[COL_EXTRA_EG + i], hi[COL_EXTRA_EG + i] = -16.0, 16.0
    for col, ew_i, mn, mx in [(COL_PASS_MG + 6, 34, 0, 25), (COL_PASS_EG + 6, 35, 0, 25)]:
        cur = base["ew"][ew_i]
        lo[col], hi[col] = max(mn - cur, -8), min(mx - cur, 8)
    pc_bounds = [(0, 20), (0, 25), (0, 30), (0, 30), (0, 50), (0, 80),
                 (0, 35), (0, 50), (0, 60), (0, 40), (0, 60), (0, 40)]
    for k, (im, ie, _) in enumerate(PC_EW_MAP):
        mn, mx = pc_bounds[k]
        lo[COL_PC_MG + k], hi[COL_PC_MG + k] = max(mn - base["ew"][im], -14), min(mx - base["ew"][im], 14)
        lo[COL_PC_EG + k], hi[COL_PC_EG + k] = max(mn - base["ew"][ie], -14), min(mx - base["ew"][ie], 14)
    c123 = base["ew"][123]
    lo[COL_PC_EG + 12], hi[COL_PC_EG + 12] = max(-25 - c123, -8), min(0 - c123, 8)
    for k, (ew_i, _, mn, mx) in enumerate(EW_STATIC_V11):
        cur = base["ew"][ew_i]
        lo[COL_EW_STATIC + k] = max(mn - cur, -14)
        hi[COL_EW_STATIC + k] = min(mx - cur, 14)

    # 4-Bucket King-Relative Mirrored PSTs (generous +/-40 cp under high-SNR NNUE labels!)
    lo[COL_OWN_P_MG:COL_V8T2_MG] = -40.0
    hi[COL_OWN_P_MG:COL_V8T2_MG] = 40.0
    # 8 Pruned Lean Tier-2 Structural features
    lo[COL_V8T2_MG:V11_NUM_COLS] = -40.0
    hi[COL_V8T2_MG:V11_NUM_COLS] = 40.0
    lo[COL_V8T2_EG + 5] = hi[COL_V8T2_EG + 5] = 0.0  # EARLY_QUEEN_OUT is MG-only

    return lo, hi


def zero_mean_slices_v11() -> list[tuple[int, int]]:
    out = [(COL_PST_P_MG, COL_PST_P_MG + 48), (COL_PST_P_EG, COL_PST_P_EG + 48)]
    for pt in range(5):
        out.append((COL_PST_NP_MG + pt * 64, COL_PST_NP_MG + (pt + 1) * 64))
        out.append((COL_PST_NP_EG + pt * 64, COL_PST_NP_EG + (pt + 1) * 64))
    for b in (COL_OWN_P_MG, COL_OWN_P_EG, COL_ENE_P_MG, COL_ENE_P_EG):
        for kb in range(4):
            out.append((b + kb * 48, b + (kb + 1) * 48))
    for b in (COL_OWN_NP_MG, COL_OWN_NP_EG, COL_ENE_NP_MG, COL_ENE_NP_EG):
        for kb in range(4):
            for pt in range(4):
                s = b + (kb * 4 + pt) * 64
                out.append((s, s + 64))
    for b in (COL_KREL_MG, COL_KREL_EG):
        for kb in range(4):
            out.append((b + kb * 64, b + (kb + 1) * 64))
    return out


def tie_buckets_1b_inplace(w: torch.Tensor) -> None:
    """Project 4 king buckets onto 1 shared bucket (ablation control vs 4-bucket)."""
    for b, stride in [
        (COL_OWN_P_MG, 48), (COL_OWN_P_EG, 48),
        (COL_ENE_P_MG, 48), (COL_ENE_P_EG, 48),
        (COL_OWN_NP_MG, 256), (COL_OWN_NP_EG, 256),
        (COL_ENE_NP_MG, 256), (COL_ENE_NP_EG, 256),
        (COL_KREL_MG, 64), (COL_KREL_EG, 64),
    ]:
        v = w[b : b + 4 * stride].view(4, stride)
        m = v.mean(dim=0, keepdim=True)
        v.copy_(m.expand(4, stride))


def emit_v11_header(base: dict, w_int: np.ndarray, out_path: pathlib.Path, tag: str, lam: float, kb_mode: str) -> None:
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
    for k, (ew_i, _, _, _) in enumerate(EW_STATIC_V11):
        new_ew[ew_i] += int(w_int[COL_EW_STATIC + k])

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
        f"// Classical HCE Candidate v11 ({tag}) -DUSE_HCE_CANDIDATE.",
        f"// NNUE Shallow-Search Distillation (net.nnue @ 2500 nodes ~D7, lambda={lam:.2f}, {kb_mode})",
        "// on 2.61M zero-leakage positions (on-policy v10 200k-node games + real val_pgn + EPD).",
        "// Strictly freezes KING_DANGER, THREAT, IMBALANCE_QUADRATIC, PASSED_PATH, SPACE, and TEMPO.",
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

    lines += [
        "",
        f"// === HCE v11 4-Bucket King-Relative PST + Lean Structural ({tag}) ===",
        "#define HAS_HCE_V8_STRUCTURAL 1",
        "#define HAS_HCE_V11_KING_BUCKETS 1",
        "",
        "namespace hce_v11_detail {",
        "inline constexpr uint64_t pack_v11(int32_t mg, int32_t eg) {",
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
            f"            t.v[i][j] = pack_v11({name}_MG[i][j], {name}_EG[i][j]);",
            "    return t;",
            "}",
            f"inline constexpr {name}_T {name}_TBL = make_{name}();",
        ])

    def emit_swar_3d(name: str, mg_off: int, eg_off: int, d0: int, d1: int, d2: int):
        lines.append(f"struct {name}_T {{ uint64_t v[{d0}][{d1}][{d2}]; }};")
        for suf, off in [("MG", mg_off), ("EG", eg_off)]:
            lines.append(f"inline constexpr int32_t {name}_{suf}[{d0}][{d1}][{d2}] = {{")
            for i in range(d0):
                lines.append("    {")
                for j in range(d1):
                    s = off + (i * d1 + j) * d2
                    lines.append("        {")
                    for m in range(0, d2, 8):
                        chunk = ", ".join(f"{int(w_int[s + m + k]):4d}" for k in range(min(8, d2 - m)))
                        lines.append(f"            {chunk},")
                    lines.append("        },")
                lines.append("    },")
            lines.append("};")
        lines.extend([
            f"constexpr {name}_T make_{name}() {{",
            f"    {name}_T t{{}};",
            f"    for (int i = 0; i < {d0}; ++i)",
            f"        for (int j = 0; j < {d1}; ++j)",
            f"            for (int k = 0; k < {d2}; ++k)",
            f"                t.v[i][j][k] = pack_v11({name}_MG[i][j][k], {name}_EG[i][j][k]);",
            "    return t;",
            "}",
            f"inline constexpr {name}_T {name}_TBL = make_{name}();",
        ])

    emit_swar_2d("OWN_P", COL_OWN_P_MG, COL_OWN_P_EG, 4, 48)
    emit_swar_2d("ENE_P", COL_ENE_P_MG, COL_ENE_P_EG, 4, 48)
    emit_swar_3d("OWN_NP", COL_OWN_NP_MG, COL_OWN_NP_EG, 4, 4, 64)
    emit_swar_3d("ENE_NP", COL_ENE_NP_MG, COL_ENE_NP_EG, 4, 4, 64)
    emit_swar_2d("KREL", COL_KREL_MG, COL_KREL_EG, 4, 64)

    lines += [
        "}  // namespace hce_v11_detail",
        "",
        "inline constexpr const uint64_t (&V11_OWN_KPST_P_SWAR)[4][48] = hce_v11_detail::OWN_P_TBL.v;",
        "inline constexpr const uint64_t (&V11_ENE_KPST_P_SWAR)[4][48] = hce_v11_detail::ENE_P_TBL.v;",
        "inline constexpr const uint64_t (&V11_OWN_KPST_NP_SWAR)[4][4][64] = hce_v11_detail::OWN_NP_TBL.v;",
        "inline constexpr const uint64_t (&V11_ENE_KPST_NP_SWAR)[4][4][64] = hce_v11_detail::ENE_NP_TBL.v;",
        "inline constexpr const uint64_t (&V11_KING_REL_K_SWAR)[4][64] = hce_v11_detail::KREL_TBL.v;",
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

    out_path.parent.mkdir(parents=True, exist_ok=True)
    txt = "\n".join(lines) + "\n"
    out_path.write_bytes(txt.replace("\r\n", "\n").encode("utf-8"))
    print(f"  Wrote header -> {out_path} ({len(txt):,} bytes)", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--feat-dir", type=pathlib.Path, required=True)
    ap.add_argument("--base-header", type=pathlib.Path, default=pathlib.Path("cpp_engine/src/hce_params_redesign.h"))
    ap.add_argument("--out-dir", type=pathlib.Path, default=pathlib.Path("cpp_engine/src/v11_headers"))
    ap.add_argument("--cand-header", type=pathlib.Path, default=pathlib.Path("cpp_engine/src/hce_params_candidate.h"))
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--onpol-end", type=int, default=315_000, help="Approx boundary of on-policy rows in v11_train for 2x weight")
    args = ap.parse_args()

    print(f"Device: {DEVICE}", flush=True)
    base = parse_baseline_header(args.base_header)

    tr = open_v11_memmap(args.feat_dir, "v11_train")
    vnn = open_v11_memmap(args.feat_dir, "v11_val_pgn50k")
    ho = open_v11_memmap(args.feat_dir, "v11_holdout")
    pgn = open_v11_memmap(args.feat_dir, "v11_val_pgn")
    zuri = open_v11_memmap(args.feat_dir, "v11_val_zuri")

    # Filter mask for clean NNUE-distilled training rows:
    # bit2=valid_nnue, bit3=quiet_best_move, !bit4=not_mate, |nnue_srch| <= 2000
    tr_ok = ((tr["flags"] & 4) != 0) & ((tr["flags"] & 8) != 0) & ((tr["flags"] & 16) == 0) & (np.abs(tr["nnue_srch"]) <= 2000.0)
    vnn_ok = ((vnn["flags"] & 4) != 0) & ((vnn["flags"] & 8) != 0) & ((vnn["flags"] & 16) == 0) & (np.abs(vnn["nnue_srch"]) <= 2000.0)
    print(f"\nClean quiet-best NNUE rows: train={tr_ok.sum():,}/{len(tr_ok):,} ({100*tr_ok.mean():.1f}%) | val50k={vnn_ok.sum():,}/{len(vnn_ok):,}")

    # Calibrate K_nnue (mapping NNUE depth-7 cp -> true WDL probability) and K_hce on each validation set!
    sub = np.nonzero(tr_ok)[0][::4]
    k_nnue, mse_nnue_tr = fit_k_mse(tr["nnue_srch"][sub].astype(np.float64), tr["wdl"][sub].astype(np.float64))
    k_hce_tr, mse_hce_tr = fit_k_mse(tr["base"][sub].astype(np.float64), tr["wdl"][sub].astype(np.float64))

    k_ho, m_ho = fit_k_mse(ho["base"].astype(np.float64), ho["wdl"].astype(np.float64))
    k_pg, m_pg = fit_k_mse(pgn["base"].astype(np.float64), pgn["wdl"].astype(np.float64))
    k_zu, m_zu = fit_k_mse(zuri["base"].astype(np.float64), zuri["wdl"].astype(np.float64))

    # Calibrated NNUE target probability p_nnue in [0, 1]
    p_nnue_tr = (1.0 / (1.0 + np.exp(-k_nnue * tr["nnue_srch"].astype(np.float64)))).astype(np.float32)
    p_nnue_vnn = (1.0 / (1.0 + np.exp(-k_nnue * vnn["nnue_srch"].astype(np.float64)))).astype(np.float64)
    k_vnn_hce, m_vnn_base = fit_k_mse(vnn["base"][vnn_ok].astype(np.float64), p_nnue_vnn[vnn_ok])

    print(f"Calibration:")
    print(f"  NNUE D7 oracle on train: K_nnue={k_nnue:.5f}, WDL_MSE={mse_nnue_tr:.6f} vs v5b HCE WDL_MSE={mse_hce_tr:.6f} (dMSE={mse_nnue_tr - mse_hce_tr:+.6f}!)")
    print(f"  v5b on val50k NNUE D7  : K*={k_vnn_hce:.5f}, MSE_to_NNUE={m_vnn_base:.6f}")
    print(f"  Holdout (WDL)          : K*={k_ho:.5f}, MSE={m_ho:.6f}")
    print(f"  val_pgn (WDL)          : K*={k_pg:.5f}, MSE={m_pg:.6f}")
    print(f"  val_zuri (WDL)         : K*={k_zu:.5f}, MSE={m_zu:.6f}", flush=True)

    col_freq = compute_col_freq(tr, sample_step=3)

    mob_slices = [
        (746, 9, base["mob_n"][:, 0]), (755, 14, base["mob_b"][:, 0]),
        (769, 15, base["mob_r"][:, 0]), (784, 28, base["mob_q"][:, 0]),
        (812, 9, base["mob_n"][:, 1]), (821, 14, base["mob_b"][:, 1]),
        (835, 15, base["mob_r"][:, 1]), (850, 28, base["mob_q"][:, 1]),
    ]
    mob_base_t = [torch.tensor(b, dtype=torch.float32, device=DEVICE) for _, _, b in mob_slices]
    lo_np, hi_np = make_bounds_v11(base)
    active = hi_np > lo_np
    lo_t = torch.from_numpy(lo_np).to(DEVICE)
    hi_t = torch.from_numpy(hi_np).to(DEVICE)
    act_t = torch.from_numpy(active.astype(np.float32)).to(DEVICE)
    zm_slices = zero_mean_slices_v11()

    # Pre-build shuffled contiguous block schedule (16,384 rows per block; on-policy blocks visited 2x/epoch)
    n_tr = len(tr["wdl"])
    bs = 65_536
    n_blocks = (n_tr + bs - 1) // bs
    onpol_blocks = [bi for bi in range(n_blocks) if bi * bs < args.onpol_end]
    all_blocks = list(range(n_blocks))

    def run_lambda(tag: str, lam: float, tie_1b: bool = False, l2_core: float = 2.0e-8, l2_kb: float = 1.5e-9, lr: float = 1.5):
        t0 = time.time()
        # Construct blended soft target in calibrated probability space [0, 1]
        y_blend = (lam * p_nnue_tr + (1.0 - lam) * tr["wdl"]).astype(np.float32)
        # Fit exact scale-neutral K_train so at w=0, global scale gradient is 0 (prevents std_ratio inflation!)
        k_train, _ = fit_k_mse(tr["base"][sub].astype(np.float64), y_blend[sub].astype(np.float64))

        # Scale L2 slightly softer when lambda is high (much higher SNR!) and firmer when lambda is low (WDL noise)
        noise_mult = 1.0 + 1.5 * (1.0 - lam)
        reg = np.zeros(V11_NUM_COLS, dtype=np.float32)
        inv_sqrt = 1.0 / np.sqrt(np.maximum(col_freq, 300.0) / 100_000.0)
        reg[:COL_THR_MG] = (l2_core * noise_mult) * inv_sqrt[:COL_THR_MG]
        reg[COL_OWN_P_MG:] = (l2_kb * noise_mult) * inv_sqrt[COL_OWN_P_MG:]
        reg_t = torch.from_numpy(reg).to(DEVICE)

        w = torch.zeros(V11_NUM_COLS, dtype=torch.float32, device=DEVICE, requires_grad=True)
        opt = torch.optim.Adam([w], lr=lr)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs, eta_min=lr * 0.04)
        rng = np.random.default_rng(20261230)

        for ep in range(args.epochs):
            order = all_blocks + onpol_blocks  # 2x weight on fresh on-policy 200k-node game positions!
            rng.shuffle(order)
            for bi in order:
                s = int(bi * bs)
                e = min(n_tr, s + bs)
                mask_np = tr_ok[s:e]
                if not mask_np.any():
                    continue
                p0, p1 = int(tr["crow"][s]), int(tr["crow"][e])
                cr = torch.from_numpy((tr["crow"][s : e + 1] - p0).astype(np.int32)).to(DEVICE)
                ci = torch.from_numpy(np.array(tr["idx"][p0:p1], dtype=np.int32)).to(DEVICE)
                cv = torch.from_numpy(np.array(tr["valq"][p0:p1], dtype=np.float32) * (1.0 / 256.0)).to(DEVICE)
                sp = torch.sparse_csr_tensor(cr, ci, cv, size=(e - s, V11_NUM_COLS), device=DEVICE)

                y_t = torch.from_numpy(y_blend[s:e]).to(DEVICE)
                b_t = torch.from_numpy(tr["base"][s:e]).to(DEVICE)
                m_t = torch.from_numpy(mask_np.astype(np.float32)).to(DEVICE)

                opt.zero_grad(set_to_none=True)
                w_eff = w * act_t
                pred = b_t + torch.mv(sp, w_eff)
                p = torch.sigmoid(float(k_train) * pred)
                mse = torch.sum(((p - y_t) ** 2) * m_t) / torch.clamp(torch.sum(m_t), min=1.0)
                loss = mse + 0.5 * torch.sum(reg_t * w_eff * w_eff)

                sm = torch.tensor(0.0, device=DEVICE)
                for (st, ln, _), old_t in zip(mob_slices, mob_base_t):
                    cur = old_t + w_eff[st : st + ln]
                    d2 = cur[2:] - 2.0 * cur[1:-1] + cur[:-2]
                    sm = sm + torch.sum(d2 * d2)
                loss = loss + 0.5 * (l2_core * 4.0 * noise_mult) * sm

                loss.backward()
                opt.step()
                with torch.no_grad():
                    if tie_1b:
                        tie_buckets_1b_inplace(w)
                    for a, b in zm_slices:
                        w[a:b] -= torch.mean(w[a:b])
                    w.mul_(act_t).clamp_(lo_t, hi_t)
            sched.step()

        with torch.no_grad():
            if tie_1b:
                tie_buckets_1b_inplace(w)
            for a, b in zm_slices:
                w[a:b] -= torch.mean(w[a:b])
        w_int = np.rint(w.detach().cpu().numpy()).astype(np.int32)
        w_int[~active] = 0

        # Evaluate on ALL 3 untouched WDL val sets + held-out NNUE D7 val50k!
        p_ho = eval_v11_batched(ho, w_int)
        p_pg = eval_v11_batched(pgn, w_int)
        p_zu = eval_v11_batched(zuri, w_int)
        p_vnn = eval_v11_batched(vnn, w_int)

        _, _, d_ho, z_ho = paired_mse_stats(ho["wdl"].astype(np.float64), ho["base"].astype(np.float64), p_ho, k_ho)
        _, _, d_pg, z_pg = paired_mse_stats(pgn["wdl"].astype(np.float64), pgn["base"].astype(np.float64), p_pg, k_pg)
        _, _, d_zu, z_zu = paired_mse_stats(zuri["wdl"].astype(np.float64), zuri["base"].astype(np.float64), p_zu, k_zu)
        _, _, d_nn, z_nn = paired_mse_stats(p_nnue_vnn[vnn_ok], vnn["base"][vnn_ok].astype(np.float64), p_vnn[vnn_ok], k_vnn_hce)
        _, m_pg_opt = fit_k_mse(p_pg, pgn["wdl"].astype(np.float64))
        std_pg = float(np.std(p_pg) / np.std(pgn["base"].astype(np.float64)))
        mae_nn_old = float(np.mean(np.abs(vnn["base"][vnn_ok] - vnn["nnue_srch"][vnn_ok])))
        mae_nn_new = float(np.mean(np.abs(p_vnn[vnn_ok] - vnn["nnue_srch"][vnn_ok])))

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
            f"{tag:16s} (lam={lam:.2f}, {time.time()-t0:4.1f}s, nz={n_chg:4d}, Kt={k_train:.5f}) | "
            f"NNUE Z={z_nn:+6.1f} MAE:{mae_nn_old:.1f}->{mae_nn_new:.1f} | "
            f"PGN Z={z_pg:+6.2f} ({d_pg:+.6f}, opt={m_pg_opt-m_pg:+.6f}, std={std_pg:.3f}x) | "
            f"HO Z={z_ho:+6.2f} | ZURI Z={z_zu:+6.2f} | wZ={worst_z:+5.2f}",
            flush=True,
        )
        np.save(args.feat_dir / f"{tag}_weights.npy", w_int)
        emit_v11_header(base, w_int, args.out_dir / f"hce_params_{tag}.h", tag, lam, "1-bucket ablation" if tie_1b else "4-bucket KB")
        return (tag, lam, tie_1b, w_int, p_ho, p_pg, p_zu, (d_ho, z_ho, d_pg, z_pg, d_zu, z_zu, worst_z, std_pg, d_nn, z_nn, mae_nn_new))

    print(f"\n=== HCE v11 NNUE D7 Distillation + 4-Bucket King-Relative PST Sweep ({args.epochs} epochs) ===", flush=True)
    configs = [
        ("v11_kb_lam95", 0.95, False),
        ("v11_kb_lam80", 0.80, False),
        ("v11_kb_lam65", 0.65, False),
        ("v11_kb_lam50", 0.50, False),
        ("v11_kb_lam35", 0.35, False),
        ("v11_kb_lam20", 0.20, False),
        ("v11_1b_lam80", 0.80, True),
    ]
    results = [run_lambda(tag, lam, tie_1b) for tag, lam, tie_1b in configs]

    # Pick balanced champion (strongest PGN WDL + NNUE distillation + clean std)
    def rank_key(r):
        tag, lam, tie_1b, _, _, _, _, (d_ho, z_ho, d_pg, z_pg, d_zu, z_zu, wz, std_pg, d_nn, z_nn, mae_nn) = r
        pen = max(0.0, wz - 0.0) * 5.0 + max(0.0, abs(std_pg - 1.0) - 0.04) * 150.0 + (20.0 if tie_1b else 0.0)
        return z_pg + 0.30 * z_zu + 0.25 * z_ho + 0.15 * z_nn + pen

    champ = min(results, key=rank_key)
    tag, lam, tie_1b, w_int, p_ho, p_pg, p_zu, st = champ
    print(f"\n>>> DEFAULT CHAMPION HEADER: {tag} (PGN Z={st[3]:+.2f} dMSE={st[2]:+.6f}, NNUE Z={st[9]:+.1f} MAE={st[10]:.1f}cp, HO Z={st[1]:+.2f}, ZURI Z={st[5]:+.2f}, wZ={st[6]:+.2f}, std={st[7]:.3f}x)")

    for gname, gds, p_new, ks in [("Holdout (490k)", ho, p_ho, k_ho), ("val_pgn (470k)", pgn, p_pg, k_pg), ("val_zuri (427k)", zuri, p_zu, k_zu)]:
        print(f"\n--- Pure-WDL Gate vs Official v5b: {gname} @ K*={ks:.5f} ---")
        wg, bg, ph, fl = gds["wdl"].astype(np.float64), gds["base"].astype(np.float64), gds["phase"], gds["flags"]
        for bn, m in [("ALL", np.ones(len(wg), dtype=bool)), ("MG ph>=64", ph >= 64), ("broad-EG", ph <= 64), ("phase==0", ph == 0), ("pure KP", (fl & 1) != 0), ("castling", (fl & 2) != 0)]:
            if m.sum() < 20: continue
            mo, mn, dm, z = paired_mse_stats(wg[m], bg[m], p_new[m], ks)
            print(f"  {bn:10s} (n={m.sum():7,d}): v5b={mo:.6f} -> {tag}={mn:.6f} | dMSE={dm:+.6f} (Z={z:+6.2f})")

    print(f"\n=== Material Changes (v5b -> {tag}) ===")
    for i, nm in enumerate(["Pawn", "Knight", "Bishop", "Rook", "Queen"]):
        dm, de = int(w_int[COL_MAT_MG + i]), int(w_int[COL_MAT_EG + i])
        print(f"  {nm:6s}: MG {base['mat_mg'][i]:4d}->{base['mat_mg'][i]+dm:4d} ({dm:+3d}) | EG {base['mat_eg'][i]:4d}->{base['mat_eg'][i]+de:4d} ({de:+3d})")

    print(f"\n=== Learned Tier-2 Pruned Structural Weights ({tag}) ===")
    for k, nm in enumerate(V8T2_NAMES):
        print(f"  {nm:24s}: MG={int(w_int[COL_V8T2_MG+k]):+4d} | EG={int(w_int[COL_V8T2_EG+k]):+4d}")

    emit_v11_header(base, w_int, args.cand_header, tag, lam, "1-bucket ablation" if tie_1b else "4-bucket KB")


if __name__ == "__main__":
    main()
