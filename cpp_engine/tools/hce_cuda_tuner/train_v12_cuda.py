#!/usr/bin/env python3
"""HCE v12 NNUE D8 (5,000-node) Distillation + Two-Tier Zero-Bias Cleaning CUDA Trainer.

Anchored directly on the proven v11 champion (v11_kb_lam80, +13.58 +/- 8.50 Elo @ t300ms):
  - Feature extractor (extract_v12_distill.exe) is compiled against hce_params_v11_kb_lam80.h,
    so w = 0 is 100% exact v11_kb_lam80 (0-cp self-check) and every validation Z-score is
    measured directly against v11_kb_lam80!
  - Relabeled with net.nnue @ 5,000 nodes (~D8.5) on ~3.0M zero-leakage positions combining
    v11/v10/v1-v9/nnue/external PGNs, ~46k real-world assistant deep-search logs, pgn1m, and epd.
  - Two-tier zero-bias contradiction cleaning:
      Tier 1 (hard-drop): |nnue_srch| >= 450 cp with opposite decisive WDL (blunder/dirty labels).
      Tier 2 (soft dynamic lambda_i): moderate opposite WDL (150..450 cp) or extreme draw anomaly
              (|nnue_srch| >= 450 & WDL == 0.5) are KEPT with lambda_i elevated toward 1.0 and
              row weight 0.75x (eliminating noise without selection/truncation bias!).
      Assistant logs (src=1, wdl=-1.0 sentinel): pure NNUE D8 target (lambda_i = 1.0, weight 2.0x).
  - Trains 6 lambda variants: lam70, lam75, lam80, lam85, lam90, lam95.
"""
from __future__ import annotations

import argparse
import pathlib
import re
import time

import numpy as np
import torch

from train_phase1_cuda import (
    PC_EW_MAP,
    fit_k_mse,
    paired_mse_stats,
    parse_baseline_header,
)
from train_v11_cuda import (
    COL_ENE_NP_EG,
    COL_ENE_NP_MG,
    COL_ENE_P_EG,
    COL_ENE_P_MG,
    COL_EW_STATIC,
    COL_EXTRA_EG,
    COL_EXTRA_MG,
    COL_KREL_EG,
    COL_KREL_MG,
    COL_MAT_EG,
    COL_MAT_MG,
    COL_MOB_EG,
    COL_MOB_MG,
    COL_OWN_NP_EG,
    COL_OWN_NP_MG,
    COL_OWN_P_EG,
    COL_OWN_P_MG,
    COL_PASS_EG,
    COL_PASS_MG,
    COL_PC_EG,
    COL_PC_MG,
    COL_PST_NP_EG,
    COL_PST_NP_MG,
    COL_PST_P_EG,
    COL_PST_P_MG,
    COL_THR_MG,
    COL_V8T2_EG,
    COL_V8T2_MG,
    DEVICE,
    EW_STATIC_V11,
    V11_NUM_COLS,
    V8T2_IDS,
    V8T2_NAMES,
    compute_col_freq,
    eval_v11_batched,
    open_v11_memmap,
    zero_mean_slices_v11,
)

SRC_ONPOL = 0
SRC_LOGS = 1
SRC_PGN1M = 2
SRC_EPD = 3


def _parse_int_array(txt: str, name: str, expected_len: int) -> np.ndarray:
    m = re.search(rf"inline constexpr int32_t\s+{re.escape(name)}(?:\[\d+\])+\s*=\s*\{{(.*?)\}};", txt, re.S)
    assert m is not None, f"Could not find array {name} in header"
    nums = [int(x) for x in re.findall(r"-?\d+", m.group(1))]
    assert len(nums) == expected_len, f"Array {name}: expected {expected_len}, got {len(nums)}"
    return np.array(nums, dtype=np.int32)


def parse_v11_base_header(header_path: pathlib.Path) -> tuple[dict, np.ndarray]:
    """Parse v11_kb_lam80 header: standard tables + exact 4-bucket KB PST & Tier-2 base vector."""
    base = parse_baseline_header(header_path)
    txt = header_path.read_text(encoding="utf-8")
    v11_vec = np.zeros(V11_NUM_COLS, dtype=np.int32)

    v11_vec[COL_OWN_P_MG : COL_OWN_P_MG + 192] = _parse_int_array(txt, "OWN_P_MG", 192)
    v11_vec[COL_OWN_P_EG : COL_OWN_P_EG + 192] = _parse_int_array(txt, "OWN_P_EG", 192)
    v11_vec[COL_ENE_P_MG : COL_ENE_P_MG + 192] = _parse_int_array(txt, "ENE_P_MG", 192)
    v11_vec[COL_ENE_P_EG : COL_ENE_P_EG + 192] = _parse_int_array(txt, "ENE_P_EG", 192)
    v11_vec[COL_OWN_NP_MG : COL_OWN_NP_MG + 1024] = _parse_int_array(txt, "OWN_NP_MG", 1024)
    v11_vec[COL_OWN_NP_EG : COL_OWN_NP_EG + 1024] = _parse_int_array(txt, "OWN_NP_EG", 1024)
    v11_vec[COL_ENE_NP_MG : COL_ENE_NP_MG + 1024] = _parse_int_array(txt, "ENE_NP_MG", 1024)
    v11_vec[COL_ENE_NP_EG : COL_ENE_NP_EG + 1024] = _parse_int_array(txt, "ENE_NP_EG", 1024)
    v11_vec[COL_KREL_MG : COL_KREL_MG + 256] = _parse_int_array(txt, "KREL_MG", 256)
    v11_vec[COL_KREL_EG : COL_KREL_EG + 256] = _parse_int_array(txt, "KREL_EG", 256)

    v8_mg = _parse_int_array(txt, "V8_STRUCT_MG", 45)
    v8_eg = _parse_int_array(txt, "V8_STRUCT_EG", 45)
    for k, fid in enumerate(V8T2_IDS):
        v11_vec[COL_V8T2_MG + k] = v8_mg[fid]
        v11_vec[COL_V8T2_EG + k] = v8_eg[fid]

    return base, v11_vec


def make_bounds_v12(base: dict, v11_vec: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Refinement bounds relative to v11_kb_lam80 (keeping total params cleanly bounded)."""
    lo = np.zeros(V11_NUM_COLS, dtype=np.float32)
    hi = np.zeros(V11_NUM_COLS, dtype=np.float32)

    # Core static tables (THREAT [1085..1119) STRICTLY FROZEN AT 0!)
    lo[:COL_EW_STATIC] = -20.0
    hi[:COL_EW_STATIC] = 20.0
    lo[0] = hi[0] = 0.0  # Lock Pawn MG = 100
    lo[1:5], hi[1:5] = -10.0, 10.0
    lo[5], hi[5] = -6.0, 6.0
    lo[6:10], hi[6:10] = -12.0, 12.0
    for c in [746, 755, 769, 784, 812, 821, 835, 850]:
        lo[c] = hi[c] = 0.0
    lo[COL_EXTRA_MG:COL_EW_STATIC] = 0.0
    hi[COL_EXTRA_MG:COL_EW_STATIC] = 0.0
    for i in range(30):
        if base["extra_mg"][i] != 0 and i != 22:
            lo[COL_EXTRA_MG + i], hi[COL_EXTRA_MG + i] = -10.0, 10.0
        if base["extra_eg"][i] != 0 and i != 22:
            lo[COL_EXTRA_EG + i], hi[COL_EXTRA_EG + i] = -12.0, 12.0
    for col, ew_i, mn, mx in [(COL_PASS_MG + 6, 34, 0, 25), (COL_PASS_EG + 6, 35, 0, 25)]:
        cur = base["ew"][ew_i]
        lo[col], hi[col] = max(mn - cur, -8), min(mx - cur, 8)
    pc_bounds = [(0, 20), (0, 25), (0, 30), (0, 30), (0, 50), (0, 80),
                 (0, 35), (0, 50), (0, 60), (0, 40), (0, 60), (0, 40)]
    for k, (im, ie, _) in enumerate(PC_EW_MAP):
        mn, mx = pc_bounds[k]
        lo[COL_PC_MG + k], hi[COL_PC_MG + k] = max(mn - base["ew"][im], -10), min(mx - base["ew"][im], 10)
        lo[COL_PC_EG + k], hi[COL_PC_EG + k] = max(mn - base["ew"][ie], -10), min(mx - base["ew"][ie], 10)
    c123 = base["ew"][123]
    lo[COL_PC_EG + 12], hi[COL_PC_EG + 12] = max(-25 - c123, -6), min(0 - c123, 6)
    for k, (ew_i, _, mn, mx) in enumerate(EW_STATIC_V11):
        cur = base["ew"][ew_i]
        lo[COL_EW_STATIC + k] = max(mn - cur, -10)
        hi[COL_EW_STATIC + k] = min(mx - cur, 10)

    # 4-Bucket King-Relative PSTs: allow +/-24 cp delta around v11_kb_lam80, total clamped to [-55, +55]
    for c in range(COL_OWN_P_MG, COL_V8T2_MG):
        cur = float(v11_vec[c])
        lo[c] = max(-24.0, -55.0 - cur)
        hi[c] = min(24.0, 55.0 - cur)

    # 8 Pruned Tier-2 Structural features: +/-20 cp delta, total clamped to [-55, +55]
    for c in range(COL_V8T2_MG, V11_NUM_COLS):
        cur = float(v11_vec[c])
        lo[c] = max(-20.0, -55.0 - cur)
        hi[c] = min(20.0, 55.0 - cur)
    lo[COL_V8T2_EG + 5] = hi[COL_V8T2_EG + 5] = 0.0  # EARLY_QUEEN_OUT is MG-only

    return lo, hi


def emit_v12_header(
    base: dict,
    v11_vec: np.ndarray,
    w_delta: np.ndarray,
    out_path: pathlib.Path,
    tag: str,
    lam: float,
) -> None:
    """Emit full C++ header with v11_kb_lam80 + w_delta applied cleanly to all tables."""
    # Total KB + Tier-2 vector = v11_vec + w_delta
    kb_tot = v11_vec + w_delta

    new_mat_mg = [base["mat_mg"][i] + int(w_delta[COL_MAT_MG + i]) for i in range(5)]
    new_mat_eg = [base["mat_eg"][i] + int(w_delta[COL_MAT_EG + i]) for i in range(5)]
    extra_mg = [base["extra_mg"][i] + int(w_delta[COL_EXTRA_MG + i]) for i in range(30)]
    extra_eg = [base["extra_eg"][i] + int(w_delta[COL_EXTRA_EG + i]) for i in range(30)]

    new_pst_mg = base["pst_mg"].copy()
    new_pst_eg = base["pst_eg"].copy()
    for sq in range(8, 56):
        new_pst_mg[0, sq] += int(w_delta[COL_PST_P_MG + sq - 8])
        new_pst_eg[0, sq] += int(w_delta[COL_PST_P_EG + sq - 8])
    for pt in range(1, 6):
        for sq in range(64):
            new_pst_mg[pt, sq] += int(w_delta[COL_PST_NP_MG + (pt - 1) * 64 + sq])
            new_pst_eg[pt, sq] += int(w_delta[COL_PST_NP_EG + (pt - 1) * 64 + sq])

    def upd_mob(arr, ms, es):
        o = arr.copy()
        for i in range(len(arr)):
            o[i, 0] += int(w_delta[ms + i])
            o[i, 1] += int(w_delta[es + i])
        return o

    new_mob_n = upd_mob(base["mob_n"], 746, 812)
    new_mob_b = upd_mob(base["mob_b"], 755, 821)
    new_mob_r = upd_mob(base["mob_r"], 769, 835)
    new_mob_q = upd_mob(base["mob_q"], 784, 850)

    new_iso = [base["iso"][0] + int(w_delta[878]), base["iso"][1] + int(w_delta[890])]
    new_dbl = [base["dbl"][0] + int(w_delta[879]), base["dbl"][1] + int(w_delta[891])]
    new_wlev = [base["wlev"][0] + int(w_delta[880]), base["wlev"][1] + int(w_delta[892])]
    new_wunop = [base["wunop"][0] + int(w_delta[881]), base["wunop"][1] + int(w_delta[893])]
    new_bwd = [base["bwd"][0] + int(w_delta[882]), base["bwd"][1] + int(w_delta[894])]
    new_conn_mg = [base["conn_mg"][r] + (int(w_delta[883 + r - 1]) if 1 <= r <= 6 else 0) for r in range(8)]
    new_conn_eg = [base["conn_eg"][r] + (int(w_delta[895 + r - 1]) if 1 <= r <= 6 else 0) for r in range(8)]
    new_conn_sup_mg = base["scalars"]["CONNECTED_SUPPORT_WEIGHT"] + int(w_delta[889])
    new_conn_sup_eg = base["scalars"]["CONNECTED_SUPPORT_WEIGHT_EG"] + int(w_delta[901])

    new_out_n, new_out_b = base["out_n"].copy(), base["out_b"].copy()
    for r in range(3, 6):
        new_out_n[r, 0] += int(w_delta[902 + r - 3])
        new_out_n[r, 1] += int(w_delta[908 + r - 3])
        new_out_b[r, 0] += int(w_delta[905 + r - 3])
        new_out_b[r, 1] += int(w_delta[911 + r - 3])

    new_pass = base["pass"].copy()
    for r in range(1, 7):
        new_pass[r, 0] += int(w_delta[914 + r - 1])
        new_pass[r, 1] += int(w_delta[921 + r - 1])
    new_pphal = [base["pphal"][r] + (int(w_delta[928 + r - 2]) if 2 <= r <= 6 else 0) for r in range(8)]
    new_pconn = [base["pconn"][r] + (int(w_delta[933 + r - 2]) if 2 <= r <= 6 else 0) for r in range(8)]

    new_shelter = base["shelter"].copy()
    new_storm = base["storm"].copy()
    for d in range(4):
        for r in range(7):
            new_shelter[d, r] += int(w_delta[963 + d * 7 + r])
            new_storm[d, r] += int(w_delta[991 + d * 7 + r])

    new_ew = list(base["ew"])
    new_ew[34] += int(w_delta[COL_PASS_MG + 6])
    new_ew[35] += int(w_delta[COL_PASS_EG + 6])
    new_ew[36], new_ew[37] = new_mat_mg[1], new_mat_eg[1]
    new_ew[38], new_ew[39] = new_mat_mg[2], new_mat_eg[2]
    new_ew[40], new_ew[41] = new_mat_mg[3], new_mat_eg[3]
    new_ew[42], new_ew[43] = new_mat_mg[4], new_mat_eg[4]
    for r in range(3, 7):
        new_ew[46 + 2 * (r - 3)] = int(new_pass[r, 0])
        new_ew[47 + 2 * (r - 3)] = int(new_pass[r, 1])
    for k, (im, ie, _) in enumerate(PC_EW_MAP):
        new_ew[im] += int(w_delta[COL_PC_MG + k])
        new_ew[ie] += int(w_delta[COL_PC_EG + k])
    new_ew[123] += int(w_delta[COL_PC_EG + 12])
    for k, (ew_i, _, _, _) in enumerate(EW_STATIC_V11):
        new_ew[ew_i] += int(w_delta[COL_EW_STATIC + k])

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
        f"// Classical HCE Candidate v12 ({tag}) -DUSE_HCE_CANDIDATE.",
        f"// Anchored on v11_kb_lam80; NNUE D8 Distillation (net.nnue @ 5000 nodes, lambda={lam:.2f}, 4-bucket KB)",
        "// Two-tier zero-bias contradiction cleaning on ~3.0M zero-leakage positions",
        "// (v11/v10/v1-v9/nnue/external PGNs + ~46k assistant deep-search logs + pgn1m + EPD).",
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
        f"// === HCE v12 4-Bucket King-Relative PST + Lean Structural ({tag}) ===",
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
                    chunk = ", ".join(f"{int(kb_tot[s + j + k]):4d}" for k in range(min(8, d1 - j)))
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
                        chunk = ", ".join(f"{int(kb_tot[s + m + k]):4d}" for k in range(min(8, d2 - m)))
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
        v8_mg[fid] = int(kb_tot[COL_V8T2_MG + k])
        v8_eg[fid] = int(kb_tot[COL_V8T2_EG + k])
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
    ap.add_argument("--base-header", type=pathlib.Path, default=pathlib.Path("cpp_engine/src/v11_headers/hce_params_v11_kb_lam80.h"))
    ap.add_argument("--out-dir", type=pathlib.Path, default=pathlib.Path("cpp_engine/src/v12_headers"))
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--lr", type=float, default=1.0)
    args = ap.parse_args()

    print(f"Device: {DEVICE} | Base anchor: {args.base_header}", flush=True)
    base, v11_vec = parse_v11_base_header(args.base_header)
    print(f"Parsed v11_kb_lam80 base: {np.count_nonzero(v11_vec):,} nonzero KB+T2 params", flush=True)

    tr = open_v11_memmap(args.feat_dir, "v12_train")
    vnn = open_v11_memmap(args.feat_dir, "v12_val_pgn50k")
    ho = open_v11_memmap(args.feat_dir, "v12_holdout")
    pgn = open_v11_memmap(args.feat_dir, "v12_val_pgn")
    zuri = open_v11_memmap(args.feat_dir, "v12_val_zuri")

    # Source provenance from flags bits 5..6
    tr_src = (tr["flags"] >> 5) & 3
    has_wdl = (tr_src != SRC_LOGS) & (tr["wdl"] >= 0.0)
    srch = tr["nnue_srch"]
    wdl = tr["wdl"]

    # Base clean mask: valid NNUE search, quiet best move, non-mate, |nnue_srch| <= 2000
    tr_base_ok = ((tr["flags"] & 4) != 0) & ((tr["flags"] & 8) != 0) & ((tr["flags"] & 16) == 0) & (np.abs(srch) <= 2000.0)
    vnn_ok = ((vnn["flags"] & 4) != 0) & ((vnn["flags"] & 8) != 0) & ((vnn["flags"] & 16) == 0) & (np.abs(vnn["nnue_srch"]) <= 2000.0)

    # === Tier 1: Hard-Drop Extreme Opposite-WDL Blunders (|score| >= 450 & opposite decisive WDL) ===
    extreme_opp = has_wdl & (((srch >= 450.0) & (wdl == 0.0)) | ((srch <= -450.0) & (wdl == 1.0)))
    tr_ok = tr_base_ok & (~extreme_opp)

    # === Tier 2: Soft Dynamic Lambda & Reweighting (Zero Selection Bias!) ===
    mod_opp = has_wdl & (
        ((srch >= 150.0) & (srch < 450.0) & (wdl == 0.0))
        | ((srch <= -150.0) & (srch > -450.0) & (wdl == 1.0))
    )
    draw_anom = has_wdl & (np.abs(srch) >= 450.0) & (wdl == 0.5)
    soft_conflict = tr_ok & (mod_opp | draw_anom)

    print(f"\n=== Two-Tier Contradiction Cleaning Audit (base clean={tr_base_ok.sum():,}/{len(tr_base_ok):,}) ===")
    for scode, sname in [(SRC_ONPOL, "onpol"), (SRC_LOGS, "logs"), (SRC_PGN1M, "pgn1m"), (SRC_EPD, "epd")]:
        sm = tr_base_ok & (tr_src == scode)
        n_s = int(sm.sum())
        if n_s == 0:
            continue
        n_drop = int((sm & extreme_opp).sum())
        n_soft = int((sm & (mod_opp | draw_anom) & (~extreme_opp)).sum())
        print(
            f"  {sname:8s}: clean={n_s:9,d} | Tier1 hard-drop={n_drop:6,d} ({100*n_drop/n_s:5.2f}%) | "
            f"Tier2 soft-reweight={n_soft:6,d} ({100*n_soft/n_s:5.2f}%)",
            flush=True,
        )
    print(f"  TOTAL kept={tr_ok.sum():,} | val50k clean={vnn_ok.sum():,}/{len(vnn_ok):,}", flush=True)

    # Base source weights (emphasize on-policy + diverse real assistant logs!)
    src_weight_lut = np.array([1.75, 2.00, 1.25, 1.00], dtype=np.float32)
    base_row_w = src_weight_lut[tr_src]
    base_row_w = np.where(soft_conflict, base_row_w * 0.75, base_row_w).astype(np.float32)
    base_row_w = np.where(tr_ok, base_row_w, 0.0).astype(np.float32)

    # Calibrate K_nnue on clean rows WITH game WDL (mapping NNUE D8 cp -> true WDL probability)
    cal_idx = np.nonzero(tr_ok & has_wdl)[0][::4]
    k_nnue, mse_nnue_tr = fit_k_mse(srch[cal_idx].astype(np.float64), wdl[cal_idx].astype(np.float64))
    k_hce_tr, mse_hce_tr = fit_k_mse(tr["base"][cal_idx].astype(np.float64), wdl[cal_idx].astype(np.float64))

    k_ho, m_ho = fit_k_mse(ho["base"].astype(np.float64), ho["wdl"].astype(np.float64))
    k_pg, m_pg = fit_k_mse(pgn["base"].astype(np.float64), pgn["wdl"].astype(np.float64))
    k_zu, m_zu = fit_k_mse(zuri["base"].astype(np.float64), zuri["wdl"].astype(np.float64))

    p_nnue_tr = (1.0 / (1.0 + np.exp(-k_nnue * srch.astype(np.float64)))).astype(np.float32)
    p_nnue_vnn = (1.0 / (1.0 + np.exp(-k_nnue * vnn["nnue_srch"].astype(np.float64)))).astype(np.float64)
    k_vnn_hce, m_vnn_base = fit_k_mse(vnn["base"][vnn_ok].astype(np.float64), p_nnue_vnn[vnn_ok])

    print(f"\nCalibration (all baselines = exact v11_kb_lam80!):")
    print(f"  NNUE D8 oracle on train : K_nnue={k_nnue:.5f}, WDL_MSE={mse_nnue_tr:.6f} vs v11_lam80 WDL_MSE={mse_hce_tr:.6f} (dMSE={mse_nnue_tr - mse_hce_tr:+.6f})")
    print(f"  v11_lam80 on val50k D8  : K*={k_vnn_hce:.5f}, MSE_to_NNUE={m_vnn_base:.6f}")
    print(f"  Holdout (WDL)           : K*={k_ho:.5f}, MSE={m_ho:.6f}")
    print(f"  val_pgn (WDL)           : K*={k_pg:.5f}, MSE={m_pg:.6f}")
    print(f"  val_zuri (WDL)          : K*={k_zu:.5f}, MSE={m_zu:.6f}", flush=True)

    col_freq = compute_col_freq(tr, sample_step=3)

    mob_slices = [
        (746, 9, base["mob_n"][:, 0]), (755, 14, base["mob_b"][:, 0]),
        (769, 15, base["mob_r"][:, 0]), (784, 28, base["mob_q"][:, 0]),
        (812, 9, base["mob_n"][:, 1]), (821, 14, base["mob_b"][:, 1]),
        (835, 15, base["mob_r"][:, 1]), (850, 28, base["mob_q"][:, 1]),
    ]
    mob_base_t = [torch.tensor(b, dtype=torch.float32, device=DEVICE) for _, _, b in mob_slices]
    lo_np, hi_np = make_bounds_v12(base, v11_vec)
    active = hi_np > lo_np
    lo_t = torch.from_numpy(lo_np).to(DEVICE)
    hi_t = torch.from_numpy(hi_np).to(DEVICE)
    act_t = torch.from_numpy(active.astype(np.float32)).to(DEVICE)
    zm_slices = zero_mean_slices_v11()

    n_tr = len(wdl)
    bs = 65_536
    n_blocks = (n_tr + bs - 1) // bs
    all_blocks = list(range(n_blocks))
    wdl_clipped = np.clip(wdl, 0.0, 1.0).astype(np.float32)

    def run_lambda(tag: str, lam: float, l2_core: float = 1.6e-8, l2_kb: float = 1.2e-9):
        t0 = time.time()
        # Per-row dynamic lambda: pure 1.0 on assistant logs; elevated toward 1.0 on Tier-2 soft conflicts
        lam_i = np.full(n_tr, lam, dtype=np.float32)
        lam_i[~has_wdl] = 1.0
        lam_i[soft_conflict] = min(1.0, lam + 0.5 * (1.0 - lam))
        y_blend = (lam_i * p_nnue_tr + (1.0 - lam_i) * wdl_clipped).astype(np.float32)

        # Exact scale-neutral K_train at w_delta=0 (no std drift vs v11_kb_lam80!)
        sub = np.nonzero(tr_ok)[0][::4]
        k_train, _ = fit_k_mse(tr["base"][sub].astype(np.float64), y_blend[sub].astype(np.float64))

        noise_mult = 1.0 + 1.2 * (1.0 - lam)
        reg = np.zeros(V11_NUM_COLS, dtype=np.float32)
        inv_sqrt = 1.0 / np.sqrt(np.maximum(col_freq, 300.0) / 100_000.0)
        reg[:COL_THR_MG] = (l2_core * noise_mult) * inv_sqrt[:COL_THR_MG]
        reg[COL_OWN_P_MG:] = (l2_kb * noise_mult) * inv_sqrt[COL_OWN_P_MG:]
        reg_t = torch.from_numpy(reg).to(DEVICE)

        w = torch.zeros(V11_NUM_COLS, dtype=torch.float32, device=DEVICE, requires_grad=True)
        opt = torch.optim.Adam([w], lr=args.lr)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs, eta_min=args.lr * 0.04)
        rng = np.random.default_rng(20261231)

        for _ep in range(args.epochs):
            order = list(all_blocks)
            rng.shuffle(order)
            for bi in order:
                s = int(bi * bs)
                e = min(n_tr, s + bs)
                rw_np = base_row_w[s:e]
                if not np.any(rw_np > 0):
                    continue
                p0, p1 = int(tr["crow"][s]), int(tr["crow"][e])
                cr = torch.from_numpy((tr["crow"][s : e + 1] - p0).astype(np.int32)).to(DEVICE)
                ci = torch.from_numpy(np.array(tr["idx"][p0:p1], dtype=np.int32)).to(DEVICE)
                cv = torch.from_numpy(np.array(tr["valq"][p0:p1], dtype=np.float32) * (1.0 / 256.0)).to(DEVICE)
                sp = torch.sparse_csr_tensor(cr, ci, cv, size=(e - s, V11_NUM_COLS), device=DEVICE)

                y_t = torch.from_numpy(y_blend[s:e]).to(DEVICE)
                b_t = torch.from_numpy(tr["base"][s:e]).to(DEVICE)
                rw_t = torch.from_numpy(rw_np).to(DEVICE)

                opt.zero_grad(set_to_none=True)
                w_eff = w * act_t
                pred = b_t + torch.mv(sp, w_eff)
                p = torch.sigmoid(float(k_train) * pred)
                mse = torch.sum(((p - y_t) ** 2) * rw_t) / torch.clamp(torch.sum(rw_t), min=1.0)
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
                    for a, b in zm_slices:
                        w[a:b] -= torch.mean(w[a:b])
                    w.mul_(act_t).clamp_(lo_t, hi_t)
            sched.step()

        with torch.no_grad():
            for a, b in zm_slices:
                w[a:b] -= torch.mean(w[a:b])
        w_delta = np.rint(w.detach().cpu().numpy()).astype(np.int32)
        w_delta[~active] = 0

        # Evaluate directly vs v11_kb_lam80 across ALL 4 gates (NNUE D8 + 3 Pure-WDL sets)!
        p_ho = eval_v11_batched(ho, w_delta)
        p_pg = eval_v11_batched(pgn, w_delta)
        p_zu = eval_v11_batched(zuri, w_delta)
        p_vnn = eval_v11_batched(vnn, w_delta)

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

        n_chg = int(np.count_nonzero(w_delta))
        print(
            f"{tag:14s} (lam={lam:.2f}, {time.time()-t0:4.1f}s, nz={n_chg:4d}, Kt={k_train:.5f}) | "
            f"NNUE_D8 Z={z_nn:+6.1f} MAE:{mae_nn_old:.1f}->{mae_nn_new:.1f} | "
            f"PGN Z={z_pg:+6.2f} ({d_pg:+.6f}, opt={m_pg_opt-m_pg:+.6f}, std={std_pg:.3f}x) | "
            f"HO Z={z_ho:+6.2f} | ZURI Z={z_zu:+6.2f} | wZ={worst_z:+5.2f}",
            flush=True,
        )
        np.save(args.feat_dir / f"{tag}_delta.npy", w_delta)
        emit_v12_header(base, v11_vec, w_delta, args.out_dir / f"hce_params_{tag}.h", tag, lam)
        return (tag, lam, w_delta, p_ho, p_pg, p_zu, (d_ho, z_ho, d_pg, z_pg, d_zu, z_zu, worst_z, std_pg, d_nn, z_nn, mae_nn_new))

    print(f"\n=== HCE v12 NNUE D8 Distillation Sweep vs v11_kb_lam80 ({args.epochs} epochs, lr={args.lr}) ===", flush=True)
    configs = [
        ("v12_kb_lam70", 0.70),
        ("v12_kb_lam75", 0.75),
        ("v12_kb_lam80", 0.80),
        ("v12_kb_lam85", 0.85),
        ("v12_kb_lam90", 0.90),
        ("v12_kb_lam95", 0.95),
    ]
    results = [run_lambda(tag, lam) for tag, lam in configs]

    # Print detailed report for v12_kb_lam80 and best NNUE_D8 / PGN variant
    best_nn = min(results, key=lambda r: r[6][9])
    tag, lam, w_delta, p_ho, p_pg, p_zu, st = best_nn
    print(f"\n>>> STRONGEST NNUE_D8 FIT: {tag} (NNUE_D8 Z={st[9]:+.1f} MAE={st[10]:.1f}cp | PGN Z={st[3]:+.2f} dMSE={st[2]:+.6f} | HO Z={st[1]:+.2f} | ZURI Z={st[5]:+.2f} | wZ={st[6]:+.2f} | std={st[7]:.3f}x)")

    for gname, gds, p_new, ks in [("Holdout (490k)", ho, p_ho, k_ho), ("val_pgn (470k)", pgn, p_pg, k_pg), ("val_zuri (427k)", zuri, p_zu, k_zu)]:
        print(f"\n--- Pure-WDL Gate vs v11_kb_lam80: {gname} @ K*={ks:.5f} ---")
        wg, bg, ph, fl = gds["wdl"].astype(np.float64), gds["base"].astype(np.float64), gds["phase"], gds["flags"]
        for bn, m in [("ALL", np.ones(len(wg), dtype=bool)), ("MG ph>=64", ph >= 64), ("broad-EG", ph <= 64), ("phase==0", ph == 0), ("pure KP", (fl & 1) != 0), ("castling", (fl & 2) != 0)]:
            if m.sum() < 20:
                continue
            mo, mn, dm, z = paired_mse_stats(wg[m], bg[m], p_new[m], ks)
            print(f"  {bn:10s} (n={m.sum():7,d}): v11_lam80={mo:.6f} -> {tag}={mn:.6f} | dMSE={dm:+.6f} (Z={z:+6.2f})")

    print(f"\n=== Material Delta (v11_kb_lam80 -> {tag}) ===")
    for i, nm in enumerate(["Pawn", "Knight", "Bishop", "Rook", "Queen"]):
        dm, de = int(w_delta[COL_MAT_MG + i]), int(w_delta[COL_MAT_EG + i])
        print(f"  {nm:6s}: MG {base['mat_mg'][i]:4d}->{base['mat_mg'][i]+dm:4d} ({dm:+3d}) | EG {base['mat_eg'][i]:4d}->{base['mat_eg'][i]+de:4d} ({de:+3d})")

    print(f"\n=== Tier-2 Pruned Structural Weights (v11_kb_lam80 -> {tag}) ===")
    kb_tot = v11_vec + w_delta
    for k, nm in enumerate(V8T2_NAMES):
        print(
            f"  {nm:24s}: MG {int(v11_vec[COL_V8T2_MG+k]):+4d}->{int(kb_tot[COL_V8T2_MG+k]):+4d} ({int(w_delta[COL_V8T2_MG+k]):+3d}) | "
            f"EG {int(v11_vec[COL_V8T2_EG+k]):+4d}->{int(kb_tot[COL_V8T2_EG+k]):+4d} ({int(w_delta[COL_V8T2_EG+k]):+3d})"
        )


if __name__ == "__main__":
    main()
