#!/usr/bin/env python3
"""PyTorch CUDA Differentiable Non-Linear HCE Tuner (v9).

Optimizes all 4 non-linear / search-coupled HCE subsystems directly via exact PyTorch
Autograd + QSearch-quiet leaves + deep Stage-2 NNUE search distillation + MultiPV=4
Move-Ranking Loss:
  1. KING_DANGER_* (25 params): exact quadratic ReLU(danger - thr)^2 per side
  2. THREAT_*      (34 params): exact 17 MG/EG threat popcount weights
  3. SPACE_*       (3 params) : exact space divisor & npm threshold
  4. PASSED_PATH_* (8 params) : exact bilinear w * k and clamp(w * prox, -500, 500)

Zero NPS overhead when deployed (updates DEFAULT_EVAL_WEIGHTS[128] in hce_params_candidate.h
while keeping official v5b intact).
"""
from __future__ import annotations

import argparse
import math
import re
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

V9_DTYPE = np.dtype([
    ("wdl", "<f4"),
    ("base_hce", "<i4"),
    ("nnue_srch", "<i4"),
    ("group_id", "<i4"),
    ("phase", "<i2"),
    ("sf", "<i1"),
    ("side", "<i1"),
    ("flags", "<u1"),
    ("rule50", "<u1"),
    ("pad0", "<i2"),
    ("npm", "<i4"),
    ("fixed_mg", "<f4"),
    ("fixed_eg", "<f4"),
    ("mg_init_delta", "<f4"),
    ("eg_init_delta", "<f4"),
    ("c_mg", "<f4"),
    ("c_eg", "<f4"),
    ("ks", "<i2", (2, 20)),
    ("w_sh_eg_plf", "<i2"),
    ("b_sh_eg_plf", "<i2"),
    ("w_sh_mg_plf", "<i2"),
    ("b_sh_mg_plf", "<i2"),
    ("thr", "<i2", (17,)),
    ("pad_thr", "<i2"),
    ("space_w_num", "<i4"),
    ("space_b_num", "<i4"),
    ("pass_p", "<i1", (4, 8)),
], align=False)
assert V9_DTYPE.itemsize == 216

# Exact EW indices belonging to each of the 4 subsystems
KS_IDS = [
    1, 2, 3, 4,         # SAFE_CHECK_{Q,R,B,N}
    5, 6, 7, 8,         # KD_{WEAK_SQ,UNSAFE_CHECK,BLOCKERS,ATTACK_ON_KING_SQ}
    9, 10, 11, 12,      # KD_{NO_QUEEN,KNIGHT_DEF,OFFSET,THRESHOLD}
    13, 14, 15,         # FLANK_ATTACK_NUM, FLANK_DEFENSE_MULT, SHELTER_FEEDBACK_NUM
    18, 59,             # FLANK_ATTACKS_{MG,EG}
    19, 20, 21,         # KD_OUT_{MG,EG}_NUM, EG_SAFETY_SCALE
    54, 55, 56, 57,     # KING_ATTACK_WEIGHT_{N,B,R,Q}
    58,                 # KD_NO_QUEEN_ROOKLESS
]
THR_IDS = list(range(64, 98))  # 34 params
PASS_IDS = [26, 27, 28, 29, 30, 31, 32, 33]  # 8 params
SPACE_IDS = [60, 61, 62]  # threshold, bonus_div, scale_div (we tune bonus_div smoothly, sweep threshold)

EW_NAMES = {
    1: "SAFE_CHECK_Q", 2: "SAFE_CHECK_R", 3: "SAFE_CHECK_B", 4: "SAFE_CHECK_N",
    5: "KD_WEAK_SQ", 6: "KD_UNSAFE_CHK", 7: "KD_BLOCKERS", 8: "KD_ATT_KSQ",
    9: "KD_NO_QUEEN", 10: "KD_KNIGHT_DEF", 11: "KD_OFFSET", 12: "KD_THRESHOLD",
    13: "KD_FLANK_ATT_NUM", 14: "KD_FLANK_DEF_MULT", 15: "KD_SHELTER_FB_NUM",
    18: "FLANK_ATTACKS_MG", 19: "KD_OUT_MG_NUM", 20: "KD_OUT_EG_NUM", 21: "EG_SAFETY_SCALE",
    26: "PASS_SAFE_NONE", 27: "PASS_SAFE_EDGE", 28: "PASS_SAFE_BLOCK", 29: "PASS_SUPPORT",
    30: "PASS_DYN_MULT", 31: "PASS_DYN_OFF", 32: "KPROX_ENEMY_MULT", 33: "KPROX_FRIEND_MULT",
    54: "KAW_N", 55: "KAW_B", 56: "KAW_R", 57: "KAW_Q", 58: "KD_NO_Q_ROOKLESS", 59: "FLANK_ATTACKS_EG",
    60: "SPACE_THRESHOLD", 61: "SPACE_BONUS_DIV", 62: "SPACE_SCALE_DIV",
    64: "THR_SAFE_P_MG", 65: "THR_SAFE_P_EG", 66: "THR_KOQ_MG", 67: "THR_KOQ_EG",
    68: "THR_SOQ_MG", 69: "THR_SOQ_EG",
    70: "THR_MIN_P_MG", 71: "THR_MIN_P_EG", 72: "THR_MIN_N_MG", 73: "THR_MIN_N_EG",
    74: "THR_MIN_B_MG", 75: "THR_MIN_B_EG", 76: "THR_MIN_R_MG", 77: "THR_MIN_R_EG",
    78: "THR_MIN_Q_MG", 79: "THR_MIN_Q_EG",
    80: "THR_RK_P_MG", 81: "THR_RK_P_EG", 82: "THR_RK_N_MG", 83: "THR_RK_N_EG",
    84: "THR_RK_B_MG", 85: "THR_RK_B_EG", 86: "THR_RK_R_MG", 87: "THR_RK_R_EG",
    88: "THR_RK_Q_MG", 89: "THR_RK_Q_EG",
    90: "THR_KING_MG", 91: "THR_KING_EG", 92: "THR_HANG_MG", 93: "THR_HANG_EG",
    94: "THR_RESTR_MG", 95: "THR_RESTR_EG", 96: "THR_PPUSH_MG", 97: "THR_PPUSH_EG",
}

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def parse_base_ew(header_path: Path) -> np.ndarray:
    txt = header_path.read_text(encoding="utf-8")
    m = re.search(r"DEFAULT_EVAL_WEIGHTS\[128\]\s*=\s*\{([^}]+)\}", txt, re.S)
    assert m, f"Cannot find DEFAULT_EVAL_WEIGHTS in {header_path}"
    vals = [int(x) for x in re.findall(r"-?\d+", m.group(1))]
    assert len(vals) == 128
    return np.array(vals, dtype=np.int32)


def load_v9_gpu(path: Path) -> dict[str, torch.Tensor | np.ndarray]:
    t0 = time.time()
    arr = np.fromfile(path, dtype=V9_DTYPE)
    # Unpack compact GPU tensors
    ks = torch.from_numpy(arr["ks"].astype(np.float32)).to(DEVICE)            # [N, 2, 20]
    sh_mg_plf = torch.from_numpy(
        np.stack([arr["w_sh_mg_plf"], arr["b_sh_mg_plf"]], axis=1).astype(np.float32)
    ).to(DEVICE)                                                              # [N, 2]
    sh_eg_plf = torch.from_numpy(
        np.stack([arr["w_sh_eg_plf"], arr["b_sh_eg_plf"]], axis=1).astype(np.float32)
    ).to(DEVICE)                                                              # [N, 2]
    thr = torch.from_numpy(arr["thr"].astype(np.float32)).to(DEVICE)          # [N, 17]
    sp_diff = torch.from_numpy((arr["space_w_num"].astype(np.float64) -
                                arr["space_b_num"].astype(np.float64)).astype(np.float32)).to(DEVICE)
    npm = torch.from_numpy(arr["npm"].astype(np.float32)).to(DEVICE)
    pass_p = torch.from_numpy(arr["pass_p"].astype(np.float32)).to(DEVICE)    # [N, 4, 8]

    # Pre-decode passed pawn slot signs & masks
    sm = pass_p[:, :, 0]                                                      # +2/+1/-2/-1/0
    p_mult = torch.where(sm == 2, 1.0, torch.where(sm == 1, 0.5,
             torch.where(sm == -2, -1.0, torch.where(sm == -1, -0.5, 0.0))))
    p_rr = pass_p[:, :, 1]
    p_de = pass_p[:, :, 2]
    p_df = pass_p[:, :, 3]
    p_df2 = pass_p[:, :, 4]
    p_pc = pass_p[:, :, 5]
    p_sup = pass_p[:, :, 6]

    data = {
        "n": len(arr),
        "wdl": torch.from_numpy(arr["wdl"].astype(np.float32)).to(DEVICE),
        "base_hce": torch.from_numpy(arr["base_hce"].astype(np.float32)).to(DEVICE),
        "nnue_srch": torch.from_numpy(arr["nnue_srch"].astype(np.float32)).to(DEVICE),
        "group_id": arr["group_id"].copy(),
        "root_side": arr["pad0"].copy(),
        "phase": arr["phase"].copy(),
        "flags": arr["flags"].copy(),
        "side": torch.from_numpy(arr["side"].astype(np.float32)).to(DEVICE),
        "rule50": torch.from_numpy(arr["rule50"].astype(np.float32)).to(DEVICE),
        "fixed_mg": torch.from_numpy(arr["fixed_mg"].astype(np.float32)).to(DEVICE),
        "fixed_eg": torch.from_numpy(arr["fixed_eg"].astype(np.float32)).to(DEVICE),
        "mg_init": torch.from_numpy(arr["mg_init_delta"].astype(np.float32)).to(DEVICE),
        "eg_init": torch.from_numpy(arr["eg_init_delta"].astype(np.float32)).to(DEVICE),
        "c_mg": torch.from_numpy(arr["c_mg"].astype(np.float32)).to(DEVICE),
        "c_eg": torch.from_numpy(arr["c_eg"].astype(np.float32)).to(DEVICE),
        "ks": ks,
        "sh_mg_plf": sh_mg_plf,
        "sh_eg_plf": sh_eg_plf,
        "thr": thr,
        "sp_diff": sp_diff,
        "npm": npm,
        "p_mult": p_mult,
        "p_rr": p_rr,
        "p_de": p_de,
        "p_df": p_df,
        "p_df2": p_df2,
        "p_pc": p_pc,
        "p_sup": p_sup,
    }
    print(f"Loaded {path.name:22s}: N={len(arr):7,d} on {DEVICE} in {time.time()-t0:.2f}s", flush=True)
    return data


def forward_dynamic_modules(d: dict, ew: torch.Tensor, smooth_temp: float = 0.0,
                            exact_floor: bool = False) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute exact (mg_dyn, eg_dyn) from the 4 non-linear/dynamic modules."""
    ks = d["ks"]  # [N, 2, 20]
    # 1. King Safety quadratic danger per side
    att_c = ks[:, :, 0]
    en_wt = (ks[:, :, 1] * ew[54] + ks[:, :, 2] * ew[55] +
             ks[:, :, 3] * ew[56] + ks[:, :, 4] * ew[57])
    sc = (ks[:, :, 5] * ew[1] + ks[:, :, 6] * ew[2] +
          ks[:, :, 7] * ew[3] + ks[:, :, 8] * ew[4])
    fa = ks[:, :, 13]
    fd = ks[:, :, 14]
    if exact_floor:
        flank_t = torch.floor(torch.floor(ew[13] * fa * fa / 8.0) * 100.0 / 128.0)
        flank_dt = torch.floor(ew[14] * fd * 100.0 / 128.0)
        sh_fb = torch.trunc(ew[15] * ks[:, :, 16] / 8.0)
    else:
        flank_t = (ew[13] * fa * fa) * (100.0 / 1024.0)
        flank_dt = (ew[14] * fd) * (100.0 / 128.0)
        sh_fb = ew[15] * ks[:, :, 16] * 0.125

    kd = (att_c * en_wt + sc +
          ew[5] * ks[:, :, 9] + ew[6] * ks[:, :, 10] +
          ew[8] * ks[:, :, 11] + ew[7] * ks[:, :, 12] +
          flank_t + ks[:, :, 15] - sh_fb - flank_dt + ew[11] -
          ks[:, :, 17] * ew[10] - ks[:, :, 18] * ew[9] - ks[:, :, 19] * ew[58])

    thr_val = ew[12]
    if smooth_temp > 0.0:
        gate = torch.sigmoid((kd - thr_val) / smooth_temp)
    else:
        gate = (kd > thr_val).to(kd.dtype)

    if exact_floor:
        pen_mg = gate * torch.floor(kd * kd * ew[19] / 409600.0)
        pen_eg = gate * torch.floor(kd * ew[20] / 340800.0)
    else:
        pen_mg = gate * (kd * kd * ew[19] / 409600.0)
        pen_eg = gate * (kd * ew[20] / 340800.0)

    w_mg_ks = d["sh_mg_plf"][:, 0] + ew[18] * fa[:, 0] - pen_mg[:, 0]
    b_mg_ks = d["sh_mg_plf"][:, 1] + ew[18] * fa[:, 1] - pen_mg[:, 1]
    mg_ks = w_mg_ks - b_mg_ks

    w_eg_ks = d["sh_eg_plf"][:, 0] + ew[59] * fa[:, 0] - pen_eg[:, 0]
    b_eg_ks = d["sh_eg_plf"][:, 1] + ew[59] * fa[:, 1] - pen_eg[:, 1]
    eg_ks_raw = (w_eg_ks - b_eg_ks) * ew[21] / 100.0
    eg_ks = torch.trunc(eg_ks_raw) if exact_floor else eg_ks_raw

    # 2. Threats (exact 17 MG/EG linear)
    thr_mg_w = ew[64:98:2]  # [17]
    thr_eg_w = ew[65:98:2]  # [17]
    mg_thr = torch.mv(d["thr"], thr_mg_w)
    eg_thr = torch.mv(d["thr"], thr_eg_w)

    # 3. Space
    sdiv = torch.clamp(ew[61] * ew[62], min=10.0)
    sp_gate = (d["npm"] >= ew[60]).to(sdiv.dtype)
    mg_space = sp_gate * (d["sp_diff"] / sdiv)

    # 4. Passed-pawn dynamics (exact bilinear + clamp[-500, 500])
    w = ew[30] * d["p_rr"] + ew[31]  # [N, 4]
    if exact_floor:
        e_term = torch.floor(d["p_de"] * ew[32] / 3.0)
    else:
        e_term = d["p_de"] * ew[32] / 3.0
    prox = (e_term - d["p_df"] * ew[33] - d["p_df2"]) * w
    prox_c = torch.clamp(prox, -500.0, 500.0)

    pc = d["p_pc"]
    k = (torch.where(pc == 1, ew[26], torch.where(pc == 2, ew[27],
         torch.where(pc == 3, ew[28], torch.zeros_like(pc)))) +
         d["p_sup"] * ew[29])
    unblocked = (pc > 0).to(k.dtype)
    dyn = unblocked * k * w

    mg_pass = torch.sum(d["p_mult"] * dyn, dim=1)
    eg_pass = torch.sum(d["p_mult"] * (prox_c + dyn), dim=1)

    return mg_ks + mg_thr + mg_space + mg_pass, eg_ks + eg_thr + eg_pass


def predict_white_score(d: dict, ew: torch.Tensor, ew_base: torch.Tensor,
                        base_dyn: tuple[torch.Tensor, torch.Tensor] | None = None,
                        smooth_temp: float = 0.0, exact_floor: bool = False) -> torch.Tensor:
    mg_d, eg_d = forward_dynamic_modules(d, ew, smooth_temp=smooth_temp, exact_floor=exact_floor)
    if base_dyn is not None:
        d_mg = mg_d - base_dyn[0]
        d_eg = eg_d - base_dyn[1]
        return d["base_hce"] + d_mg * d["c_mg"] + d_eg * d["c_eg"]
    # Full absolute reconstruction (for parity verification)
    mg = d["fixed_mg"] + mg_d + d["mg_init"]
    eg = d["fixed_eg"] + eg_d + d["eg_init"]
    damp = torch.where(d["rule50"] > 0, 1.0 - d["rule50"] / 199.0, torch.ones_like(d["rule50"]))
    tempo = torch.where(d["side"] == 0, 1.0, -1.0) * ew[0] * damp
    return mg * d["c_mg"] + eg * d["c_eg"] + tempo


def fit_k_grid(scores: np.ndarray, wdl: np.ndarray, k_lo=0.0015, k_hi=0.0100) -> tuple[float, float]:
    s = scores.astype(np.float64)
    y = wdl.astype(np.float64)
    best_k, best_m = 0.006, 1e9
    for k in np.linspace(k_lo, k_hi, 171):
        p = 1.0 / (1.0 + np.exp(-np.clip(k * s, -30.0, 30.0)))
        m = float(np.mean((p - y) ** 2))
        if m < best_m:
            best_m, best_k = m, float(k)
    for k in np.linspace(max(k_lo, best_k - 0.00015), min(k_hi, best_k + 0.00015), 31):
        p = 1.0 / (1.0 + np.exp(-np.clip(k * s, -30.0, 30.0)))
        m = float(np.mean((p - y) ** 2))
        if m < best_m:
            best_m, best_k = m, float(k)
    return best_k, best_m


def eval_wdl_gates(d: dict, ew_int: np.ndarray, ew_base_t: torch.Tensor, base_dyn_exact, k: float) -> dict:
    ew_t = torch.from_numpy(ew_int.astype(np.float32)).to(DEVICE)
    with torch.no_grad():
        cand = predict_white_score(d, ew_t, ew_base_t, base_dyn=base_dyn_exact,
                                   smooth_temp=0.0, exact_floor=True).cpu().numpy().astype(np.float64)
    base = d["base_hce"].cpu().numpy().astype(np.float64)
    y = d["wdl"].cpu().numpy().astype(np.float64)
    pb = 1.0 / (1.0 + np.exp(-np.clip(k * base, -30.0, 30.0)))
    pc = 1.0 / (1.0 + np.exp(-np.clip(k * cand, -30.0, 30.0)))
    eb = (pb - y) ** 2
    ec = (pc - y) ** 2
    diff = ec - eb
    ph, fl = d["phase"], d["flags"]
    buckets = {
        "ALL": np.ones(len(y), dtype=bool),
        "MG ph>=64": ph >= 64,
        "broad-EG": ph <= 64,
        "phase==0": ph == 0,
        "castling": (fl & 2) != 0,
    }
    out = {}
    worst_z = -1e9
    for bn, m in buckets.items():
        dm = float(diff[m].mean())
        se = float(diff[m].std(ddof=1) / math.sqrt(int(m.sum())))
        z = dm / max(se, 1e-12)
        out[bn] = (int(m.sum()), float(eb[m].mean()), float(ec[m].mean()), dm, z)
        if z > worst_z:
            worst_z = z
    std_r = float(np.std(cand) / max(np.std(base), 1e-6))
    return {"buckets": out, "all_z": out["ALL"][4], "all_dmse": out["ALL"][3], "mg_z": out["MG ph>=64"][4],
            "worst_z": worst_z, "std_ratio": std_r}


def build_ranking_pairs(rk: dict, val_frac: float = 0.12):
    """Build (i_better, j_worse, root_side_sgn, margin_prob) pairs from MultiPV=4 groups."""
    gids = rk["group_id"]
    nn = rk["nnue_srch"].cpu().numpy()
    rs = rk["root_side"]  # 0=W maximizes, 1=B minimizes white score
    # Group contiguous / matching group_ids
    groups: dict[int, list[int]] = {}
    for idx, gid in enumerate(gids):
        if gid >= 0:
            groups.setdefault(int(gid), []).append(idx)
    ugids = sorted(groups.keys())
    split = int(len(ugids) * (1.0 - val_frac))
    tr_gids, va_gids = ugids[:split], ugids[split:]

    def make_pairs(gid_list):
        ib, iw, sgn, gap = [], [], [], []
        top1_groups = []
        for g in gid_list:
            idxs = groups[g]
            if len(idxs) < 2:
                continue
            rside = int(rs[idxs[0]])
            s = 1.0 if rside == 0 else -1.0
            # Sort descending by root-side NNUE search score
            ordered = sorted(idxs, key=lambda ii: s * nn[ii], reverse=True)
            top1_groups.append((ordered, s))
            for a in range(len(ordered)):
                for b in range(a + 1, len(ordered)):
                    ia, ib_ = ordered[a], ordered[b]
                    sc_gap = s * (nn[ia] - nn[ib_])
                    if sc_gap >= 15.0:  # clear NNUE preference
                        ib.append(ia)
                        iw.append(ib_)
                        sgn.append(s)
                        gap.append(min(float(sc_gap), 400.0))
        return (
            torch.tensor(ib, dtype=torch.long, device=DEVICE),
            torch.tensor(iw, dtype=torch.long, device=DEVICE),
            torch.tensor(sgn, dtype=torch.float32, device=DEVICE),
            torch.tensor(gap, dtype=torch.float32, device=DEVICE),
            top1_groups,
        )

    return make_pairs(tr_gids), make_pairs(va_gids)


def eval_ranking_acc(rk: dict, ew_t: torch.Tensor, ew_base_t: torch.Tensor, base_dyn,
                     pairs_tuple) -> tuple[float, float]:
    ib, iw, sgn, gap, top1_groups = pairs_tuple
    with torch.no_grad():
        sc = predict_white_score(rk, ew_t, ew_base_t, base_dyn=base_dyn,
                                 smooth_temp=0.0, exact_floor=True)
        diff = sgn * (sc[ib] - sc[iw])
        pair_acc = float((diff > 0).float().mean().item())
        sc_np = sc.cpu().numpy()
        # Top-1 agreement with depth-10 Stage-2 NNUE on MultiPV=4!
        hits = 0
        for ordered, s in top1_groups:
            best_pred = max(ordered, key=lambda ii: s * sc_np[ii])
            if best_pred == ordered[0]:
                hits += 1
        top1_acc = hits / max(1, len(top1_groups))
    return pair_acc, top1_acc


def make_bounds(ew_base: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    lo = ew_base.astype(np.float32).copy()
    hi = ew_base.astype(np.float32).copy()
    # Safe, chess-sensible bounds around official v5b
    for idx in KS_IDS + THR_IDS + PASS_IDS:
        v = float(ew_base[idx])
        if idx in (19, 20):  # KD_OUT_{MG,EG}_NUM (141, 18096)
            lo[idx], hi[idx] = v * 0.50, v * 1.65
        elif idx == 21:      # EG_SAFETY_SCALE (110)
            lo[idx], hi[idx] = 50.0, 180.0
        elif idx == 11:      # KD_OFFSET (0)
            lo[idx], hi[idx] = -250.0, 250.0
        elif idx == 12:      # KD_THRESHOLD (64)
            lo[idx], hi[idx] = -50.0, 350.0
        elif idx in (1, 2, 3, 4, 9, 58):  # SAFE_CHECK, NO_QUEEN
            lo[idx], hi[idx] = max(0.0, v * 0.45), v * 1.65 + 50.0
        elif idx in (5, 6, 7, 8, 10, 54, 55, 56, 57):
            lo[idx], hi[idx] = max(0.0, v * 0.40), v * 1.75 + 25.0
        elif idx in (13, 14, 15):
            lo[idx], hi[idx] = 0.0, max(15.0, v * 2.0 + 3.0)
        elif idx in (18, 59):  # FLANK_ATTACKS_{MG,EG}
            lo[idx], hi[idx] = -25.0, 15.0
        elif idx in PASS_IDS:
            if idx == 31:    # PASS_DYN_OFF (-10)
                lo[idx], hi[idx] = -25.0, 5.0
            elif idx == 30:  # PASS_DYN_MULT (4)
                lo[idx], hi[idx] = 1.0, 10.0
            else:
                lo[idx], hi[idx] = 0.0, max(20.0, v * 2.0 + 6.0)
        else:  # THR_IDS (64..97): keep non-negative & bounded!
            lo[idx], hi[idx] = 0.0, max(35.0, v * 1.85 + 15.0)
    # SPACE_BONUS_DIVISOR (61): v5b=10 -> allow [5, 25], keep SPACE_SCALE_DIVISOR (62)=5 & THRESHOLD (60) fixed
    lo[61], hi[61] = 5.0, 25.0
    return lo, hi


def emit_candidate_header(base_header: Path, out_header: Path, ew_int: np.ndarray, label: str):
    txt = base_header.read_text(encoding="utf-8")
    rows = []
    for i in range(0, 128, 8):
        rows.append("    " + ", ".join(f"{int(ew_int[i + j]):5d}" for j in range(8)) + ",")
    new_block = "inline constexpr int32_t DEFAULT_EVAL_WEIGHTS[128] = {\n" + "\n".join(rows) + "\n};"
    patched, n = re.subn(
        r"inline constexpr int32_t DEFAULT_EVAL_WEIGHTS\[128\]\s*=\s*\{[^}]+\};",
        new_block, txt, count=1, flags=re.S
    )
    assert n == 1, "Failed to replace DEFAULT_EVAL_WEIGHTS"
    banner = f"// v9 Non-Linear Differentiable Autograd Candidate ({label}) on top of Official v5b\n"
    full = banner + patched
    out_header.write_bytes(full.replace("\r\n", "\n").encode("utf-8"))
    print(f"\nWrote v9 candidate header -> {out_header} ({len(full):,} bytes)", flush=True)


def run_train_config(
    name: str,
    active_ids: list[int],
    tr: dict,
    rk: dict,
    rk_tr_pairs,
    ew_base_np: np.ndarray,
    k_tr: float,
    k_srch: float,
    srch_lam: float,
    rank_lam: float,
    l2_scale: float,
    steps: int = 350,
    lr_rel: float = 0.04,
) -> tuple[np.ndarray, float]:
    t0 = time.time()
    ew_base_t = torch.from_numpy(ew_base_np.astype(np.float32)).to(DEVICE)
    lo_np, hi_np = make_bounds(ew_base_np)
    lo_t = torch.from_numpy(lo_np).to(DEVICE)
    hi_t = torch.from_numpy(hi_np).to(DEVICE)

    mask_np = np.zeros(128, dtype=np.float32)
    for idx in active_ids:
        mask_np[idx] = 1.0
    mask_t = torch.from_numpy(mask_np).to(DEVICE)

    # Characteristic scale per parameter so Adam step size is uniform across 18096 vs 3!
    scale_np = np.maximum(np.abs(ew_base_np.astype(np.float32)), 8.0)
    scale_t = torch.from_numpy(scale_np).to(DEVICE)

    # Optimize normalized delta z: ew = ew_base + z * scale * mask
    z = torch.zeros(128, dtype=torch.float32, device=DEVICE, requires_grad=True)
    opt = torch.optim.Adam([z], lr=lr_rel)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=lr_rel * 0.05)

    # Pre-compute smooth baseline dynamic terms for exact zero-offset residual!
    with torch.no_grad():
        tr_has_s = torch.from_numpy((tr["flags"] & 4) != 0).to(DEVICE)
        tr_srch_p = torch.sigmoid(k_srch * tr["nnue_srch"])
        tr_target = torch.where(tr_has_s, (1.0 - srch_lam) * tr["wdl"] + srch_lam * tr_srch_p, tr["wdl"])
        # Filter out extreme tactical spikes (>1000 cp NNUE) from search target
        ok_s = tr_has_s & (torch.abs(tr["nnue_srch"]) <= 1000.0)
        tr_target = torch.where(ok_s, tr_target, tr["wdl"])

    ib, iw, sgn, gap, _ = rk_tr_pairs
    pair_w = torch.clamp(gap / 100.0, 0.25, 2.5)  # weight larger NNUE preferences stronger

    for st in range(steps):
        # Anneal king-danger gate temperature from 40 -> 8 for clean gradient through threshold
        temp = 40.0 * ((0.2) ** (st / max(1, steps - 1)))
        with torch.no_grad():
            tr_base_d = forward_dynamic_modules(tr, ew_base_t, smooth_temp=temp, exact_floor=False)
            rk_base_d = forward_dynamic_modules(rk, ew_base_t, smooth_temp=temp, exact_floor=False) if rank_lam > 0 else None

        opt.zero_grad(set_to_none=True)
        ew_cur = torch.clamp(ew_base_t + z * scale_t * mask_t, lo_t, hi_t)
        pred_tr = predict_white_score(tr, ew_cur, ew_base_t, base_dyn=tr_base_d, smooth_temp=temp, exact_floor=False)
        p_tr = torch.sigmoid(k_tr * pred_tr)
        loss_val = torch.mean((p_tr - tr_target) ** 2)

        loss = loss_val
        if rank_lam > 0.0 and len(ib) > 0:
            pred_rk = predict_white_score(rk, ew_cur, ew_base_t, base_dyn=rk_base_d, smooth_temp=temp, exact_floor=False)
            diff_rk = sgn * (pred_rk[ib] - pred_rk[iw])
            # Pairwise logistic ranking loss scaled by NNUE score margin (100 cp temperature)
            loss_rk = torch.mean(pair_w * F.softplus(-diff_rk / 45.0))
            loss = loss + rank_lam * loss_rk

        # Relative L2 anchor to official v5b (prevents overfitting & keeps scale clean)
        loss = loss + l2_scale * torch.sum((z * mask_t) ** 2)

        loss.backward()
        opt.step()
        with torch.no_grad():
            ew_clamped = torch.clamp(ew_base_t + z * scale_t * mask_t, lo_t, hi_t)
            z.copy_((ew_clamped - ew_base_t) / scale_t * mask_t)
        sched.step()

    with torch.no_grad():
        ew_final = torch.clamp(ew_base_t + z * scale_t * mask_t, lo_t, hi_t).cpu().numpy()
    ew_int = np.rint(ew_final).astype(np.int32)
    return ew_int, time.time() - t0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", type=Path, required=True)
    ap.add_argument("--base-header", type=Path, default=Path("cpp_engine/src/hce_params_redesign.h"))
    ap.add_argument("--out-header", type=Path, default=Path("cpp_engine/src/hce_params_candidate.h"))
    ap.add_argument("--parity-only", action="store_true")
    ap.add_argument("--steps", type=int, default=350)
    args = ap.parse_args()

    ew_base_np = parse_base_ew(args.base_header)
    ew_base_t = torch.from_numpy(ew_base_np.astype(np.float32)).to(DEVICE)

    pgn = load_v9_gpu(args.data_dir / "v9_val_pgn.bin")
    # 1. Exact PyTorch-vs-C++ parity verification on ALL 470,665 val_pgn rows!
    with torch.no_grad():
        recon = predict_white_score(pgn, ew_base_t, ew_base_t, base_dyn=None,
                                    smooth_temp=0.0, exact_floor=True)
        diff = torch.abs(torch.round(recon) - pgn["base_hce"])
        mae = float(diff.mean().item())
        p99 = float(torch.quantile(diff, 0.99).item())
        gt2 = int((diff > 2).sum().item())
        max_d = int(diff.max().item())
    print(f"[PyTorch vs C++ Parity on 470k val_pgn] mae={mae:.3f} cp | p99={p99:.1f} cp | gt2={gt2}/{pgn['n']} ({100*gt2/pgn['n']:.3f}%) | max={max_d}")
    if args.parity_only:
        return

    ho = load_v9_gpu(args.data_dir / "v9_holdout.bin")
    zuri = load_v9_gpu(args.data_dir / "v9_val_zuri.bin")
    tr = load_v9_gpu(args.data_dir / "v9_train_leaves.bin")
    rk = load_v9_gpu(args.data_dir / "v9_rank_leaves.bin")

    rk_tr_pairs, rk_va_pairs = build_ranking_pairs(rk, val_frac=0.15)
    print(f"Ranking pairs: train={len(rk_tr_pairs[0]):,d} ({len(rk_tr_pairs[4]):,d} groups) | "
          f"val={len(rk_va_pairs[0]):,d} ({len(rk_va_pairs[4]):,d} groups)")

    # Pre-compute exact baseline dynamic terms for fast zero-offset validation
    with torch.no_grad():
        pgn_bd = forward_dynamic_modules(pgn, ew_base_t, 0.0, True)
        ho_bd = forward_dynamic_modules(ho, ew_base_t, 0.0, True)
        zuri_bd = forward_dynamic_modules(zuri, ew_base_t, 0.0, True)
        rk_bd = forward_dynamic_modules(rk, ew_base_t, 0.0, True)

    k_pgn, mse_pgn = fit_k_grid(pgn["base_hce"].cpu().numpy(), pgn["wdl"].cpu().numpy())
    k_ho, mse_ho = fit_k_grid(ho["base_hce"].cpu().numpy(), ho["wdl"].cpu().numpy())
    k_zuri, mse_zuri = fit_k_grid(zuri["base_hce"].cpu().numpy(), zuri["wdl"].cpu().numpy())
    k_tr, _ = fit_k_grid(tr["base_hce"].cpu().numpy(), tr["wdl"].cpu().numpy())
    smask = ((tr["flags"] & 4) != 0) & (np.abs(tr["nnue_srch"].cpu().numpy()) <= 1000)
    k_srch, _ = fit_k_grid(tr["nnue_srch"].cpu().numpy()[smask], tr["wdl"].cpu().numpy()[smask], 0.0010, 0.0060)

    base_pacc, base_t1 = eval_ranking_acc(rk, ew_base_t, ew_base_t, rk_bd, rk_va_pairs)
    print(f"\nOfficial v5b Baselines:")
    print(f"  val_pgn : K*={k_pgn:.5f} MSE={mse_pgn:.6f} | Holdout MSE={mse_ho:.6f} | val_zuri MSE={mse_zuri:.6f}")
    print(f"  Train   : K*={k_tr:.5f} | Deep 2000n S2-NNUE search K_srch={k_srch:.5f} (n={int(smask.sum()):,d})")
    print(f"  Ranking : Val PairAcc={base_pacc*100:.2f}% | Val Top1-NNUE-Agree={base_t1*100:.2f}%")

    # Also test NNUE-search correlation on held-out ranking val leaves
    all_ids = KS_IDS + THR_IDS + PASS_IDS + [61]
    ks_pass_sp = KS_IDS + PASS_IDS + [61]

    configs = [
        # (name, active_ids, srch_lam, rank_lam, l2_scale)
        ("v9_ks_only",       KS_IDS,      0.65, 0.0020, 8e-5),
        ("v9_thr_only",      THR_IDS,     0.65, 0.0020, 1.5e-4),
        ("v9_pass_only",     PASS_IDS,    0.65, 0.0010, 8e-5),
        ("v9_ks_pass_sp",    ks_pass_sp,  0.65, 0.0020, 8e-5),
        ("v9_all_srch_rk",   all_ids,     0.65, 0.0025, 1.2e-4),
        ("v9_all_strong_rk", all_ids,     0.55, 0.0060, 1.5e-4),
        ("v9_all_wdl_srch",  all_ids,     0.65, 0.0000, 1.0e-4),
        ("v9_all_reg",       all_ids,     0.60, 0.0025, 3.0e-4),
    ]

    print(f"\n=== v9 Differentiable Non-Linear Autograd + Move-Ranking Sweep ({args.steps} steps) ===", flush=True)
    results = []
    for cname, aids, slam, rlam, l2s in configs:
        ew_int, dt = run_train_config(cname, aids, tr, rk, rk_tr_pairs, ew_base_np,
                                      k_tr, k_srch, slam, rlam, l2s, steps=args.steps)
        chg = int(np.sum(ew_int != ew_base_np))
        g_pgn = eval_wdl_gates(pgn, ew_int, ew_base_t, pgn_bd, k_pgn)
        g_ho = eval_wdl_gates(ho, ew_int, ew_base_t, ho_bd, k_ho)
        g_zuri = eval_wdl_gates(zuri, ew_int, ew_base_t, zuri_bd, k_zuri)
        pacc, t1 = eval_ranking_acc(rk, torch.from_numpy(ew_int.astype(np.float32)).to(DEVICE),
                                    ew_base_t, rk_bd, rk_va_pairs)
        worst = max(g_pgn["worst_z"], g_ho["worst_z"], g_zuri["worst_z"])
        print(f"{cname:17s} ({dt:4.1f}s, chg={chg:2d}) | "
              f"PGN Z={g_pgn['all_z']:+6.2f} (MG={g_pgn['mg_z']:+6.2f}, d={g_pgn['all_dmse']:+.6f}, std={g_pgn['std_ratio']:.3f}x) | "
              f"HO Z={g_ho['all_z']:+6.2f} | ZURI Z={g_zuri['all_z']:+6.2f} | "
              f"RkPair={pacc*100:5.2f}% ({(pacc-base_pacc)*100:+5.2f}) Top1={t1*100:5.2f}% ({(t1-base_t1)*100:+5.2f}) | wZ={worst:+5.2f}",
              flush=True)
        results.append((cname, ew_int, g_pgn, g_ho, g_zuri, pacc, t1, worst))

    # Rank champion balancing real-game val_pgn + MG + Move-Ranking agreement + std stability
    def score_cand(r):
        _, _, gp, gh, gz, pa, t1, wz = r
        pen = max(0.0, abs(gp["std_ratio"] - 1.0) - 0.03) * 150.0 + max(0.0, wz - 2.5) * 3.0
        # Reward negative PGN/HO/ZURI Z AND positive Ranking Top1/PairAcc gain!
        return (gp["all_z"] + 0.35 * gp["mg_z"] + 0.20 * gz["all_z"] + 0.15 * gh["all_z"]
                - 350.0 * (pa - base_pacc) - 200.0 * (t1 - base_t1) + pen)

    champ = min(results, key=score_cand)
    cname, ew_int, g_pgn, g_ho, g_zuri, pacc, t1, worst = champ
    print(f"\n>>> CHAMPION: {cname} | PGN Z={g_pgn['all_z']:+.2f} (MG={g_pgn['mg_z']:+.2f}) | "
          f"RankPair={(pacc-base_pacc)*100:+.2f}% Top1={(t1-base_t1)*100:+.2f}% | std={g_pgn['std_ratio']:.3f}x")

    for title, g, k in [("val_pgn (470k)", g_pgn, k_pgn), ("Holdout (490k)", g_ho, k_ho), ("val_zuri (427k)", g_zuri, k_zuri)]:
        print(f"\n--- Pure-WDL Gate vs Official v5b: {title} @ K*={k:.5f} ---")
        for bn, (cnt, mb, mc, dm, z) in g["buckets"].items():
            print(f"  {bn:12s} (n={cnt:7,d}): v5b={mb:.6f} -> v9={mc:.6f} | dMSE={dm:+.6f} (Z={z:+6.2f})")

    print("\n=== Changed Non-Linear DEFAULT_EVAL_WEIGHTS (v5b -> v9) ===")
    for idx in sorted(set(KS_IDS + THR_IDS + PASS_IDS + SPACE_IDS)):
        if ew_int[idx] != ew_base_np[idx]:
            nm = EW_NAMES.get(idx, f"EW[{idx}]")
            print(f"  EW[{idx:2d}] {nm:20s}: {int(ew_base_np[idx]):6d} -> {int(ew_int[idx]):6d} ({int(ew_int[idx]-ew_base_np[idx]):+5d})")

    emit_candidate_header(args.base_header, args.out_header, ew_int, cname)


if __name__ == "__main__":
    main()
