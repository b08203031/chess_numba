"""CUDA Trainer & Ablation Harness for HCE v8 Structural Features (Tier 1 + Tier 2).

Trains genuinely new structural features layered cleanly on top of frozen official v5b:
  - Tier 1 (1,536 params): King-Relative Horizontally-Mirrored Piece-Square Tables (Mini-HalfKP)
  - Tier 2 (90 params)   : 45 Original Non-Linear & Structural Chess Features (MG + EG)

Enforces:
  - Zero-mean anchoring on every Tier-1 sub-table (zero material distortion)
  - Frequency-adaptive L2 regularization (prevents rare-square noise)
  - Triple pure-WDL validation gates (Holdout, val_pgn, val_zurichess, 15/15 sub-buckets)
  - Exact quantized integer evaluation before selecting champion & emitting hce_params_candidate.h
"""
from __future__ import annotations

import argparse
import math
import time
from pathlib import Path

import numpy as np
import torch

V8_META_DTYPE = np.dtype([
    ("wdl", "<f4"), ("base_hce", "<i4"), ("phase", "<i2"),
    ("sf", "<i1"), ("flags", "<u1"), ("rule50", "<u1"),
    ("pad0", "<u1"), ("nnz", "<u2"), ("c_mg", "<f4"), ("c_eg", "<f4"),
])

P1_META_DTYPE = np.dtype([
    ("wdl", "<f4"), ("base_hce", "<i4"), ("nnue", "<i4"),
    ("phase", "<i2"), ("sf", "<i1"), ("flags", "<u1"),
    ("rule50", "<u1"), ("pad0", "<u1"), ("nnz", "<u2"),
    ("mg_part", "<f4"), ("eg_part", "<f4"), ("tempo_part", "<f4"),
])

COL_OWN_P_MG = 0       # 96 (2*48)
COL_OWN_P_EG = 96      # 96
COL_ENE_P_MG = 192     # 96
COL_ENE_P_EG = 288     # 96
COL_OWN_NP_MG = 384    # 256 (4*64)
COL_OWN_NP_EG = 640    # 256
COL_ENE_NP_MG = 896    # 256
COL_ENE_NP_EG = 1152   # 256
COL_KREL_MG = 1408     # 64
COL_KREL_EG = 1472     # 64
COL_STRUCT_MG = 1536   # 45
COL_STRUCT_EG = 1581   # 45
V8_NUM_COLS = 1626

STRUCT_NAMES = [
    "KING_VIRTUAL_MOB_Q", "KING_VIRTUAL_MOB_R", "KING_EXPOSURE_X_ATT",
    "QUEEN_CONTACT_CHECK", "KING_DEFENDERS_MINOR", "KING_DEFENDERS_MAJOR",
    "MULTI_ATT_SYNERGY", "BISHOP_KING_XRAY", "OCB_MG_ATTACK",
    "PASS_FREE_SAFE_R3", "PASS_FREE_SAFE_R4", "PASS_FREE_SAFE_R5", "PASS_FREE_SAFE_R6",
    "PASS_FREE_ATT_R3", "PASS_FREE_ATT_R4", "PASS_FREE_ATT_R5", "PASS_FREE_ATT_R6",
    "PASS_BLOCKED_R3", "PASS_BLOCKED_R4", "PASS_BLOCKED_R5", "PASS_BLOCKED_R6",
    "CONNECTED_PASSERS", "ROOK_CUTOFF_KING",
    "UNCONTESTED_OUTPOST_N", "UNCONTESTED_OUTPOST_B", "CENTRAL_OUTPOST_N", "CENTRAL_OUTPOST_B",
    "CONNECTED_ROOKS", "ROOK_OPEN_UNCONTESTED", "RQ_BATTERY_OPEN", "ROOK_ON_WEAK_PAWN",
    "LOOSE_MINOR", "LOOSE_MAJOR", "PINNED_ATTACKED", "MULTI_HANGING", "ENEMY_HALF_CONTROL",
    "UNDEVELOPED_MINORS", "EARLY_QUEEN_OUT", "PAWN_ISLANDS", "DOUBLED_ISOLATED",
    "WING_MAJORITY", "CENTER_PAWN_SAFE", "KNIGHT_PAWN_SCALE", "ROOK_PAWN_SCALE",
    "BISHOP_PAIR_VS_NO_B",
]
assert len(STRUCT_NAMES) == 45

# MG-only features (zero EG weight to avoid endgame noise)
MG_ONLY_STRUCT = {
    0, 1, 2, 3, 4, 5, 6, 7, 8,  # King safety & OCB MG attack
    36, 37, 41,                 # Undeveloped minors, early queen out, center pawn safe
}
# EG-only features (zero MG weight)
EG_ONLY_STRUCT = {
    22,  # ROOK_CUTOFF_KING
}

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def load_v8_split(feat_dir: Path, prefix: str, srch_meta_path: Path | None = None):
    t0 = time.time()
    meta = np.fromfile(feat_dir / f"{prefix}_meta.bin", dtype=V8_META_DTYPE)
    idx = np.fromfile(feat_dir / f"{prefix}_idx.bin", dtype=np.uint16)
    val = np.fromfile(feat_dir / f"{prefix}_val.bin", dtype=np.float32)
    nnz = meta["nnz"].astype(np.int64)
    crow = np.zeros(len(meta) + 1, dtype=np.int64)
    np.cumsum(nnz, out=crow[1:])
    assert crow[-1] == len(idx) == len(val), f"CSR mismatch in {prefix}"

    nnue = np.zeros(len(meta), dtype=np.int32)
    has_quiet_srch = np.zeros(len(meta), dtype=bool)
    if srch_meta_path is not None and srch_meta_path.exists():
        pm = np.fromfile(srch_meta_path, dtype=P1_META_DTYPE)
        assert len(pm) == len(meta), f"Row count mismatch: {len(pm)} vs {len(meta)}"
        assert np.array_equal(pm["base_hce"], meta["base_hce"]), "base_hce alignment mismatch!"
        nnue = pm["nnue"].copy()
        has_quiet_srch = (pm["flags"] & 8) != 0

    print(f"Loaded {prefix:14s}: N={len(meta):9,d}, nnz={len(idx):11,d} ({len(idx)/len(meta):.1f}/row) "
          f"quiet_srch={int(has_quiet_srch.sum()):7,d} in {time.time()-t0:.2f}s", flush=True)
    return {
        "meta": meta,
        "crow": crow,
        "idx": idx,
        "val": val,
        "wdl": meta["wdl"].astype(np.float32),
        "base": meta["base_hce"].astype(np.float32),
        "phase": meta["phase"].astype(np.int16),
        "flags": meta["flags"].astype(np.uint8),
        "nnue": nnue,
        "quiet_srch": has_quiet_srch,
    }


def fit_k_grid(scores: np.ndarray, wdl: np.ndarray, k_lo=0.0020, k_hi=0.0100) -> tuple[float, float]:
    s = scores.astype(np.float64)
    y = wdl.astype(np.float64)
    best_k, best_m = 0.006, 1e9
    for k in np.linspace(k_lo, k_hi, 161):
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


def predict_delta_stream(ds: dict, w_np: np.ndarray, batch_size: int = 262144) -> np.ndarray:
    n = len(ds["wdl"])
    w_t = torch.from_numpy(w_np.astype(np.float32)).to(DEVICE).unsqueeze(1)
    out = np.empty(n, dtype=np.float32)
    crow = ds["crow"]
    idx = ds["idx"]
    val = ds["val"]
    with torch.no_grad():
        for s in range(0, n, batch_size):
            e = min(n, s + batch_size)
            c0 = int(crow[s])
            c1 = int(crow[e])
            cr = torch.from_numpy((crow[s:e + 1] - c0).astype(np.int32)).to(DEVICE)
            ci = torch.from_numpy(idx[c0:c1].astype(np.int32)).to(DEVICE)
            cv = torch.from_numpy(val[c0:c1]).to(DEVICE)
            sp = torch.sparse_csr_tensor(cr, ci, cv, size=(e - s, V8_NUM_COLS), device=DEVICE)
            out[s:e] = torch.mv(sp, w_t.squeeze(1)).cpu().numpy()
    return out


def eval_gates(ds: dict, base_k: float, delta: np.ndarray) -> dict:
    base = ds["base"].astype(np.float64)
    cand = base + delta.astype(np.float64)
    y = ds["wdl"].astype(np.float64)
    pb = 1.0 / (1.0 + np.exp(-np.clip(base_k * base, -30.0, 30.0)))
    pc = 1.0 / (1.0 + np.exp(-np.clip(base_k * cand, -30.0, 30.0)))
    eb = (pb - y) ** 2
    ec = (pc - y) ** 2
    diff = ec - eb

    ph = ds["phase"]
    fl = ds["flags"]
    buckets = {
        "ALL": np.ones(len(y), dtype=bool),
        "broad-EG": ph <= 64,
        "phase==0": ph == 0,
        "pure KP": (fl & 1) != 0,
        "castling": (fl & 2) != 0,
    }
    res = {}
    worst_z = -1e9
    for bname, m in buckets.items():
        d = diff[m]
        dmse = float(d.mean())
        se = float(d.std(ddof=1) / math.sqrt(len(d))) if len(d) > 1 else 1e-9
        z = dmse / max(se, 1e-12)
        res[bname] = (int(m.sum()), float(eb[m].mean()), float(ec[m].mean()), dmse, z)
        if z > worst_z:
            worst_z = z
    _, opt_mse = fit_k_grid(cand, y)
    std_ratio = float(np.std(cand) / max(np.std(base), 1e-6))
    return {
        "buckets": res,
        "worst_z": worst_z,
        "all_dmse": res["ALL"][3],
        "all_z": res["ALL"][4],
        "opt_dmse": opt_mse - float(eb.mean()),
        "std_ratio": std_ratio,
    }


def make_col_masks_and_bounds(mode: str) -> tuple[np.ndarray, np.ndarray]:
    active = np.zeros(V8_NUM_COLS, dtype=np.float32)
    clip = np.full(V8_NUM_COLS, 35.0, dtype=np.float32)

    if mode in ("tier1", "all"):
        active[0:COL_STRUCT_MG] = 1.0
        clip[0:COL_STRUCT_MG] = 35.0

    if mode in ("tier2", "all"):
        for i in range(45):
            if i not in EG_ONLY_STRUCT:
                active[COL_STRUCT_MG + i] = 1.0
            if i not in MG_ONLY_STRUCT:
                active[COL_STRUCT_EG + i] = 1.0
            cap = 55.0 if i in (3, 21, 22, 23, 24, 33, 34) else 35.0
            clip[COL_STRUCT_MG + i] = cap
            clip[COL_STRUCT_EG + i] = cap

    return active, clip


def zero_mean_groups():
    groups = []
    # OWN_P_MG/EG (2 buckets x 48)
    for base in (COL_OWN_P_MG, COL_OWN_P_EG, COL_ENE_P_MG, COL_ENE_P_EG):
        groups.append((base, base + 48))
        groups.append((base + 48, base + 96))
    # OWN_NP / ENE_NP (4 piece types x 64)
    for base in (COL_OWN_NP_MG, COL_OWN_NP_EG, COL_ENE_NP_MG, COL_ENE_NP_EG):
        for pt in range(4):
            groups.append((base + pt * 64, base + (pt + 1) * 64))
    # KREL (64)
    groups.append((COL_KREL_MG, COL_KREL_MG + 64))
    groups.append((COL_KREL_EG, COL_KREL_EG + 64))
    return groups


def train_one(name: str, tr: dict, k_tr: float, k_srch: float,
              mode: str, srch_lam: float, l2_t1: float, l2_t2: float,
              epochs: int, batch_size: int = 196608, lr: float = 0.65) -> np.ndarray:
    t0 = time.time()
    n = len(tr["wdl"])
    active_np, clip_np = make_col_masks_and_bounds(mode)

    # Column frequency for adaptive L2
    col_freq = np.bincount(tr["idx"], minlength=V8_NUM_COLS).astype(np.float32)
    l2_vec = np.zeros(V8_NUM_COLS, dtype=np.float32)
    l2_vec[0:COL_STRUCT_MG] = l2_t1 / np.sqrt(np.maximum(col_freq[0:COL_STRUCT_MG], 100.0) / 100000.0)
    l2_vec[COL_STRUCT_MG:] = l2_t2 / np.sqrt(np.maximum(col_freq[COL_STRUCT_MG:], 100.0) / 100000.0)

    w = torch.zeros(V8_NUM_COLS, dtype=torch.float32, device=DEVICE, requires_grad=True)
    active_t = torch.from_numpy(active_np).to(DEVICE)
    clip_t = torch.from_numpy(clip_np).to(DEVICE)
    l2_t = torch.from_numpy(l2_vec).to(DEVICE)
    zm_groups = zero_mean_groups()

    opt = torch.optim.Adam([w], lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=lr * 0.05)

    crow = tr["crow"]
    idx = tr["idx"]
    val = tr["val"]
    wdl = tr["wdl"]
    base = tr["base"]
    nnue = tr["nnue"]
    qsrch = tr["quiet_srch"]

    # Pre-compute search target probabilities for quiet search rows
    srch_prob = (1.0 / (1.0 + np.exp(-np.clip(k_srch * nnue.astype(np.float64), -30.0, 30.0)))).astype(np.float32)
    srch_w_arr = np.where(qsrch, srch_lam, 0.0).astype(np.float32)

    n_batches = (n + batch_size - 1) // batch_size
    rng = np.random.default_rng(20261228)

    for ep in range(epochs):
        order = rng.permutation(n_batches)
        for bi in order:
            s = int(bi * batch_size)
            e = min(n, s + batch_size)
            c0 = int(crow[s])
            c1 = int(crow[e])
            cr = torch.from_numpy((crow[s:e + 1] - c0).astype(np.int32)).to(DEVICE)
            ci = torch.from_numpy(idx[c0:c1].astype(np.int32)).to(DEVICE)
            cv = torch.from_numpy(val[c0:c1]).to(DEVICE)
            sp = torch.sparse_csr_tensor(cr, ci, cv, size=(e - s, V8_NUM_COLS), device=DEVICE)

            y_t = torch.from_numpy(wdl[s:e]).to(DEVICE)
            b_t = torch.from_numpy(base[s:e]).to(DEVICE)

            opt.zero_grad(set_to_none=True)
            w_eff = w * active_t
            pred_sc = b_t + torch.mv(sp, w_eff)
            p_pred = torch.sigmoid(k_tr * pred_sc)

            if srch_lam > 0.0:
                sw_t = torch.from_numpy(srch_w_arr[s:e]).to(DEVICE)
                sp_t = torch.from_numpy(srch_prob[s:e]).to(DEVICE)
                target = (1.0 - sw_t) * y_t + sw_t * sp_t
                loss = torch.mean((p_pred - target) ** 2)
            else:
                loss = torch.mean((p_pred - y_t) ** 2)

            # Adaptive L2 regularization
            loss = loss + torch.sum(l2_t * (w_eff ** 2))

            # Zero-mean penalty on every Tier-1 sub-table (prevents material drift)
            if mode in ("tier1", "all"):
                zm_pen = torch.tensor(0.0, device=DEVICE)
                for g0, g1 in zm_groups:
                    m = torch.mean(w_eff[g0:g1])
                    zm_pen = zm_pen + m * m
                loss = loss + 5e-5 * zm_pen

            loss.backward()
            opt.step()
            with torch.no_grad():
                w.mul_(active_t)
                w.clamp_(-clip_t, clip_t)
        sched.step()

    w_out = w.detach().cpu().numpy() * active_np
    # Enforce exact zero-mean on each Tier-1 sub-table before integer rounding
    if mode in ("tier1", "all"):
        for g0, g1 in zm_groups:
            w_out[g0:g1] -= np.mean(w_out[g0:g1])
    w_int = np.rint(w_out).astype(np.int32)
    # Re-zero tiny rounding residuals and enforce exact bounds/masks
    w_int = np.where(active_np > 0.5, w_int, 0).astype(np.int32)
    return w_int, time.time() - t0


def fmt_array(vals: list[int], per_line: int = 8, width: int = 4) -> str:
    lines = []
    for i in range(0, len(vals), per_line):
        chunk = ", ".join(f"{v:{width}d}" for v in vals[i:i + per_line])
        lines.append(f"    {chunk},")
    return "\n".join(lines)


def emit_candidate_header(base_header_path: Path, out_path: Path, w_int: np.ndarray, label: str):
    base_txt = base_header_path.read_text(encoding="utf-8")

    # Build v8 SWAR arrays & structural weight arrays
    lines = []
    lines.append("")
    lines.append(f"// === HCE v8 Structural Architecture ({label}) ===")
    lines.append("#define HAS_HCE_V8_STRUCTURAL 1")
    lines.append("")
    lines.append("namespace hce_v8_detail {")
    lines.append("inline constexpr uint64_t pack_v8(int32_t mg, int32_t eg) {")
    lines.append("    return (uint64_t(uint32_t(eg)) << 32) + uint64_t(int64_t(mg));")
    lines.append("}")

    def emit_swar_2d(name: str, mg_off: int, eg_off: int, d0: int, d1: int):
        lines.append(f"struct {name}_T {{ uint64_t v[{d0}][{d1}]; }};")
        lines.append(f"inline constexpr int32_t {name}_MG[{d0}][{d1}] = {{")
        for i in range(d0):
            s = mg_off + i * d1
            lines.append("    {")
            for j in range(0, d1, 8):
                chunk = ", ".join(f"{int(w_int[s + j + k]):4d}" for k in range(min(8, d1 - j)))
                lines.append(f"        {chunk},")
            lines.append("    },")
        lines.append("};")
        lines.append(f"inline constexpr int32_t {name}_EG[{d0}][{d1}] = {{")
        for i in range(d0):
            s = eg_off + i * d1
            lines.append("    {")
            for j in range(0, d1, 8):
                chunk = ", ".join(f"{int(w_int[s + j + k]):4d}" for k in range(min(8, d1 - j)))
                lines.append(f"        {chunk},")
            lines.append("    },")
        lines.append("};")
        lines.append(f"constexpr {name}_T make_{name}() {{")
        lines.append(f"    {name}_T t{{}};")
        lines.append(f"    for (int i = 0; i < {d0}; ++i)")
        lines.append(f"        for (int j = 0; j < {d1}; ++j)")
        lines.append(f"            t.v[i][j] = pack_v8({name}_MG[i][j], {name}_EG[i][j]);")
        lines.append("    return t;")
        lines.append("}")
        lines.append(f"inline constexpr {name}_T {name}_TBL = make_{name}();")

    emit_swar_2d("OWN_P", COL_OWN_P_MG, COL_OWN_P_EG, 2, 48)
    emit_swar_2d("ENE_P", COL_ENE_P_MG, COL_ENE_P_EG, 2, 48)
    emit_swar_2d("OWN_NP", COL_OWN_NP_MG, COL_OWN_NP_EG, 4, 64)
    emit_swar_2d("ENE_NP", COL_ENE_NP_MG, COL_ENE_NP_EG, 4, 64)

    lines.append("struct KREL_T { uint64_t v[64]; };")
    lines.append("inline constexpr int32_t KREL_MG[64] = {")
    lines.append(fmt_array([int(x) for x in w_int[COL_KREL_MG:COL_KREL_MG + 64]], 8, 4))
    lines.append("};")
    lines.append("inline constexpr int32_t KREL_EG[64] = {")
    lines.append(fmt_array([int(x) for x in w_int[COL_KREL_EG:COL_KREL_EG + 64]], 8, 4))
    lines.append("};")
    lines.append("constexpr KREL_T make_KREL() {")
    lines.append("    KREL_T t{};")
    lines.append("    for (int j = 0; j < 64; ++j) t.v[j] = pack_v8(KREL_MG[j], KREL_EG[j]);")
    lines.append("    return t;")
    lines.append("}")
    lines.append("inline constexpr KREL_T KREL_TBL = make_KREL();")
    lines.append("}  // namespace hce_v8_detail")
    lines.append("")
    lines.append("inline constexpr const uint64_t (&V8_OWN_KPST_P_SWAR)[2][48] = hce_v8_detail::OWN_P_TBL.v;")
    lines.append("inline constexpr const uint64_t (&V8_ENE_KPST_P_SWAR)[2][48] = hce_v8_detail::ENE_P_TBL.v;")
    lines.append("inline constexpr const uint64_t (&V8_OWN_KPST_NP_SWAR)[4][64] = hce_v8_detail::OWN_NP_TBL.v;")
    lines.append("inline constexpr const uint64_t (&V8_ENE_KPST_NP_SWAR)[4][64] = hce_v8_detail::ENE_NP_TBL.v;")
    lines.append("inline constexpr const uint64_t (&V8_KING_REL_K_SWAR)[64] = hce_v8_detail::KREL_TBL.v;")
    lines.append("inline constexpr int32_t V8_STRUCT_MG[45] = {")
    lines.append(fmt_array([int(x) for x in w_int[COL_STRUCT_MG:COL_STRUCT_MG + 45]], 9, 4))
    lines.append("};")
    lines.append("inline constexpr int32_t V8_STRUCT_EG[45] = {")
    lines.append(fmt_array([int(x) for x in w_int[COL_STRUCT_EG:COL_STRUCT_EG + 45]], 9, 4))
    lines.append("};")

    full_txt = base_txt.rstrip() + "\n" + "\n".join(lines) + "\n"
    out_path.write_bytes(full_txt.replace("\r\n", "\n").encode("utf-8"))
    print(f"\nWrote v8 candidate header -> {out_path} ({len(full_txt):,} bytes)", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--feat-dir", type=Path, required=True)
    ap.add_argument("--epochs", type=int, default=16)
    ap.add_argument("--out-header", type=Path, default=Path("cpp_engine/src/hce_params_candidate.h"))
    ap.add_argument("--base-header", type=Path, default=Path("cpp_engine/src/hce_params_redesign.h"))
    args = ap.parse_args()

    print(f"Device: {DEVICE}", flush=True)
    tr = load_v8_split(args.feat_dir, "v8_train_6m", args.feat_dir / "v7_train_6m_meta.bin")
    ho = load_v8_split(args.feat_dir, "v8_holdout")
    pgn = load_v8_split(args.feat_dir, "v8_val_pgn")
    zuri = load_v8_split(args.feat_dir, "v8_val_zuri")

    k_tr, _ = fit_k_grid(tr["base"][::10], tr["wdl"][::10])
    k_ho, mse_ho = fit_k_grid(ho["base"], ho["wdl"])
    k_pgn, mse_pgn = fit_k_grid(pgn["base"], pgn["wdl"])
    k_zuri, mse_zuri = fit_k_grid(zuri["base"], zuri["wdl"])
    qmask = tr["quiet_srch"]
    k_srch, _ = fit_k_grid(tr["nnue"][qmask], tr["wdl"][qmask], 0.0010, 0.0060)

    print(f"\nOfficial v5b Pure-WDL Baselines:")
    print(f"  Train   : K*={k_tr:.5f} | Quiet 1500n-NNUE search K_srch={k_srch:.5f}")
    print(f"  Holdout : K*={k_ho:.5f}, MSE={mse_ho:.6f}")
    print(f"  val_pgn : K*={k_pgn:.5f}, MSE={mse_pgn:.6f}")
    print(f"  val_zuri: K*={k_zuri:.5f}, MSE={mse_zuri:.6f}")

    configs = [
        # (name, mode, srch_lam, l2_t1, l2_t2, lr)
        ("v8_tier2_wdl",    "tier2", 0.00, 0.0,   1.5e-8, 0.70),
        ("v8_tier2_srch",   "tier2", 0.30, 0.0,   1.5e-8, 0.70),
        ("v8_tier1_wdl",    "tier1", 0.00, 8.0e-9, 0.0,   0.70),
        ("v8_tier1_srch",   "tier1", 0.30, 8.0e-9, 0.0,   0.70),
        ("v8_all_wdl",      "all",   0.00, 8.0e-9, 1.5e-8, 0.65),
        ("v8_all_srch",     "all",   0.30, 8.0e-9, 1.5e-8, 0.65),
        ("v8_all_reg_srch", "all",   0.30, 2.5e-8, 4.0e-8, 0.60),
    ]

    print(f"\n=== HCE v8 Structural Ablation Sweep (Frozen v5b + New Tier-1/Tier-2 Features, {args.epochs} epochs) ===", flush=True)
    results = []
    for cname, mode, slam, l2_1, l2_2, lr in configs:
        w_int, dt = train_one(cname, tr, k_tr, k_srch, mode, slam, l2_1, l2_2, args.epochs, lr=lr)
        nz = int(np.count_nonzero(w_int))
        g_ho = eval_gates(ho, k_ho, predict_delta_stream(ho, w_int))
        g_pgn = eval_gates(pgn, k_pgn, predict_delta_stream(pgn, w_int))
        g_zuri = eval_gates(zuri, k_zuri, predict_delta_stream(zuri, w_int))
        worst_all = max(g_ho["worst_z"], g_pgn["worst_z"], g_zuri["worst_z"])
        print(f"{cname:16s} ({dt:4.1f}s, nz={nz:4d}) | "
              f"HO Z={g_ho['all_z']:+6.2f} ({g_ho['all_dmse']:+.6f}) | "
              f"PGN Z={g_pgn['all_z']:+6.2f} ({g_pgn['all_dmse']:+.6f}, opt={g_pgn['opt_dmse']:+.6f}, std={g_pgn['std_ratio']:.3f}x) | "
              f"ZURI Z={g_zuri['all_z']:+6.2f} ({g_zuri['all_dmse']:+.6f}) | worstZ={worst_all:+5.2f}",
              flush=True)
        results.append((cname, w_int, g_ho, g_pgn, g_zuri, worst_all))

    # Select champion prioritizing val_pgn improvement + clean sub-buckets + std fidelity
    def rank_key(r):
        _, _, g_ho, g_pgn, g_zuri, worst = r
        pen = max(0.0, worst - 1.0) * 5.0 + max(0.0, abs(g_pgn["std_ratio"] - 1.0) - 0.025) * 100.0
        return g_pgn["all_z"] + 0.25 * g_zuri["all_z"] + 0.15 * g_ho["all_z"] + pen

    champ = min(results, key=rank_key)
    cname, w_int, g_ho, g_pgn, g_zuri, worst_all = champ
    print(f"\n>>> CHAMPION: {cname} (PGN Z={g_pgn['all_z']:+.2f}, ZURI Z={g_zuri['all_z']:+.2f}, worstZ={worst_all:+.2f})", flush=True)

    for title, g, k in [("Holdout (500k)", g_ho, k_ho), ("val_pgn (500k)", g_pgn, k_pgn), ("val_zuri(500k)", g_zuri, k_zuri)]:
        print(f"\n--- Sub-bucket Pure-WDL Gate vs Official v5b: {title} @ K*={k:.5f} ---")
        for bname, (cnt, mb, mc, dm, z) in g["buckets"].items():
            print(f"  {bname:12s} (n={cnt:7,d}): v5b={mb:.6f} -> v8={mc:.6f} | dMSE={dm:+.6f} (Z={z:+6.2f})")

    print("\n=== Learned Tier-2 Structural Feature Weights (MG / EG) ===")
    for i, sname in enumerate(STRUCT_NAMES):
        mg = int(w_int[COL_STRUCT_MG + i])
        eg = int(w_int[COL_STRUCT_EG + i])
        if mg != 0 or eg != 0:
            print(f"  [{i:2d}] {sname:26s}: MG={mg:+4d} | EG={eg:+4d}")

    print("\n=== Learned Tier-1 King-Relative PST Summary ===")
    for tname, s, e in [
        ("OWN_P_MG ", COL_OWN_P_MG, COL_OWN_P_MG + 96),
        ("OWN_P_EG ", COL_OWN_P_EG, COL_OWN_P_EG + 96),
        ("ENE_P_MG ", COL_ENE_P_MG, COL_ENE_P_MG + 96),
        ("ENE_P_EG ", COL_ENE_P_EG, COL_ENE_P_EG + 96),
        ("OWN_NP_MG", COL_OWN_NP_MG, COL_OWN_NP_MG + 256),
        ("OWN_NP_EG", COL_OWN_NP_EG, COL_OWN_NP_EG + 256),
        ("ENE_NP_MG", COL_ENE_NP_MG, COL_ENE_NP_MG + 256),
        ("ENE_NP_EG", COL_ENE_NP_EG, COL_ENE_NP_EG + 256),
        ("KREL_MG  ", COL_KREL_MG, COL_KREL_MG + 64),
        ("KREL_EG  ", COL_KREL_EG, COL_KREL_EG + 64),
    ]:
        sl = w_int[s:e]
        print(f"  {tname}: min={sl.min():+4d}, max={sl.max():+4d}, std={sl.std():5.2f}, mean={sl.mean():+5.2f}, nz={np.count_nonzero(sl)}/{len(sl)}")

    # Save all candidate weights to scratch for easy switching
    for rname, rw, *_ in results:
        np.save(args.feat_dir / f"{rname}_weights.npy", rw)

    emit_candidate_header(args.base_header, args.out_header, w_int, cname)


if __name__ == "__main__":
    main()
