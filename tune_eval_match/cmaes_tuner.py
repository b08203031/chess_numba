#!/usr/bin/env python3
"""Active Mirrored CRN CMA-ES Tuner for Strongly-Coupled Non-Linear HCE Blocks (e.g. KING_DANGER).

Why CMA-ES for KING_DANGER (22 dims) instead of vanilla SPSA?
  `KING_DANGER_THRESHOLD`, `KING_DANGER_OFFSET`, `KING_DANGER_OUT_MG_NUM`,
  `KING_DANGER_OUT_EG_NUM`, `KING_ATTACK_WEIGHT_*`, `SAFE_CHECK_*`, and
  `KING_FLANK_*` form a strongly coupled quadratic ReLU(danger - thr)^2 valley.
  Active CMA-ES learns the full d x d covariance matrix C (capturing negative
  trade-off correlations directly) and adapts step size sigma via CSA.

Chess-specific SOTA variance-reduction features built-in:
  1. Pure NumPy Hansen (2016) Active CMA-ES (`aCMA-ES`) with rank-1 + rank-mu +
     negative active weights (zero external `pycma` dependency!).
  2. Mirrored Sampling (`+-z_k` antithetic pairs) for 2x variance reduction.
  3. Common Random Numbers (CRN) `vs_mean` evaluation: every candidate x_i in
     generation g plays P color-swapped pairs (2P games) against the exact
     current distribution mean m on the IDENTICAL P fresh openings, cancelling
     opening bias across candidates!
  4. Normalized box-constrained coordinates (`u_i = (theta_i - theta0_i) / c_i`)
     with soft boundary penalty & unbiased stochastic integer rounding.
  5. Direct persistent C++ `match-worker` pool (`CppWorkerPool`, 0 Python GIL,
     0 recompile, compatible with any compiled v11/v12/v5b binary).
  6. Periodic L2 SPRT validation gate against the initial baseline on disjoint
     L2 openings, full atomic JSON checkpoint / `--resume`, JSONL live log, and
     direct `--export-header` C++ header patching.

Example:
  python -u tune_eval_match/cmaes_tuner.py ^
    --block king_danger_core ^
    --cpp-exe cpp_engine/chess_cpp_v11_kb_lam80_pgo.exe ^
    --base-header cpp_engine/src/v11_headers/hce_params_v11_kb_lam80.h ^
    --export-header cpp_engine/src/hce_params_cma_king.h ^
    --nodes 20000 --popsize 16 --pairs-per-cand 12 --generations 60 -c 12 ^
    --l2-every 10 --l2-nodes 60000 --l2-games 400 --l2-sprt 0,5
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import math
import os
import random
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from cpp_engine.tools.cpp_match_backend import (  # noqa: E402
    CppWorkerPool,
    format_overrides,
    resolve_cpp_exe,
)
from tune_eval_match.eval_weights import EVAL_PARAM_INDEX  # noqa: E402
from tune_eval_match.header_sync import (  # noqa: E402
    default_cpp_header,
    export_patched_header,
    format_ew_diff,
    load_openings_epd,
    resolve_default_openings_path,
)
from tune_eval_match.param_config import (  # noqa: E402
    BLOCKS,
    bounds,
    default_params,
    param_names,
    select_custom_params,
    set_active_block,
    step_c,
)
from tune_eval_match.sota_spsa import stochastic_round_clipped  # noqa: E402
from tune_search.stats import (  # noqa: E402
    elo_estimate,
    merge_penta,
    sprt_bounds,
    sprt_decision,
    sprt_llr,
)


def _save_json(path: Path, obj: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8", newline="\n") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False)
    tmp.replace(path)


def _append_jsonl(path: Path, record: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n")
        f.flush()


class ActiveMirroredCMAES:
    """Hansen (2016) Active CMA-ES with Mirrored Sampling in normalized box coordinates.

    Operates in normalized space u_i = (theta_i - theta0_i) / scale_i where
    scale_i = step_c(name) (so sigma=1.0 corresponds to 1 standard tuning step).
    Minimizes objective f(u) = -(win_rate_vs_mean - 0.5) + boundary_penalty(u).
    """

    def __init__(
        self,
        param_names_seq: list[str],
        initial_params: dict[str, float],
        *,
        bounds_map: dict[str, tuple[float, float]],
        scale_map: dict[str, float],
        popsize: int = 0,
        sigma0: float = 1.25,
        sigma_min: float = 0.20,
        sigma_max: float = 4.0,
        cm: float = 0.60,
        active_cov: bool = True,
        mirrored: bool = True,
        seed: int = 20261231,
    ) -> None:
        self.param_names = list(param_names_seq)
        self.d = len(self.param_names)
        if self.d < 2:
            raise ValueError("CMA-ES requires at least 2 parameters")

        self.theta0 = np.array([float(initial_params[n]) for n in self.param_names], dtype=np.float64)
        self.scales = np.array([max(1e-6, float(scale_map[n])) for n in self.param_names], dtype=np.float64)
        self.lo_phys = np.array([float(bounds_map[n][0]) for n in self.param_names], dtype=np.float64)
        self.hi_phys = np.array([float(bounds_map[n][1]) for n in self.param_names], dtype=np.float64)
        self.lo_u = (self.lo_phys - self.theta0) / self.scales
        self.hi_u = (self.hi_phys - self.theta0) / self.scales

        # Standard Hansen (2016) population size (forced even when mirrored=True)
        lam = int(popsize) if int(popsize) > 0 else int(4 + math.floor(3.0 * math.log(self.d)))
        lam = max(6, lam)
        if mirrored and lam % 2 != 0:
            lam += 1
        self.lam = lam
        self.mu = self.lam // 2
        self.active_cov = bool(active_cov)
        self.mirrored = bool(mirrored)
        self.sigma_min = float(sigma_min)
        self.sigma_max = float(sigma_max)
        self.cm = float(max(0.1, min(1.0, cm)))

        # Recombination weights (Hansen 2016 Table 1, positive + active negative)
        raw_w = np.array(
            [math.log(0.5 * (self.lam + 1.0)) - math.log(i + 1.0) for i in range(self.lam)],
            dtype=np.float64,
        )
        pos_mask = np.arange(self.lam) < self.mu
        w_pos = raw_w[pos_mask]
        w_pos /= np.sum(w_pos)
        self.mu_eff = float(1.0 / np.sum(w_pos * w_pos))

        w_neg = raw_w[~pos_mask]
        # Negative weights sum to -1 before scaling by alpha_cov_neg
        if np.sum(np.abs(w_neg)) > 0:
            w_neg = w_neg / np.sum(np.abs(w_neg))
        mu_eff_neg = float((np.sum(w_neg) ** 2) / np.sum(w_neg * w_neg)) if np.any(w_neg != 0) else 1.0

        # Strategy parameters (Hansen 2016 Tutorial, Section 4)
        n = float(self.d)
        self.cc = (4.0 + self.mu_eff / n) / (n + 4.0 + 2.0 * self.mu_eff / n)
        self.cs = (self.mu_eff + 2.0) / (n + self.mu_eff + 5.0)
        # Slight extra damping for noisy chess fitness (+0.35 on d_sigma)
        self.damps = 1.35 + 2.0 * max(0.0, math.sqrt((self.mu_eff - 1.0) / (n + 1.0)) - 1.0) + self.cs
        self.c1 = 2.0 / ((n + 1.3) ** 2 + self.mu_eff)
        self.cmu = min(
            1.0 - self.c1,
            2.0 * (self.mu_eff - 2.0 + 1.0 / self.mu_eff) / ((n + 2.0) ** 2 + self.mu_eff),
        )
        self.chi_n = math.sqrt(n) * (1.0 - 1.0 / (4.0 * n) + 1.0 / (21.0 * n * n))

        # Active negative weight scaling (positive-definiteness guaranteed)
        alpha_mu_neg = 1.0 + self.c1 / max(1e-12, self.cmu)
        alpha_mueff_neg = 1.0 + (2.0 * mu_eff_neg) / (self.mu_eff + 2.0)
        alpha_posdef_neg = (1.0 - self.c1 - self.cmu) / max(1e-12, n * self.cmu)
        neg_scale = min(alpha_mu_neg, alpha_mueff_neg, alpha_posdef_neg) if self.active_cov else 0.0

        self.weights = np.zeros(self.lam, dtype=np.float64)
        self.weights[: self.mu] = w_pos
        self.weights[self.mu :] = neg_scale * w_neg

        # Dynamic state in normalized space
        self.mean = np.zeros(self.d, dtype=np.float64)
        self.sigma = float(sigma0)
        self.pc = np.zeros(self.d, dtype=np.float64)
        self.ps = np.zeros(self.d, dtype=np.float64)
        self.C = np.eye(self.d, dtype=np.float64)
        self.B = np.eye(self.d, dtype=np.float64)
        self.D = np.ones(self.d, dtype=np.float64)
        self.generation = 0
        self.total_evals = 0
        self.np_rng = np.random.default_rng(int(seed))
        self.py_rng = random.Random(int(seed) ^ 0x5A5A5A5A)

    def _update_eigen(self) -> None:
        self.C = 0.5 * (self.C + self.C.T)
        eigvals, eigvecs = np.linalg.eigh(self.C)
        # Guard numerical condition number (max cond ~ 1e6)
        eigvals = np.maximum(eigvals, 1e-8)
        max_ev = float(np.max(eigvals))
        eigvals = np.maximum(eigvals, max_ev * 1e-6)
        self.D = np.sqrt(eigvals)
        self.B = eigvecs
        self.C = (self.B * eigvals) @ self.B.T
        self.C = 0.5 * (self.C + self.C.T)

    def u_to_phys_float(self, u: np.ndarray) -> dict[str, float]:
        phys = np.clip(self.theta0 + u * self.scales, self.lo_phys, self.hi_phys)
        return {n: float(phys[i]) for i, n in enumerate(self.param_names)}

    def u_to_phys_int(self, u: np.ndarray, *, stochastic: bool = False) -> dict[str, int]:
        phys = self.theta0 + u * self.scales
        out: dict[str, int] = {}
        for i, n in enumerate(self.param_names):
            lo, hi = float(self.lo_phys[i]), float(self.hi_phys[i])
            if stochastic:
                out[n] = stochastic_round_clipped(float(phys[i]), lo, hi, self.py_rng)
            else:
                iv = int(round(max(lo, min(hi, float(phys[i])))))
                out[n] = int(max(int(math.ceil(lo)), min(int(math.floor(hi)), iv)))
        return out

    def mean_params_int(self) -> dict[str, int]:
        return self.u_to_phys_int(self.mean, stochastic=False)

    def mean_params_float(self) -> dict[str, float]:
        return self.u_to_phys_float(self.mean)

    def ask(self) -> list[dict]:
        """Sample lambda candidate solutions (mirrored +-z_k pairs when mirrored=True)."""
        self._update_eigen()
        if self.mirrored:
            half = self.lam // 2
            z_half = self.np_rng.standard_normal((half, self.d))
            Z = np.empty((self.lam, self.d), dtype=np.float64)
            Z[0::2] = z_half
            Z[1::2] = -z_half
        else:
            Z = self.np_rng.standard_normal((self.lam, self.d))

        cands: list[dict] = []
        for k in range(self.lam):
            z = Z[k]
            y = self.B @ (self.D * z)
            u_raw = self.mean + self.sigma * y
            # Soft box repair: clip into [lo_u, hi_u] and record excess for penalty
            u_clipped = np.clip(u_raw, self.lo_u, self.hi_u)
            excess = u_raw - u_clipped
            b_pen = float(np.sum(excess * excess))
            params_i = self.u_to_phys_int(u_clipped, stochastic=True)
            cands.append({
                "idx": k,
                "z": z,
                "y": y,
                "u_raw": u_raw,
                "u_eff": u_clipped,
                "boundary_pen": b_pen,
                "params_int": params_i,
            })
        return cands

    def tell(self, cands: list[dict], win_scores: list[float], *, boundary_weight: float = 0.015) -> dict:
        """Update mean, evolution paths, sigma, and active covariance matrix C."""
        assert len(cands) == self.lam and len(win_scores) == self.lam
        self.generation += 1
        self.total_evals += self.lam

        # Objective to MINIMIZE: higher win_score -> lower loss; out-of-box penalized softly
        losses = np.array(
            [-(float(s) - 0.5) + boundary_weight * float(c["boundary_pen"]) for c, s in zip(cands, win_scores)],
            dtype=np.float64,
        )
        # Tie-break deterministically with tiny jitter so identical scores don't bias order
        order = np.argsort(losses + self.np_rng.uniform(-1e-9, 1e-9, size=self.lam))

        # Recombine top-mu candidates (use repaired u_eff for mean stability)
        old_mean = self.mean.copy()
        y_ordered = np.array([(cands[int(i)]["u_eff"] - old_mean) / self.sigma for i in order], dtype=np.float64)
        y_w = np.sum(self.weights[: self.mu, None] * y_ordered[: self.mu], axis=0)

        # Hansen (2016) noisy-objective mean learning rate cm < 1 cuts random-walk variance by cm^2
        self.mean = np.clip(old_mean + self.cm * self.sigma * y_w, self.lo_u, self.hi_u)

        # C^{-1/2} * y_w
        inv_sqrt_C_yw = self.B @ ((self.B.T @ y_w) / self.D)

        # Step-size path ps (CSA)
        self.ps = (1.0 - self.cs) * self.ps + math.sqrt(self.cs * (2.0 - self.cs) * self.mu_eff) * inv_sqrt_C_yw
        ps_norm = float(np.linalg.norm(self.ps))

        # Stall indicator h_sigma
        gen_factor = math.sqrt(1.0 - (1.0 - self.cs) ** (2 * self.generation))
        hsig = 1.0 if (ps_norm / max(1e-12, gen_factor)) < (1.4 + 2.0 / (self.d + 1.0)) * self.chi_n else 0.0

        # Covariance path pc
        self.pc = (1.0 - self.cc) * self.pc + hsig * math.sqrt(self.cc * (2.0 - self.cc) * self.mu_eff) * y_w

        # Active rank-1 + rank-mu covariance update
        w_adj = self.weights.copy()
        if self.active_cov:
            for j in range(self.mu, self.lam):
                if w_adj[j] < 0.0:
                    inv_y = self.B @ ((self.B.T @ y_ordered[j]) / self.D)
                    norm_sq = float(np.dot(inv_y, inv_y))
                    if norm_sq > 1e-12:
                        w_adj[j] *= float(self.d) / norm_sq

        delta_h = (1.0 - hsig) * self.cc * (2.0 - self.cc)
        c1_term = self.c1 * (np.outer(self.pc, self.pc) + delta_h * self.C)
        cmu_term = np.zeros_like(self.C)
        for j in range(self.lam):
            if w_adj[j] != 0.0:
                cmu_term += w_adj[j] * np.outer(y_ordered[j], y_ordered[j])
        cmu_term *= self.cmu

        old_weight = 1.0 + self.c1 * delta_h - self.c1 - self.cmu * float(np.sum(self.weights))
        self.C = old_weight * self.C + c1_term + cmu_term
        self._update_eigen()

        # Adapt global step size sigma (clipped cleanly to [sigma_min, sigma_max])
        self.sigma *= math.exp((self.cs / self.damps) * (ps_norm / self.chi_n - 1.0))
        self.sigma = float(max(self.sigma_min, min(self.sigma_max, self.sigma)))

        cond = float(np.max(self.D) / max(1e-12, float(np.min(self.D))))
        best_idx = int(order[0])
        return {
            "generation": int(self.generation),
            "sigma": float(self.sigma),
            "cond": round(cond, 2),
            "ps_norm_ratio": round(ps_norm / self.chi_n, 3),
            "best_score": float(win_scores[best_idx]),
            "mean_score": float(np.mean(win_scores)),
            "top_mu_mean_score": float(np.mean([win_scores[int(i)] for i in order[: self.mu]])),
            "worst_score": float(win_scores[int(order[-1])]),
            "mean_shift_u": round(float(np.linalg.norm(self.mean - old_mean)), 4),
            "total_drift_u": round(float(np.linalg.norm(self.mean)), 4),
            "best_cand_params": dict(cands[best_idx]["params_int"]),
            "mean_params": self.mean_params_int(),
        }

    def export_state(self) -> dict:
        py_ver, py_int, py_gauss = self.py_rng.getstate()
        return {
            "param_names": list(self.param_names),
            "lam": int(self.lam),
            "cm": float(self.cm),
            "generation": int(self.generation),
            "total_evals": int(self.total_evals),
            "sigma": float(self.sigma),
            "mean": self.mean.tolist(),
            "pc": self.pc.tolist(),
            "ps": self.ps.tolist(),
            "C": self.C.tolist(),
            "np_rng_state": self.np_rng.bit_generator.state,
            "py_rng_state": [py_ver, list(py_int), py_gauss],
        }

    def restore_state(self, st: dict) -> None:
        if list(st["param_names"]) != self.param_names:
            raise ValueError("CMA-ES checkpoint param_names mismatch")
        if int(st["lam"]) != self.lam:
            raise ValueError(f"CMA-ES checkpoint popsize={st['lam']} != {self.lam}")
        self.generation = int(st["generation"])
        self.total_evals = int(st["total_evals"])
        if "cm" in st:
            self.cm = float(st["cm"])
        self.sigma = float(st["sigma"])
        self.mean = np.array(st["mean"], dtype=np.float64)
        self.pc = np.array(st["pc"], dtype=np.float64)
        self.ps = np.array(st["ps"], dtype=np.float64)
        self.C = np.array(st["C"], dtype=np.float64)
        self._update_eigen()
        if "np_rng_state" in st:
            self.np_rng.bit_generator.state = st["np_rng_state"]
        py_st = st.get("py_rng_state")
        if isinstance(py_st, list) and len(py_st) == 3:
            self.py_rng.setstate((py_st[0], tuple(py_st[1]), py_st[2]))


def _play_match_cpp_pool(
    pool: CppWorkerPool,
    openings: list[str],
    opening_offset: int,
    params_a: dict[str, int],
    params_b: dict[str, int],
    *,
    n_pairs: int,
    nodes: int,
    movetime_ms: int,
    adjudicate: bool,
) -> dict:
    """Play n_pairs color-swapped pairs (2 * n_pairs games) on CppWorkerPool."""
    ew_a = format_overrides(EVAL_PARAM_INDEX, params_a)
    ew_b = format_overrides(EVAL_PARAM_INDEX, params_b)
    adj_cfg = {} if adjudicate else None

    fens = [openings[(opening_offset + i) % len(openings)] for i in range(n_pairs)]
    pts_a_tot = 0.0
    pts_b_tot = 0.0
    penta_b = [0, 0, 0, 0, 0]
    total_nodes = 0
    t0 = time.time()

    def _run_one(fen: str):
        wid, worker = pool.acquire()
        try:
            return worker.play_pair(
                fen,
                ew_a=ew_a,
                ew_b=ew_b,
                nodes=nodes,
                movetime_ms=movetime_ms,
                adjudicate=adj_cfg,
            )
        finally:
            pool.release(wid)

    with concurrent.futures.ThreadPoolExecutor(max_workers=pool.concurrency) as ex:
        for pa, pb, _g1, _g2, nd, _el in ex.map(_run_one, fens):
            pts_a_tot += pa
            pts_b_tot += pb
            total_nodes += nd
            bi = min(4, max(0, int(round(pb * 2.0))))
            penta_b[bi] += 1

    games = 2 * n_pairs
    return {
        "games": games,
        "pairs": n_pairs,
        "pts_a": pts_a_tot,
        "pts_b": pts_b_tot,
        "score_b": pts_b_tot / max(1, games),
        "penta_b": penta_b,
        "nodes": total_nodes,
        "elapsed_s": time.time() - t0,
    }


def _evaluate_population_crn(
    pool: CppWorkerPool,
    openings: list[str],
    opening_offset: int,
    mean_params: dict[str, int],
    cands: list[dict],
    *,
    pairs_per_cand: int,
    nodes: int,
    movetime_ms: int,
    adjudicate: bool,
    gen_label: str = "",
    log_interval_s: float = 20.0,
) -> tuple[list[float], list[list[int]], int, float]:
    """Evaluate all lambda candidates against mean_params on the IDENTICAL CRN openings."""
    ew_mean = format_overrides(EVAL_PARAM_INDEX, mean_params)
    ew_cands = [format_overrides(EVAL_PARAM_INDEX, c["params_int"]) for c in cands]
    adj_cfg = {} if adjudicate else None

    gen_fens = [openings[(opening_offset + p) % len(openings)] for p in range(pairs_per_cand)]
    # Dispatch all (cand_idx, pair_idx) jobs across the persistent CppWorkerPool!
    tasks = [(ci, pi) for pi in range(pairs_per_cand) for ci in range(len(cands))]
    total_pairs = len(tasks)
    total_games_target = 2 * total_pairs
    pts_b = [0.0] * len(cands)
    pentas = [[0, 0, 0, 0, 0] for _ in range(len(cands))]
    total_nodes = 0
    done_pairs = 0
    t0 = time.time()
    last_log = t0

    def _run_job(job: tuple[int, int]):
        ci, pi = job
        wid, worker = pool.acquire()
        try:
            pa, pb, _g1, _g2, nd, _el = worker.play_pair(
                gen_fens[pi],
                ew_a=ew_mean,
                ew_b=ew_cands[ci],
                nodes=nodes,
                movetime_ms=movetime_ms,
                adjudicate=adj_cfg,
            )
        finally:
            pool.release(wid)
        return ci, pb, nd

    with concurrent.futures.ThreadPoolExecutor(max_workers=pool.concurrency) as ex:
        futs = [ex.submit(_run_job, job) for job in tasks]
        for fut in concurrent.futures.as_completed(futs):
            ci, pb, nd = fut.result()
            pts_b[ci] += pb
            total_nodes += nd
            bi = min(4, max(0, int(round(pb * 2.0))))
            pentas[ci][bi] += 1
            done_pairs += 1
            now = time.time()
            if log_interval_s > 0 and done_pairs < total_pairs and (now - last_log >= log_interval_s):
                el = max(1e-6, now - t0)
                done_g = 2 * done_pairs
                gps = done_g / el
                eta_s = (total_games_target - done_g) / max(1e-6, gps)
                mnps = (total_nodes / el) / 1e6
                prefix = f"  [{gen_label}] " if gen_label else "  [cmaes] "
                print(
                    f"{prefix}{done_g}/{total_games_target}g ({100.0 * done_pairs / total_pairs:4.1f}%) | "
                    f"{gps:.2f} g/s | {mnps:.2f} MNPS | ETA {eta_s / 60.0:.1f}m",
                    flush=True,
                )
                last_log = now

    games_per = 2 * pairs_per_cand
    scores = [p / max(1, games_per) for p in pts_b]
    return scores, pentas, total_nodes, time.time() - t0


def _parse_sprt(raw: str):
    if not raw or not raw.strip():
        return None
    parts = [p.strip() for p in raw.split(",")]
    if len(parts) != 2:
        raise ValueError(f"--l2-sprt must look like ELO0,ELO1, got {raw!r}")
    e0, e1 = float(parts[0]), float(parts[1])
    if e1 <= e0:
        raise ValueError(f"--l2-sprt requires ELO1 > ELO0, got {raw!r}")
    return (e0, e1)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Active Mirrored CRN CMA-ES Tuner for C++ HCE Eval Blocks")
    ap.add_argument("--block", type=str, default="king_danger_core", choices=sorted(BLOCKS.keys()),
                    help="Parameter block to tune (default: king_danger_core, 22 dims)")
    ap.add_argument("--params", type=str, default="", help="Optional comma-separated custom parameter names")
    ap.add_argument("--cpp-exe", type=str, default="", help="Path to C++ engine binary (e.g. chess_cpp_v11_kb_lam80_pgo.exe)")
    ap.add_argument("--base-header", type=str, default="",
                    help="C++ HCE header matching --cpp-exe to read exact initial DEFAULT_EVAL_WEIGHTS")
    ap.add_argument("--export-header", type=str, default="",
                    help="Optional output C++ header path auto-patched with current/best CMA-ES mean")
    # CMA-ES hyperparameters
    ap.add_argument("--popsize", type=int, default=24, help="Population size lambda (even, 24 recommended for d=22 noisy chess)")
    ap.add_argument("--sigma0", type=float, default=1.25, help="Initial normalized step size in units of step_c (default: 1.25)")
    ap.add_argument("--sigma-min", type=float, default=0.20, help="Floor on normalized sigma to prevent integer dead-zones (default: 0.20)")
    ap.add_argument("--sigma-max", type=float, default=4.0)
    ap.add_argument("--cm", type=float, default=0.60, help="Hansen (2016) noisy-objective mean learning rate in (0, 1] (default: 0.60)")
    ap.add_argument("--generations", type=int, default=35, help="Number of CMA-ES generations to run")
    ap.add_argument("--pairs-per-cand", type=int, default=16,
                    help="CRN color-swapped pairs per candidate per generation (2*P games/cand)")
    ap.add_argument("--no-active", action="store_true", help="Disable active negative covariance weights")
    ap.add_argument("--no-mirrored", action="store_true", help="Disable mirrored +-z sampling")
    # Search / match settings
    ap.add_argument("--nodes", type=int, default=20000, help="Fixed nodes per move for L1 CMA-ES evaluation")
    ap.add_argument("--movetime-ms", type=int, default=0, help="Optional movetime per move in ms (0=use --nodes)")
    ap.add_argument("--tt-mb", type=int, default=16, help="TT MB per worker search pool")
    ap.add_argument("-c", "--concurrency", type=int, default=max(1, min(12, (os.cpu_count() or 4))),
                    help="Parallel C++ match-worker processes")
    ap.add_argument("--openings", type=str, default="", help="EPD/FEN openings file (defaults to data/openings.epd)")
    ap.add_argument("--openings-limit", type=int, default=0)
    ap.add_argument("--opening-seed", type=int, default=20261231)
    ap.add_argument("--l2-holdout-frac", type=float, default=0.25)
    ap.add_argument("--adjudicate", action="store_true", default=True)
    ap.add_argument("--no-adjudicate", action="store_true")
    # L2 Validation Gate vs initial baseline
    ap.add_argument("--l2-every", type=int, default=17, help="Run L2 verification vs baseline every N gens (0=off)")
    ap.add_argument("--l2-nodes", type=int, default=150000, help="Fixed nodes per move for L2 gate")
    ap.add_argument("--l2-games", type=int, default=800, help="Max games for L2 gate (even)")
    ap.add_argument("--l2-batch-games", type=int, default=80)
    ap.add_argument("--l2-sprt", type=str, default="0,5", help="Pentanomial SPRT bounds ELO0,ELO1 for L2")
    # State / IO
    ap.add_argument("--out-dir", type=str, default="", help="Output directory (defaults to tournament_analysis/cmaes_<block>)")
    ap.add_argument("--resume", action="store_true", help="Resume from <out-dir>/cmaes_state.json")
    ap.add_argument("--seed", type=int, default=20261231)
    ap.add_argument("--smoke", action="store_true", help="Tiny 2-generation wiring smoke test")
    args = ap.parse_args(argv)

    if args.no_adjudicate:
        args.adjudicate = False

    if args.params.strip():
        block_name = select_custom_params(args.params.split(","))
    else:
        block_name = set_active_block(args.block)
    names = param_names()

    if args.smoke:
        args.popsize = 6
        args.generations = 2
        args.pairs_per_cand = 1
        args.nodes = 1000
        args.movetime_ms = 0
        args.concurrency = max(1, min(args.concurrency, 2))
        args.tt_mb = 2
        args.l2_every = 2
        args.l2_games = 4
        args.l2_batch_games = 4
        args.l2_nodes = 1000

    exe_path = resolve_cpp_exe(args.cpp_exe or None)
    base_header = str(args.base_header or "").strip() or None
    if base_header is None:
        def_hdr = default_cpp_header(ROOT)
        if def_hdr.is_file():
            base_header = str(def_hdr)
    initial = default_params(base_header=base_header)
    initial_int = {n: int(round(initial[n])) for n in names}

    out_dir = Path(args.out_dir) if args.out_dir else (ROOT / f"tournament_analysis/cmaes_{block_name}")
    if not out_dir.is_absolute():
        out_dir = ROOT / out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    state_path = out_dir / "cmaes_state.json"
    log_path = out_dir / "cmaes_log.jsonl"
    best_path = out_dir / "best_params.json"
    l2_sprt = _parse_sprt(args.l2_sprt)

    # Disjoint L1 / L2 shuffled openings (defaults to Stockfish UHO_Lichess_4852_v1.epd when present)
    openings_path = resolve_default_openings_path(args.openings or None, prefer_uho=True, repo_root=ROOT)
    all_openings = list(load_openings_epd(openings_path, limit=int(args.openings_limit)))
    random.Random(int(args.opening_seed)).shuffle(all_openings)
    split_n = max(10, int(len(all_openings) * (1.0 - float(args.l2_holdout_frac))))
    l1_openings = all_openings[:split_n]
    l2_openings = all_openings[split_n:] if split_n < len(all_openings) else list(all_openings)

    opt = ActiveMirroredCMAES(
        names,
        initial,
        bounds_map={n: bounds(n) for n in names},
        scale_map={n: step_c(n) for n in names},
        popsize=int(args.popsize),
        sigma0=float(args.sigma0),
        sigma_min=float(args.sigma_min),
        sigma_max=float(args.sigma_max),
        cm=float(args.cm),
        active_cov=not bool(args.no_active),
        mirrored=not bool(args.no_mirrored),
        seed=int(args.seed),
    )

    l1_off = 0
    l2_off = 0
    best_l2_elo = -9999.0
    best_l2_params = dict(initial_int)

    if args.resume:
        if not state_path.is_file():
            raise FileNotFoundError(f"--resume requested but missing {state_path}")
        st = json.loads(state_path.read_text(encoding="utf-8"))
        opt.restore_state(st["cma_state"])
        l1_off = int(st.get("l1_opening_offset", 0))
        l2_off = int(st.get("l2_opening_offset", 0))
        best_l2_elo = float(st.get("best_l2_elo", -9999.0))
        best_l2_params = {n: int(v) for n, v in st.get("best_l2_params", initial_int).items()}
        print(f"[cmaes] resumed gen={opt.generation} sigma={opt.sigma:.3f} l1_off={l1_off}", flush=True)

    print(
        f"[cmaes] block={block_name} (d={opt.d}) lam={opt.lam} mu={opt.mu} cm={opt.cm:.2f} "
        f"active={opt.active_cov} mirrored={opt.mirrored} sigma0={opt.sigma:.3f} smin={opt.sigma_min:.2f}\n"
        f"        exe={exe_path.name} base_hdr={base_header or '(python constants)'}\n"
        f"        L1: {args.pairs_per_cand} pairs/cand ({2*args.pairs_per_cand*opt.lam} g/gen) "
        f"@ {'nodes=' + str(args.nodes) if args.movetime_ms <= 0 else 'mt=' + str(args.movetime_ms) + 'ms'} "
        f"c={args.concurrency} tt={args.tt_mb}MB | book={openings_path.name} (L1={len(l1_openings)} L2={len(l2_openings)})",
        flush=True,
    )

    pool = CppWorkerPool(
        concurrency=int(args.concurrency),
        tt_mb=int(args.tt_mb),
        threads=1,
        exe_path=exe_path,
    )
    try:
        if not pool.verify_live():
            raise RuntimeError("C++ match-worker verify-live failed!")

        target_gen = opt.generation + int(args.generations)
        t_run = time.time()

        while opt.generation < target_gen:
            mean_int = opt.mean_params_int()
            cands = opt.ask()

            scores, pentas, gen_nodes, gen_s = _evaluate_population_crn(
                pool,
                l1_openings,
                l1_off,
                mean_int,
                cands,
                pairs_per_cand=int(args.pairs_per_cand),
                nodes=int(args.nodes),
                movetime_ms=int(args.movetime_ms),
                adjudicate=bool(args.adjudicate),
                gen_label=f"gen {opt.generation + 1}/{target_gen}",
            )
            l1_off += int(args.pairs_per_cand)

            info = opt.tell(cands, scores)
            new_mean_int = info["mean_params"]
            games_gen = 2 * int(args.pairs_per_cand) * opt.lam
            gps = games_gen / max(1e-6, gen_s)
            diffs = {
                n: new_mean_int[n] - initial_int[n]
                for n in names
                if new_mean_int[n] != initial_int[n]
            }
            top_diffs = dict(sorted(diffs.items(), key=lambda kv: abs(kv[1]), reverse=True)[:5])

            print(
                f"[gen {info['generation']:3d}/{target_gen}] "
                f"sigma={info['sigma']:.3f} cond={info['cond']:6.1f} ps/chi={info['ps_norm_ratio']:.2f} | "
                f"best={info['best_score']:.3f} topMu={info['top_mu_mean_score']:.3f} mean={info['mean_score']:.3f} | "
                f"driftU={info['total_drift_u']:.2f} ({games_gen}g in {gen_s:.1f}s, {gps:.1f} g/s) "
                f"top_d={top_diffs}",
                flush=True,
            )

            gen_rec = {
                "event": "generation",
                "ts": datetime.now(timezone.utc).isoformat(),
                "block": block_name,
                "l1_opening_offset": l1_off - int(args.pairs_per_cand),
                "games": games_gen,
                "nodes": gen_nodes,
                "elapsed_s": round(gen_s, 3),
                "cand_scores": [round(float(s), 4) for s in scores],
                "cand_pentas": pentas,
                **info,
            }
            _append_jsonl(log_path, gen_rec)

            # Periodic L2 verification gate vs initial baseline (untouched theta0)
            if args.l2_every > 0 and info["generation"] % int(args.l2_every) == 0:
                if new_mean_int == initial_int:
                    print(f"  [L2 @ gen {info['generation']}] SKIP (mean_int == initial_int)", flush=True)
                else:
                    print(
                        f"\n--- [L2 Gate @ gen {info['generation']}] CMA-ES mean vs baseline "
                        f"(<= {args.l2_games}g @ n{args.l2_nodes}) ---",
                        flush=True,
                    )
                    print(format_ew_diff(initial_int, new_mean_int), flush=True)
                    penta_parts: list[list[int]] = []
                    g_done = 0
                    dec = "cap"
                    llr = 0.0
                    t_l2 = time.time()
                    while g_done < int(args.l2_games):
                        bg = min(int(args.l2_batch_games), int(args.l2_games) - g_done)
                        bp = max(1, bg // 2)
                        res = _play_match_cpp_pool(
                            pool,
                            l2_openings,
                            l2_off,
                            initial_int,
                            new_mean_int,
                            n_pairs=bp,
                            nodes=int(args.l2_nodes),
                            movetime_ms=0,
                            adjudicate=bool(args.adjudicate),
                        )
                        l2_off += bp
                        g_done += res["games"]
                        penta_parts.append(res["penta_b"])
                        pm = merge_penta(penta_parts)
                        est = elo_estimate(pm)
                        msg = (
                            f"  [L2] {g_done}/{args.l2_games}g score={est['score']:.3f} "
                            f"elo={est['elo']:+.1f}+/-{est['elo_err']:.1f} penta={pm}"
                        )
                        if l2_sprt is not None:
                            llr = sprt_llr(pm, l2_sprt[0], l2_sprt[1])
                            lo_b, hi_b = sprt_bounds(0.05, 0.05)
                            dec = sprt_decision(llr, 0.05, 0.05)
                            msg += f" LLR={llr:+.2f} [{lo_b:.2f},{hi_b:.2f}] -> {dec}"
                        print(msg, flush=True)
                        if l2_sprt is not None and dec != "continue":
                            break

                    pm = merge_penta(penta_parts)
                    est = elo_estimate(pm)
                    if est["elo"] > best_l2_elo:
                        best_l2_elo = float(est["elo"])
                        best_l2_params = dict(new_mean_int)
                        _save_json(
                            best_path,
                            {
                                "block": block_name,
                                "generation": int(info["generation"]),
                                "l2_elo": best_l2_elo,
                                "l2_elo_err95": float(est["elo_err"]),
                                "l2_score": float(est["score"]),
                                "l2_penta": pm,
                                "l2_decision": dec,
                                "params_int": best_l2_params,
                                "base_header": base_header or "",
                            },
                        )
                    _append_jsonl(
                        log_path,
                        {
                            "event": "l2_gate",
                            "ts": datetime.now(timezone.utc).isoformat(),
                            "generation": int(info["generation"]),
                            "games": g_done,
                            "score": float(est["score"]),
                            "elo": float(est["elo"]),
                            "elo_err95": float(est["elo_err"]),
                            "penta": pm,
                            "llr": llr,
                            "decision": dec,
                            "elapsed_s": round(time.time() - t_l2, 2),
                            "mean_params": new_mean_int,
                        },
                    )

            # Persist checkpoint & optional patched header every generation
            _save_json(
                state_path,
                {
                    "block": block_name,
                    "base_header": base_header or "",
                    "cpp_exe": str(exe_path),
                    "l1_opening_offset": l1_off,
                    "l2_opening_offset": l2_off,
                    "best_l2_elo": best_l2_elo,
                    "best_l2_params": best_l2_params,
                    "mean_params_int": new_mean_int,
                    "mean_params_float": opt.mean_params_float(),
                    "cma_state": opt.export_state(),
                },
            )
            if args.export_header and base_header:
                export_patched_header(
                    base_header,
                    new_mean_int,
                    args.export_header,
                    banner_note=f"cmaes block={block_name} gen={info['generation']} sigma={info['sigma']:.3f}",
                )

        print(f"\n[cmaes done] {opt.generation} gens in {time.time()-t_run:.1f}s | state={state_path}", flush=True)
        print("Final mean diff vs initial:\n" + format_ew_diff(initial_int, opt.mean_params_int()), flush=True)
    finally:
        pool.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
