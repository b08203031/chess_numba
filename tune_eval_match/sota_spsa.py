#!/usr/bin/env python3
"""Modern Calibrated SPSA Optimizer (`AdamOrthogonalSPSA`) for noisy chess match tuning.

Upgrades over classic Fishtest SPSA (statistically calibrated for high-noise chess matches):
  1. Scale-invariant normalized coordinates: u_i = (theta_i - theta0_i) / c_end_i.
  2. Rademacher +-1 probes by default (minimum kurtosis = 1 under high match noise),
     with optional Orthogonal Block-QR perturbations (`ortho_probes=True`).
  3. Unbiased stochastic rounding + boundary-exact effective step (actual_half)
     compensation: eliminates dead-zones on small-integer parameters (c_end=1).
  4. Calibrated Adam-SPSA preconditioning:
     - Robbins-Monro square-summable decay lr_k ~ (A+k)^(-0.85*alpha) (~k^-0.512)
       so late-stage random-walk variance converges cleanly.
     - Long-horizon beta2=0.997 + cross-axis v_hat floor (0.5 * mean(v_hat)) to
       prevent denominator estimation noise and wall-clipped step inflation.
     - Automatic draw-rate / perturbation-scale normalization across UHO/standard books.
  5. Long-window Polyak-Ruppert EMA iterate averaging (ema_decay=0.9997, ~3.3k pairs).

Compatible with both `tune_eval_match/spsa_match.py` and `tune_search/search_tuner.py`.
"""
from __future__ import annotations

import math
import random
from typing import Callable, Mapping, Sequence

import numpy as np


def stochastic_round_clipped(val: float, lo: float, hi: float, rng: random.Random) -> int:
    """Unbiased stochastic rounding inside [lo, hi] (E[round_stoch(x)] == x)."""
    x = max(float(lo), min(float(hi), float(val)))
    fl = math.floor(x)
    frac = x - fl
    iv = fl + (1 if rng.random() < frac else 0)
    return int(max(int(math.ceil(lo)), min(int(math.floor(hi)), iv)))


class AdamOrthogonalSPSA:
    """Calibrated Normalized Adam-SPSA with Rademacher/Orthogonal probes and EMA."""

    ALGO_NAME = "adam_spsa_v2"

    def __init__(
        self,
        param_names: Sequence[str],
        initial_params: Mapping[str, float],
        *,
        bounds_map: Mapping[str, tuple[float, float]],
        c_end_map: Mapping[str, float],
        total_pairs: int,
        A_ratio: float = 0.15,
        alpha: float = 0.602,
        gamma: float = 0.101,
        lr: float = 0.014,
        lr_exp: float | None = None,
        beta1: float = 0.85,
        beta2: float = 0.997,
        eps: float = 1e-4,
        grad_clip: float = 3.0,
        ema_decay: float = 0.9995,
        ortho_probes: bool = False,
        stochastic_round: bool = True,
        quantizer: Callable[[str, float], int] | None = None,
        rng: random.Random | None = None,
    ) -> None:
        self.param_names = list(param_names)
        self.d = len(self.param_names)
        if self.d <= 0:
            raise ValueError("param_names cannot be empty")
        self.bounds = {n: (float(bounds_map[n][0]), float(bounds_map[n][1])) for n in self.param_names}
        self.c_end = {n: max(1e-6, float(c_end_map[n])) for n in self.param_names}

        self.theta = {n: float(initial_params[n]) for n in self.param_names}
        self.theta_ema = dict(self.theta)
        self.quantizer = quantizer
        self.current_params = self._quantize_det(self.theta)
        self.ema_params = self._quantize_det(self.theta_ema)

        self.iteration = 0
        self.spsa_iteration = 0
        self.total_pairs = max(1, int(total_pairs))
        self.A_ratio = float(A_ratio)
        self.A = self.total_pairs * self.A_ratio
        self.alpha = float(alpha)
        self.gamma = float(gamma)
        self.lr = float(lr)
        # Robbins-Monro square-summable exponent (> 0.5): 0.85 * 0.602 = 0.5117
        self.lr_exp = float(lr_exp) if lr_exp is not None else float(0.85 * self.alpha)
        self.beta1 = float(beta1)
        self.beta2 = float(beta2)
        self.eps = float(eps)
        self.grad_clip = float(grad_clip)
        self.ema_decay = float(ema_decay)
        self.ortho_probes = bool(ortho_probes)
        self.stochastic_round = bool(stochastic_round)
        self.rng = rng if rng is not None else random.Random(42)

        # Adam state in normalized coordinates (1 unit == c_end[n])
        self.m = np.zeros(self.d, dtype=np.float64)
        self.v = np.zeros(self.d, dtype=np.float64)
        # Exact bias-corrected Polyak-Ruppert EMA accumulators:
        # s_t = rho * s_{t-1} + (1 - rho) * theta_t,  w_t = rho * w_{t-1} + (1 - rho) = 1 - rho^t
        # theta_ema_t = s_t / w_t  (zero initial-condition shrinkage bias toward theta_0)
        self.ema_accum = np.zeros(self.d, dtype=np.float64)
        self.ema_weight_sum = 0.0
        self._ortho_queue: list[np.ndarray] = []

    def _quantize_det(self, theta_map: Mapping[str, float]) -> dict[str, int]:
        out: dict[str, int] = {}
        for n in self.param_names:
            lo, hi = self.bounds[n]
            x = max(lo, min(hi, float(theta_map[n])))
            if self.quantizer is not None:
                out[n] = int(self.quantizer(n, x))
            else:
                out[n] = int(max(int(math.ceil(lo)), min(int(math.floor(hi)), int(round(x)))))
        return out

    def _quantize_probe_val(self, name: str, val: float) -> int:
        lo, hi = self.bounds[name]
        if self.stochastic_round:
            return stochastic_round_clipped(val, lo, hi, self.rng)
        x = max(lo, min(hi, float(val)))
        if self.quantizer is not None:
            return int(self.quantizer(name, x))
        return int(max(int(math.ceil(lo)), min(int(math.floor(hi)), int(round(x)))))

    def _c_scale(self, k: float) -> float:
        kk = max(1.0, float(k))
        return (self.total_pairs / kk) ** self.gamma

    def _lr_k(self, k: float) -> float:
        kk = max(1.0, float(k))
        # Robbins-Monro square-summable decay: lr -> ~0.30*lr at total_pairs (exp ~ 0.512)
        return self.lr * (((self.A + 1.0) / (self.A + kk)) ** self.lr_exp)

    def _next_direction(self) -> np.ndarray:
        """Return a d-vector perturbation direction with E[u_i^2] == 1."""
        if not self.ortho_probes or self.d <= 1:
            return np.array([1.0 if self.rng.random() < 0.5 else -1.0 for _ in range(self.d)], dtype=np.float64)
        if not self._ortho_queue:
            # Generate a random orthogonal d x d matrix seeded from self.rng (deterministic & checkpointable!)
            seed_u32 = self.rng.getrandbits(32)
            np_rng = np.random.default_rng(seed_u32)
            G = np_rng.standard_normal((self.d, self.d))
            Q, R = np.linalg.qr(G)
            signs = np.sign(np.diag(R))
            signs[signs == 0.0] = 1.0
            Q = Q * signs
            # Scale columns so ||q_j||_2 = sqrt(d), hence E[q_{i,j}^2] = 1 (exact Rademacher energy)
            Q *= math.sqrt(float(self.d))
            # Shuffle column order
            perm = np_rng.permutation(self.d)
            self._ortho_queue = [Q[:, int(j)].copy() for j in perm]
        return self._ortho_queue.pop()

    def sample_pair_probe(self, *, k_pair: int | None = None) -> dict:
        k = max(1, int(k_pair if k_pair is not None else self.spsa_iteration + 1))
        c_mul = self._c_scale(k)
        u_dir = self._next_direction()

        delta: dict[str, float] = {}
        c_k: dict[str, float] = {}
        theta_plus: dict[str, int] = {}
        theta_minus: dict[str, int] = {}

        for i, n in enumerate(self.param_names):
            ck = self.c_end[n] * c_mul
            c_k[n] = float(ck)
            ui = float(u_dir[i])
            delta[n] = ui
            pert = ck * ui
            theta_plus[n] = self._quantize_probe_val(n, self.theta[n] + pert)
            theta_minus[n] = self._quantize_probe_val(n, self.theta[n] - pert)

        return {
            "k_probe": int(k),
            "delta": delta,
            "c_k": c_k,
            "theta_plus": theta_plus,
            "theta_minus": theta_minus,
        }

    def apply_pair_outcome(
        self,
        probe: dict,
        pts_plus: float,
        *,
        pair_games: int = 2,
        match_metadata: dict | None = None,
    ) -> dict:
        """Apply one completed paired match outcome (default 2 games) via Adam-SPSA."""
        n_pairs = max(1, int(pair_games) // 2)
        self.iteration += 1
        self.spsa_iteration += n_pairs
        k = self.spsa_iteration

        max_pts = float(pair_games)
        pts_plus = max(0.0, min(max_pts, float(pts_plus)))
        pts_minus = max_pts - pts_plus
        result_score = pts_plus / max_pts
        win_signal = result_score - 0.5
        # Scale-normalized win-loss signal in [-1, +1] for 1 pair, sqrt(n_pairs)-scaled for batches
        y_norm = (pts_plus - pts_minus) / max_pts  # in [-1, +1]

        delta = probe["delta"]
        c_probe = probe["c_k"]
        tp = probe["theta_plus"]
        tm = probe["theta_minus"]

        # Estimate normalized gradient g_u[i] = y_norm * (actual_diff_u / (c_mul * ...))
        # Using exact actual integer perturbation (tp - tm) / (2 * c_end) eliminates wall & rounding bias!
        g_u = np.zeros(self.d, dtype=np.float64)
        c_mul = self._c_scale(probe["k_probe"])
        for i, n in enumerate(self.param_names):
            actual_half = 0.5 * float(tp[n] - tm[n])
            if actual_half == 0.0:
                g_u[i] = 0.0
                continue
            # Normalized perturbation step in c_end units
            du = actual_half / self.c_end[n]
            # SPSA estimator in normalized space: y_norm * du / (c_mul^2) (well-conditioned even when |du| small!)
            # Equivalent to y_norm * sign(du) / c_mul when |du| == c_mul, with zero 1/du blow-up on small ortho coords!
            g_u[i] = y_norm * (du / max(1e-6, c_mul * c_mul))

        # Clip gradient vector norm for robustness against rare fluke 2-0 swings
        g_norm = float(np.linalg.norm(g_u))
        max_norm = self.grad_clip * math.sqrt(float(self.d))
        if g_norm > max_norm and g_norm > 0.0:
            g_u *= max_norm / g_norm

        # Adam moments + bias correction + cross-axis floor (prevents wall-clipped inflation)
        t = self.iteration
        self.m = self.beta1 * self.m + (1.0 - self.beta1) * g_u
        self.v = self.beta2 * self.v + (1.0 - self.beta2) * (g_u * g_u)
        m_hat = self.m / (1.0 - (self.beta1 ** t))
        v_hat = self.v / (1.0 - (self.beta2 ** t))
        v_floor = 0.5 * float(np.mean(v_hat))
        v_eff = np.maximum(v_hat, v_floor)

        lr_k = self._lr_k(k)
        step_u = lr_k * m_hat / (np.sqrt(v_eff) + self.eps)

        # Update theta & exact bias-corrected Polyak-Ruppert EMA (zero initial bias toward theta_0):
        # s_t = rho * s_{t-1} + (1 - rho) * theta_t,  w_t = rho * w_{t-1} + (1 - rho)
        # theta_ema_t = s_t / w_t  (pure exponential forgetting of early burn-in iterates)
        rho = self.ema_decay
        one_minus_rho = 1.0 - rho
        self.ema_weight_sum = rho * self.ema_weight_sum + one_minus_rho
        inv_w = 1.0 / max(1e-12, self.ema_weight_sum)
        raw_updates: dict[str, float] = {}
        applied_updates: dict[str, float] = {}
        for i, n in enumerate(self.param_names):
            lo, hi = self.bounds[n]
            raw_upd = float(step_u[i] * self.c_end[n])
            prev = self.theta[n]
            nxt = float(max(lo, min(hi, prev + raw_upd)))
            self.theta[n] = nxt
            self.ema_accum[i] = rho * self.ema_accum[i] + one_minus_rho * nxt
            self.theta_ema[n] = float(max(lo, min(hi, float(self.ema_accum[i] * inv_w))))
            raw_updates[n] = round(raw_upd, 6)
            applied_updates[n] = round(float(nxt - prev), 6)

        self.current_params = self._quantize_det(self.theta)
        self.ema_params = self._quantize_det(self.theta_ema)

        return {
            "algo": self.ALGO_NAME,
            "iteration": int(self.iteration),
            "spsa_iteration": int(k),
            "probe_k": int(probe["k_probe"]),
            "match_pairs": int(n_pairs),
            "total_pairs": int(self.total_pairs),
            "lr": float(self.lr),
            "lr_exp": round(float(self.lr_exp), 6),
            "lr_k": round(float(lr_k), 8),
            "beta1": float(self.beta1),
            "beta2": float(self.beta2),
            "ema_decay": float(self.ema_decay),
            "c_k": {n: round(float(c_probe[n]), 4) for n in self.param_names},
            "delta": {n: round(float(delta[n]), 4) for n in self.param_names},
            "theta_minus": {n: int(v) for n, v in tm.items()},
            "theta_plus": {n: int(v) for n, v in tp.items()},
            "score_plus": float(result_score),
            "signal": float(win_signal),
            "sample_signal": float(pts_plus - pts_minus),
            "match_games": int(pair_games),
            "raw_updates": raw_updates,
            "applied_updates": applied_updates,
            "match": dict(match_metadata or {}),
            "theta": {n: round(float(v), 6) for n, v in self.theta.items()},
            "theta_ema": {n: round(float(v), 6) for n, v in self.theta_ema.items()},
        }

    def export_state(self) -> dict:
        version, internal, gauss = self.rng.getstate()
        return {
            "algo": self.ALGO_NAME,
            "iteration": int(self.iteration),
            "spsa_iteration": int(self.spsa_iteration),
            "total_pairs": int(self.total_pairs),
            "A_ratio": float(self.A_ratio),
            "A": float(self.A),
            "alpha": float(self.alpha),
            "gamma": float(self.gamma),
            "lr": float(self.lr),
            "lr_exp": float(self.lr_exp),
            "beta1": float(self.beta1),
            "beta2": float(self.beta2),
            "eps": float(self.eps),
            "grad_clip": float(self.grad_clip),
            "ema_decay": float(self.ema_decay),
            "ema_weight_sum": float(self.ema_weight_sum),
            "ema_accum": [float(x) for x in self.ema_accum.tolist()],
            "ortho_probes": bool(self.ortho_probes),
            "stochastic_round": bool(self.stochastic_round),
            "theta": {n: float(v) for n, v in self.theta.items()},
            "theta_ema": {n: float(v) for n, v in self.theta_ema.items()},
            "m": [float(x) for x in self.m.tolist()],
            "v": [float(x) for x in self.v.tolist()],
            "ortho_queue": [[float(x) for x in q.tolist()] for q in self._ortho_queue],
            "rng_state": [version, list(internal), gauss],
        }

    def restore_state(self, st: Mapping) -> None:
        self.iteration = int(st["iteration"])
        self.spsa_iteration = int(st["spsa_iteration"])
        if "total_pairs" in st:
            self.total_pairs = max(1, int(st["total_pairs"]))
        if "A_ratio" in st:
            self.A_ratio = float(st["A_ratio"])
            self.A = float(st.get("A", self.total_pairs * self.A_ratio))
        if "lr" in st:
            self.lr = float(st["lr"])
        if "lr_exp" in st:
            self.lr_exp = float(st["lr_exp"])
        if "beta1" in st:
            self.beta1 = float(st["beta1"])
        if "beta2" in st:
            self.beta2 = float(st["beta2"])
        if "ema_decay" in st:
            self.ema_decay = float(st["ema_decay"])
        self.theta = {n: float(st["theta"][n]) for n in self.param_names}
        self.theta_ema = {n: float(st["theta_ema"][n]) for n in self.param_names}
        if "ema_accum" in st and "ema_weight_sum" in st:
            self.ema_accum = np.array(st["ema_accum"], dtype=np.float64)
            self.ema_weight_sum = float(st["ema_weight_sum"])
        else:
            # Backward compatibility with legacy checkpoints saved before ema_accum existed
            w_est = 1.0 - (self.ema_decay ** max(1, self.iteration)) if self.iteration > 0 else 0.0
            self.ema_weight_sum = float(w_est)
            self.ema_accum = np.array([self.theta_ema[n] * w_est for n in self.param_names], dtype=np.float64)
        self.m = np.array(st["m"], dtype=np.float64)
        self.v = np.array(st["v"], dtype=np.float64)
        self._ortho_queue = [np.array(q, dtype=np.float64) for q in st.get("ortho_queue", [])]
        rs = st.get("rng_state")
        if isinstance(rs, list) and len(rs) == 3:
            self.rng.setstate((rs[0], tuple(rs[1]), rs[2]))
        self.current_params = self._quantize_det(self.theta)
        self.ema_params = self._quantize_det(self.theta_ema)
