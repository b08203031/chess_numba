"""Module 3: Concept Preference Δc(D), Search-Eval Shift, and Oracle Alignment Analyzer."""
from __future__ import annotations

import concurrent.futures
import math
import threading
from dataclasses import dataclass
from typing import Iterable, Optional

import numpy as np

from chess_engine.classical.fen_parser import parse_fen
from diagnostics.epd_loader import EpdPosition
from diagnostics.eval_breakdown import CONCEPT_KEYS, compute_move_concept_delta
from diagnostics.policy_extractor import (
    CandidatePolicy,
    StockfishOracle,
    extract_engine_policy,
    make_diag_context,
)


@dataclass(frozen=True)
class ConceptStats:
    """Mean Δc and 95% confidence interval across positions."""

    mean: float
    ci95: float
    n: int


@dataclass
class EngineConceptProfile:
    """Aggregated Δc trajectories across depths for one engine variant."""

    engine_name: str
    depths: tuple[int, ...]
    by_depth: dict[int, dict[str, ConceptStats]]
    per_position: dict[int, list[dict[str, float]]]
    oracle_means: Optional[dict[str, ConceptStats]] = None

    def shift_from_d1(self, depth: int) -> dict[str, float]:
        """Compute Search-Eval Shift_D(c) = Δc_D - Δc_1 using smallest depth as baseline if D=1 missing."""
        base_d = 1 if 1 in self.by_depth else min(self.by_depth)
        return {
            c: self.by_depth[depth][c].mean - self.by_depth[base_d][c].mean
            for c in CONCEPT_KEYS
        }

    def oracle_bias(self, depth: int) -> dict[str, float]:
        """Compute Bias(c) = Δc_Engine(D) - Δc_Oracle measured on the engine's HCE ruler."""
        if not self.oracle_means:
            return {}
        return {
            c: self.by_depth[depth][c].mean - self.oracle_means[c].mean
            for c in CONCEPT_KEYS
        }


def _mean_ci95(values: list[float]) -> ConceptStats:
    n = len(values)
    if n == 0:
        return ConceptStats(0.0, 0.0, 0)
    arr = np.asarray(values, dtype=np.float64)
    mean = float(np.mean(arr))
    if n == 1:
        return ConceptStats(mean, 0.0, 1)
    sd = float(np.std(arr, ddof=1))
    # Normal/t approx 1.96; slightly widen for small n < 30 using t-critical approx
    t_crit = 1.96 if n >= 30 else (2.0 + 3.0 / max(1, n - 1))
    return ConceptStats(mean, t_crit * sd / math.sqrt(n), n)


def expected_concept_delta(
    piece_bbs,
    occupancy_bbs,
    game_state,
    policy: CandidatePolicy,
    eval_ctx=None,
    delta_cache: Optional[dict[int, dict[str, float]]] = None,
) -> dict[str, float]:
    """Compute Δc_D(s) = Σ_m π_D(m) * Δc_m for a single position."""
    acc = {k: 0.0 for k in CONCEPT_KEYS}
    for mv, prob in policy.probabilities.items():
        if prob <= 0.0:
            continue
        if delta_cache is not None and mv in delta_cache:
            d_mv = delta_cache[mv]
        else:
            d_mv = compute_move_concept_delta(piece_bbs, occupancy_bbs, game_state, mv, search_context=eval_ctx)
            if delta_cache is not None:
                delta_cache[mv] = d_mv
        for k in CONCEPT_KEYS:
            acc[k] += prob * d_mv[k]
    return acc


def analyze_concept_preferences(
    positions: Iterable[EpdPosition | str],
    depths: tuple[int, ...] = (1, 2, 4, 6, 8),
    multipv: int = 5,
    temperature: float = 50.0,
    engine: str = "classical",
    ctx=None,
    tt=None,
    oracle: Optional[StockfishOracle] = None,
    oracle_depth: int = 10,
    workers: int = 1,
) -> EngineConceptProfile:
    """Measure Δc across depths for one engine and optional Stockfish Reference Oracle."""
    pos_list = list(positions)
    if ctx is None:
        tt, ctx = make_diag_context(engine=engine, tt_mb=8)
    elif tt is None:
        tt = ctx.transposition_table

    # Always measure Δc on `classical` HCE ruler (or ctx if customized) when engine == "classical"
    eval_ctx = ctx if engine == "classical" else None

    per_depth_samples: dict[int, list[dict[str, float]]] = {d: [] for d in depths}
    oracle_samples: list[dict[str, float]] = []

    def _eval_one_pos(item, w_ctx, w_tt, w_eval_ctx, w_oracle):
        fen = item.fen if isinstance(item, EpdPosition) else item
        pb, ob, gs = parse_fen(fen)
        delta_cache: dict[int, dict[str, float]] = {}
        d_out: dict[int, dict[str, float]] = {}
        for d in depths:
            policy = extract_engine_policy(
                pb, ob, gs, depth=d, multipv=multipv,
                temperature=temperature, ctx=w_ctx, tt=w_tt, engine=engine,
            )
            d_out[d] = expected_concept_delta(pb, ob, gs, policy, eval_ctx=w_eval_ctx, delta_cache=delta_cache)
        o_out = None
        if w_oracle is not None:
            sf_pol = w_oracle.extract_policy(fen, depth=oracle_depth, multipv=multipv, temperature=temperature)
            o_out = expected_concept_delta(pb, ob, gs, sf_pol, eval_ctx=w_eval_ctx, delta_cache=delta_cache)
        return d_out, o_out

    if workers <= 1 or len(pos_list) <= 1:
        for item in pos_list:
            d_out, o_out = _eval_one_pos(item, ctx, tt, eval_ctx, oracle)
            for d in depths:
                per_depth_samples[d].append(d_out[d])
            if o_out is not None:
                oracle_samples.append(o_out)
    else:
        rest = pos_list[1:]
        tls = threading.local()
        pool_lock = threading.Lock()
        spawned_oracles: list[StockfishOracle] = []
        oracle_sf_path = oracle.sf_path if oracle is not None else None

        def _worker(item):
            if not hasattr(tls, "ctx"):
                tls.tt, tls.ctx = make_diag_context(engine=engine, tt_mb=8)
                tls.eval_ctx = tls.ctx if engine == "classical" else None
                if oracle_sf_path is not None:
                    tls.oracle = StockfishOracle(sf_path=oracle_sf_path, threads=1, hash_mb=32)
                    with pool_lock:
                        spawned_oracles.append(tls.oracle)
                else:
                    tls.oracle = None
            return _eval_one_pos(item, tls.ctx, tls.tt, tls.eval_ctx, tls.oracle)

        try:
            # Warmup JIT paths on main thread before parallel workers launch
            d0, o0 = _eval_one_pos(pos_list[0], ctx, tt, eval_ctx, oracle)
            for d in depths:
                per_depth_samples[d].append(d0[d])
            if o0 is not None:
                oracle_samples.append(o0)
            with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
                for d_out, o_out in ex.map(_worker, rest):
                    for d in depths:
                        per_depth_samples[d].append(d_out[d])
                    if o_out is not None:
                        oracle_samples.append(o_out)
        finally:
            for sf in spawned_oracles:
                sf.close()

    by_depth: dict[int, dict[str, ConceptStats]] = {}
    for d in depths:
        by_depth[d] = {
            c: _mean_ci95([sample[c] for sample in per_depth_samples[d]])
            for c in CONCEPT_KEYS
        }

    oracle_means = None
    if oracle is not None and oracle_samples:
        oracle_means = {
            c: _mean_ci95([sample[c] for sample in oracle_samples])
            for c in CONCEPT_KEYS
        }

    return EngineConceptProfile(
        engine_name=engine,
        depths=tuple(depths),
        by_depth=by_depth,
        per_position=per_depth_samples,
        oracle_means=oracle_means,
    )


def diff_profiles(dev: EngineConceptProfile, base: EngineConceptProfile, depth: int) -> dict[str, tuple[float, float]]:
    """Return {concept: (dev_mean - base_mean, dev_shift - base_shift)} at `depth`."""
    dev_shift = dev.shift_from_d1(depth)
    base_shift = base.shift_from_d1(depth)
    return {
        c: (
            dev.by_depth[depth][c].mean - base.by_depth[depth][c].mean,
            dev_shift[c] - base_shift[c],
        )
        for c in CONCEPT_KEYS
    }
