#!/usr/bin/env python3
"""
Match-based SPSA for classical HCE eval weights.

ONE process, ONE Numba JIT compile:
  - ThreadPool of long-lived SearchContext pairs (θ+, θ− / candidate vs best)
  - In-place eval_weights mutation (StructRef field — live under nopython)
  - Fixed-node games with disjoint L1/L2 opening streams and score adjudication

Typical workflow:
  python -u tune_eval_match/spsa_match.py --block threats_mg \
    --nodes 80000 --games 500 --l2-every 10 --l2-nodes 200000 --l2-games 500
"""
from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import math
import os
import random
import shutil
import sys
import tempfile
import threading
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tune_eval_match.eval_weights import (  # noqa: E402
    EVAL_PARAM_INDEX,
    format_constants_diff,
)
from tune_eval_match.param_config import (  # noqa: E402
    BLOCKS,
    active_block,
    async_c_end,
    async_r_end,
    bounds,
    clip_params_float,
    default_params,
    get_spec,
    param_names,
    quantize_params,
    r_end,
    select_custom_params,
    set_active_block,
    step_c,
)

ASYNC_SPSA_UPDATE_MODE = "classic_fishtest_v5"
ASYNC_OPENING_SHUFFLE_SEED = 20260804
from tune_search.stats import (  # noqa: E402
    drift_z,
    elo_estimate,
    merge_penta,
    sprt_bounds,
    sprt_decision,
    sprt_llr,
)


def default_concurrency() -> int:
    cpus = os.cpu_count() or 4
    return max(1, min(8, cpus - 2))


def elo_from_score(score: float) -> float:
    score = min(max(score, 1e-6), 1.0 - 1e-6)
    return -400.0 * math.log10(1.0 / score - 1.0)


def best_from_l2_ints(theta_int: dict) -> dict:
    """L2-proven weights: store as integer-valued floats (what the match actually used)."""
    return {k: float(int(v)) for k, v in theta_int.items()}


def spsa_a_end(c: float, r: float) -> float:
    """Stockfish-style: a_end = r * c^2."""
    return r * c * c


def load_checkpoint(path: Path) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def save_json(path: Path, obj: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    with open(tmp, "w", encoding="utf-8", newline="\n") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False)
        f.flush()
        try:
            os.fsync(f.fileno())
        except OSError:
            pass
    tmp.replace(path)


def save_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        f.write(text)


def _average_tail_thetas(window_thetas: list[dict], names: list[str]) -> dict:
    """Polyak-Ruppert average over the second half of the current L1 window."""
    tail = window_thetas[len(window_thetas) // 2 :] if len(window_thetas) > 1 else window_thetas
    n = max(1, len(tail))
    return {k: sum(float(row[k]) for row in tail) / n for k in names}


def _rng_state_to_json(rng: random.Random) -> list:
    """JSON-serialisable ``random.Random`` state (version, 625 ints, gauss_next)."""
    version, internal, gauss = rng.getstate()
    return [version, list(internal), gauss]


def _restore_rng(rng: random.Random, ck: dict, seed: int, start_iter: int) -> bool:
    """Restore the SPSA perturbation RNG from a checkpoint.

    Returns True if the exact state was restored.  Legacy checkpoints (written
    before ``rng_state`` was saved) would otherwise restart from ``seed`` and
    replay the first iterations' +/-1 deltas, so they get a seed derived from
    the resume iteration instead.
    """
    state = ck.get("rng_state")
    if isinstance(state, list) and len(state) == 3:
        version, internal, gauss = state
        rng.setstate((version, tuple(internal), gauss))
        return True
    rng.seed(int(seed) * 1_000_003 + int(start_iter))
    return False


def _parse_sprt(raw: str):
    if not raw or not raw.strip():
        return None
    parts = [p.strip() for p in raw.split(",")]
    if len(parts) != 2:
        raise ValueError(f"--l2-sprt must look like ELO0,ELO1, got {raw!r}")
    elo0, elo1 = float(parts[0]), float(parts[1])
    if elo1 <= elo0:
        raise ValueError(f"--l2-sprt requires ELO1 > ELO0, got {raw!r}")
    return (elo0, elo1)


def _append_jsonl(path: Path, record: dict) -> None:
    """Append one flushed JSONL record so live/Colab logs stay durable."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n")
        f.flush()


def _is_fuse_drive_path(path: Path) -> bool:
    """Detect Colab Google Drive FUSE mount paths prone to tail-write truncation."""
    s = str(path).replace("\\", "/")
    return s.startswith("/content/drive/")


class DurableJsonlWriter:
    """Persistent, crash-safe JSONL writer with automatic local spooling on Drive FUSE.

    Avoids per-iteration open/close metadata storms on Google Drive FUSE (which can
    cause malformed in-flight lines and multi-thousand-line tail truncation). When the
    destination lives under ``/content/drive/``, writes append to a local ``/tmp`` spool
    file seeded from any existing destination log and atomically sync to Drive on
    ``sync()`` / ``close()``.
    """

    def __init__(self, target_path: Path, *, force_local_spool: bool | None = None) -> None:
        self.target_path = Path(target_path)
        self.target_path.parent.mkdir(parents=True, exist_ok=True)
        use_spool = _is_fuse_drive_path(self.target_path) if force_local_spool is None else bool(force_local_spool)
        self.spool_path: Path | None = None
        if use_spool:
            digest = hashlib.sha1(str(self.target_path).encode("utf-8")).hexdigest()[:12]
            self.spool_path = Path(tempfile.gettempdir()) / f"spsa_spool_{digest}_{self.target_path.name}"
            if self.target_path.is_file():
                shutil.copy2(self.target_path, self.spool_path)
            self._active_path = self.spool_path
        else:
            self._active_path = self.target_path
        self._fp = open(self._active_path, "a", encoding="utf-8", newline="\n")
        self._dirty = False

    def append(self, record: dict) -> None:
        self._fp.write(json.dumps(record, ensure_ascii=False, sort_keys=True, separators=(",", ":")) + "\n")
        self._fp.flush()
        self._dirty = True

    def sync(self) -> None:
        if self._fp.closed:
            return
        self._fp.flush()
        try:
            os.fsync(self._fp.fileno())
        except OSError:
            pass
        if self.spool_path is not None and self._dirty:
            tmp_dst = self.target_path.with_suffix(self.target_path.suffix + ".tmp")
            shutil.copy2(self.spool_path, tmp_dst)
            try:
                with open(tmp_dst, "rb") as tf:
                    os.fsync(tf.fileno())
            except OSError:
                pass
            tmp_dst.replace(self.target_path)
            self._dirty = False

    def close(self) -> None:
        try:
            self.sync()
        finally:
            if not self._fp.closed:
                self._fp.close()


class HCEAsyncSPSAOptimizer:
    """Fishtest classic pair-wise Async SPSA optimizer for runtime HCE weights."""

    def __init__(
        self,
        param_names_seq: list[str],
        initial_params: dict[str, float],
        *,
        total_pairs: int,
        A_ratio: float = 0.1,
        alpha: float = 0.602,
        gamma: float = 0.101,
        r_scale: float = 1.5,
        rng: random.Random | None = None,
    ) -> None:
        self.param_names = list(param_names_seq)
        self.specs = {n: get_spec(n) for n in self.param_names}
        self.theta = {n: float(initial_params[n]) for n in self.param_names}
        self.current_params = quantize_params(self.theta)
        self.iteration = 0
        self.spsa_iteration = 0
        self.total_pairs = max(1, int(total_pairs))
        self.A_ratio = float(A_ratio)
        self.A = self.total_pairs * self.A_ratio
        self.alpha = float(alpha)
        self.gamma = float(gamma)
        self.r_scale = max(1e-6, float(r_scale))
        self.rng = rng if rng is not None else random.Random(42)

    def _c_end(self, name: str) -> float:
        return async_c_end(name)

    def _r_end(self, name: str) -> float:
        return async_r_end(name) * self.r_scale

    def _c_k(self, name: str, k: float) -> float:
        kk = max(1.0, float(k))
        return self._c_end(name) * ((self.total_pairs / kk) ** self.gamma)

    def _a_k(self, name: str, k: float) -> float:
        kk = max(1.0, float(k))
        a_end = self._r_end(name) * (self._c_end(name) ** 2)
        a_base = a_end * ((self.A + self.total_pairs) ** self.alpha)
        return a_base / ((self.A + kk) ** self.alpha)

    def _r_k(self, name: str, k: float) -> float:
        ck = self._c_k(name, k)
        return self._a_k(name, k) / (ck * ck)

    def sample_pair_probe(self, *, k_pair: int | None = None) -> dict:
        """Sample an independent Bernoulli +/-1 perturbation pair around current theta."""
        k = max(1, int(k_pair if k_pair is not None else self.spsa_iteration + 1))
        delta = {n: (1 if self.rng.random() < 0.5 else -1) for n in self.param_names}
        c_k = {}
        theta_plus = {}
        theta_minus = {}
        for n in self.param_names:
            ck = self._c_k(n, k)
            c_k[n] = float(ck)
            pert = ck * delta[n]
            theta_plus[n] = self.theta[n] + pert
            theta_minus[n] = self.theta[n] - pert
        theta_plus_i = quantize_params(clip_params_float(theta_plus))
        theta_minus_i = quantize_params(clip_params_float(theta_minus))
        return {
            "k_probe": int(k),
            "delta": delta,
            "c_k": c_k,
            "theta_plus": theta_plus_i,
            "theta_minus": theta_minus_i,
        }

    def apply_pair_outcome(
        self,
        probe: dict,
        pts_plus: float,
        *,
        match_metadata: dict | None = None,
    ) -> dict:
        """Apply one completed color-swapped pair outcome (2 games -> 1 SPSA step)."""
        self.iteration += 1
        self.spsa_iteration += 1
        k = self.spsa_iteration

        pts_plus = max(0.0, min(2.0, float(pts_plus)))
        pts_minus = 2.0 - pts_plus
        result_score = pts_plus / 2.0
        win_signal = result_score - 0.5
        sample_signal = pts_plus - pts_minus

        delta = probe["delta"]
        c_probe = probe["c_k"]
        raw_updates = {}
        applied_updates = {}
        for n in self.param_names:
            ck = float(c_probe[n])
            ak = self._a_k(n, k)
            raw_upd = (ak / ck) * sample_signal * delta[n]
            spec = self.specs[n]
            prev = self.theta[n]
            nxt = float(max(spec.minimum, min(spec.maximum, prev + raw_upd)))
            self.theta[n] = nxt
            raw_updates[n] = float(raw_upd)
            applied_updates[n] = float(nxt - prev)
        self.current_params = quantize_params(self.theta)

        return {
            "iteration": int(self.iteration),
            "spsa_iteration": int(k),
            "probe_k": int(probe["k_probe"]),
            "match_pairs": 1,
            "total_pairs": int(self.total_pairs),
            "A_ratio": float(self.A_ratio),
            "A": float(self.A),
            "alpha": float(self.alpha),
            "gamma": float(self.gamma),
            "r_scale": float(self.r_scale),
            "delta": {n: int(v) for n, v in delta.items()},
            "c_end": {n: float(self._c_end(n)) for n in self.param_names},
            "r_end": {n: float(self._r_end(n)) for n in self.param_names},
            "c_k": {n: float(c_probe[n]) for n in self.param_names},
            "a_k": {n: float(self._a_k(n, k)) for n in self.param_names},
            "r_k": {n: float(self._a_k(n, k) / (c_probe[n] * c_probe[n])) for n in self.param_names},
            "theta_minus": {n: int(v) for n, v in probe["theta_minus"].items()},
            "theta_plus": {n: int(v) for n, v in probe["theta_plus"].items()},
            "score_plus": float(result_score),
            "signal": float(win_signal),
            "sample_signal": float(sample_signal),
            "match_games": 2,
            "raw_updates": raw_updates,
            "applied_updates": applied_updates,
            "match": dict(match_metadata or {}),
            "updated_params": dict(self.current_params),
            "theta": {n: float(v) for n, v in self.theta.items()},
        }


def _save_async_state(
    path: Path,
    optimizer: HCEAsyncSPSAOptimizer,
    *,
    block_name: str,
    param_names_seq: list[str],
    args,
    log_path: Path,
) -> None:
    """Atomically checkpoint Async HCE SPSA state for seamless --resume."""
    spsa_algo = str(getattr(args, "spsa_algo", "classic") or "classic")
    payload = {
        "async_spsa": True,
        "spsa_algo": spsa_algo,
        "spsa_update_mode": ASYNC_SPSA_UPDATE_MODE if spsa_algo == "classic" else optimizer.ALGO_NAME,
        "spsa_schedule": "fishtest_classic" if spsa_algo == "classic" else "adam_spsa_ema",
        "iteration": int(optimizer.iteration),
        "spsa_iteration": int(optimizer.spsa_iteration),
        "schedule_total_pairs": int(optimizer.total_pairs),
        "block": str(block_name),
        "params": list(param_names_seq),
        "theta": {n: float(v) for n, v in optimizer.theta.items()},
        "current_params": dict(optimizer.current_params),
        "nodes": int(args.nodes),
        "concurrency": int(args.concurrency),
        "tt_mb": int(args.tt_mb),
        "r_scale": float(getattr(optimizer, "r_scale", getattr(args, "r_scale", 1.5))),
        "A_ratio": float(optimizer.A_ratio),
        "A": float(optimizer.A),
        "alpha": float(optimizer.alpha),
        "gamma": float(optimizer.gamma),
        "opening_seed": int(args.opening_seed),
        "base_header": str(getattr(args, "base_header", "") or ""),
        "log": str(log_path),
        "rng_state": _rng_state_to_json(optimizer.rng),
    }
    if hasattr(optimizer, "export_state"):
        payload["adam_state"] = optimizer.export_state()
        payload["ema_params"] = dict(optimizer.ema_params)
        payload["theta_ema"] = {n: float(v) for n, v in optimizer.theta_ema.items()}
    mt_ms = int(getattr(args, "movetime_ms", 0) or 0)
    if mt_ms > 0:
        payload["movetime_ms"] = mt_ms
    save_json(path, payload)


def _load_async_state(
    path: Path,
    optimizer,
    *,
    expected_block: str,
    param_names_seq: list[str],
    args,
    schedule_total_pairs: int,
) -> dict:
    """Restore an Async HCE SPSA checkpoint after strict compatibility checks."""
    state = load_checkpoint(path)
    spsa_algo = str(getattr(args, "spsa_algo", "classic") or "classic")
    if not bool(state.get("async_spsa", False)):
        raise ValueError("checkpoint is batch-mode (not async_spsa); choose a new --state path")
    saved_algo = str(state.get("spsa_algo", "classic"))
    if saved_algo != spsa_algo:
        raise ValueError(f"checkpoint spsa_algo={saved_algo!r} differs from {spsa_algo!r}; choose a new --state path")
    if spsa_algo == "classic" and state.get("spsa_update_mode") != ASYNC_SPSA_UPDATE_MODE:
        raise ValueError("checkpoint spsa_update_mode differs; choose a new --state path")
    if tuple(state.get("params", ())) != tuple(param_names_seq):
        raise ValueError("checkpoint parameter list differs; choose a new --state path")
    if state.get("block") != expected_block:
        raise ValueError(
            f"checkpoint block={state.get('block')!r} differs from {expected_block!r}; "
            "choose a new --state path"
        )
    if int(state.get("schedule_total_pairs", 0)) != int(schedule_total_pairs):
        raise ValueError("checkpoint schedule_total_pairs differs; choose a new --state path")
    if not math.isclose(float(state.get("A_ratio", float("nan"))), float(args.spsa_a_ratio), rel_tol=0.0, abs_tol=1e-12):
        raise ValueError("checkpoint A_ratio differs; choose a new --state path")
    if spsa_algo == "classic" and not math.isclose(float(state.get("r_scale", float("nan"))), float(args.r_scale), rel_tol=0.0, abs_tol=1e-12):
        raise ValueError("checkpoint r_scale differs; choose a new --state path")
    if spsa_algo in ("adam", "adam_ortho") and isinstance(state.get("adam_state"), dict):
        ast = state["adam_state"]
        for key, req_val in (
            ("lr", float(getattr(args, "lr", 0.014))),
            ("beta1", float(getattr(args, "beta1", 0.85))),
            ("beta2", float(getattr(args, "beta2", 0.997))),
            ("ema_decay", float(getattr(args, "ema_decay", 0.9995))),
        ):
            if key in ast and not math.isclose(float(ast[key]), req_val, rel_tol=0.0, abs_tol=1e-12):
                raise ValueError(
                    f"checkpoint adam_state.{key}={ast[key]!r} differs from requested {req_val!r}; "
                    "choose a new --state path"
                )
    for key, expected in (("nodes", int(args.nodes)), ("concurrency", int(args.concurrency))):
        if key in state and int(state[key]) != expected:
            raise ValueError(
                f"checkpoint {key}={state[key]!r} differs from requested {expected!r}; "
                "choose a new --state path"
            )
    if hasattr(optimizer, "restore_state") and isinstance(state.get("adam_state"), dict):
        optimizer.restore_state(state["adam_state"])
    else:
        for n in param_names_seq:
            optimizer.theta[n] = float(state["theta"][n])
        optimizer.current_params = quantize_params(clip_params_float(optimizer.theta))
        optimizer.iteration = int(state.get("iteration", 0))
        optimizer.spsa_iteration = int(state.get("spsa_iteration", optimizer.iteration))
        _restore_rng(optimizer.rng, state, int(args.seed), optimizer.iteration)
    return state


def _run_async_hce_spsa(args) -> int:
    """Run Fishtest-style lock-free parallel pair HCE SPSA with 1 JIT compile."""
    if args.params.strip():
        block_name = select_custom_params(args.params.split(","))
    else:
        block_name = set_active_block(args.block)
    names = param_names()

    backend_req = str(getattr(args, "backend", "auto") or "auto")
    movetime_ms = int(getattr(args, "movetime_ms", 0) or 0)
    cpp_exe_arg = str(getattr(args, "cpp_exe", "") or "").strip()
    if backend_req == "auto":
        from tools.match_core import resolve_cpp_engine_exe

        backend = "cpp" if resolve_cpp_engine_exe(cpp_exe_arg or None) is not None else "inprocess"
    else:
        backend = backend_req

    if args.smoke:
        args.iters = 4
        if not args.schedule_iterations:
            args.schedule_iterations = 8
        if not (backend == "cpp" and movetime_ms > 0):
            args.nodes = 800
        args.concurrency = max(1, min(int(args.concurrency), 2))
        args.tt_mb = min(int(args.tt_mb), 2)
        args.checkpoint_every = 1
        args.log_every = 1

    if backend == "cpp" and int(args.nodes) <= 0 and movetime_ms <= 0:
        raise ValueError("--backend cpp requires --nodes > 0 and/or --movetime-ms > 0")

    args.concurrency = max(1, int(args.concurrency))
    args.tt_mb = max(1, int(args.tt_mb))
    out_dir = Path(args.out_dir) if args.out_dir else (ROOT / f"tournament_analysis/async_spsa_eval_{block_name}")
    if not out_dir.is_absolute():
        out_dir = ROOT / out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    resume_arg = str(args.resume or "").strip()
    is_resume = bool(resume_arg)
    if resume_arg and resume_arg != "__USE_STATE__":
        state_path = Path(resume_arg)
    elif args.state:
        state_path = Path(args.state)
    else:
        state_path = out_dir / "spsa_state.json"
    if not state_path.is_absolute():
        state_path = ROOT / state_path

    log_path = Path(args.log) if args.log else None
    if is_resume and log_path is None and state_path.exists():
        try:
            saved_log = load_checkpoint(state_path).get("log")
            if saved_log:
                log_path = Path(saved_log)
        except (OSError, ValueError, TypeError):
            log_path = None
    if log_path is None:
        log_path = out_dir / "spsa_log.jsonl"
    elif not log_path.is_absolute():
        log_path = ROOT / log_path

    schedule_pairs = int(args.schedule_iterations) if args.schedule_iterations else None
    if is_resume and schedule_pairs is None:
        if not state_path.exists():
            raise FileNotFoundError(f"--resume requires an existing state file: {state_path}")
        schedule_pairs = int(load_checkpoint(state_path)["schedule_total_pairs"])
    if schedule_pairs is None:
        schedule_pairs = int(args.iters) if int(args.iters) > 0 else 40000
    if schedule_pairs <= 0:
        raise ValueError("--schedule-iterations must be positive")
    spsa_algo = str(getattr(args, "spsa_algo", "classic") or "classic")
    is_adam = spsa_algo in ("adam", "adam_ortho")
    if getattr(args, "spsa_a_ratio", None) is None:
        args.spsa_a_ratio = 0.15 if is_adam else 0.1
    if float(args.spsa_a_ratio) < 0.0:
        raise ValueError("--spsa-a-ratio must be non-negative")
    if float(args.r_scale) <= 0.0:
        raise ValueError("--r-scale must be positive")

    rng = random.Random(int(args.seed))
    base_header = str(getattr(args, "base_header", "") or "").strip() or None
    if base_header is None and backend == "cpp":
        from tune_eval_match.header_sync import default_cpp_header

        def_hdr = default_cpp_header(ROOT)
        if def_hdr.is_file():
            base_header = str(def_hdr)
    initial = default_params(base_header=base_header)
    initial_int = {n: int(round(initial[n])) for n in names}
    if is_adam:
        from tune_eval_match.sota_spsa import AdamOrthogonalSPSA

        use_ortho = bool(getattr(args, "ortho_probes", False)) and not bool(
            getattr(args, "no_ortho_probes", False)
        )
        optimizer = AdamOrthogonalSPSA(
            names,
            initial,
            bounds_map={n: bounds(n) for n in names},
            c_end_map={n: async_c_end(n) for n in names},
            total_pairs=schedule_pairs,
            A_ratio=float(args.spsa_a_ratio),
            alpha=float(args.alpha),
            gamma=float(args.gamma),
            lr=float(getattr(args, "lr", 0.014)),
            beta1=float(getattr(args, "beta1", 0.85)),
            beta2=float(getattr(args, "beta2", 0.997)),
            ema_decay=float(getattr(args, "ema_decay", 0.9995)),
            ortho_probes=use_ortho,
            stochastic_round=True,
            rng=rng,
        )
    else:
        optimizer = HCEAsyncSPSAOptimizer(
            names,
            initial,
            total_pairs=schedule_pairs,
            A_ratio=float(args.spsa_a_ratio),
            alpha=float(args.alpha),
            gamma=float(args.gamma),
            r_scale=float(args.r_scale),
            rng=rng,
        )
    if is_resume:
        if not state_path.exists():
            raise FileNotFoundError(f"--resume requires an existing state file: {state_path}")
        _load_async_state(
            state_path,
            optimizer,
            expected_block=block_name,
            param_names_seq=names,
            args=args,
            schedule_total_pairs=schedule_pairs,
        )
        print(
            f"[async-hce-spsa] resumed iteration={optimizer.iteration} "
            f"(schedule={optimizer.spsa_iteration}/{optimizer.total_pairs}) from {state_path}",
            flush=True,
        )

    from tune_eval_match.header_sync import load_openings_epd, resolve_default_openings_path  # noqa: E402

    openings_path = resolve_default_openings_path(args.openings or None, prefer_uho=True, repo_root=ROOT)
    openings = list(load_openings_epd(openings_path, limit=int(args.openings_limit)))
    openings_seed = int(args.opening_seed) if int(args.opening_seed) != 20261119 else ASYNC_OPENING_SHUFFLE_SEED
    random.Random(openings_seed).shuffle(openings)

    worker_pool = None
    spsa_pool = None
    play_match_pair = None
    set_eval_params = None
    log_backend = "inprocess"

    if backend in ("cpp", "uci"):
        from tools.match_core import TournamentSpsaPool

        spsa_pool = TournamentSpsaPool(
            mode="eval",
            index_map=EVAL_PARAM_INDEX,
            backend=backend,
            concurrency=args.concurrency,
            tt_mb=args.tt_mb,
            threads=1,
            exe_path=cpp_exe_arg or None,
        )
        if not args.no_verify and not spsa_pool.verify_live():
            spsa_pool.close()
            print("ERROR: C++ EvalWeights live mutation check failed — abort.", flush=True)
            return 2
        adjudicate = bool(args.adjudicate)
        log_backend = spsa_pool.backend_label
    else:
        from tune_eval_match.inprocess_match import (  # noqa: E402
            make_worker_pool,
            play_match_pair as _play_match_pair,
            set_eval_params as _set_eval_params,
            verify_live_weights,
            warmup_jit,
        )

        play_match_pair = _play_match_pair
        set_eval_params = _set_eval_params
        worker_pool = make_worker_pool(args.concurrency, tt_mb=args.tt_mb)
        warmup_nodes = min(5000, max(1500, int(args.nodes)))
        warmup_jit(worker_pool[0][0], nodes=warmup_nodes)
        warmup_jit(worker_pool[0][1], nodes=min(1500, warmup_nodes))
        for i, (wa, wb) in enumerate(worker_pool[1:], start=1):
            print(f"[async-hce-spsa] touch worker {i + 1}/{args.concurrency}...", flush=True)
            warmup_jit(wa, nodes=min(800, warmup_nodes))
            warmup_jit(wb, nodes=min(800, warmup_nodes))

        if not args.no_verify:
            if not verify_live_weights(worker_pool[0][0]):
                print("ERROR: eval_weights mutation not visible to Numba — abort.", flush=True)
                return 2
            set_eval_params(worker_pool[0][0], optimizer.current_params)
        adjudicate = {} if args.adjudicate else None

    pairs_to_run = max(0, int(args.iters))
    target_iterations = optimizer.iteration + pairs_to_run
    checkpoint_every = max(1, int(args.checkpoint_every))
    log_every = max(1, int(args.log_every))

    start_record = {
        "event": "resume" if is_resume else "start",
        "timestamp": time.time(),
        "iteration": int(optimizer.iteration),
        "backend": log_backend,
        "async_spsa": True,
        "profile": block_name,
        "block": block_name,
        "params": list(names),
        "games": 2,
        "nodes": int(args.nodes),
        "concurrency": int(args.concurrency),
        "r_scale": float(getattr(optimizer, "r_scale", getattr(args, "r_scale", 1.5))),
        "spsa_algo": spsa_algo,
        "spsa_update_mode": ASYNC_SPSA_UPDATE_MODE if spsa_algo == "classic" else optimizer.ALGO_NAME,
        "spsa_schedule": "fishtest_classic" if spsa_algo == "classic" else "adam_spsa_ema",
        "base_header": base_header or "",
        "schedule_total_pairs": int(optimizer.total_pairs),
        "spsa_iteration": int(optimizer.spsa_iteration),
        "total_pairs": int(optimizer.total_pairs),
        "A_ratio": float(optimizer.A_ratio),
        "A": float(optimizer.A),
        "alpha": float(optimizer.alpha),
        "gamma": float(optimizer.gamma),
        "tt_mb": int(args.tt_mb),
        "opening_seed": int(openings_seed),
        "seed": int(args.seed),
        "state": str(state_path),
        "log": str(log_path),
        "current_params": dict(optimizer.current_params),
    }
    if is_adam:
        start_record["lr"] = float(optimizer.lr)
        start_record["lr_exp"] = float(optimizer.lr_exp)
        start_record["beta1"] = float(optimizer.beta1)
        start_record["beta2"] = float(optimizer.beta2)
        start_record["ema_decay"] = float(optimizer.ema_decay)
        start_record["ortho_probes"] = bool(optimizer.ortho_probes)
    if movetime_ms > 0:
        start_record["movetime_ms"] = movetime_ms
    log_writer = DurableJsonlWriter(log_path)
    log_writer.append(start_record)
    log_writer.sync()
    tc_str = f"nodes={args.nodes}" if movetime_ms <= 0 else (
        f"movetime={movetime_ms}ms" if int(args.nodes) <= 0 else f"nodes={args.nodes},movetime={movetime_ms}ms"
    )
    print(
        f"[async-hce-spsa] algo={spsa_algo} backend={log_backend} block={block_name} ({len(names)} params) "
        f"pairs={pairs_to_run} schedule={optimizer.total_pairs} {tc_str} "
        f"c={args.concurrency} book={openings_path.name}({len(openings)}) "
        f"{'lr=' + str(optimizer.lr) + f' b1={optimizer.beta1} b2={optimizer.beta2} ema={optimizer.ema_decay} A_ratio={optimizer.A_ratio} ortho={optimizer.ortho_probes}' if is_adam else 'r_scale=' + str(optimizer.r_scale)} "
        f"adjudicate={bool(args.adjudicate)}"
        f"{' base_hdr=' + base_header if base_header else ''}"
        f"{' [fuse-spool]' if log_writer.spool_path is not None else ''}",
        flush=True,
    )

    state_lock = threading.Lock()
    stop_event = threading.Event()
    base_spsa_iter = int(optimizer.spsa_iteration)
    dispatched = {"count": 0}
    completed = {"count": 0}
    errors: list = []
    recent_scores: list[float] = []
    start_time = time.time()

    def _persist_all() -> None:
        log_writer.sync()
        _save_async_state(
            state_path,
            optimizer,
            block_name=block_name,
            param_names_seq=names,
            args=args,
            log_path=log_path,
        )
        latest_payload = {
            "block": block_name,
            "async_spsa": True,
            "spsa_algo": spsa_algo,
            "base_header": base_header or "",
            "iter": int(optimizer.iteration),
            "spsa_iteration": int(optimizer.spsa_iteration),
            "theta": dict(optimizer.theta),
            "theta_int": dict(optimizer.current_params),
        }
        if hasattr(optimizer, "ema_params"):
            latest_payload["theta_ema"] = dict(optimizer.theta_ema)
            latest_payload["ema_params"] = dict(optimizer.ema_params)
        save_json(out_dir / "latest_params.json", latest_payload)
        export_hdr = str(getattr(args, "export_header", "") or "").strip()
        if export_hdr and base_header:
            from tune_eval_match.header_sync import export_patched_header

            deploy_params = optimizer.ema_params if hasattr(optimizer, "ema_params") else optimizer.current_params
            export_patched_header(
                base_header,
                deploy_params,
                export_hdr,
                banner_note=f"spsa({spsa_algo}) block={block_name} iter={optimizer.iteration}",
            )

    def _worker_loop(worker_id: int) -> None:
        while not stop_event.is_set():
            with state_lock:
                if stop_event.is_set() or dispatched["count"] >= pairs_to_run:
                    return
                dispatched["count"] += 1
                pair_idx = base_spsa_iter + dispatched["count"]
                opening_idx = (pair_idx - 1) % len(openings)
                opening = openings[opening_idx]
                probe = optimizer.sample_pair_probe(k_pair=pair_idx)

            t_pair = time.time()
            pair_nodes = 0
            pair_plies = None
            try:
                if spsa_pool is not None:
                    pts_minus, pts_plus, g1_plies, g2_plies, pair_nodes, elapsed_pair = spsa_pool.play_pair(
                        worker_id,
                        opening,
                        probe["theta_minus"],
                        probe["theta_plus"],
                        nodes=int(args.nodes),
                        movetime_ms=movetime_ms,
                        adjudicate=bool(adjudicate),
                    )
                    pair_plies = [int(g1_plies), int(g2_plies)]
                else:
                    ctx_minus, ctx_plus = worker_pool[worker_id]
                    set_eval_params(ctx_minus, probe["theta_minus"])
                    set_eval_params(ctx_plus, probe["theta_plus"])
                    pts_minus, pts_plus = play_match_pair(
                        opening,
                        ctx_minus,
                        ctx_plus,
                        nodes=int(args.nodes),
                        adjudicate=adjudicate,
                    )
                    elapsed_pair = time.time() - t_pair
            except Exception as exc:
                stop_event.set()
                tb = traceback.format_exc()
                with state_lock:
                    errors.append((worker_id, pair_idx, exc, tb))
                return

            penta_idx = min(4, max(0, int(round(pts_plus * 2.0))))
            penta = [1 if i == penta_idx else 0 for i in range(5)]
            match_meta = {
                "games": 2,
                "pairs": 1,
                "score_a": float(pts_minus / 2.0),
                "score_b": float(pts_plus / 2.0),
                "pts_a": float(pts_minus),
                "pts_b": float(pts_plus),
                "penta": penta,
                "opening_idx": int(opening_idx),
                "worker_id": int(worker_id),
                "elapsed_s": round(elapsed_pair, 4),
            }
            if pair_plies is not None:
                match_meta["nodes"] = int(pair_nodes)
                match_meta["plies"] = pair_plies

            with state_lock:
                step_record = optimizer.apply_pair_outcome(
                    probe, pts_plus, match_metadata=match_meta
                )
                iter_record = {
                    "event": "iteration",
                    "timestamp": round(time.time(), 3),
                    "backend": log_backend,
                    "async_spsa": True,
                    "profile": block_name,
                    "block": block_name,
                    "games": 2,
                    "nodes": int(args.nodes),
                    "concurrency": int(args.concurrency),
                    **step_record,
                }
                if movetime_ms > 0:
                    iter_record["movetime_ms"] = movetime_ms
                log_writer.append(iter_record)
                completed["count"] += 1
                done_now = completed["count"]
                recent_scores.append(step_record["score_plus"])
                if len(recent_scores) > 100:
                    del recent_scores[0]
                if done_now % checkpoint_every == 0 or optimizer.iteration >= target_iterations:
                    _persist_all()
                if done_now % log_every == 0 or done_now == pairs_to_run:
                    elapsed = max(1e-6, time.time() - start_time)
                    rate_ps = done_now / elapsed
                    eta_m = ((pairs_to_run - done_now) / rate_ps) / 60.0 if rate_ps > 0 else 0.0
                    mean_recent = sum(recent_scores) / len(recent_scores)
                    deploy_p = optimizer.ema_params if hasattr(optimizer, "ema_params") else optimizer.current_params
                    diffs = {
                        n: int(deploy_p[n]) - int(initial_int[n])
                        for n in names
                        if int(deploy_p[n]) != int(initial_int[n])
                    }
                    top_diffs = dict(
                        sorted(diffs.items(), key=lambda kv: abs(kv[1]), reverse=True)[:5]
                    )
                    at_bounds = [
                        n
                        for n in names
                        if optimizer.theta[n] <= bounds(n)[0] + 1e-6
                        or optimizer.theta[n] >= bounds(n)[1] - 1e-6
                    ]
                    bnd_str = f" bounds={at_bounds}" if at_bounds else ""
                    print(
                        f"[async-hce-spsa] pair {optimizer.iteration}/{target_iterations} "
                        f"(schedule {optimizer.spsa_iteration}/{optimizer.total_pairs}) "
                        f"rate={rate_ps:.2f} pairs/s ({rate_ps * 2:.2f} g/s) "
                        f"ETA={eta_m:.1f}m score+={step_record['score_plus']:.2f} "
                        f"recent100={mean_recent:.3f} top_deltas={top_diffs}{bnd_str}",
                        flush=True,
                    )

    try:
        with concurrent.futures.ThreadPoolExecutor(max_workers=args.concurrency) as executor:
            futures = [executor.submit(_worker_loop, wid) for wid in range(args.concurrency)]
            for fut in concurrent.futures.as_completed(futures):
                fut.result()
    except KeyboardInterrupt:
        stop_event.set()
        print("\n[async-hce-spsa] interrupted; saving checkpoint...", flush=True)
        raise
    finally:
        with state_lock:
            _persist_all()
            log_writer.close()
        if spsa_pool is not None:
            spsa_pool.close()

    if errors:
        worker_id, pair_idx, exc, tb = errors[0]
        raise RuntimeError(
            f"async HCE SPSA worker {worker_id} failed on pair {pair_idx}: {exc}\n{tb}"
        ) from exc
    return 0


def _print_blocks_and_params() -> None:
    print("Available Match-SPSA blocks (with live constants defaults):")
    for bname, spec_map in BLOCKS.items():
        set_active_block(bname)
        live = default_params()
        print(f"\n[{bname}] ({len(spec_map)} params)")
        for pname, (_, lo, hi, c, r) in spec_map.items():
            print(f"  {pname:32s} cur={int(live[pname]):6d}  bounds=[{lo:g}, {hi:g}]  c={c:g}  r_end={r:g}")
    print(f"\nTotal runtime-wired eval params in EVAL_PARAM_INDEX: {len(EVAL_PARAM_INDEX)}")


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="In-process match SPSA for HCE eval weights")
    p.add_argument("--list-blocks", action="store_true", help="List all blocks with live defaults and exit")
    p.add_argument("--block", type=str, default="threats_mg", choices=sorted(BLOCKS.keys()),
                   help="SPSA parameter block (ignored if --params is passed)")
    p.add_argument("--profile", type=str, default="", choices=[""] + sorted(BLOCKS.keys()),
                   help="Alias for --block (mirrors tune_search CLI)")
    p.add_argument("--params", type=str, default="",
                   help="Optional comma-separated custom parameter list from EVAL_PARAM_INDEX")
    # Async Fishtest SPSA options
    p.add_argument("--async-spsa", action="store_true",
                   help="Fishtest-style async pair-wise SPSA (1 color-swapped pair per update)")
    p.add_argument("--spsa-algo", type=str, default="classic", choices=("classic", "adam", "adam_ortho"),
                   help="Async SPSA algorithm: classic (Fishtest) or adam / adam_ortho (Calibrated Normalized Adam-SPSA + Stochastic Rounding + EMA)")
    p.add_argument("--lr", type=float, default=0.014,
                   help="Normalized learning rate for Adam-SPSA (default: 0.014 -> RW1sigma ~0.96c @ N=20k)")
    p.add_argument("--beta1", type=float, default=0.85,
                   help="Adam momentum beta1 (default: 0.85)")
    p.add_argument("--beta2", type=float, default=0.997,
                   help="Adam RMSProp beta2 (default: 0.997 -> ~333-pair variance window)")
    p.add_argument("--ema-decay", type=float, default=0.9995,
                   help="Bias-corrected Polyak-Ruppert EMA decay (default: 0.9995 -> ~2,000-pair tail window)")
    p.add_argument("--ortho-probes", action="store_true",
                   help="Enable orthogonal block-QR perturbations (default: off, Rademacher +-1 preferred under high match noise)")
    p.add_argument("--no-ortho-probes", action="store_true",
                   help="Force Rademacher +-1 perturbations (default behavior; kept for CLI compatibility)")
    p.add_argument("--base-header", type=str, default="",
                   help="Optional C++ HCE header (e.g. cpp_engine/src/v11_headers/hce_params_v11_kb_lam80.h) to read exact initial DEFAULT_EVAL_WEIGHTS")
    p.add_argument("--export-header", type=str, default="",
                   help="Optional output C++ header path to auto-patch with tuned DEFAULT_EVAL_WEIGHTS (requires --base-header)")
    p.add_argument("--backend", type=str, default="auto", choices=("auto", "cpp", "inprocess"),
                   help="Match execution backend: auto (prefer cpp_engine when built, else Numba inprocess), cpp, or inprocess")
    p.add_argument("--movetime-ms", type=int, default=0,
                   help="Optional fixed movetime per move in ms (supported by --backend cpp; 0=disabled)")
    p.add_argument("--cpp-exe", type=str, default="",
                   help="Optional explicit path to chess_cpp executable (auto-detects cpp_engine/chess_cpp)")
    p.add_argument("--schedule-iterations", type=int, default=0,
                   help="Async SPSA schedule horizon N (keep fixed across --resume runs)")
    p.add_argument("--r-scale", type=float, default=1.5,
                   help="Multiplier on Fishtest canonical r_end=0.002 in --async-spsa mode")
    p.add_argument("--spsa-a-ratio", type=float, default=None,
                   help="Stability ratio A / N for --async-spsa (default: 0.15 for adam, 0.10 for classic)")
    p.add_argument("--checkpoint-every", type=int, default=20,
                   help="Checkpoint interval in completed pairs for --async-spsa")
    p.add_argument("--log-every", type=int, default=20,
                   help="Progress print interval in completed pairs for --async-spsa")
    p.add_argument("--state", type=str, default="",
                   help="Async SPSA state file path (defaults to <out-dir>/spsa_state.json)")
    p.add_argument("--log", type=str, default="",
                   help="Async SPSA JSONL log path (defaults to <out-dir>/spsa_log.jsonl)")
    # L1 / L2 Match Protocol (defaults match 80k L1 -> 200k L2 -> 400k final verify)
    p.add_argument("--games", type=int, default=500, help="Games per SPSA iteration (L1)")
    p.add_argument("--nodes", type=int, default=80000, help="Fixed nodes per move (L1)")
    p.add_argument("--iters", type=int, default=200, help="SPSA iterations (0 = infinite in batch mode)")
    p.add_argument("--iter", type=int, default=0, help="Alias for --iters (mirrors tune_search CLI)")
    p.add_argument("--A", type=float, default=25.0, help="SPSA A stability constant")
    p.add_argument("--alpha", type=float, default=0.602, help="SPSA alpha")
    p.add_argument("--gamma", type=float, default=0.101, help="SPSA gamma")
    p.add_argument("--seed", type=int, default=42, help="RNG seed for SPSA ±1 perturbations")
    p.add_argument("--tt-mb", type=int, default=8,
                   help="TT size per SearchContext in MB (8MB recommended for 80k-200k nodes)")
    p.add_argument("-c", "--concurrency", type=int, default=default_concurrency(),
                   help="Parallel opening-pairs via ThreadPool of independent SearchContext pairs")
    p.add_argument("--openings", type=str, default="", help="EPD/FEN openings file (defaults to data/openings.epd)")
    p.add_argument("--openings-limit", type=int, default=0,
                   help="Max openings to load (0 = load all positions in file)")
    p.add_argument("--opening-seed", type=int, default=20261119,
                   help="Private RNG seed for shuffling openings (decoupled from SPSA delta seed)")
    p.add_argument("--l2-holdout-frac", type=float, default=0.25,
                   help="Fraction of shuffled openings reserved exclusively for L2 validation")
    p.add_argument("--out-dir", type=str, default="",
                   help="Output directory (defaults to tournament_analysis/spsa_eval_<block>)")
    p.add_argument("--resume", nargs="?", const="__USE_STATE__", default="",
                   help="checkpoint.json path (batch) or flag using --state (--async-spsa)")
    p.add_argument("--ckpt-every", type=int, default=2)
    p.add_argument("--log-every-games", type=int, default=40)
    # L2 Gate Settings
    p.add_argument("--l2-every", type=int, default=10, help="L2 accept every N L1 iters (0=off)")
    p.add_argument("--l2-games", type=int, default=500, help="Max games for L2 accept match")
    p.add_argument("--l2-nodes", type=int, default=200000, help="Nodes per move for L2 validation")
    p.add_argument("--l2-batch-games", type=int, default=100,
                   help="Run L2 in batches of N games for Elo/CI/SPRT tracking")
    p.add_argument("--l2-candidate", type=str, default="tail", choices=("tail", "latest"),
                   help="Evaluate window tail-averaged θ (recommended) or latest θ at L2")
    p.add_argument("--l2-min-score", type=float, default=0.510,
                   help="Minimum L2 score vs best to accept when SPRT is off or reaches cap (default 0.510 ≈ +7 Elo)")
    p.add_argument("--l2-sprt", type=str, default="",
                   help="Optional pentanomial SPRT bounds ELO0,ELO1 for L2 (e.g. '0,10' or '-3,5')")
    p.add_argument("--sprt-alpha", type=float, default=0.05)
    p.add_argument("--sprt-beta", type=float, default=0.05)
    p.add_argument("--l2-early-trash-games", type=int, default=150,
                   help="L2 early-trash: after this many games, if score < threshold -> reject")
    p.add_argument("--l2-early-trash-score", type=float, default=0.45,
                   help="L2 early-trash score upper bound")
    p.add_argument("--l2-stop-after-fails", type=int, default=3,
                   help="Stop SPSA after this many consecutive L2 rejects (0=never stop)")
    # Adjudication
    p.add_argument("--adjudicate", action="store_true", default=True,
                   help="Use score-based win/draw adjudication (default: on)")
    p.add_argument("--no-adjudicate", action="store_true", help="Disable score adjudication")
    # Legacy phase2 flags kept opt-in (default OFF so user settings are never silently clobbered)
    p.add_argument("--phase2-after-l2", action="store_true", default=False,
                   help="Opt-in: switch protocol after first L2")
    p.add_argument("--no-phase2-after-l2", action="store_true", help="Legacy no-op (phase2 is off by default)")
    p.add_argument("--phase2-c", type=int, default=default_concurrency())
    p.add_argument("--phase2-games", type=int, default=500)
    p.add_argument("--phase2-nodes", type=int, default=80000)
    p.add_argument("--phase2-l2-games", type=int, default=500)
    p.add_argument("--phase2-l2-nodes", type=int, default=200000)
    # Smoke / verification
    p.add_argument("--smoke", action="store_true", help="Tiny run for end-to-end wiring check")
    p.add_argument("--no-verify", action="store_true")
    args = p.parse_args(argv)

    if args.list_blocks:
        _print_blocks_and_params()
        return 0

    if args.profile:
        args.block = args.profile
    if args.iter > 0:
        args.iters = args.iter
    if args.no_adjudicate:
        args.adjudicate = False
    if args.no_phase2_after_l2:
        args.phase2_after_l2 = False

    if args.async_spsa:
        try:
            return _run_async_hce_spsa(args)
        except (ValueError, FileNotFoundError) as exc:
            p.error(str(exc))

    try:
        l2_sprt = _parse_sprt(args.l2_sprt)
    except ValueError as exc:
        p.error(str(exc))

    if args.params.strip():
        block_name = select_custom_params(args.params.split(","))
    else:
        block_name = set_active_block(args.block)

    names = param_names()
    print(f"[block] active={block_name} ({len(names)} params): {names}", flush=True)

    if args.smoke:
        args.games = 4
        args.nodes = 800
        args.iters = 3
        args.l2_every = 2
        args.l2_games = 4
        args.l2_nodes = 800
        args.l2_batch_games = 4
        args.l2_early_trash_games = 0
        args.ckpt_every = 1
        args.log_every_games = 4
        args.concurrency = max(1, min(args.concurrency, 2))
        args.tt_mb = min(args.tt_mb, 2)

    args.concurrency = max(1, int(args.concurrency))
    args.tt_mb = max(1, int(args.tt_mb))
    args.games = max(2, int(args.games) - (int(args.games) % 2))
    args.l2_games = max(2, int(args.l2_games) - (int(args.l2_games) % 2))
    args.l2_batch_games = max(2, int(args.l2_batch_games) - (int(args.l2_batch_games) % 2))

    if not args.out_dir:
        args.out_dir = f"tournament_analysis/spsa_eval_{block_name}"
    out_dir = Path(args.out_dir)
    if not out_dir.is_absolute():
        out_dir = ROOT / out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    log_path = out_dir / "spsa_log.jsonl"
    ckpt_path = out_dir / "checkpoint.json"
    best_path = out_dir / "best_params.json"
    patch_path = out_dir / "best_constants_diff.txt"

    from tune_eval_match.inprocess_match import (  # noqa: E402
        expand_worker_pool,
        load_openings,
        make_worker_pool,
        run_match,
        set_eval_params,
        verify_live_weights,
        warmup_jit,
    )

    rng = random.Random(args.seed)

    # --- State ---
    start_iter = 0
    theta = default_params()
    best_theta = dict(theta)
    best_l2_score = 0.5
    history_scores: list[float] = []
    window_thetas: list[dict] = []
    raw_updates: dict[str, list[float]] = {n: [] for n in names}
    l2_count = 0
    l2_fail_streak = 0
    l2_skip_no_int = 0
    last_l2_gate_iter = -1
    l1_opening_offset = 0
    l2_opening_offset = 0
    phase2_active = False

    if args.resume:
        resume_file = ckpt_path if args.resume == "__USE_STATE__" else Path(args.resume)
        ck = load_checkpoint(resume_file)
        theta = clip_params_float(ck["theta"])
        if ck.get("best_theta_int"):
            best_theta = best_from_l2_ints(ck["best_theta_int"])
        else:
            best_theta = best_from_l2_ints(quantize_params(clip_params_float(ck.get("best_theta", theta))))
        best_l2_score = float(ck.get("best_l2_score", 0.5))
        start_iter = int(ck.get("iter", 0))
        l2_count = int(ck.get("l2_count", 0))
        l2_fail_streak = int(ck.get("l2_fail_streak", 0))
        l2_skip_no_int = int(ck.get("l2_skip_no_int", 0))
        last_l2_gate_iter = int(ck.get("last_l2_gate_iter", -1))
        l1_opening_offset = int(ck.get("l1_opening_offset", start_iter * max(1, args.games // 2)))
        l2_opening_offset = int(ck.get("l2_opening_offset", l2_count * max(1, args.l2_games // 2)))
        window_thetas = [clip_params_float(t) for t in ck.get("window_thetas", [])]
        if isinstance(ck.get("raw_updates"), dict):
            for n in names:
                raw_updates[n] = [float(x) for x in ck["raw_updates"].get(n, [])]
        if not _restore_rng(rng, ck, args.seed, start_iter):
            print(
                "[resume] WARNING: checkpoint has no rng_state (legacy); "
                f"reseeded perturbation RNG from seed+iter={start_iter}",
                flush=True,
            )
        phase2_active = bool(ck.get("phase2_active", False))
        print(
            f"[resume] iter={start_iter} l1_off={l1_opening_offset} "
            f"l2_off={l2_opening_offset} from {args.resume}",
            flush=True,
        )

    openings_path = Path(args.openings) if args.openings else None
    openings = list(load_openings(openings_path, limit=int(args.openings_limit)))
    random.Random(int(args.opening_seed)).shuffle(openings)
    if len(openings) >= 200 and 0.0 < args.l2_holdout_frac < 0.8:
        split = max(1, int(round(len(openings) * (1.0 - float(args.l2_holdout_frac)))))
        l1_openings = openings[:split]
        l2_openings = openings[split:]
    else:
        l1_openings = openings
        l2_openings = openings
    print(
        f"[openings] total={len(openings)} l1={len(l1_openings)} l2_holdout={len(l2_openings)} "
        f"adjudicate={args.adjudicate}",
        flush=True,
    )

    # --- One-time engine construction + single JIT ---
    print(
        f"[init] building worker pool concurrency={args.concurrency} tt={args.tt_mb}MB "
        f"(one process, one JIT)...",
        flush=True,
    )
    worker_pool = make_worker_pool(args.concurrency, tt_mb=args.tt_mb)
    warmup_jit(worker_pool[0][0], nodes=min(5000, max(1500, args.nodes)))
    warmup_jit(worker_pool[0][1], nodes=min(1500, args.nodes))
    for i, (wa, wb) in enumerate(worker_pool[1:], start=1):
        print(f"[warmup] worker {i} touch...", flush=True)
        warmup_jit(wa, nodes=min(800, args.nodes))
        warmup_jit(wb, nodes=min(800, args.nodes))

    if not args.no_verify:
        if not verify_live_weights(worker_pool[0][0]):
            print("ERROR: eval_weights mutation not visible to Numba — abort.", flush=True)
            return 2
        set_eval_params(worker_pool[0][0], quantize_params(theta))

    meta = {
        "started_at": datetime.now(timezone.utc).isoformat(),
        "block": active_block(),
        "games": args.games,
        "nodes": args.nodes,
        "iters": args.iters,
        "concurrency": args.concurrency,
        "tt_mb": args.tt_mb,
        "A": args.A,
        "alpha": args.alpha,
        "gamma": args.gamma,
        "seed": args.seed,
        "opening_seed": args.opening_seed,
        "adjudicate": bool(args.adjudicate),
        "params": names,
        "initial_theta": dict(theta),
        "bounds": {n: list(bounds(n)) for n in names},
        "r_end": {n: r_end(n) for n in names},
        "c": {n: step_c(n) for n in names},
        "theta_mode": "float_accumulate_quantize_on_apply",
        "l2_every": args.l2_every,
        "l2_games": args.l2_games,
        "l2_nodes": args.l2_nodes,
        "l2_candidate": args.l2_candidate,
        "l2_min_score": args.l2_min_score,
        "l2_sprt": l2_sprt,
        "pid": os.getpid(),
    }
    save_json(out_dir / "run_meta.json", meta)
    print(json.dumps(meta, indent=2, ensure_ascii=False), flush=True)
    print(f"[run] log={log_path}", flush=True)

    adjudicate_cfg = {} if args.adjudicate else None
    iter_i = start_iter
    max_iters = args.iters if args.iters > 0 else 10**9
    t_run0 = time.time()

    def _save_checkpoint(next_iter: int, stopped_reason: str | None = None) -> None:
        """``next_iter`` = first iteration to run on resume (completed iters count)."""
        payload = {
            "iter": int(next_iter),
            "rng_state": _rng_state_to_json(rng),
            "block": active_block(),
            "params": names,
            "theta": theta,
            "theta_int": quantize_params(theta),
            "best_theta": best_theta,
            "best_theta_int": quantize_params(best_theta),
            "best_l2_score": best_l2_score,
            "recent_scores": history_scores[-50:],
            "window_thetas": window_thetas[-50:],
            "raw_updates": {n: raw_updates[n][-200:] for n in names},
            "elapsed_run_s": time.time() - t_run0,
            "l2_count": l2_count,
            "l2_fail_streak": l2_fail_streak,
            "l2_skip_no_int": l2_skip_no_int,
            "last_l2_gate_iter": last_l2_gate_iter,
            "l1_opening_offset": l1_opening_offset,
            "l2_opening_offset": l2_opening_offset,
            "phase2_active": phase2_active,
            "games": args.games,
            "nodes": args.nodes,
            "l2_games": args.l2_games,
            "l2_nodes": args.l2_nodes,
            "concurrency": args.concurrency,
            "meta": meta,
        }
        if stopped_reason:
            payload["stopped_reason"] = stopped_reason
        save_json(ckpt_path, payload)

    while iter_i < max_iters:
        delta = {n: (1 if rng.random() < 0.5 else -1) for n in names}
        c_k = {}
        a_k = {}
        theta_p = {}
        theta_m = {}
        for n in names:
            c = step_c(n) / ((iter_i + 1) ** args.gamma)
            c_k[n] = c
            a0 = spsa_a_end(step_c(n), r_end(n)) * ((args.A + 1) ** args.alpha)
            a = a0 / ((args.A + iter_i + 1) ** args.alpha)
            a_k[n] = a
            theta_p[n] = theta[n] + c * delta[n]
            theta_m[n] = theta[n] - c * delta[n]
        theta_p = clip_params_float(theta_p)
        theta_m = clip_params_float(theta_m)
        theta_p_i = quantize_params(theta_p)
        theta_m_i = quantize_params(theta_m)

        print(
            f"\n=== SPSA iter {iter_i}  games={args.games} nodes={args.nodes} "
            f"c={args.concurrency} l1_off={l1_opening_offset} ===",
            flush=True,
        )
        match = run_match(
            theta_m_i,
            theta_p_i,
            openings=l1_openings,
            nodes=args.nodes,
            games=args.games,
            log_every=args.log_every_games,
            worker_pool=worker_pool,
            concurrency=args.concurrency,
            opening_offset=l1_opening_offset,
            adjudicate=adjudicate_cfg,
        )
        l1_opening_offset += max(1, int(match["games"]) // 2)

        score_plus = float(match["score_b"])
        y_diff = 2.0 * score_plus - 1.0
        elo = elo_from_score(score_plus)

        new_theta = {}
        step_l1 = 0.0
        for n in names:
            g = y_diff / (2.0 * c_k[n] * delta[n])
            upd = a_k[n] * g
            raw_updates[n].append(upd)
            step_l1 += abs(upd)
            new_theta[n] = theta[n] + upd
        theta = clip_params_float(new_theta)
        theta_i = quantize_params(theta)
        history_scores.append(score_plus)
        window_thetas.append(dict(theta))

        z_map = {n: round(drift_z(raw_updates[n]), 2) for n in names}
        top_z = sorted(z_map.items(), key=lambda kv: abs(kv[1]), reverse=True)[:4]
        top_z_str = " ".join(f"{k}:{v:+.2f}" for k, v in top_z)

        row = {
            "ts": datetime.now(timezone.utc).isoformat(),
            "iter": iter_i,
            "score_plus": score_plus,
            "elo_plus_vs_minus": elo,
            "pts_plus": match["pts_b"],
            "pts_minus": match["pts_a"],
            "penta_plus": match.get("penta_b"),
            "games": match["games"],
            "nodes": args.nodes,
            "opening_offset": match.get("opening_offset"),
            "match_s": match["elapsed_s"],
            "theta": dict(theta),
            "theta_int": dict(theta_i),
            "theta_plus_int": theta_p_i,
            "theta_minus_int": theta_m_i,
            "delta": delta,
            "y_diff": y_diff,
            "step_l1_float": step_l1,
            "drift_z": z_map,
        }
        with open(log_path, "a", encoding="utf-8", newline="\n") as f:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

        print(
            f"[iter {iter_i}] score+={score_plus:.3f} ({elo:+.1f} Elo)  "
            f"games={match['games']} {match['elapsed_s']:.1f}s  "
            f"stepL1={step_l1:.3f}  topZ=[{top_z_str}]",
            flush=True,
        )

        # --- L2 Validation Gate ---
        l2_scheduled = args.l2_every > 0 and (iter_i + 1) % args.l2_every == 0
        if l2_scheduled:
            last_l2_gate_iter = iter_i
            best_i_gate = quantize_params(best_theta)
            tail_theta = _average_tail_thetas(window_thetas, names) if window_thetas else dict(theta)
            tail_i_gate = quantize_params(tail_theta)
            latest_i_gate = quantize_params(theta)
            if args.l2_candidate == "tail":
                if tail_i_gate != best_i_gate:
                    cand_source = "tail"
                    cand_i_gate = tail_i_gate
                else:
                    cand_source = "tail==best->latest"
                    cand_i_gate = latest_i_gate
            else:
                cand_source = "latest"
                cand_i_gate = latest_i_gate

            if cand_i_gate == best_i_gate:
                l2_skip_no_int += 1
                next_gate = iter_i + args.l2_every
                print(
                    f"\n--- L2 SKIP @ iter {iter_i}: cand_int == best_int (no integer change, skips={l2_skip_no_int}) ---",
                    flush=True,
                )
                with open(log_path, "a", encoding="utf-8", newline="\n") as f:
                    f.write(
                        json.dumps(
                            {
                                "ts": datetime.now(timezone.utc).isoformat(),
                                "type": "l2_skip_no_int_change",
                                "iter": iter_i,
                                "next_l2_gate_iter": next_gate,
                                "l2_skip_no_int": l2_skip_no_int,
                                "theta_int": cand_i_gate,
                            },
                            ensure_ascii=False,
                        )
                        + "\n"
                    )
            else:
                print(
                    f"\n--- L2 validate @ iter {iter_i} ({cand_source}): "
                    f"<= {args.l2_games}g @ n{args.l2_nodes} vs best (l2_off={l2_opening_offset}) ---",
                    flush=True,
                )
                print(f"[L2] diffs vs best:\n{format_constants_diff(cand_i_gate)}", flush=True)
                penta_parts: list[list[int]] = []
                pts_cand = 0.0
                pts_best = 0.0
                games_done = 0
                l2_trash = False
                l2_decision = "fixed_cap"
                l2_llr = 0.0
                t_l2_0 = time.time()

                while games_done < args.l2_games:
                    this_batch = min(args.l2_batch_games, args.l2_games - games_done)
                    if this_batch % 2:
                        this_batch += 1
                    res = run_match(
                        best_i_gate,
                        cand_i_gate,
                        openings=l2_openings,
                        nodes=args.l2_nodes,
                        games=this_batch,
                        log_every=max(20, args.log_every_games),
                        worker_pool=worker_pool,
                        concurrency=args.concurrency,
                        opening_offset=l2_opening_offset,
                        adjudicate=adjudicate_cfg,
                    )
                    l2_opening_offset += max(1, int(res["games"]) // 2)
                    penta_parts.append(list(res["penta_b"]))
                    games_done += int(res["games"])
                    pts_cand += float(res["pts_b"])
                    pts_best += float(res["pts_a"])

                    penta_cand = merge_penta(penta_parts)
                    est = elo_estimate(penta_cand)
                    batch_msg = (
                        f"  [L2 batch] games={games_done}/{args.l2_games} "
                        f"score={est['score']:.3f} elo={est['elo']:+.1f}±{est['elo_err']:.1f} "
                        f"penta={penta_cand}"
                    )
                    if l2_sprt is not None:
                        l2_llr = sprt_llr(penta_cand, l2_sprt[0], l2_sprt[1])
                        lo_b, hi_b = sprt_bounds(args.sprt_alpha, args.sprt_beta)
                        l2_decision = sprt_decision(l2_llr, args.sprt_alpha, args.sprt_beta)
                        batch_msg += f" LLR={l2_llr:+.2f} [{lo_b:.2f},{hi_b:.2f}] -> {l2_decision}"
                    print(batch_msg, flush=True)

                    if (
                        args.l2_early_trash_games > 0
                        and games_done >= args.l2_early_trash_games
                        and est["score"] < args.l2_early_trash_score
                    ):
                        l2_trash = True
                        l2_decision = "early_trash"
                        break
                    if l2_sprt is not None and l2_decision != "continue":
                        break

                l2_elapsed = time.time() - t_l2_0
                penta_cand = merge_penta(penta_parts)
                est = elo_estimate(penta_cand)
                l2_score = float(est["score"])
                l2_elo = float(est["elo"])

                if l2_trash:
                    l2_accepted = False
                elif l2_sprt is not None:
                    if l2_decision == "accept_h1":
                        l2_accepted = True
                    elif l2_decision == "accept_h0":
                        l2_accepted = False
                    else:
                        l2_accepted = l2_score >= float(args.l2_min_score)
                        l2_decision = f"cap_score_{'pass' if l2_accepted else 'fail'}"
                else:
                    l2_accepted = l2_score >= float(args.l2_min_score)
                    l2_decision = f"score_{'pass' if l2_accepted else 'fail'}"

                if l2_accepted:
                    best_theta = best_from_l2_ints(cand_i_gate)
                    best_l2_score = l2_score
                    l2_fail_streak = 0
                    window_thetas.clear()
                    diff_txt = format_constants_diff(cand_i_gate)
                    save_json(
                        best_path,
                        {
                            "block": active_block(),
                            "theta": best_theta,
                            "theta_int": dict(cand_i_gate),
                            "cand_source": cand_source,
                            "l2_score": best_l2_score,
                            "l2_elo": l2_elo,
                            "l2_elo_err95": est["elo_err"],
                            "l2_penta": penta_cand,
                            "l2_decision": l2_decision,
                            "iter": iter_i,
                            "ts": datetime.now(timezone.utc).isoformat(),
                        },
                    )
                    save_text(patch_path, diff_txt + "\n")
                    print(
                        f"[L2] NEW BEST ACCEPTED ({l2_decision}): score={l2_score:.3f} "
                        f"({l2_elo:+.1f}±{est['elo_err']:.1f} Elo) in {l2_elapsed:.1f}s",
                        flush=True,
                    )
                else:
                    l2_fail_streak += 1
                    print(
                        f"[L2] REJECT ({l2_decision}): score={l2_score:.3f} "
                        f"({l2_elo:+.1f}±{est['elo_err']:.1f} Elo)  fail_streak={l2_fail_streak}",
                        flush=True,
                    )

                l2_count += 1
                l2_row = {
                    "ts": datetime.now(timezone.utc).isoformat(),
                    "type": "l2_accept",
                    "iter": iter_i,
                    "cand_source": cand_source,
                    "accepted": l2_accepted,
                    "decision": l2_decision,
                    "score_theta_vs_best": l2_score,
                    "elo": l2_elo,
                    "elo_err95": est["elo_err"],
                    "penta": penta_cand,
                    "llr": l2_llr if l2_sprt is not None else None,
                    "games": games_done,
                    "nodes": args.l2_nodes,
                    "elapsed_s": l2_elapsed,
                    "early_trash": l2_trash,
                    "l2_fail_streak": l2_fail_streak,
                    "theta_int": dict(cand_i_gate),
                    "best_theta_int": dict(best_i_gate),
                }
                with open(log_path, "a", encoding="utf-8", newline="\n") as f:
                    f.write(json.dumps(l2_row, ensure_ascii=False) + "\n")

                if args.l2_stop_after_fails > 0 and l2_fail_streak >= args.l2_stop_after_fails:
                    print(
                        f"[stop] {l2_fail_streak} consecutive L2 rejects "
                        f"(limit={args.l2_stop_after_fails}). Stopping SPSA.",
                        flush=True,
                    )
                    _save_checkpoint(iter_i + 1, stopped_reason="consecutive_l2_rejects")
                    save_json(
                        out_dir / "final_params.json",
                        {
                            "block": active_block(),
                            "theta": theta,
                            "best_theta": best_theta,
                            "best_theta_int": quantize_params(best_theta),
                            "stopped_reason": "consecutive_l2_rejects",
                            "l2_fail_streak": l2_fail_streak,
                            "iter": iter_i,
                        },
                    )
                    return 0

                if args.phase2_after_l2 and not phase2_active and l2_count >= 1:
                    phase2_active = True
                    args.games = int(args.phase2_games)
                    args.nodes = int(args.phase2_nodes)
                    args.l2_games = int(args.phase2_l2_games)
                    args.l2_nodes = int(args.phase2_l2_nodes)
                    target_c = max(1, int(args.phase2_c))
                    if target_c > args.concurrency:
                        worker_pool = expand_worker_pool(
                            worker_pool, target_c, tt_mb=args.tt_mb, warmup_nodes=800
                        )
                    args.concurrency = target_c

        if (iter_i + 1) % args.ckpt_every == 0 or iter_i == 0 or l2_scheduled:
            # l2_scheduled: persist best_theta / fail streak immediately so a
            # disconnect cannot lose an accepted L2 result or replay the gate.
            _save_checkpoint(iter_i + 1)
            save_json(
                out_dir / "latest_params.json",
                {
                    "block": active_block(),
                    "theta": theta,
                    "theta_int": quantize_params(theta),
                    "best_theta_int": quantize_params(best_theta),
                    "iter": iter_i + 1,
                    "drift_z": z_map,
                },
            )

        iter_i += 1

    print(f"\n[done] {iter_i} iterations, elapsed {time.time() - t_run0:.1f}s", flush=True)
    _save_checkpoint(iter_i, stopped_reason="max_iters")
    save_json(
        out_dir / "final_params.json",
        {
            "block": active_block(),
            "theta": theta,
            "best_theta": best_theta,
            "best_theta_int": quantize_params(best_theta),
            "stopped_reason": "max_iters",
            "iter": iter_i,
        },
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
