"""Shared match infrastructure for local engine tournaments.

The preferred path keeps the Numba engine in the controller process and gives
each worker an independent SearchContext.  UCI subprocesses remain available
for external engines and as a compatibility fallback.
"""
from __future__ import annotations

import importlib
import inspect
import math
import os
import queue
import shutil
import subprocess
import sys
import threading
import time
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Callable, Mapping, Optional, Sequence

import chess
import chess.pgn
import numpy as np


START_FEN = chess.STARTING_FEN
KIWIPETE_FEN = "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1"


class EngineError(RuntimeError):
    """An engine failed to complete the match protocol."""


@dataclass(frozen=True)
class SearchLimit:
    """Exactly one fixed-node, fixed-depth, or movetime limit."""

    nodes: Optional[int] = None
    depth: Optional[int] = None
    time_ms: Optional[int] = None

    def __post_init__(self) -> None:
        values = (self.nodes, self.depth, self.time_ms)
        if sum(value is not None for value in values) != 1:
            raise ValueError("A search limit must specify exactly one of nodes/depth/time_ms")
        if any(value is not None and int(value) <= 0 for value in values):
            raise ValueError("Search limits must be positive integers")

    @classmethod
    def from_mapping(cls, values: Mapping[str, Optional[int]]) -> "SearchLimit":
        if values.get("nodes") is not None:
            return cls(nodes=int(values["nodes"]))
        if values.get("depth") is not None:
            return cls(depth=int(values["depth"]))
        value = values.get("time_ms")
        if value is None:
            value = values.get("time")
        if value is None:
            raise ValueError("Missing search limit")
        return cls(time_ms=int(value))

    def uci_command(self) -> str:
        if self.nodes is not None:
            return f"go nodes {self.nodes}"
        if self.depth is not None:
            return f"go depth {self.depth}"
        return f"go movetime {self.time_ms}"

    def token(self) -> str:
        if self.nodes is not None:
            return f"n{self.nodes}"
        if self.depth is not None:
            return f"d{self.depth}"
        return str(self.time_ms)

    def describe(self) -> str:
        if self.nodes is not None:
            return f"fixed nodes {self.nodes}"
        if self.depth is not None:
            return f"fixed depth {self.depth}"
        return f"movetime {self.time_ms} ms"


def parse_limit_token(token: str) -> SearchLimit:
    token = str(token).strip().lower()
    if not token:
        raise ValueError("Empty search limit")
    if token.startswith("n"):
        return SearchLimit(nodes=int(token[1:]))
    if token.startswith("d"):
        return SearchLimit(depth=int(token[1:]))
    return SearchLimit(time_ms=int(token))


def parse_info_line(line: str) -> str:
    """Convert a UCI info line to a compact PGN comment."""
    if not line or line.startswith("info string"):
        return ""
    tokens = line.split()
    info: dict[str, str] = {}
    i = 0
    while i < len(tokens):
        token = tokens[i]
        if token in {"depth", "nodes", "time", "nps", "hashfull"} and i + 1 < len(tokens):
            info[token] = tokens[i + 1]
            i += 2
        elif token == "score" and i + 2 < len(tokens):
            kind, value = tokens[i + 1], tokens[i + 2]
            if kind == "cp":
                try:
                    info["score"] = f"{int(value) / 100:+.2f}"
                except ValueError:
                    info["score"] = f"cp {value}"
            elif kind == "mate":
                info["score"] = f"#{value}"
            i += 3
        elif token == "pv":
            break
        else:
            i += 1
    parts = []
    if "depth" in info:
        parts.append(f"d={info['depth']}")
    if "score" in info:
        parts.append(f"eval={info['score']}")
    if "nodes" in info:
        parts.append(f"n={info['nodes']}")
    if "time" in info:
        parts.append(f"t={info['time']}ms")
    if "nps" in info:
        parts.append(f"nps={info['nps']}")
    if "hashfull" in info:
        parts.append(f"hashfull={info['hashfull']}")
    return ", ".join(parts)


def extract_score_from_info(info: str) -> Optional[int]:
    """Extract centipawn score from a formatted PGN info comment or return None."""
    if not info:
        return None
    for part in info.split(","):
        part = part.strip()
        if part.startswith("eval="):
            val_str = part[5:].strip()
            if val_str.startswith("#"):
                try:
                    moves = int(val_str[1:])
                    return 30000 if moves > 0 else -30000
                except ValueError:
                    return None
            if val_str.startswith("cp "):
                try:
                    return int(val_str[3:])
                except ValueError:
                    return None
            try:
                return int(round(float(val_str) * 100.0))
            except ValueError:
                return None
    return None


_UCI_CACHE_LOCK = threading.Lock()
_UCI_WARMED_KEYS: set[tuple[str, str]] = set()
_UCI_KEY_LOCKS: dict[tuple[str, str], threading.Lock] = {}


def _validate_positive_int(value: object, label: str) -> int:
    if isinstance(value, bool):
        raise ValueError(f"{label} must be an integer >= 1, got {value!r}")
    try:
        parsed = int(value)  # type: ignore[arg-type]
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{label} must be an integer >= 1, got {value!r}") from exc
    if parsed < 1:
        raise ValueError(f"{label} must be >= 1, got {parsed}")
    return parsed


def _normalize_uci_options(
    options: Optional[Mapping[str, object]],
    *,
    threads: Optional[int] = None,
    hash_mb: Optional[int] = None,
) -> dict[str, object]:
    normalized = dict(options or {})
    if hash_mb is not None:
        hash_val = _validate_positive_int(hash_mb, "hash_mb")
        if not any(str(k).strip().lower() == "hash" for k in normalized):
            normalized["Hash"] = hash_val
    if threads is not None:
        threads_val = _validate_positive_int(threads, "threads")
        if not any(str(k).strip().lower() == "threads" for k in normalized):
            normalized["Threads"] = threads_val
    for opt_key, opt_val in normalized.items():
        if opt_val is None:
            continue
        low = str(opt_key).strip().lower()
        if low == "threads":
            _validate_positive_int(opt_val, "Threads")
        elif low == "hash":
            _validate_positive_int(opt_val, "Hash")
    return normalized


def _extract_uci_threads(options: Mapping[str, object]) -> Optional[int]:
    for opt_key, opt_val in options.items():
        if opt_val is not None and str(opt_key).strip().lower() == "threads":
            return _validate_positive_int(opt_val, "Threads")
    return None


def _format_mingw_safe_path(path_str: str, cwd_dir: Optional[str]) -> str:
    """Return an ASCII-safe path for MinGW C++ binaries when non-ASCII chars exist on Windows."""
    raw = str(path_str).strip()
    low = raw.lower()
    if low in ("", "off", "none", "<empty>", "fallback"):
        return raw
    if os.name != "nt":
        return raw
    p = Path(raw)
    if not p.is_file():
        return raw
    resolved = p.resolve()
    if cwd_dir:
        try:
            rel = os.path.relpath(str(resolved), os.path.abspath(cwd_dir)).replace("\\", "/")
            if rel.isascii():
                return rel
        except ValueError:
            pass
    try:
        import ctypes

        buf = ctypes.create_unicode_buffer(1024)
        n = ctypes.windll.kernel32.GetShortPathNameW(str(resolved), buf, len(buf))
        if n > 0 and buf.value.isascii():
            return buf.value.replace("\\", "/")
    except Exception:
        pass
    return str(resolved)


def _set_process_affinity(proc: subprocess.Popen[str], mask: Optional[int]) -> None:
    """Pin a spawned engine subprocess to a CPU affinity mask (Windows / POSIX)."""
    if not mask or mask <= 0:
        return
    if os.name == "nt":
        try:
            import ctypes

            handle = getattr(proc, "_handle", None)
            if handle:
                ctypes.windll.kernel32.SetProcessAffinityMask(
                    ctypes.c_void_p(int(handle)),
                    ctypes.c_size_t(int(mask)),
                )
        except Exception:
            pass
    elif hasattr(os, "sched_setaffinity"):
        try:
            cpus = {i for i in range(64) if (int(mask) >> i) & 1}
            if cpus:
                os.sched_setaffinity(proc.pid, cpus)
        except Exception:
            pass


class UciEngine:
    """Long-lived UCI subprocess with a non-blocking stdout reader."""

    def __init__(
        self,
        name: str,
        path: str,
        *,
        options: Optional[Mapping[str, object]] = None,
        env_extra: Optional[Mapping[str, object]] = None,
        verbose: bool = False,
        search_timeout_s: float = 300.0,
        threads: Optional[int] = None,
        hash_mb: Optional[int] = None,
        affinity_mask: Optional[int] = None,
    ) -> None:
        self.name = name
        self.path = os.path.abspath(path)
        self.options = _normalize_uci_options(options, threads=threads, hash_mb=hash_mb)
        self.threads = _extract_uci_threads(self.options)
        self.env_extra = dict(env_extra or {})
        self.verbose = verbose
        self.search_timeout_s = float(search_timeout_s)
        self.affinity_mask = int(affinity_mask) if affinity_mask else None
        self.process: Optional[subprocess.Popen[str]] = None
        self._lines: queue.Queue[Optional[str]] = queue.Queue()
        self._reader: Optional[threading.Thread] = None
        self._moves: list[str] = []
        self._start_fen: Optional[str] = None
        self.last_score_cp: Optional[int] = None
        self.advertised_options: set[str] = set()

    def _build_env(self) -> tuple[dict[str, str], str]:
        env = os.environ.copy()
        env.update({str(key): str(value) for key, value in self.env_extra.items()})
        raw_cache_dir = env.get("NUMBA_CACHE_DIR", "").strip()
        if not raw_cache_dir:
            env.pop("NUMBA_CACHE_DIR", None)
        env.setdefault("NUMBA_NUM_THREADS", "1")
        env.setdefault("OMP_NUM_THREADS", "1")
        env.setdefault("MKL_NUM_THREADS", "1")
        env.setdefault("OPENBLAS_NUM_THREADS", "1")
        return env, raw_cache_dir

    def _spawn_and_handshake(
        self,
        command: list[str],
        env: dict[str, str],
        *,
        is_python: bool,
    ) -> None:
        cwd_dir = os.path.dirname(self.path) or None
        self.process = subprocess.Popen(
            command,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            cwd=cwd_dir,
            text=True,
            bufsize=1,
            env=env,
        )
        _set_process_affinity(self.process, self.affinity_mask)
        self._reader = threading.Thread(target=self._reader_loop, daemon=True)
        self._reader.start()
        self.advertised_options.clear()
        self._send("uci")
        init_timeout_s = max(30.0, self.search_timeout_s) if is_python else 30.0
        self._wait_for(
            "uciok",
            timeout_s=init_timeout_s,
            phase="UCI initialization",
            record_options=True,
        )
        if (
            self.threads is not None
            and self.threads > 1
            and self.advertised_options
            and "threads" not in self.advertised_options
        ):
            print(
                f"[warning] {self.name} did not advertise UCI option 'Threads'; "
                f"requested Threads={self.threads} may be ignored.",
                flush=True,
            )
        # Apply Hash/OwnBook/EvalFile before UseNNUE and Threads so engines load nets
        # and resize TT once before allocating SMP helper state.
        def _opt_priority(item: tuple[str, object]) -> int:
            low = str(item[0]).strip().lower()
            if low == "threads":
                return 3
            if low == "usennue":
                return 2
            if low == "evalfile":
                return 1
            return 0

        ordered_opts = sorted(
            ((option, value) for option, value in self.options.items() if value is not None),
            key=_opt_priority,
        )
        for option, value in ordered_opts:
            if isinstance(value, bool):
                formatted: object = str(value).lower()
            elif not is_python and str(option).strip().lower() == "evalfile":
                formatted = _format_mingw_safe_path(str(value), cwd_dir)
            else:
                formatted = value
            self._send(f"setoption name {option} value {formatted}")
        self._ready(timeout_s=max(30.0, self.search_timeout_s))

    def set_option(self, option: str, value: object) -> None:
        """Apply a UCI setoption dynamically on a running engine and wait for readyok."""
        if self.process is None:
            self.options[str(option)] = value
            return
        cwd_dir = os.path.dirname(self.path) or None
        is_python = self.path.lower().endswith(".py")
        if isinstance(value, bool):
            formatted: object = str(value).lower()
        elif not is_python and str(option).strip().lower() == "evalfile":
            formatted = _format_mingw_safe_path(str(value), cwd_dir)
        else:
            formatted = value
        self.options[str(option)] = value
        self._send(f"setoption name {option} value {formatted}")
        self._ready(timeout_s=max(30.0, self.search_timeout_s))

    def start(self) -> None:
        if self.process is not None:
            return
        is_python = self.path.lower().endswith(".py")
        command = [sys.executable, "-u", self.path] if is_python else [self.path]
        env, raw_cache_dir = self._build_env()
        if not is_python:
            self._spawn_and_handshake(command, env, is_python=False)
            return

        # Reuse the persistent Numba disk cache (or caller-provided NUMBA_CACHE_DIR)
        # across Python UCI workers, coordinating only the first cold startup per
        # (script, cache_dir) so concurrent workers do not race writing .nbi/.nbc.
        cache_key = (
            os.path.normcase(self.path),
            os.path.normcase(os.path.abspath(raw_cache_dir)) if raw_cache_dir else "",
        )
        with _UCI_CACHE_LOCK:
            already_warmed = cache_key in _UCI_WARMED_KEYS
            key_lock = None if already_warmed else _UCI_KEY_LOCKS.setdefault(cache_key, threading.Lock())
        if key_lock is None:
            self._spawn_and_handshake(command, env, is_python=True)
            return
        with key_lock:
            with _UCI_CACHE_LOCK:
                already_warmed = cache_key in _UCI_WARMED_KEYS
            if not already_warmed:
                self._spawn_and_handshake(command, env, is_python=True)
                with _UCI_CACHE_LOCK:
                    _UCI_WARMED_KEYS.add(cache_key)
                return
        self._spawn_and_handshake(command, env, is_python=True)

    def _reader_loop(self) -> None:
        assert self.process is not None and self.process.stdout is not None
        try:
            for raw in self.process.stdout:
                self._lines.put(raw.rstrip("\r\n"))
        finally:
            self._lines.put(None)

    def _send(self, command: str) -> None:
        if self.process is None or self.process.stdin is None:
            raise EngineError(f"{self.name} is not running")
        if self.process.poll() is not None:
            raise EngineError(f"{self.name} exited with code {self.process.returncode}")
        try:
            self.process.stdin.write(command + "\n")
            self.process.stdin.flush()
        except (BrokenPipeError, OSError) as exc:
            raise EngineError(f"Lost connection to {self.name}") from exc

    def _next_line(self, deadline: float) -> str:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise TimeoutError
        try:
            line = self._lines.get(timeout=remaining)
        except queue.Empty as exc:
            raise TimeoutError from exc
        if line is None:
            code = self.process.poll() if self.process is not None else None
            raise EngineError(f"{self.name} closed its output (exit code {code})")
        return line

    def _wait_for(
        self,
        expected: str,
        *,
        timeout_s: float,
        phase: str,
        record_options: bool = False,
    ) -> None:
        deadline = time.monotonic() + timeout_s
        while True:
            try:
                line = self._next_line(deadline)
            except TimeoutError as exc:
                raise EngineError(f"{self.name} timed out during {phase}") from exc
            if self.verbose and line:
                print(f"[{self.name} {phase}] {line}", flush=True)
            if record_options and line.startswith("option name "):
                opt_rest = line[len("option name "):]
                opt_name = opt_rest.split(" type ", 1)[0].strip().lower()
                if opt_name:
                    self.advertised_options.add(opt_name)
            if line == expected:
                return

    def _ready(self, *, timeout_s: float) -> None:
        self._send("isready")
        self._wait_for("readyok", timeout_s=timeout_s, phase="ready")

    def new_game(self, start_fen: Optional[str]) -> None:
        self._send("ucinewgame")
        self._ready(timeout_s=max(30.0, self.search_timeout_s))
        self._start_fen = start_fen
        self._moves = []
        self.last_score_cp = None

    def push(self, move_uci: str) -> None:
        self._moves.append(move_uci)

    def get_move(
        self, limit: SearchLimit, *, show_info: bool = False
    ) -> tuple[chess.Move, str]:
        command = f"position fen {self._start_fen}" if self._start_fen else "position startpos"
        if self._moves:
            command += " moves " + " ".join(self._moves)
        self._send(command)
        self._send(limit.uci_command())

        if limit.time_ms is not None:
            timeout_s = max(self.search_timeout_s, limit.time_ms / 1000.0 * 5.0 + 5.0)
        else:
            timeout_s = self.search_timeout_s
        deadline = time.monotonic() + timeout_s
        self.last_score_cp = None
        last_info = ""
        stopped = False
        while True:
            try:
                line = self._next_line(deadline)
            except TimeoutError:
                if not stopped:
                    self._send("stop")
                    stopped = True
                    deadline = time.monotonic() + 5.0
                    continue
                raise EngineError(f"{self.name} exceeded the search timeout")
            if (
                line.startswith("info ")
                and not line.startswith("info string ")
                and " depth " in f" {line} "
                and " score " in f" {line} "
            ):
                tokens = line.split()
                is_primary_pv = True
                for idx, token in enumerate(tokens):
                    if token == "multipv" and idx + 1 < len(tokens):
                        is_primary_pv = tokens[idx + 1] == "1"
                        break
                if not is_primary_pv:
                    continue
                if show_info:
                    print(f"[warmup {self.name}] {line}", flush=True)
                last_info = line
                for idx, token in enumerate(tokens):
                    if token == "score" and idx + 2 < len(tokens):
                        kind, val = tokens[idx + 1], tokens[idx + 2]
                        if kind == "cp":
                            try:
                                self.last_score_cp = int(val)
                            except ValueError:
                                pass
                        elif kind == "mate":
                            try:
                                m = int(val)
                                self.last_score_cp = 30000 if m > 0 else -30000
                            except ValueError:
                                pass
                        break
            if not line.startswith("bestmove"):
                continue
            parts = line.split()
            if len(parts) < 2 or parts[1] in {"(none)", "0000"}:
                raise EngineError(f"{self.name} returned no best move")
            try:
                move = chess.Move.from_uci(parts[1])
            except ValueError as exc:
                raise EngineError(f"{self.name} returned invalid UCI move {parts[1]!r}") from exc
            return move, parse_info_line(last_info)

    def terminate(self) -> None:
        process = self.process
        self.process = None
        reader = self._reader
        self._reader = None
        if process is not None:
            try:
                if process.poll() is None and process.stdin is not None:
                    process.stdin.write("quit\n")
                    process.stdin.flush()
                process.wait(timeout=3.0)
            except Exception:
                if process.poll() is None:
                    process.kill()
                    process.wait(timeout=3.0)
            finally:
                for pipe in (process.stdin, process.stdout):
                    if pipe is not None:
                        try:
                            pipe.close()
                        except Exception:
                            pass
                if reader is not None and reader.is_alive():
                    reader.join(timeout=1.0)


class UciEngineFactory:
    shared_jit = False

    def __init__(self, name: str, path: str, **kwargs: object) -> None:
        self.name = name
        self.path = path
        normalized_kwargs = dict(kwargs)
        raw_masks = normalized_kwargs.pop("affinity_masks", None)
        self.affinity_masks: Optional[list[int]] = (
            [int(m) for m in raw_masks] if raw_masks else None  # type: ignore[union-attr]
        )
        options = _normalize_uci_options(
            normalized_kwargs.get("options"),  # type: ignore[arg-type]
            threads=normalized_kwargs.pop("threads", None),  # type: ignore[arg-type]
            hash_mb=normalized_kwargs.pop("hash_mb", None),  # type: ignore[arg-type]
        )
        if options or "options" in normalized_kwargs:
            normalized_kwargs["options"] = options
        self.kwargs = normalized_kwargs
        self.requires_per_instance_warmup = str(path).lower().endswith(".py")

    def create(self, worker_id: int) -> UciEngine:
        kwargs = dict(self.kwargs)
        kwargs.setdefault(
            "verbose",
            worker_id == 0 and str(self.path).lower().endswith(".py"),
        )
        if self.affinity_masks:
            kwargs.setdefault(
                "affinity_mask",
                self.affinity_masks[worker_id % len(self.affinity_masks)],
            )
        return UciEngine(self.name, self.path, **kwargs)

    def prepare(self, engine: UciEngine, worker_id: int) -> None:
        """Restore the historical Kiwipete d14 warm-up for Python UCI engines."""
        if not self.requires_per_instance_warmup:
            return
        print(
            f"[warmup] worker {worker_id + 1}: {self.name} Kiwipete depth=14...",
            flush=True,
        )
        started = time.perf_counter()
        engine.new_game(KIWIPETE_FEN)
        engine.get_move(SearchLimit(depth=14), show_info=(worker_id == 0))
        print(
            f"[warmup] worker {worker_id + 1}: {self.name} Kiwipete complete "
            f"in {time.perf_counter() - started:.1f}s",
            flush=True,
        )

_ENV_LOCK = threading.Lock()


def _reset_context(
    ctx: object,
    clear_tt: Optional[Callable[[object], None]] = None,
    *,
    reset_tt: bool = True,
) -> None:
    if reset_tt:
        tt = ctx.transposition_table
        if clear_tt is not None:
            clear_tt(tt)
        else:
            if hasattr(tt, "view") and getattr(getattr(tt, "dtype", None), "names", None) is not None and "data" in tt.dtype.names:
                tt.view(np.uint8).fill(0)
            else:
                try:
                    tt.view(np.uint8).fill(0)
                    tt["static_eval"] = np.int16(32767)
                except Exception:
                    tt["key"] = np.uint32(0)
                    tt["score"] = np.int16(0)
                    tt["static_eval"] = np.int16(32767)
                    tt["depth"] = np.uint8(0)
                    tt["flag"] = np.uint8(0)
                    tt["generation"] = np.uint8(0)
                    tt["best_move"] = np.uint16(0)
                    tt["is_pv"] = False
    for field in (
        "history_table", "butterfly_history", "continuation_history",
        "capture_history", "pawn_correction_history", "minor_correction_history",
        "non_pawn_correction_history_white", "non_pawn_correction_history_black",
        "continuation_correction_history", "killer_moves", "counter_moves",
        "low_ply_history", "pv_table",
    ):
        getattr(ctx, field)[:] = 0
    ctx.pawn_history[:] = -1238
    ctx.pawn_table_keys[:] = np.uint64(0xFFFFFFFFFFFFFFFF)
    ctx.pawn_table_w_king_sq[:] = -1
    ctx.pawn_table_b_king_sq[:] = -1
    if hasattr(ctx, "diag_stats"):
        ctx.diag_stats[:] = 0
    if hasattr(ctx, "material_table"):
        ctx.material_table["key"][:] = np.uint64(0xFFFFFFFFFFFFFFFF)
    if hasattr(ctx, "captured_piece_stack"):
        ctx.captured_piece_stack[:] = -1
    ctx.game_history_count = 0
    ctx.tt_generation = 0
    ctx.nodes_searched = np.uint64(0)
    ctx.nodes_searched_array[0] = 0
    if len(ctx.nodes_searched_array) > 1:
        ctx.nodes_searched_array[1] = 0
    ctx.stop_flag[0] = False


def _sync_helper_context(main_context: object, helper_context: object) -> None:
    if hasattr(main_context, "tune") and hasattr(helper_context, "tune"):
        helper_context.tune[:] = main_context.tune[:]
    if hasattr(main_context, "eval_weights") and hasattr(helper_context, "eval_weights"):
        helper_context.eval_weights[:] = main_context.eval_weights[:]
    for attr in (
        "enable_nmp",
        "enable_rfp",
        "enable_razoring",
        "enable_lmr",
        "enable_see_pruning",
        "enable_lmp",
        "enable_fp",
        "enable_probcut",
        "enable_multicut",
    ):
        if hasattr(main_context, attr) and hasattr(helper_context, attr):
            setattr(helper_context, attr, bool(getattr(main_context, attr)))


class InProcessEngine:
    """One independent context using an already imported Numba backend."""

    def __init__(
        self,
        factory: "InProcessEngineFactory",
        context: object,
        *,
        threads: Optional[int] = None,
        helper_contexts: Optional[Sequence[object]] = None,
    ) -> None:
        self.factory = factory
        self.name = factory.name
        self.context = context
        resolved_threads = getattr(factory, "threads", 1) if threads is None else threads
        self.threads = _validate_positive_int(resolved_threads, "threads")
        if helper_contexts is not None:
            self.helper_contexts = list(helper_contexts)
            if self.threads > 1 and len(self.helper_contexts) != self.threads - 1:
                raise ValueError(
                    f"Expected {self.threads - 1} helper contexts for threads={self.threads}, "
                    f"got {len(self.helper_contexts)}"
                )
        elif self.threads > 1 and hasattr(factory, "_make_helper_contexts"):
            self.helper_contexts = list(factory._make_helper_contexts(context))
        else:
            self.helper_contexts = []
        self.piece_bbs = None
        self.occupancy_bbs = None
        self.game_state = None
        self.game_history: list[int] = []
        self.tt_generation = 0
        self._last_search_move_uci: Optional[str] = None
        self._last_search_move_encoded: Optional[int] = None
        self.last_score_cp: Optional[int] = None

    def start(self) -> None:
        return

    def new_game(self, start_fen: Optional[str]) -> None:
        _reset_context(self.context, getattr(self.factory, "clear_tt", None))
        reset_helper = getattr(self.factory, "reset_search_context", None)
        for helper_ctx in self.helper_contexts:
            if callable(reset_helper):
                reset_helper(helper_ctx)
            else:
                _reset_context(helper_ctx, clear_tt=None, reset_tt=False)
        fen = start_fen or START_FEN
        self.piece_bbs, self.occupancy_bbs, self.game_state = self.factory.parse_fen(fen)
        self.game_history = [int(self.game_state[4])]
        self.tt_generation = 0
        self._last_search_move_uci = None
        self._last_search_move_encoded = None
        self.last_score_cp = None

    def push(self, move_uci: str) -> None:
        if self.game_state is None:
            raise EngineError(f"{self.name} has no active game")

        # Fast path 1: mover played this exact move in its last search
        if self._last_search_move_uci == move_uci and self._last_search_move_encoded is not None:
            encoded = self._last_search_move_encoded
            self._last_search_move_encoded = None
            self._last_search_move_uci = None
            self.factory.make_move(self.piece_bbs, self.occupancy_bbs, self.game_state, encoded)
            self.game_history.append(int(self.game_state[4]))
            return

        self._last_search_move_encoded = None
        self._last_search_move_uci = None

        # Fast path 2: match candidate move by square indices without string allocation
        encoded = None
        candidates = self.factory.generate_legal_moves(
            self.piece_bbs, self.occupancy_bbs, self.game_state
        )
        if len(move_uci) >= 4:
            target_from = (ord(move_uci[0]) - 97) + (ord(move_uci[1]) - 49) * 8
            target_to = (ord(move_uci[2]) - 97) + (ord(move_uci[3]) - 49) * 8
            promo_char = move_uci[4] if len(move_uci) > 4 else None
            promo_expected = {"n": 0, "b": 1, "r": 2, "q": 3}.get(promo_char) if promo_char else None

            for candidate in candidates:
                cand_int = int(candidate)
                if (cand_int & 0x3F) == target_from and ((cand_int >> 6) & 0x3F) == target_to:
                    if promo_char is not None:
                        flag = (cand_int >> 14) & 0x3
                        if flag == 1:  # SPECIAL_MOVE_FLAG_PROMOTION
                            promo = (cand_int >> 12) & 0x3
                            if promo == promo_expected:
                                encoded = candidate
                                break
                    else:
                        encoded = candidate
                        break

        # Fallback to full string comparison if needed
        if encoded is None:
            for candidate in candidates:
                if self.factory.move_to_uci(candidate) == move_uci:
                    encoded = candidate
                    break

        if encoded is None:
            raise EngineError(f"{self.name} backend rejected legal referee move {move_uci}")
        self.factory.make_move(self.piece_bbs, self.occupancy_bbs, self.game_state, encoded)
        self.game_history.append(int(self.game_state[4]))

    def get_move(
        self, limit: SearchLimit, *, show_info: bool = False
    ) -> tuple[chess.Move, str]:
        if self.game_state is None:
            raise EngineError(f"{self.name} has no active game")
        max_depth = self.factory.max_ply
        time_config: dict[str, int] = {"optimum_time": 0, "maximum_time": 0}
        if limit.nodes is not None:
            time_config["nodes_limit"] = int(limit.nodes)
        elif limit.depth is not None:
            max_depth = int(limit.depth)
        else:
            time_config = {
                "optimum_time": int(limit.time_ms),
                "maximum_time": int(limit.time_ms),
            }
        self.tt_generation = (self.tt_generation + 1) & 0xFF
        started = time.perf_counter()
        smp_kwargs: dict[str, object] = {}
        if self.threads > 1:
            smp_kwargs["num_threads"] = self.threads
            smp_kwargs["helper_contexts"] = self.helper_contexts
        result = self.factory.search(
            self.piece_bbs,
            self.occupancy_bbs,
            self.game_state,
            max_depth,
            time_config,
            self.context,
            game_history_list=list(self.game_history),
            tt_generation=self.tt_generation,
            verbose=show_info,
            **smp_kwargs,
        )
        elapsed_ms = max(1, int((time.perf_counter() - started) * 1000.0))
        if not isinstance(result, (tuple, list)) or len(result) < 6:
            raise EngineError(f"{self.name} returned an invalid search result")
        encoded, score, nodes, qnodes, _tt_hits, depth = result[:6]
        encoded = int(encoded)
        if encoded == 0 or encoded == self.factory.no_move:
            raise EngineError(f"{self.name} returned no best move")
        uci = self.factory.move_to_uci(np.uint16(encoded))
        self._last_search_move_encoded = encoded
        self._last_search_move_uci = uci
        self.last_score_cp = int(score)
        try:
            move = chess.Move.from_uci(uci)
        except ValueError as exc:
            raise EngineError(f"{self.name} produced invalid internal move {uci!r}") from exc
        nodes_i = int(nodes) + int(qnodes)
        nps = int(nodes_i * 1000 / elapsed_ms)
        info = (
            f"d={int(depth)}, eval={int(score) / 100:+.2f}, n={nodes_i}, "
            f"t={elapsed_ms}ms, nps={nps}"
        )
        return move, info

    def terminate(self) -> None:
        return


class InProcessEngineFactory:
    """Import one engine namespace and allocate independent SearchContexts."""

    shared_jit = True
    requires_per_instance_warmup = False

    def __init__(
        self,
        name: str,
        namespace: str,
        *,
        tt_mb: int = 128,
        env_extra: Optional[Mapping[str, object]] = None,
        threads: int = 1,
    ) -> None:
        self.name = name
        self.namespace = namespace.rstrip(".")
        self.tt_mb = _validate_positive_int(tt_mb, "tt_mb")
        self.threads = _validate_positive_int(threads, "threads")
        self.env_extra = dict(env_extra or {})
        constants = importlib.import_module(f"{self.namespace}.constants")
        engine_types = importlib.import_module(f"{self.namespace}.engine_types")
        fen_parser = importlib.import_module(f"{self.namespace}.fen_parser")
        core = importlib.import_module(f"{self.namespace}.core")
        board_ops = importlib.import_module(f"{self.namespace}.board_operations")
        move = importlib.import_module(f"{self.namespace}.move")
        search = importlib.import_module(f"{self.namespace}.search")
        tt = importlib.import_module(f"{self.namespace}.transposition_table")
        self.max_ply = int(constants.MAX_PLY)
        self.constants = constants
        self.no_move = int(constants.NO_MOVE)
        self.SearchContext = engine_types.SearchContext
        is_legacy_old = self.namespace.endswith("classical_old")
        self.pawn_hist_init = int(getattr(engine_types, "PAWN_HIST_UNINIT", -1238)) if is_legacy_old else -1238
        self.pawn_hist_buckets = 8192 if is_legacy_old else 512
        self.cont_hist_slots = 5 if is_legacy_old else 1
        self.create_smp_helper_context = getattr(engine_types, "create_smp_helper_context", None)
        self.reset_search_context = getattr(engine_types, "reset_search_context", None)
        self.parse_fen = fen_parser.parse_fen
        self.generate_legal_moves = core.generate_legal_moves
        self.make_move = board_ops.make_move
        self.move_to_uci = move.move_to_uci
        self.search = search.iterative_deepening_search
        self.warmup_search_jit = getattr(search, "warmup_search_jit", None)
        self.create_tt = tt.create_transposition_table
        self.clear_tt = getattr(tt, "clear_transposition_table", None)
        if self.threads > 1:
            self._validate_smp_support()

    def _validate_smp_support(self) -> None:
        sig = inspect.signature(self.search)
        params = sig.parameters
        has_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())
        missing_params = [
            param_name
            for param_name in ("num_threads", "helper_contexts")
            if not has_var_kw
            and (
                param_name not in params
                or params[param_name].kind == inspect.Parameter.POSITIONAL_ONLY
            )
        ]
        if missing_params:
            raise ValueError(
                f"Backend {self.namespace!r} does not support threads={self.threads}: "
                f"iterative_deepening_search is missing keyword parameter(s) {', '.join(missing_params)}"
            )
        missing_helpers = [
            attr_name
            for attr_name, attr_val in (
                ("create_smp_helper_context", self.create_smp_helper_context),
                ("reset_search_context", self.reset_search_context),
            )
            if not callable(attr_val)
        ]
        if missing_helpers:
            raise ValueError(
                f"Backend {self.namespace!r} does not support threads={self.threads}: "
                f"{self.namespace}.engine_types is missing {', '.join(missing_helpers)}"
            )

    def _make_helper_contexts(self, main_context: object) -> list[object]:
        if self.threads <= 1:
            return []
        if not callable(self.create_smp_helper_context):
            raise ValueError(
                f"Backend {self.namespace!r} does not provide create_smp_helper_context"
            )
        helpers: list[object] = []
        for _ in range(self.threads - 1):
            helper_ctx = self.create_smp_helper_context(main_context)
            _sync_helper_context(main_context, helper_ctx)
            helpers.append(helper_ctx)
        return helpers

    def _make_contexts(self) -> tuple[object, list[object]]:
        max_ply = self.max_ply
        corr_size = int(getattr(self.constants, "CORRECTION_HISTORY_SIZE", 16384))
        corr_color_size = int(getattr(self.constants, "CORRECTION_COLOR_SIZE", corr_size))
        args = (
            self.create_tt(self.tt_mb),
            np.zeros(max_ply * 2, dtype=np.uint16),
            np.zeros((max_ply, max_ply), dtype=np.uint16),
            np.zeros((12, 64), dtype=np.int32),
            np.zeros((64, 64), dtype=np.int32),
            np.zeros((self.cont_hist_slots, 12, 64, 12, 64), dtype=np.int16),
            np.zeros((12, 64, 6), dtype=np.int32),
            np.full((self.pawn_hist_buckets, 12, 64), self.pawn_hist_init, dtype=np.int16),
            np.zeros(corr_color_size, dtype=np.int16),
            np.zeros(corr_color_size, dtype=np.int16),
            np.zeros(corr_size, dtype=np.int16),
            np.zeros(corr_size, dtype=np.int16),
            np.zeros((12, 64, 12, 64), dtype=np.int16),
        )
        if not self.env_extra:
            context = self.SearchContext(*args)
            self._set_namespace_eval_weights(context)
            helpers = self._make_helper_contexts(context)
            return context, helpers
        # SearchContext currently reads optional runtime tuning overrides from
        # os.environ. Context allocation is sequential, so temporarily applying
        # the side-specific values is safe and does not leak to worker threads.
        with _ENV_LOCK:
            previous = {key: os.environ.get(key) for key in self.env_extra}
            try:
                os.environ.update({str(key): str(value) for key, value in self.env_extra.items()})
                context = self.SearchContext(*args)
                self._set_namespace_eval_weights(context)
                self._apply_runtime_search_overrides(context)
                helpers = self._make_helper_contexts(context)
                return context, helpers
            finally:
                for key, value in previous.items():
                    if value is None:
                        os.environ.pop(key, None)
                    else:
                        os.environ[key] = value

    def _make_context(self) -> object:
        return self._make_contexts()[0]

    def _apply_runtime_search_overrides(self, context: object) -> None:
        """Apply any recognized SearchParamSpec runtime tuning overrides."""
        if not self.env_extra:
            return
        try:
            from tune_search.runtime_apply import apply_runtime_params
            from tune_search.search_param_registry import SEARCH_PARAM_BY_NAME
            overrides = {}
            for k, v in self.env_extra.items():
                if k in SEARCH_PARAM_BY_NAME and SEARCH_PARAM_BY_NAME[k].is_runtime:
                    overrides[k] = float(v)
            if overrides:
                apply_runtime_params(context, overrides, scale_mode="integer")
        except Exception:
            pass

    def _set_namespace_eval_weights(self, context: object) -> None:
        """Keep current/old runtime HCE weights tied to their own constants."""
        try:
            weights = importlib.import_module("tune_eval_match.eval_weights")
            context.eval_weights[:] = weights.default_eval_weights(self.constants)
        except (AttributeError, ImportError):
            # Backends predating runtime eval weights remain usable.
            return

    def create(self, worker_id: int) -> InProcessEngine:
        context, helper_contexts = self._make_contexts()
        return InProcessEngine(
            self,
            context,
            threads=self.threads,
            helper_contexts=helper_contexts,
        )

    def prepare(self, engine: InProcessEngine, worker_id: int) -> None:
        """Compile/fault-in this namespace with the historical Kiwipete d14 search."""
        if worker_id != 0:
            return
        print(f"[warmup] {self.name}: Kiwipete depth=14...", flush=True)
        started = time.perf_counter()
        if self.threads > 1 and callable(self.warmup_search_jit):
            try:
                sig = inspect.signature(self.warmup_search_jit)
                if "search_context" in sig.parameters:
                    self.warmup_search_jit(search_context=engine.context)
                else:
                    self.warmup_search_jit()
            except (TypeError, ValueError):
                self.warmup_search_jit()
        engine.new_game(KIWIPETE_FEN)
        engine.get_move(SearchLimit(depth=14), show_info=(worker_id == 0))
        print(
            f"[warmup] {self.name}: Kiwipete complete in "
            f"{time.perf_counter() - started:.1f}s",
            flush=True,
        )

@dataclass
class EnginePair:
    first: object
    second: object

    def terminate(self) -> None:
        self.first.terminate()
        self.second.terminate()


def create_engine_pairs(
    factory1: object,
    factory2: object,
    concurrency: int,
    *,
    warmup_workers: int = 8,
) -> list[EnginePair]:
    """Create workers and run both Kiwipete-d14 and startpos-d1 warm-ups.

    Shared in-process namespaces allocate contexts sequentially while running
    worker-0 Kiwipete searches concurrently; per-instance Python UCI workers
    allocate and warm up in parallel using up to ``warmup_workers`` threads.
    """
    n_workers = max(1, int(concurrency))
    max_warmup_threads = max(1, int(warmup_workers))
    per_instance = bool(getattr(factory1, "requires_per_instance_warmup", False)) or bool(
        getattr(factory2, "requires_per_instance_warmup", False)
    )
    pairs: list[EnginePair] = []

    if per_instance and n_workers > 1 and max_warmup_threads > 1:
        def _init_worker(worker_id: int) -> EnginePair:
            print(f"[pool] allocate worker {worker_id + 1}/{n_workers}", flush=True)
            first = factory1.create(worker_id)
            second = factory2.create(worker_id)
            try:
                first.start()
                second.start()
                factory1.prepare(first, worker_id)
                factory2.prepare(second, worker_id)
                pair = EnginePair(first, second)
                run_depth1_warmup_game(pair, worker_id=worker_id)
                return pair
            except Exception:
                for eng in (first, second):
                    try:
                        eng.terminate()
                    except Exception:
                        pass
                raise

        ordered: list[Optional[EnginePair]] = [None] * n_workers
        try:
            with ThreadPoolExecutor(
                max_workers=min(n_workers, max_warmup_threads),
                thread_name_prefix="warmup",
            ) as executor:
                futs = {executor.submit(_init_worker, wid): wid for wid in range(n_workers)}
                for fut, wid in futs.items():
                    ordered[wid] = fut.result()
            return [pair for pair in ordered if pair is not None]
        except Exception:
            for pair in ordered:
                if pair is not None:
                    pair.terminate()
            raise

    try:
        for worker_id in range(n_workers):
            print(f"[pool] allocate worker {worker_id + 1}/{n_workers}", flush=True)
            first = factory1.create(worker_id)
            second = factory2.create(worker_id)
            first.start()
            second.start()
            if worker_id == 0 or per_instance:
                if max_warmup_threads > 1 and worker_id == 0:
                    with ThreadPoolExecutor(max_workers=min(2, max_warmup_threads), thread_name_prefix="warmup") as ex:
                        f1 = ex.submit(factory1.prepare, first, worker_id)
                        f2 = ex.submit(factory2.prepare, second, worker_id)
                        f1.result()
                        f2.result()
                else:
                    factory1.prepare(first, worker_id)
                    factory2.prepare(second, worker_id)
            pair = EnginePair(first, second)
            pairs.append(pair)
            if worker_id == 0 or per_instance:
                run_depth1_warmup_game(pair, worker_id=worker_id)
        return pairs
    except Exception:
        for pair in pairs:
            pair.terminate()
        for engine in (locals().get("first"), locals().get("second")):
            if engine is not None:
                try:
                    engine.terminate()
                except Exception:
                    pass
        raise


def close_engine_pairs(pairs: Sequence[EnginePair]) -> None:
    for pair in pairs:
        pair.terminate()


@dataclass
class GameResult:
    result: str
    pgn: chess.pgn.Game
    log: str


def _forfeit_result(side_to_move: chess.Color) -> str:
    return "0-1" if side_to_move == chess.WHITE else "1-0"


def _failure_header(engine: object, exc: BaseException) -> str:
    """Return a bounded, PGN-safe diagnostic for an engine failure."""
    detail = " ".join(f"{type(exc).__name__}: {exc}".split())
    return f"{getattr(engine, 'name', 'engine')}: {detail}"[:240]


def _set_node_comment(node: chess.pgn.GameNode, comment: str) -> None:
    """Attach a PGN move comment across both python-chess 1.x and 2.x."""
    if hasattr(node, "comments"):
        node.comments = [comment]
    else:
        node.comment = comment


def _export_pgn(game: chess.pgn.Game) -> str:
    """Serialize a PGN game with headers, variations, and move comments enabled."""
    exporter = chess.pgn.StringExporter(
        headers=True, variations=True, comments=True, columns=None
    )
    return game.accept(exporter)


def play_game(
    white_engine: object,
    black_engine: object,
    white_limit: SearchLimit,
    black_limit: SearchLimit,
    game_number: int,
    *,
    start_fen: Optional[str] = None,
    event: str = "Engine Match",
    max_plies: int = 400,
    adjudicate: bool = True,
    adjudicate_win_score: int = 500,
    adjudicate_win_plies: int = 10,
    adjudicate_draw_score: int = 8,
    adjudicate_draw_min_move: int = 40,
    adjudicate_draw_plies: int = 12,
) -> GameResult:
    board = chess.Board(start_fen) if start_fen else chess.Board()
    game = chess.pgn.Game()
    if start_fen:
        game.setup(board)
    game.headers.update({
        "Event": event,
        "Site": "Local",
        "Date": datetime.now().strftime("%Y.%m.%d"),
        "Round": str(game_number),
        "White": white_engine.name,
        "Black": black_engine.name,
    })
    white_threads = getattr(white_engine, "threads", None)
    black_threads = getattr(black_engine, "threads", None)
    if (white_threads is not None and int(white_threads) > 1) or (
        black_threads is not None and int(black_threads) > 1
    ):
        game.headers["WhiteThreads"] = str(int(white_threads) if white_threads is not None else 1)
        game.headers["BlackThreads"] = str(int(black_threads) if black_threads is not None else 1)
    if white_limit != black_limit:
        game.headers["WhiteLimit"] = white_limit.token()
        game.headers["BlackLimit"] = black_limit.token()
    logs = [f"Game {game_number}: {white_engine.name} (White) vs {black_engine.name} (Black)"]
    try:
        white_engine.new_game(start_fen)
        black_engine.new_game(start_fen)
    except Exception as exc:
        raise EngineError(f"Could not initialize game {game_number}: {exc}") from exc

    node = game
    white_win_streak = 0
    black_win_streak = 0
    draw_streak = 0

    for _ply in range(max_plies):
        if board.is_game_over(claim_draw=True):
            break
        mover = white_engine if board.turn == chess.WHITE else black_engine
        limit = white_limit if board.turn == chess.WHITE else black_limit
        turn_before_move = board.turn
        fullmove_before_move = board.fullmove_number
        try:
            move, info = mover.get_move(limit)
        except Exception as exc:
            result = _forfeit_result(board.turn)
            logs.append(f"{mover.name} forfeits: {exc}")
            game.headers["Termination"] = "engine failure"
            game.headers["Failure"] = _failure_header(mover, exc)
            game.headers["FailurePly"] = (
                f"{board.fullmove_number}{'.' if board.turn == chess.WHITE else '...'}"
            )
            game.headers["Result"] = result
            return GameResult(result, game, "\n".join(logs) + "\n")
        if move not in board.legal_moves:
            result = _forfeit_result(board.turn)
            logs.append(f"{mover.name} forfeits: illegal move {move.uci()}")
            game.headers["Termination"] = "illegal move"
            game.headers["Result"] = result
            return GameResult(result, game, "\n".join(logs) + "\n")

        move_uci = move.uci()
        board.push(move)
        node = node.add_variation(move)
        if info:
            _set_node_comment(node, info)
        for engine, loses_as_white in ((white_engine, True), (black_engine, False)):
            try:
                engine.push(move_uci)
            except Exception as exc:
                result = "0-1" if loses_as_white else "1-0"
                logs.append(f"{engine.name} forfeits while synchronizing {move_uci}: {exc}")
                game.headers["Termination"] = "engine state synchronization failure"
                game.headers["Failure"] = _failure_header(engine, exc)
                game.headers["FailurePly"] = move_uci
                game.headers["Result"] = result
                return GameResult(result, game, "\n".join(logs) + "\n")

        if adjudicate:
            mover_score = getattr(mover, "last_score_cp", None)
            if mover_score is None and info:
                mover_score = extract_score_from_info(info)

            if mover_score is not None:
                white_pov = mover_score if turn_before_move == chess.WHITE else -mover_score
                if white_pov >= adjudicate_win_score:
                    white_win_streak += 1
                    black_win_streak = 0
                elif white_pov <= -adjudicate_win_score:
                    black_win_streak += 1
                    white_win_streak = 0
                else:
                    white_win_streak = 0
                    black_win_streak = 0

                if (
                    fullmove_before_move >= adjudicate_draw_min_move
                    and abs(white_pov) <= adjudicate_draw_score
                ):
                    draw_streak += 1
                else:
                    draw_streak = 0

                if white_win_streak >= adjudicate_win_plies:
                    result = "1-0"
                    game.headers["Termination"] = (
                        f"adjudicated: White decisive advantage "
                        f"(+{adjudicate_win_score} cp for {adjudicate_win_plies} plies)"
                    )
                    game.headers["Result"] = result
                    logs.append(f"Result: {result} (adjudicated win)")
                    return GameResult(result, game, "\n".join(logs) + "\n")
                if black_win_streak >= adjudicate_win_plies:
                    result = "0-1"
                    game.headers["Termination"] = (
                        f"adjudicated: Black decisive advantage "
                        f"(-{adjudicate_win_score} cp for {adjudicate_win_plies} plies)"
                    )
                    game.headers["Result"] = result
                    logs.append(f"Result: {result} (adjudicated win)")
                    return GameResult(result, game, "\n".join(logs) + "\n")
                if draw_streak >= adjudicate_draw_plies:
                    result = "1/2-1/2"
                    game.headers["Termination"] = (
                        f"adjudicated draw (score within {adjudicate_draw_score} cp "
                        f"for {adjudicate_draw_plies} plies after move {adjudicate_draw_min_move})"
                    )
                    game.headers["Result"] = result
                    logs.append(f"Result: {result} (adjudicated draw)")
                    return GameResult(result, game, "\n".join(logs) + "\n")
            else:
                white_win_streak = 0
                black_win_streak = 0
                draw_streak = 0
    else:
        result = "1/2-1/2"
        game.headers["Termination"] = f"adjudicated draw at {max_plies} plies"
        game.headers["Result"] = result
        logs.append(f"Result: {result} (maximum plies)")
        return GameResult(result, game, "\n".join(logs) + "\n")

    result = board.result(claim_draw=True)
    game.headers["Result"] = result
    logs.append(f"Result: {result}")
    return GameResult(result, game, "\n".join(logs) + "\n")


def run_depth1_warmup_game(engines: EnginePair, *, worker_id: int = 0) -> GameResult:
    """Play and discard one complete start-position game at depth 1."""
    limit = SearchLimit(depth=1)
    print(
        f"[warmup] worker {worker_id + 1}: startpos, depth=1, "
        f"{engines.first.name} vs {engines.second.name}...",
        flush=True,
    )
    started = time.perf_counter()
    result = play_game(
        engines.first,
        engines.second,
        limit,
        limit,
        0,
        start_fen=None,
        event="Tournament Warm-up (discarded)",
        max_plies=400,
        adjudicate=False,
    )
    termination = result.pgn.headers.get("Termination", "")
    failure_markers = (
        "engine failure",
        "illegal move",
        "engine state synchronization failure",
    )
    if termination in failure_markers:
        detail = result.log.strip().splitlines()[-1] if result.log.strip() else termination
        raise EngineError(f"Depth-1 warm-up failed: {detail}")
    plies = sum(1 for _ in result.pgn.mainline_moves())
    print(
        f"[warmup] worker {worker_id + 1}: complete, result={result.result}, "
        f"plies={plies}, elapsed={time.perf_counter() - started:.1f}s (discarded)",
        flush=True,
    )
    return result


@dataclass
class PairResult:
    pair_number: int
    game_a: GameResult
    game_b: GameResult


def play_pair(
    engines: EnginePair,
    pair_number: int,
    opening_fen: Optional[str],
    first_limit: SearchLimit,
    second_limit: SearchLimit,
    *,
    event: str,
    max_plies: int,
    adjudicate: bool = True,
    adjudicate_win_score: int = 500,
    adjudicate_win_plies: int = 10,
    adjudicate_draw_score: int = 8,
    adjudicate_draw_min_move: int = 40,
    adjudicate_draw_plies: int = 12,
) -> PairResult:
    game_a = play_game(
        engines.first, engines.second, first_limit, second_limit,
        2 * pair_number - 1, start_fen=opening_fen, event=event, max_plies=max_plies,
        adjudicate=adjudicate,
        adjudicate_win_score=adjudicate_win_score,
        adjudicate_win_plies=adjudicate_win_plies,
        adjudicate_draw_score=adjudicate_draw_score,
        adjudicate_draw_min_move=adjudicate_draw_min_move,
        adjudicate_draw_plies=adjudicate_draw_plies,
    )
    game_b = play_game(
        engines.second, engines.first, second_limit, first_limit,
        2 * pair_number, start_fen=opening_fen, event=event, max_plies=max_plies,
        adjudicate=adjudicate,
        adjudicate_win_score=adjudicate_win_score,
        adjudicate_win_plies=adjudicate_win_plies,
        adjudicate_draw_score=adjudicate_draw_score,
        adjudicate_draw_min_move=adjudicate_draw_min_move,
        adjudicate_draw_plies=adjudicate_draw_plies,
    )
    return PairResult(pair_number, game_a, game_b)


def score_for_first(result: str, first_is_white: bool) -> float:
    if result == "1-0":
        return 1.0 if first_is_white else 0.0
    if result == "0-1":
        return 0.0 if first_is_white else 1.0
    return 0.5


class SPRTTest:
    def __init__(self, elo0: float = 0.0, elo1: float = 10.0, alpha: float = 0.05, beta: float = 0.05) -> None:
        if elo1 <= elo0:
            raise ValueError("SPRT elo1 must be greater than elo0")
        self.elo0 = float(elo0)
        self.elo1 = float(elo1)
        self.a = math.log((1.0 - beta) / alpha)
        self.b = math.log(beta / (1.0 - alpha))
        self.pair_scores: list[float] = []

    def add_pair_result(self, score: float) -> None:
        self.pair_scores.append(float(score))

    def check_status(self) -> tuple[str, float]:
        n = len(self.pair_scores)
        if n < 5:
            return "Continue", 0.0
        mean = sum(self.pair_scores) / n
        variance = sum(value * value for value in self.pair_scores) / n - mean * mean
        if variance <= 1e-10:
            return "Continue", 0.0
        mu0 = 2.0 / (1.0 + 10.0 ** (-self.elo0 / 400.0))
        mu1 = 2.0 / (1.0 + 10.0 ** (-self.elo1 / 400.0))
        llr = (mu1 - mu0) / variance * (
            sum(self.pair_scores) - n * (mu0 + mu1) / 2.0
        )
        if llr >= self.a:
            return "H1 Accepted (Engine improved)", llr
        if llr <= self.b:
            return "H0 Accepted (No improvement)", llr
        return "Continue", llr


def calculate_elo_statistics(wins: int, draws: int, losses: int) -> tuple[float, float]:
    games = wins + draws + losses
    if games <= 0:
        return 0.0, 0.0
    score = (wins + 0.5 * draws) / games
    if score <= 0.0:
        return -math.inf, 0.0
    if score >= 1.0:
        return math.inf, 0.0
    elo = -400.0 * math.log10(1.0 / score - 1.0)
    variance = max(0.0, (wins + 0.25 * draws) / games - score * score)
    se = math.sqrt(variance) / math.sqrt(games)
    gradient = 400.0 / (math.log(10.0) * score * (1.0 - score))
    return elo, 1.96 * se * gradient


@dataclass
class StageResult:
    games: int
    wins: int
    draws: int
    losses: int
    points: float
    status: str
    llr: float
    pgn_path: str


def run_stage(
    engine_pairs: Sequence[EnginePair],
    openings: Sequence[Optional[str]],
    *,
    games: int,
    first_limit: SearchLimit,
    second_limit: SearchLimit,
    first_name: str,
    second_name: str,
    pgn_path: str,
    event: str,
    use_sprt: bool = True,
    sprt_elo0: float = 0.0,
    sprt_elo1: float = 10.0,
    early_trash: bool = False,
    early_trash_min_games: int = 80,
    early_trash_max_score_pct: float = 40.0,
    max_plies: int = 400,
    adjudicate: bool = True,
    adjudicate_win_score: int = 500,
    adjudicate_win_plies: int = 10,
    adjudicate_draw_score: int = 8,
    adjudicate_draw_min_move: int = 40,
    adjudicate_draw_plies: int = 12,
) -> StageResult:
    if games < 2 or games % 2:
        raise ValueError("Games must be an even integer >= 2")
    if not engine_pairs:
        raise ValueError("No engine workers were created")
    openings = list(openings) or [None]
    pgn = Path(pgn_path).resolve()
    pgn.parent.mkdir(parents=True, exist_ok=True)
    pgn.write_text("", encoding="utf-8")

    workers: queue.Queue[EnginePair] = queue.Queue()
    active = list(engine_pairs[: min(len(engine_pairs), games // 2)])
    for pair in active:
        workers.put(pair)

    def task(pair_number: int) -> PairResult:
        worker = workers.get()
        try:
            opening = openings[(pair_number - 1) % len(openings)]
            return play_pair(
                worker, pair_number, opening, first_limit, second_limit,
                event=event, max_plies=max_plies,
                adjudicate=adjudicate,
                adjudicate_win_score=adjudicate_win_score,
                adjudicate_win_plies=adjudicate_win_plies,
                adjudicate_draw_score=adjudicate_draw_score,
                adjudicate_draw_min_move=adjudicate_draw_min_move,
                adjudicate_draw_plies=adjudicate_draw_plies,
            )
        finally:
            workers.put(worker)

    sprt = SPRTTest(sprt_elo0, sprt_elo1)
    wins = draws = losses = 0
    points = 0.0
    played = 0
    status = "Continue" if use_sprt else "Disabled (full games)"
    llr = 0.0
    pair_count = games // 2
    next_pair = 1
    executor = ThreadPoolExecutor(max_workers=len(active), thread_name_prefix="match")
    pending = set()
    try:
        while next_pair <= pair_count and len(pending) < len(active):
            pending.add(executor.submit(task, next_pair))
            next_pair += 1
        stop = False
        with pgn.open("a", encoding="utf-8", newline="\n") as pgn_stream:
            while pending and not stop:
                completed, pending = wait(pending, return_when=FIRST_COMPLETED)
                for future in completed:
                    pair = future.result()  # Never hide worker failures.
                    a = score_for_first(pair.game_a.result, True)
                    b = score_for_first(pair.game_b.result, False)
                    pair_score = a + b
                    sprt.add_pair_result(pair_score)
                    points += pair_score
                    played += 2
                    for value in (a, b):
                        if value == 1.0:
                            wins += 1
                        elif value == 0.0:
                            losses += 1
                        else:
                            draws += 1
                    pgn_stream.write(_export_pgn(pair.game_a.pgn) + "\n\n")
                    pgn_stream.write(_export_pgn(pair.game_b.pgn) + "\n\n")
                    pgn_stream.flush()
                    print(pair.game_a.log + pair.game_b.log, end="", flush=True)

                    score_pct = 100.0 * points / played
                    elo, error = calculate_elo_statistics(wins, draws, losses)
                    if use_sprt:
                        status, llr = sprt.check_status()
                    print(
                        f"After {played // 2} pairs ({played} games): "
                        f"{first_name} {points:.1f} ({wins}W {draws}D {losses}L), "
                        f"score={score_pct:.1f}%, Elo={elo:+.1f} ±{error:.1f}",
                        flush=True,
                    )
                    if use_sprt:
                        print(
                            f"SPRT LLR={llr:.2f}, bounds=[{sprt.b:.2f}, {sprt.a:.2f}], {status}",
                            flush=True,
                        )
                    trash_hit = (
                        early_trash
                        and played >= early_trash_min_games
                        and score_pct <= early_trash_max_score_pct
                    )
                    if trash_hit:
                        status = (
                            f"Early trash (games>={early_trash_min_games}, "
                            f"score<={early_trash_max_score_pct:.1f}%)"
                        )
                    if trash_hit or (use_sprt and status != "Continue"):
                        stop = True
                        break
                    if next_pair <= pair_count:
                        pending.add(executor.submit(task, next_pair))
                        next_pair += 1
            if stop:
                for future in pending:
                    future.cancel()
    finally:
        executor.shutdown(wait=True, cancel_futures=True)

    return StageResult(played, wins, draws, losses, points, status, llr, str(pgn))


def resolve_default_openings_epd(root: Path, epd_path: Optional[str] = None) -> str:
    """Resolve opening EPD path: explicit -> UHO_Lichess_4852_v1 -> uho_30k -> openings.epd."""
    if epd_path is not None and str(epd_path).strip() != "":
        resolved = Path(epd_path)
        if not resolved.exists():
            raise FileNotFoundError(f"Openings EPD not found: {resolved}")
        return str(resolved)
    for candidate in (
        root / "data" / "UHO_Lichess_4852_v1.epd",
        root / "data" / "uho_30k.epd",
        root / "data" / "openings.epd",
    ):
        if candidate.exists():
            return str(candidate)
    return str(root / "data" / "openings.epd")


def _parse_epd_line_fast(raw: str) -> Optional[str]:
    line = raw.strip()
    if not line or line.startswith("#"):
        return None
    if ";" in line:
        line = line.split(";", 1)[0].strip()
    parts = line.split()
    if len(parts) < 4:
        return None
    if parts[0].count("/") == 7 and parts[1] in ("w", "b"):
        if len(parts) >= 6 and parts[4].isdigit() and parts[5].isdigit():
            return " ".join(parts[:6])
        return " ".join(parts[:4]) + " 0 1"
    try:
        return chess.Board(line).fen()
    except ValueError:
        try:
            return chess.Board(" ".join(parts[:4]) + " 0 1").fen()
        except ValueError:
            return None


def load_openings(
    *,
    epd_path: Optional[str] = None,
    pgn_path: Optional[str] = None,
    pgn_plies: int = 16,
    enabled: bool = True,
    limit: int = 0,
    seed: Optional[int] = None,
) -> list[Optional[str]]:
    if not enabled:
        return [None]
    positions: list[Optional[str]] = []
    seen: set[str] = set()
    if pgn_path:
        with open(pgn_path, "r", encoding="utf-8", errors="replace") as stream:
            while True:
                game = chess.pgn.read_game(stream)
                if game is None:
                    break
                board = game.board()
                for ply, move in enumerate(game.mainline_moves()):
                    if ply >= pgn_plies:
                        break
                    board.push(move)
                fen = board.fen()
                key = " ".join(fen.split()[:4])
                if key not in seen:
                    seen.add(key)
                    positions.append(fen)
                    if limit > 0 and len(positions) >= limit:
                        break
    elif epd_path and os.path.exists(epd_path):
        file_size = os.path.getsize(epd_path)
        start_offset = 0
        if limit > 0 and seed is not None and file_size > 5_000_000:
            import random as _random

            start_offset = _random.Random(seed).randrange(file_size)

        def _consume(stream, *, stop_at: Optional[int] = None) -> None:
            while True:
                if stop_at is not None and stream.tell() >= stop_at:
                    break
                raw_bytes = stream.readline()
                if not raw_bytes:
                    break
                fen = _parse_epd_line_fast(raw_bytes.decode("utf-8", errors="replace"))
                if fen is None:
                    continue
                key = " ".join(fen.split()[:4])
                if key not in seen:
                    seen.add(key)
                    positions.append(fen)
                    if limit > 0 and len(positions) >= limit:
                        return

        with open(epd_path, "rb") as stream:
            if start_offset > 0:
                stream.seek(start_offset)
                stream.readline()  # discard partial line
                _consume(stream)
                if limit <= 0 or len(positions) < limit:
                    stream.seek(0)
                    _consume(stream, stop_at=start_offset)
            else:
                _consume(stream)
    return positions or [None]


def clear_numba_cache(root_dir: str) -> None:
    """Explicit maintenance action; normal match runs preserve disk caches."""
    root = Path(root_dir).resolve()
    print(f"Clearing Numba __pycache__ directories under {root}...", flush=True)
    for cache_dir in root.rglob("__pycache__"):
        if cache_dir.is_dir():
            shutil.rmtree(cache_dir, ignore_errors=True)
    with _UCI_CACHE_LOCK:
        _UCI_WARMED_KEYS.clear()


def _import_cpp_match_backend() -> object:
    """Thin adapter loader for `cpp_engine/tools/cpp_match_backend.py`."""
    repo_root = Path(__file__).resolve().parents[1]
    cpp_tools_dir = repo_root / "cpp_engine" / "tools"
    if not (cpp_tools_dir / "cpp_match_backend.py").is_file():
        raise FileNotFoundError(
            f"C++ match backend not found at {cpp_tools_dir}; ensure cpp_engine/ is present."
        )
    if str(cpp_tools_dir) not in sys.path:
        sys.path.insert(0, str(cpp_tools_dir))
    import cpp_match_backend  # type: ignore[import-not-found]

    return cpp_match_backend


def resolve_cpp_engine_exe(exe_path: Optional[str | Path] = None) -> Optional[Path]:
    """Return resolved `cpp_engine/chess_cpp(.exe)` path if built, else None."""
    try:
        backend = _import_cpp_match_backend()
        return backend.resolve_cpp_exe(exe_path or None)
    except (ImportError, FileNotFoundError):
        return None


def _format_indexed_overrides(
    index_map: Mapping[str, int],
    params: Optional[Mapping[str, float | int]],
) -> str:
    if not params:
        return "-"
    parts = []
    for name, val in params.items():
        if name not in index_map:
            raise KeyError(f"Unknown parameter name: {name!r}")
        parts.append(f"{int(index_map[name])}={int(round(val))}")
    return ",".join(parts) if parts else "-"


class TournamentSpsaPool:
    """Unified match-pair pool for SPSA trainers built on `tools/match_core.py`.

    Supports:
    - ``backend="cpp"``: fast persistent `chess_cpp match-worker` adapter (zero pipe overhead)
    - ``backend="uci"``: persistent `UciEngine` pairs via `match_core.play_pair` with live
      per-pair `EvalWeights`/`SearchTune` `setoption` updates
    """

    def __init__(
        self,
        *,
        mode: str,
        index_map: Mapping[str, int],
        backend: str = "cpp",
        concurrency: int = 1,
        tt_mb: int = 16,
        threads: int = 1,
        exe_path: Optional[str | Path] = None,
        nnue_spec: Optional[str] = None,
        affinity_masks: Optional[Sequence[int]] = None,
    ) -> None:
        if mode not in ("eval", "search"):
            raise ValueError(f"mode must be 'eval' or 'search', got {mode!r}")
        if backend not in ("cpp", "uci"):
            raise ValueError(f"TournamentSpsaPool supports backend 'cpp' or 'uci', got {backend!r}")
        self.mode = mode
        self.index_map = {str(k): int(v) for k, v in index_map.items()}
        self.backend = backend
        self.concurrency = max(1, int(concurrency))
        self.tt_mb = max(1, int(tt_mb))
        self.threads = max(1, int(threads))
        self.uci_option_name = "EvalWeights" if mode == "eval" else "SearchTune"
        self._cpp_pool = None
        self._cpp_default_adj: Optional[Mapping[str, int]] = None
        self._uci_pairs: list[tuple[UciEngine, UciEngine]] = []

        resolved_exe = resolve_cpp_engine_exe(exe_path) if backend == "cpp" or exe_path is None else Path(exe_path).resolve()
        if resolved_exe is None or not resolved_exe.is_file():
            raise FileNotFoundError(
                f"Engine executable not found ({exe_path or 'cpp_engine/chess_cpp'}); build it first."
            )
        self.exe_path = resolved_exe

        if backend == "cpp":
            mod = _import_cpp_match_backend()
            self._cpp_default_adj = dict(mod.DEFAULT_ADJUDICATION)
            self._cpp_pool = mod.CppWorkerPool(
                concurrency=self.concurrency,
                tt_mb=self.tt_mb,
                threads=self.threads,
                exe_path=self.exe_path,
                nnue_a=nnue_spec,
                nnue_b=nnue_spec,
            )
        else:
            base_opts: dict[str, object] = {
                "OwnBook": False,
                "Hash": self.tt_mb,
                "Threads": self.threads,
            }
            if nnue_spec is not None:
                low = str(nnue_spec).strip().lower()
                if low in ("", "off", "none", "<empty>"):
                    base_opts["UseNNUE"] = False
                    base_opts["EvalFile"] = "<empty>"
                else:
                    base_opts["EvalFile"] = str(nnue_spec)
                    base_opts["UseNNUE"] = True
            masks = [int(m) for m in affinity_masks] if affinity_masks else None
            try:
                for wid in range(self.concurrency):
                    mask = masks[wid % len(masks)] if masks else None
                    eng_a = UciEngine("SPSA_Minus", str(self.exe_path), options=dict(base_opts), affinity_mask=mask)
                    eng_b = UciEngine("SPSA_Plus", str(self.exe_path), options=dict(base_opts), affinity_mask=mask)
                    eng_a.start()
                    eng_b.start()
                    self._uci_pairs.append((eng_a, eng_b))
            except Exception:
                self.close()
                raise

    @property
    def backend_label(self) -> str:
        return "tournament_cpp_worker" if self.backend == "cpp" else "tournament_uci"

    def verify_live(self) -> bool:
        if self._cpp_pool is not None:
            return bool(self._cpp_pool.verify_live())
        return bool(self._uci_pairs)

    def play_pair(
        self,
        worker_id: int,
        fen: str,
        params_minus: Mapping[str, float | int],
        params_plus: Mapping[str, float | int],
        *,
        nodes: int = 0,
        movetime_ms: int = 0,
        max_plies: int = 400,
        adjudicate: bool = True,
    ) -> tuple[float, float, int, int, int, float]:
        spec_a = _format_indexed_overrides(self.index_map, params_minus)
        spec_b = _format_indexed_overrides(self.index_map, params_plus)
        if self._cpp_pool is not None:
            ew_a, ew_b = (spec_a, spec_b) if self.mode == "eval" else ("-", "-")
            tune_a, tune_b = (spec_a, spec_b) if self.mode == "search" else ("-", "-")
            return self._cpp_pool.workers[worker_id].play_pair(
                fen,
                ew_a=ew_a,
                ew_b=ew_b,
                tune_a=tune_a,
                tune_b=tune_b,
                nodes=int(nodes),
                movetime_ms=int(movetime_ms),
                max_plies=int(max_plies),
                adjudicate=self._cpp_default_adj if adjudicate else None,
            )

        t0 = time.time()
        eng_a, eng_b = self._uci_pairs[worker_id]
        eng_a.set_option(self.uci_option_name, "default" if spec_a == "-" else spec_a)
        eng_b.set_option(self.uci_option_name, "default" if spec_b == "-" else spec_b)
        if int(movetime_ms) > 0:
            limit = SearchLimit(time_ms=int(movetime_ms))
        elif int(nodes) > 0:
            limit = SearchLimit(nodes=int(nodes))
        else:
            limit = SearchLimit(nodes=10000)
        pair_res = play_pair(
            EnginePair(first=eng_a, second=eng_b),
            1,
            fen,
            limit,
            limit,
            event="SPSA Pair",
            max_plies=int(max_plies),
            adjudicate=bool(adjudicate),
            adjudicate_win_score=800,
            adjudicate_win_plies=6,
            adjudicate_draw_score=10,
            adjudicate_draw_min_move=30,
            adjudicate_draw_plies=10,
        )
        pts_a = score_for_first(pair_res.game_a.result, True) + score_for_first(pair_res.game_b.result, False)
        pts_b = 2.0 - pts_a
        g1_plies = len(list(pair_res.game_a.pgn.mainline_moves()))
        g2_plies = len(list(pair_res.game_b.pgn.mainline_moves()))
        return (pts_a, pts_b, g1_plies, g2_plies, 0, max(1e-6, time.time() - t0))

    def close(self) -> None:
        if self._cpp_pool is not None:
            self._cpp_pool.close()
            self._cpp_pool = None
        for eng_a, eng_b in self._uci_pairs:
            eng_a.terminate()
            eng_b.terminate()
        self._uci_pairs.clear()

    def __enter__(self) -> "TournamentSpsaPool":
        return self

    def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
        self.close()
