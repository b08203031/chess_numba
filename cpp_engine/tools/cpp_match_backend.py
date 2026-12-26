#!/usr/bin/env python3
"""Persistent subprocess pool backend driving `chess_cpp match-worker`.

Each worker owns two long-lived C++ SearchPools (side A and side B) and plays
color-swapped pairs with zero Python GIL contention and zero per-game startup.
Supports both fixed-nodes and fixed-movetime per move.
"""
from __future__ import annotations

import concurrent.futures
import os
import queue
import subprocess
import threading
import time
from pathlib import Path
from typing import Mapping, Optional, Sequence, Tuple

CPP_ROOT = Path(__file__).resolve().parents[1]

DEFAULT_ADJUDICATION = {
    "win_cp": 800,
    "win_plies": 6,
    "draw_cp": 10,
    "draw_plies": 10,
    "draw_min_ply": 60,
}


def resolve_cpp_exe(exe_path: Optional[str | Path] = None) -> Path:
    if exe_path is not None:
        p = Path(exe_path)
        if not p.is_file():
            raise FileNotFoundError(f"C++ engine executable not found: {p}")
        return p.resolve()
    name = "chess_cpp.exe" if os.name == "nt" else "chess_cpp"
    cand = CPP_ROOT / name
    if cand.is_file():
        return cand.resolve()
    raise FileNotFoundError(
        f"C++ engine executable not found at {cand}; build it first with make / mingw32-make."
    )


def format_overrides(
    index_map: Mapping[str, int],
    params: Optional[Mapping[str, float | int]],
) -> str:
    if not params:
        return "-"
    parts = []
    for name, val in params.items():
        if name not in index_map:
            raise KeyError(f"Unknown parameter name: {name!r}")
        idx = int(index_map[name])
        parts.append(f"{idx}={int(round(val))}")
    return ",".join(parts) if parts else "-"


def normalize_nnue_spec(
    spec: str | Path,
    base_dir: Optional[Path] = None,
) -> str:
    """Normalize an NNUE specifier (`off`, `fallback`, or MinGW-safe `.nnue` path)."""
    s = str(spec).strip()
    low = s.lower()
    if low in ("", "off", "none", "<empty>"):
        return "off"
    if low == "fallback":
        return "fallback"
    p = Path(s)
    resolved: Optional[Path] = None
    if p.is_file():
        resolved = p.resolve()
    elif base_dir is not None and (base_dir / p).is_file():
        resolved = (base_dir / p).resolve()
    if resolved is None:
        return s
    if os.name == "nt":
        if base_dir is not None:
            try:
                rel = os.path.relpath(str(resolved), str(Path(base_dir).resolve())).replace("\\", "/")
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


class CppMatchWorker:
    """Client handle for one persistent `chess_cpp match-worker` process."""

    def __init__(
        self,
        exe_path: Path,
        tt_mb: int = 16,
        threads: int = 1,
        nnue_a: Optional[str] = None,
        nnue_b: Optional[str] = None,
    ) -> None:
        self.exe_path = Path(exe_path)
        self.tt_mb = max(1, int(tt_mb))
        self.threads = max(1, int(threads))
        self.nnue_a: Optional[str] = None
        self.nnue_b: Optional[str] = None
        kwargs = {}
        if os.name == "nt":
            kwargs["creationflags"] = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        self._proc = subprocess.Popen(
            [str(self.exe_path), "match-worker", str(self.tt_mb), str(self.threads)],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            cwd=str(self.exe_path.parent),
            text=True,
            encoding="utf-8",
            bufsize=1,
            **kwargs,
        )
        self._lock = threading.Lock()
        try:
            self.ping()
            if nnue_a is not None:
                self.set_nnue("a", nnue_a)
            if nnue_b is not None:
                self.set_nnue("b", nnue_b)
        except Exception:
            self.close()
            raise

    def _request(self, line: str) -> str:
        with self._lock:
            if self._proc.poll() is not None:
                stderr_out = self._proc.stderr.read() if self._proc.stderr else ""
                raise RuntimeError(
                    f"match-worker exited unexpectedly (code={self._proc.returncode}): {stderr_out}"
                )
            assert self._proc.stdin is not None and self._proc.stdout is not None
            self._proc.stdin.write(line + "\n")
            self._proc.stdin.flush()
            resp = self._proc.stdout.readline()
            if not resp:
                stderr_out = self._proc.stderr.read() if self._proc.stderr else ""
                raise RuntimeError(f"EOF from match-worker: {stderr_out}")
            return resp.strip()

    def ping(self) -> None:
        resp = self._request("ping")
        if resp != "pong":
            raise RuntimeError(f"Unexpected ping reply from match-worker: {resp!r}")

    def verify_live(self) -> bool:
        resp = self._request("verify-live")
        return resp == "ok 1"

    def set_nnue(self, side: str, spec: str) -> str:
        """Configure NNUE on side `'a'` or `'b'` (`'off'`, `'fallback'`, or `.nnue` path)."""
        side_norm = str(side).strip().lower()
        if side_norm not in ("a", "b"):
            raise ValueError(f"side must be 'a' or 'b', got {side!r}")
        spec_norm = normalize_nnue_spec(spec, base_dir=self.exe_path.parent)
        resp = self._request(f"set-nnue {side_norm} {spec_norm}")
        if not resp.startswith("ok "):
            raise RuntimeError(f"match-worker set-nnue error: {resp!r}")
        if side_norm == "a":
            self.nnue_a = spec_norm
        else:
            self.nnue_b = spec_norm
        return resp[3:].strip()

    def play_pair(
        self,
        fen: str,
        *,
        ew_a: str = "-",
        ew_b: str = "-",
        tune_a: str = "-",
        tune_b: str = "-",
        nodes: int = 0,
        movetime_ms: int = 0,
        max_plies: int = 400,
        adjudicate: Optional[Mapping[str, int]] = None,
    ) -> Tuple[float, float, int, int, int, float]:
        """Play one color-swapped pair.

        Returns ``(pts_a, pts_b, g1_plies, g2_plies, total_nodes, elapsed_s)``.
        """
        if adjudicate is not None:
            cfg = {**DEFAULT_ADJUDICATION, **adjudicate}
            adj_en = 1
        else:
            cfg = DEFAULT_ADJUDICATION
            adj_en = 0
        header = (
            f"{int(nodes)} {int(movetime_ms)} {int(max_plies)} {adj_en} "
            f"{int(cfg['win_cp'])} {int(cfg['win_plies'])} "
            f"{int(cfg['draw_cp'])} {int(cfg['draw_plies'])} {int(cfg['draw_min_ply'])}"
        )
        cmd = f"pair {header} | {ew_a} | {ew_b} | {tune_a} | {tune_b} | {fen}"
        resp = self._request(cmd)
        if not resp.startswith("ok "):
            raise RuntimeError(f"match-worker error: {resp!r}")
        parts = resp.split()
        if len(parts) < 7:
            raise RuntimeError(f"Malformed match-worker reply: {resp!r}")
        return (
            float(parts[1]),
            float(parts[2]),
            int(parts[3]),
            int(parts[4]),
            int(parts[5]),
            float(parts[6]),
        )

    def close(self) -> None:
        if self._proc.poll() is None:
            try:
                if self._proc.stdin is not None:
                    self._proc.stdin.write("quit\n")
                    self._proc.stdin.flush()
                self._proc.wait(timeout=2.0)
            except Exception:
                self._proc.terminate()
                try:
                    self._proc.wait(timeout=1.0)
                except Exception:
                    self._proc.kill()
        for stream in (self._proc.stdin, self._proc.stdout, self._proc.stderr):
            if stream is not None:
                try:
                    stream.close()
                except Exception:
                    pass

    def __enter__(self) -> "CppMatchWorker":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()


class CppWorkerPool:
    """Thread-safe pool of persistent `CppMatchWorker` processes."""

    def __init__(
        self,
        concurrency: int = 1,
        tt_mb: int = 16,
        threads: int = 1,
        exe_path: Optional[str | Path] = None,
        nnue_a: Optional[str] = None,
        nnue_b: Optional[str] = None,
    ) -> None:
        self.exe_path = resolve_cpp_exe(exe_path)
        self.concurrency = max(1, int(concurrency))
        self.tt_mb = max(1, int(tt_mb))
        self.threads = max(1, int(threads))
        self.nnue_a: Optional[str] = (
            normalize_nnue_spec(nnue_a, base_dir=self.exe_path.parent)
            if nnue_a is not None
            else None
        )
        self.nnue_b: Optional[str] = (
            normalize_nnue_spec(nnue_b, base_dir=self.exe_path.parent)
            if nnue_b is not None
            else None
        )
        self.workers: list[CppMatchWorker] = []
        try:
            for _ in range(self.concurrency):
                self.workers.append(
                    CppMatchWorker(
                        self.exe_path,
                        tt_mb=self.tt_mb,
                        threads=self.threads,
                        nnue_a=self.nnue_a,
                        nnue_b=self.nnue_b,
                    )
                )
        except Exception:
            self.close()
            raise
        self._avail: "queue.Queue[int]" = queue.Queue()
        for i in range(self.concurrency):
            self._avail.put(i)

    def acquire(self) -> Tuple[int, CppMatchWorker]:
        wid = self._avail.get()
        return wid, self.workers[wid]

    def release(self, wid: int) -> None:
        self._avail.put(wid)

    def verify_live(self) -> bool:
        return self.workers[0].verify_live()

    def set_nnue(self, side: str, spec: str) -> str:
        """Apply `set-nnue` to every worker in the pool."""
        side_norm = str(side).strip().lower()
        if side_norm not in ("a", "b"):
            raise ValueError(f"side must be 'a' or 'b', got {side!r}")
        spec_norm = normalize_nnue_spec(spec, base_dir=self.exe_path.parent)
        summary = ""
        for w in self.workers:
            summary = w.set_nnue(side_norm, spec_norm)
        if side_norm == "a":
            self.nnue_a = spec_norm
        else:
            self.nnue_b = spec_norm
        return summary

    def close(self) -> None:
        for w in self.workers:
            w.close()

    def __enter__(self) -> "CppWorkerPool":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()


def run_match_cpp(
    ew_a: str,
    ew_b: str,
    openings: Sequence[str],
    games: int,
    *,
    nodes: int = 0,
    movetime_ms: int = 0,
    tune_a: str = "-",
    tune_b: str = "-",
    nnue_a: Optional[str] = None,
    nnue_b: Optional[str] = None,
    worker_pool: Optional[CppWorkerPool] = None,
    concurrency: int = 1,
    tt_mb: int = 16,
    threads: int = 1,
    opening_offset: int = 0,
    max_plies: int = 400,
    adjudicate: Optional[Mapping[str, int]] = None,
    exe_path: Optional[str | Path] = None,
    log_every: int = 20,
) -> dict:
    """Run paired color-swapped games in parallel across persistent C++ workers."""
    if not openings:
        raise ValueError("openings list cannot be empty")
    n_pairs = max(1, int(games) // 2)
    owns_pool = worker_pool is None
    if owns_pool:
        pool = CppWorkerPool(
            concurrency=max(1, int(concurrency)),
            tt_mb=tt_mb,
            threads=threads,
            exe_path=exe_path,
            nnue_a=nnue_a,
            nnue_b=nnue_b,
        )
    else:
        pool = worker_pool
        if nnue_a is not None:
            norm_a = normalize_nnue_spec(nnue_a, base_dir=pool.exe_path.parent)
            if norm_a != pool.nnue_a:
                pool.set_nnue("a", norm_a)
        if nnue_b is not None:
            norm_b = normalize_nnue_spec(nnue_b, base_dir=pool.exe_path.parent)
            if norm_b != pool.nnue_b:
                pool.set_nnue("b", norm_b)

    assert pool is not None
    eff_c = min(pool.concurrency, max(1, int(concurrency)))
    t0 = time.time()
    pts_a = 0.0
    pts_b = 0.0
    total_nodes = 0
    total_plies = 0
    penta_a = [0, 0, 0, 0, 0]
    penta_b = [0, 0, 0, 0, 0]

    def _run_one(pair_i: int) -> Tuple[float, float, int, int, int]:
        fen = openings[(opening_offset + pair_i) % len(openings)]
        wid, worker = pool.acquire()
        try:
            pa, pb, p1, p2, nds, _dt = worker.play_pair(
                fen,
                ew_a=ew_a,
                ew_b=ew_b,
                tune_a=tune_a,
                tune_b=tune_b,
                nodes=nodes,
                movetime_ms=movetime_ms,
                max_plies=max_plies,
                adjudicate=adjudicate,
            )
            return pa, pb, p1, p2, nds
        finally:
            pool.release(wid)

    try:
        done = 0
        with concurrent.futures.ThreadPoolExecutor(max_workers=eff_c) as ex:
            futs = [ex.submit(_run_one, i) for i in range(n_pairs)]
            for fut in concurrent.futures.as_completed(futs):
                pa, pb, p1, p2, nds = fut.result()
                pts_a += pa
                pts_b += pb
                total_nodes += nds
                total_plies += p1 + p2
                idx_a = min(4, max(0, int(round(pa * 2.0))))
                idx_b = min(4, max(0, int(round(pb * 2.0))))
                penta_a[idx_a] += 1
                penta_b[idx_b] += 1
                done += 1
                if log_every > 0 and (done * 2) % log_every == 0:
                    el = max(1e-6, time.time() - t0)
                    print(
                        f"  [match-cpp] {done * 2}/{n_pairs * 2}g  "
                        f"score_b={pts_b / (done * 2):.3f}  penta_b={penta_b}  "
                        f"rate={(done * 2) / el:.2f} g/s  nps={total_nodes / el:.0f}",
                        flush=True,
                    )
    finally:
        if owns_pool:
            pool.close()

    elapsed = max(1e-6, time.time() - t0)
    total_games = n_pairs * 2
    return {
        "games": total_games,
        "pairs": n_pairs,
        "pts_a": pts_a,
        "pts_b": pts_b,
        "score_a": pts_a / total_games,
        "score_b": pts_b / total_games,
        "penta": penta_a,
        "penta_b": penta_b,
        "total_nodes": total_nodes,
        "total_plies": total_plies,
        "elapsed_s": elapsed,
        "nps": total_nodes / elapsed,
        "games_per_s": total_games / elapsed,
    }
