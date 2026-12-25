"""Bit-exact parity, SHA-256 tamper rejection, UCI, and match-worker tests for C++17 AVX2 NNUE."""
from __future__ import annotations

import os
import re
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path
from typing import List, Optional

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
CPP_ROOT = REPO_ROOT / "cpp_engine"
CPP_TOOLS = CPP_ROOT / "tools"


def _find_cpp_exe() -> Optional[Path]:
    name = "chess_cpp.exe" if os.name == "nt" else "chess_cpp"
    cand = CPP_ROOT / name
    return cand.resolve() if cand.is_file() else None


_CPP_EXE = _find_cpp_exe()

STARTPOS_FEN = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"
KIWIPETE_FEN = "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1"


class _UciClient:
    """Minimal synchronous UCI process wrapper with clean pipe/process teardown."""

    def __init__(self, exe_path: Path, timeout_s: float = 30.0) -> None:
        self.exe_path = exe_path
        self.timeout_s = timeout_s
        self._proc = subprocess.Popen(
            [str(exe_path)],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            cwd=str(exe_path.parent),
            text=True,
            encoding="utf-8",
            bufsize=1,
        )

    def send(self, cmd: str) -> None:
        assert self._proc.stdin is not None
        self._proc.stdin.write(cmd + "\n")
        self._proc.stdin.flush()

    def read_until(self, predicate) -> List[str]:
        assert self._proc.stdout is not None
        lines: List[str] = []
        deadline = time.monotonic() + self.timeout_s
        while time.monotonic() < deadline:
            line = self._proc.stdout.readline()
            if not line:
                stderr_out = self._proc.stderr.read() if self._proc.stderr else ""
                raise RuntimeError(
                    f"UCI process exited early (rc={self._proc.poll()}): {stderr_out}"
                )
            stripped = line.strip()
            lines.append(stripped)
            if predicate(stripped):
                return lines
        raise TimeoutError(f"Timed out waiting for UCI response; got {lines[-5:]}")

    def close(self) -> int:
        rc = self._proc.poll()
        if rc is None:
            try:
                self.send("quit")
                rc = self._proc.wait(timeout=5.0)
            except Exception:
                self._proc.terminate()
                try:
                    rc = self._proc.wait(timeout=2.0)
                except Exception:
                    self._proc.kill()
                    rc = self._proc.wait(timeout=2.0)
        for stream in (self._proc.stdin, self._proc.stdout, self._proc.stderr):
            if stream is not None:
                try:
                    stream.close()
                except Exception:
                    pass
        return int(rc)

    def __enter__(self) -> "_UciClient":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()


def _parse_nnue_eval_output(stdout: str):
    m_raw = re.search(r"\braw=(-?\d+)\b", stdout)
    m_eval = re.search(r"\beval=(-?\d+)\b", stdout)
    if not m_raw or not m_eval:
        raise AssertionError(f"Could not parse raw=/eval= from nnue-eval output: {stdout!r}")
    return int(m_raw.group(1)), int(m_eval.group(1))


def _legal_uci_moves(fen: str) -> set[str]:
    from chess_engine.classical.core import generate_legal_moves
    from chess_engine.classical.fen_parser import parse_fen
    from chess_engine.classical.move import move_to_uci

    pb, ob, gs = parse_fen(fen)
    return {move_to_uci(mv) for mv in generate_legal_moves(pb, ob, gs)}


@unittest.skipUnless(
    _CPP_EXE is not None,
    f"C++ engine binary not found at {CPP_ROOT / ('chess_cpp.exe' if os.name == 'nt' else 'chess_cpp')}; "
    "build with `make -C cpp_engine` to run C++ NNUE parity tests.",
)
class TestCppNnueParity(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        assert _CPP_EXE is not None
        cls.exe = _CPP_EXE
        if str(CPP_TOOLS) not in sys.path:
            sys.path.insert(0, str(CPP_TOOLS))

    def _run_cli(self, *args: str, timeout_s: float = 120.0) -> subprocess.CompletedProcess:
        return subprocess.run(
            [str(self.exe), *args],
            cwd=str(self.exe.parent),
            capture_output=True,
            text=True,
            encoding="utf-8",
            timeout=timeout_s,
        )

    def test_stage1_stage2_fallback_parity_exact(self) -> None:
        """Verify 0 cp bit-exact parity for Stage 1, Stage 2 (HM+10KB), fallback, and non-madd16."""
        import gen_nnue_reference as ref_mod

        from chess_engine.classical.engine_types import create_default_search_context
        from chess_engine.classical.fen_parser import parse_fen
        from chess_engine.nnue.evaluation import evaluate_position
        from chess_engine.nnue.nnue_net import (
            evaluate_numpy_reference,
            make_nnue_network,
            save_nnue_network,
        )

        # Build a small network with |l1w| > 128 to also exercise C++'s int64 scalar dot fallback.
        rng = np.random.default_rng(777)
        wide_l1w_net = make_nnue_network(
            rng.integers(-180, 181, size=(768, 128), dtype=np.int16),
            rng.integers(-180, 181, size=(128,), dtype=np.int16),
            rng.integers(-300, 301, size=(8, 256), dtype=np.int16),
            rng.integers(-1500, 1501, size=(8,), dtype=np.int16),
            input_buckets=1,
            hidden_size=128,
            output_buckets=8,
            flags=0,
        )

        cases = [
            ("stage1", ref_mod.build_stage1_network(), False),
            ("stage2", ref_mod.build_stage2_network(), False),
            ("fallback", ref_mod.build_fallback_network(), True),
            ("wide_l1w_scalar", wide_l1w_net, False),
        ]

        with tempfile.TemporaryDirectory(prefix="test_cpp_nnue_parity_") as tmp:
            tmp_dir = Path(tmp)
            for name, net, is_fallback in cases:
                with self.subTest(net=name):
                    ref_path = tmp_dir / f"ref_{name}.txt"
                    n_s, n_q = ref_mod.write_reference_file(ref_path, net)
                    self.assertGreaterEqual(n_s, 50)
                    self.assertGreaterEqual(n_q, 6)

                    if is_fallback:
                        net_spec = "fallback"
                    else:
                        net_path = tmp_dir / f"{name}.nnue"
                        save_nnue_network(net_path, net)
                        net_spec = str(net_path.resolve())

                    proc = ref_mod.run_parity_check(self.exe, net_spec, ref_path)
                    self.assertEqual(
                        proc.returncode,
                        0,
                        f"nnue-parity failed for {name} (rc={proc.returncode}):\n"
                        f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}",
                    )
                    self.assertRegex(
                        proc.stdout,
                        r"max_diff\s*=\s*0\b",
                        f"Expected max_diff=0 for {name}, got:\n{proc.stdout}",
                    )

                    # Also cross-check `nnue-eval` CLI directly on Startpos and Kiwipete.
                    ctx = create_default_search_context(tt_mb=1, net=net, use_simd=True)
                    for fen in (STARTPOS_FEN, KIWIPETE_FEN):
                        pb, ob, gs = parse_fen(fen)
                        exp_raw = int(evaluate_numpy_reference(pb, int(gs[0]), net))
                        exp_eval = int(evaluate_position(pb, ob, gs, ctx=ctx)[0])
                        ev_proc = self._run_cli("nnue-eval", net_spec, fen)
                        self.assertEqual(
                            ev_proc.returncode,
                            0,
                            f"nnue-eval failed for {name}: {ev_proc.stderr}",
                        )
                        got_raw, got_eval = _parse_nnue_eval_output(ev_proc.stdout)
                        self.assertEqual(got_raw, exp_raw, f"raw mismatch ({name}, {fen})")
                        self.assertEqual(got_eval, exp_eval, f"eval mismatch ({name}, {fen})")

    def test_tampered_nnue_rejected_by_sha256(self) -> None:
        """Tampered, truncated, and bad-magic `.nnue` files must be rejected by C++ SHA-256 check."""
        import gen_nnue_reference as ref_mod

        from chess_engine.nnue.nnue_net import save_nnue_network

        net = ref_mod.build_stage1_network(seed=303)
        with tempfile.TemporaryDirectory(prefix="test_cpp_nnue_tamper_") as tmp:
            tmp_dir = Path(tmp)
            good_path = tmp_dir / "good.nnue"
            save_nnue_network(good_path, net)
            with open(good_path, "rb") as f:
                good_bytes = f.read()

            # 1-bit payload flip -> SHA-256 mismatch
            tampered_bytes = bytearray(good_bytes)
            tampered_bytes[-1] ^= 0x01
            tampered_path = tmp_dir / "tampered.nnue"
            with open(tampered_path, "wb") as f:
                f.write(tampered_bytes)

            # Bad magic
            bad_magic = bytearray(good_bytes)
            bad_magic[0] ^= 0xFF
            bad_magic_path = tmp_dir / "bad_magic.nnue"
            with open(bad_magic_path, "wb") as f:
                f.write(bad_magic)

            # Truncated payload
            trunc_path = tmp_dir / "truncated.nnue"
            with open(trunc_path, "wb") as f:
                f.write(good_bytes[:-16])

            for label, bad_path in (
                ("sha256_tamper", tampered_path),
                ("bad_magic", bad_magic_path),
                ("truncated", trunc_path),
            ):
                with self.subTest(case=label):
                    proc = self._run_cli("nnue-eval", str(bad_path.resolve()))
                    self.assertNotEqual(
                        proc.returncode,
                        0,
                        f"Expected non-zero exit for {label}, got rc=0 stdout={proc.stdout!r}",
                    )
                    combined = (proc.stdout + "\n" + proc.stderr).lower()
                    self.assertTrue(
                        any(
                            kw in combined
                            for kw in ("sha", "hash", "checksum", "mismatch", "magic", "size", "trunc", "fail", "error", "invalid")
                        ),
                        f"Expected diagnostic error for {label}, got: {combined!r}",
                    )

            # UCI EvalFile must also reject tampered file cleanly without crashing.
            with _UciClient(self.exe) as uci:
                uci.send("uci")
                uci.read_until(lambda s: s == "uciok")
                uci.send(f"setoption name EvalFile value {tampered_path.resolve()}")
                uci.send("isready")
                lines = uci.read_until(lambda s: s == "readyok")
                joined = "\n".join(lines).lower()
                self.assertTrue(
                    any(
                        kw in joined
                        for kw in ("sha", "hash", "checksum", "mismatch", "fail", "error", "corrupt", "invalid")
                    ),
                    f"Expected UCI error info for tampered EvalFile, got: {lines!r}",
                )
                # Engine must remain usable (HCE) after rejecting tampered EvalFile.
                uci.send("position startpos")
                uci.send("go depth 2")
                go_lines = uci.read_until(lambda s: s.startswith("bestmove "))
                bm = go_lines[-1].split()[1]
                self.assertIn(bm, _legal_uci_moves(STARTPOS_FEN))
                rc = uci.close()
                self.assertEqual(rc, 0)

    def test_uci_nnue_options_hot_swap_and_lazy_smp(self) -> None:
        """Verify UCI UseNNUE/EvalFile advertisement, Stage1->Stage2 hot-swap, 2T Lazy SMP, and HCE restore."""
        import gen_nnue_reference as ref_mod

        from chess_engine.nnue.nnue_net import save_nnue_network

        s1_net = ref_mod.build_stage1_network(seed=404)
        s2_net = ref_mod.build_stage2_network(seed=505)
        legal_start = _legal_uci_moves(STARTPOS_FEN)
        legal_kiwi = _legal_uci_moves(KIWIPETE_FEN)

        with tempfile.TemporaryDirectory(prefix="test_cpp_nnue_uci_") as tmp:
            tmp_dir = Path(tmp)
            s1_path = tmp_dir / "stage1.nnue"
            s2_path = tmp_dir / "stage2.nnue"
            save_nnue_network(s1_path, s1_net)
            save_nnue_network(s2_path, s2_net)

            with _UciClient(self.exe) as uci:
                uci.send("uci")
                uci_lines = uci.read_until(lambda s: s == "uciok")
                opt_text = "\n".join(uci_lines)
                self.assertRegex(
                    opt_text,
                    r"option name UseNNUE type check default false",
                    f"Missing UseNNUE option in UCI output:\n{opt_text}",
                )
                self.assertRegex(
                    opt_text,
                    r"option name EvalFile type string default <empty>",
                    f"Missing EvalFile option in UCI output:\n{opt_text}",
                )

                # Configure 2-thread Lazy SMP + load Stage 1
                uci.send("setoption name Hash value 8")
                uci.send("setoption name Threads value 2")
                uci.send(f"setoption name EvalFile value {s1_path.resolve()}")
                uci.send("isready")
                uci.read_until(lambda s: s == "readyok")

                uci.send("position startpos")
                uci.send("go depth 4")
                s1_go = uci.read_until(lambda s: s.startswith("bestmove "))
                bm1 = s1_go[-1].split()[1]
                self.assertIn(bm1, legal_start, f"Illegal Stage 1 bestmove: {bm1}")

                # Hot-swap to Stage 2 (10x768 HM -> 512x2 -> 8) on 2 threads
                uci.send(f"setoption name EvalFile value {s2_path.resolve()}")
                uci.send("isready")
                uci.read_until(lambda s: s == "readyok")

                uci.send(f"position fen {KIWIPETE_FEN}")
                uci.send("go depth 4")
                s2_go = uci.read_until(lambda s: s.startswith("bestmove "))
                bm2 = s2_go[-1].split()[1]
                self.assertIn(bm2, legal_kiwi, f"Illegal Stage 2 bestmove: {bm2}")

                # Switch back to HCE via UseNNUE false
                uci.send("setoption name UseNNUE value false")
                uci.send("isready")
                uci.read_until(lambda s: s == "readyok")

                uci.send("position startpos")
                uci.send("go depth 4")
                hce_go = uci.read_until(lambda s: s.startswith("bestmove "))
                bm3 = hce_go[-1].split()[1]
                self.assertIn(bm3, legal_start, f"Illegal HCE bestmove after switch back: {bm3}")

                # Also verify fallback + EvalFile <empty> reset path
                uci.send("setoption name EvalFile value fallback")
                uci.send("isready")
                uci.read_until(lambda s: s == "readyok")
                uci.send("setoption name EvalFile value <empty>")
                uci.send("isready")
                uci.read_until(lambda s: s == "readyok")

                rc = uci.close()
                self.assertEqual(rc, 0)

    def test_match_worker_set_nnue_and_pair(self) -> None:
        """Verify CppMatchWorker.set_nnue, error handling, and 2-game pair (`off` vs `fallback`)."""
        import cpp_match_backend as backend
        import gen_nnue_reference as ref_mod

        from chess_engine.nnue.nnue_net import save_nnue_network

        s1_net = ref_mod.build_stage1_network(seed=606)
        with tempfile.TemporaryDirectory(prefix="test_cpp_nnue_worker_") as tmp:
            tmp_dir = Path(tmp)
            s1_path = tmp_dir / "stage1.nnue"
            save_nnue_network(s1_path, s1_net)
            with open(s1_path, "rb") as f:
                tampered = bytearray(f.read())
            tampered[-1] ^= 0x01
            bad_path = tmp_dir / "tampered.nnue"
            with open(bad_path, "wb") as f:
                f.write(tampered)

            with backend.CppMatchWorker(
                self.exe,
                tt_mb=4,
                threads=1,
                nnue_a="off",
                nnue_b="fallback",
            ) as worker:
                pts_a, pts_b, p1, p2, nds, dt = worker.play_pair(
                    STARTPOS_FEN,
                    nodes=2000,
                    max_plies=120,
                    adjudicate=backend.DEFAULT_ADJUDICATION,
                )
                self.assertAlmostEqual(pts_a + pts_b, 2.0, places=6)
                self.assertGreater(p1, 0)
                self.assertGreater(p2, 0)
                self.assertGreater(nds, 0)
                self.assertGreaterEqual(dt, 0.0)

                # Hot-swap side A to Stage 1 .nnue via set_nnue() and verify another fast pair
                summary_a = worker.set_nnue("a", str(s1_path.resolve()))
                self.assertTrue(len(summary_a) > 0)
                pts_a2, pts_b2, _, _, nds2, _ = worker.play_pair(
                    STARTPOS_FEN,
                    nodes=1000,
                    max_plies=80,
                    adjudicate=backend.DEFAULT_ADJUDICATION,
                )
                self.assertAlmostEqual(pts_a2 + pts_b2, 2.0, places=6)
                self.assertGreater(nds2, 0)

                # Invalid/tampered file must raise RuntimeError without killing worker
                with self.assertRaises(RuntimeError):
                    worker.set_nnue("b", str(bad_path.resolve()))
                worker.ping()

                # Turn both sides back to HCE cleanly
                self.assertTrue(len(worker.set_nnue("a", "off")) > 0)
                self.assertTrue(len(worker.set_nnue("b", "off")) > 0)

            # End-to-end pool + run_match_cpp check with nnue_a="off", nnue_b="fallback"
            res = backend.run_match_cpp(
                "-",
                "-",
                [STARTPOS_FEN],
                games=2,
                nodes=2000,
                max_plies=120,
                nnue_a="off",
                nnue_b="fallback",
                concurrency=1,
                tt_mb=4,
                threads=1,
                adjudicate=backend.DEFAULT_ADJUDICATION,
                exe_path=self.exe,
                log_every=0,
            )
            self.assertEqual(res["games"], 2)
            self.assertEqual(res["pairs"], 1)
            self.assertAlmostEqual(res["pts_a"] + res["pts_b"], 2.0, places=6)
            self.assertGreater(res["total_nodes"], 0)


if __name__ == "__main__":
    unittest.main()
