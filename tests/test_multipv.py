"""End-to-end tests for UCI MultiPV across C++17 (HCE & NNUE), Numba (Classical & NNUE), and assistant.py."""

import io
import os
import queue
import subprocess
import sys
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import MagicMock

import chess
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
CPP_EXE = ROOT / "cpp_engine" / ("chess_cpp.exe" if os.name == "nt" else "chess_cpp")

STARTPOS_FEN = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"
KIWIPETE_FEN = "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1"
ONE_LEGAL_MOVE_FEN = "7k/8/5K2/8/8/8/8/6R1 b - - 0 1"  # Only h8h7 is legal
MATE_IN_ONE_FEN = "6k1/5ppp/8/8/8/8/5PPP/3R2K1 w - - 0 1"  # d1d8 is mate in 1; many other legal moves


def _parse_uci_info_lines(stdout_text: str):
    """Parse UCI `info depth ...` lines and `bestmove` from stdout."""
    infos = []
    bestmove = None
    for raw in stdout_text.splitlines():
        parts = raw.strip().split()
        if not parts:
            continue
        if parts[0] == "bestmove" and len(parts) >= 2:
            bestmove = parts[1]
        elif parts[0] == "info" and "depth" in parts and "pv" in parts:
            d_idx = parts.index("depth")
            p_idx = parts.index("pv")
            entry = {
                "depth": int(parts[d_idx + 1]),
                "multipv": int(parts[parts.index("multipv") + 1]) if "multipv" in parts else None,
                "pv": parts[p_idx + 1 :],
            }
            if "score" in parts:
                s_idx = parts.index("score")
                entry["score_type"] = parts[s_idx + 1]
                entry["score_val"] = int(parts[s_idx + 2])
                if entry["score_type"] == "mate":
                    v = entry["score_val"]
                    entry["sort_score"] = (30000 - v) if v > 0 else (-30000 - v)
                else:
                    entry["sort_score"] = entry["score_val"]
            infos.append(entry)
    return infos, bestmove


def _run_uci_session(cmd: list[str], steps: list[tuple[list[str], str]], timeout: float = 120.0) -> str:
    """Run an interactive UCI subprocess, waiting for each expected marker before sending the next step."""
    proc = subprocess.Popen(
        cmd,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        bufsize=1,
        cwd=str(ROOT),
    )
    assert proc.stdin is not None and proc.stdout is not None and proc.stderr is not None
    lines = []
    try:
        for cmds_to_send, wait_prefix in steps:
            for c in cmds_to_send:
                proc.stdin.write(c + "\n")
            proc.stdin.flush()
            if wait_prefix:
                while True:
                    ln = proc.stdout.readline()
                    if not ln:
                        break
                    lines.append(ln)
                    if ln.strip().startswith(wait_prefix):
                        break
        proc.stdin.write("quit\n")
        proc.stdin.flush()
        rest_out, err = proc.communicate(timeout=timeout)
        if rest_out:
            lines.append(rest_out)
        if proc.returncode != 0:
            raise AssertionError(f"{cmd} exited {proc.returncode}: {err}")
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait(timeout=5.0)
    return "".join(lines)


def _run_cpp_uci(commands: list[str], timeout: float = 30.0) -> str:
    """Split a flat UCI script at `isready` / `go ...` boundaries and run interactively."""
    steps = []
    buf = []
    for c in commands:
        if c.strip() == "quit":
            continue
        buf.append(c)
        if c.strip() == "isready":
            steps.append((buf, "readyok"))
            buf = []
        elif c.strip().startswith("go "):
            steps.append((buf, "bestmove "))
            buf = []
    if buf:
        steps.append((buf, ""))
    return _run_uci_session([str(CPP_EXE)], steps, timeout=timeout)


def _verify_pv_sequence_legal(fen: str, pv_uci: list[str]):
    board = chess.Board(fen)
    for m_uci in pv_uci:
        mv = chess.Move.from_uci(m_uci)
        if mv not in board.legal_moves:
            raise AssertionError(f"Illegal PV move {m_uci} in PV {pv_uci} from FEN {fen}")
        board.push(mv)


class TestCppMultiPV(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not CPP_EXE.is_file():
            raise unittest.SkipTest(f"C++ binary not found at {CPP_EXE}")

    def test_uci_advertises_multipv_and_hce_multipv3(self):
        out = _run_cpp_uci([
            "uci",
            "setoption name OwnBook value true",
            "setoption name MultiPV value 3",
            "isready",
            f"position fen {KIWIPETE_FEN}",
            "go depth 5",
            "quit",
        ])
        self.assertIn("option name MultiPV type spin default 1 min 1 max 256", out)
        self.assertIn("info string MultiPV set to 3", out)
        self.assertNotIn("Playing from book", out)

        infos, bestmove = _parse_uci_info_lines(out)
        d5 = [x for x in infos if x["depth"] == 5]
        self.assertEqual([x["multipv"] for x in d5], [1, 2, 3])
        root_moves = [x["pv"][0] for x in d5]
        self.assertEqual(len(set(root_moves)), 3, f"Expected 3 distinct root moves, got {root_moves}")
        self.assertEqual(bestmove, root_moves[0])
        self.assertGreaterEqual(d5[0]["sort_score"], d5[1]["sort_score"])
        self.assertGreaterEqual(d5[1]["sort_score"], d5[2]["sort_score"])
        for entry in d5:
            _verify_pv_sequence_legal(KIWIPETE_FEN, entry["pv"])

    def test_multipv_skips_book_on_startpos_and_restores_single_pv(self):
        out = _run_cpp_uci([
            "setoption name OwnBook value true",
            "setoption name MultiPV value 3",
            "isready",
            "position startpos",
            "go depth 5",
            "setoption name MultiPV value 1",
            "setoption name OwnBook value false",
            "isready",
            "position startpos",
            "go depth 5",
            "quit",
        ])
        self.assertNotIn("Playing from book", out)
        chunks = out.split("bestmove ")
        self.assertEqual(len(chunks), 3)
        first_infos, _ = _parse_uci_info_lines(chunks[0])
        d5_multi = [x for x in first_infos if x["depth"] == 5]
        self.assertEqual([x["multipv"] for x in d5_multi], [1, 2, 3])

        second_infos, _ = _parse_uci_info_lines(chunks[1])
        d5_single = [x for x in second_infos if x["depth"] == 5]
        self.assertEqual(len(d5_single), 1)
        self.assertIsNone(d5_single[0]["multipv"], "MultiPV=1 must keep legacy info line without multipv token")

    def test_multipv_clamps_to_legal_move_count(self):
        self.assertEqual(len(list(chess.Board(ONE_LEGAL_MOVE_FEN).legal_moves)), 1)
        out = _run_cpp_uci([
            "setoption name MultiPV value 5",
            "isready",
            f"position fen {ONE_LEGAL_MOVE_FEN}",
            "go depth 4",
            "quit",
        ])
        infos, bestmove = _parse_uci_info_lines(out)
        d4 = [x for x in infos if x["depth"] == 4]
        self.assertEqual(len(d4), 1)
        self.assertEqual(d4[0]["multipv"], 1)
        self.assertEqual(d4[0]["pv"][0], "h8h7")
        self.assertEqual(bestmove, "h8h7")

    def test_multipv_mate_in_one_ranked_first(self):
        out = _run_cpp_uci([
            "setoption name MultiPV value 3",
            "isready",
            f"position fen {MATE_IN_ONE_FEN}",
            "go depth 4",
            "quit",
        ])
        infos, bestmove = _parse_uci_info_lines(out)
        d4 = [x for x in infos if x["depth"] == 4]
        self.assertEqual([x["multipv"] for x in d4], [1, 2, 3])
        self.assertEqual(d4[0]["pv"][0], "d1d8")
        self.assertEqual(d4[0]["score_type"], "mate")
        self.assertEqual(d4[0]["score_val"], 1)
        self.assertEqual(bestmove, "d1d8")
        self.assertEqual(len({x["pv"][0] for x in d4}), 3)

    def test_multipv_nodes_limit_and_lazy_smp_and_nnue(self):
        out = _run_cpp_uci([
            "setoption name Threads value 2",
            "setoption name MultiPV value 3",
            "isready",
            f"position fen {STARTPOS_FEN}",
            "go nodes 12000",
            "setoption name EvalFile value fallback",
            "isready",
            f"position fen {KIWIPETE_FEN}",
            "go depth 5",
            "quit",
        ])
        parts = out.split("bestmove ")
        self.assertEqual(len(parts), 3)
        # First search: 2T + nodes limit + HCE
        infos1, _ = _parse_uci_info_lines(parts[0])
        self.assertTrue(any(x["multipv"] == 1 for x in infos1))
        bm1 = parts[1].splitlines()[0].strip()
        self.assertIn(chess.Move.from_uci(bm1), chess.Board(STARTPOS_FEN).legal_moves)

        # Second search: 2T + depth 5 + NNUE fallback
        infos2, _ = _parse_uci_info_lines(parts[1])
        d5_nn = [x for x in infos2 if x["depth"] == 5]
        self.assertEqual([x["multipv"] for x in d5_nn], [1, 2, 3])
        self.assertEqual(len({x["pv"][0] for x in d5_nn}), 3)
        self.assertGreaterEqual(d5_nn[0]["sort_score"], d5_nn[1]["sort_score"])
        self.assertGreaterEqual(d5_nn[1]["sort_score"], d5_nn[2]["sort_score"])
        for entry in d5_nn:
            _verify_pv_sequence_legal(KIWIPETE_FEN, entry["pv"])


class TestNumbaMultiPVAndParity(unittest.TestCase):
    def test_classical_multipv_and_cpp_parity(self):
        from chess_engine.classical.engine_types import ROOT_EXCL_COUNT_IDX, create_default_search_context, reset_search_context
        from chess_engine.classical.fen_parser import parse_fen
        from chess_engine.classical.move import move_to_uci
        from chess_engine.classical.search import iterative_deepening_search

        ctx = create_default_search_context(tt_mb=16)

        # 1. Startpos depth 5 MultiPV=3: verify structure, legality, sorting, and exact parity with C++!
        pb, ob, gs = parse_fen(STARTPOS_FEN)
        mpv_lines = []
        buf = io.StringIO()
        with redirect_stdout(buf):
            bm, sc, sn, qn, th, depth = iterative_deepening_search(
                pb, ob, gs, 5, {"optimum_time": 0, "maximum_time": 0}, ctx,
                game_history_list=[gs[4]], tt_generation=1, verbose=True, multi_pv=3, multi_pv_out=mpv_lines,
            )
        self.assertEqual(int(ctx.eval_scratch[ROOT_EXCL_COUNT_IDX]), 0)
        self.assertEqual(depth, 5)
        self.assertEqual(len(mpv_lines), 3)
        self.assertEqual(int(bm), int(mpv_lines[0]["move"]))
        self.assertEqual(int(sc), int(mpv_lines[0]["score"]))
        py_moves = [move_to_uci(ln["move"]) for ln in mpv_lines]
        py_scores = [ln["score"] for ln in mpv_lines]
        self.assertEqual(len(set(py_moves)), 3)
        self.assertGreaterEqual(py_scores[0], py_scores[1])
        self.assertGreaterEqual(py_scores[1], py_scores[2])

        infos, _ = _parse_uci_info_lines(buf.getvalue())
        d5 = [x for x in infos if x["depth"] == 5]
        self.assertEqual([x["multipv"] for x in d5], [1, 2, 3])
        for entry in d5:
            _verify_pv_sequence_legal(STARTPOS_FEN, entry["pv"])

        if CPP_EXE.is_file():
            cpp_out = _run_cpp_uci([
                "setoption name Hash value 16",
                "setoption name OwnBook value false",
                "setoption name MultiPV value 3",
                "ucinewgame",
                "isready",
                "position startpos",
                "go depth 5",
                "quit",
            ])
            cpp_infos, cpp_bm = _parse_uci_info_lines(cpp_out)
            cpp_d5 = [x for x in cpp_infos if x["depth"] == 5]
            cpp_moves = [x["pv"][0] for x in cpp_d5]
            cpp_scores = [x["score_val"] for x in cpp_d5]
            self.assertEqual(py_moves, cpp_moves, f"Py vs C++ MultiPV moves differ: {py_moves} vs {cpp_moves}")
            self.assertEqual(py_scores, cpp_scores, f"Py vs C++ MultiPV scores differ: {py_scores} vs {cpp_scores}")
            self.assertEqual(move_to_uci(bm), cpp_bm)

        # 2. Mate-in-1 + 1-legal-move clamping + clean reset to MultiPV=1
        reset_search_context(ctx)
        pb_m, ob_m, gs_m = parse_fen(MATE_IN_ONE_FEN)
        mpv_mate = []
        bm_m, _, _, _, _, _ = iterative_deepening_search(
            pb_m, ob_m, gs_m, 4, {"optimum_time": 0, "maximum_time": 0}, ctx,
            game_history_list=[gs_m[4]], tt_generation=1, verbose=False, multi_pv=3, multi_pv_out=mpv_mate,
        )
        self.assertEqual(move_to_uci(bm_m), "d1d8")
        self.assertEqual(len(mpv_mate), 3)

        pb_1, ob_1, gs_1 = parse_fen(ONE_LEGAL_MOVE_FEN)
        mpv_one = []
        bm_1, _, _, _, _, _ = iterative_deepening_search(
            pb_1, ob_1, gs_1, 3, {"optimum_time": 0, "maximum_time": 0}, ctx,
            game_history_list=[gs_1[4]], tt_generation=1, verbose=False, multi_pv=5, multi_pv_out=mpv_one,
        )
        self.assertEqual(len(mpv_one), 1)
        self.assertEqual(move_to_uci(bm_1), "h8h7")
        self.assertEqual(int(ctx.eval_scratch[ROOT_EXCL_COUNT_IDX]), 0)

    def test_nnue_multipv_and_cpp_parity(self):
        from chess_engine.classical.engine_types import ROOT_EXCL_COUNT_IDX, create_default_search_context
        from chess_engine.classical.fen_parser import parse_fen
        from chess_engine.classical.move import move_to_uci
        from chess_engine.classical.search import iterative_deepening_search
        from chess_engine.nnue.nnue_net import create_fallback_network

        net = create_fallback_network()
        ctx = create_default_search_context(tt_mb=16, net=net)
        pb, ob, gs = parse_fen(STARTPOS_FEN)
        mpv_lines = []
        buf = io.StringIO()
        with redirect_stdout(buf):
            bm, sc, sn, qn, th, depth = iterative_deepening_search(
                pb, ob, gs, 5, {"optimum_time": 0, "maximum_time": 0}, ctx,
                game_history_list=[gs[4]], tt_generation=1, verbose=True, multi_pv=3, multi_pv_out=mpv_lines,
            )
        self.assertEqual(int(ctx.eval_scratch[ROOT_EXCL_COUNT_IDX]), 0)
        self.assertEqual(depth, 5)
        self.assertEqual(len(mpv_lines), 3)
        self.assertEqual(int(bm), int(mpv_lines[0]["move"]))
        py_moves = [move_to_uci(ln["move"]) for ln in mpv_lines]
        py_scores = [ln["score"] for ln in mpv_lines]
        self.assertEqual(len(set(py_moves)), 3)
        self.assertGreaterEqual(py_scores[0], py_scores[1])
        self.assertGreaterEqual(py_scores[1], py_scores[2])

        infos, _ = _parse_uci_info_lines(buf.getvalue())
        d5 = [x for x in infos if x["depth"] == 5]
        self.assertEqual([x["multipv"] for x in d5], [1, 2, 3])
        for entry in d5:
            _verify_pv_sequence_legal(STARTPOS_FEN, entry["pv"])

        if CPP_EXE.is_file():
            cpp_out = _run_cpp_uci([
                "setoption name Hash value 16",
                "setoption name OwnBook value false",
                "setoption name EvalFile value fallback",
                "setoption name MultiPV value 3",
                "ucinewgame",
                "isready",
                "position startpos",
                "go depth 5",
                "quit",
            ])
            cpp_infos, cpp_bm = _parse_uci_info_lines(cpp_out)
            cpp_d5 = [x for x in cpp_infos if x["depth"] == 5]
            cpp_moves = [x["pv"][0] for x in cpp_d5]
            cpp_scores = [x["score_val"] for x in cpp_d5]
            self.assertEqual(py_moves, cpp_moves, f"Py vs C++ NNUE MultiPV moves differ: {py_moves} vs {cpp_moves}")
            self.assertEqual(py_scores, cpp_scores, f"Py vs C++ NNUE MultiPV scores differ: {py_scores} vs {cpp_scores}")
            self.assertEqual(move_to_uci(bm), cpp_bm)

    def test_python_uci_entrypoints_multipv_and_zero_unresolved(self):
        # Verify 0 `.numba.unresolved$` symbols inside disk-cached `.nbc` artifacts
        for pkg_dir in (ROOT / "chess_engine" / "classical" / "__pycache__", ROOT / "chess_engine" / "nnue" / "__pycache__"):
            if pkg_dir.is_dir():
                for nbc in pkg_dir.glob("*.nbc"):
                    self.assertNotIn(b".numba.unresolved$", nbc.read_bytes(), f"Unresolved symbol in {nbc.name}")

        # Verify unified main.py UCI MultiPV in both HCE and NNUE (EvalFile=fallback) modes
        for mode_label, extra_opts in (
            ("main.py (HCE)", []),
            ("main.py (NNUE fallback)", ["setoption name EvalFile value fallback"]),
        ):
            out = _run_uci_session(
                [sys.executable, "-u", str(ROOT / "main.py")],
                [
                    (["uci", "setoption name Hash value 16", "setoption name OwnBook value true", "setoption name MultiPV value 3", *extra_opts, "isready"], "readyok"),
                    (["position startpos", "go depth 4"], "bestmove "),
                ],
                timeout=120.0,
            )
            self.assertIn("option name MultiPV type spin default 1 min 1 max 256", out)
            self.assertIn("option name UseNNUE type check default false", out)
            self.assertIn("option name EvalFile type string default <empty>", out)
            self.assertIn("info string MultiPV set to 3", out)
            self.assertNotIn("Playing from book", out)
            infos, bm = _parse_uci_info_lines(out)
            d4 = [x for x in infos if x["depth"] == 4]
            self.assertEqual([x["multipv"] for x in d4], [1, 2, 3], f"{mode_label} missing multipv 1..3 at d4")
            self.assertEqual(len({x["pv"][0] for x in d4}), 3)
            self.assertEqual(bm, d4[0]["pv"][0])


class TestAssistantMultiPV(unittest.TestCase):
    def test_engine_process_parses_multipv_and_bounds_and_sends_option(self):
        import assistant

        q = queue.Queue()
        ep = assistant.EngineProcess(q)
        ep._inflight_search_ids.append(7)
        ep._parse_uci_output("info depth 10 multipv 1 score cp 42 nodes 5000 nps 100000 time 50 pv e2e4 e7e5")
        ep._parse_uci_output("info depth 10 multipv 2 score cp 18 lowerbound nodes 5000 nps 100000 time 50 pv d2d4 d7d5")
        ep._parse_uci_output("info depth 10 score cp -5 pv g1f3")

        m1 = q.get_nowait()
        m2 = q.get_nowait()
        m3 = q.get_nowait()
        self.assertEqual(m1["multipv"], 1)
        self.assertEqual(m1["score_val"], "42")
        self.assertEqual(m1["pv"], "e2e4 e7e5")
        self.assertEqual(m2["multipv"], 2)
        self.assertEqual(m2["score_bound"], "lowerbound")
        self.assertEqual(m2["pv"], "d2d4 d7d5")
        self.assertNotIn("multipv", m3)

        # Verify start_search sends MultiPV option
        written = io.StringIO()
        ep.running = True
        ep.process = MagicMock()
        ep.process.stdin = written
        ep.start_search("position startpos", "go depth 8", search_id=8, own_book=False, multi_pv=4)
        cmd_text = written.getvalue()
        self.assertIn("setoption name OwnBook value false\n", cmd_text)
        self.assertIn("setoption name MultiPV value 4\n", cmd_text)
        self.assertIn("position startpos\ngo depth 8\n", cmd_text)

    def test_app_process_queue_tracks_multipv_without_overwriting_pv1(self):
        import assistant

        app = object.__new__(assistant.ChessVisionApp)
        app.board = chess.Board()
        app.message_queue = queue.Queue()
        app.warming_up = False
        app.analyzing = True
        app.current_search_id = 3
        app._ui_state = {"multipv": "3"}
        app._multipv_lines = {}
        app.multipv_arrows = []
        app._multipv_visible = False
        app.lbl_score = MagicMock()
        app.lbl_pv = MagicMock()
        app.draw_board = MagicMock()
        app.log_search_info = MagicMock()
        app.after = lambda delay, fn=None, *a: None

        app.message_queue.put({
            "type": "info", "search_id": 3, "multipv": 1, "depth": "8",
            "score_type": "cp", "score_val": "35", "pv": "e2e4 e7e5 g1f3",
        })
        app.message_queue.put({
            "type": "info", "search_id": 3, "multipv": 2, "depth": "8",
            "score_type": "cp", "score_val": "20", "pv": "d2d4 d7d5",
        })
        app.message_queue.put({
            "type": "info", "search_id": 3, "multipv": 3, "depth": "8",
            "score_type": "cp", "score_val": "12", "pv": "g1f3 d7d5",
        })
        app._process_queue()

        # Primary score/PV labels must reflect multipv 1 only, not overwritten by #2 or #3
        app.lbl_score.config.assert_called_once_with(text="評分 (Score): 35 cp")
        app.lbl_pv.config.assert_called_once_with(text="變例 (PV): e2e4 e7e5 g1f3")
        self.assertEqual(sorted(app._multipv_lines.keys()), [1, 2, 3])
        self.assertEqual(app._multipv_lines[1]["score_short"], "+0.35")
        self.assertEqual(app._multipv_lines[2]["score_short"], "+0.20")
        self.assertEqual(app._multipv_lines[3]["score_short"], "+0.12")
        self.assertEqual([(r, m.uci()) for r, m in app.multipv_arrows], [(1, "e2e4"), (2, "d2d4"), (3, "g1f3")])


if __name__ == "__main__":
    unittest.main()
