from __future__ import annotations

import contextlib
import io
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from tools import match_core, match_runner


class TestMatchRunnerOpponents(unittest.TestCase):
    def test_opponent_presets_resolve_paths_and_names(self) -> None:
        for key in ("sf19", "stash", "ethereal", "weiss"):
            preset = match_runner.OPPONENT_PRESETS[key]
            path = Path(str(preset["path"]()))
            self.assertTrue(path.name.endswith(".exe") or path.name == "stockfish")
            self.assertTrue(bool(preset["name"]))

        captured: dict[str, object] = {}

        def fake_run_match_stages(engine_path, sf_path, stages, **kwargs):
            captured["engine_path"] = engine_path
            captured["sf_path"] = sf_path
            captured["stages"] = stages
            captured["kwargs"] = kwargs
            return []

        with mock.patch.object(match_runner, "run_match_stages", side_effect=fake_run_match_stages):
            rc = match_runner.main([
                "--opponent", "stash",
                "--games", "4",
                "--engine-nodes", "10000",
                "--opponent-nodes", "20000",
                "--opponent-hash-mb", "64",
                "--opponent-threads", "2",
            ])

        self.assertEqual(rc, 0)
        self.assertEqual(
            Path(str(captured["sf_path"])),
            Path(str(match_runner.OPPONENT_PRESETS["stash"]["path"]())),
        )
        self.assertEqual(captured["kwargs"]["sf_name"], "Stash-37.0")
        self.assertEqual(captured["kwargs"]["pgn_base"], "stash_match_results.pgn")
        self.assertEqual(captured["kwargs"]["sf_hash_mb"], 64)
        self.assertEqual(captured["kwargs"]["sf_threads"], 2)
        self.assertEqual(captured["stages"][0]["sf_limit"], match_core.SearchLimit(nodes=20000))

    def test_nodes_guard_rejects_ethereal_and_weiss_nodes_limits(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            for fname in ("Ethereal12.75-x64-pext-avx2.exe", "weiss-pext.exe"):
                dummy_exe = Path(tmp) / fname
                dummy_exe.write_text("", encoding="utf-8")
                err = io.StringIO()
                with contextlib.redirect_stderr(err):
                    rc = match_runner.main([
                        "--sf", str(dummy_exe),
                        "--sf-name", fname,
                        "--games", "2",
                        "--engine-nodes", "10000",
                        "--sf-nodes", "10000",
                    ])
                self.assertEqual(rc, 2)
                self.assertIn("does not support UCI 'go nodes'", err.getvalue())

    def test_ethereal_and_weiss_accept_time_limits(self) -> None:
        captured: dict[str, object] = {}

        def fake_run_match_stages(engine_path, sf_path, stages, **kwargs):
            captured["sf_path"] = sf_path
            captured["stages"] = stages
            captured["kwargs"] = kwargs
            return []

        for key, expected_name in (("ethereal", "Ethereal-12.75"), ("weiss", "Weiss-2.0")):
            with mock.patch.object(match_runner, "run_match_stages", side_effect=fake_run_match_stages):
                rc = match_runner.main([
                    "--opponent", key,
                    "--games", "4",
                    "--engine-time", "200",
                    "--opponent-time", "200",
                ])
            self.assertEqual(rc, 0)
            self.assertEqual(captured["kwargs"]["sf_name"], expected_name)
            self.assertEqual(captured["stages"][0]["sf_limit"], match_core.SearchLimit(time_ms=200))


if __name__ == "__main__":
    unittest.main()
