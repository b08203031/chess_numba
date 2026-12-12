import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from tuner import sync_constants_snapshot
from tuner.sync_constants_snapshot import (
    affected_classical_modules,
    clear_classical_numba_cache,
    diff_constant_names,
)


class TestSyncConstantsSnapshot(unittest.TestCase):
    def test_clear_only_rebuildable_numba_cache_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            cache_dir = Path(tmp)
            for name in ("eval.x.nbi", "eval.x.1.nbc", "constants.cpython.pyc", "keep.txt"):
                (cache_dir / name).write_bytes(b"cache")

            self.assertEqual(clear_classical_numba_cache(cache_dir), 2)
            self.assertFalse((cache_dir / "eval.x.nbi").exists())
            self.assertFalse((cache_dir / "eval.x.1.nbc").exists())
            self.assertTrue((cache_dir / "constants.cpython.pyc").exists())
            self.assertTrue((cache_dir / "keep.txt").exists())

    def test_selective_clear_keeps_unrelated_modules(self):
        with tempfile.TemporaryDirectory() as tmp:
            cache_dir = Path(tmp)
            for name in (
                "evaluation.evaluate-1.py310.nbi",
                "evaluation.evaluate-1.py310.1.nbc",
                "search._search-10.py310.nbi",
                "move_generator.get_rook_attacks-5.py310.1.nbc",
                "engine_types._ctx-2.py310.nbi",
            ):
                (cache_dir / name).write_bytes(b"cache")

            removed = clear_classical_numba_cache(cache_dir, modules={"evaluation", "search"})
            self.assertEqual(removed, 3)
            self.assertFalse((cache_dir / "evaluation.evaluate-1.py310.nbi").exists())
            self.assertFalse((cache_dir / "evaluation.evaluate-1.py310.1.nbc").exists())
            self.assertFalse((cache_dir / "search._search-10.py310.nbi").exists())
            self.assertTrue((cache_dir / "move_generator.get_rook_attacks-5.py310.1.nbc").exists())
            self.assertTrue((cache_dir / "engine_types._ctx-2.py310.nbi").exists())
            self.assertEqual(clear_classical_numba_cache(cache_dir, modules=set()), 0)

    def test_diff_constant_names_ignores_comments_and_detects_arrays(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            old_f = d / "old.py"
            new_f = d / "new.py"
            old_f.write_text(
                "import numpy as np\nA = 1\nARR = np.array([1, 2], dtype=np.int32)\n",
                encoding="utf-8",
            )
            new_f.write_text(
                "# comment\nimport numpy as np\nA = 1\nARR = np.array([1, 3], dtype=np.int32)\n",
                encoding="utf-8",
            )
            self.assertEqual(diff_constant_names(old_f, new_f), {"ARR"})
            new_f.write_text(
                "# comment only\nimport numpy as np\nA = 1\nARR = np.array([1, 2], dtype=np.int32)\n",
                encoding="utf-8",
            )
            self.assertEqual(diff_constant_names(old_f, new_f), set())

    def test_affected_classical_modules_tracks_direct_and_transitive_jit_deps(self):
        self.assertEqual(affected_classical_modules([]), set())
        # Search scalar read directly in @njit search.py after ctx.tune pruning
        self.assertEqual(affected_classical_modules(["LMR_BASE_OFFSET"]), {"search"})
        # Runtime eval_weights scalar read via pure-Python default_eval_weights() after M1-B
        self.assertEqual(affected_classical_modules(["EG_SAFETY_SCALE"]), set())
        # Direct @njit eval scalar propagates to evaluation and its @njit caller search
        self.assertEqual(affected_classical_modules(["EVAL_RULE50_DAMPING_DIV"]), {"evaluation", "search"})
        # MG_MATERIAL_VALUES affects see (via SEE_PIECE_VALUES), endgame, search_heuristics, evaluation, search
        mat_mods = affected_classical_modules(["MG_MATERIAL_VALUES"])
        self.assertTrue(
            {"see", "endgame", "search_heuristics", "evaluation", "search"}.issubset(mat_mods)
        )
        self.assertTrue(
            {"engine_types", "move_generator", "bitboard_utils", "board_operations", "zobrist"}.isdisjoint(mat_mods)
        )

    def test_main_ignores_jupyter_sys_argv_when_called_programmatically(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            src = d / "constants.py"
            dst = d / "constants_snapshot.py"
            shim = d / "constants_to_be_tuned.py"
            src.write_text("import numpy as np\nA = 1\n", encoding="utf-8")
            with (
                patch.object(sync_constants_snapshot, "ROOT", d),
                patch.object(sync_constants_snapshot, "SRC", src),
                patch.object(sync_constants_snapshot, "DST", dst),
                patch.object(sync_constants_snapshot, "SHIM", shim),
                patch.object(sync_constants_snapshot, "clear_classical_numba_cache", return_value=0) as mock_clear,
                patch.object(sys, "argv", ["colab_kernel_launcher.py", "-f", "/tmp/kernel.json"]),
            ):
                sync_constants_snapshot.main()
            self.assertTrue(dst.is_file())
            self.assertTrue(shim.is_file())
            mock_clear.assert_called_once()


if __name__ == "__main__":
    unittest.main()
