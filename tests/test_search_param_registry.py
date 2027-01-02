import unittest
import random
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

from chess_engine.classical import constants as C
from tune_search import param_config
from tune_search.search_param_registry import (
    DEFAULT_PROFILE,
    SEARCH_PARAM_BY_NAME,
    SEARCH_PARAM_SPECS,
    get_default_params,
    get_spec,
    profile_names,
    quantize_integer_value,
    quantize_value,
    stochastic_quantize_integer_value,
    validate_registry,
)
from tune_search.runtime_apply import apply_runtime_params, read_runtime_params

import numpy as np
from tune_search.search_tuner import SPSAOptimizer, _append_jsonl, _load_state, _save_state


class TestSearchParamRegistry(unittest.TestCase):
    def test_registry_is_larger_than_runtime_slots(self):
        self.assertGreater(len(SEARCH_PARAM_SPECS), int(C.TUNE_SIZE))
        self.assertEqual(len(profile_names("runtime")), int(C.TUNE_SIZE))

    def test_registry_invariants_and_sources(self):
        self.assertEqual(validate_registry(), ())
        self.assertEqual(len(SEARCH_PARAM_BY_NAME), len(SEARCH_PARAM_SPECS))
        for spec in SEARCH_PARAM_SPECS:
            self.assertEqual(spec.default, int(getattr(C, spec.source_name)))
            self.assertGreater(spec.step, 0)
            self.assertLessEqual(spec.minimum, spec.default)
            self.assertLessEqual(spec.default, spec.maximum)
            if spec.is_runtime:
                self.assertIsNotNone(spec.runtime_index)
                self.assertGreaterEqual(spec.runtime_index, 0)
                self.assertLess(spec.runtime_index, int(C.TUNE_SIZE))

    def test_old_missing_names_are_not_silently_tunable(self):
        for stale in ("FP_MARGIN_D1", "FP_MARGIN_D2", "RFP_MARGIN_D1", "SINGULAR_EXTENSION_MARGIN", "PROBCUT_R", "SCORE_GOOD_CAPTURE_BONUS", "RAZOR_DISSONANCE_MAX"):
            self.assertNotIn(stale, SEARCH_PARAM_BY_NAME)
            self.assertNotIn(stale, param_config.SEARCH_PARAMS)

    def test_legacy_facade_matches_registry(self):
        self.assertEqual(set(param_config.SEARCH_PARAMS), set(SEARCH_PARAM_BY_NAME))
        for spec in SEARCH_PARAM_SPECS:
            self.assertEqual(param_config.SEARCH_PARAMS[spec.name], spec.legacy_tuple())

    def test_profiles_are_staged_and_nonempty(self):
        self.assertEqual(DEFAULT_PROFILE, "runtime")
        for profile in ("runtime", "fishtest_core", "fishtest_slim14", "fishtest_slim_lmr", "fishtest_slim_pruning", "see", "pruning", "nmp", "lmr", "lmr_runtime", "lmr_compile", "qsearch", "history", "ordering", "safeguards", "aspiration", "extensions", "all"):
            names = profile_names(profile)
            self.assertTrue(names, profile)
            self.assertEqual(len(names), len(set(names)))
        slim14 = profile_names("fishtest_slim14")
        slim_lmr = profile_names("fishtest_slim_lmr")
        slim_pruning = profile_names("fishtest_slim_pruning")
        self.assertEqual(len(slim14), 14)
        self.assertEqual(len(slim_lmr), 8)
        self.assertEqual(len(slim_pruning), 6)
        self.assertEqual(set(slim_lmr) | set(slim_pruning), set(slim14))
        self.assertEqual(set(slim_lmr) & set(slim_pruning), set())
        self.assertTrue(set(slim14).issubset(set(profile_names("fishtest_core"))))
        self.assertTrue(all(get_spec(name).is_runtime and get_spec(name).kind == "continuous" for name in slim14))
        self.assertEqual(len(profile_names("all")), len(SEARCH_PARAM_SPECS))
        self.assertTrue(all(get_spec(name).is_runtime for name in profile_names("lmr_runtime")))
        self.assertTrue(all(not get_spec(name).is_runtime for name in profile_names("lmr_compile")))
        self.assertEqual(
            set(profile_names("lmr_runtime")) | set(profile_names("lmr_compile")),
            set(profile_names("lmr")),
        )

    def test_quantization_respects_step_and_bounds(self):
        for spec in SEARCH_PARAM_SPECS:
            low = quantize_value(spec.name, spec.minimum - 100000)
            high = quantize_value(spec.name, spec.maximum + 100000)
            self.assertEqual(low, spec.minimum)
            self.assertEqual(high, spec.maximum)
            value = quantize_value(spec.name, spec.default + spec.step / 2.0)
            self.assertGreaterEqual(value, spec.minimum)
            self.assertLessEqual(value, spec.maximum)
            self.assertEqual((value - spec.default) % spec.step, 0)
            self.assertEqual(quantize_value(spec.name, spec.default), spec.default)

    def test_integer_quantization_uses_one_unit_grid(self):
        self.assertEqual(quantize_integer_value("LMR_BASE_OFFSET", 459.4), 459)
        self.assertEqual(quantize_integer_value("LMR_CUTNODE_BONUS", 2047.6), 2048)
        self.assertEqual(quantize_integer_value("LMR_BASE_OFFSET", -1000), 250)
        self.assertEqual(quantize_integer_value("LMR_CUTNODE_BONUS", 99999), 3000)

    def test_stochastic_quantization_is_unbiased_and_bounded(self):
        self.assertEqual(stochastic_quantize_integer_value("RFP_NO_TT_PENALTY", -999.0), -40)
        self.assertEqual(stochastic_quantize_integer_value("RFP_NO_TT_PENALTY", 999.0), 0)
        self.assertEqual(stochastic_quantize_integer_value("FP_BASE", 165.0), 165)

        rng = random.Random(20261226)
        pos_samples = [
            stochastic_quantize_integer_value("FP_BASE", 165.3, rng=rng)
            for _ in range(4000)
        ]
        self.assertEqual(set(pos_samples), {165, 166})
        self.assertAlmostEqual(sum(pos_samples) / len(pos_samples), 165.3, delta=0.03)

        neg_samples = [
            stochastic_quantize_integer_value("RFP_NO_TT_PENALTY", -20.3, rng=rng)
            for _ in range(4000)
        ]
        self.assertEqual(set(neg_samples), {-21, -20})
        self.assertAlmostEqual(sum(neg_samples) / len(neg_samples), -20.3, delta=0.03)

    def test_slim14_post_e155_tightened_c_end_and_bounds(self):
        expected = {
            "RFP_NO_TT_PENALTY": (-40, 0, 2),
            "FP_MULTIPLIER": (60, 140, 4),
            "FP_BASE": (100, 240, 6),
            "LMR_HISTORY_SCALE": (100, 320, 7),
            "LMR_TTPV_PV_BONUS": (256, 1280, 32),
            "STEP15_TTPV_REDUCTION": (384, 1536, 36),
        }
        for name, (lo, hi, step) in expected.items():
            spec = get_spec(name)
            self.assertEqual((spec.minimum, spec.maximum, spec.step), (lo, hi, step), name)

    def test_spsa_stochastic_rounding_probes_preserve_expected_perturbation(self):
        names = ("RFP_NO_TT_PENALTY", "FP_MULTIPLIER")
        initial = {name: get_spec(name).default for name in names}
        opt = SPSAOptimizer(
            names,
            initial,
            total_batches=25000,
            match_games=2,
            scale_mode="integer",
            r_scale=0.25,
            rounding_mode="stochastic",
        )
        old_state = random.getstate()
        try:
            random.seed(99)
            # Sample at k=5000 where c_k is strictly fractional for both axes.
            ck_rfp = opt._c_k("RFP_NO_TT_PENALTY", 5000)
            signed_diffs = []
            for _ in range(2000):
                probe = opt.sample_pair_probe(k_pair=5000)
                diff = (probe["theta_plus"]["RFP_NO_TT_PENALTY"] - probe["theta_minus"]["RFP_NO_TT_PENALTY"]) * probe["delta"]["RFP_NO_TT_PENALTY"]
                signed_diffs.append(diff)
            self.assertAlmostEqual(sum(signed_diffs) / len(signed_diffs), 2.0 * ck_rfp, delta=0.08)
        finally:
            random.setstate(old_state)

    def test_runtime_mode_defaults_are_explicit_constants(self):
        self.assertEqual(get_spec("NMP_BASE").default, 226)
        self.assertEqual(get_spec("NMP_DEPTH_COEF").default, 12)
        self.assertEqual(get_spec("NMP_IMP_COEF").default, 45)
        self.assertEqual(get_spec("NMP_EVAL_MARGIN_DIV").default, 155)
        self.assertEqual(get_spec("PROBCUT_STYLE_MODE").default, 0)

    def test_runtime_bridge_mutates_only_runtime_slots(self):
        class FakeContext:
            def __init__(self):
                self.tune = np.zeros(int(C.TUNE_SIZE), dtype=np.int32)

        ctx = FakeContext()
        apply_runtime_params(ctx, {"LMR_BASE_OFFSET": 999999, "NMP_BASE": 999})
        self.assertEqual(int(ctx.tune[get_spec("LMR_BASE_OFFSET").runtime_index]), 700)
        self.assertEqual(int(ctx.tune[get_spec("NMP_BASE").runtime_index]), 350)
        values = read_runtime_params(ctx, ("LMR_BASE_OFFSET", "NMP_BASE"))
        self.assertEqual(values, {"LMR_BASE_OFFSET": 700, "NMP_BASE": 350})
        apply_runtime_params(ctx, {"LMR_BASE_OFFSET": 459}, scale_mode="integer")
        self.assertEqual(
            int(ctx.tune[get_spec("LMR_BASE_OFFSET").runtime_index]), 459
        )
        with self.assertRaises(ValueError):
            apply_runtime_params(ctx, {"ASPIRATION_WINDOW_BASE": 30})

    def test_spsa_uses_registry_scales_and_integer_axes(self):
        names = ("LMR_BASE_OFFSET", "NMP_BASE")
        initial = {name: get_spec(name).default for name in names}
        optimizer = SPSAOptimizer(names, initial)
        captured = {}

        def fake_match(base, plus):
            captured["base"] = dict(base)
            captured["plus"] = dict(plus)
            return 0.75

        import random

        random.seed(7)
        optimizer.step(fake_match)
        for name in names:
            spec = get_spec(name)
            self.assertIsInstance(captured["plus"][name], int)
            self.assertGreaterEqual(captured["plus"][name], spec.minimum)
            self.assertLessEqual(captured["plus"][name], spec.maximum)
            self.assertEqual((captured["plus"][name] - spec.default) % spec.step, 0)
            self.assertIsInstance(optimizer.current_params[name], int)

    def test_spsa_iteration_record_is_jsonl_serializable(self):
        names = ("LMR_BASE_OFFSET", "LMR_HISTORY_SCALE")
        initial = {name: get_spec(name).default for name in names}
        optimizer = SPSAOptimizer(names, initial)
        old_random_state = random.getstate()
        try:
            random.seed(17)
            record = optimizer.step(lambda _base, _plus: 0.5)
        finally:
            random.setstate(old_random_state)
        self.assertEqual(record["iteration"], 1)
        self.assertIn("theta_plus", record)
        self.assertIn("updated_params", record)
        with TemporaryDirectory() as tmp:
            log_path = Path(tmp) / "campaign.jsonl"
            _append_jsonl(log_path, {"event": "iteration", **record})
            line = log_path.read_text(encoding="utf-8").strip()
            loaded = json.loads(line)
            self.assertEqual(loaded["event"], "iteration")
            self.assertEqual(loaded["iteration"], 1)

    def test_spsa_uses_fishtest_pair_schedule_and_boundary_rounding(self):
        names = ("LMR_BASE_OFFSET", "LMR_CUTNODE_BONUS")
        initial = {name: get_spec(name).default for name in names}
        optimizer = SPSAOptimizer(
            names,
            initial,
            match_games=50,
            total_batches=24,
            scale_mode="integer",
        )
        old_random_state = random.getstate()
        try:
            random.seed(7)
            record = optimizer.step(lambda _base, _plus: 0.42)
        finally:
            random.setstate(old_random_state)
        self.assertEqual(record["scale_mode"], "integer")
        self.assertEqual(record["match_pairs"], 25)
        self.assertEqual(record["spsa_iteration"], 25)
        self.assertEqual(record["total_pairs"], 600)
        self.assertEqual(record["A"], 60.0)
        for name in names:
            spec = get_spec(name)
            self.assertIsInstance(record["theta_plus"][name], int)
            self.assertIsInstance(record["theta_minus"][name], int)
            self.assertGreater(record["c_k"][name], float(spec.step))
            self.assertAlmostEqual(record["r_end"][name], spec.canonical_r_end)
            self.assertGreater(record["r_k"][name], 0.0)
            self.assertGreaterEqual(optimizer.current_params[name], spec.minimum)
            self.assertLessEqual(optimizer.current_params[name], spec.maximum)

    def test_spsa_state_round_trip_rejects_mixed_parameter_sets(self):
        names = ("LMR_BASE_OFFSET", "LMR_HISTORY_SCALE")
        initial = {name: get_spec(name).default for name in names}
        optimizer = SPSAOptimizer(names, initial)
        optimizer.iteration = 3
        optimizer.theta["LMR_BASE_OFFSET"] = 512.5
        optimizer.current_params["LMR_BASE_OFFSET"] = 512
        args = SimpleNamespace(games=12, nodes=3000, concurrency=4)

        old_random_state = random.getstate()
        try:
            with TemporaryDirectory() as tmp:
                state_path = Path(tmp) / "state.json"
                _save_state(
                    state_path,
                    optimizer,
                    backend="inprocess",
                    profile="explicit",
                    param_names=names,
                    args=args,
                )
                restored = SPSAOptimizer(names, initial)
                state = _load_state(state_path, restored, names)
                self.assertEqual(state["iteration"], 3)
                self.assertIn("random_state", state)
                self.assertEqual(restored.current_params["LMR_BASE_OFFSET"], 512)
                with self.assertRaises(ValueError):
                    _load_state(state_path, restored, ("LMR_BASE_OFFSET",))
                with self.assertRaises(ValueError):
                    _load_state(
                        state_path,
                        restored,
                        names,
                        expected_backend="uci",
                    )
                with self.assertRaises(ValueError):
                    _load_state(
                        state_path,
                        restored,
                        names,
                        expected_scale_mode="integer",
                    )
                with self.assertRaises(ValueError):
                    _load_state(
                        state_path,
                        restored,
                        names,
                        expected_rounding_mode="deterministic",
                    )
        finally:
            random.setstate(old_random_state)

    def test_nnue_search_tune_defaults_complete_and_independent(self):
        self.assertEqual(len(C.NNUE_SEARCH_TUNE_DEFAULTS), int(C.TUNE_SIZE))
        hce = C.default_search_tune_hce_array()
        nnue = C.default_search_tune_nnue_array()
        self.assertEqual(int(hce[C.TUNE_RFP_MULT]), 147)
        self.assertEqual(int(hce[C.TUNE_NMP_BASE]), 226)
        self.assertEqual(int(nnue[C.TUNE_RFP_MULT]), 150)
        self.assertEqual(int(nnue[C.TUNE_NMP_BASE]), 230)
        self.assertFalse(np.array_equal(hce, nnue))
        self.assertTrue(np.array_equal(C.default_search_tune_array(use_nnue=False), hce))
        self.assertTrue(np.array_equal(C.default_search_tune_array(use_nnue=True), nnue))
        self.assertEqual(
            get_default_params(("RFP_BASE_MULT", "NMP_BASE"), use_nnue=False),
            {"RFP_BASE_MULT": 147, "NMP_BASE": 226},
        )
        self.assertEqual(
            get_default_params(("RFP_BASE_MULT", "NMP_BASE"), use_nnue=True),
            {"RFP_BASE_MULT": 150, "NMP_BASE": 230},
        )

    def test_search_context_auto_switches_hce_and_nnue_search_tune(self):
        from chess_engine.classical.engine_types import (
            bind_network_to_context,
            create_default_search_context,
            is_context_custom_tune,
            reset_context_search_tune,
            set_context_use_nnue,
        )

        # Lightweight dummy network buffer set to avoid heavy NNUE JIT compilation.
        hl = 16
        net = SimpleNamespace(
            hidden_size=hl,
            output_buckets=1,
            input_buckets=1,
            flags=0,
            l0w=np.zeros(hl, dtype=np.int16),
            l0b=np.zeros(hl, dtype=np.int16),
            l1w=np.zeros(hl, dtype=np.int16),
            l1b=np.zeros(1, dtype=np.int32),
            kb_map64=np.zeros(64, dtype=np.int32),
            l0w_wk=np.zeros(hl, dtype=np.int16),
            l0w_bk=np.zeros(hl, dtype=np.int16),
            xor_wk=np.zeros(hl, dtype=np.int16),
            xor_bk=np.zeros(hl, dtype=np.int16),
            kb_hm_map64=np.zeros(64, dtype=np.int32),
            out_bucket_lut=np.zeros(33, dtype=np.int32),
            div_qa_m=0,
            div_qa_s=0,
            div_qab_m=0,
            div_qab_s=0,
            l1w_fits_madd16=False,
            is_standard_quant=False,
            needs_king_refresh=False,
            qa=255,
            qb=64,
            scale=400,
            finny_slots_per_persp=0,
            sha256="dummy",
        )

        ctx = create_default_search_context(tt_mb=1)
        self.assertEqual(int(ctx.tune[C.TUNE_RFP_MULT]), 147)
        self.assertEqual(int(ctx.tune[C.TUNE_NMP_BASE]), 226)
        self.assertFalse(is_context_custom_tune(ctx))

        bind_network_to_context(ctx, net, use_simd=False, enable=True)
        self.assertEqual(int(ctx.tune[C.TUNE_RFP_MULT]), 150)
        self.assertEqual(int(ctx.tune[C.TUNE_NMP_BASE]), 230)

        set_context_use_nnue(ctx, False)
        self.assertEqual(int(ctx.tune[C.TUNE_RFP_MULT]), 147)
        self.assertEqual(int(ctx.tune[C.TUNE_NMP_BASE]), 226)

        apply_runtime_params(ctx, {"RFP_BASE_MULT": 160}, scale_mode="integer")
        self.assertTrue(is_context_custom_tune(ctx))
        set_context_use_nnue(ctx, True)
        self.assertEqual(int(ctx.tune[C.TUNE_RFP_MULT]), 160)

        reset_context_search_tune(ctx)
        self.assertFalse(is_context_custom_tune(ctx))
        self.assertEqual(int(ctx.tune[C.TUNE_RFP_MULT]), 150)
        self.assertEqual(int(ctx.tune[C.TUNE_NMP_BASE]), 230)

    def test_spsa_resume_rejects_hce_nnue_eval_mode_mismatch(self):
        import json

        names = ("RFP_BASE_MULT", "NMP_BASE")
        initial_hce = get_default_params(names=names, use_nnue=False)
        optimizer = SPSAOptimizer(names, initial_hce)
        args = SimpleNamespace(games=2, nodes=0, movetime_ms=250, concurrency=4, async_spsa=True, nnue=None)
        old_random_state = random.getstate()
        try:
            with TemporaryDirectory() as tmp:
                state_path = Path(tmp) / "state_hce.json"
                _save_state(
                    state_path,
                    optimizer,
                    backend="cpp",
                    profile="explicit",
                    param_names=names,
                    args=args,
                )
                restored = SPSAOptimizer(names, initial_hce)
                _load_state(state_path, restored, names, expected_eval_mode="hce")
                with self.assertRaises(ValueError):
                    _load_state(state_path, restored, names, expected_eval_mode="nnue")

                # Legacy checkpoints without eval_mode default to "hce".
                legacy_path = Path(tmp) / "state_legacy.json"
                data = json.loads(state_path.read_text(encoding="utf-8"))
                data.pop("eval_mode", None)
                legacy_path.write_text(json.dumps(data), encoding="utf-8")
                _load_state(legacy_path, restored, names, expected_eval_mode="hce")
                with self.assertRaises(ValueError):
                    _load_state(legacy_path, restored, names, expected_eval_mode="nnue")
        finally:
            random.setstate(old_random_state)

    def test_nnue_margins_profile_and_rfp_floor(self):
        margins = profile_names("fishtest_nnue_margins")
        slim14 = profile_names("fishtest_slim14")
        self.assertEqual(len(margins), 6)
        self.assertEqual(set(margins) & set(slim14), set())
        self.assertTrue(
            all(get_spec(name).is_runtime and get_spec(name).kind == "continuous" for name in margins)
        )
        rfp = get_spec("RFP_BASE_MULT")
        self.assertEqual(rfp.minimum, 70)
        self.assertEqual(rfp.step, 5)

    def test_hce_v12_five_wave_profiles_are_disjoint_runtime_and_safe(self):
        waves = (
            ("fishtest_slim_pruning", 6),
            ("hce_v12_eval_margins", 5),
            ("fishtest_slim_lmr", 8),
            ("history_runtime", 4),
            ("see_runtime", 4),
        )
        # 200k-node-calibrated clean waves drop weak/dead axes while keeping legacy profiles intact.
        self.assertNotIn("NMP_EVAL_MARGIN_DIV", profile_names("hce_v12_eval_margins"))
        self.assertNotIn("HISTORY_BONUS_CAP", profile_names("history_runtime"))
        self.assertNotIn("CHECK_SEE_THRESHOLD", profile_names("see_runtime"))
        self.assertEqual(len(profile_names("fishtest_nnue_margins")), 6)
        self.assertEqual(len(profile_names("see")), 5)
        seen = set()
        for prof, expected_len in waves:
            names = profile_names(prof)
            self.assertEqual(len(names), expected_len, prof)
            self.assertEqual(seen & set(names), set(), f"overlap in {prof}")
            seen.update(names)
            for name in names:
                spec = get_spec(name)
                self.assertTrue(spec.is_runtime, name)
                self.assertEqual(spec.kind, "continuous", name)
                if spec.default != 0:
                    self.assertLessEqual(spec.step / abs(spec.default), 0.105, name)
        self.assertEqual(len(seen), 27)

    def test_analyze_spsa_log_uses_nnue_code_defaults(self):
        from tools.analyze_spsa_log import compute_deep_stats, load_and_clean_log

        names = ["RFP_BASE_MULT", "NMP_BASE"]
        rows = [
            {
                "event": "start",
                "timestamp": 1700000000.0,
                "backend": "tournament_cpp_worker",
                "async_spsa": True,
                "profile": "fishtest_slim_pruning",
                "eval_mode": "nnue",
                "nnue": "chess_engine/nnue/weights/net.nnue",
                "params": names,
                "nodes": 0,
                "movetime_ms": 250,
                "r_scale": 0.35,
                "schedule_total_batches": 2,
                "total_pairs": 2,
                "A": 1.0,
                "alpha": 0.602,
                "gamma": 0.101,
                "start_params": {"RFP_BASE_MULT": 150, "NMP_BASE": 230},
                "current_params": {"RFP_BASE_MULT": 150, "NMP_BASE": 230},
            },
            {
                "event": "iteration",
                "timestamp": 1700000005.0,
                "iteration": 1,
                "spsa_iteration": 1,
                "match_pairs": 1,
                "total_pairs": 2,
                "games": 2,
                "eval_mode": "nnue",
                "params": names,
                "score_plus": 0.75,
                "signal": 0.25,
                "sample_signal": 1.0,
                "delta": {"RFP_BASE_MULT": 1, "NMP_BASE": -1},
                "c_k": {"RFP_BASE_MULT": 5.0, "NMP_BASE": 10.0},
                "a_k": {"RFP_BASE_MULT": 0.1, "NMP_BASE": 0.2},
                "r_k": {"RFP_BASE_MULT": 0.004, "NMP_BASE": 0.002},
                "c_end": {"RFP_BASE_MULT": 5.0, "NMP_BASE": 10.0},
                "r_end": {"RFP_BASE_MULT": 0.0028, "NMP_BASE": 0.0028},
                "raw_updates": {"RFP_BASE_MULT": 0.02, "NMP_BASE": -0.02},
                "theta": {"RFP_BASE_MULT": 150.02, "NMP_BASE": 229.98},
                "updated_params": {"RFP_BASE_MULT": 150, "NMP_BASE": 230},
                "match": {"games": 2, "pairs": 1, "penta": [0, 0, 0, 1, 0], "opening_idx": 0, "worker_id": 0, "elapsed_s": 5.0},
            },
            {
                "event": "iteration",
                "timestamp": 1700000010.0,
                "iteration": 2,
                "spsa_iteration": 2,
                "match_pairs": 1,
                "total_pairs": 2,
                "games": 2,
                "eval_mode": "nnue",
                "params": names,
                "score_plus": 0.50,
                "signal": 0.0,
                "sample_signal": 0.0,
                "delta": {"RFP_BASE_MULT": -1, "NMP_BASE": 1},
                "c_k": {"RFP_BASE_MULT": 5.0, "NMP_BASE": 10.0},
                "a_k": {"RFP_BASE_MULT": 0.1, "NMP_BASE": 0.2},
                "r_k": {"RFP_BASE_MULT": 0.004, "NMP_BASE": 0.002},
                "c_end": {"RFP_BASE_MULT": 5.0, "NMP_BASE": 10.0},
                "r_end": {"RFP_BASE_MULT": 0.0028, "NMP_BASE": 0.0028},
                "raw_updates": {"RFP_BASE_MULT": 0.0, "NMP_BASE": 0.0},
                "theta": {"RFP_BASE_MULT": 150.02, "NMP_BASE": 229.98},
                "updated_params": {"RFP_BASE_MULT": 150, "NMP_BASE": 230},
                "match": {"games": 2, "pairs": 1, "penta": [0, 0, 1, 0, 0], "opening_idx": 1, "worker_id": 1, "elapsed_s": 5.0},
            },
        ]
        with TemporaryDirectory() as tmp:
            log_path = Path(tmp) / "nnue_log.jsonl"
            log_path.write_text(
                "\n".join(json.dumps(r) for r in rows) + "\n",
                encoding="utf-8",
                newline="\n",
            )
            cleaned = load_and_clean_log(log_path)
            info = compute_deep_stats(cleaned)
            self.assertEqual(info["eval_mode"], "nnue")
            by_name = {r["name"]: r for r in info["param_rows"]}
            self.assertEqual(by_name["RFP_BASE_MULT"]["code_default"], 150.0)
            self.assertEqual(by_name["NMP_BASE"]["code_default"], 230.0)


if __name__ == "__main__":
    unittest.main()
