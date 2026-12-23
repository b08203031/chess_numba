import json
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import mock

import chess
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from chess_engine.classical import constants as C
from chess_engine.classical.engine_types import create_default_search_context
from chess_engine.classical.evaluation import (
    _evaluate_king_pawn_endgame,
    _evaluate_position_jit,
    _pack_swar_i32,
    _unpack_swar,
    evaluate_position,
)
from chess_engine.classical.fen_parser import parse_fen
from tune_eval_match import spsa_match
from tune_eval_match.eval_weights import (
    EVAL_PARAM_INDEX,
    EW_BISHOP_PAIR_BONUS_EG,
    EW_BISHOP_PAIR_BONUS_MG,
    EW_BISHOP_PAIR_PAWN_SCALE_EG,
    EW_BISHOP_PAIR_PAWN_SCALE_MG,
    EW_BISHOP_PAWNS_PENALTY_EG,
    EW_BISHOP_PAWNS_PENALTY_MG,
    EW_INITIATIVE_OFFSET_EG,
    EW_INITIATIVE_OFFSET_MG,
    EW_INITIATIVE_PASSED_WEIGHT_EG,
    EW_INITIATIVE_PAWN_WEIGHT_EG,
    EW_KING_PAWN_DIST_PENALTY_EG,
    EW_KING_PROTECTOR_EG,
    EW_KING_PROTECTOR_MG,
    EW_LONG_DIAGONAL_BISHOP_EG,
    EW_LONG_DIAGONAL_BISHOP_MG,
    EW_MINOR_BEHIND_PAWN_EG,
    EW_MINOR_BEHIND_PAWN_MG,
    EW_PAWN_PST_R2_EG_DELTA,
    EW_PAWN_PST_R2_MG_DELTA,
    EW_PAWN_PST_R3_EG_DELTA,
    EW_PAWN_PST_R3_MG_DELTA,
    EW_PAWN_PST_R4_EG_DELTA,
    EW_PAWN_PST_R4_MG_DELTA,
    EW_PAWN_PST_R5_EG_DELTA,
    EW_PAWN_PST_R5_MG_DELTA,
    EW_PAWN_PST_R6_EG_DELTA,
    EW_PAWN_PST_R6_MG_DELTA,
    EW_REACHABLE_OUTPOST_EG,
    EW_REACHABLE_OUTPOST_MG,
    EW_ROOK_ON_OPEN_EG,
    EW_ROOK_ON_OPEN_MG,
    EW_ROOK_ON_QUEEN_FILE_EG,
    EW_ROOK_ON_QUEEN_FILE_MG,
    EW_ROOK_ON_SEMI_OPEN_EG,
    EW_ROOK_ON_SEMI_OPEN_MG,
    EW_SHELTER_BASE_MG,
    EW_SIZE,
    EW_TRAPPED_ROOK_EG,
    EW_TRAPPED_ROOK_MG,
    EW_WEAK_QUEEN_EG,
    EW_WEAK_QUEEN_MG,
    default_eval_weights,
)
from tune_eval_match.export_constants import build_constants_patch, load_params_dict
from tune_eval_match.inprocess_match import set_eval_params
from tune_eval_match.param_config import (
    ALL_PARAM_SPECS,
    ASYNC_CANONICAL_R_END,
    BLOCKS,
    async_c_end,
    async_r_end,
    get_spec,
    set_active_block,
)
from tune_eval_match.summarize_run import (
    analyze_run,
    load_records,
    multi_run_consensus,
    summarize,
)


def _mirror_fen(fen: str) -> str:
    return str(chess.Board(fen).mirror().fen())


class TestAsyncHCESPSAAndEvalExpansion(unittest.TestCase):
    def test_king_ring_double_pawn_attacker_order_and_symmetry(self):
        # White Kg1 with pawns on f2, h2 (doubly defending g3 in kingRing).
        # Black has Ra6, Qc7, Nf6 attacking king zone, plus either h4 (hits g3) or a5 (misses).
        fen_hit = "6k1/2q2pp1/r4n2/8/7p/4P3/PP3P1P/3Q1RK1 w - - 0 1"
        fen_miss = "6k1/2q2pp1/r4n2/p7/8/4P3/PP3P1P/3Q1RK1 w - - 0 1"
        for fen in (fen_hit, fen_miss):
            p1, o1, g1 = parse_fen(fen)
            p2, o2, g2 = parse_fen(_mirror_fen(fen))
            s1 = int(evaluate_position(p1, o1, g1, False)[0])
            s2 = int(evaluate_position(p2, o2, g2, False)[0])
            self.assertEqual(s1, s2, msg=f"Color mirror mismatch on {fen}")

        # Also verify raw-ring vs double-pawn-defended hit increases king danger:
        # Both sides have knights hitting king zone so att_wt > 0; Black h4 hits doubly-defended g3.
        fen_raw_hit = "6k1/2q2pp1/4rn2/8/7p/2N2P2/PP4PP/3Q1RK1 w - - 0 1"
        fen_raw_miss = "6k1/2q2pp1/4rn2/7p/8/2N2P2/PP4PP/3Q1RK1 w - - 0 1"
        pb1, ob1, gs1 = parse_fen(fen_raw_hit)
        pb2, ob2, gs2 = parse_fen(fen_raw_miss)
        sc_hit = int(evaluate_position(pb1, ob1, gs1, False)[0])
        sc_miss = int(evaluate_position(pb2, ob2, gs2, False)[0])
        self.assertLess(sc_hit, sc_miss)

    def test_swar_signed_pack_unpack_roundtrip(self):
        for mg, eg in ((0, 0), (13, 1), (-7, -11), (-20, 15), (42, -9)):
            u = _pack_swar_i32(np.int32(mg), np.int32(eg))
            umg, ueg = _unpack_swar(np.uint64(u))
            self.assertEqual((int(umg), int(ueg)), (mg, eg))

    def test_eval_weights_128_slots_and_default_parity(self):
        self.assertEqual(EW_SIZE, 138)
        self.assertEqual(len(EVAL_PARAM_INDEX), 138)
        self.assertEqual(set(EVAL_PARAM_INDEX.values()), set(range(138)))
        self.assertEqual(set(ALL_PARAM_SPECS.keys()), set(EVAL_PARAM_INDEX.keys()))

        w = default_eval_weights()
        self.assertEqual(len(w), 138)
        for r in range(2, 7):
            self.assertEqual(int(w[EVAL_PARAM_INDEX[f"PAWN_PST_R{r}_MG_DELTA"]]), 0)
            self.assertEqual(int(w[EVAL_PARAM_INDEX[f"PAWN_PST_R{r}_EG_DELTA"]]), 0)
        for pname in BLOCKS["hce_core_async"]:
            spec = get_spec(pname)
            self.assertEqual(spec.canonical_r_end, ASYNC_CANONICAL_R_END)
            self.assertEqual(async_r_end(pname), ASYNC_CANONICAL_R_END)

        fens = [
            "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
            "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
            "r2q1rk1/ppp2ppp/2n1bn2/2b1p1N1/2B1P3/2NP2Q1/PPP2PPP/R1B2RK1 b - - 4 9",
            "3rk3/2p2p2/4p3/1R6/8/4P3/5PP1/6K1 w - - 0 35",
            "7k/4pppp/8/P7/8/8/8/K7 w - - 0 1",
        ]
        ctx = create_default_search_context(tt_mb=1)
        for fen in fens:
            pb, ob, gs = parse_fen(fen)
            for lazy in (False, True):
                s_ref = int(evaluate_position(pb, ob, gs, lazy=lazy)[0])
                s_ctx = int(_evaluate_position_jit(pb, ob, gs, lazy, ctx)[0])
                self.assertEqual(s_ref, s_ctx, msg=f"Mismatch on {fen} lazy={lazy}")

    def test_all_new_slots_live_effect_and_pawn_cache_invalidation(self):
        # Position rich in Pieces, Coordination, and Initiative terms
        # - White: Bd3 (behind d4 pawn), Bb2 (long diagonal), Nf3 (can reach e5 outpost), Rd1 (behind Qd2), Ra1 (trapped near Ka1), Bc4+Bd3 pair on semi/open files
        cases = [
            # Pieces / MobAtt (each has >=2 non-king pieces per side and |mat| < LAZY_EVAL_THRESHOLD)
            ("4k3/4p1p1/8/8/8/8/N3P1P1/4K3 w - - 0 1",
             (EW_KING_PROTECTOR_MG, EW_KING_PROTECTOR_EG), (40, 40)),
            ("4k3/4p1p1/8/8/3P4/3N4/4P3/4K3 w - - 0 1",
             (EW_MINOR_BEHIND_PAWN_MG, EW_MINOR_BEHIND_PAWN_EG), (40, 40)),
            ("4k3/4p1p1/8/8/4P3/5P2/4B3/4K3 w - - 0 1",
             (EW_BISHOP_PAWNS_PENALTY_MG, EW_BISHOP_PAWNS_PENALTY_EG), (25, 25)),
            ("4k3/4p1p1/8/8/8/1P6/PB6/4K3 w - - 0 1",
             (EW_LONG_DIAGONAL_BISHOP_MG, EW_LONG_DIAGONAL_BISHOP_EG), (60, 40)),
            ("4k3/4p1p1/8/8/8/8/P7/R1K5 w - - 0 1",
             (EW_TRAPPED_ROOK_MG, EW_TRAPPED_ROOK_EG), (60, 40)),
            ("3qk3/4p1p1/8/8/8/8/3Q4/3RK3 w - - 0 1",
             (EW_ROOK_ON_QUEEN_FILE_MG, EW_ROOK_ON_QUEEN_FILE_EG), (40, 40)),
            ("4k3/4r1p1/8/4N3/8/8/4Q3/4K3 w - - 0 1",
             (EW_WEAK_QUEEN_MG, EW_WEAK_QUEEN_EG), (60, 40)),
            ("4k3/4p1p1/8/8/3P4/5N2/8/4K3 w - - 0 1",
             (EW_REACHABLE_OUTPOST_MG, EW_REACHABLE_OUTPOST_EG), (50, 40)),
            # Coordination (pawns.py)
            ("4k3/4p1p1/8/8/8/8/2BB4/4K3 w - - 0 1",
             (EW_BISHOP_PAIR_BONUS_MG, EW_BISHOP_PAIR_BONUS_EG), (60, 60)),
            ("4k3/4p1p1/8/8/8/8/2BB4/4K3 w - - 0 1",
             (EW_BISHOP_PAIR_PAWN_SCALE_MG, EW_BISHOP_PAIR_PAWN_SCALE_EG), (60, 60)),
            ("4k3/4p1p1/8/8/8/8/8/3RK3 w - - 0 1",
             (EW_ROOK_ON_OPEN_MG, EW_ROOK_ON_OPEN_EG), (50, 50)),
            ("4k3/3p2p1/8/8/8/8/8/3RK3 w - - 0 1",
             (EW_ROOK_ON_SEMI_OPEN_MG, EW_ROOK_ON_SEMI_OPEN_EG), (50, 50)),
            # King-pawn prox & Initiative (balanced rooks, different king-pawn distance, positive eval edge)
            ("3rk3/p7/8/8/8/8/5PPP/3R2K1 w - - 0 30",
             (EW_KING_PAWN_DIST_PENALTY_EG,), (-35,)),
            ("r1bqk2r/pp3ppp/2n2n2/2ppp3/2P1P3/2NP1N2/PP3PPP/R1BQKB1R w KQkq - 0 6",
             (EW_INITIATIVE_OFFSET_MG,), (-150,)),
            ("3rk3/p7/8/3P4/8/8/5PPP/3R2K1 w - - 0 30",
             (EW_INITIATIVE_OFFSET_EG,), (-150,)),
            ("3rk3/p7/8/3P4/8/8/5PPP/3R2K1 w - - 0 30",
             (EW_INITIATIVE_PASSED_WEIGHT_EG,), (80,)),
            ("3rk3/p7/8/3P4/8/8/5PPP/3R2K1 w - - 0 30",
             (EW_INITIATIVE_PAWN_WEIGHT_EG,), (40,)),
        ]
        ctx = create_default_search_context(tt_mb=1)
        for fen, slots, deltas in cases:
            pb, ob, gs = parse_fen(fen)
            ctx.eval_weights[:] = default_eval_weights()
            ctx.pawn_table_keys.fill(np.uint64(0xFFFFFFFFFFFFFFFF))
            base = int(_evaluate_position_jit(pb, ob, gs, False, ctx)[0])
            for sl, dlt in zip(slots, deltas):
                ctx.eval_weights[sl] = np.int32(int(ctx.eval_weights[sl]) + dlt)
            ctx.pawn_table_keys.fill(np.uint64(0xFFFFFFFFFFFFFFFF))
            changed = int(_evaluate_position_jit(pb, ob, gs, False, ctx)[0])
            self.assertNotEqual(changed, base, msg=f"Slots {slots} did not affect eval on {fen}")

        # Verify set_eval_params invalidates pawn_table cache immediately (White pawn g2 blocked by Black pawn g3 -> BLOCKED_STORM)
        fen_bs = "4r1k1/8/8/8/8/6p1/5PPP/4R1K1 w - - 0 1"
        pbb, obb, gsb = parse_fen(fen_bs)
        ctx4 = create_default_search_context(tt_mb=1)
        sb0 = int(_evaluate_position_jit(pbb, obb, gsb, False, ctx4)[0])
        set_eval_params(ctx4, {"BLOCKED_STORM": int(C.BLOCKED_STORM) - 60})
        sb1 = int(_evaluate_position_jit(pbb, obb, gsb, False, ctx4)[0])
        self.assertNotEqual(sb0, sb1)

    def test_export_constants_patches_new_slots(self):
        patch = {
            "KING_PROTECTOR_MG": int(C.KING_PROTECTOR[0]) + 1,
            "BISHOP_PAIR_BONUS_EG": int(C.BISHOP_PAIR_BONUS[1]) + 5,
            "ROOK_ON_OPEN_MG": int(C.ROOK_ON_OPEN_FILE_BONUS[0]) + 4,
            "KING_PAWN_DIST_PENALTY_EG": int(C.KING_PAWN_DIST_PENALTY_EG) - 2,
            "INITIATIVE_OFFSET_EG": int(C.INITIATIVE_OFFSET_EG) + 3,
        }
        updated_src, snippet_src, changed = build_constants_patch(patch)
        self.assertIn("KING_PROTECTOR", changed)
        self.assertIn("BISHOP_PAIR_BONUS", changed)
        self.assertIn("ROOK_ON_OPEN_FILE_BONUS", changed)
        self.assertIn("KING_PAWN_DIST_PENALTY_EG", changed)
        self.assertIn("INITIATIVE_OFFSET_EG", changed)
        self.assertIn("KING_PAWN_DIST_PENALTY_EG =", snippet_src)
        self.assertNotEqual(updated_src, "")

        with TemporaryDirectory() as tmp:
            p = Path(tmp) / "spsa_summary.json"
            p.write_text(json.dumps({"averaged_params": patch}), encoding="utf-8")
            loaded = load_params_dict(p)
            self.assertEqual(loaded, patch)

    def test_async_optimizer_and_cli_resume_mocked(self):
        set_active_block("hce_core_async")
        played_fens: list[str] = []

        def _fake_pool(concurrency, tt_mb=16):
            return [
                (
                    SimpleNamespace(
                        eval_weights=default_eval_weights(),
                        material_table={"key": np.zeros(4, dtype=np.uint64)},
                        pawn_table_keys=np.zeros(4, dtype=np.uint64),
                    ),
                    SimpleNamespace(
                        eval_weights=default_eval_weights(),
                        material_table={"key": np.zeros(4, dtype=np.uint64)},
                        pawn_table_keys=np.zeros(4, dtype=np.uint64),
                    ),
                )
                for _ in range(concurrency)
            ]

        def _fake_play_pair(fen, ctx_minus, ctx_plus, nodes, adjudicate=None):
            played_fens.append(fen)
            idx = EVAL_PARAM_INDEX["KING_ATTACK_WEIGHT_N"]
            if int(ctx_plus.eval_weights[idx]) > int(ctx_minus.eval_weights[idx]):
                return 0.5, 1.5
            return 1.0, 1.0

        with TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            state_path = tmp_dir / "spsa_state.json"
            log_path = tmp_dir / "spsa_log.jsonl"
            argv_fresh = [
                "--async-spsa",
                "--block", "hce_core_async",
                "--iters", "10",
                "--schedule-iterations", "20",
                "--nodes", "500",
                "-c", "4",
                "--checkpoint-every", "5",
                "--log-every", "5",
                "--seed", "42",
                "--no-verify",
                "--out-dir", str(tmp_dir),
                "--state", str(state_path),
                "--log", str(log_path),
            ]
            with (
                mock.patch("tune_eval_match.inprocess_match.make_worker_pool", side_effect=_fake_pool),
                mock.patch("tune_eval_match.inprocess_match.warmup_jit", return_value=None),
                mock.patch("tune_eval_match.inprocess_match.play_match_pair", side_effect=_fake_play_pair),
            ):
                rc = spsa_match.main(argv_fresh)
                self.assertEqual(rc, 0)

            self.assertTrue(state_path.exists())
            self.assertTrue((tmp_dir / "latest_params.json").exists())
            starts1, iters1, bad1 = load_records(log_path, warn=False)
            self.assertEqual(bad1, [])
            self.assertEqual(starts1[0].get("seed"), 42)
            self.assertEqual(len(iters1), 10)
            self.assertEqual({r["probe_k"] for r in iters1}, set(range(1, 11)))
            self.assertEqual(len({r["match"]["opening_idx"] for r in iters1}), 10)
            # _fake_play_pair returns (pts_minus=0.5, pts_plus=1.5) whenever KING_ATTACK_WEIGHT_N increases
            # Verify match["penta"] is from theta_plus POV ([0, 0, 0, 1, 0] for pts_plus == 1.5, not [0, 1, 0, 0, 0])
            idx_kawn = EVAL_PARAM_INDEX["KING_ATTACK_WEIGHT_N"]
            saw_plus_win = False
            for r in iters1:
                if r["score_plus"] == 0.75:
                    self.assertEqual(r["match"]["penta"], [0, 0, 0, 1, 0])
                    saw_plus_win = True
                elif r["score_plus"] == 0.5:
                    self.assertEqual(r["match"]["penta"], [0, 0, 1, 0, 0])
            self.assertTrue(saw_plus_win, msg=f"idx={idx_kawn} expected at least one pts_plus=1.5 pair")

            argv_resume = [
                "--async-spsa",
                "--block", "hce_core_async",
                "--iters", "6",
                "--nodes", "500",
                "-c", "4",
                "--checkpoint-every", "3",
                "--log-every", "3",
                "--no-verify",
                "--out-dir", str(tmp_dir),
                "--state", str(state_path),
                "--resume",
            ]
            with (
                mock.patch("tune_eval_match.inprocess_match.make_worker_pool", side_effect=_fake_pool),
                mock.patch("tune_eval_match.inprocess_match.warmup_jit", return_value=None),
                mock.patch("tune_eval_match.inprocess_match.play_match_pair", side_effect=_fake_play_pair),
            ):
                rc2 = spsa_match.main(argv_resume)
                self.assertEqual(rc2, 0)

            _starts2, iters2, _ = load_records(log_path, warn=False)
            self.assertEqual(len(iters2), 16)
            self.assertEqual({r["probe_k"] for r in iters2}, set(range(1, 17)))
            self.assertEqual(len(set(played_fens)), 16)

    def test_async_hce_real_nogil_pair_smoke(self):
        with TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            rc = spsa_match.main([
                "--async-spsa",
                "--block", "hce_pieces",
                "--smoke",
                "--nodes", "400",
                "-c", "2",
                "--iters", "2",
                "--schedule-iterations", "4",
                "--out-dir", str(tmp_dir),
            ])
            self.assertEqual(rc, 0)
            _s, iters, _b = load_records(tmp_dir / "spsa_log.jsonl", warn=False)
            self.assertGreaterEqual(len(iters), 2)

    def test_summarize_run_recovery_and_consensus(self):
        names = ["KING_ATTACK_WEIGHT_N", "SPACE_BONUS_DIVISOR"]
        spec0 = get_spec(names[0])
        spec1 = get_spec(names[1])
        base_rows = []
        t0, t1 = float(spec0.default), float(spec1.default)
        for k in range(1, 9):
            upd0 = 2.0
            upd1 = 0.05 if k % 2 == 0 else -0.05
            t0 += upd0
            t1 += upd1
            base_rows.append({
                "event": "iteration",
                "timestamp": 1000.0 + k * 2.0,
                "spsa_iteration": k,
                "probe_k": k,
                "total_pairs": 20,
                "A": 2.0,
                "alpha": 0.602,
                "gamma": 0.101,
                "r_scale": 1.5,
                "games": 2,
                "params": names,
                "score_plus": 0.75 if k % 2 == 0 else 0.5,
                "sample_signal": 0.5 if k % 2 == 0 else 0.0,
                "c_k": {names[0]: 5.0, names[1]: 2.0},
                "a_k": {names[0]: 0.1, names[1]: 0.01},
                "raw_updates": {names[0]: upd0, names[1]: upd1},
                "theta": {names[0]: t0, names[1]: t1},
                "updated_params": {names[0]: int(round(t0)), names[1]: int(round(t1))},
                "match": {"games": 2, "penta": [0, 0, 0, 1, 0], "elapsed_s": 1.0, "worker_id": k % 2, "opening_idx": k - 1},
            })

        with TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            p1 = tmp_dir / "run1" / "spsa_log.jsonl"
            p2 = tmp_dir / "run2" / "spsa_log.jsonl"
            p1.parent.mkdir()
            p2.parent.mkdir()
            # Concatenate two JSONs on one line + insert a truncated partial line (FUSE glitch simulation)
            lines_1 = [
                json.dumps({"event": "start", "block": "custom", "nodes": 80000, "r_scale": 1.5}),
                json.dumps(base_rows[0]) + json.dumps(base_rows[1]),
                '{"event": "iteration", "truncated_fuse_write',
            ] + [json.dumps(r) for r in base_rows[2:]]
            p1.write_text("\n".join(lines_1) + "\n", encoding="utf-8")
            p2.write_text(
                "\n".join([json.dumps({"event": "start", "block": "custom", "nodes": 80000, "r_scale": 1.5})] + [json.dumps(r) for r in base_rows]) + "\n",
                encoding="utf-8",
            )

            info1 = analyze_run(p1, tail_fraction=0.5, weight_mode="linear", z_threshold=2.0, warn=False)
            self.assertEqual(len(info1["iters"]), 8)
            self.assertEqual(info1["bad_lines"], [3])
            sig = info1["res"]["significant_params"]
            self.assertNotEqual(sig[names[0]], spec0.default)
            # Zero-mean alternating noise axis stays at default when gated by z_threshold=2.0
            self.assertEqual(sig[names[1]], spec1.default)

            # Verify SF-style latest_params vs tail averaged_params
            latest_p = info1["res"]["latest_params"]
            latest_sig = info1["res"]["latest_significant_params"]
            avg_p = info1["res"]["averaged_params"]
            self.assertGreater(latest_p[names[0]], avg_p[names[0]])
            self.assertEqual(latest_sig[names[0]], latest_p[names[0]])
            self.assertEqual(latest_sig[names[1]], spec1.default)

            info2 = analyze_run(p2, tail_fraction=0.5, weight_mode="linear", z_threshold=2.0, warn=False)
            cons = multi_run_consensus([info1, info2], z_threshold=2.0)
            by_name = {r["name"]: r for r in cons["rows"]}
            self.assertEqual(by_name[names[0]]["sign"], "ALL+")
            self.assertGreater(by_name[names[0]]["meta_z"], 2.0)
            self.assertGreater(cons["meta_latest_params"][names[0]], cons["meta_averaged_params"][names[0]])
            self.assertEqual(cons["meta_latest_significant_params"][names[0]], cons["meta_latest_params"][names[0]])
            self.assertEqual(cons["meta_latest_significant_params"][names[1]], spec1.default)

    def test_pawn_pst_rank_deltas_live_symmetry_parity_and_export(self):
        ctx = create_default_search_context(tt_mb=1)
        # 1. Live effect + immediate pawn_table cache invalidation via set_eval_params (all ranks 2..6 MG/EG)
        # Non-K+P position containing White pawns on relative ranks 2,3,4,5,6 (ranks 3..7: c3, d4, e5, f6, g7)
        fen_all = "3rk3/6P1/5P2/4P3/3P4/2P5/8/3RK3 w - - 0 30"
        pb, ob, gs = parse_fen(fen_all)
        slot_pairs = [
            ("PAWN_PST_R2_MG_DELTA", "PAWN_PST_R2_EG_DELTA", EW_PAWN_PST_R2_MG_DELTA, EW_PAWN_PST_R2_EG_DELTA),
            ("PAWN_PST_R3_MG_DELTA", "PAWN_PST_R3_EG_DELTA", EW_PAWN_PST_R3_MG_DELTA, EW_PAWN_PST_R3_EG_DELTA),
            ("PAWN_PST_R4_MG_DELTA", "PAWN_PST_R4_EG_DELTA", EW_PAWN_PST_R4_MG_DELTA, EW_PAWN_PST_R4_EG_DELTA),
            ("PAWN_PST_R5_MG_DELTA", "PAWN_PST_R5_EG_DELTA", EW_PAWN_PST_R5_MG_DELTA, EW_PAWN_PST_R5_EG_DELTA),
            ("PAWN_PST_R6_MG_DELTA", "PAWN_PST_R6_EG_DELTA", EW_PAWN_PST_R6_MG_DELTA, EW_PAWN_PST_R6_EG_DELTA),
        ]
        # Warm pawn_table with defaults
        ctx.eval_weights[:] = default_eval_weights()
        ctx.pawn_table_keys.fill(np.uint64(0xFFFFFFFFFFFFFFFF))
        base_all = int(_evaluate_position_jit(pb, ob, gs, False, ctx)[0])
        for mg_name, eg_name, mg_slot, eg_slot in slot_pairs:
            ctx.eval_weights[:] = default_eval_weights()
            set_eval_params(ctx, {mg_name: 15, eg_name: 15})
            self.assertEqual(int(ctx.eval_weights[mg_slot]), 15)
            self.assertEqual(int(ctx.eval_weights[eg_slot]), 15)
            sc_after = int(_evaluate_position_jit(pb, ob, gs, False, ctx)[0])
            self.assertNotEqual(sc_after, base_all, msg=f"{mg_name}/{eg_name} did not affect eval")

        # 2. Color mirror symmetry with non-zero PAWN_PST_R*_DELTA
        deltas = {
            "PAWN_PST_R2_MG_DELTA": 4,
            "PAWN_PST_R2_EG_DELTA": -3,
            "PAWN_PST_R3_MG_DELTA": 7,
            "PAWN_PST_R3_EG_DELTA": 5,
            "PAWN_PST_R4_MG_DELTA": -6,
            "PAWN_PST_R4_EG_DELTA": 9,
            "PAWN_PST_R5_MG_DELTA": 11,
            "PAWN_PST_R5_EG_DELTA": 13,
            "PAWN_PST_R6_MG_DELTA": 17,
            "PAWN_PST_R6_EG_DELTA": -8,
        }
        sym_fens = [
            "r2q1rk1/pp2bppp/2n1bn2/2ppP3/3P4/2P2N2/PP3PPP/RNBQ1RK1 w - - 0 10",
            "3rk3/p5P1/4p3/3P4/2p5/8/5PPP/3RK3 w - - 0 32",
            "6k1/5P2/8/3p4/4P3/8/2p5/6K1 w - - 0 40",
        ]
        ctx.eval_weights[:] = default_eval_weights()
        set_eval_params(ctx, deltas)
        for fen in sym_fens:
            p1, o1, g1 = parse_fen(fen)
            p2, o2, g2 = parse_fen(_mirror_fen(fen))
            s1 = int(_evaluate_position_jit(p1, o1, g1, False, ctx)[0])
            s2 = int(_evaluate_position_jit(p2, o2, g2, False, ctx)[0])
            self.assertEqual(s1, s2, msg=f"Mirror mismatch under pawn PST deltas on {fen}")

        # 3. Exact algebraic parity vs shifting game_state[PSQT_SCORE_INDEX] (non-K+P middlegame/endgame)
        fen_mg = "r1bq1rk1/pp3ppp/2n1pn2/2ppP3/3P4/2PB1N2/PP3PPP/RNBQ1RK1 w - - 0 8"
        pm, om, gm = parse_fen(fen_mg)
        gm_shifted = gm.copy()
        d_mg = d_eg = 0
        for r in range(2, 7):
            w_cnt = int(chess.popcount(int(pm[0]) & (0xFF << (r * 8))))
            b_r = 7 - r
            b_cnt = int(chess.popcount(int(pm[6]) & (0xFF << (b_r * 8))))
            net = w_cnt - b_cnt
            d_mg += net * deltas[f"PAWN_PST_R{r}_MG_DELTA"]
            d_eg += net * deltas[f"PAWN_PST_R{r}_EG_DELTA"]
        psqt_p = np.uint64(gm[C.PSQT_SCORE_INDEX])
        psqt_mg = int(np.int32(np.uint32(psqt_p)))
        psqt_eg = int(np.int32(np.uint32((psqt_p + np.uint64(0x80000000)) >> np.uint64(32))))
        gm_shifted[C.PSQT_SCORE_INDEX] = np.uint64(((psqt_eg + d_eg) << 32) + (psqt_mg + d_mg) & 0xFFFFFFFFFFFFFFFF)
        ctx.eval_weights[:] = default_eval_weights()
        set_eval_params(ctx, deltas)
        sc_ew = int(_evaluate_position_jit(pm, om, gm, False, ctx)[0])
        ctx.eval_weights[:] = default_eval_weights()
        set_eval_params(ctx, {k: 0 for k in deltas})
        sc_psqt = int(_evaluate_position_jit(pm, om, gm_shifted, False, ctx)[0])
        self.assertEqual(sc_ew, sc_psqt)

        # 4. King+Pawn endgame exact parity: zero double-counting, MG delta ignored, Black sign exact
        fen_kp = "7k/8/8/3P4/8/2p5/8/K7 w - - 0 40"  # White d5 (rel_rank 4), Black c3 (rel_rank 5)
        pk, ok, gk = parse_fen(fen_kp)
        ctx.eval_weights[:] = default_eval_weights()
        set_eval_params(ctx, {k: 0 for k in deltas})
        kp_raw_base = int(_evaluate_king_pawn_endgame(pk, ok, gk, 0, ctx)[0])
        kp_base = int(_evaluate_position_jit(pk, ok, gk, False, ctx)[0])
        set_eval_params(ctx, {"PAWN_PST_R4_MG_DELTA": 25, "PAWN_PST_R5_MG_DELTA": -20})
        self.assertEqual(int(_evaluate_king_pawn_endgame(pk, ok, gk, 0, ctx)[0]), kp_raw_base)
        self.assertEqual(int(_evaluate_position_jit(pk, ok, gk, False, ctx)[0]), kp_base)
        set_eval_params(ctx, {"PAWN_PST_R4_EG_DELTA": 11, "PAWN_PST_R5_EG_DELTA": 4})
        self.assertEqual(int(_evaluate_king_pawn_endgame(pk, ok, gk, 0, ctx)[0]) - kp_raw_base, 11 - 4)
        kp_eg = int(_evaluate_position_jit(pk, ok, gk, False, ctx)[0])
        gk_shifted = gk.copy()
        k_psqt = np.uint64(gk[C.PSQT_SCORE_INDEX])
        k_mg = int(np.int32(np.uint32(k_psqt)))
        k_eg = int(np.int32(np.uint32((k_psqt + np.uint64(0x80000000)) >> np.uint64(32))))
        gk_shifted[C.PSQT_SCORE_INDEX] = np.uint64(((k_eg + (11 - 4)) << 32) + k_mg & 0xFFFFFFFFFFFFFFFF)
        ctx.eval_weights[:] = default_eval_weights()
        set_eval_params(ctx, {k: 0 for k in deltas})
        self.assertEqual(kp_eg, int(_evaluate_position_jit(pk, ok, gk_shifted, False, ctx)[0]))

        # 5. export_constants folds non-zero deltas into PST_MG[0]/PST_EG[0] ranks 2..6 only
        zero_patch = {k: 0 for k in deltas}
        _u0, _s0, ch0 = build_constants_patch(zero_patch)
        self.assertEqual(ch0, [])
        updated_src, snippet_src, changed = build_constants_patch(deltas)
        self.assertEqual(set(changed), {"PST_MG", "PST_EG"})
        self.assertIn("PST_MG =", snippet_src)
        self.assertIn("PST_EG =", snippet_src)
        ns = {"np": np}
        exec(updated_src, ns)
        for r in range(8):
            sl = slice(r * 8, (r + 1) * 8)
            exp_mg = C.PST_MG[0, sl] + (deltas[f"PAWN_PST_R{r}_MG_DELTA"] if 2 <= r <= 6 else 0)
            exp_eg = C.PST_EG[0, sl] + (deltas[f"PAWN_PST_R{r}_EG_DELTA"] if 2 <= r <= 6 else 0)
            np.testing.assert_array_equal(ns["PST_MG"][0, sl], exp_mg)
            np.testing.assert_array_equal(ns["PST_EG"][0, sl], exp_eg)
        np.testing.assert_array_equal(ns["PST_MG"][1:], C.PST_MG[1:])
        np.testing.assert_array_equal(ns["PST_EG"][1:], C.PST_EG[1:])

    def test_round2_clean_blocks_and_block_scoped_overrides(self):
        expected_dims = {
            "ks_danger_v2": 12,
            "threats_core_v1": 15,
            "endgame_passed_clean": 12,
            "pawn_rank_pst": 10,
            "pawn_advance_v1": 12,
        }
        try:
            for bname, dim in expected_dims.items():
                self.assertIn(bname, BLOCKS)
                self.assertEqual(len(BLOCKS[bname]), dim)
                set_active_block(bname)
                for pname in BLOCKS[bname]:
                    spec = get_spec(pname)
                    self.assertGreaterEqual(spec.default, spec.minimum, msg=f"{bname}.{pname}")
                    self.assertLessEqual(spec.default, spec.maximum, msg=f"{bname}.{pname}")

            # Verify calibrated c_end overrides apply only to ks_danger_v2
            set_active_block("ks_danger_v2")
            self.assertEqual(async_c_end("KING_DANGER_WEAK_SQ"), 8.0)
            self.assertEqual(get_spec("KING_DANGER_WEAK_SQ").step, 8.0)
            self.assertEqual(async_c_end("KING_DANGER_ATTACK_ON_KING_SQ"), 4.0)
            self.assertEqual(async_c_end("KING_DANGER_UNSAFE_CHECK"), 7.0)
            self.assertEqual(async_c_end("KING_DANGER_OUT_MG_NUM"), 5.0)

            # Switching to legacy block restores ALL_PARAM_SPECS values
            set_active_block("g4")
            self.assertEqual(async_c_end("KING_DANGER_WEAK_SQ"), 12.0)
            self.assertEqual(get_spec("KING_DANGER_WEAK_SQ").step, 12.0)
            # Explicit block= overrides active block independently
            self.assertEqual(get_spec("KING_DANGER_WEAK_SQ", block="ks_danger_v2").step, 8.0)
            self.assertEqual(async_c_end("KING_DANGER_WEAK_SQ", block="ks_danger_v2"), 8.0)
        finally:
            set_active_block("threats_mg")


if __name__ == "__main__":
    unittest.main()
