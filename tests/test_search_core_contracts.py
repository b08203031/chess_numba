import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


class TestSearchCoreContracts(unittest.TestCase):
    def test_exclusion_search_without_alternative_fails_low(self):
        search = (ROOT / 'chess_engine/classical/search.py').read_text(encoding='utf-8')
        terminal = search.index('if legal_moves_tried == 0 and pruned_moves == 0:')
        exclusion = search.index('if is_exclusion_search:', terminal)
        fail_low = search.index('np.int32(original_alpha)', exclusion)
        mate = search.index('if is_currently_in_check:', exclusion)

        self.assertLess(exclusion, mate)
        self.assertLess(fail_low, mate)
        self.assertNotIn('searched_move_count', search)

    def test_capture_see_for_lmr_is_lazy(self):
        search = (ROOT / 'chess_engine/classical/search.py').read_text(encoding='utf-8')
        move_loop = search.index('# --- Pre-move checks for extensions and move type ---')
        pruning = search.index('# --- NEW: Shallow Depth Pruning', move_loop)
        lazy_comment = search.index('Capture LMR consumes SEE(0)', pruning)
        make_move = search.index('# --- Make the move ---', lazy_comment)

        self.assertNotIn('is_bad_capture = not _see_ge_jit', search[move_loop:pruning])
        self.assertLess(lazy_comment, make_move)

    def test_qsearch_quiet_evasions_use_a_bounded_history_bucket(self):
        constants = (ROOT / 'chess_engine/classical/constants.py').read_text(encoding='utf-8')
        heuristics = (ROOT / 'chess_engine/classical/search_heuristics.py').read_text(encoding='utf-8')
        scorer = heuristics.index('def score_captures_with_tt_lazy_raw(')
        next_scorer = heuristics.index('def score_captures_with_tt_lazy(', scorer)
        body = heuristics[scorer:next_scorer]

        self.assertIn('QS_EVASION_CAPTURE_BUCKET = 20000', constants)
        self.assertIn('QS_EVASION_QUIET_CLAMP = 5000', constants)
        self.assertIn('base_score = get_quiet_stat_score_raw(', body)
        self.assertIn('QS_EVASION_CAPTURE_BUCKET', body)
        self.assertIn('QS_EVASION_QUIET_CLAMP', body)

    def test_assistant_discards_warmup_search_state(self):
        assistant = (ROOT / 'assistant.py').read_text(encoding='utf-8')
        marker = 'elif mtype == "readyok":' if 'elif mtype == "readyok":' in assistant else 'elif msg["type"] == "bestmove":'
        warmup_block = assistant.index('if self.warming_up:', assistant.index(marker))
        reset = assistant.index('self.engine.send_command("ucinewgame")', warmup_block)
        restore_book = assistant.index('OwnBook', reset)

        self.assertLess(reset, restore_book)

    def test_qsearch_checks_bypass_delta_but_not_final_see(self):
        search = (ROOT / 'chess_engine/classical/search.py').read_text(encoding='utf-8')
        delta = search.index('if need_delta_prune:')
        protected = search.index('if not gives_check:', delta)
        final_see = search.index('if ENABLE_SEE_IN_QUIESCENCE', protected)

        self.assertLess(delta, protected)
        self.assertLess(protected, final_see)
        self.assertNotIn('q_ply >', search[delta:protected])

    def test_tournament_warmup_can_trace_both_engines(self):
        match_core = (ROOT / 'tools/match_core.py').read_text(encoding='utf-8')

        self.assertIn('show_info: bool = False', match_core)
        self.assertIn('print(f"[warmup {self.name}] {line}", flush=True)', match_core)
        self.assertIn('verbose=show_info', match_core)
        self.assertIn('show_info=(worker_id == 0)', match_core)

    def test_qsearch_forced_evasion_legality_remains_after_scoring(self):
        search = (ROOT / 'chess_engine/classical/search.py').read_text(encoding='utf-8')
        scorer = search.index('score_captures_with_tt_lazy_raw(')
        geometry = search.index('# Baseline qsearch legality geometry', scorer)
        selection = search.index('# Lazy Selection Sort: find the best remaining move', geometry)
        double_check = search.index('qs_checker_count > 1', selection)
        make_move = search.index('make_move_undo_raw(', double_check)

        evasion_helper_start = search.index('def _compute_in_check_evasion_info(')
        evasion_helper_end = search.index('def quiescence_search(', evasion_helper_start)
        self.assertLess(scorer, geometry)
        self.assertLess(geometry, selection)
        self.assertIn('_compute_in_check_evasion_info(', search[geometry:selection])
        self.assertIn('SQUARES_BETWEEN[our_king_sq_s, main_checker_sq_s]', search[evasion_helper_start:evasion_helper_end])
        self.assertLess(double_check, make_move)

    def test_qsearch_evasion_no_compaction(self):
        search = (ROOT / 'chess_engine/classical/search.py').read_text(encoding='utf-8')
        self.assertNotIn('moves[compacted_move_count]', search)
        self.assertNotIn('move_count = compacted_move_count', search)

    def test_main_quiet_checks_use_check_see_route(self):
        search = (ROOT / 'chess_engine/classical/search.py').read_text(encoding='utf-8')
        shallow = search.index('# --- NEW: Shallow Depth Pruning')
        check_route = search.index('if pre_move_gives_check:', shallow)
        make_move = search.index('# --- Make the move ---', check_route)

        self.assertIn('PRUNING_CAPTURE_SEE_MARGIN', search[check_route:make_move])

    def test_main_quiet_scorer_reuses_geometry(self):
        search = (ROOT / 'chess_engine/classical/search.py').read_text(encoding='utf-8')
        heuristics = (ROOT / 'chess_engine/classical/search_heuristics.py').read_text(encoding='utf-8')
        call = search[search.index('_score_quiets_raw('):search.index('search_return_type =', search.index('_score_quiets_raw('))]
        scorer_start = heuristics.index('def _score_quiets_raw(')
        scorer_end = heuristics.index('def compute_lmr_reduction_1024(', scorer_start)
        scorer = heuristics[scorer_start:scorer_end]

        self.assertIn('check_sq_knight', call)
        self.assertIn('check_sq_knight | check_sq_bishop | check_sq_rook | check_sq_queen | check_sq_pawn', scorer)
        self.assertIn('get_bishop_attacks(enemy_king_sq, all_occ)', scorer)
        self.assertIn('get_rook_attacks(enemy_king_sq, all_occ)', scorer)

    def test_uci_reuses_context_and_resets_owned_history(self):
        main = (ROOT / 'main.py').read_text(encoding='utf-8')
        loop = main.index('while True:')
        allocation = main.index('global_search_context = SearchContext(')
        go_branch = main.index('elif command == "go":')

        self.assertLess(allocation, loop)
        self.assertNotIn('SearchContext(', main[go_branch:])
        self.assertIn('global_search_context.counter_moves.fill(0)', main)
        self.assertIn('global_search_context.low_ply_history.fill(0)', main)

    def test_pruning_and_reduction_safety_guards_remain_wired(self):
        search = (ROOT / 'chess_engine/classical/search.py').read_text(encoding='utf-8')

        self.assertIn('not is_currently_in_check and not is_pv and not is_exclusion_search', search)
        self.assertIn('can_prune_quiet = not pre_move_gives_check', search)
        self.assertIn('if is_giving_check_after_move:\n                        lmr = max(0, lmr - 1)', search)
        self.assertIn('not is_win(exclusion_score) and not is_decisive(exclusion_score)', search)

    def test_insufficient_material_and_check_contract(self):
        from chess_engine.classical.fen_parser import parse_fen
        from chess_engine.classical.move_generator import has_sufficient_material

        # White Knight vs Black Bishop (can mate: e7g6#)
        pb_kn_kb, _, _ = parse_fen("6bk/4N3/7K/8/8/8/8/8 w - - 0 1")
        self.assertTrue(has_sufficient_material(pb_kn_kb))

        # White Knight vs Black Knight (can mate via helpmate)
        pb_kn_kn, _, _ = parse_fen("7k/4N3/7K/8/8/8/8/5n2 w - - 0 1")
        self.assertTrue(has_sufficient_material(pb_kn_kn))

        # Opposite color bishops (can mate)
        pb_kb_kb_opp, _, _ = parse_fen("kb6/1B6/K7/8/8/8/8/8 b - - 0 1")
        self.assertTrue(has_sufficient_material(pb_kb_kb_opp))

        # Same color bishops (cannot mate -> dead position)
        pb_kb_kb_same, _, _ = parse_fen("k7/1b6/K7/3B4/8/8/8/8 b - - 0 1")
        self.assertFalse(has_sufficient_material(pb_kb_kb_same))

        # Lone king vs minor
        pb_kn_k, _, _ = parse_fen("6Nk/8/7K/8/8/8/8/8 b - - 0 1")
        self.assertFalse(has_sufficient_material(pb_kn_k))

        # Verify search.py guards draw claims against king in check
        search = (ROOT / 'chess_engine/classical/search.py').read_text(encoding='utf-8')
        self.assertIn('if halfmove_clock >= FIFTY_MOVE_RULE_LIMIT or not has_sufficient_material_raw(pb_ptr):', search)
        self.assertIn('if not _is_in_check_raw(pb_ptr, ob_ptr, gs_ptr):', search)

    def test_pre_spsa_bugfixes_contracts(self):
        import numpy as np
        from chess_engine.classical.fen_parser import parse_fen
        from chess_engine.classical.move_generator import (
            generate_pseudo_legal_captures_buffer,
            generate_pseudo_legal_moves_buffer,
            generate_pseudo_legal_quiets_buffer,
        )

        search = (ROOT / 'chess_engine/classical/search.py').read_text(encoding='utf-8')
        see = (ROOT / 'chess_engine/classical/see.py').read_text(encoding='utf-8')

        # 1. Capture Futility Pruning must pass LMR table scale and not-improving constants
        cap_fp_start = search.index('# --- Stockfish 18 Step 14: Capture Futility Pruning (Pre-make) ---')
        cap_fp_end = search.index('# --- Capture SEE Pruning ---', cap_fp_start)
        cap_fp_body = search[cap_fp_start:cap_fp_end]
        self.assertIn('LMR_TABLE_SCALE_PERCENT', cap_fp_body)
        self.assertIn('LMR_NOT_IMP_NUM', cap_fp_body)

        # 2. ProbCut must be guarded against Root and PV nodes
        probcut_start = search.index('# Step 12. ProbCut')
        probcut_end = search.index('# --- TT-based ProbCut Shortcut', probcut_start)
        self.assertIn('not is_pv and ply > 0', search[probcut_start:probcut_end])

        # 3. _see_ge_jit supports victim_type == -2 sentinel for known-empty target squares
        self.assertIn('elif victim_type == -2:', see)
        quiet_see_start = search.index('# --- Step 14d: Quiet SEE Pruning ---')
        quiet_see_end = search.index('Capture LMR consumes SEE(0)', quiet_see_start)
        quiet_see_body = search[quiet_see_start:quiet_see_end]
        self.assertTrue(
            'see_piece, -2)' in quiet_see_body
            or 'int(_i32(see_piece)), int(_i32(-2))' in quiet_see_body
        )

        # 4. Staged captures + quiets must never duplicate non-capture promotions
        for fen in (
            "8/P4k2/8/8/8/8/5K2/8 w - - 0 1",
            "8/5k2/8/8/8/8/p4K2/8 b - - 0 1",
            "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
        ):
            pb, ob, gs = parse_fen(fen)
            full_buf = np.zeros((2, 256), dtype=np.uint16)
            staged_buf = np.zeros((2, 256), dtype=np.uint16)
            full_cnt = int(generate_pseudo_legal_moves_buffer(pb, ob, gs, full_buf, 0))
            cap_cnt = int(generate_pseudo_legal_captures_buffer(pb, ob, gs, staged_buf, 0))
            tot_cnt = int(generate_pseudo_legal_quiets_buffer(pb, ob, gs, staged_buf, 0, cap_cnt))

            full_moves = [int(full_buf[0, i]) for i in range(full_cnt)]
            staged_moves = [int(staged_buf[0, i]) for i in range(tot_cnt)]
            self.assertEqual(len(staged_moves), len(set(staged_moves)), f"Duplicate staged moves in {fen}")
            self.assertEqual(sorted(full_moves), sorted(staged_moves), f"Staged vs full mismatch in {fen}")

    def test_see_review_fixes(self):
        from chess_engine.classical.constants import WHITE, PAWN, KNIGHT, ROOK, QUEEN
        from chess_engine.classical.fen_parser import parse_fen
        from chess_engine.classical.move_generator import get_pinned_pieces
        from chess_engine.classical.see import _see_jit, _see_ge_jit, SEE_PIECE_VALUES

        # 1A. Initial move is the pinner leaving the pin ray (Qe2xc4 unpins Black Ne5)
        pb, ob, _ = parse_fen("4k3/8/8/4n3/2p5/8/4Q3/6K1 w - - 0 1")
        pw = get_pinned_pieces(pb, ob, 0)
        pb_pin = get_pinned_pieces(pb, ob, 1)
        expected_unpin_see = int(SEE_PIECE_VALUES[PAWN] - SEE_PIECE_VALUES[QUEEN])
        self.assertEqual(int(_see_jit(pb, ob, WHITE, 12, 26, pw, pb_pin)), expected_unpin_see)
        self.assertFalse(bool(_see_ge_jit(pb, ob, WHITE, 12, 26, 0, pw, pb_pin)))

        # 1B. Mid-exchange pinner captures into to_sq, unpinning piece for next turn
        # White Ke1(4), Ne3(20), Bf1(5); Black Re4(28) pinning Ne3, Black Pc4(26), Ke8(60)
        pb, ob, _ = parse_fen("4k3/8/8/8/2p1r3/4N3/8/4KB2 w - - 0 1")
        pw = get_pinned_pieces(pb, ob, 0)
        pb_pin = get_pinned_pieces(pb, ob, 1)
        self.assertEqual(int(_see_jit(pb, ob, WHITE, 5, 26, pw, pb_pin)), 100)
        self.assertTrue(bool(_see_ge_jit(pb, ob, WHITE, 5, 26, 0, pw, pb_pin)))

        # 2. Subsequent back-rank pawn promotion inside _see_ge_jit loop (1. Qxd8 Rxd8 2. cxd8=Q Kxd8)
        # 2*Rook (1142) - Queen (1170) - Pawn (100) = -128 (vs -599 without promotion bonus)
        pb, ob, _ = parse_fen("r2rk3/2P5/8/8/8/8/8/3Q2K1 w - - 0 1")
        pw = get_pinned_pieces(pb, ob, 0)
        pb_pin = get_pinned_pieces(pb, ob, 1)
        expected_promo_see = int(2 * SEE_PIECE_VALUES[ROOK] - SEE_PIECE_VALUES[QUEEN] - SEE_PIECE_VALUES[PAWN])
        self.assertEqual(int(_see_jit(pb, ob, WHITE, 3, 59, pw, pb_pin)), expected_promo_see)
        self.assertTrue(bool(_see_ge_jit(pb, ob, WHITE, 3, 59, expected_promo_see, pw, pb_pin)))
        self.assertFalse(bool(_see_ge_jit(pb, ob, WHITE, 3, 59, expected_promo_see + 1, pw, pb_pin)))

        # 3. Underpromotion uses actual promoted piece SEE value instead of Queen (b7b8=N vs b7b8=Q)
        pb, ob, _ = parse_fen("4k3/1P6/8/8/8/8/8/4K3 w - - 0 1")
        pw = get_pinned_pieces(pb, ob, 0)
        pb_pin = get_pinned_pieces(pb, ob, 1)
        expected_n_promo = int(SEE_PIECE_VALUES[KNIGHT] - SEE_PIECE_VALUES[PAWN])
        expected_q_promo = int(SEE_PIECE_VALUES[QUEEN] - SEE_PIECE_VALUES[PAWN])
        self.assertEqual(int(_see_jit(pb, ob, WHITE, 49, 57, pw, pb_pin, PAWN, -1, KNIGHT)), expected_n_promo)
        self.assertEqual(int(_see_jit(pb, ob, WHITE, 49, 57, pw, pb_pin, PAWN, -1, QUEEN)), expected_q_promo)
        self.assertFalse(bool(_see_ge_jit(pb, ob, WHITE, 49, 57, 500, pw, pb_pin, PAWN, -1, KNIGHT)))
        self.assertTrue(bool(_see_ge_jit(pb, ob, WHITE, 49, 57, 500, pw, pb_pin, PAWN, -1, QUEEN)))

        # 4. Self-contained EP detection works even when caller passes victim_type=PAWN (0)
        # White Pe5(36), Qd1(3), Kg1(6); Black Pd5(35), Rd8(59), Kg8(62). exd6 e.p. uncovers Qd1 X-ray on d6(43)
        pb, ob, _ = parse_fen("3r2k1/8/8/3pP3/8/8/8/3Q2K1 w - d6 0 1")
        pw = get_pinned_pieces(pb, ob, 0)
        pb_pin = get_pinned_pieces(pb, ob, 1)
        self.assertEqual(int(_see_jit(pb, ob, WHITE, 36, 43, pw, pb_pin, PAWN, PAWN)), 100)
        self.assertTrue(bool(_see_ge_jit(pb, ob, WHITE, 36, 43, 100, pw, pb_pin, PAWN, PAWN)))

    def test_qsearch_delta_pruning_known_loss_guard_and_lazy_attacker(self):
        search = (ROOT / 'chess_engine/classical/search.py').read_text(encoding='utf-8')
        loss_gate = search.index('if not is_loss(best_eval):')
        delta_gate = search.index('if ENABLE_DELTA_PRUNING and not is_loss(futility_base)', loss_gate)
        gives_check_call = search.index('gives_check = _qsearch_ordinary_move_gives_check_ptr(', delta_gate)
        see_gate = search.index('if ENABLE_SEE_IN_QUIESCENCE and move != qs_tt_move:', gives_check_call)

        self.assertIn('qs_att_type)', search[gives_check_call:see_gate])
        self.assertIn('if qs_att_type < 0:', search[see_gate:see_gate + 350])

    def test_history_gravity_and_quiet_promotion_guards(self):
        constants = (ROOT / 'chess_engine/classical/constants.py').read_text(encoding='utf-8')
        heuristics = (ROOT / 'chess_engine/classical/search_heuristics.py').read_text(encoding='utf-8')
        search = (ROOT / 'chess_engine/classical/search.py').read_text(encoding='utf-8')

        # Step 1 rollback invariants
        self.assertIn('GOOD_QUIET_THRESHOLD = -1200', constants)
        bad_quiets = search.index('elif mp_stage == STAGE_BAD_QUIETS:')
        bad_quiets_end = search.index('return NO_MOVE', bad_quiets)
        self.assertNotIn('for j in range(current_idx + 1, quiets_end):', search[bad_quiets:bad_quiets_end])

        # Step 2: write-path trunc_div only; score_quiets hot path untouched
        score_quiets_idx = heuristics.index('def _score_quiets_raw(')
        self.assertIn('in_lph, lph_div = ply < LOW_PLY_HISTORY_SIZE, 1 + ply', heuristics[score_quiets_idx:])
        self.assertIn('LPH_ORDER_SCALE * lph_p[move & LOW_PLY_HISTORY_MASK] // lph_div', heuristics[score_quiets_idx:])
        self.assertNotIn('trunc_div(', heuristics[score_quiets_idx:])

        # Step 3: < 64 quiet buffer cap, quiet promotion guards, LPH trunc_div
        self.assertIn('if quiet_moves_tried_count < 64:', search)
        refute_idx = search.index('# --- Refutation Penalty ---')
        cap_bonus_idx = search.index('# --- Best Move Capture History Bonus ---', refute_idx)
        self.assertIn('get_special_move_flag(parent_move) != SPECIAL_MOVE_FLAG_PROMOTION', search[refute_idx:cap_bonus_idx])

        corr_idx = search.index('# --- Update Correction History ---')
        corr_end = search.index('tt_score = max_eval', corr_idx)
        self.assertIn('move_flag == SPECIAL_MOVE_FLAG_PROMOTION', search[corr_idx:corr_end])
        self.assertIn('if not is_capture_or_promo and (max_eval > static_score) == has_best_move:', search[corr_idx:corr_end])
        self.assertIn('trunc_div(curr * abs(clamped), LOW_PLY_HISTORY_MAX)', heuristics[:score_quiets_idx])
        self.assertEqual(search.count('update_low_ply_history('), 2)

    def test_repetition_stockfish_alignment_contracts(self):
        import numpy as np
        from chess_engine.classical.constants import NO_MOVE
        from chess_engine.classical.engine_types import SearchContext
        from chess_engine.classical.search_heuristics import _is_repetition_jit
        from chess_engine.classical.transposition_table import numba_tt_entry_type

        for path_str in ('chess_engine/classical/search_heuristics.py', 'chess_engine/nnue/search.py'):
            src = (ROOT / path_str).read_text(encoding='utf-8')
            self.assertIn('def _is_repetition_jit(', src)

        for path_str in ('chess_engine/classical/search.py', 'chess_engine/nnue/search.py'):
            src = (ROOT / path_str).read_text(encoding='utf-8')
            self.assertIn('_is_repetition_raw(' if 'classical' in path_str else '_is_repetition_jit(', src)
            self.assertIn('if ply > 0:', src)
            self.assertIn('halfmove_clock_qs >= FIFTY_MOVE_RULE_LIMIT', src)
            self.assertIn('start_offset = count - limit', src)
            self.assertIn('game_history_list[start_offset + i]', src)

        import ast
        assistant_src = (ROOT / 'assistant.py').read_text(encoding='utf-8')
        assistant_tree = ast.parse(assistant_src)
        for node in ast.walk(assistant_tree):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
                self.assertFalse(
                    node.func.attr.startswith('can_claim_'),
                    f"Unexpected lookahead claim call {node.func.attr} in assistant.py",
                )
                for kw in node.keywords:
                    if kw.arg == 'claim_draw' and isinstance(kw.value, ast.Constant):
                        self.assertFalse(
                            kw.value.value,
                            "Unexpected claim_draw=True call in assistant.py",
                        )
        self.assertIn('def _get_actual_game_over_outcome(', assistant_src)

        ctx = SearchContext(
            np.zeros(4, dtype=numba_tt_entry_type),
            np.zeros(256, dtype=np.uint16),
            np.zeros((128, 128), dtype=np.uint16),
            np.zeros((12, 64), dtype=np.int32),
            np.zeros((64, 64), dtype=np.int32),
            np.zeros((5, 12, 64, 12, 64), dtype=np.int16),
            np.zeros((12, 64, 6), dtype=np.int32),
            np.zeros((8192, 12, 64), dtype=np.int16),
            np.zeros(16384, dtype=np.int16),
            np.zeros(16384, dtype=np.int16),
            np.zeros(16384, dtype=np.int16),
            np.zeros(16384, dtype=np.int16),
        )

        P0, P1, P2, P3, PA, PB, PC, PD = [np.uint64(x) for x in (100, 101, 102, 103, 200, 201, 202, 203)]

        # 1. Pre-root 1st repetition (2 occurrences total): must NOT trigger draw at ply 1 or ply 2
        ctx.game_history[:5] = [P0, P1, P2, P3, P0]
        ctx.game_history_count = np.int32(5)
        ctx.move_stack[:8] = np.uint16(123)
        ctx.ply_path_stack[:5] = [P0, P1, P2, PA, P0]
        self.assertFalse(bool(_is_repetition_jit(P1, np.int32(5), np.int32(1), ctx)))
        self.assertFalse(bool(_is_repetition_jit(P2, np.int32(6), np.int32(2), ctx)))

        # 2. Root + pre-root 3-fold repetition (3 occurrences total): DOES trigger draw
        # At ply 4, key P0 matches ply_path_stack[0] AND game_history[0]
        self.assertTrue(bool(_is_repetition_jit(P0, np.int32(8), np.int32(4), ctx)))

        # Returning to root P0 without earlier pre-root occurrence (only 2 total): NOT draw
        ctx.game_history[:5] = [PA, PB, PC, PD, P0]
        self.assertFalse(bool(_is_repetition_jit(P0, np.int32(8), np.int32(4), ctx)))

        # Two prior hits purely in game_history (indices 1 and 3 share ply=1 side-to-move):
        # 3rd occurrence at ply 1 DOES trigger draw
        ctx.game_history[:5] = [P2, P1, P3, P1, P0]
        ctx.ply_path_stack[:2] = [P0, P1]
        self.assertTrue(bool(_is_repetition_jit(P1, np.int32(5), np.int32(1), ctx)))

        # 3. Strictly internal search-tree 2-fold (i > 0): DOES trigger draw
        ctx.game_history[:2] = [PA, P0]
        ctx.game_history_count = np.int32(2)
        ctx.move_stack[:8] = np.uint16(123)
        ctx.ply_path_stack[:6] = [P0, PA, PB, PC, PD, PA]
        self.assertTrue(bool(_is_repetition_jit(PA, np.int32(5), np.int32(5), ctx)))

        # 4. Null-move barrier (NO_MOVE) stops repetition scan
        ctx.move_stack[2] = NO_MOVE
        self.assertFalse(bool(_is_repetition_jit(PA, np.int32(5), np.int32(5), ctx)))

        ctx.game_history[:5] = [P2, P1, P3, P1, P0]
        ctx.game_history_count = np.int32(5)
        ctx.move_stack[:8] = np.uint16(123)
        ctx.move_stack[0] = NO_MOVE
        ctx.ply_path_stack[:2] = [P0, P1]
        self.assertFalse(bool(_is_repetition_jit(P1, np.int32(5), np.int32(1), ctx)))

        # 5. halfmove_clock limits pre-root scan
        ctx.move_stack[:8] = np.uint16(123)
        ctx.game_history[:5] = [P0, P1, P2, P3, P0]
        ctx.ply_path_stack[:5] = [P0, P1, P2, P3, P0]
        # At ply 4 with hmc=6, hist_to_check=2 checks only back to index 2 (not index 0) -> False
        self.assertFalse(bool(_is_repetition_jit(P0, np.int32(6), np.int32(4), ctx)))

    def test_probe_tt_best_move_avoids_pure_python_record_boxing(self):
        import numpy as np
        from chess_engine.classical.constants import NO_MOVE
        from chess_engine.classical.transposition_table import (
            TT_FLAG_EXACT,
            TT_FLAG_NONE,
            create_transposition_table,
            probe_tt_best_move,
            store_tt,
        )
        from chess_engine.nnue.transposition_table import (
            create_transposition_table as create_nnue_tt,
            probe_tt_best_move as nnue_probe_tt_best_move,
            store_tt as nnue_store_tt,
        )

        for create_fn, probe_fn, store_fn in (
            (create_transposition_table, probe_tt_best_move, store_tt),
            (create_nnue_tt, nnue_probe_tt_best_move, nnue_store_tt),
        ):
            tt = create_fn(1)
            for key in (0, 123456789, 0x123456789ABCDEF0):
                flag, bm = probe_fn(tt, np.uint64(key))
                self.assertEqual((int(flag), int(bm)), (int(TT_FLAG_NONE), int(NO_MOVE)))
            tiny = np.zeros(2, dtype=tt.dtype)
            self.assertEqual(
                tuple(int(x) for x in probe_fn(tiny, np.uint64(42))),
                (int(TT_FLAG_NONE), int(NO_MOVE)),
            )
            hit_key = np.uint64(0x123456789ABCDEF0)
            store_fn(tt, hit_key, 4, 42, 40, TT_FLAG_EXACT, 777, 1, True)
            flag, bm = probe_fn(tt, hit_key)
            self.assertEqual((int(flag), int(bm)), (int(TT_FLAG_EXACT), 777))

        # Classical-only edge cases: raw Python uint64-range int, 0xFFFFFFFFFFFFFFFF, len=0 TT, TT_FLAG_NONE guard
        c_tt = create_transposition_table(1)
        for edge_key in (np.uint64(0xFFFFFFFFFFFFFFFF), 0xFFFFFFFFFFFFFFFF):
            flag, bm = probe_tt_best_move(c_tt, edge_key)
            self.assertEqual((int(flag), int(bm)), (int(TT_FLAG_NONE), int(NO_MOVE)))
        empty_tt = np.zeros(0, dtype=c_tt.dtype)
        flag, bm = probe_tt_best_move(empty_tt, np.uint64(0))
        self.assertEqual((int(flag), int(bm)), (int(TT_FLAG_NONE), int(NO_MOVE)))
        zero_low_key = np.uint64(0x1234567800000000)
        store_tt(c_tt, zero_low_key, 4, 42, 40, TT_FLAG_EXACT, 777, 1, True)
        c_tt['key'] = np.uint32(0)
        c_tt['flag'] = np.uint8(TT_FLAG_NONE)
        flag, bm = probe_tt_best_move(c_tt, zero_low_key)
        self.assertEqual(int(flag), int(TT_FLAG_NONE))
        self.assertEqual(int(bm), 777)

        for filename in ('chess_engine/classical/search.py', 'chess_engine/nnue/search.py'):
            source = (ROOT / filename).read_text(encoding='utf-8')
            self.assertIn('probe_tt_best_move(transposition_table, _id_tt_key)', source)
            self.assertNotIn('probe_tt(transposition_table, _id_tt_key)', source)

    def test_pawn_table_resets_clear_king_squares(self):
        import numpy as np
        from chess_engine.classical.fen_parser import parse_fen
        from chess_engine.classical.pawns import (
            evaluate_pawn_structure,
            evaluate_pawn_structure_cached,
        )
        from tools.match_core import _reset_context
        from tune_eval_match.inprocess_match import make_search_context, reset_ctx_tables

        main_src = (ROOT / 'main.py').read_text(encoding='utf-8')
        ucinewgame_start = main_src.index('elif command == "ucinewgame":')
        next_cmd = main_src.index('elif command == "position":', ucinewgame_start)
        ucinewgame_block = main_src[ucinewgame_start:next_cmd]
        self.assertIn('clear_transposition_table(transposition_table)', ucinewgame_block)
        self.assertIn(
            'global_search_context.pawn_table_keys.fill(np.uint64(0xFFFFFFFFFFFFFFFF))',
            ucinewgame_block,
        )
        self.assertIn('global_search_context.pawn_table_w_king_sq.fill(-1)', ucinewgame_block)
        self.assertIn('global_search_context.pawn_table_b_king_sq.fill(-1)', ucinewgame_block)

        sentinel_key = np.uint64(0xFFFFFFFFFFFFFFFF)
        adv_idx = int(sentinel_key & np.uint64(0x3FFFF))
        pb_adv, _, gs_adv = parse_fen('r3k2r/ppp2ppp/8/8/8/8/PPP2PPP/R3K2R w KQkq - 0 1')
        ctx = make_search_context(tt_mb=1)
        expected_tuple = tuple(
            int(x) for x in evaluate_pawn_structure(pb_adv, np.uint8(gs_adv[1]), ctx.eval_weights)
        )
        self.assertTrue(np.all(ctx.pawn_table_keys == sentinel_key))
        self.assertTrue(np.all(ctx.pawn_table_w_king_sq == -1))
        self.assertTrue(np.all(ctx.pawn_table_b_king_sq == -1))

        for label, reset_fn in (
            ('reset_ctx_tables', reset_ctx_tables),
            ('_reset_context', _reset_context),
        ):
            with self.subTest(reset_fn=label):
                ctx.pawn_table_keys[:] = np.uint64(0x123456789ABCDEF0)
                ctx.pawn_table_w_king_sq[:] = 4
                ctx.pawn_table_b_king_sq[:] = 60
                ctx.pawn_table_mg[adv_idx] = np.int32(9999)
                ctx.pawn_table_w_shield_mg[adv_idx] = np.int32(777)
                reset_fn(ctx)
                self.assertTrue(np.all(ctx.pawn_table_keys == sentinel_key))
                self.assertTrue(np.all(ctx.pawn_table_w_king_sq == -1))
                self.assertTrue(np.all(ctx.pawn_table_b_king_sq == -1))

                # Ensure 0xFFFFFFFFFFFFFFFF pawn key cannot falsely match stale slot values post-reset
                actual_tuple = tuple(
                    int(x) for x in evaluate_pawn_structure_cached(pb_adv, sentinel_key, np.uint8(gs_adv[1]), ctx)
                )
                self.assertEqual(actual_tuple, expected_tuple)
                self.assertEqual(int(ctx.pawn_table_w_king_sq[adv_idx]), 4)
                self.assertEqual(int(ctx.pawn_table_b_king_sq[adv_idx]), 60)
                self.assertNotEqual(int(ctx.pawn_table_mg[adv_idx]), 9999)

    def test_step14_15_lmr_depth_fp_no_depth_cap_and_skip_quiets(self):
        constants = (ROOT / 'chess_engine/classical/constants.py').read_text(encoding='utf-8')
        search = (ROOT / 'chess_engine/classical/search.py').read_text(encoding='utf-8')
        self.assertIn('FP_MAX_LMR_DEPTH = 12', constants)

        prune_quiet_start = search.index('def _prune_shallow_quiet_noncheck_jit(')
        prune_quiet_end = search.index('def _compute_lmr_reduction_jit(', prune_quiet_start)
        prune_quiet_src = search[prune_quiet_start:prune_quiet_end]
        self.assertIn('if lmr_d < FP_MAX_LMR_DEPTH and tt_refined_eval != -INFINITY:', prune_quiet_src)
        self.assertNotIn('FP_MAX_DEPTH', prune_quiet_src)

        raw_start = search.index('def _search_raw(')
        raw_end = search.index('def _search(', raw_start)
        raw_src = search[raw_start:raw_end]
        self.assertNotIn('PRUNING_SHALLOW_DEPTH', raw_src)
        self.assertNotIn('FP_MAX_DEPTH', raw_src)
        self.assertIn('if not skip_quiets:', raw_src)
        self.assertIn('if skip_quiets:', raw_src)
        self.assertIn('skip_quiets = True', raw_src)

    def test_track2b5_convective_rfp_alignment(self):
        constants = (ROOT / 'chess_engine/classical/constants.py').read_text(encoding='utf-8')
        search = (ROOT / 'chess_engine/classical/search.py').read_text(encoding='utf-8')
        self.assertIn('RFP_MAX_DEPTH = 16', constants)
        self.assertIn('RFP_BASE_MULT = 150', constants)
        self.assertIn('RFP_NO_TT_PENALTY = -20', constants)
        self.assertIn('RFP_SCORE_BETA_WEIGHT = 412', constants)

        preloop_start = search.index('def _search_preloop_prune_raw(')
        preloop_end = search.index('def _search_lmr_research_raw(', preloop_start)
        preloop_src = search[preloop_start:preloop_end]
        self.assertIn('max(0, depth - (1 if improving else 0))', preloop_src)

    def test_wave4_14_step15_dynamic_lmr_depth(self):
        constants = (ROOT / 'chess_engine/classical/constants.py').read_text(encoding='utf-8')
        search = (ROOT / 'chess_engine/classical/search.py').read_text(encoding='utf-8')
        self.assertIn('STEP15_TTPV_REDUCTION = 929', constants)

        cap_start = search.index('def _prune_shallow_capture_jit(')
        cap_end = search.index('def _prune_shallow_quiet_noncheck_jit(', cap_start)
        self.assertIn('STEP15_TTPV_REDUCTION', search[cap_start:cap_end])

        quiet_start = search.index('def _prune_shallow_quiet_noncheck_jit(')
        quiet_end = search.index('def _compute_lmr_reduction_jit(', quiet_start)
        quiet_src = search[quiet_start:quiet_end]
        self.assertIn('depth >= 1', quiet_src)
        self.assertIn('STEP15_TTPV_REDUCTION', quiet_src)
        self.assertIn('lmr_d_see = lmr_d if lmr_d > 0 else 0', quiet_src)

        raw_start = search.index('def _search_raw(')
        raw_end = search.index('def _search(', raw_start)
        self.assertNotIn('fp_fast_active', search[raw_start:raw_end])

    def test_wave4_15_lazy_pawn_aging_and_low_latency(self):
        import time
        import numpy as np
        from chess_engine.classical.constants import CORRECTION_COLOR_SIZE, CORRECTION_HISTORY_SIZE, MAX_PLY, PAWN_KEY_INDEX, PAWN_HISTORY_MASK
        from chess_engine.classical.engine_types import PAWN_HIST_UNINIT, RP_PAWN_BG, SearchContext, create_default_search_context
        from chess_engine.classical.fen_parser import parse_fen
        from chess_engine.classical.search import _age_history_tables_jit, iterative_deepening_search
        from chess_engine.classical.transposition_table import create_transposition_table

        # 1. Clean dirty-bucket aging eviction back to clean sentinel
        ctx_clean = create_default_search_context(tt_mb=1)
        self.assertEqual(int(ctx_clean.pawn_dirty.sum()), 0)
        self.assertEqual(int(ctx_clean.raw_ptrs[RP_PAWN_BG]), -1238)
        ctx_clean.pawn_history[42, 1, 18] = -2  # decays to -1, then 0; meanwhile bg decays toward 0
        ctx_clean.pawn_dirty[42] = 1
        for _ in range(12):
            _age_history_tables_jit(ctx_clean)
        self.assertEqual(int(ctx_clean.raw_ptrs[RP_PAWN_BG]), 0)
        self.assertEqual(int(ctx_clean.pawn_dirty[42]), 0)

        # 2. Strict bit-exactness across 15 consecutive searches (sentinel -32768 vs eager -1238)
        ctx_lazy = create_default_search_context(tt_mb=1)
        ctx_eager = SearchContext(
            create_transposition_table(1),
            np.zeros(MAX_PLY * 2, dtype=np.uint16), np.zeros((MAX_PLY, MAX_PLY), dtype=np.uint16),
            np.zeros((12, 64), dtype=np.int32), np.zeros((64, 64), dtype=np.int32),
            np.zeros((5, 12, 64, 12, 64), dtype=np.int16), np.zeros((12, 64, 6), dtype=np.int32),
            np.full((8192, 12, 64), -1238, dtype=np.int16),
            np.zeros(CORRECTION_COLOR_SIZE, dtype=np.int16), np.zeros(CORRECTION_COLOR_SIZE, dtype=np.int16),
            np.zeros(CORRECTION_HISTORY_SIZE, dtype=np.int16), np.zeros(CORRECTION_HISTORY_SIZE, dtype=np.int16),
        )
        pb, ob, gs = parse_fen("r1bq1rk1/ppp2ppp/2np1n2/8/1bPNP3/2NB4/PPQ2PPP/R1B1K2R w KQ - 0 1")
        iterative_deepening_search(pb, ob, gs, 2, {"optimum_time": 0, "maximum_time": 0}, ctx_lazy, verbose=False)
        iterative_deepening_search(pb, ob, gs, 2, {"optimum_time": 0, "maximum_time": 0}, ctx_eager, verbose=False)
        ctx_lazy = create_default_search_context(tt_mb=1)
        ctx_eager = SearchContext(
            create_transposition_table(1),
            np.zeros(MAX_PLY * 2, dtype=np.uint16), np.zeros((MAX_PLY, MAX_PLY), dtype=np.uint16),
            np.zeros((12, 64), dtype=np.int32), np.zeros((64, 64), dtype=np.int32),
            np.zeros((5, 12, 64, 12, 64), dtype=np.int16), np.zeros((12, 64, 6), dtype=np.int32),
            np.full((8192, 12, 64), -1238, dtype=np.int16),
            np.zeros(CORRECTION_COLOR_SIZE, dtype=np.int16), np.zeros(CORRECTION_COLOR_SIZE, dtype=np.int16),
            np.zeros(CORRECTION_HISTORY_SIZE, dtype=np.int16), np.zeros(CORRECTION_HISTORY_SIZE, dtype=np.int16),
        )
        for step in range(15):
            r_lazy = iterative_deepening_search(pb, ob, gs, 5, {"optimum_time": 0, "maximum_time": 0}, ctx_lazy, tt_generation=step, verbose=False)
            r_eager = iterative_deepening_search(pb, ob, gs, 5, {"optimum_time": 0, "maximum_time": 0}, ctx_eager, tt_generation=step, verbose=False)
            self.assertEqual((int(r_lazy[0]), int(r_lazy[1]), int(r_lazy[2]), int(r_lazy[3])), (int(r_eager[0]), int(r_eager[1]), int(r_eager[2]), int(r_eager[3])))
            self.assertEqual(int(PAWN_HIST_UNINIT), -32768)
            pk = int(gs[PAWN_KEY_INDEX] & PAWN_HISTORY_MASK)
            self.assertLess(int(ctx_lazy.pawn_dirty.sum()), 8192)
            _ = pk

        # 3. Short timed search & depth=1 must exit without timer stall
        t0 = time.perf_counter()
        iterative_deepening_search(pb, ob, gs, 1, {"optimum_time": 5, "maximum_time": 10}, ctx_lazy, verbose=False)
        self.assertLess((time.perf_counter() - t0) * 1000.0, 20.0)

    def test_wave4_18_move1_cut_node_propagation(self):
        """Non-PV Move-1 child must negate cut_node (Cut<->All alternation), matching SF19 Step 19."""
        import chess
        import inspect
        import numpy as np
        from chess_engine.classical.engine_types import create_default_search_context
        from chess_engine.classical.fen_parser import parse_fen
        from chess_engine.classical.search import _search, _search_raw
        from chess_engine.classical.move import move_to_uci

        src = inspect.getsource(_search_raw)
        self.assertIn("_b_false() if is_pv else (not cut_node)", src)

        fens = (
            "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
            "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
        )
        for fen in fens:
            board = chess.Board(fen)
            legal_ucis = {m.uci() for m in board.legal_moves}
            for is_pv in (True, False):
                for cut_node in (False, True):
                    ctx = create_default_search_context(tt_mb=1)
                    pb, ob, gs = parse_fen(fen)
                    sc, mv, nodes, qnodes, _ = _search(
                        pb, ob, gs, np.int32(6), np.int32(-30000), np.int32(30000),
                        ctx, np.int32(0), np.uint16(0), is_pv, cut_node,
                    )
                    self.assertIn(move_to_uci(int(mv)), legal_ucis)
                    self.assertGreater(int(nodes) + int(qnodes), 0)
                    self.assertLess(abs(int(sc)), 30000)


if __name__ == '__main__':
    unittest.main()


