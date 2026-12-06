import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


class TestSearchCoreContracts(unittest.TestCase):
    def test_diagnostics_are_opt_in(self):
        engine_types = (ROOT / 'chess_engine/classical/engine_types.py').read_text(encoding='utf-8')
        search = (ROOT / 'chess_engine/classical/search.py').read_text(encoding='utf-8')

        self.assertIn('continuation_correction_history=None, enable_diagnostics=False', engine_types)
        self.assertIn("('diag_enabled', numba.boolean)", engine_types)
        self.assertIn('if search_context.diag_enabled:', search)
        self.assertIn('def _diag_add(', search)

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
        scorer = heuristics.index('def score_captures_with_tt_lazy(')
        next_scorer = heuristics.index('def score_quiets(', scorer)
        body = heuristics[scorer:next_scorer]

        self.assertIn('QS_EVASION_CAPTURE_BUCKET = 20000', constants)
        self.assertIn('QS_EVASION_QUIET_CLAMP = 5000', constants)
        self.assertIn('base_score = get_quiet_stat_score(', body)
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
        protected = search.index('_diag_add(search_context, DIAG_Q_CHECK_PROTECT)', delta)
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
        scorer = search.index('score_captures_with_tt_lazy(')
        geometry = search.index('# Baseline qsearch legality geometry', scorer)
        selection = search.index('# Lazy Selection Sort: find the best remaining move', geometry)
        double_check = search.index('qs_checker_count > 1', selection)
        make_move = search.index('unmake_info = make_move(', double_check)

        self.assertLess(scorer, geometry)
        self.assertLess(geometry, selection)
        self.assertIn('SQUARES_BETWEEN[our_king_sq_qs, qs_checker_sq]', search[geometry:selection])
        self.assertLess(double_check, make_move)

    def test_qsearch_evasion_prefilter_is_shadow_only(self):
        search = (ROOT / 'chess_engine/classical/search.py').read_text(encoding='utf-8')
        shadow = search.index('# P0 shadow diagnostics')
        scorer = search.index('score_captures_with_tt_lazy(', shadow)
        body = search[shadow:scorer]

        self.assertIn('if is_currently_in_check and search_context.diag_enabled:', body)
        self.assertIn('_classify_main_in_check_move(', body)
        self.assertIn('DIAG_Q_EVASION_PREFILTER', body)
        self.assertNotIn('moves[compacted_move_count]', search)
        self.assertNotIn('move_count = compacted_move_count', search)

    def test_main_quiet_checks_use_check_see_route(self):
        search = (ROOT / 'chess_engine/classical/search.py').read_text(encoding='utf-8')
        shallow = search.index('# --- NEW: Shallow Depth Pruning')
        check_route = search.index('if pre_move_gives_check:', shallow)
        make_move = search.index('# --- Make the move ---', check_route)

        self.assertIn('TUNE_SEE_CAP_MARGIN', search[check_route:make_move])
        self.assertIn('DIAG_MAIN_CHECK_SEE_ROUTE', search[check_route:make_move])

    def test_main_quiet_scorer_reuses_geometry(self):
        search = (ROOT / 'chess_engine/classical/search.py').read_text(encoding='utf-8')
        heuristics = (ROOT / 'chess_engine/classical/search_heuristics.py').read_text(encoding='utf-8')
        call = search[search.index('score_quiets('):search.index('search_return_type =', search.index('score_quiets('))]
        scorer_start = heuristics.index('def score_quiets(')
        scorer_end = heuristics.index('def compute_lmr_reduction_1024(', scorer_start)
        scorer = heuristics[scorer_start:scorer_end]

        self.assertIn('check_sq_knight', call)
        self.assertIn('check_sq_computed = (', scorer)
        self.assertIn('get_bishop_attacks(enemy_king_sq, all_occ)', scorer)
        self.assertIn('get_rook_attacks(enemy_king_sq, all_occ)', scorer)
        self.assertIn('DIAG_MAIN_SCORE_GEOMETRY_REBUILD', scorer)

    def test_p1_legality_prefilter_is_shadow_only(self):
        search = (ROOT / 'chess_engine/classical/search.py').read_text(encoding='utf-8')
        move_loop = search.index('# --- Pre-move checks for extensions and move type ---')
        shadow = search.index('# P1 shadow diagnostics', move_loop)
        shallow = search.index('# --- NEW: Shallow Depth Pruning', shadow)
        legality = search.index('# --- Pre-make Legality Fast Path', shallow)

        shadow_body = search[shadow:shallow]
        self.assertIn('if search_context.diag_enabled:', shadow_body)
        self.assertIn('DIAG_MAIN_QUIET_PRE_PIN_ILLEGAL', shadow_body)
        self.assertIn('DIAG_MAIN_QUIET_PRE_KING_ILLEGAL', shadow_body)
        self.assertNotIn('continue', shadow_body)
        self.assertLess(shallow, legality)

    def test_aspiration_diagnostics_are_depth_indexed_and_opt_in(self):
        constants = (ROOT / 'chess_engine/classical/constants.py').read_text(encoding='utf-8')
        search = (ROOT / 'chess_engine/classical/search.py').read_text(encoding='utf-8')

        self.assertIn('DIAG_ASPIRATION_DEPTH_SLOTS = MAX_PLY + 1', constants)
        self.assertIn('DIAG_ASPIRATION_FAIL_LOW_BASE', constants)
        self.assertIn('DIAG_ASPIRATION_FAIL_HIGH_BASE', constants)
        self.assertIn('DIAG_ASPIRATION_WASTED_NODES_BASE', constants)
        self.assertIn('ASPIRATION_WINDOW_BASE = 14', constants)
        self.assertIn('aspiration_depth_slot = min(', search)
        self.assertIn('DIAG_ASPIRATION_ITERATIONS_BASE + aspiration_depth_slot', search)
        self.assertIn('DIAG_ASPIRATION_WASTED_NODES_BASE + aspiration_depth_slot', search)
        self.assertIn('def _collect_aspiration_diag(', search)
        self.assertIn('"aspiration_by_depth": by_depth', search)

    def test_p3_deep_cost_diagnostics_are_opt_in_and_semantics_preserving(self):
        constants = (ROOT / 'chess_engine/classical/constants.py').read_text(encoding='utf-8')
        search = (ROOT / 'chess_engine/classical/search.py').read_text(encoding='utf-8')
        bench = (ROOT / 'tools/hist_diag_bench.py').read_text(encoding='utf-8')

        self.assertIn('DIAG_Q_CAP_NONCHECK', constants)
        self.assertIn('DIAG_Q_CAP_CHECK', constants)
        self.assertIn('DIAG_Q_CAP_FORCING_MOVES', constants)
        self.assertIn('DIAG_MAIN_IN_CHECK_PRE_ILLEGAL', constants)
        self.assertIn('DIAG_TT_VERIFY_TRY', constants)
        self.assertIn('DIAG_TT_VERIFY_SAVED_CUT', constants)
        self.assertIn('_classify_main_in_check_move(', search)
        self.assertIn('DIAG_Q_CAP_FORCING', search)
        self.assertIn('DIAG_MAIN_IN_CHECK_FALLBACK', search)
        self.assertIn('DIAG_TT_VERIFY_SKIP', search)
        # P3 must remain a measurement-only pass: the legacy TT cutoff and
        # qsearch cap returns are still present after their counters.
        self.assertIn('if run_cutoff:', search)
        self.assertIn('if q_ply >= MAX_QUIESCENCE_DEPTH * 2:', search)
        self.assertIn('if q_ply >= MAX_QUIESCENCE_DEPTH:', search)
        self.assertIn('"tt_verify_reject_pct"', search)
        self.assertIn('"q_cap_forcing_pct"', search)
        self.assertIn('"tt_verify_saved_cut_pct"', bench)

    def test_main_in_check_prefilter_is_shadow_only(self):
        search = (ROOT / 'chess_engine/classical/search.py').read_text(encoding='utf-8')
        picker = search.index('def get_next_move(')
        captures = search.index('if is_in_check and search_context.diag_enabled:', picker)
        capture_score = search.index('score_captures_lazy(', captures)
        quiets = search.index('if is_in_check and search_context.diag_enabled:', capture_score)
        quiet_score = search.index('score_quiets(', quiets)
        call = search.index('main_checker_count_s,', quiet_score)

        self.assertIn('_classify_and_diag_main_in_check_move(', search[captures:capture_score])
        self.assertIn('_classify_and_diag_main_in_check_move(', search[quiets:quiet_score])
        self.assertNotIn('compacted_captures', search)
        self.assertNotIn('compacted_quiets', search)
        self.assertLess(captures, capture_score)
        self.assertLess(quiets, quiet_score)
        self.assertIn('main_evasion_targets_s', search[call:call + 120])

    def test_p4_diagnostics_are_shadow_only_after_production_ab(self):
        constants = (ROOT / 'chess_engine/classical/constants.py').read_text(encoding='utf-8')
        search = (ROOT / 'chess_engine/classical/search.py').read_text(encoding='utf-8')
        heuristics = (ROOT / 'chess_engine/classical/search_heuristics.py').read_text(encoding='utf-8')
        bench = (ROOT / 'tools/hist_diag_bench.py').read_text(encoding='utf-8')

        self.assertIn('DIAG_ORDER_TRY_BASE', constants)
        self.assertIn('DIAG_ORDER_CUT_BASE', constants)
        self.assertIn('DIAG_LMR_RESEARCH_REJECT', constants)
        self.assertIn('DIAG_POST_LMR_BONUS_SAMPLE', constants)
        self.assertIn('DIAG_POST_LMR_MALUS_SAMPLE', constants)

        lmr_start = search.index('# --- 1024-scale LMR (Phase B) ---')
        lmr_end = search.index('unmake_move(piece_bbs, occupancy_bbs, game_state, move, unmake_info)', lmr_start)
        lmr_body = search[lmr_start:lmr_end]
        self.assertIn('if search_context.diag_enabled:', lmr_body)
        self.assertIn('DIAG_LMR_RESEARCH_KEEP', lmr_body)
        self.assertIn('DIAG_LMR_RESEARCH_REJECT', lmr_body)
        self.assertIn('DIAG_POST_LMR_BONUS_SAMPLE', lmr_body)
        self.assertIn('DIAG_POST_LMR_MALUS_SAMPLE', lmr_body)
        self.assertNotIn('update_continuation_histories_for_move(', lmr_body)
        lmr_stat_start = heuristics.index('def get_lmr_stat_score(')
        lmr_stat_end = heuristics.index('def partial_insertion_sort_moves(', lmr_stat_start)
        self.assertNotIn('butterfly_history', heuristics[lmr_stat_start:lmr_stat_end])

        cutoff = search.index('if alpha >= beta:', lmr_end)
        history_update = search.index('# Phase 1a: linear bonus/malus', cutoff)
        self.assertIn('DIAG_ORDER_CUT_BASE + diag_picker_source_s', search[cutoff:history_update])
        self.assertIn('"lmr_research_reject_pct"', search)
        self.assertIn('"post_lmr_bonus_sample"', search)
        self.assertIn('"order_good_quiet_cut_pct"', bench)
        self.assertIn('"post_lmr_malus_sample"', bench)
        self.assertIn('"order_source_cut_coverage_pct"', bench)
        self.assertIn('mean(num) / mean(den)', bench)

        self.assertIn('DIAG_HP_CONT_COALITION_DECISIVE', constants)
        self.assertIn('get_quiet_stat_components(', search)
        hp_start = search.index('# P5/P6 attribution:')
        hp_end = search.index('continue', hp_start)
        self.assertIn('if search_context.diag_enabled:', search[hp_start - 120:hp_end])
        self.assertNotIn('update_', search[hp_start:hp_end])
        self.assertIn('hist_prune_cont_coalition_decisive_pct', search)
        self.assertIn('HISTORY_PRUNE_CONT1_FLOOR = -4096', constants)
        prune_start = search.index('# --- Step 14b: History Pruning ---')
        prune_end = search.index('# --- Step 14c: Futility Pruning', prune_start)
        self.assertIn('HISTORY_PRUNE_CONT1_FLOOR,', search[prune_start:prune_end])
        self.assertIn('DIAG_HP_CONT1_CAP_RESCUE', search[prune_start:prune_end])
        scorer_start = heuristics.index('def score_quiets(')
        scorer_end = heuristics.index('def compute_lmr_reduction_1024(', scorer_start)
        self.assertNotIn('HISTORY_PRUNE_CONT1_FLOOR', heuristics[scorer_start:scorer_end])
        self.assertIn('--sequence-plies', bench)
        self.assertIn('--paired-cold', bench)
        self.assertIn('--keep-sequence-tt', bench)
        self.assertIn('def _search_sequence_seed(', bench)
        self.assertIn('game_history.append(int(g_state[4]))', bench)
        self.assertIn('make_move(p_bbs, o_bbs, g_state, best_move)', bench)
        self.assertIn('warm_ctx.transposition_table.fill(0)', bench)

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
        self.assertIn('not is_currently_in_check and not follow_pv', search)
        self.assertIn('can_prune_quiet = not pre_move_gives_check', search)
        self.assertIn('if is_giving_check_after_move:\n                        lmr = max(0, lmr - 1)', search)
        self.assertIn('ENABLE_ALPHA_RAISE_DEPTH_REDUCTION and ply > 0', search)
        self.assertIn('and not is_decisive(evaluation)', search)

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
        self.assertIn('if halfmove_clock >= FIFTY_MOVE_RULE_LIMIT or not has_sufficient_material(piece_bbs):', search)
        self.assertIn('if not _is_in_check_jit(piece_bbs, occupancy_bbs, game_state):', search)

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

        # 1. Capture Futility Pruning must pass runtime LMR table scale and not-improving slots
        cap_fp_start = search.index('# --- Stockfish 18 Step 14: Capture Futility Pruning (Pre-make) ---')
        cap_fp_end = search.index('# --- Capture SEE Pruning ---', cap_fp_start)
        cap_fp_body = search[cap_fp_start:cap_fp_end]
        self.assertIn('search_context.tune[TUNE_LMR_TABLE_SCALE]', cap_fp_body)
        self.assertIn('search_context.tune[TUNE_LMR_NOT_IMP]', cap_fp_body)

        # 2. ProbCut must be guarded against Root and PV nodes
        probcut_start = search.index('# Step 12. ProbCut')
        probcut_end = search.index('# --- TT-based ProbCut Shortcut', probcut_start)
        self.assertIn('not is_pv and ply > 0', search[probcut_start:probcut_end])

        # 3. _see_ge_jit supports victim_type == -2 sentinel for known-empty target squares
        self.assertIn('elif victim_type == -2:', see)
        quiet_see_start = search.index('# --- Step 14d: Quiet SEE Pruning ---')
        quiet_see_end = search.index('# --- Pre-make Legality Fast Path', quiet_see_start)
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
        delta_gate = search.index('if (ENABLE_DELTA_PRUNING and not is_loss(futility_base)', loss_gate)
        gives_check_call = search.index('gives_check = _qsearch_ordinary_move_gives_check(', delta_gate)
        see_gate = search.index('if ENABLE_SEE_IN_QUIESCENCE and move != qs_tt_move:', gives_check_call)

        self.assertIn('qs_att_type,', search[gives_check_call:see_gate])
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
        score_quiets_idx = heuristics.index('def score_quiets(')
        self.assertIn('score += LPH_ORDER_SCALE * lph_score // (1 + ply)', heuristics[score_quiets_idx:])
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
            self.assertIn('_is_repetition_jit(', src)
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
            int(x) for x in evaluate_pawn_structure(pb_adv, np.uint8(gs_adv[1]), ctx.eval_weights, True)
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


if __name__ == '__main__':
    unittest.main()


