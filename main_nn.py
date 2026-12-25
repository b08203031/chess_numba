"""UCI entrypoint for the modernized SCReLU NNUE engine (chess_engine.nnue)."""

import os
import random
import sys
import threading

import numpy as np

from chess_engine.nnue.board_operations import make_move
from chess_engine.nnue.constants import CORRECTION_COLOR_SIZE, CORRECTION_HISTORY_SIZE
from chess_engine.nnue.core import generate_legal_moves
from chess_engine.nnue.debug_utils import log_info
from chess_engine.nnue.engine_types import (
    PAWN_HIST_UNINIT,
    RP_PAWN_BG,
    SearchContext,
    bind_network_to_context,
    create_smp_helper_context,
    reset_search_context,
)
from chess_engine.nnue.fen_parser import parse_fen
from chess_engine.nnue.move import move_to_uci
from chess_engine.nnue.nnue_net import DEFAULT_WEIGHTS_PATH, get_active_network, load_active_network
from chess_engine.nnue.opening_book import OpeningBook
from chess_engine.nnue.search import iterative_deepening_search, warmup_search_jit
from chess_engine.nnue.time_manager import calculate_search_time
from chess_engine.nnue.transposition_table import (
    TT_SIZE_MB,
    clear_transposition_table,
    create_transposition_table,
)

MAX_PLY = 128

search_thread = None
global_search_context = None
global_tt_generation = 0
_search_jit_warmed = False


def uci_loop():
    """Main UCI loop with Hash, OwnBook, Threads (Lazy SMP), and hot-swappable EvalFile."""
    global search_thread, global_search_context, global_tt_generation, _search_jit_warmed

    active_net = get_active_network()
    transposition_table = create_transposition_table(TT_SIZE_MB)
    killer_moves = np.zeros(MAX_PLY * 2, dtype=np.uint16)
    history_table = np.zeros((12, 64), dtype=np.int32)
    butterfly_history = np.zeros((64, 64), dtype=np.int32)
    continuation_history = np.zeros((5, 12, 64, 12, 64), dtype=np.int16)
    capture_history = np.zeros((12, 64, 6), dtype=np.int32)
    pawn_history = np.full((8192, 12, 64), PAWN_HIST_UNINIT, dtype=np.int16)
    pawn_correction_history = np.zeros(CORRECTION_COLOR_SIZE, dtype=np.int16)
    minor_correction_history = np.zeros(CORRECTION_COLOR_SIZE, dtype=np.int16)
    non_pawn_correction_history_white = np.zeros(CORRECTION_HISTORY_SIZE, dtype=np.int16)
    non_pawn_correction_history_black = np.zeros(CORRECTION_HISTORY_SIZE, dtype=np.int16)
    continuation_correction_history = np.zeros((12, 64, 12, 64), dtype=np.int16)
    pv_table = np.zeros((MAX_PLY, MAX_PLY), dtype=np.uint16)

    global_search_context = SearchContext(
        transposition_table, killer_moves, pv_table, history_table,
        butterfly_history, continuation_history, capture_history, pawn_history,
        pawn_correction_history, minor_correction_history,
        non_pawn_correction_history_white, non_pawn_correction_history_black,
        continuation_correction_history,
        net=active_net,
    )

    script_dir = os.path.dirname(os.path.realpath(__file__))
    book_path = os.path.join(script_dir, "chess_engine", "polyglot.bin")
    opening_book = OpeningBook(book_path)
    if opening_book.book is None:
        opening_book = OpeningBook(os.path.join(script_dir, "polyglot.bin"))
    if opening_book.book is None:
        log_info("Opening book not found or failed to load.")
    else:
        log_info(f"Opening book loaded from {book_path}")

    board_state = None
    game_history = []
    own_book = True
    num_threads = 1
    multi_pv = 1
    eval_file_path = active_net.source_path or DEFAULT_WEIGHTS_PATH
    helper_search_contexts = []

    while True:
        try:
            line = input()
        except EOFError:
            break
        if not line:
            continue

        try:
            tokens = line.strip().split()
            if not tokens:
                continue
            command = tokens[0]

            if command == "uci":
                print("id name MyChessEngine-NNUE")
                print("id author YourName")
                print(f"option name Hash type spin default {TT_SIZE_MB} min 1 max 4096")
                print("option name OwnBook type check default true")
                print("option name Threads type spin default 1 min 1 max 64")
                print("option name MultiPV type spin default 1 min 1 max 256")
                print(f"option name EvalFile type string default {eval_file_path}")
                print("uciok", flush=True)
            elif command == "setoption":
                try:
                    name_idx = tokens.index("name")
                    value_idx = tokens.index("value")
                    opt_name = " ".join(tokens[name_idx + 1 : value_idx])
                    opt_val = " ".join(tokens[value_idx + 1 :])
                    opt_lower = opt_name.lower()
                    if opt_lower == "ownbook":
                        own_book = opt_val.lower() == "true"
                        print(f"info string OwnBook set to {own_book}", flush=True)
                    elif opt_lower == "multipv":
                        multi_pv = max(1, min(256, int(opt_val)))
                        print(f"info string MultiPV set to {multi_pv}", flush=True)
                    elif opt_lower == "hash":
                        hash_mb = max(1, min(4096, int(opt_val)))
                        transposition_table = create_transposition_table(hash_mb)
                        global_search_context = SearchContext(
                            transposition_table, killer_moves, pv_table, history_table,
                            butterfly_history, continuation_history, capture_history, pawn_history,
                            pawn_correction_history, minor_correction_history,
                            non_pawn_correction_history_white, non_pawn_correction_history_black,
                            continuation_correction_history,
                            pawn_dirty=global_search_context.pawn_dirty,
                            pawn_bg=int(global_search_context.raw_ptrs[RP_PAWN_BG]),
                            net=active_net,
                        )
                        helper_search_contexts = [
                            create_smp_helper_context(global_search_context)
                            for _ in range(max(0, num_threads - 1))
                        ]
                        print(f"info string Hash set to {hash_mb} MB", flush=True)
                    elif opt_lower == "threads":
                        num_threads = max(1, min(64, int(opt_val)))
                        needed_helpers = num_threads - 1
                        while len(helper_search_contexts) < needed_helpers:
                            helper_search_contexts.append(create_smp_helper_context(global_search_context))
                        if len(helper_search_contexts) > needed_helpers:
                            helper_search_contexts = helper_search_contexts[:needed_helpers]
                        print(f"info string Threads set to {num_threads}", flush=True)
                    elif opt_lower == "evalfile":
                        target_path = opt_val.strip()
                        if target_path and target_path != "<empty>":
                            active_net = load_active_network(target_path)
                            eval_file_path = active_net.source_path or target_path
                            bind_network_to_context(global_search_context, active_net)
                            for hc in helper_search_contexts:
                                bind_network_to_context(hc, active_net)
                            clear_transposition_table(transposition_table)
                            print(f"info string Loaded NNUE {active_net.summary()}", flush=True)
                except ValueError:
                    pass
            elif command == "isready":
                if not _search_jit_warmed:
                    log_info("Warming Numba NNUE search JIT (first isready)...")
                    try:
                        warmup_search_jit(search_context=global_search_context)
                        _search_jit_warmed = True
                        log_info("Numba NNUE search JIT warm-up complete.")
                    except Exception as exc:
                        log_info(f"Numba NNUE search JIT warm-up failed: {exc}")
                print("readyok", flush=True)
            elif command == "ucinewgame":
                clear_transposition_table(transposition_table)
                reset_search_context(global_search_context, reset_shared=True)
                for hc in helper_search_contexts:
                    reset_search_context(hc, reset_shared=False)
                game_history = []
                global_tt_generation = 0
            elif command == "position":
                has_base = "startpos" in tokens or "fen" in tokens or "kiwipete" in tokens
                if has_base:
                    game_history = []

                if "startpos" in tokens:
                    fen = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"
                    piece_bbs, occupancy_bbs, game_state = parse_fen(fen)
                    board_state = (piece_bbs, occupancy_bbs, game_state)
                    game_history.append(game_state[4])
                elif "kiwipete" in tokens:
                    fen = "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1"
                    piece_bbs, occupancy_bbs, game_state = parse_fen(fen)
                    board_state = (piece_bbs, occupancy_bbs, game_state)
                    game_history.append(game_state[4])
                elif "fen" in tokens:
                    fen_start_index = tokens.index("fen") + 1
                    if "moves" in tokens:
                        moves_idx = tokens.index("moves")
                        fen = " ".join(tokens[fen_start_index:moves_idx])
                    else:
                        fen = " ".join(tokens[fen_start_index:])
                    piece_bbs, occupancy_bbs, game_state = parse_fen(fen)
                    board_state = (piece_bbs, occupancy_bbs, game_state)
                    game_history.append(game_state[4])

                if "moves" in tokens:
                    if board_state is None:
                        log_info("Moves received without board state. Ignoring.")
                        continue
                    moves_start_index = tokens.index("moves") + 1
                    p_bbs, o_bbs, g_state = board_state
                    for move_uci in tokens[moves_start_index:]:
                        legal_moves = generate_legal_moves(p_bbs, o_bbs, g_state)
                        found_move = False
                        for legal_move in legal_moves:
                            if move_to_uci(legal_move) == move_uci:
                                make_move(p_bbs, o_bbs, g_state, legal_move)
                                game_history.append(g_state[4])
                                found_move = True
                                break
                        if not found_move:
                            log_info(f"Illegal move {move_uci} received. Ignoring.")
                            break
                    board_state = (p_bbs, o_bbs, g_state)
            elif command == "go":
                if not board_state:
                    log_info("No position set. Ignoring 'go' command.")
                    continue
                if global_search_context is not None:
                    global_search_context.stop_flag[0] = True
                if search_thread is not None and search_thread.is_alive():
                    search_thread.join()

                max_depth = 128
                time_config = {}
                if "infinite" in tokens:
                    time_config = {"optimum_time": 0, "maximum_time": 0}
                elif "movetime" in tokens:
                    movetime_ms = int(tokens[tokens.index("movetime") + 1])
                    time_config = {"optimum_time": movetime_ms, "maximum_time": movetime_ms}
                elif "depth" in tokens:
                    max_depth = int(tokens[tokens.index("depth") + 1])
                    time_config = {"optimum_time": 0, "maximum_time": 0}
                elif "nodes" in tokens:
                    max_nodes = int(tokens[tokens.index("nodes") + 1])
                    time_config = {"optimum_time": 0, "maximum_time": 0, "nodes_limit": max_nodes}
                else:
                    wtime_ms = int(tokens[tokens.index("wtime") + 1]) if "wtime" in tokens else 0
                    btime_ms = int(tokens[tokens.index("btime") + 1]) if "btime" in tokens else 0
                    winc_ms = int(tokens[tokens.index("winc") + 1]) if "winc" in tokens else 0
                    binc_ms = int(tokens[tokens.index("binc") + 1]) if "binc" in tokens else 0
                    movestogo = int(tokens[tokens.index("movestogo") + 1]) if "movestogo" in tokens else None
                    time_config = calculate_search_time(wtime_ms, btime_ms, winc_ms, binc_ms, movestogo, board_state[2][0])

                book_moves = []
                if own_book and multi_pv == 1 and board_state[2][3] < 20:
                    book_moves = opening_book.lookup(board_state[2][4], board_state)
                if book_moves:
                    moves, weights = zip(*book_moves)
                    selected_move = random.choices(moves, weights=weights, k=1)[0]
                    log_info("Playing from book")
                    print(f"bestmove {move_to_uci(selected_move)}", flush=True)
                    continue

                global_tt_generation = (global_tt_generation + 1) % 256
                current_game_history = list(game_history)
                current_multi_pv = multi_pv

                def search_worker():
                    best_move, _, _, _, _, _ = iterative_deepening_search(
                        board_state[0], board_state[1], board_state[2], max_depth, time_config, global_search_context,
                        game_history_list=current_game_history, tt_generation=global_tt_generation,
                        num_threads=num_threads, helper_contexts=helper_search_contexts,
                        multi_pv=current_multi_pv,
                    )
                    print(f"bestmove {move_to_uci(best_move)}", flush=True)

                search_thread = threading.Thread(target=search_worker)
                search_thread.start()
            elif command == "stop":
                if global_search_context is not None:
                    global_search_context.stop_flag[0] = True
            elif command == "quit":
                if global_search_context is not None:
                    global_search_context.stop_flag[0] = True
                if search_thread is not None and search_thread.is_alive():
                    search_thread.join()
                break
        except Exception as exc:
            log_info(f"Error processing command '{line.strip()}': {exc}")
            import traceback
            traceback.print_exc(file=sys.stderr)


if __name__ == "__main__":
    uci_loop()
