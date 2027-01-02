# Chess C++ Port (from `chess_numba`)

C++17 port of `chess_engine/classical/` targeting zero-download local builds via portable MinGW-w64 (`g++`), exact single-thread parity with the Python/Numba engine, Lazy SMP multithreading, and hotspot-profiled native speed.

## Status — Phase 1–6 Complete (Native C++ HCE + Lazy SMP + PGO + SPSA/SPRT + Assistant)

Implemented and verified:
- **Phase 1 (Board & Movegen)**:
  - Bitboard utilities, leaper/pawn/geometry tables, king zones/rings, packed Magic / BMI2 PEXT slider tables (`src/types.h`, `src/bitboard.{h,cpp}`)
  - 16-bit move encoding matching `move.py` (`src/move.h`)
  - Position representation, FEN parser, incremental `make_move` / `unmake_move` / `make_null`, Zobrist + eval keys + SWAR packed PSQT + mailbox + Cuckoo repetition tables & `get_tt_key` (`src/position.{h,cpp}`)
  - Legal/pseudo-legal/evasion/capture/quiet generators preserving exact Python move order (`src/movegen.{h,cpp}`)
- **Phase 2 (SEE & Full Classical HCE)**:
  - 128-slot runtime `eval_weights` indices matching `tune_eval_match/eval_weights.py` (`src/eval_weights.h`)
  - Full `see` and `see_ge` with dynamic pin filtering, EP, promotion, x-ray discovery, and O(1) mailbox lookup (`src/see.{h,cpp}`)
  - Pawn structure, shelter/storm, 64-byte aligned partial-shield pawn hash table (`16384` entries = 1 MiB/thread), and piece coordination (`src/pawns.{h,cpp}`)
  - 64-byte aligned material hash table (`8192` entries × 32 B) and SF11 polynomial material imbalance (`src/material.{h,cpp}`)
  - KPK retrograde bitbase, 10 specialized endgames, 12 specialized scale factors, rule50 decay (`src/endgame.{h,cpp}`)
  - Tapered HCE with compile-time SWAR tables, cached `PieceSwar` in `EvalContext`, mobility, outposts, threats, king safety, passed pawns, space, initiative, rule50 damping, and lazy cutoff (`src/eval.{h,cpp}`)
- **Phase 3 (Search, TT, Heuristics & Standalone UCI)**:
  - 50-slot `search_tune` index map (`src/search_tune.h`)
  - Ordering, gravity updates, threats, LMR formula, partial insertion sort, repetition & Cuckoo upcoming-repetition detection (`src/heuristics.{h,cpp}`)
  - Time allocator matching `time_manager.py` (`src/time_manager.h`)
  - Full iterative deepening, PVS, aspiration windows, NMP, ProbCut, Singular Extensions, LMR/LMP/RFP/razoring/futility/SEE pruning, quiescence search (`src/search.{h,cpp}`)
  - Standalone UCI loop running search on a background `std::thread` with `std::atomic<bool>` stop handling (`src/uci.{h,cpp}`)
- **Phase 4 (Lazy SMP Multithreading & Hotspot Optimization)**:
  - 64-byte aligned lockless atomic Transposition Table (`std::atomic<uint64_t> lo, hi`, `memory_order_relaxed` + 16-bit XOR checksum `0x9E37`) (`src/tt.{h,cpp}`)
  - SF19 `SharedSearchState` (atomic continuation/pawn/correction histories + `stop_flag`) separated from cache-line-aligned thread-private `alignas(64) SearchContext` with cached direct raw pointers and isolated `alignas(64) published_nodes` (`src/search_context.h`)
  - Persistent `SearchPool` with reusable `HelperWorker` threads (no per-move spawn cost), aspiration window diversity (`asp_base + (thread_idx & 7)`), combined node-limit accounting, and SF19 `select_best_thread_index` voting (`src/search.{h,cpp}`)
  - Opt-in zero-overhead RDTSC cycle profiler (`src/profiler.h`, enabled only with `-DPROFILE_HOTSPOTS`)
  - Whole-program single-partition LTO (`-flto -flto-partition=one`) and deeper PGO training (`suite 4` + `bench 11 1`)
- **Phase 5 (Native C++ Architectural Optimization)**:
  - Per-thread 64B-aligned `EvalCache` (`16384` × 32 B = 512 KiB/thread, 6.22% hit rate on top of TT `static_eval`), cached `ew_sig` material table signature, `ThreatSwar` SWAR threat accumulation, `EvalWork` + `template <bool IS_W>` eval helpers, and `if (!snipers) return 0;` early-outs (`src/eval.{h,cpp}`, `src/material.{h,cpp}`)
  - 8-byte `ExtMove` (`move` + `score`) replacing parallel arrays, `template <bool W>` movegen, prefetched `score_quiets` with 8-way template dispatch `score_quiets_loop<IN_LPH, PH_DIRTY, HAS_THREAT>` (`src/move.h`, `src/movegen.{h,cpp}`, `src/heuristics.{h,cpp}`)
  - Stack-local `NodeState` in `search_node`, `EvalCache` + `PawnTable` prefetches after `make_move`, fast-path `FLAG_NORMAL` branches in `make_move`/`unmake_move`, and `__builtin_expect` on TT probe (`src/search.cpp`, `src/position.cpp`, `src/tt.cpp`)
  - Compact shared `pawn_history` (`ACTIVE_PAWN_HISTORY_SIZE = 2048`, 12.0 MiB → 3.0 MiB) verified via Stage 2 A/B testing (`src/search_context.h`)
- **Phase 6 (SPSA/SPRT Acceleration & Standalone Assistant)**:
  - Runtime hot-swappable `set_eval_weights` / `set_search_tune` across `SearchPool` and all Lazy SMP helpers (`src/eval.{h,cpp}`, `src/search.{h,cpp}`)
  - Polyglot `.bin` opening book reader (`src/book.{h,cpp}`) + UCI options `OwnBook`, `BookFile`, `Move Overhead`, `EvalWeights`, `SearchTune` (`src/uci.cpp`)
  - Persistent `match-worker` stdin/stdout protocol (`src/match_worker.{h,cpp}`, `src/main.cpp`) supporting fixed-nodes and fixed-movetime paired games with 3-fold/50-move/score adjudication
  - Linux/Colab non-static `-pthread` link support & auto `*.gcda` cleanup after `pgo` (`Makefile`, `build.bat`)
  - Drop-in C++ Async SPSA runner (`tools/cpp_match_backend.py`, `tools/spsa_match_cpp.py`) emitting logs 100% compatible with `chess_numba`'s `tools/analyze_spsa_log.py` (standalone SPRT matches run through `tools/tournament.py --cpp`)
  - Standalone `assistant.py` integration: `chess_numba/assistant.py` includes an engine-backend combobox supporting `C++ (cpp_engine)`, `C++ NNUE (cpp_engine)`, `Python/Numba (main.py)`, and `Python/Numba NNUE (main_nn.py)`, launching `cpp_engine/chess_cpp` directly (with `setoption name EvalFile value <net.nnue|fallback>` in C++ NNUE mode) and auto-loading `../chess_engine/polyglot.bin`
  - **Self-contained & extractable**: all C++ sources (including `src/nnue.{h,cpp}`), Makefiles, parity references, and C++ helper scripts live strictly under `cpp_engine/` with dual-layout auto-detection (no duplicate assets when embedded; rules in `.agents/rules/cpp-engine.md`)
- **Tooling & Verification**:
  - `tools/export_tables.py` → `src/tables_generated.h` (exports 128 `eval_weights`, 50 `search_tune`, Zobrist, magics, PST, HCE, and search constants from `chess_numba`)
  - `tools/gen_reference.py` → `tests/reference_checksums.txt`
  - `tools/gen_eval_reference.py` → `tests/eval_reference.txt` & `tests/see_reference.txt`
  - `tools/gen_search_reference.py` → `tests/search_reference.txt`
  - `tools/gen_nnue_reference.py` → Stage 1 / Stage 2 / `fallback` reference generator & `--run-parity` verifier (`max_diff=0` vs Python/Numba)
  - CLI commands in `src/main.cpp`: `[uci]` (default), `perft`, `divide`, `suite`, `checksum`, `parity`, `eval`, `eval-parity`, `see-parity`, `eval-bench`, `search-parity`, `bench [depth] [threads]`, `bench-time [ms] [threads]`, `nnue-eval`, `nnue-parity`, `nnue-bench`, `match-worker`

## Directory Layout

```text
cpp_engine/
├── Makefile                # Auto-detects C:/mingw_portable/mingw64/bin, -flto -flto-partition=one, -static -pthread
├── build.bat               # Standalone fallback build script (no make required)
├── src/
│   ├── types.h             # Core types, MAX_PLY=128, bit intrinsics, floor_div / floor_div_const, SWAR helpers
│   ├── move.h              # 16-bit move encode/decode and UCI string
│   ├── bitboard.{h,cpp}    # Magic/PEXT sliders, rays, lines, king zones/rings
│   ├── position.{h,cpp}    # Board state, FEN, make/unmake, incremental keys, Cuckoo tables
│   ├── movegen.{h,cpp}     # Legal/pseudo-legal/evasion/cap/quiet generators
│   ├── eval_weights.h      # 128-slot runtime eval_weights index map
│   ├── search_tune.h       # 50-slot runtime search_tune index map
│   ├── see.{h,cpp}         # SEE and SEE >= threshold (O(1) mailbox lookup)
│   ├── pawns.{h,cpp}       # Pawn structure, shelter, 1 MiB 64B-aligned pawn hash, coordination
│   ├── material.{h,cpp}    # 64B-aligned material hash table & imbalance polynomial
│   ├── endgame.{h,cpp}     # KPK bitbase, 10 special EGs, 12 scale factors
│   ├── eval.{h,cpp}        # Full tapered HCE evaluation (compile-time SWAR tables + cached PieceSwar)
│   ├── nnue.{h,cpp}        # Self-contained CNNNUE01 SHA-256 loader, lazy ply accumulator, AVX2/Scalar SCReLU NNUE
│   ├── tt.{h,cpp}          # 64B-aligned 6-way SIMD SOA Transposition Table (10B/entry +50% capacity)
│   ├── search_context.h    # SharedSearchState + thread-private alignas(64) SearchContext (+ optional NnueState ptr)
│   ├── heuristics.{h,cpp}  # Ordering, templated gravity, LMR stats, repetition/Cuckoo checks
│   ├── time_manager.h      # UCI time allocation
│   ├── search.{h,cpp}      # PVS/LMR/NMP/ProbCut/SE/QS + persistent SearchPool & best-thread voting
│   ├── uci.{h,cpp}         # Standalone UCI loop (Hash/Threads/MultiPV/OwnBook/BookFile/Move Overhead/EvalWeights/SearchTune/UseNNUE/EvalFile)
│   ├── book.{h,cpp}        # Polyglot .bin opening book reader
│   ├── match_worker.{h,cpp}# Persistent stdin/stdout self-play worker for SPSA/SPRT (incl. set-nnue)
│   ├── profiler.h          # Opt-in RDTSC cycle profiler (-DPROFILE_HOTSPOTS; zero overhead otherwise)
│   ├── tables_generated.h  # Auto-generated constants from chess_numba
│   └── main.cpp            # UCI / perft / parity / eval / search-parity / bench / nnue-{eval,parity,bench} / match-worker driver
├── docs/
│   └── SEARCH_AUDIT_20270102.md # C++ search deep audit (23 verified bugs, HCE/NNUE/Core roadmap & clean-room policy)
├── tests/
│   ├── reference_checksums.txt
│   ├── eval_reference.txt
│   ├── see_reference.txt
│   └── search_reference.txt
└── tools/
    ├── cpp_match_backend.py# Persistent C++ match-worker pool for SPSA (HCE + per-side set-nnue)
    ├── spsa_match_cpp.py   # Standalone C++ Async HCE SPSA tuner (fixed nodes / fixed movetime)
    ├── export_tables.py    # Dual-layout auto-detecting constant exporter
    ├── gen_reference.py
    ├── gen_eval_reference.py
    ├── gen_search_reference.py
    └── gen_nnue_reference.py # Stage 1 / Stage 2 / fallback NNUE parity generator & runner
```

## Build

On Windows, `Makefile` and `build.bat` automatically use `C:\mingw_portable\mingw64\bin` (WinLibs GCC 12.2.0) when present, avoiding Strawberry Perl's stripped `D:\Perl\c\bin\g++.exe` (which omits `cc1plus.exe`). Note: `-flto -flto-partition=one` is used instead of `-flto=auto` because MinGW `make[1]` chokes on spaces in Windows `%TEMP%` paths when spawning parallel LTRANS jobs.

```powershell
# Standard optimized build (-O3 -march=native -pthread -flto -flto-partition=one -static)
mingw32-make

# Profile-guided optimization build (trains on suite 4 + bench 11 1)
mingw32-make pgo

# Debug build
mingw32-make debug

# Portable build for other machines / Colab (AVX2 + BMI2)
mingw32-make ARCH=x86-64-v3

# Opt-in RDTSC hotspot profiler build (no LTO, prints cycle breakdown after bench)
g++ -std=c++17 -march=native -pthread -O3 -DNDEBUG -DPROFILE_HOTSPOTS src/*.cpp -o chess_cpp_prof.exe -static -pthread

# Fallback without make
.\build.bat
```

## Usage & Verification

```powershell
# Standalone UCI mode (default when launched with no arguments)
.\chess_cpp.exe

# Re-export tables after changing constants in chess_numba
python tools/export_tables.py

# Single-thread exact parity checks
.\chess_cpp.exe parity
.\chess_cpp.exe suite 5
.\chess_cpp.exe eval-parity
.\chess_cpp.exe see-parity
.\chess_cpp.exe search-parity

# Single-thread & multi-thread benchmarks
.\chess_cpp.exe bench 10 1
.\chess_cpp.exe bench 12 1
.\chess_cpp.exe bench 13 1
.\chess_cpp.exe bench-time 500 1
.\chess_cpp.exe bench-time 500 4
.\chess_cpp.exe bench-time 500 8
.\chess_cpp.exe eval-bench tests/eval_reference.txt 200
```

Supported UCI commands: `uci`, `isready`, `setoption name Hash|Threads|MultiPV|Clear Hash|OwnBook|BookFile|Move Overhead|EvalWeights|SearchTune|UseNNUE|EvalFile`, `ucinewgame`, `position [startpos|kiwipete|fen ...] [moves ...]`, `go [depth|nodes|movetime|wtime|btime|winc|binc|movestogo|infinite]`, `stop`, `d`, `quit`.

### MultiPV Support (Shared Across HCE & NNUE)
- `option name MultiPV type spin default 1 min 1 max 256` (default `1` keeps the exact single-PV fast path and `0`-diff `search-parity`).
- When `MultiPV > 1`: automatically skips the opening book so all `K` lines are analyzed, clamps to legal root move count, runs a Stockfish-style root-exclusion loop (`SearchContext::root_excluded_moves`) with per-move aspiration EMA and TT/history protection (`ply == 0 && root_excluded_count > 0` skips root TT overwrite & post-search history/correction updates), supports Lazy SMP helpers (`Threads > 1`), and emits descending-score `info depth D multipv 1..K score ... pv ...` with `bestmove == multipv 1`.

### Fast C++ SPSA & SPRT (Embedded in `chess_numba`)

```powershell
# Build from chess_numba root (Windows PGO / Linux Colab portable)
mingw32-make -C cpp_engine pgo
make -C cpp_engine ARCH=x86-64-v3 pgo

# Native Async HCE SPSA via existing chess_numba CLI (defaults to --backend auto, preferring cpp_engine when built; supports fixed nodes & fixed movetime)
python -u -m tune_eval_match.spsa_match --async-spsa --block pawn_advance_v1 --iters 20000 --schedule-iterations 20000 --nodes 100000 -c 8 --tt-mb 16
python -u -m tune_eval_match.spsa_match --async-spsa --block pawn_advance_v1 --iters 2000 --nodes 0 --movetime-ms 20 -c 8 --tt-mb 16

# Standalone SPSA script inside cpp_engine/tools/ (also works when extracted)
python -u cpp_engine\tools\spsa_match_cpp.py --block pawn_advance_v1 --iters 20000 --schedule-iterations 20000 --nodes 100000 -c 8 --tt-mb 16

# Unified SPRT verification via tools/tournament.py (supports --cpp, --param-mode, --cand-json, --nnue1/--nnue2, --pin-pcores)
python -u tools\tournament.py --cpp --param-mode eval --cand-json path\to\latest_params.json --games 2000 --nodes 100000 -c 8 --tt-mb 16 --sprt 0,10

# Extract to an independent repo anytime (zero C++ edits required)
# Copy cpp_engine/ to a new folder, run `mingw32-make pgo` (or `make`), and pass `--repo <chess_numba>` if running Python SPSA helpers.
```

*Observed C++ SPSA/SPRT verification & throughput (i5-12500H, PGO build):*
- Core parity after Phase 6: `parity` **10/10**, `eval-parity` **718/718 (`max_diff=0`)**, `see-parity` **352/352**, `search-parity` **12/12 EXACT** (`0.0274s`, **1,956,007 NPS**, **1.80× vs Numba**).
- `spsa_match_cpp.py` `nodes=800, c=2`: **15.20–15.78 pairs/s (30.4–31.6 g/s)**, `4.10M NPS`.
- `spsa_match_cpp.py` `nodes=50000, c=4`: **0.44 pairs/s (0.89 g/s)**, **4.73M–4.99M aggregate NPS**.
- `spsa_match_cpp.py` `movetime=20ms, c=2`: **0.28 pairs/s (0.56 g/s)**, `3.22M NPS`.
- Generated `spsa_log.jsonl` (both fixed-node and fixed-movetime) parsed cleanly via `chess_numba/tools/analyze_spsa_log.py` (`load_and_clean_log` + `compute_deep_stats` + `format_text_report`).
- `assistant.py` headless smoke passed: `ScreenRecognizer(mode='universal')` loaded local `piece_classifier.onnx`, `EngineProcess` replied `readyok` instantly, `own_book=True` hit `polyglot.bin`, `own_book=False` searched cleanly (`go nodes 5000` → d8).

## Hotspot Profile & Zero-Diff Optimizations

Windows MinGW `gprof` produced empty timer samples, so profiling used the opt-in RDTSC cycle timer in `src/profiler.h` (`-O3 -DPROFILE_HOTSPOTS`, `bench 14 1`, 994,451 nodes, 3.83B inclusive cycles):

| Subsystem | Calls | % of Total | Cyc/Call |
| :--- | ---: | ---: | ---: |
| `eval_total` | 669,870 | **36.12%** | 2,066.4 |
| ↳ `eval_mob` | 643,756 | 7.67% | 456.6 |
| ↳ `eval_threats` | 643,756 | 4.75% | 282.8 |
| ↳ `eval_pawn` | 669,723 | 4.10% | 234.8 |
| ↳ `eval_ks` | 643,756 | 3.97% | 236.3 |
| ↳ `eval_coord` | 643,756 | 1.83% | 109.0 |
| ↳ `eval_mat` | 669,723 | 1.58% | 90.7 |
| ↳ `eval_passed` | 144,395 | 0.58% | 153.2 |
| `score_quiets` | 151,433 | **6.95%** | 1,760.0 |
| `see_ge` | 825,773 | **3.65%** | 169.4 |
| `tt_probe` + `tt_store` | 1,667,770 | **5.19%** | 126.0 / 108.9 |
| `make_move` + `unmake_move` | 1,718,144 | **4.50%** | 118.8 / 77.0 |
| `gen_quiets` + `gen_caps` + `gen_evasions` | 369,542 | 2.86% | 423.2 / 216.7 / 213.6 |
| `update_hist` | 202,180 | 1.56% | 296.1 |
| `in_check` + `ensure_pin_chk` | 806,715 | 1.46% | 65.4 / 76.8 |

Applied optimizations (all preserving **100% single-thread exact parity**):
1. **Lazy `ensure_their_pin` / `ensure_their_check`**: removed eager calls before `get_next_move()` in `search_node`; called lazily inside `STAGE_GOOD_CAPTURES` (only on `see_ge`), `STAGE_GEN_QUIETS` (before `score_quiets`), and pre-`make_move` for LMR (fixed pre-existing post-move call site). Also skipped redundant zeroing of `ns.check_sq`/`their_king_bb`/`blockers_for_their_king` before computation.
2. **Cache-friendly 64-byte aligned hash tables**: `PawnTable` shrunk from `262144` (~15 MiB/thread) to `16384` (1 MiB/thread, `alignas(64) PawnEntry` = 64 B); `MaterialTable` and `TranspositionTable` 64-byte aligned.
3. **Eliminated runtime 64-bit `idiv`**: added `floor_div_const<D>` (1-cycle arithmetic shift for powers of 2), `apply_gravity_const<LIMIT>` (32-bit overflow-free arithmetic), `ply`-specialized `calc_lph` in `score_quiets`, non-negative 32-bit division in `evaluate_space`, and `floor_div_const<16>` in `evaluate_piece_coordination`.
4. **O(1) mailbox lookup in `see.cpp`**: replaced linear `find_pt_side` piece scan with `pos.mailbox[sq]`.
5. **Compile-time SWAR tables & cached `PieceSwar`**: pre-computed mobility/outpost `constexpr` SWAR arrays and moved 8× `pack_swar` setup into `EvalContext::EvalContext()`.
6. **Single-partition LTO + deeper PGO**: `-flto -flto-partition=one` and PGO training on `suite 4` + `bench 11 1`.

### Phase 5 RDTSC Re-Profile (Stage 1 Zero-Parity-Loss Refactor, `bench 14 1`, 994,451 nodes)

| Subsystem | Phase 4 Cycles | Phase 5 Stage 1 Cycles | Δ Cycles | Phase 5 %Total | Cyc/Call |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `total_search` | 3.83B | **2.99B** | **-22.0%** | 100.00% | — |
| `eval_total` | 1.38B (2,066.4/call) | **0.97B (1,453.1/call)** | **-29.7%** | 32.58% | 1,453.1 |
| ↳ `eval_cache_hit / miss` | — | 41,677 / 628,193 (**6.22% hit**) | — | — | — |
| ↳ `eval_mob` | 7.67% (456.6/call) | 7.28% (359.2/call) | -21.3% | 7.28% | 359.2 |
| ↳ `eval_threats` | 4.75% (282.8/call) | 3.76% (185.5/call) | -34.4% | 3.76% | 185.5 |
| ↳ `eval_pawn` | 4.10% (234.8/call) | 3.63% (172.5/call) | -26.5% | 3.63% | 172.5 |
| ↳ `eval_ks` | 3.97% (236.3/call) | 2.45% (121.1/call) | **-48.8%** | 2.45% | 121.1 |
| ↳ `eval_coord` | 1.83% (109.0/call) | 1.70% (83.7/call) | -23.2% | 1.70% | 83.7 |
| ↳ `eval_mat` | 1.58% (90.7/call) | 1.55% (73.9/call) | -18.5% | 1.55% | 73.9 |
| ↳ `eval_passed` | 0.58% (153.2/call) | 0.52% (117.1/call) | -23.6% | 0.52% | 117.1 |
| `score_quiets` | 6.95% (1,760.0/call) | 6.29% (1,241.7/call) | **-29.4%** | 6.29% | 1,241.7 |
| `see_ge` | 3.65% (169.4/call) | 4.02% (145.3/call) | -14.2% | 4.02% | 145.3 |
| `tt_probe` / `tt_store` | 5.19% (126.0 / 108.9) | 5.53% (107.9 / 86.0) | -14.4% / -21.0% | 5.53% | 107.9 / 86.0 |
| `make_move` / `unmake_move` | 4.50% (118.8 / 77.0) | 4.00% (91.2 / 65.5) | -23.2% / -14.9% | 4.00% | 91.2 / 65.5 |
| `update_hist` | 1.56% (296.1/call) | 1.64% (242.9/call) | -18.0% | 1.64% | 242.9 |

### Phase 5 Stage 2 A/B Tests (Non-PGO LTO Baseline = Stage 1)

| Candidate | Change | `search-parity` | `bench 13 t1` (nodes / wall) | `bench-time 500 t1` (NPS / avg_d) | `bench-time 500 t4` (NPS / avg_d) | Verdict |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Stage 1 Baseline** | Zero-parity-loss native refactor | 12/12 EXACT (53,550) | 658,233 / 0.4377s | 1,338,631 / 31.10 | 5,113,345 / 32.80 | Base |
| **2A-1** | `ACTIVE_PAWN_HISTORY_SIZE = 2048` (12→3 MiB) | **12/12 EXACT** (53,550) | 574,446 / 0.4425s | 1,258,050 / **31.40** | **5,686,709 / 33.50** | **KEPT** |
| **2A-2** | Merge 5 `cont_hist` slots → 1 (5.6→1.1 MiB) | 0/12 EXACT, 9/12 mv+sc (+6.0% nodes) | 446,789 / 0.3224s* | 1,203,148 / 31.00 | 5,749,594 / 33.20 | **REVERTED** (-0.40/-0.30 ply) |
| **2B** | `evaluate_ab` (`LAZY_AB_MARGIN=650`, `!is_pv`) | 6/12 EXACT, 12/12 mv+sc (+2.5% nodes) | 607,327 / 0.4499s | 1,237,242 / 31.30 | 5,645,192 / 33.00 | **REVERTED** (slower & -0.10/-0.50 ply) |

*\*`2A-2` wall-time drop came from `qgd` collapsing from 140k → 51k nodes due to history conflation, while fixed-time depth regressed on both `t1` and `t4`.*

## Benchmarks (i5-12500H, Alder Lake, BMI2/PEXT, 4P+8E / 16T)

### Correctness (Single-Thread, Final Phase 5 PGO)

| Check | Result |
| :--- | :--- |
| `parity` (board + hashes + PSQT + mailbox + move order) | **10/10 bit-identical** |
| `suite 5` (5 positions, depths 1–5) | **25/25 OK** (`1.58s` final PGO; kiwipete d5 `0.9150s` / `211.7M NPS`) |
| `eval-parity` (718 positions, cold & warm tables, full & lazy, pinned BBs, cached & uncached) | **718/718 exact match (`max_diff = 0`)** |
| `see-parity` (352 moves: `see` + `see_ge` @ `0/-100/+100`) | **352/352 exact match** |
| `search-parity` (12 positions, depths 7–8, TT=16 MB) | **12/12 exact (`bestmove` + `score` + `snodes` + `qnodes` + `tt_hits`)** |
| UCI multi-thread smoke (`Threads=4`, `Hash=32`) | `go movetime 300` → d18 (`bestmove e2e4`); `go infinite` + `stop` clean |

*Note: With kept Candidate 2A-1 (`ACTIVE_PAWN_HISTORY_SIZE = 2048`), `search-parity` (d7–8) remains **12/12 EXACT**, while deeper `bench 10/12/13` node counts shift slightly vs Numba (`153,241` / `409,238` / `574,446` vs `153,230` / `409,703` / `658,233`).*

### Single-Thread Search & Eval (Numba vs Phase 3 PGO vs Phase 4 PGO vs Phase 5 PGO)

| Workload | Numba (warm) | Phase 3 PGO | Phase 4 Opt PGO | Phase 5 Native PGO | Speedup vs Numba |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `eval-bench` (warm, 718×200, raw HCE) | 335,927 evals/s | 2,063,165 evals/s | 1,951,737 evals/s | **2,360,095 evals/s** (423.7 ns) | **7.03×** |
| `eval-bench` (cold, 718×10, raw HCE) | — | 844,368 evals/s | 906,440 evals/s | **1,287,454 evals/s** (776.7 ns) | — |
| `search-parity` (d7–8, 53,550 nodes) | 0.0492s (1.09M NPS) | 0.0323s (1.66M NPS) | 0.0291s (1.84M NPS) | **0.0278s (1.93M NPS)** | **1.77×** |
| `bench 10` (d10, 10 pos) | 0.1259s (1.22M NPS) | 0.1100s (1.39M NPS) | 0.0947s (1.62M NPS) | **0.0885s (1.73M NPS)** | **1.42×** |
| `bench 12` (d12, 10 pos) | 0.3514s (1.17M NPS) | 0.3094s (1.32M NPS) | **0.2675s (1.53M NPS)** | 0.2755s (1.49M NPS) | **1.28×** |
| `bench 13` (d13, 10 pos) | 0.7612s (0.86M NPS) | 0.7046s (0.93M NPS) | 0.4838s (1.36M NPS) | **0.4142s (1.39M NPS)** | **1.84×** (wall) |

*(Non-PGO Stage 1 `eval-bench` reached `2,737,741` warm / `1,341,780` cold evals/s; PGO optimizes branch layout for `suite 4` + `bench 11 1` search paths.)*

### Lazy SMP Multi-Thread Scaling (`bench-time 500`, 10 positions, TT=16 MB, Phase 5 PGO)

| Threads | Total Nodes | Total Time | Aggregate NPS | Scaling vs `t1` | Avg Depth (Ph4 → Ph5) |
| :---: | ---: | ---: | ---: | ---: | ---: |
| **1** | 5,603,323 | 4.5382s | 1,234,712 | 1.00× | 30.80 → **31.30** |
| **2** | 12,744,011 | 4.5254s | 2,816,136 | 2.28× | 32.40 → **32.70** |
| **4** | 23,780,633 | 4.5181s | 5,263,408 | 4.26× | 32.90 → 32.60 |
| **8** | 41,956,183 | 4.5213s | **9,279,635** | **7.52×** | 33.30 → **33.50** |

*Notable depth gains (`t1` → `t8`): `startpos` d18→d20, `pos3` d23→d26 (11.84M NPS), `pos4` d20→d22, `pos5` d18→d19, `kaufman03` d20→d21, `qgd` d15→d18, `endgame_rk` d32→d42 (11.99M NPS).*

## Phase 7 & 7b — Zero-Diff Single-Thread NPS Optimization

Applied on top of `origin/main` (`319e835`, `material_imb_v2`, `EW_SIZE=128`) with **strict 0-diff tree equivalence** (exact `best + score + nodes` vs `319e835` across `bench 10/12/13`, `parity 10/10`, `eval-parity 651/651 max_diff=0`, `see-parity 352/352`, `search-parity 12/12 EXACT`, `suite 5` PASSED, `-Wall -Wextra -Wshadow` **0 warnings**).

### Kept Optimizations (`B2 + B1 + A2 + C2 + D2 + D3 + E1 + F1 + W6a-lite + C1-v2` + `oldpgo`)
1. **B2 (`src/tt.{h,cpp}`, `src/search.cpp`)**: Plain `uint64_t lo, hi` in `TTEntry`, inlined `TranspositionTable::probe<SMP>`, checksum-skipping `probe<false>` / read-side `store<false>` (still writing valid checksums via `pack_tt`), `mt_dirty_` torn-entry guard across `set_threads(N→1)`, single-pass `resize()`, vectorized `clear()`.
2. **B1 (`src/search_context.h`, `src/heuristics.{h,cpp}`, `src/search.cpp`)**: Unified `template <bool SMP>` across search & heuristics; 64 B-aligned plain `SharedSearchState` history/corr arrays (`hload<SMP>`/`hstore<SMP>`); `check_stop<false>` skips `published_nodes` store & helper scan (`score_quiets` -14.38%).
3. **A2 (`src/search_context.h`, `src/heuristics.{h,cpp}`, `src/search.cpp`)**: 16 B `FastDiv64` (`__uint128_t` trunc-toward-0 with fallback sentinel) eliminating all 4 hot runtime `idiv`s (`prune_shallow_quiet_noncheck`, `compute_lmr_reduction` `dyn_div` + `allnode`, fail-high smoothing) plus `floor_div_const` / `trunc_div_pow2_const` eliminating constant-divisor `idiv`s (`quiescence_search` 1→0, `update_post_search_heuristics` 5→0, `search_node<false>` 0 hot `idiv`).
4. **C2 (`src/search_context.h`, `src/search.cpp`)**: `sizeof(SearchContext)` shrunk -77.7% (`506,368 → 113,152 B` on the dev branch) via in-place `bad_captures` inside `moves_row`, contiguous `moves_stack` (`(MAX_PLY + 8) * MAX_MOVES`), and stack-local 512 B `TriedMoves`.
5. **D2 (`src/eval.{h,cpp}`, `src/pawns.{h,cpp}`)**: Precomputed `space_recip` (`evaluate()` `idiv 4→2`), single `dark_pawns` popcount + hoisted `castled_rook_pen` in `eval_side_mob_att`, `uint8_t[64][64]` distance tables (32→8 KiB), precomputed `init_mg_base`.
6. **D3 (`src/pawns.{h,cpp}`, `src/material.cpp`)**: Single-compare `uint32_t meta` in `PawnEntry` (`PAWN_META_INVALID` for pawnless safety), templated `evaluate_side_pawns<IS_W>` / `evaluate_shelter<COLOR>`, branchless `file_mask` in `evaluate_piece_coordination` (`eval_coord` -28.06%), dropped redundant `ew_sig` check in `probe_material_table_sig`.
7. **E1 (`src/movegen.cpp`, `src/position.cpp`, `src/see.cpp`)**: `sq_attacked_core<CHECK_KING=false>` in `in_check` & non-king/EP legality checks, branchless `xor_hash_keys` + `(from ^ to) == 16` EP check (`make_move` -13.94%), bitmask `see_discover_xray` + deferred `has_promo_pawn` in `see_ge`.
8. **F1 (`src/endgame.h`, `src/eval.{h,cpp}`)**: Fixed-count 5-pt `popcount` loops in `eval_side_threats` (`eval_threats` -5.76% to `178.6 c/call`), `w_nk`/`b_nk` via `occ[0/1] ^ kbb`, `void eval_side_mob_att`, branchless `ps.kp` in loops, `[[gnu::noinline]]` on `evaluate_passed_pawns`, `evaluate_special_endgame`, `get_endgame_scale_factor`.
9. **W6a-lite (`src/heuristics.{h,cpp}`, `src/search.cpp`)**: `STAGE_GEN_CAPTURES` fast-path (`score_caps` cycles -24.3%) + tie-stable `insertion_sort_moves`, `STAGE_GEN_QUIETS` fast-path, side-offset pre-loop `score_quiets` prefetch (no inner-loop lookahead), lean register-only `A1-v2` (0 `NodeState` bloat).
10. **C1-v2 (`src/heuristics.cpp`, `src/search.cpp`)**: `[[gnu::noinline]]` on 15 cold/outlined functions (12 cold helpers plus `prune_shallow_quiet_noncheck`, `compute_lmr_reduction`, `score_quiets`), shrinking `search_node<false>` (`29,840 → 27,312 B`) and `quiescence_search<false>` (`15,088 → 10,416 B`, -31.0%) without GCC LTO refilling the inline budget.

### Reverted Candidates (A/B Verified & Rejected)
- **A1** (`NodeState` `HistPtrs` cache): extra spills in `search_node` (`non_eval/eval` +2.38%).
- **C1** (12 cold helpers only): GCC LTO refilled `search_node` inline budget (`bench 13` +4.74%).
- **D1** (reuse `w_blk`/`b_blk` in `EvalResult`): widened return regressed `eval-bench` +5.59% med.
- **E3** (`searchpgo`, `-falign-functions=32 -falign-loops=32`, `-fno-exceptions -fno-rtti -fno-semantic-interposition`): `oldpgo` beat all three (`E3-noexc` -0.42% D22 / -0.47% BT across 4 pairs).
- **W6a** (inner-loop `i+2` lookahead prefetches in `score_quiets_loop`): flooded fill buffers (`score_quiets` +22.3%); replaced by `W6a-lite`.
- **C2a-no-tried** (moving `TriedMoves` back to `SearchContext`): regressed `bench 22` -0.69% / `bench-time 1100` -0.83%.
- **W6b** (remove `SearchStackEntry::ply_hash` + inline `in_check`): LTO `bench 22` regressed ~1.0% across 4 pairs.
- **D4a** (`EVAL_CACHE_SIZE = 32768`): only +0.68 pp hit rate (`6.62% → 7.30%`), regressed `t4`/`t8` -0.45%.
- **D4b** (defer `pawn_table` prefetch past `tt_probe`): killed lead time (`bench-time 1100` 4/4 slower, avg -2.12%).

### Phase 7b RDTSC & 10-Second Verification Summary (i5-12500H, Dev Branch)
- **RDTSC (`bench 14 1`, no LTO, 3-run min, 871,368 nodes)**: `total_search` `2,707,053,445 → 2,532,137,496` (**-6.46%** vs Stage 0; intermediate non-LTO `C1-v2` hit **2.353B / -13.08%**, `non_eval/eval 1.9021`); `eval_total` **-6.71%** (`1,450.2 c/c`), `eval_coord` **-34.93%**, `make_move` **-10.05%**, `score_caps` **-8.85%**, `eval_mob` **-7.29%**, `eval_threats` **-6.86%**, `in_check` **-6.66%**, `eval_pawn` **-6.56%**, `score_quiets` **-6.25%**, `tt_probe` **-6.19%**, `see_ge` **-5.94%**.
- **Dev-branch 10s ABBA vs Stage 0 LTO (`ckpt_00_baseline`)**: `bench 22 1` (`13,699,368` exact) **+5.51%**, `bench-time 1100 1` **+6.08%** (`avgD 33.80 → 34.10`); unpinned `bench-time 500` **+10.20% (`t1`) / +8.08% (`t4`, `6.00M NPS`) / +3.61% (`t8`, `9.92M NPS`)**, `eval-bench 200` warm **2.86M e/s (+12.88%)**.
- **Phase 7b PGO vs Numba (read-only 10s ABBA, CPU0-pinned, dev branch)**: `bench-time 1100 t1` **`1.42M` vs `1.05M NPS` (`1.35×`)**, `bench 14 1` **`1.36×`**, `bench-time 1100 t4/t8` **`5.46M / 9.63M` (`1.06× / 1.10×`)**, warm raw HCE **`1.03×`** (cold **`1.20×–1.66×`**). *(Note: live working-tree Numba had uncommitted drift vs `tables_generated.h`.)*
- **Direct `origin/main` (`319e835`) PGO-vs-PGO verification (CPU0-pinned)**: `bench-time 1100 1` (2×10s ABBA) **`1,434,227 → 1,476,305 NPS` (+2.93%, `1.0293×`, `avgD 34.50`)**; `eval-bench 2000` (651 pos, warm) **`2,801,745 → 3,152,937 e/s` (+12.53%)**; `bench 10/12/13 1` **10/10 EXACT** (`161,636 / 350,153 / 580,244` nodes); `parity 10/10`, `eval-parity 651/651 (max_diff=0)`, `see-parity 352/352`, `search-parity 12/12 EXACT` (`2,107,623 NPS`), `suite 5 PASSED` (`1.33s`).

### Colab Fixed-Time Match (`CppPGO` vs `Numba`, `319e835`, 2026-12-23)

4,000-game color-swapped paired tournament (`2,000` unique FENs, `0` duplicates, `500 ms/move`) on Google Colab (`AMD EPYC 7B12`, Linux `g++ 13.3.0`, `ARCH=native` LTO+PGO) against pure `material_imb_v2` Numba (`origin/main` **`319e835`**; full reports in `tournament_analysis/{game_stats_report,search_stats_report}.txt` and `SEARCH_EXP_LOG.md` **E153**):

| Metric | `CppPGO` | `Numba` (`main.py`) | Delta |
| :--- | ---: | ---: | ---: |
| W-D-L (4,000 games) | **886W - 2,630D - 484L** | 484W - 2,630D - 886L | **55.02%** (`+402` net games) |
| Elo (pair-clustered 95% CI) | **+35.04 Elo** | — | **`[+29.15, +40.94]`** (`LOS ≈ 100.0%`) |
| Pentanomial `[LL, LD, DD/WL, WD, WW]` | `[16, 293, 1049, 557, 85]` | — | `SPRT[+20,+40] LLR=+11.247` (`H1`) |
| Mean Depth (non-mate, excl. draw `d≥40`) | **21.13** (med 20, max 51) | 20.38 (med 19, max 46) | **+0.76 ply** (`p=0`) |
| Mean Nodes / Move | **409,573** | 329,930 | **+24.1%** |
| Mean NPS | **814,825** | 657,809 | **+23.9%** (`1.24×`) |
| Mean Time / Move | 502.3 ms (`σ=2.0`) | 501.1 ms (`σ=1.0`) | +1.2 ms |

*Same-depth node ratio (`1.125` at `d=14` → `1.235` at `d=23`) converges to the `1.239×` NPS ratio due to fixed-time depth conditioning. White/Black scores: `59.00%` / `51.05%`; halves: `55.6%` / `54.4%` (`autocorr=-0.0075`). Follow-up: run a `MODE="nodes"` match (e.g. `50,000 nodes/move`) to verify long-game `≈ 0 Elo` equivalence independently of speed.*

## Native C++17 AVX2/Scalar SCReLU NNUE Backend

`cpp_engine/` includes an optional, zero-dependency native **SCReLU NNUE** evaluator (`src/nnue.{h,cpp}`) sharing the exact same `net.nnue` weights as `chess_engine/nnue/` and Rust Bullet.

### Shared `CNNNUE01` Binary Format & `0 cp` Parity
- **Formats supported**: self-describing 128-byte LE header (`CNNNUE01`, version `1`) + contiguous `int16` payload (`l0w`, `l0b`, `l1w`, `l1b`) for both **Stage 1** (`(768->256)x2->8`, `KB=1, flags=0`) and **Stage 2** (`(10x768 HM->512)x2->8`, `KB=10, flags=1`) up to `HL <= 1024`, plus the built-in linear material **`fallback`** network matching `chess_engine/nnue/nnue_net.py::create_fallback_network()`.
- **Integrity**: built-in self-contained **FIPS 180-4 SHA-256** verification on load rejects tampered or truncated `.nnue` files with zero external crypto dependencies.
- **Bit-exact arithmetic (`0 cp` diff vs Python/Numba & Bullet)**: exact Bullet feature indexing (perspective flip, optional horizontal king mirror `flags & 1`, 32→64 king-bucket map), `MaterialCount` output buckets, `QA=255 / QB=64 / SCALE=400`, overflow-free AVX2 (`_mm256_mullo_epi16` + `_mm256_madd_epi16`, two `<8 x i32>` accumulators widened to `int64_t`) with automatic portable scalar fallback, lazy per-ply incremental accumulators (`NnueState`, full perspective refresh on king move when `KB > 1` or `HM`), specialized endgame short-circuit, and SF19 `rule50` damping.

### UCI Options (HCE Remains Default)
- `UseNNUE` (`check`, default `false`): toggles NNUE evaluation. Setting `true` activates the currently loaded network or auto-resolves default `net.nnue` (`CHESS_NNUE_EVAL_FILE` → `./net.nnue` → `chess_engine/nnue/weights/net.nnue` → `../chess_engine/nnue/weights/net.nnue`).
- `EvalFile` (`string`, default `<empty>`):
  - `<path>`: loads & SHA-256 validates a `.nnue` file and enables NNUE across `SearchPool` (main + all Lazy SMP helper threads).
  - `fallback`: loads and enables the built-in linear material network.
  - `<empty>`, `none`, or `off`: disables NNUE and returns cleanly to Classical HCE.

### CLI Subcommands
```bash
# Single-position evaluation (prints raw=<int> eval=<int> and network summary)
./cpp_engine/chess_cpp nnue-eval fallback
./cpp_engine/chess_cpp nnue-eval chess_engine/nnue/weights/net.nnue "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"

# Static (S|) + multi-ply lazy incremental & skip-ply catch-up (Q|) parity vs Python/Numba
python cpp_engine/tools/gen_nnue_reference.py --run-parity
./cpp_engine/chess_cpp nnue-parity <net.nnue|fallback> <ref_file>

# Throughput benchmark (reports AVX2/Scalar mode, warm static evals/s, and 10-pos search NPS)
./cpp_engine/chess_cpp nnue-bench fallback 10 1
./cpp_engine/chess_cpp nnue-bench chess_engine/nnue/weights/net.nnue 10 4
```

### `match-worker` & SPRT Support
- `match-worker` supports `set-nnue <a|b> <off|fallback|path>` (replying `ok <summary>` or `err <msg>`) without changing the existing 6-field `pair` protocol.
- `cpp_engine/tools/cpp_match_backend.py` exposes optional `nnue_a` / `nnue_b` arguments on `CppMatchWorker`, `CppWorkerPool`, and `run_match_cpp`.
- `tools/tournament.py --cpp` supports `--nnue1` / `--nnue2` (plus `--param-mode`, `--cand-json`, `--base-json`, `--pin-pcores`) for direct NNUE vs HCE, Net A vs Net B, or binary A vs binary B SPRT matches:
  ```bash
  # NNUE (engine 1) vs Classical HCE (engine 2) SPRT via unified tools/tournament.py
  python -u tools/tournament.py --cpp --nnue1 chess_engine/nnue/weights/net.nnue --nnue2 off --nodes 20000 --games 200 --sprt 0,10 -c 8
  ```

### Zero Impact on HCE Default Parity & Standalone Extractability
- Default mode remains Classical HCE (`UseNNUE=false`); `SearchContext` dispatches compile-time `template <bool SMP, bool NNUE, bool PV>` search/QS paths with lazy HCE table allocation and zero wasted HCE work in NNUE mode, preserving 100% exact HCE & NNUE parity (`parity`, `eval-parity`, `see-parity`, `search-parity`, `suite 5`, `nnue-parity`).
- `src/nnue.{h,cpp}` is strictly self-contained inside `cpp_engine/` with zero external dependencies and zero hardcoded parent paths, keeping `cpp_engine/` freely extractable into a standalone repository.

## Phase 8 — Zero-Diff C++ NNUE & Search Extreme Polish (Waves 1–3)

Applied across 22 files under `cpp_engine/` (`Makefile`, `build.bat`, `src/{nnue,search,heuristics,position,movegen,bitboard,see,tt,eval,pawns,material,main,search_context}.*`) with **strict 100% 0-diff tree equivalence** across Stage 2 (`net.nnue`), Stage 1 (`net_s1_200.nnue`), `fallback`, and Classical HCE (`-Wall -Wextra -Wshadow` **0 warnings** on both `ARCH=x86-64-v3` and native balanced Dual-PGO, **0 leftover `*.gcda`**).

### Architectural Changes (Waves 1–3)
1. **NNUE Kernel & Finny Cache (`src/nnue.{h,cpp}`)**:
   - **Per-thread 64B-aligned Finny tables** (`44.8 KiB`/thread Stage 2, `0 B` Stage 1) with `kb_hm_map64[64]` same-bucket king-move skip, XOR-diff with cost-optimal rebuild guard, backward ancestor update, and fused Finny refresh + SCReLU forward (`560–650 ns → 74 ns`, **7.5–8.8× faster**).
   - **AVX-VNNI / AVX-512 / AVX2 SCReLU**: `template<int HL>` (`512/256/0`) fused 1-ply update + SCReLU forward, fused multi-ply catch-up + SCReLU, inline-asm `{vex} vpdpwssd` eliminating GCC 12.2 LRA loop register copies, Port-5 `vpackuswb` + `vpunpcklbw/hbw` clamp offload, compile-time White/Black perspective specialization with precomputed `l0w_persp_base[2][64]` & `sq_xor_persp[2][64]` LUTs, zero-copy null moves (`acc_slot`), 8-byte `NnueDirtyEntry` with deferred decode, and zero-`idiv` quantization & `rule50` damping (`evaluate_nnue_score` compiled to a 44 B tail-jump with `0` hot `idiv`s).
2. **Search, Move Picker, Memory & Core (`src/search.cpp`, `src/heuristics.{h,cpp}`, `src/position.{h,cpp}`, `src/search_context.h`, `src/see.cpp`, `src/movegen.{h,cpp}`, `src/tt.h`)**:
   - **`template <bool SMP, bool NNUE, bool PV>`** search + `template <bool UPDATE_PSQT>` `make_move`/`unmake_move` eliminating runtime `nnue_active()` checks, HCE prefetches, and PSQT updates in NNUE mode; NonPV hot `search_node<false, true, false>` shrunk `23,520 → 17,150 B` (`-27%`, `-144 B`/ply stack frame).
   - **Scalar `int32_t` returns** for `search_node`/`quiescence_search`/`qs_in_check`/`call_child_or_qs`/`evaluate_nnue_score` (eliminating Win64 hidden struct-return stack buffers); `in_check_hint` propagation; `SearchStackEntry` shrunk `56 → 32 B`; `Position` packed to 4 exact 64B cache lines (`256 B`); 64B-aligned `UndoEntry`.
   - **Zero-`idiv` heuristics & fused quiet partition**: `score_quiets` collapsed to 1 loop with multiply-shift (`0 idiv`, fused $O(N)$ `GOOD_QUIET_THRESHOLD` partition + in-place good-quiet sort + $O(1)$ `STAGE_GOOD_QUIETS`); `update_post_search_heuristics` eliminated all 13 `idiv`s via `trunc_div_i32_const`; `history_table`/`butterfly_history`/`capture_history` halved `int32 → int16` (`37 → 18.5 KiB`/thread); lazy HCE table allocation (`-1.75 MiB`/thread in NNUE mode, `-14 MiB` @ `t=8`); read-before-write `pawn_dirty` guard; `see_ge` zero-attacker & pawn fast-fail paths.
3. **Balanced Dual-PGO & Win64 MinGW ABI Fix (`Makefile`, `build.bat`, `src/main.cpp`)**:
   - Added `COMMON_PLAT := -Wa,-muse-unaligned-vector-move` on Windows (fixing MinGW GCC 12.2 Win64 aligned `vmovdqa (%rsp)` stack-spill SIGSEGV under `-fprofile-generate` and `-O1`; `objdump -d` verified **`0` `vmovdqa (%rsp)`** across the entire binary).
   - Updated `pgo` target to train HCE (`t=1/2`) + Stage 2 (`net.nnue`, `t=1/2`) + Stage 1 (`net_s1_200.nnue` / `fallback`, `t=1`) via `nnue-bench-pgo` with `-fprofile-update=prefer-atomic`.

### Verification & Uncontended ABBA Results (i5-12500H, `mask_t1=0x1`, `--pairs 3` = 12 runs/workload)
- **Strict 0-diff parity**: **120/120** deterministic search-tree oracle checks exact (`20×4` UCI d11 + `10×4` CLI d12 across `net.nnue`, `net_s1_200.nnue`, `fallback`, HCE), `parity` **10/10**, `eval-parity` **718/718 (`max_diff=0`)**, `see-parity` **352/352**, `search-parity` **12/12 EXACT (`64,919`)**, `suite 5` **25/25 OK**, `gen_nnue_reference --run-parity` + real `net.nnue`/`net_s1_200.nnue` **`max_diff=0` (`AVX2-VNNI`)**, `unittest tests.test_cpp_nnue_parity` **4/4 OK**.

| Workload | Baseline PGO Med NPS (CV) | Phase 8 Dual-PGO Med NPS (CV) | Speedup (med / mean) | 0-Diff / Microbench |
| :--- | ---: | ---: | :--- | :--- |
| `s2_d13` (`t=1`) | 1,483,215 (5.55%) | **1,951,168** (10.61%) | **`1.315×` (+31.55% / +25.99%)** | `0-DIFF(410596)` \| `fwd 61.0→39.0ns`, `ref 568.9→74.2ns` |
| `s2_d14` (`t=1`) | 1,362,751 (5.01%) | **1,667,810** (4.98%) | **`1.224×` (+22.39% / +22.54%)** | `0-DIFF(814462)` \| `fwd 59.5→40.8ns`, `ref 561.2→74.3ns` |
| `s2_time_500` (`t=1`) | 1,302,968 (1.49%) | **1,568,214** (2.39%) | **`1.204×` (+20.36% / +21.40%)** | `avgD 32.23→32.68` (**+0.45 ply**) |
| `s2_time_1000` (`t=1`) | 1,334,975 (1.65%) | **1,631,456** (1.17%) | **`1.222×` (+22.21% / +22.52%)** | `avgD 34.10→34.58` (**+0.48 ply**) |
| `s2_t4_d14` (`t=4`) | 6,263,424 (6.44%) | **7,280,636** (4.35%) | **`1.162×` (+16.24% / +20.65%)** | `fwd 57.2→39.5ns`, `ref 551.5→75.0ns` |
| `s2_t8_d15` (`t=8`) | 9,599,026 (4.57%) | **11,837,086** (4.51%) | **`1.233×` (+23.32% / +23.87%)** | `fwd 58.3→37.3ns`, `ref 649.2→73.9ns` (**8.8×**) |
| `s2_t4_time_500` (`t=4`) | 5,447,628 (15.09%) | **6,336,133** (11.53%) | **`1.163×` (+16.31% / +16.95%)** | `avgD 33.22→33.75` (**+0.53 ply**) |
| `s2_t8_time_500` (`t=8`) | 8,960,097 (5.10%) | **10,441,055** (5.72%) | **`1.165×` (+16.53% / +17.63%)** | `avgD 33.23→33.68` (**+0.45 ply**) |
| `s1_d13` (`t=1`) | 1,779,584 (5.03%) | **2,118,784** (3.66%) | **`1.191×` (+19.06% / +19.58%)** | `0-DIFF(480276)` \| `fwd 33.8→22.6ns`, `ref 330.1→262.4ns` |
| `s1_d14` (`t=1`) | 1,794,671 (5.03%) | **1,971,040** (1.75%) | **`1.098×` (+9.83% / +11.46%)** | `0-DIFF(740883)` \| `fwd 33.5→23.0ns`, `ref 320.5→264.2ns` |
| `hce_d13` (`t=1`) | 1,465,198 (3.76%) | **1,530,481** (1.93%) | **`1.045×` (+4.46% / +5.25%)** | `0-DIFF(554230)` |

## Phase 9 — Non-0-Diff Stage 2 NNUE & Core Search Optimization (Waves A2 + B + C + D)

Applied across 8 source files under `cpp_engine/src/` (`tt.{h,cpp}`, `nnue.cpp`, `see.cpp`, `search_context.h`, `heuristics.{h,cpp}`, `search.cpp`), targeting Stage 2 (`net.nnue`) and core search/MovePicker/cache efficiency without modifying Stage 1 (`H=256, KB=1`) architecture. All board/movegen, HCE eval, SEE, and NNUE evaluation math remain **100% 0-cp bit-exact**.

### Architectural Changes
1. **Wave A2 — 64B 6-Way SIMD SOA Transposition Table + 0-Diff NNUE Null Fast-Path (`src/tt.{h,cpp}`, `src/nnue.cpp`)**:
   - Replaced 16B 4-way TT with `alignas(64)` 64B 6-way SOA `TTCluster` (`uint16_t key16[6]` + `alignas(8) TTEntryData data[6]`, **+50% TT capacity/MB**, zero 8T false sharing, 1-cycle power-of-2 index).
   - Single-instruction SSE2 `_mm_cmpeq_epi16` + `_mm_movemask_epi8` key match in `probe()` with immediate miss exit (no `age`/`rv` math on probes) and single aligned 64-bit `movq` reads/writes per entry.
   - Added 5-line inline `NNUE_DIRTY_NULL_FLAG` slot-alias fast path in `nnue_forward_core` (0-diff, leaving the hot 1-ply normal fused path untouched).
2. **Wave B — Staged MovePicker, QS TT & Lazy Pins (`src/search_context.h`, `src/heuristics.{h,cpp}`, `src/search.cpp`)**:
   - Added `MP_KILLER_1 → MP_KILLER_2 → MP_COUNTER_MOVE` stages (with fast `is_pseudo_legal_quiet`) before `MP_GEN_QUIETS` (skipping ~19% of `gen_quiets` + `score_quiets` calls), short-circuiting straight to `MP_BAD_CAPTURES` when `skip_quiets` is set.
   - Depth-scaled quiet partial insertion sort (`max(-14000, -300 * depth)`), lazy capture `pick_best`, QS `STAGE_QSEARCH_TT` before `generate_captures`, omitted `has_upcoming_repetition` in QS, and `LINE_BB`-guarded lazy `pinned_pieces` in both `search_node` and QS.
3. **Wave C — SF19 Fast `see_ge` & Precomputed LMR Table (`src/see.cpp`, `src/search_context.h`, `src/search.cpp`)**:
   - Unrolled `P→N→B→R→Q→K` LVA ladder with early break before X-ray magics and cold out-of-line pinned/promo slow paths (**352/352 exact `see-parity`**).
   - Precomputed `alignas(64) int16_t lmr_table[2][64][64]` + 64-bit fixed-point reciprocal multipliers (`lmr_dyn_mul`, `allnode_mul`) eliminating duplicate LMR calculation between `prune_shallow_quiet_noncheck` and `compute_lmr_reduction`.
4. **Wave D — Compact SF19 History Layout (`src/search_context.h`, `src/heuristics.{h,cpp}`, `src/search.cpp`)**:
   - Consolidated 5× `cont_hist` (`5.625 MiB`) → 1× `[12][64][12][64]` (`1.125 MiB`, SF19 4 plies `{1,2,4,6}`) with O(1) stack row pointers (`cont_hist_ptrs`, `cont_corr_ptrs`, keeping `SearchStackEntry == 32B`).
   - Compacted `pawn_history` (`3.0 MiB → 768 KiB`, `512` entries, removing `pawn_dirty` & `PAWN_HIST_UNINIT`), unified `main_history[2][4096]` (`16 KiB` L1d), shared compact `cont_corr` (`1.125 MiB/thr → 576 KiB` shared), and dropped redundant `c3..c5`/butterfly re-reads in `prune_shallow_quiet_noncheck`.
   - Total history working set (`cont_hist + pawn_hist + pawn_dirty + cont_corr`): **`9.75 → 2.44 MiB` (4.0× @ 1T)** and **`17.63 → 2.44 MiB` (7.2× @ 8T)**.

### Verification & Uncontended ABBA Results (i5-12500H, Dual-PGO, `mask_t1=0x1`, `--pairs 2`)
- **Build & Parity**: `0` compiler warnings (`-Wall -Wextra -Wshadow`), `0` `vmovdqa (%rsp)`, `0` CRCRLF; `parity` **10/10**, `eval-parity` **718/718 (`max_diff=0`)**, `see-parity` **352/352**, `suite 5` **25/25 OK** (`1.59s`), `gen_nnue_reference --run-parity` (Stage 1 / Stage 2 / fallback all **`max_diff=0`, `AVX2-VNNI`**), `unittest tests.test_cpp_nnue_parity` **4/4 OK**.
- **240-Game Paired Fixed-Movetime Match vs Wave 3 (`b73a746`, Stage 2 `net.nnue`, `25ms/move`, `Hash 16MB`, 4 pinned physical P-cores)**: `score = 0.512` (**`+8.7 ± 27.5 Elo`**, `penta = [4, 26, 56, 28, 6]`), in-game NPS `1.830M → 1.939M` (**`1.060×`**), in-game avg depth `14.75 → 14.90` (**`+0.15 ply`**).

| Workload (Stage 2 `net.nnue`) | vs Wave 3 (`b73a746`) | vs Original Pre-Phase-8 Baseline | Phase 9 Med NPS / Depth |
| :--- | :---: | :---: | :--- |
| `s2_time_500` (`t=1`) | **`1.054×` (+5.36%)** | **`1.294×` (+29.37%)** | `1.71–1.86M` \| `avgD 32.18 → 33.02 (+0.84 ply)` |
| `s2_time_1000` (`t=1`) | **`1.058×` (+5.76%)** | **`1.284×` (+28.40%)** | `1.67–1.84M` \| `avgD 34.00 → 34.80 (+0.80 ply)` |
| `s2_d14` (`t=1`) | **`1.065×` (+6.46%)** | **`1.364×` (+36.39%)** | `2.00M` (nodes `814k→661k -18.9%`, wall **`1.68×`**; `ref 540→72.4ns` **7.46×**) |
| `s2_t4_time_500` (`t=4`) | **`1.074×` (+7.39%)** | **`1.262×` (+26.25%)** | `7.55–7.77M` \| `avgD 33.25 → 34.08 (+0.83 ply)` |
| `s2_t8_time_500` (`t=8`) | **`1.065×` (+6.51%)** | **`1.303×` (+30.32%)** | `12.35–12.46M` \| `avgD 30.70 → 34.00 (+3.30 ply)` |

## Phase 10 — Official C++ HCE v5b Promotion (`+13.29 ± 8.38 Elo`, `SPRT H1✅`, 2026-12-28)

Promoted the original redesigned C++ Classical HCE (**`v5b_90_106_nn20`**) to the **official default C++ HCE baseline** (`chess_cpp.exe`, `src/hce_params_redesign.h` + `src/hce_redesign_eval.h`). Future HCE experiments build against this baseline via `mingw32-make pgo-cand` (`-DUSE_HCE_CANDIDATE`, `src/hce_params_candidate.h` → `chess_cpp_cand.exe`), while legacy Python/Numba 0-cp parity remains verifiable via `mingw32-make legacy` (`-DUSE_LEGACY_HCE` → `chess_cpp_legacy.exe`).

### Architecture & Training Summary (`v5b`)
- **Full 736 file-asymmetric PST preserved** (Pawn ranks 2–7 + full 64-square asymmetric N/B/R/Q/K) + **28 nonzero original algorithmic feature weights** (`EXTRA_MG_WEIGHTS` 17 + `EXTRA_EG_WEIGHTS` 11 in `src/hce_redesign_eval.h`: unstoppable passer, OCB/rook/queen endgame structure, king-wing open files, connected passers, bad-bishop/pinned-minor terms) + **A3 upgraded endgame scale factors** + **phase taper recalibration** (`MG_TAPER_SCALE = 90`, `EG_TAPER_SCALE = 106`).
- Total independent numeric HCE params: `1,199` (`+30` / `+2.57%` vs legacy `1,169`). Match-SPSA dynamic terms (`KING_DANGER_*`, `THREAT_*`, `PASSED_PATH_*`, `SPACE_*`, `TEMPO_BONUS`, `IMBALANCE_*`) preserved from baseline during static fit.
- Trained on `2,455,219` leakage-free positions from `tuner/data/hce/dataset_epd_wdl_20m.npz` (pure WDL + `0.20` `net.nnue` distillation); passed **15/15 sub-buckets** across all three pure-WDL gates (`Holdout Z=-39.85`, `val_pgn Z=-28.58`, `val_zurichess Z=-19.20`).
- Verification: `STS-v6` (`1,188` pos @ `n50000`) **`79.92% → 81.20%` (`+1.28%`, Best1 `699 → 732` `+33`)**, 7 EPD suites (`452` pos @ `n100000`) **`188/452 → 195/452` (`+7`)**, `500/500` full & lazy mirror symmetry (`max_diff=0`), `suite 5` PASSED.

### Official Acceptance Match (`NewHCE_v5b` vs Legacy `OldHCE`, `n100000`, TT=64 MB)
PGN: `tournament_analysis/new_vs_old_hce_v5b_n100k.pgn`

| Metric | Result |
| :--- | :--- |
| Games / Pairs | **2,458 games** (1,229 color-swapped pairs) |
| W-D-L (`NewHCE_v5b`) | **537W - 1,478D - 443L** (**51.91%**, `+94` net wins, Draw `60.1%`) |
| White / Black Split | White `310W-719D-200L` (`54.48%`) \| Black `227W-759D-243L` (`49.35%`) |
| Pentanomial `[LL, LD, DD/WL, WD, WW]` | **`[35, 263, 548, 339, 44]`** |
| Elo (pentanomial 95% CI) | **`+13.29 ± 8.38 Elo`** (`[+4.91, +21.67]`, **`LOS = 99.91%`**) |
| `SPRT[+0, +5]` | **`LLR = +2.964` (`H1 Accepted ✅`)** |
| `SPRT[+0, +10]` | **`LLR = +4.553` (`H1 Accepted ✅`)** |
| `SPRT[-5, +0]` / `SPRT[-3, +3]` | **`LLR = +4.337` (`H1✅`)** / **`LLR = +4.381` (`H1✅`)** |

### Reusable Phase-1 & v8 Structural CUDA Tuner (`cpp_engine/tools/hce_cuda_tuner/`)
- `export_datasets.py`: Leakage-free official `split_dataset_indices` exporter supporting `--exclude-seed` / `--exclude-n` to carve 100% unseen fresh training shards from `tuner/data/hce/dataset_epd_wdl_20m.npz` (`6M` positions exported in ~22s).
- `extract_features.cpp`: 12-thread AVX2 C++ feature extractor targeting `tuner/data/hce` (extracts `1,123` exact linear features vs official `v5b`: `1,052` core `v5b` + `36` mathematically independent `IMBALANCE_QUADRATIC` lower-triangle + `35` pure static `DEFAULT_EVAL_WEIGHTS` terms, verified `0`-cp mismatch via `--self-check`). Optionally runs per-thread C++ AVX2-VNNI Stage-2 NNUE fixed-node search (`search_nodes`, `search_stride`, e.g. `1,500` nodes → depth ~8–10) to emit quiet-filtered search-distilled labels.
- `train_phase1_cuda.py` / `run_phase1.py`: Streaming CSR PyTorch CUDA trainer enforcing triple pure-WDL validation gates (15/15 sub-buckets across `Holdout`, `val_pgn`, `val_zurichess`), orthogonal material-neutral constraints on `ΔOURS[pt][P] + ΔTHEIRS[pt][P]`, frequency-adaptive L2 anchoring to official `v5b`, frozen coupled `EW_BLOCKED_STORM`, and direct emission of `cpp_engine/src/hce_params_candidate.h`.
- `src/hce_v8_structural.h` + `extract_v8_features.cpp` + `train_v8_cuda.py`: Opt-in (`HAS_HCE_V8_STRUCTURAL`, zero impact on official `v5b` / legacy) Tier-1 King-Relative Horizontally-Mirrored Piece-Square Tables (Mini-HalfKP L1 SWAR: `OWN_KPST_P[2][48]`, `ENE_KPST_P[2][48]`, `OWN_KPST_NP[4][64]`, `ENE_KPST_NP[4][64]`, `KING_REL_K[64]`, zero-mean constrained) + Tier-2 compile-time pruned zero-PEXT structural features (`PASS_FREE_SAFE_R6`, `PASS_BLOCKED_R6`, `UNCONTESTED_OUTPOST_N`, `CENTRAL_OUTPOST_B`, `ROOK_ON_WEAK_PAWN`, `EARLY_QUEEN_OUT`, `DOUBLED_ISOLATED`, `BISHOP_PAIR_VS_NO_B`).
- `export_v9_nonlinear_data.py` + `extract_v9_nonlinear.cpp` + `train_v9_nonlinear.py`: Differentiable PyTorch CUDA non-linear autograd + MultiPV=4 move-ranking tuner targeting `KING_DANGER_*` (exact quadratic `ReLU(d-thr)^2`), `THREAT_*`, `SPACE_*`, and `PASSED_PATH_*` directly on QSearch-quiet real-game/on-policy leaves labeled by 12-thread AVX2-VNNI Stage-2 `net.nnue` search (`MAE = 0.431 cp` exact PyTorch-vs-C++ parity across 470,665 `val_pgn` positions).
- `export_v10_datasets.py` + `extract_v10_unified.cpp` + `train_v10_cuda.py`: Final large-sample unified offline CUDA tuner training on **9.86M zero-leakage positions** (`8.83M` `dataset_epd_wdl_20m` train + `1.03M` disjoint real-game `val_pgn`, `4 B/nnz` streaming `np.memmap` CSR, `0`-cp `--self-check`), jointly co-adapting `v5b` core static tables, clean `THREAT_*`, and `v8b` Mini-HalfKP + 8 pruned Tier-2 features while strictly freezing `KING_DANGER_*`, `IMBALANCE_QUADRATIC`, `PASSED_PATH_*`, `SPACE_*`, and `TEMPO_BONUS` for Match-SPSA. All 5 `v10` candidate headers are saved under `cpp_engine/src/v10_headers/` for one-line switching in `tournament_colab_runner_v10_hce.ipynb`.
- `export_v11_onpolicy.py` + `relabel_nnue_search.cpp` + `extract_v11_distill.cpp` + `train_v11_cuda.py`: **NNUE D7 Shallow-Search Distillation + 4-Bucket King-Relative PST (`HAS_HCE_V11_KING_BUCKETS`)** tuner. Uses 12-thread C++ AVX2-VNNI `net.nnue` (`SCReLU 10x768->512x2->8`) at **`2,500` nodes (`avgD = 6.95`, `5,689 pos/s`)** to relabel **2.61M zero-leakage positions** (`321k` fresh on-policy `v10` `200k`-node game positions + `1.09M` real `val_pgn` + `1.20M` `epd`, filtering to `2.25M` quiet-best non-mate leaves), upgrading `hce_v8_structural.h` to 4 king-geometry buckets (`castled wing / center-uncastled / ranks 3–4 / ranks 5–8`, `21.5 KB` L1 SWAR, ~0% extra NPS vs `v10_joint_v8`) while strictly freezing `KING_DANGER_*`, `THREAT_*`, `IMBALANCE_QUADRATIC`, `PASSED_PATH_*`, `SPACE_*`, and `TEMPO_BONUS`. Sweeps `lambda ∈ {0.95, 0.80, 0.65, 0.50, 0.35, 0.20}` plus a 1-bucket ablation control (`v11_1b_lam80`); all 7 headers are saved under `cpp_engine/src/v11_headers/` for one-line switching in `tournament_colab_runner_v10_hce.ipynb`.
- `export_v12_datasets.py` + `extract_v12_distill.cpp` + `train_v12_cuda.py`: **NNUE D8 (`5,000`-node) Distillation + Two-Tier Zero-Bias Contradiction Cleaning** anchored directly on `v11_kb_lam80` (`-DUSE_HCE_CANDIDATE`, `--self-check` `1817/1817` `0`-cp diff). Relabels **3.31M zero-leakage positions** (`1.38M` organized `v11/v10/v1-v9/nnue/external` PGNs + `46k` real-world `assistant.py` deep-search logs + `1.08M` `pgn1m` + `800k` `epd`) with `net.nnue` @ `5,000` nodes (`avgD = 8.33`, `2.95M` quiet-best leaves), applying Tier-1 hard-drop on extreme opposite-WDL blunders (`|score| ≥ 450` opposite decisive WDL: `0.07%` onpol / `0.12%` pgn1m / `1.70%` epd) and Tier-2 soft dynamic `λ_i` reweighting on moderate conflicts (`2.96%` / `3.63%` / `9.48%`) with pure NNUE D8 (`λ=1.0`) on `assistant` logs. Trains `lambda ∈ {0.70, 0.75, 0.80, 0.85, 0.90, 0.95}` under `cpp_engine/src/v12_headers/`.

### Phase 10c — `v11` NNUE D7 Distillation + 4-Bucket King-Relative PST Offline Sweep (2.25M Quiet-Best Leaves)

| Candidate | `lambda` (NNUE / WDL) | Arch | Held-Out `NNUE D7 Z` (MAE cp) | `val_pgn` Pure-WDL Gate (`std`) | `val_zuri` Pure-WDL | Worst Slice `wZ` |
| :--- | :---: | :---: | :---: | :--- | :---: | :---: |
| `v11_kb_lam95` | `0.95 / 0.05` | 4-Bucket KB | `-27.5` (`231.0→227.8`) | `Z = -36.87` (`dMSE -0.000727`, `1.021×`) | `Z = -21.93` | `+3.14` |
| `v11_kb_lam80` | `0.80 / 0.20` | 4-Bucket KB | **`-28.6`** (`231.0→228.1`) | `Z = -43.63` (`dMSE -0.000814`, `1.018×`) | `Z = -21.14` | `+0.27` |
| `v11_kb_lam65` | `0.65 / 0.35` | 4-Bucket KB | `-28.1` (`231.0→228.7`) | **`Z = -50.31`** (`dMSE -0.000879`, `1.014×`) | **`Z = -22.20`** | `-0.12` (15/15✅) |
| **`v11_kb_lam50`** ⭐ | `0.50 / 0.50` | 4-Bucket KB | `-26.6` (`231.0→229.2`) | **`Z = -52.84`** (`dMSE -0.000913`, `1.011×`) | `Z = -20.24` | **`-0.55`** (15/15✅) |
| `v11_kb_lam35` | `0.35 / 0.65` | 4-Bucket KB | `-23.4` (`231.0→230.0`) | **`Z = -51.73`** (`dMSE -0.000926`, `1.007×`) | `Z = -17.16` | `-0.53` (15/15✅) |
| `v11_kb_lam20` | `0.20 / 0.80` | 4-Bucket KB | `-23.5` (`231.0→228.4`) | **`Z = -53.50`** (`dMSE -0.000931`, `1.015×`) | `Z = -13.49` | `+0.26` |
| `v11_1b_lam80` (ablation) | `0.80 / 0.20` | 1-Bucket tied | `-22.4` (`231.0→229.5`) | `Z = -31.02` (`dMSE -0.000418`, `1.016×`) | `Z = -16.47` | `+4.99` |

*4-Bucket vs 1-Bucket ablation (`v11_kb_lam80` vs `v11_1b_lam80` on identical data & `lambda=0.80`): 4-Bucket King-Relative PST nearly **doubled** `val_pgn` MSE reduction (`-0.000418 → -0.000814`) and cut NNUE D7 error `Z = -22.4 → -28.6` with ~0% extra runtime cost.*

### Phase 10b — Post-`v5b` Static Fine-Tuning & Structural Feature Match Log (`n200k`, TT=64 MB vs Official `v5b`)

| Candidate | Scope & Training | `val_pgn` Pure-WDL Gate | `n200k` Match vs Official `v5b` | Pentanomial `[LL,LD,DD/WL,WD,WW]` | Verdict |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `v6_p1only` | `IMBALANCE_QUADRATIC` + static `EW` (2.5M) | `Z ≈ -1.x` | `962g`: `172W-614D-176L` (`49.79%`, `-1.44 ± 13.01 Elo`) | `[13, 112, 242, 94, 20]` | Rejected |
| `v6_p1joint` | Joint `v5b` + Phase-1 (2.5M + 0-ply NNUE) | `Z ≈ +0.5` | `578g`: `99W-378D-101L` (`49.83%`, `-1.20 ± 15.63 Elo`) | `[5, 66, 152, 58, 8]` | Rejected |
| `v7b_full_srch` | 5.89M unseen + 407k 1,500n NNUE srch + ortho `[*][P]` | `Z = -1.18` (`dMSE -0.000007`, `1.000×`) | `282g`: `44W-180D-58L` (`47.52%`, `-17.26 ± 24.99 Elo`) | `[9, 29, 75, 23, 5]` | Rejected |
| `v8b_t1t2_l2e9` | Frozen `v5b` + Tier-1 Mini-HalfKP + 8 pruned Tier-2 (5.89M) | **`Z = -14.01`** (`dMSE -0.000154`, `1.007×`, 15/15 `≤ -2.18`) | **`1,212g`**: `213W-793D-206L` (`50.29%`, **`+2.01 ± 11.56 Elo`**) | `[23, 118, 315, 129, 21]` | Saved as candidate (not promoted) |
| `v9b_kt_srch25_ln` | Differentiable Autograd `KING_DANGER + THREAT` (395k QSearch leaves + 34k MultiPV=4) | **`Z = -23.25`** (`dMSE -0.000258`, `MG -18.55`, `0.989×`) | `2,000g`: `362W-1270D-368L` (`49.85%`, `-1.04 ± 8.71 Elo`; Short `<80p` `-26`, Long `≥130p` `+17`) | `[25, 232, 490, 230, 23]` | Rejected (KS regression-to-mean shrinkage hurt short attacks) |
| `v9b_thr_ln` | Pure 17 `THREAT_*` weights only (0 `KING_DANGER` changes) | **`Z = -14.25`** (`dMSE -0.000045`, `0.999×`, 15/15 `≤ -5.21`) | `1,128g`: `186W-760D-182L` (`50.18%`, `+1.23 ± 11.29 Elo`) | `[16, 109, 310, 113, 16]` | Verified neutral/mild+; folded into `v10` |
| `v10_core_only` | 9.86M zero-leakage static core (0% NPS cost) | **`Z = -34.36`** (`dMSE -0.000287`, `1.010×`) | **`4,000g`**: `742W-2556D-702L` (`50.50%`, **`+3.47 ± 6.11 Elo`**, `SPRT[-5,0] LLR=+3.076 H1✅`) | `[50, 420, 1024, 452, 54]` | Verified non-regression (+3.5 Elo, 0% NPS cost) |
| `v10_core_thr` | 9.86M core + clean `THREAT_*` (0% NPS cost) | `Z = -24.51` (`wZ=-5.51`) | `1,644g`: `302W-1028D-314L` (`49.6%`, `-2.5 ± 10.3 Elo`, `SPRT[0,5] -0.91`) | — | Rejected (offline `THREAT` regressed vs `core_only`) |
| `v10_joint_v8` | 9.86M core + Mini-HalfKP + 8 pruned Tier-2 | **`Z = -49.16`** (`dMSE -0.000745`, `1.014×`, `wZ=-3.03`) | **`2,000g`**: `373W-1289D-338L` (`50.88%`, **`+6.08 ± 8.72 Elo`**, `SPRT[-5,0] +2.168 / [0,5] +0.905`) | `[21, 224, 478, 253, 24]` | **v10 champion** (`+6.1 Elo`; baseline for `v11` NNUE distill) |
| `v10_joint_all` | 9.86M core + `v8` + clean `THREAT_*` | **`Z = -42.54`** (`dMSE -0.000740`, `wZ=-5.08`) | `870g`: `167W-534D-169L` (`49.89%`, `-0.80 ± 13.78 Elo`) | `[13, 104, 203, 102, 13]` | Rejected (offline `THREAT` hurt `60-80p`: `-10`) |
| `v10_joint_all_1x` | Same as `joint_all`, 1× `val_pgn` weight | `Z = -26.18` (`HO Z=-35.66`) | `456g`: `81W-301D-74L` (`50.8%`, `+5.3 ± 18.6 Elo`, `SPRT[0,5] +0.17`) | — | Preliminary / low sample |
| **`v11_kb_lam65`** (`n200k`) | **NNUE D7 (`λ=0.65`) + 4-Bucket KB PST** (2.25M quiet-best) | **`Z = -50.31`** (`dMSE -0.000879`, `ZURI -22.20`, `1.014×`, 15/15✅) | **`1,228g` (`n200k`)**: `281W-740D-207L` (`53.01%`, **`+20.96 ± 11.01 Elo`**, CI `[+9.95, +31.97]`, **`SPRT[0,5] +2.944 H1✅`**, **`SPRT[0,10] +5.090 H1✅`**, **`[-3,3] +4.013 H1✅`**, **`[-5,0] +3.743 H1✅`**; Short `<80p` `+26`, Mid `80-130p` `+47`, Long `≥130p` `+1`; NPS `757.6k` vs `814.2k` **`-6.95%`**, Depth `+0.036`) | **`[14, 103, 310, 169, 18]`** | Fixed-node H1✅ (`+21.0 Elo`) |
| **`v11_kb_lam80`** 🏆 (`t300ms`) | **NNUE D7 (`λ=0.80`) + 4-Bucket KB PST** (2.25M quiet-best) | `Z = -43.63` (`NNUE Z=-28.6` best, `dMSE -0.000814`, `1.018×`) | **`2,406g` (`t300ms`)**: `516W-1468D-422L` (`51.95%`, net `+94`, **`+13.58 ± 8.50 Elo`**, CI `[+5.08, +22.08]`, `LOS=99.91%`, **`SPRT[0,5] +2.955 H1✅`**, **`SPRT[0,10] +4.575 H1✅`**, **`[-5,0] +4.289 H1✅`**, **`[-3,3] +4.346 H1✅`**; `<80p` `-4`, **`80-130p` `+62`**, **`≥130p` `+36`**; NPS `713.2k` vs `749.7k` `-4.86%`, Depth `-0.130`) | **`[39, 236, 573, 302, 53]`** | **Fixed-time H1✅ (`+13.6 Elo`, `v11` champion)** |
| `v11_kb_lam65` (`t300ms`) | NNUE D7 (`λ=0.65`) + 4-Bucket KB PST (2.25M quiet-best) | **`Z = -50.31`** (`dMSE -0.000879`, `ZURI -22.20`, `1.014×`, 15/15✅) | `4,000g` (`t300ms`): `782W-2465D-753L` (`50.36%`, net `+29`, `+2.52 ± 6.53 Elo`, CI `[-4.02, +9.05]`, `LOS=77.51%`, `SPRT[0,5] +0.009`, `[0,10] -2.231`, `[-5,0] +2.259`; `<80p` `-37`, `80-130p` `+37`, `≥130p` `+29`; NPS `703.3k` vs `758.6k` `-7.29%`, Depth `-0.219`) | `[59, 471, 926, 470, 74]` | Mild+ (absorbed `-7.3%` pre-incr NPS tax) |
| `v11_kb_lam50` (`t300ms`) | NNUE D7 (`λ=0.50`) + 4-Bucket KB PST (2.25M quiet-best) | **`Z = -52.84`** (`dMSE -0.000913`, `ZURI -20.24`, `1.011×`, 15/15✅) | `2,018g` (`t300ms`): `386W-1262D-370L` (`50.40%`, net `+16`, `+2.75 ± 8.93 Elo`, CI `[-6.17, +11.68]`, `LOS=72.74%`, `SPRT[0,5] +0.061`, `[0,10] -1.082`, `[-5,0] +1.267`; `<80p` `-13`, `80-130p` `+20`, `≥130p` `+9`; NPS `695.1k` vs `744.1k` `-6.59%`, Depth `-0.190`) | `[31, 222, 483, 246, 27]` | Mild+ (absorbed `-6.6%` pre-incr NPS tax) |

#### Local `v11` Pairwise `n300k` Matches (PGO vs PGO, Equal Architecture & NPS)

| Match (PGN) | Games (Pairs) | W-D-L (Score / Draw) | Elo (95% CI, LOS) | Pentanomial `[LL,LD,DD/WL,WD,WW]` | SPRT `[0,+5] / [-5,0]` | Length Splits (`<80p / 80-130p / ≥130p`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `v11_kb_lam65` vs `v11_kb_lam50` (`v11_lam65_vs_lam50_n300k.pgn`) | `1,166` (`583`) | `162W-832D-172L` (`49.57%` / `71.4%`) | `-2.98 ± 10.32` (`[-13.30, +7.34]`, `28.6%`) | `[14, 113, 331, 119, 6]` | `-0.990 / -0.087` | `-5 / -15 / +10` |
| **`v11_kb_lam80` vs `v11_kb_lam65`** (`v11_lam80_vs_lam65_n300k.pgn`) | `4,000` (`2,000`) | `666W-2700D-634L` (`50.40%` / `67.5%`) | **`+2.78 ± 5.94`** (`[-3.16, +8.72]`, `82.1%`) | `[47, 404, 1066, 436, 47]` | `+0.152 / +2.878` | `+0 / +35 / -3` |
| `v11_kb_lam95` vs `v11_kb_lam80` (`v11_lam95_vs_lam80_n300k.pgn`) | `4,000` (`2,000`) | `645W-2697D-658L` (`49.84%` / `67.4%`) | `-1.13 ± 5.88` (`[-7.00, +4.75]`, `35.3%`) | `[51, 412, 1073, 427, 37]` | `-2.019 / +0.763` | `-15 / +4 / -2` |

*Empirical `lambda` peak across both Colab `t300ms` vs `v5b` and local `n300k` pairwise matches: **`v11_kb_lam80`** sits at the top of an inverted-U curve (`lam50/65 < lam80 > lam95`), matching its best held-out `NNUE D7 Z = -28.6`. Even with a `-4.86%` NPS gap (`-0.130` depth), `v11_kb_lam80` passed `SPRT[0,+5]`, `SPRT[0,+10]`, `[-5,0]`, and `[-3,+3]` against `v5b` (`+13.58 ± 8.50 Elo`).*

### Phase 10d — `v12` NNUE D8 (`5,000`-Node) Distillation + Two-Tier Zero-Bias Cleaning vs `v11_kb_lam80` (2.93M Clean Leaves)

| Candidate | `lambda` (NNUE / WDL) | Delta Params | Held-Out `NNUE D8 Z` vs `v11_kb_lam80` (MAE cp) | `val_pgn` Pure-WDL vs `v11_kb_lam80` (`std`) | `Holdout` / `val_zuri` vs `v11_kb_lam80` |
| :--- | :---: | :---: | :---: | :--- | :---: |
| `v12_kb_lam70` | `0.70 / 0.30` | `3,389` | `-8.3` (`230.4→230.5`) | **`Z = -16.06`** (`dMSE -0.000155`, `1.002×`) | `+14.74` / `+5.56` |
| `v12_kb_lam75` | `0.75 / 0.25` | `3,399` | `-10.2` (`230.4→230.0`) | **`Z = -16.07`** (`dMSE -0.000151`, `1.005×`) | `+15.22` / `+7.40` |
| **`v12_kb_lam80`** | `0.80 / 0.20` | `3,423` | **`-11.0`** (`230.4→230.0`) | **`Z = -13.63`** (`dMSE -0.000127`, `1.004×`) | `+16.02` / `+6.87` |
| **`v12_kb_lam85`** | `0.85 / 0.15` | `3,460` | **`-11.6`** (`230.4→229.8`) | `Z = -10.46` (`dMSE -0.000098`, `1.006×`) | `+16.43` / `+7.14` |
| **`v12_kb_lam90`** | `0.90 / 0.10` | `3,467` | **`-12.3`** (`230.4→229.3`) | `Z = -9.70` (`dMSE -0.000091`, `1.009×`) | `+16.76` / `+9.58` |
| `v12_kb_lam95` | `0.95 / 0.05` | `3,512` | **`-12.5`** (`230.4→229.1`) | `Z = -5.18` (`dMSE -0.000050`, `1.010×`) | `+16.74` / `+9.11` |

*All 6 `v12` models strictly beat `v11_kb_lam80` on both held-out `NNUE D8` (`5,000`-node, `avgD=8.54`) and untouched real-game `val_pgn` (`470k`, all 6/6 sub-buckets improved, `std 1.002×–1.010×`) with 0% extra runtime cost (same incremental 4-bucket KPST). Shift on `Holdout`/`val_zuri` reflects reducing noisy `epd` share from `46% → 24%` in favor of high-strength on-policy/external/assistant games (`76%`).*

- **2026-12-30 Official Default Update**: Promoted **`HCE_v12_kb_lam80`** (4-Bucket Incremental KPST + NNUE D8 `5,000`-node distillation + two-tier zero-bias cleaning) to official default `src/hce_params_redesign.h` + Dual-PGO `chess_cpp.exe` (`0` warnings, `0` `.gcda`, `suite 5 PASSED`, `bench 12 1` `341,990` exact); previous `v5b` binary backed up locally as `chess_cpp_v5b_backup.exe`. Added official Stockfish `data/UHO_Lichess_4852_v1.epd` (2.63M unbalanced openings) and wired it as the default opening book for `tune_eval_match/spsa_match.py` and `tune_search/search_tuner.py`.

*Key empirical findings from Phase 10 / 10b / 10c:*
- **Breakthrough via NNUE D7 Distillation + 4-Bucket King-Relative PST (`v11_kb_lam65`)**: Combining `net.nnue` depth-7 (`2,500`-node) soft labels (`λ=0.65`) with 4-Bucket King-Relative PSTs shattered the pure-WDL static ceiling (`v10_joint_v8` `+6.1 Elo` → **`v11_kb_lam65` `+20.96 ± 11.01 Elo`**, passing `SPRT[0,+5]` and `SPRT[0,+10]` in 1,228 games, turning `v10_joint_v8`'s `80-110p` `-20` deficit into `80-130p` **`+47`**).
- **Fixed-time NPS budget & 0-diff incremental KPST optimization (completed & verified)**: Pre-optimization in-game NPS of `v11_kb_lam65` was **`-7.0%`** vs `v5b` (`756k` vs `813k`) because `eval_v8_kpst_side()` looped over all pieces per `evaluate()`. Moved 4-Bucket/1-Bucket KPST to **O(1) incremental `pos.kpst`** in `src/position.{h,cpp}` + `src/hce_v8_structural.h` (zero cache-line bloat: `Position == 256B`, `UndoEntry == 64B`; refreshes only on king bucket/flip change or castling; `0` impact on `v5b`/legacy/NNUE builds). Verified **100% 0-diff bit-exact**: `bench 13` (`521,459` nodes `10/10` exact), `bench 14` (`718,317` nodes `10/10` exact), `500/500` openings `full`/`lazy` (`max_diff=0`), `eval-bench 400` (`sink=22214907` exact, **`856.6 → 728.9 ns/eval`, `+17.5%` faster**), `verify_incremental()` (`474,483/474,483` moves exact), `suite 5` PASSED, `0` warnings; ABBA `bench 14 1` LTO NPS **`+2.04%`** (`1.348M → 1.375M`, within `-3.41%` of PGO `v5b` even before PGO).
- **Official baseline remains `v5b` (`chess_cpp.exe`)** pending fixed-time acceptance of `v11`.

## Next Steps

- **High-leverage HCE path 1 (Match-SPSA on `v5b`)**: Run C++ `match-worker` Async SPSA (`tune_eval_match.spsa_match --backend cpp`) directly on `v5b` for (a) re-aligning all 50 search parameters (`LMR`, `RFP`, `Futility`, `ProbCut`, `Aspiration`) to `v5b`, and (b) tuning the 71 non-linear/search-coupled `DEFAULT_EVAL_WEIGHTS` (`KING_DANGER_*`, `THREAT_*`, `PASSED_PATH_*`, `SPACE_*`, `TEMPO_BONUS`).
- **High-leverage HCE/NNUE path 2 (Search & Correction History)**: Expand SF19-style online Correction History (Minor / Non-Pawn W+B / Continuation CorrHist) and search pruning upgrades to correct static HCE errors dynamically inside the search tree.
- Continue Stage 2 NNUE training and benchmark updates via `tools/tournament.py`.
