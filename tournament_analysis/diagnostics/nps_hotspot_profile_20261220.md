# Classical Engine NPS Hotspot Profile (2026-12-20)

| Field | Value |
| :--- | :--- |
| Commit / Baseline | `0995a69` (reverted classical constants to `cf2579b`, read-only audit) |
| Environment | Python `3.10.6`, Numba `0.61.2`, NumPy `2.2.4`, CPU `alderlake` (`HAS_FAST_BMI2=True`, `bmi2`/`popcnt`/`lzcnt`/`avx2`) |
| Profiler Script | [`tools/profile_classical_hotspots.py`](../../tools/profile_classical_hotspots.py) |
| Warm Cache Startup | Import `1.597s` \| `SearchContext` `0.048s` \| `warmup_search_jit` `0.087s` (305 `.nb[ic]`, `15.49 MiB`) |
| Cache / Invariant Health | `0` `.numba.unresolved$` (all 4 core `.nbc` + 34 live dispatchers); `n_overloads == 1` for all 34; `0` global arrays > 1 MB (`ROOK_ATTACKS = 819,200 B`); `RO_BLOB = 255,552 / 262,144 B` |

---

## 1. Single-Thread Search NPS Baseline (30 Diverse FENs)

Suite: 30 FENs across `opening` (8), `middlegame` (8), `tactical` (8, incl. checks/promotions/pins), and `endgame` (6: rook, minor, Q+P, double-rook, K+P). TT = `64 MB`, single-thread, warm Numba cache, `reset_context()` per FEN.

| Run Mode | Total Time | Total Nodes | Q-Node Share | `TT Hits / snode` | Overall NPS | Median FEN NPS |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| Depth 11 | `0.618s` | `878,933` | `44.2%` | `0.082` | **`1,422,521`** | `1,449,124` |
| Depth 12 | `0.991s` | `1,399,155` | `44.4%` | `0.077` | **`1,411,762`** | `1,419,474` |
| Fixed 200k nodes | `3.900s` | `5,502,407` | `40.5%` | `0.087` | **`1,411,000`** | `1,349,462` |

### Category Breakdown (Depth 12 / Fixed 200k Nodes)

| Category | FENs | D12 NPS | D12 Q% | N200k NPS | N200k Nodes | N200k Q% | N200k `TT/snode` |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `opening` | 8 | `1,295,731` | `43.7%` | `1,255,299` | `1,621,080` | `41.5%` | `0.074` |
| `middlegame` | 8 | `1,529,210` | `45.6%` | `1,394,296` | `1,612,225` | `44.3%` | `0.075` |
| `tactical` | 8 | `1,398,403` | `47.2%` | `1,385,660` | `1,252,193` | `43.3%` | `0.067` |
| `endgame` | 6 | `1,817,342` | `34.4%` | `1,854,726` | `1,016,909` | `29.6%` | `0.141` |

**Representative extremes @ N200k:**
- Slowest full-search opening: `op_ruy_lopez` (`1,122,596 NPS`, `47.8%` Q, D16), `op_startpos` (`1,211,624 NPS`, `38.7%` Q, D16), `op_sicilian_najdorf` (`1,239,806 NPS`, `41.2%` Q, D15).
- Fastest endgames: `eg_kp_race` (`2,487,066 NPS`, D22), `eg_q_endgame` (`2,002,816 NPS`, D19), `eg_lucena` (`1,832,894 NPS`, D22).
- Short-circuit mates (downweighted in overall NPS): `tac_check_evasion` (64 nodes, D64, `69,242 NPS`), `eg_double_rook` (2,368 nodes, D64, `2,039,445 NPS`), `tac_bratko_1` (39,618 nodes, D64, `3,548,919 NPS`).

### Effective Per-Node Budget & Table Occupancy

- **Overall budget @ N200k:** **`708.7 ns/node`** (`1,411,000 NPS`).
- **Observed table fill per 200k-node search (30 FENs):**
  - `pawn_table` (`/ 262,144`): median `8,349`, mean `9,069.5`, max `22,133` (~`8.2%` miss rate against ~`110k` eval calls).
  - `material_table` (`/ 8,192`): median `1,217`, mean `1,169.4`, max `3,430` (~`1.1%` miss rate).
  - `pawn_dirty` (`/ 8,192` buckets): median `930`, mean `988.7`, max `2,612` (~`1.4 MiB` active `pawn_history` footprint).

### TT-Size Sensitivity (30 FENs @ N200k, Separate Run Under Light Background Load)

| TT Size | Time | Nodes | Q% | TT Hits | NPS | `ns/node` | Delta vs 1 MB |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `1 MB` | `3.890s` | `5,499,059` | `41.0%` | `273,501` | `1,413,690` | `707.4 ns` | baseline |
| `4 MB` | `4.007s` | `5,500,005` | `40.6%` | `280,457` | `1,372,555` | `728.6 ns` | `+21.2 ns` (`+3.0%`) |
| `16 MB` | `4.123s` | `5,502,178` | `40.5%` | `284,795` | `1,334,385` | `749.4 ns` | `+42.0 ns` (`+5.9%`) |
| `64 MB` | `4.185s` | `5,502,407` | `40.5%` | `285,350` | `1,314,945` | `760.5 ns` | `+53.1 ns` (`+7.5%`) |
| `256 MB` | `4.175s` | `5,502,407` | `40.5%` | `285,350` | `1,317,921` | `758.8 ns` | `+51.4 ns` (`+7.3%`) |

> Note: Run-to-run absolute NPS varied ~7% (`1.41M` vs `1.31M` at 64 MB) across concurrent system load; `@nps-opt` MUST use paired interleaved before/after runs.

---

## 2. Hot `@njit` Kernel Micro-Benchmarks

Expanded pool: **257 reachable positions** (30 suite FENs + up to 8 legal 1-ply children each); `avg caps = 2.58`, `avg quiets = 30.65`, `avg all = 32.69`, `cap samples = 218`. Tight `@njit` loops with checksum accumulation (5 repeats, median reported).

| Kernel | Median `ns/call` | Min `ns/call` | Notes |
| :--- | ---: | ---: | :--- |
| `evaluate_full (warm pawn)` | **`175.99`** | `172.60` | #1 single eval path |
| `evaluate_full (cold pawn)` | **`344.19`** | `320.65` | ~`8.2%` of evals in N200k |
| `evaluate_amt_ks_ptr` | **`103.62`** | `101.76` | **58.9%** of warm `evaluate_full` |
| `evaluate_attacks_mobility_threats` | `78.34` | `78.10` | AMT without king-danger/flank tail |
| `evaluate_passed_pawns_ptr` | `18.29` | `17.64` | Called only when `w_passed \| b_passed != 0` |
| `evaluate_pawns (hit)` | `4.32` | `4.30` | Warm L1/L2 (see cache-pressure table below) |
| `evaluate_pawns (miss/core)` | `115.23` | `114.81` | Dominant delta between warm/cold eval |
| `evaluate_material (hit)` | `6.43` | `6.42` | Recomputes `ew_sig` (6x u64 mul) per call |
| `evaluate_material (miss/fill)` | `24.08` | `23.83` | ~`1.1%` miss rate |
| `gen_pseudo_legal_moves_raw` | `43.16` | `42.81` | Combined generator |
| `gen_pseudo_legal_captures_raw` | `14.67` | `14.62` | Main + QS |
| `gen_pseudo_legal_quiets_raw` | `34.39` | `34.21` | Main nodes |
| `gen_evasions_raw (in-check)` | `14.92` | `14.58` | 8 dedicated in-check FENs |
| `make_move + unmake_move_undo` | **`31.35`** | `31.27` | `make` `424` insns / `360B` stk vs `unmake` `119` insns |
| `see (_see_core_raw)` | `70.49` | `68.04` | **Not called by search hot paths** (`6` NRT refs) |
| `see_ge (_see_ge_core_raw)` | **`12.62`** | `12.53` | Search/QS/MovePicker hot path (`0` NRT) |
| `is_square_attacked_with_occ` | `4.11` | `4.09` | Zero-NRT PEXT check |
| `is_move_pseudo_legal_raw` | `7.94` | `7.92` | TT move verification |
| `get_pinned_pieces_ptr` | `3.59` | `3.57` | Very fast ray scan |
| `probe_tt_snapshot (hit, warm)` | `5.07` | `5.05` | L1-resident 257 keys |
| `probe_tt_snapshot (miss, warm)` | `3.01` | `2.99` | L1-resident 257 keys |
| `store_tt_raw (update, warm)` | `8.93` | `8.92` | L1-resident 257 keys |
| `score_quiets (ply=3, LPH, warm)` | **`212.08`** | `206.60` | `6.94 ns/mv` (`30.6` mv) |
| `score_quiets (ply=8, no LPH, warm)` | **`173.24`** | `171.69` | `5.67 ns/mv` (`30.6` mv) |
| `score_captures_lazy_raw` | `9.95` | `8.86` | `3.86 ns/mv` (`2.6` mv) |
| `score_qs_captures_only_raw` | `9.58` | `9.41` | `3.71 ns/mv` (`2.6` mv) |
| `get_rook_attacks (PEXT)` | `1.15` | `1.15` | Hardware `pextq` + row ptr |
| `get_bishop_attacks (PEXT)` | `0.99` | `0.98` | Hardware `pextq` + row ptr |
| `fast_is_repetition_raw` | `2.50` | `1.71` | L1 `RP_EVAL_SCRATCH` scan |
| `has_upcoming_repetition_raw` | `20.48` | `20.17` | Cuckoo scan (`hmc=12, ply=10`) |
| `apply_corr_inline_raw` | `9.30` | `7.18` | 4 correction tables + cont corr |
| `init_opponent_check_info` | `8.32` | `7.19` | Lazily computed per node |

### Realistic Cache-Pressure Micro-Benchmarks (Random Working Sets)

| Benchmark | Median `ns/call` | Per-Move / Note |
| :--- | ---: | :--- |
| `TT 64MB random probe hit (no pref)` | `37.30` | `+32.2 ns` vs warm L1 |
| `TT 64MB random probe hit (pref+1)` | `31.72` | Prefetch saves `5.6 ns` in tight loop |
| `TT 64MB random probe miss (no pref)` | `25.41` | `+22.4 ns` vs warm L1 |
| `TT 64MB random store (no pref)` | **`58.57`** | `+49.6 ns` vs warm L1 |
| `score_quiets ply=8 cold (128 p_bk)` | **`266.26`** | `8.71 ns/mv` (`+54%` vs warm) |
| `score_quiets ply=8 cold (8192 p_bk)` | **`349.62`** | **`11.43 ns/mv` (`2.02x` vs warm!)** |
| `score_quiets ply=8 clean pawn_dirty` | `226.94` | `7.42 ns/mv` (`cont_hist` 5.9 MB cold only) |
| `pawn_table hit (256 slots)` | `4.11` | L1/L2 hit |
| `pawn_table hit (4096 slots)` | `4.37` | L2 hit |
| `pawn_table hit (65536 slots)` | `7.56` | L3/DRAM pressure (`4 MiB` subset) |

---

## 3. Estimated Search Time-Share Model (`708.7 ns/node` @ N200k)

Model anchored on measured `q_node_share = 0.405` (`s_share = 0.595`), `TT/snode = 0.087`, and `pawn_table` miss rate `~0.08` (`eval_ns_eff = 189.45 ns`).

| Component | Est. `calls/node` | Warm `ns/call` | Warm `ns/node` | `% of 708.7 ns` | Notes |
| :--- | ---: | ---: | ---: | ---: | :--- |
| `evaluate` (warm+cold pawn mix) | `0.55` | `189.4` | **`104.2`** | **`14.7%`** | #1 CPU consumer |
| `score_quiets` | `0.25` | `173.2` (`266–350` cold) | **`43.3`** (`66–87` cold) | **`6.1%`–`12.3%`** | #2 CPU consumer under real cache pressure |
| `make_move + unmake_move` | `0.95` | `31.4` | **`29.8`** | **`4.2%`** | Entry spill overhead in `make_move_undo_raw` |
| `see_ge` (cap ordering + pruning + QS) | `1.60` | `12.6` | **`20.2`** | **`2.8%`** | Already zero-NRT |
| `gen_quiets` (main nodes) | `0.27` | `34.4` | `9.2` | `1.3%` | Clean, `24B` stack, `0` calls |
| `gen_captures` (main + QS) | `0.61` | `14.7` | `8.9` | `1.3%` | Clean, `32B` stack, `0` calls |
| `has_upcoming_repetition` (Cuckoo) | `0.35` | `20.5` | `7.2` | `1.0%` | Only when `hmc >= 3 && alpha < 0` |
| `fast_is_repetition + apply_corr` | `0.95` | `7.6` | `7.2` | `1.0%` | L1 resident |
| `store_tt_raw` | `0.70` | `8.9` (`58.6` DRAM) | `6.3` (`41.0` DRAM) | `0.9%` (`5.8%`) | DRAM write-miss sensitivity |
| `is_square_attacked` | `1.40` | `4.1` | `5.8` | `0.8%` | Hardware PEXT |
| `probe_tt_snapshot` | `1.00` | `5.1` (`31.7` DRAM) | `5.1` (`31.7` DRAM) | `0.7%` (`4.5%`) | Partially hidden by `prefetch_tt_raw` |
| `score_captures` (main + QS) | `0.46` | `9.6` | `4.4` | `0.6%` | `2.6` avg caps |
| `is_move_pseudo_legal` | `0.45` | `7.9` | `3.5` | `0.5%` | TT move check |
| `get_pinned_pieces` | `0.80` | `3.6` | `2.9` | `0.4%` | Fast ray scan |
| `init_opponent_check_info` | `0.27` | `8.3` | `2.2` | `0.3%` | Lazy per node |
| `gen_evasions` | `0.05` | `14.9` | `0.7` | `0.1%` | ~5% in-check |
| **Warm-L1 kernel subtotal** | — | — | **`260.8`** | **`36.8%`** | Excluding cold history/TT DRAM & node frame |
| **Cold TT + history cache delta (est.)** | — | — | **`~75–115`** | **`~11%–16%`** | TT sweep `+53 ns/n`, cold `score_quiets` `+23–44 ns/n` |
| **Remaining control/frame/helpers** | — | — | **`~330–370`** | **`~47%–52%`** | `_search_raw` + `preloop` + `finalize` + QS + MovePicker + LMR + `post_heur` (huge stack frames & `idiv`/`div`) |

---

## 4. Native x86-64 Assembly & LLVM IR Audit

Compiled in-memory clones (`cache=False`, native body only — excluding cpython wrappers):

| Function | Insns | Stack (`B`) | `callq` | `idiv` | `div` | `pext` | `popcnt` | `tzcnt` | `(%rsp)` Ops | `NRT` |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `evaluation._evaluate_amt_ks_ptr` | **`2,263`** | **`504`** | `0` | `0` | `0` | `18` | `70` | `14` | **`662`** (`29.3%`) | `0` |
| `evaluation._evaluate_position_raw` | `1,207` | **`600`** | `10` | `0` | `4`* | `0` | `15` | `4` | **`370`** (`30.7%`) | `0` |
| `search._search_raw` | **`2,310`** | **`1,528`** | `30` | **`1`** | `0` | `1` | `0` | `2` | **`1,017`** (`44.0%`) | `0` |
| `search._quiescence_search_raw` | `1,916` | **`888`** | `32` | `0` | `0` | `6` | `4` | `7` | **`610`** (`31.8%`) | `0` |
| `search._search_preloop_prune_raw` | `1,852` | **`632`** | `13` | `0` | `0` | `4` | `5` | `5` | **`505`** (`27.3%`) | `0` |
| `search._update_post_search_heuristics` | `1,897` | `296` | `2` | `0` | **`6`** | `0` | `0` | `0` | `206` | `0` |
| `search_heuristics._score_quiets_raw` | `731` | **`360`** | `2` | **`1`** | **`1`** | `4` | `0` | `4` | **`202`** (`27.6%`) | `0` |
| `search._compute_lmr_reduction_jit` | `549` | `136` | `1` | **`4`** | **`4`** | `0` | `0` | `0` | `46` | `0` |
| `search._prune_shallow_quiet_noncheck_jit` | `507` | `232` | `1` | **`3`** | **`2`** | `0` | `0` | `0` | `73` | `0` |
| `search._get_next_move_jit` | `570` | `424` | `5` | `0` | `0` | `0` | `0` | `0` | `143` | `0` |
| `see._see_ge_core_raw` | `526` | `160` | `0` | `0` | `0` | `5` | `0` | `2` | `88` | `0` |
| `see._see_core_raw` | `484` | `200` | `2` | `0` | `0` | `5` | `0` | `2` | `93` | **`6`** |
| `transposition_table.store_tt_raw` | `498` | `40` | `0` | `0` | `0` | `0` | `0` | `0` | `71` | `0` |
| `board_operations.make_move_undo_raw` | `424` | **`360`** | `1` | `0` | `0` | `0` | `0` | `0` | **`120`** (`28.3%`) | `0` |
| `board_operations.unmake_move_undo_raw` | `119` | `152` | `1` | `0` | `0` | `0` | `0` | `0` | `24` | `0` |
| `move_generator.generate_pseudo_legal_captures_raw` | `404` | `32` | `0` | `0` | `0` | `4` | `7` | `15` | `16` | `0` |
| `move_generator.generate_pseudo_legal_quiets_raw` | `300` | `24` | `0` | `0` | `0` | `4` | `7` | `13` | `18` | `0` |
| `pawns._evaluate_side_pawns` | `209` | `64` | `0` | `0` | `0` | `0` | `3` | `1` | `35` | `0` |

*\*Note: In the `cache=False` clone of `evaluation._evaluate_position_raw`, `_evaluate_amt_ks_ptr` was inlined into the clone, placing the 4 `div` instructions from `evaluation.py:720,724` (`KING_DANGER_OUT_MG_DEN` / `KING_DANGER_OUT_EG_DEN`) into that row.*

### Global Table & Cache Health
- `cache=False` decorators remaining: only perft helpers (`core.py:21`, `39`, `51`).
- Largest global ndarray: `move_generator.ROOK_ATTACKS` = `819,200 B` (`<= 1,000,000 B`).
- `engine_types._RO_BLOB`: `255,552 / 262,144 B` (`97.5%` full; only `6,592 B` headroom!). **Duplicate key** `("chess_manhattan_dist", 16384)` at `engine_types.py:66-67` wastes `16,384 B`.
- Disk `.nbc` `.numba.unresolved$` = `0` for `_search_raw`, `_quiescence_search_raw`, `_search_preloop_prune_raw`, `_lazy_smp_helper_loop_jit`.

---

## 5. Ranked Top 5 Strictly Zero-Tree-Change NPS Optimization Candidates

All 5 candidates preserve:
- **Exact search tree & exact node counts** at depth 12+ (`0 / 30` mismatch)
- **Exact Perft** (Startpos D5 & Kiwipete D5)
- **Globals `<= 1 MB`** and **`0` `.numba.unresolved$`** (`n_overloads == 1`)
- **Ranks 1, 2, and 4 do NOT touch `search.py`**, enabling fast prototyping with minimal cache churn.

### Rank 1: `search_heuristics.py` — Inline piece-specific check mask + hoist loop-invariant `ply` LPH scaling & drop dead `idivq`/`divl`
- **Files / Functions / Lines:**
  - `chess_engine/classical/search_heuristics.py:448-454` (`_score_one_quiet_core`)
  - `chess_engine/classical/search_heuristics.py:392-408` (`_score_quiet_check_bonus_ptr` — **note:** keep its exported signature since `parallel_warmup.py` references it)
  - `chess_engine/classical/search_heuristics.py:471-536` (`_score_quiets_raw`, esp. `515-530`)
- **Evidence:**
  - On 257 positions (`7,859` quiet moves), `check_sq_all & to_bb` triggers `278` times but only `73` (`26.3%`) match the moving piece's check square — **`205 / 278` (`73.7%`) are false-positive 15-arg Win64 stack calls** to `chess_fn_score_quiet_chk`.
  - ASM (`search_heuristics__score_quiets_raw.s:360-445`) shows an **indirect jump table `jmpq *(%rdi,%rdx,8)`** on loop-invariant `ply` inside the `in_lph` loop, plus a **dead `else:` branch containing `idivq` + `divl`** (`LOW_PLY_HISTORY_SIZE == 5`, `ply >= 0`), plus repeated per-move checks of loop-invariant `ph_state & 1` and `(threat_pawn | threat_rook_lvl | threat_queen_lvl) != 0`.
  - `_score_quiets_raw` is #2 CPU consumer: `173 ns` warm, **`266–350 ns` cold** (`6.1%–12.3%` of total runtime).
- **Proposed change:**
  - Check piece-specific `check_sq_{pawn,knight,bishop,rook,queen}` inline in `_score_one_quiet_core` before issuing `_call_score_quiet_chk_sym` (eliminating 73.7% of out-of-line calls while keeping the exported signature intact for `parallel_warmup.py`).
  - Hoist `ply` branching (`0..4`, removing dead `else:` `idivq`/`divl`), `ph_is_dirty`, and `has_threat` outside the per-move loop.
- **Why 100% invariant:** Emits the exact same `np.int32` score for every quiet move (`ply >= 0`). Exact same move ordering, tree, node counts, and Perft.
- **Expected NPS gain:** **`+1.5% to +3.5%`** (`~10–25 ns/node`, largest in opening/middlegame).

### Rank 2: `evaluation.py` — Reduce 662 `(%rsp)` register spills in `_evaluate_amt_ks_ptr` + reuse `c0 + c6` in `_compute_initiative_ew`
- **Files / Functions / Lines:**
  - `chess_engine/classical/evaluation.py:271-404` (`_eval_side_mob_att_core`, internal only)
  - `chess_engine/classical/evaluation.py:407-486` (`_eval_mob_att_core_ptr`)
  - `chess_engine/classical/evaluation.py:489-627` (`_eval_side_threats_core`, `_eval_threats_core_ptr`)
  - `chess_engine/classical/evaluation.py:679-738` (`_evaluate_amt_ks_ptr`)
  - `chess_engine/classical/evaluation.py:865-876` (`_compute_initiative_ew`, internal only) & `993` (`_evaluate_position_raw`)
- **Evidence:**
  - `evaluate_full` is #1 CPU consumer (`175.99 ns` warm, `344.19 ns` cold, `~14.7%` of runtime).
  - `_evaluate_amt_ks_ptr` takes **`103.62 ns` (`58.9%` of warm eval)** and compiles to **`2,263` insns, `504 B` stack, and `662` `(%rsp)` stack ops (`29.3%` of instructions)** because it inlines both sides' mobility, threats, and king safety into one function keeping 40+ 64-bit values live (`w_att..w_ma`, `b_att..b_ma`, 8 SWAR constants, 4 `kaws`).
  - `_compute_initiative_ew` recomputes `count_bits(piece_bbs[0] | piece_bbs[6])` even though `c0, c6` are already computed at `evaluation.py:940-941`.
- **Proposed change:**
  - Narrow live ranges and/or split `_eval_side_mob_att_core` / `_eval_threats_core_ptr` cleanly (avoid overlapping White+Black scratch masks `w_na..b_qa`, `w_kz/b_kz`, `w_ma/b_ma` inside one giant frame; pack scalars/store transient masks into small stack/scratch if beneficial).
  - Pass `pawn_count = c0 + c6` directly to `_compute_initiative_ew`.
  - Verify `tests/test_tunable_eval_parity.py` (no `search.py` edit needed).
- **Why 100% invariant:** Pure register/call-boundary reorganization + reusing `c0 + c6`; bit-identical `(score, pin_w, pin_b)`. Zero tree/node/Perft change.
- **Expected NPS gain:** **`+1.5% to +3.0%`** (`~15–25 ns/eval`, `~8–14 ns/node`).

### Rank 3: `search.py` — Eliminate `lmp_limit` `idivl` + replace `trunc_div(..., 1024)` `idivq`/`divl` with `_trunc_div_pow2(..., 10)`
- **Files / Functions / Lines:**
  - `chess_engine/classical/search.py:1980` (`_search_raw`: `lmp_limit` signed `idivl`)
  - `chess_engine/classical/search.py:1152-1153` (`_prune_shallow_quiet_noncheck_jit`: duplicate `lmp_limit` `idivl`; **note:** directly tested by `tests/test_search_core_contracts.py`, so replace `// (2 - ...)` with shift rather than deleting!)
  - `chess_engine/classical/search.py:1189` (`_prune_shallow_quiet_noncheck_jit`: `trunc_div(r_dyn, 1024)`)
  - `chess_engine/classical/search.py:1267` (`_compute_lmr_reduction_jit`: `trunc_div(r, 1024)`)
  - Reuse existing `chess_engine/classical/material.py:44` (`_trunc_div_pow2(n, 10)`).
- **Evidence:**
  - Verified directly in native x86-64 ASM:
    - `search__search_raw.s:266`: `idivl %ecx` on every `_search_raw` node.
    - `search__prune_shallow_quiet_noncheck_jit.s`: `1× idivl` + `2× (idivq + divl)`.
    - `search__compute_lmr_reduction_jit.s`: `4× (idivq + divl)` from `trunc_div` (`search_heuristics.py:42`).
  - `LMP_MOVE_COUNT` is strictly non-negative (`min=0, max=8066`), so `c if improving else (c >> 1)` is bit-identical to `c // (2 - (1 if improving else 0))`.
- **Proposed change:**
  - Replace `// (2 - (1 if improving else 0))` with shift at lines `1980` and `1152`.
  - Replace `trunc_div(..., 1024)` with branchless `_trunc_div_pow2(..., 10)` at lines `1189` and `1267`.
  - Bundle with Rank 5 if editing `search.py` to pay only one cold recompile, then re-verify `0` `.numba.unresolved$` and warm reload.
- **Why 100% invariant:** `_trunc_div_pow2(n, 10)` matches signed truncation-toward-zero by `1024` for all `int64`; `c >> 1 == c // 2` for all `c >= 0`. Exact same tree, nodes, and Perft.
- **Expected NPS gain:** **`+1.0% to +2.5%`**.

### Rank 4: `board_operations.py` — Out-of-line cold `moving_bb_idx < 0` fallback in `make_move_undo_raw`
- **Files / Functions / Lines:**
  - `chess_engine/classical/board_operations.py:236-272` (`make_move_undo_raw`, esp. fallback at `267-271`)
- **Evidence:**
  - `make_move_undo_raw + unmake_move_undo_raw` costs `31.35 ns` paired (`~29.8 ns/node`, `4.2%` of runtime).
  - Native ASM: `make_move_undo_raw` = `424` insns, **`360 B` stack, `120` `(%rsp)` ops (`28.3%`)** vs `unmake_move_undo_raw` = `119` insns, `152 B` stack, `24` `(%rsp)` ops. Lines `56-63` of `make_move_undo_raw` spill **7 GPRs right at function entry** before checking `js .LBB0_49` for the mailbox-miss fallback that never fires in valid search positions.
- **Proposed change:**
  - Move lines `267-271` into a cold `@njit(inline='never')` helper so the normal mailbox-hit path stays in GPRs without spilling 7 registers on entry. Does NOT touch `search.py`.
- **Why 100% invariant:** Fallback runs identically if `mb_get_ptr < 0`; bitboards, mailbox, Zobrist/PSQT, and `UndoStack` are bit-identical for all moves. Exact same Perft, tree, and nodes.
- **Expected NPS gain:** **`+0.8% to +1.5%`** (`~5–10 ns` per make+unmake pair).

### Rank 5: `search.py` — Hoist `continuation_history` row pointers & `in_lph` in `_update_post_search_heuristics` + trim eager row-pointer live ranges in `_search_raw`
- **Files / Functions / Lines:**
  - `chess_engine/classical/search.py:999-1010` (`_update_post_search_heuristics` quiet-malus loop)
  - `chess_engine/classical/search.py:1967-1975` (`_search_raw` eager row pointers)
- **Evidence:**
  - `_update_post_search_heuristics` (`1,897` insns, `206 (%rsp)` ops, `6 div`) calls `update_continuation_histories_all_raw` inside `for q_idx in range(quiet_moves_tried_count):`, re-reading `ss[ply - back]` and recomputing 5 continuation offsets per failed quiet move, and calls `update_low_ply_history` re-checking `ply < LOW_PLY_HISTORY_SIZE` every iteration.
  - `_search_raw` has **`1,528 B` stack frame and `1,017` `(%rsp)` ops (`44.0%` of all 2,310 instructions!)** partly from 9 row pointers (`q_moves_row`..`bad_caps_row_p`) held live across the entire move loop and recursive calls.
- **Proposed change:**
  - Hoist the 5 `ch` row pointers + `ph_p` + `in_lph` check outside the `q_idx` loop in `_update_post_search_heuristics` (matching `_score_quiets_raw`).
  - Materialize cold tried-move row pointers (`q_moves_row`, `cap_moves_row`, `bad_caps_row_p`) only where read/written inside `_search_raw`.
  - Bundle with Rank 3 in one `search.py` commit and re-verify `0` `.numba.unresolved$`.
- **Why 100% invariant:** Pure pointer hoisting & live-range narrowing; writes identical values to identical indices. Exact same tree, nodes, and Perft.
- **Expected NPS gain:** **`+0.5% to +1.5%`** (combined with Rank 3: **`+1.5% to +4.0%`** from `search.py`).

---

## 6. Non-Top-5 Structural / Secondary Findings (Future Work)

1. **`continuation_history` (`5.9 MiB`) & `pawn_history` (`12.6 MiB`) cache footprint:** Cold `score_quiets` jumps from `173 ns` (`5.67 ns/mv`) → **`350 ns` (`11.43 ns/mv`)** across 8,192 pawn buckets (`+177 ns`, `2.02x`). Changing layout (`[12, 64, 12, 64, 5]` AoS or smaller table) alters `SearchContext` layout/cache keys and is better evaluated as a dedicated follow-up project (not a quick Rank 1–5 tweak).
2. **`RO_BLOB` near-full + duplicate key:** `engine_types.py:66-67` lists `("chess_manhattan_dist", 16384)` twice, leaving only `6,592 B` free in `262,144 B` `_RO_BLOB`. Removing the duplicate recovers `16 KiB` (low NPS impact, high maintenance hygiene).
3. **`see._see_core_raw` NRT allocation (`see.py:160`):** `scores = np.zeros(32, dtype=np.int32)` emits `6` NRT ops (`70.49 ns` vs `_see_ge_core_raw` `12.62 ns`, `0` NRT). Search hot paths call `_see_ge_ptr` exclusively, so fixing this helps only Python/test callers (not search NPS).
4. **Missing TT prefetch on cold paths:** `_try_probcut_raw` (`search.py:1499`) and `_tt_deep_verify_jit` (`search.py:1299`) omit `prefetch_tt_raw` after `make_move_undo_raw` (minor, ~`0.1%–0.2%`).
5. **Recommended prototyping order for `@nps-opt`:** Start with **Ranks 1 + 2 + 4** (`search_heuristics.py`, `evaluation.py`, `board_operations.py` — zero `search.py` churn, fast iteration, est. **`+3.5% to +8.0%`** combined). Add **Ranks 3 + 5** in a single bundled `search.py` pass only if additional gain justifies the ~4 min cold recompile and `.numba.unresolved$` re-gate.
