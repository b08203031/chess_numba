# SPSA Early-Stop Upgrade & Round-2 Block Pre-Flight Audit (2026-12-20)

> [!TIP]
> **Key Verdict**: `endgame_passed_clean` (12 dims) and `threats_core_v1` (15 dims) are both **bomb-free** (`0` axes with `std(±1) >= 1.5 cp`), in sharp contrast to legacy `hce_endgame_passed` (`6/23` bombs, `17.49 cp` total RMS). Before launching Round-2 Wave 2 (`endgame_passed_clean`), apply the **5 lightweight `c_end` rebalancing tweaks** in §6 to pull `INITIATIVE_OFFSET_EG` away from the `30%` variance-share ceiling (`29.6% -> 21.1%`), calm EG `std(±c)` on `INITIATIVE_PASSED_WEIGHT_EG`, and lift `KING_PAWN_DIST_PENALTY_EG` off the `<0.5 cp` dead floor (`0.37 -> 0.73 cp`).

## 1. Deliverables & Verification Summary

- **Upgraded**: [`tools/analyze_spsa_log.py`](../../tools/analyze_spsa_log.py) — added `classify_early_stop_verdict(...)` plus explicit `early_stop_verdict` / `status_banner` output in `compute_deep_stats`, `format_text_report`, `format_markdown_report`, and `_json_safe_summary`. Preserves 100% compatibility with `tune_eval_match/fishtest_hce_spsa_colab_runner.ipynb` Cell 5 imports.
- **Created**: [`tools/audit_spsa_block.py`](../../tools/audit_spsa_block.py) — standalone live-`SearchContext.eval_weights` sensitivity auditor (zero `search.py` import, zero recompile; `1.17 s` eval time for 4 blocks × 1,600 unique legal FENs).
- **Updated**: [`tests/test_analyze_spsa_log.py`](../../tests/test_analyze_spsa_log.py) — added boundary tests across all verdict states, Cell 5 export check, and end-to-end synthetic plateau JSONL verification.
- **Tests**: `python -m pytest tests/test_analyze_spsa_log.py tests/test_async_hce_spsa.py -v` → **15 passed in 9.65s**.
- **Safety**: `chess_engine/`, `tune_eval_match/param_config.py`, and active Colab notebooks untouched; no commits or pushes.

---

## 2. `tools/analyze_spsa_log.py` Early-Stop Verdict & Historical Replay

Rules follow `tune_eval_match/README.md §6`:

| Code | Level | Rule | Action |
| :--- | :---: | :--- | :--- |
| `STOP_PLATEAU` | `red` (`ALERT`) | `RW >= 65%` AND `chi2/dof <= 1.00` AND `|z|>=2.0 == 0` AND `H1/H2 r <= +0.10` | Stop immediately and switch blocks |
| `WARN_WEAK_SIGNAL` | `yellow` (`CAUTION`) | `RW >= 50%` AND `chi2/dof <= 1.10` AND `|z|>=2.0 == 0` | Watch closely at next checkpoint |
| `CONVERGED_SIGNAL` | `green` (`OK`) | Clear signal (`|z|>=2.0 >= 1` OR (`chi2/dof >= 1.35` & `H1/H2 r >= +0.25`)) AND `RW >= 65%` | Finish or run full-vector SPRT (`>=1k-2k` games) |
| `CONTINUE_PROMISING` | `green` (`OK`) | Clear signal with `RW < 65%`, OR early phase (`RW < 40%`) | Continue accumulating precision |
| `CONTINUE_MONITOR` | `blue` (`INFO`) | Mid-phase / borderline omnibus ratio outside above bands | Continue and inspect next checkpoint |

> [!NOTE]
> When `|z|>=2.0 >= 1` triggers `CONVERGED_SIGNAL` or `CONTINUE_PROMISING` while `H1/H2 r <= 0` (`dof >= 3`), the verdict attaches an explicit caution note reminding operators to inspect half-split stability before trusting the surviving axes.

### Replay on Real Repo Checkpoints & `ks_danger_v2_n200k`

| Checkpoint | RW Budget | `χ²/dof` | `H1/H2 r` | `|z|>=2.0` (`q<0.10`) | Verdict | Note |
| :--- | ---: | ---: | ---: | :---: | :--- | :--- |
| `spsa_report_1216` (`hce_core_v3_n200k`) | 64.2% | 1.19 | +0.170 | 2 (1) | `CONTINUE_PROMISING` (`green`) | `SAFE_CHECK_QUEEN`, `SPACE_BONUS_DIVISOR` |
| `spsa_report_1217` (`hce_core_v3_n200k`) | 70.2% | 1.27 | +0.249 | 2 (1) | `CONVERGED_SIGNAL` (`green`) | Same 2 axes; FDR survived |
| `spsa_report_1217_2` (`hce_core_v3_n200k`) | 83.4% | 0.81 | -0.369 | 2 (0) | `CONVERGED_SIGNAL` (`green`) | Caution emitted: `H1/H2 r <= 0` |
| `spsa_report_1218` (`hce_core_v3_n200k`) | 92.6% | 0.87 | -0.285 | 2 (0) | `CONVERGED_SIGNAL` (`green`) | Caution emitted: `H1/H2 r <= 0` |
| `spsa_report_1218_2` (`hce_core_v3_n200k`) | 94.7% | 0.75 | -0.482 | 0 (0) | **`STOP_PLATEAU` (`red`)** | Matches post-mortem plateau |
| `ks_danger_v2_n200k` (11,899 pairs, README §6) | 70.4% | 0.83 | +0.042 | 0 (0) | **`STOP_PLATEAU` (`red`)** | Exact match to 5,238-game `+0.43 ± 5.01 Elo` plateau |

---

## 3. Block Pre-Flight Audit Dataset & Methodology

Command:

```bash
python tools/audit_spsa_block.py --blocks endgame_passed_clean threats_core_v1 ks_danger_v2 hce_endgame_passed --limit 1600 --seed 42
```

- **Dataset**: **1,600 unique legal FENs** (`seed=42`, `lazy=False`, `eval_time=1.17s` after warm evaluation load)
  - Sources: `openings=600`, `endgame_passed=396` (LCT2 + STS v6 pawn/passed-pawn themes), `sts_diverse=371`, `fortresses=166`, `blindspot_sf11=67`
  - Phases (non-pawn, non-king piece count): `MG (>=11): 880` (`55.0%`), `MID (7..10): 492` (`30.8%`), `EG (<=6): 228` (`14.3%`)
- **Metrics** (live `cf2579b` `constants.py` defaults via `SearchContext.eval_weights`, cache-invalidated per batch):
  - `coverage%`: `%` of positions where `|eval(c_hi) - eval(c_lo)| > 0` (`c_lo/c_hi` clipped to `[min, max]`, matching `spsa_match.py`).
  - `std(±1)`: RMS of `(eval(hi1) - eval(lo1)) / (hi1 - lo1)` cp (`BOMB` flag at `>= 1.50 cp`).
  - `std(±c_end)`: RMS of `0.5 * (eval(c_hi) - eval(c_lo))` cp (`DEAD` flag at `< 0.50 cp`).
  - `var%`: `100 * std(±c_end)^2 / sum(std(±c_end)^2)` within the block (`HIGH_VAR` alert at `> 30.0%`).
  - Headroom: `(cur - min) / c_end` and `(max - cur) / c_end` (`TIGHT` flag at `< 2.0x`).

---

## 4. Cross-Block Comparison Summary

| Block | D | Total RMS (cp) | Median `std(±c)` | Median Cov% | Max Var% | Bombs (`>=1.5`) | Dead (`<0.5`) | Tight (`<2x`) | Top Variance Axis |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| **`endgame_passed_clean`** | 12 | **4.07** | 0.94 | 12.3% | **29.6%** | **0** | 1 | **0** | `INITIATIVE_OFFSET_EG` |
| **`threats_core_v1`** *(active)* | 15 | **4.36** | 0.82 | 20.4% | **19.4%** | **0** | 3 | 1 | `THREAT_BY_MINOR_P_MG` |
| `ks_danger_v2` *(retired)* | 12 | 4.76 | 1.18 | 24.2% | 22.3% | 0 | 1 | 0 | `KING_DANGER_OUT_MG_NUM` |
| `hce_endgame_passed` *(legacy ctrl)* | 23 | **17.49** | 1.12 | 14.2% | **35.5%** | **6** | 4 | 1 | `KING_PROX_FRIENDLY_MULT` |

> [!IMPORTANT]
> Comparing `hce_endgame_passed` vs `endgame_passed_clean` validates the Bomb-Removal design empirically: removing the 6 discrete bombs (`KING_PROX_FRIENDLY_MULT=10.43`, `PASSED_DYNAMICS_MULT=8.85`, `INITIATIVE_PAWN_WEIGHT_EG=3.92`, `KING_PROX_ENEMY_MULT=2.95`, `PASSED_DYNAMICS_OFFSET=2.67`, `PASSED_PATH_SUPPORT_BONUS=2.45 cp` per `±1`) cuts total block RMS from **17.49 cp** to **4.07 cp**.

---

## 5. Per-Parameter Empirical Sensitivity Tables

### 5.1 `endgame_passed_clean` (12 dims, `total_RMS = 4.07 cp`)

| Param | cur | `[min, max]` | `c_end` | Cov% (MG/EG) | `std(±1)` (EG) | `std(±c)` (EG) | Var% | `p95/max` (±c) | Headroom (lo/hi × c) | Flags |
| :--- | ---: | :---: | ---: | :---: | :---: | :---: | ---: | :---: | :---: | :--- |
| `INITIATIVE_OFFSET_EG` | -48 | `[-120, 0]` | 6 | 68.1% (43/98) | 0.40 (0.76) | **2.21** (**4.50**) | **29.6%** | 5.0 / 6.0 | 12.0 / 8.0 | Watch (near 30%) |
| `PASSED_FILE_BONUS_MG` | 11 | `[0, 50]` | 2 | 25.8% (12/36) | 0.97 (0.61) | 1.94 (1.21) | 22.7% | 5.0 / 13.0 | 5.5 / 19.5 | Watch (high var) |
| `INITIATIVE_PASSED_WEIGHT_EG` | 7 | `[0, 30]` | 2 | 29.9% (6/69) | 0.68 (**1.53**) | 1.34 (**3.06**) | 10.9% | 3.0 / 12.0 | 3.5 / 11.5 | Watch (EG `±1=1.53`) |
| `PASSED_RANK4_EG` | 52 | `[5, 110]` | 4 | 14.2% (4/30) | 0.23 (0.46) | 1.12 (2.57) | 7.6% | 2.0 / 25.0 | 11.8 / 14.5 | OK |
| `PASSED_RANK5_EG` | 102 | `[20, 180]` | 6 | 8.1% (2/23) | 0.18 (0.40) | 1.06 (2.37) | 6.7% | 2.0 / 10.5 | 13.7 / 13.0 | OK |
| `PASSED_RANK5_MG` | 66 | `[20, 160]` | 6 | 7.1% (2/14) | 0.17 (0.16) | 0.97 (0.78) | 5.7% | 2.5 / 7.0 | 7.7 / 15.7 | OK |
| `PASSED_FILE_BONUS_EG` | 6 | `[0, 24]` | 1 | 24.9% (7/59) | 0.90 (**2.03**) | 0.90 (**2.03**) | 4.9% | 2.0 / 15.0 | 6.0 / 18.0 | Watch (EG `±1=2.03`, `c=1` floor) |
| `PASSED_RANK6_EG` | 95 | `[30, 220]` | 8 | 2.1% (0/9) | 0.10 (0.23) | 0.81 (1.98) | 4.0% | 0.0 / 11.5 | 8.1 / 15.6 | OK (rare in MG) |
| `PASSED_RANK4_MG` | 30 | `[5, 80]` | 3 | 14.8% (8/19) | 0.25 (0.19) | 0.73 (0.45) | 3.2% | 2.0 / 5.0 | 8.3 / 16.7 | OK |
| `PASSED_RANK6_MG` | 126 | `[40, 250]` | 10 | 1.2% (0/4) | 0.06 (0.09) | 0.59 (0.71) | 2.1% | 0.0 / 7.5 | 8.6 / 12.4 | OK (rare overall) |
| `PASSED_RANK3_EG` | 36 | `[0, 75]` | 3 | 10.4% (2/27) | 0.19 (0.39) | 0.56 (1.17) | 1.9% | 1.5 / 6.0 | 12.0 / 13.0 | OK |
| `KING_PAWN_DIST_PENALTY_EG` | -5 | `[-20, 0]` | 1 | 10.3% (2/33) | 0.37 (0.85) | **0.37** (0.85) | 0.8% | 1.0 / 7.0 | 15.0 / 5.0 | `DEAD` (overall `<0.5`) |

### 5.2 `threats_core_v1` (15 dims, `total_RMS = 4.36 cp`, active Colab run)

| Param | cur | `[min, max]` | `c_end` | Cov% (MG/EG) | `std(±1)` | `std(±c)` (EG) | Var% | Headroom (lo/hi × c) | Flags |
| :--- | ---: | :---: | ---: | :---: | ---: | :---: | ---: | :---: | :--- |
| `THREAT_BY_MINOR_P_MG` | 6 | `[0, 50]` | 3 | 42.4% (49/22) | 0.65 | 1.92 (0.52) | 19.4% | 2.0 / 14.7 | OK |
| `THREAT_PAWN_PUSH_MG` | 23 | `[0, 60]` | 3 | 39.0% (46/15) | 0.64 | 1.91 (0.40) | 19.3% | 7.7 / 12.3 | OK |
| `THREAT_HANGING_MG` | 33 | `[0, 80]` | 4 | 25.6% (23/24) | 0.44 | 1.70 (0.87) | 15.2% | 8.2 / 11.8 | OK |
| `THREAT_KNIGHT_ON_QUEEN_MG` | 8 | `[0, 60]` | 3 | 18.7% (20/8) | 0.47 | 1.40 (0.51) | 10.3% | 2.7 / 17.3 | OK |
| `THREAT_SLIDER_ON_QUEEN_MG` | 28 | `[0, 80]` | 3 | 22.8% (19/16) | 0.44 | 1.31 (0.60) | 9.0% | 9.3 / 17.3 | OK |
| `THREAT_HANGING_EG` | 17 | `[0, 80]` | 4 | 20.8% (12/33) | 0.27 | 1.03 (2.07) | 5.6% | 4.2 / 15.8 | OK |
| `THREAT_BY_ROOK_P_MG` | 4 | `[0, 50]` | 3 | 20.4% (9/24) | 0.33 | 0.96 (0.51) | 4.8% | **1.3** / 15.3 | `TIGHT` (clips near 0) |
| `THREAT_BY_ROOK_P_EG` | 22 | `[0, 70]` | 3 | 19.4% (5/32) | 0.28 | 0.82 (1.66) | 3.5% | 7.3 / 16.0 | OK |
| `THREAT_BY_MINOR_P_EG` | 15 | `[0, 60]` | 3 | 26.7% (18/32) | 0.29 | 0.81 (1.51) | 3.4% | 5.0 / 15.0 | OK |
| `THREAT_PAWN_PUSH_EG` | 19 | `[0, 60]` | 3 | 23.3% (17/18) | 0.25 | 0.71 (1.03) | 2.6% | 6.3 / 13.7 | OK |
| `THREAT_SLIDER_ON_QUEEN_EG` | 9 | `[0, 50]` | 3 | 17.2% (9/16) | 0.21 | 0.59 (0.88) | 1.9% | 3.0 / 13.7 | OK |
| `THREAT_KNIGHT_ON_QUEEN_EG` | 6 | `[0, 50]` | 3 | 12.4% (8/9) | 0.20 | 0.56 (0.89) | 1.7% | 2.0 / 14.7 | OK |
| `THREAT_BY_ROOK_B_MG` | 25 | `[0, 90]` | 4 | 3.4% (2/4) | 0.13 | **0.49** (0.21) | 1.3% | 6.2 / 16.2 | `DEAD` (borderline) |
| `THREAT_BY_KING_EG` | 33 | `[0, 90]` | 4 | 2.8% (1/12) | 0.11 | **0.45** (1.08) | 1.1% | 8.2 / 14.2 | `DEAD` (alive in EG) |
| `THREAT_BY_MINOR_R_MG` | 51 | `[0, 130]` | 5 | 1.5% (1/2) | 0.09 | **0.42** (0.19) | 0.9% | 10.2 / 15.8 | `DEAD` (rarest) |

**Active-run note**: Do **not** interrupt `threats_core_v1` solely for these minor flags (`0` bombs, `max var=19.4%`). Simply expect elevated lower-bound clipping on `THREAT_BY_ROOK_P_MG` (`cur=4, min=0, c_end=3`, `1.3x` headroom — `min=0` is a semantic floor) and slower convergence on `THREAT_BY_MINOR_R_MG` (`1.5%` cov), `THREAT_BY_ROOK_B_MG` (`3.4%` cov), and `THREAT_BY_KING_EG` (`2.8%` overall / `11.8%` EG cov). If a follow-up `threats_core_v2` is ever spun, dropping `THREAT_BY_MINOR_R_MG` / `THREAT_BY_ROOK_B_MG` and nudging `THREAT_BY_ROOK_P_MG` `c_end: 3 -> 2` cleans up all 3 low-coverage flags.

### 5.3 `ks_danger_v2` (12 dims, `total_RMS = 4.76 cp`, retired plateau contrast)

| Param | cur | `c_end` | Cov% (MG/EG) | `std(±1)` | `std(±c)` | Var% | Headroom (lo/hi × c) | Flags |
| :--- | ---: | ---: | :---: | ---: | ---: | ---: | :---: | :--- |
| `KING_DANGER_OUT_MG_NUM` | 141 | 5 | 34.4% (26/35) | 0.47 | 2.25 | 22.3% | 16.2 / 27.8 | OK |
| `KING_DANGER_WEAK_SQ` | 136 | 8 | 33.9% (20/55) | 0.32 | 2.24 | 22.2% | 12.0 / 20.5 | OK |
| `KING_DANGER_OFFSET` | 0 | 12 | 47.6% (36/56) | 0.22 | 1.67 | 12.4% | 12.5 / 12.5 | OK |
| `KING_DANGER_ATTACK_ON_KING_SQ` | 51 | 4 | 34.5% (23/47) | 0.43 | 1.67 | 12.3% | 10.2 / 22.2 | OK |
| `KING_DANGER_UNSAFE_CHECK` | 80 | 7 | 26.0% (18/30) | 0.24 | 1.43 | 9.1% | 10.0 / 20.0 | OK |
| `SPACE_THRESHOLD` | 6000 | 400 | 11.7% (1/0) | 0.00 | 1.26 | 7.0% | 10.0 / 15.0 | OK (`MID`-only transition) |
| `KING_DANGER_KNIGHT_DEF` | 79 | 10 | 24.2% (27/14) | 0.16 | 1.09 | 5.3% | 7.9 / 14.1 | OK |
| `BLOCKED_STORM` | -42 | 6 | 3.0% (1/5) | 0.16 | 0.80 | 2.8% | 14.7 / 8.7 | OK |
| `KING_DANGER_NO_QUEEN` | 539 | 30 | 4.6% (0/22) | 0.05 | 0.75 | 2.5% | 13.0 / 18.7 | OK |
| `EG_SAFETY_SCALE` | 110 | 8 | 24.1% (7/54) | 0.12 | 0.67 | 2.0% | 10.0 / 11.2 | OK |
| `KING_DANGER_BLOCKERS` | 43 | 6 | 9.5% (6/11) | 0.12 | 0.50 | 1.1% | 7.2 / 16.2 | OK |
| `BLOCKED_STORM_EG` | -31 | 5 | 3.0% (1/7) | 0.10 | **0.46** | 0.9% | 15.8 / 10.2 | `DEAD` |

`ks_danger_v2` was structurally healthy (`0` bombs, `0` tight bounds, max `var%=22.3%`, only `BLOCKED_STORM_EG` borderline dead at `0.46 cp`). Note that `SPACE_THRESHOLD=6000` shows `0.7%` MG and `0.0%` EG coverage because `5600..6400` material thresholds are crossed almost exclusively in the `MID` bucket (`~37%` implied). This confirms `ks_danger_v2` plateaued because its Elo landscape was flat (`+0.43 ± 5.01 Elo` across 5,238 games), not because of parameter scaling defects.

### 5.4 Legacy Control: 6 Bombs Caught in `hce_endgame_passed`

| Bomb Param | cur | `c_end` | `std(±1)` | `std(±c)` | Var% | Headroom (lo/hi × c) |
| :--- | ---: | ---: | ---: | ---: | ---: | :---: |
| `KING_PROX_FRIENDLY_MULT` | 1 | 1 | **10.43 cp** | 10.43 cp | **35.5%** | **1.0** / 7.0 (`TIGHT`, `HIGH_VAR`) |
| `PASSED_DYNAMICS_MULT` | 4 | 1 | **8.85 cp** | 8.85 cp | 25.6% | 3.0 / 12.0 |
| `INITIATIVE_PAWN_WEIGHT_EG` | 4 | 2 | **3.92 cp** | 7.76 cp | 19.7% | 2.0 / 10.5 |
| `KING_PROX_ENEMY_MULT` | 8 | 1 | **2.95 cp** | 2.95 cp | 2.8% | 7.0 / 16.0 |
| `PASSED_DYNAMICS_OFFSET` | -10 | 2 | **2.67 cp** | 4.82 cp | 7.6% | 15.0 / 10.0 |
| `PASSED_PATH_SUPPORT_BONUS` | 3 | 1 | **2.45 cp** | 2.45 cp | 2.0% | 3.0 / 11.0 |

---

## 6. Recommended `endgame_passed_clean` Refinements for Round-2 Wave 2

Apply as block-scoped overrides inside `BLOCK_ENDGAME_PASSED_CLEAN` in `tune_eval_match/param_config.py` **only after** the active Colab run completes / pulls cleanly (do not touch `ALL_PARAM_SPECS`):

| Parameter | `c_end` Change | Why | Projected `std(±c)` (EG) | Var% (Before → After) |
| :--- | :---: | :--- | :---: | :---: |
| `INITIATIVE_OFFSET_EG` | `6 -> 4` | Pulls away from `30%` dominance ceiling and EG `4.50 cp` swing | 1.48 (3.00) | `29.6% -> 21.1%` |
| `PASSED_FILE_BONUS_MG` | `2 -> 1` | Matches block median `std(±c)` (`std(±1)=0.97 cp`) | 0.97 (0.60) | `22.7% -> 9.1%` |
| `INITIATIVE_PASSED_WEIGHT_EG` | `2 -> 1` | Eliminates EG-subset `std(±1)=1.53 cp` / `std(±c)=3.06 cp` spike | 0.67 (1.53) | `10.9% -> 4.4%` |
| `KING_PAWN_DIST_PENALTY_EG` | `1 -> 2` | Lifts off `<0.5 cp` dead floor while retaining `2.5x` upper headroom (`[-20, 0]`) | 0.73 (1.70) | `0.8% -> 5.2%` |
| `PASSED_RANK3_EG` | `3 -> 4` | Balanced minor lift (`9.0x / 9.8x` headroom remains) | 0.74 (1.56) | `1.9% -> 5.3%` |

- **Projected block total RMS**: `4.07 cp -> 3.21 cp`
- **Projected variance-share range**: **`3.4% .. 21.1%`** (was `0.8% .. 29.6%`)
- **Projected flags**: **`0` bombs, `0` dead, `0` tight bounds, `0` high-variance axes**
- **Keep unchanged**: `PASSED_RANK4_{MG,EG}`, `PASSED_RANK5_{MG,EG}`, `PASSED_RANK6_{MG,EG}`, `PASSED_FILE_BONUS_EG` (all already well-calibrated; do **not** raise `PASSED_RANK6_*` `c_end` above `8/10` because rare 6th-rank pawns would jump `±12–16 cp` per occurrence).
- **Wave 2 watch note**: `PASSED_FILE_BONUS_EG` has `c_end=1` with `std(±1_eg)=2.03 cp` (cannot shrink integer `c_end` further) — monitor its H1/H2 stability closely and keep `r_scale=1.5–1.8`. Also monitor `PASSED_RANK4_EG` tail outliers (`p95=2.0 cp`, `max=25.0 cp`).
