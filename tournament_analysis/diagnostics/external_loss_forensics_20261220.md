# External Engine Loss Forensics & Blindspot EPD Report (`2026-12-20`)

## 1. Executive Summary

- **Analyzed PGNs**: `3` real external-engine matches (**1,032 games**, MyEngine `224` W / `557` D / `251` L).
- **Turning-Point Coverage (251 Losses)**:
  - `strict_jump` (1-ply opp jump `>= +180 cp` while `|my_eval| <= 120 cp`): **28** (11.2%)
  - `cross_180` (opp crosses `>= +180 cp` while `|my_eval| <= 120 cp`): **130** (51.8%)
  - `hallucinated_180` (opp already `>= +180 cp` while `|my_eval| <= 120 cp`): **6** (2.4%)
  - `gradual_loss` (MyEngine already `< -120 cp` before opp reached `+180 cp`): **87** (34.7%)
- **Blown Draws** (MyEngine reached `>= +200 cp`, then opp jumped `>= +180 cp` while `my_eval >= +80 cp` to hold draw): **6** games.
- **SF11-Verified Blindspot EPD**: [`data/epd/blindspot_sf11.epd`](../../data/epd/blindspot_sf11.epd) — **67 unique FENs** (`33` strict `top1-top2 gap >= 100 cp` + `34` decisive refutations with `played_loss >= 150 cp` or mate blunder; `46` SF11, `13` Stash, `8` Weiss).
- **Baseline `cf2579b` (`chess_engine.classical`) Solve Rate**: **16/67 (23.9%)** at fixed `100,000` nodes (avg depth `14.42`, avoided `am` `44/67` = `65.7%`, `989,308` NPS); **17/67 (25.4%)** at fixed `depth=12` (avoided `am` `46/67` = `68.7%`, `1,013,297` NPS).

> **Important provenance note**: The external PGNs are dated `2026.12.13` (prior to `cf2579b` / `0995a69`). Benchmarking `cf2579b` directly on `blindspot_sf11.epd` separates *still-live blindspots* from older regressions already fixed.

## 2. Source Match Summary

| Match Key | Opponent | PGN Path | Games | MyEngine W / D / L | My Avg D | Opp Avg D | My Avg NPS | Opp Avg NPS |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `sf11` | Stockfish | `tournament_analysis/tournament_analysis/match_sf11_w50_250ms.pgn` | 662 | 90 / 387 / 185 | 21.88 | 18.74 | 891,757 | 1,480,109 |
| `stash` | Stash-37.0 | `tournament_analysis/match_stash_p0_qs_100k.pgn` | 200 | 79 / 85 / 36 | 16.99 | 15.32 | 864,893 | 1,599,451 |
| `weiss` | Weiss-2.0 | `tournament_analysis/match_weiss_500ms.pgn` | 170 | 55 / 85 / 30 | 21.43 | 19.90 | 940,287 | 1,904,561 |

## 3. Turning-Point Detection & Root-Cause Breakdown

### 3.1 Blindspot Tiers (All 251 Losses + Blown Draws)

| Tier | SF11 | Stash | Weiss | Total | % of Losses |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `strict_jump` | 19 | 4 | 5 | **28** | 11.2% |
| `cross_180` | 97 | 11 | 22 | **130** | 51.8% |
| `hallucinated_180` | 2 | 3 | 1 | **6** | 2.4% |
| `gradual_loss` | 67 | 18 | 2 | **87** | 34.7% |
| `blown_draw` (separate) | 1 | 1 | 4 | **6** | — |

### 3.2 Root-Cause Buckets (Deterministic Primary Classification)

Classification priority (mutually exclusive):
1. **`Endgame / conversion / fortress misjudgment`**: `non_king_pieces <= 12` or pure pawn endgame.
2. **`Depth/time drop or sudden blunder`**: depth drop `>= 3` plies vs preceding 6-move median, node collapse `< 55%` of median, or non-zero-anomaly single-move blunder losing `>= 350 cp` while `|my_eval| <= 120 cp`.
3. **`Tactical / pruning blindspot`**: non-endgame, non-depth-drop, with forcing SF11 best move / forcing 2-ply SF11 PV / forcing opponent refutation (check, capture, or promotion).
4. **`Static HCE mis-evaluation`**: quiet/positional divergence vs SF11 (non-forcing best move and PV start).

| Root-Cause Bucket | All 251 Losses | % of Losses | Verified EPD (67) | % of EPD | Blown Draws |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Tactical / pruning blindspot** | 82 | 32.7% | 26 | 38.8% | 2 |
| **Static HCE mis-evaluation** | 85 | 33.9% | 21 | 31.3% | 3 |
| **Endgame / conversion / fortress misjudgment** | 66 | 26.3% | 13 | 19.4% | 0 |
| **Depth/time drop or sudden blunder** | 18 | 7.2% | 7 | 10.4% | 1 |

### 3.3 Sub-Reason Detail (All 251 Losses)

| Sub-Reason | Count | % |
| :--- | :---: | :---: |
| `quiet_positional_divergence` | 70 | 27.9% |
| `low_piece_endgame` | 60 | 23.9% |
| `forcing_sf_pv` | 60 | 23.9% |
| `forcing_opp_reply_unverified` | 22 | 8.8% |
| `quiet_drift_unverified` | 15 | 6.0% |
| `depth_drop` | 13 | 5.2% |
| `sudden_blunder_350cp` | 5 | 2.0% |
| `endgame_zero_illusion` | 3 | 1.2% |
| `pawn_endgame` | 3 | 1.2% |

- **High-depth `eval≈0` anomalies** (`|my_eval| <= 15 cp` while `opp_eval >= +300 cp`): **4** losses (e.g., repetition/draw-score horizon or fortress illusion at d=25–31).
- **First-crossing attribution check**: On `63/182` SF11-checked initial turning points, MyEngine's move matched SF11's `bm` (meaning the decisive mistake happened earlier as a quiet drift or later on a tactical shot); therefore EPD selection scans **all** unique blindspot moves across all lost games & blown draws.
- **SF11 verification pool**: `898` unique candidate FENs checked with `stockfish11.exe` MultiPV=2 depth 14 (and same-depth `root_moves=[played]` check); `67` qualified (`gap100`: `gap >= 100 cp` or mate gap & `loss >= 100 cp`; `refut`: `loss >= 150 cp` or mate blunder, `bm != my_move`), top `67` deduplicated FENs written to EPD.

## 4. Current Engine (`cf2579b`) Baseline on `blindspot_sf11.epd`

| Run Mode | Solved | Solve Rate | Avoided `am` | Avoid Rate | Avg Depth | Total Nodes | Elapsed (s) | Mean NPS |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `fixed_100000_nodes` | **16/67** | **23.9%** | 44/67 | 65.7% | 14.42 | 6,835,476 | 6.91 | 989,308 |
| `fixed_depth_12` | **17/67** | **25.4%** | 46/67 | 68.7% | 12.00 | 3,869,542 | 3.82 | 1,013,297 |

### Per-Bucket `cf2579b` Solve Rate

| Root-Cause Bucket | Count | `100k` Nodes Solved | `100k` Hit `am` | `depth=12` Solved | `depth=12` Hit `am` |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Tactical / pruning blindspot** | 26 | 10/26 (38.5%) | 5 | 10/26 (38.5%) | 5 |
| **Static HCE mis-evaluation** | 21 | 2/21 (9.5%) | 8 | 3/21 (14.3%) | 7 |
| **Endgame / conversion / fortress misjudgment** | 13 | 1/13 (7.7%) | 9 | 3/13 (23.1%) | 7 |
| **Depth/time drop or sudden blunder** | 7 | 3/7 (42.9%) | 1 | 1/7 (14.3%) | 2 |

### By Qualification Subset (`gap100` vs `refut`)

| Subset | Count | `100k` Nodes `bm` Hit | `100k` Avoid `am` | `depth=12` `bm` Hit | `depth=12` Avoid `am` |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `gap100` | 33 | 10/33 (30.3%) | 19/33 (57.6%) | 11/33 (33.3%) | 19/33 (57.6%) |
| `refut` | 34 | 6/34 (17.6%) | 25/34 (73.5%) | 6/34 (17.6%) | 27/34 (79.4%) |

## 5. Top 10 Representative Blindspot FENs

### 1. `bs_sf11_r211_p55_58` — Tactical / pruning blindspot (`loss_jump180` / `forcing_sf_pv`)
- **FEN**: `3r4/7N/1k6/2p1qPPP/pppr4/P2n4/1PQ5/K2R1R2 w - - 0 28`
- **Match**: `sf11` Round `211` ply `55` (`MyEngine=W`, Result `0-1`, nonK=`17`)
- **In-game evals**: MyEngine `h6` = `-214` (d=`15`, med=`17.0`) vs Opp `bxa3` = `+982` (prev `+457`, jump `+525`, d=`17`)
- **SF11 D14**: `bm Kb1` (`-199`, gap `+33`, played loss `+964`, PV `a1b1 b4b3 c2c3 d3f4 d1d4`) | `cf2579b@100k`: `f5f6` (MISS, d=13, sc=+1) | `cf2579b@d12`: `f5f6` (MISS, sc=+57)

### 2. `bs_stash_r113_p55_33` — Tactical / pruning blindspot (`loss_jump180` / `forcing_sf_pv`)
- **FEN**: `6k1/5p1p/p3p1p1/q2P4/5bP1/4Q3/1r5P/2R3K1 w - - 0 28`
- **Match**: `stash` Round `113` ply `55` (`MyEngine=W`, Result `0-1`, nonK=`13`)
- **In-game evals**: MyEngine `Rc8+` = `-338` (d=`21`, med=`14.0`) vs Opp `Kg7` = `+1107` (prev `+587`, jump `+520`, d=`15`)
- **SF11 D14**: `bm Qxf4` (`-490`, gap `+308`, played loss `+308`, PV `e3f4 a5d5 f4g3 d5d4 g1h1`) | `cf2579b@100k`: `c1c8` (MISS, d=19, sc=-433) | `cf2579b@d12`: `c1c8` (MISS, sc=-340)

### 3. `bs_sf11_r635_p69_22` — Static HCE mis-evaluation (`loss_jump180` / `quiet_positional_divergence`)
- **FEN**: `8/p4pkp/2Bp2p1/3P4/P1Qb1q2/5r1P/6P1/4R2K w - - 0 35`
- **Match**: `sf11` Round `635` ply `69` (`MyEngine=W`, Result `0-1`, nonK=`15`)
- **In-game evals**: MyEngine `Rc1` = `-316` (d=`20`, med=`20.0`) vs Opp `Rg3` = `+832` (prev `+418`, jump `+414`, d=`19`)
- **SF11 D14**: `bm Bd7` (`-252`, gap `+155`, played loss `+520`, PV `c6d7 f3c3 c4f1 f4g5 e1d1`) | `cf2579b@100k`: `c6d7` (HIT, d=14, sc=-253) | `cf2579b@d12`: `c6d7` (HIT, sc=-227)

### 4. `bs_sf11_r58_p64_25` — Static HCE mis-evaluation (`loss_jump180` / `quiet_positional_divergence`)
- **FEN**: `1Q3q2/6bk/r7/2pPpB1p/4Pp1P/P4Pp1/6K1/1R6 b - - 6 32`
- **Match**: `sf11` Round `58` ply `64` (`MyEngine=B`, Result `1-0`, nonK=`16`)
- **In-game evals**: MyEngine `Kh6` = `-236` (d=`21`, med=`20.0`) vs Opp `Qc7` = `+729` (prev `+284`, jump `+445`, d=`20`)
- **SF11 D14**: `bm Kg8` (`-167`, gap `+128`, played loss `+128`, PV `h7g8 b8c7 a6a8 c7c6 f8e8`) | `cf2579b@100k`: `h7h8` (MISS, d=15, sc=-156) | `cf2579b@d12`: `h7h8` (MISS, sc=+0)

### 5. `bs_sf11_r345_p117_34` — Endgame / conversion / fortress misjudgment (`strict_jump` / `low_piece_endgame`)
- **FEN**: `8/1P5R/8/5p1p/7P/2p1kP2/1r6/3K4 w - - 2 59`
- **Match**: `sf11` Round `345` ply `117` (`MyEngine=W`, Result `0-1`, nonK=`8`)
- **In-game evals**: MyEngine `Rxh5` = `-28` (d=`27`, med=`24.0`) vs Opp `Kd3` = `#8` (prev `+19`, jump `mate_swing (+29973 cp)`, d=`43`)
- **SF11 D14**: `bm Rc7` (`-18`, gap `+57`, played loss `mate_swing (+29974 cp)`, PV `h7c7 e3f2 f3f4 f2g3 c7c3`) | `cf2579b@100k`: `h7h5` (MISS, d=16, sc=-11) | `cf2579b@d12`: `h7c7` (HIT, sc=-46)

### 6. `bs_sf11_r558_p62_36` — Endgame / conversion / fortress misjudgment (`strict_jump` / `low_piece_endgame`)
- **FEN**: `8/p1B5/2K1p3/5kp1/2P5/5n2/7P/8 b - - 2 31`
- **Match**: `sf11` Round `558` ply `62` (`MyEngine=B`, Result `1-0`, nonK=`7`)
- **In-game evals**: MyEngine `Ne5+` = `+89` (d=`22`, med=`21.5`) vs Opp `Bxe5` = `+1173` (prev `-13`, jump `+1186`, d=`17`)
- **SF11 D14**: `bm e5` (`+13`, gap `+13`, played loss `+1170`, PV `e6e5 c6d5 f3h2 c7e5 h2g4`) | `cf2579b@100k`: `f3e5` (MISS, d=16, sc=+76) | `cf2579b@d12`: `f3e5` (MISS, sc=+84)

### 7. `bs_sf11_r200_p32_35` — Depth/time drop or sudden blunder (`strict_jump` / `sudden_blunder_350cp`)
- **FEN**: `2rqr1k1/p1p2p1p/1p2p1p1/n2pP1P1/3P4/5BP1/PP3PK1/R1Q4R b - - 1 16`
- **Match**: `sf11` Round `200` ply `32` (`MyEngine=B`, Result `1-0`, nonK=`23`)
- **In-game evals**: MyEngine `Kg7` = `-113` (d=`19`, med=`18.0`) vs Opp `Rxh7+` = `#8` (prev `+249`, jump `mate_swing (+29743 cp)`, d=`39`)
- **SF11 D14**: `bm h5` (`-176`, gap `+47`, played loss `+1326`, PV `h7h5 g3g4 g8g7 c1f4 e8h8`) | `cf2579b@100k`: `h7h5` (HIT, d=14, sc=-147) | `cf2579b@d12`: `c7c5` (MISS, sc=-97)

### 8. `bs_sf11_r67_p77_59` — Depth/time drop or sudden blunder (`loss_jump180` / `depth_drop`)
- **FEN**: `2q5/1p2r1k1/p4pp1/P7/Bn2PBpP/2bp1PK1/1r4P1/2RQ3R w - - 2 39`
- **Match**: `sf11` Round `67` ply `77` (`MyEngine=W`, Result `0-1`, nonK=`21`)
- **In-game evals**: MyEngine `Bd6` = `-349` (d=`16`, med=`20.0`) vs Opp `Qe6` = `+1058` (prev `+372`, jump `+686`, d=`17`)
- **SF11 D14**: `bm Qf1` (`-329`, gap `+40`, played loss `+501`, PV `d1f1 d3d2 c1b1 b2b1 f1b1`) | `cf2579b@100k`: `f4d6` (MISS, d=13, sc=-335) | `cf2579b@d12`: `f4d6` (MISS, sc=-300)

### 9. `bs_weiss_r161_p111_42` — Endgame / conversion / fortress misjudgment (`strict_jump` / `low_piece_endgame`)
- **FEN**: `8/8/pR6/P7/1P3pP1/r5k1/8/5K2 w - - 0 56`
- **Match**: `weiss` Round `161` ply `111` (`MyEngine=W`, Result `0-1`, nonK=`7`)
- **In-game evals**: MyEngine `Rxa6` = `-73` (d=`22`, med=`21.5`) vs Opp `f3` = `+1023` (prev `+631`, jump `+392`, d=`20`)
- **SF11 D14**: `bm Ke1` (`-212`, gap `+32`, played loss `+845`, PV `f1e1 f4f3 b6f6 a3a1 e1d2`) | `cf2579b@100k`: `b6a6` (MISS, d=19, sc=-60) | `cf2579b@d12`: `b6a6` (MISS, sc=-109)

### 10. `bs_weiss_r24_p80_05` — Endgame / conversion / fortress misjudgment (`strict_jump` / `low_piece_endgame`)
- **FEN**: `r7/3R4/4Rbk1/1p6/p1p1KP2/4P3/8/8 b - - 0 40`
- **Match**: `weiss` Round `24` ply `80` (`MyEngine=B`, Result `1-0`, nonK=`9`)
- **In-game evals**: MyEngine `b4` = `-30` (d=`20`, med=`18.5`) vs Opp `f5+` = `+819` (prev `+338`, jump `+481`, d=`18`)
- **SF11 D14**: `bm a3` (`-27`, gap `+185`, played loss `+490`, PV `a4a3 f4f5 g6g5 d7d1 a3a2`) | `cf2579b@100k`: `b5b4` (MISS, d=18, sc=+5) | `cf2579b@d12`: `b5b4` (MISS, sc=-95)

## 6. Concrete Actionable Takeaways for Wave 5-3 / HCE

1. **Primary bottleneck by loss volume**: `Endgame / conversion / fortress misjudgment` accounts for **66/251 (26.3%)** losses, `Tactical / pruning blindspot` **82/251 (32.7%)**, `Static HCE mis-evaluation` **85/251 (33.9%)**, and `Depth/time drop or sudden blunder` **18/251 (7.2%)**.
2. **Search NPS & depth deficit amplifies every tactical/endgame loss**: In the primary 500ms-vs-250ms match against SF11, MyEngine ran at roughly half SF11's NPS even with 2x time budget, and against Weiss/Stash MyEngine also ran significantly slower NPS. Zero-tree-change NPS wins directly convert into +1–2 plies of search depth in sharp endgames and tactical middlegames — making Item 2's NPS optimization the highest-leverage prerequisite before aggressive pruning changes.
3. **Audit high-depth `eval≈0` anomalies (`hallucinated_180`)**: Several losses show MyEngine outputting `0.00` to `-0.14` at `d=23–31` while SF11/Weiss already evaluate `+4.0` to `+8.9`. Check any `cf2579b`-unsolved `hallucinated_180` cases from `blindspot_sf11.epd` first to distinguish genuine repetition/draw-score contamination (`draw_value`/TT cutoff) from static passed-pawn/fortress blindness.
4. **Prioritize HCE threats & endgame scaling over global tuning noise**: Use the `Static HCE mis-evaluation` and `Endgame` subsets of `data/epd/blindspot_sf11.epd` as a regression gate alongside the standard `diagnostics.long_warm_bench` + `diagnostics.run_diagnostics` protocol for Wave 5-3 (`threats_core_v1`, passed-pawn/king-activity scaling, and fortress draw scaling). Specifically check whether `cf2579b` still hits the `am` blunder move on missed positions.
5. **Use `blindspot_sf11.epd` as a permanent external-loss gate**: Every candidate Wave 5-3 search or HCE patch should report both `fixed_100k_nodes` and `fixed_depth_12` solve/avoid-`am` deltas on `data/epd/blindspot_sf11.epd` (in addition to Elo SPRT) so external-engine blindspots visibly shrink rather than drifting sideways.

