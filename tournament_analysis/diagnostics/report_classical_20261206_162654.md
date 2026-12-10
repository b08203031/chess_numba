# HCE Engine Diagnostic Report (`classical`)

* **Timestamp**: `20261206_162654`
* **Depth Schedule**: `[1, 2, 4, 6]` (`MultiPV = 5`, `T = 50.0 cp`)
* **Positions**: tactical=`200`, endgame_passed=`200`, general=`200`

## Stratum: `tactical_sacrifices` (n=200)

**Top 5 Search-Eval Shift Alerts (`Δc_Dmax - Δc_Dmin`)**: `pst` `-2.69 cp`, `king_safety_opp` `-2.48 cp`, `mobility` `-2.19 cp`, `threats_mine` `-1.93 cp`, `threats_opp` `-1.64 cp`

| Concept | Dev D=1 | Dev D=6 ± CI | Shift | Base | Dev-Base Diff | Shift Diff |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `material` | `+18.42` | `+17.16 ± 8.92` | `-1.26` | `+16.67` | `+0.49` | `+0.49` |
| `imbalance` | `+1.02` | `+1.03 ± 0.76` | `+0.01` | `+1.23` | `-0.20` | `-0.20` |
| `pst` | `+8.10` | `+5.41 ± 1.46` | `-2.69` | `+5.56` | `-0.15` | `-0.15` |
| `pawns` | `+2.81` | `+2.68 ± 0.99` | `-0.12` | `+2.73` | `-0.05` | `-0.05` |
| `passed_pawns` | `+2.40` | `+1.93 ± 1.86` | `-0.47` | `+1.82` | `+0.11` | `+0.11` |
| `mobility` | `+8.15` | `+5.97 ± 1.52` | `-2.19` | `+5.77` | `+0.20` | `+0.20` |
| `king_safety_mine` | `+4.71` | `+3.82 ± 3.43` | `-0.90` | `+3.47` | `+0.34` | `+0.34` |
| `king_safety_opp` | `+11.23` | `+8.75 ± 5.57` | `-2.48` | `+7.06` | `+1.68` | `+1.68` |
| `threats_mine` | `+8.21` | `+6.29 ± 1.96` | `-1.93` | `+6.19` | `+0.10` | `+0.10` |
| `threats_opp` | `+5.86` | `+4.22 ± 2.94` | `-1.64` | `+4.18` | `+0.04` | `+0.04` |
| `space` | `+0.58` | `+0.54 ± 0.16` | `-0.04` | `+0.53` | `+0.01` | `+0.01` |
| `total` | `+35.57` | `+21.61 ± 14.68` | `-13.96` | `+19.06` | `+2.55` | `+2.55` |
| `coordination` | `+1.25` | `+1.03 ± 0.52` | `-0.21` | `+1.14` | `-0.11` | `-0.11` |
| `outpost` | `+0.48` | `+0.47 ± 0.31` | `-0.01` | `+0.47` | `-0.00` | `-0.00` |
| `initiative` | `+0.66` | `+0.59 ± 0.42` | `-0.07` | `+0.49` | `+0.10` | `+0.10` |
| `tempo` | `-37.97` | `-37.96 ± 0.07` | `+0.01` | `-37.96` | `-0.01` | `-0.01` |

## Stratum: `endgame_passed_pawns` (n=200)

**Top 5 Search-Eval Shift Alerts (`Δc_Dmax - Δc_Dmin`)**: `king_safety_opp` `-7.73 cp`, `mobility` `-3.11 cp`, `threats_mine` `-2.49 cp`, `material` `-1.88 cp`, `king_safety_mine` `-1.32 cp`

| Concept | Dev D=1 | Dev D=6 ± CI | Shift | Base | Dev-Base Diff | Shift Diff |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `material` | `+53.77` | `+51.89 ± 20.73` | `-1.88` | `+47.09` | `+4.80` | `+4.80` |
| `imbalance` | `+3.05` | `+2.90 ± 1.41` | `-0.15` | `+2.56` | `+0.34` | `+0.34` |
| `pst` | `+3.20` | `+2.21 ± 1.45` | `-1.00` | `+1.97` | `+0.23` | `+0.23` |
| `pawns` | `+0.84` | `+0.88 ± 0.80` | `+0.04` | `+0.86` | `+0.02` | `+0.02` |
| `passed_pawns` | `+1.24` | `+2.19 ± 2.26` | `+0.94` | `+2.10` | `+0.09` | `+0.09` |
| `mobility` | `+6.63` | `+3.52 ± 1.74` | `-3.11` | `+4.10` | `-0.58` | `-0.58` |
| `king_safety_mine` | `+2.27` | `+0.96 ± 2.49` | `-1.32` | `+1.47` | `-0.52` | `-0.52` |
| `king_safety_opp` | `+17.61` | `+9.88 ± 3.82` | `-7.73` | `+10.00` | `-0.12` | `-0.12` |
| `threats_mine` | `+9.58` | `+7.10 ± 2.39` | `-2.49` | `+6.78` | `+0.32` | `+0.32` |
| `threats_opp` | `+1.76` | `+0.60 ± 1.74` | `-1.17` | `+0.34` | `+0.26` | `+0.26` |
| `space` | `+0.37` | `+0.37 ± 0.15` | `-0.00` | `+0.33` | `+0.04` | `+0.04` |
| `total` | `+66.04` | `+46.62 ± 20.96` | `-19.42` | `+42.06` | `+4.56` | `+4.56` |
| `coordination` | `+1.59` | `+0.72 ± 0.63` | `-0.87` | `+0.70` | `+0.01` | `+0.01` |
| `outpost` | `+0.52` | `+0.26 ± 0.51` | `-0.26` | `+0.48` | `-0.22` | `-0.22` |
| `initiative` | `+1.12` | `+0.57 ± 0.90` | `-0.55` | `+0.73` | `-0.16` | `-0.16` |
| `tempo` | `-37.33` | `-37.32 ± 0.56` | `+0.02` | `-37.36` | `+0.05` | `+0.05` |

## Stratum: `general_balanced` (n=200)

**Top 5 Search-Eval Shift Alerts (`Δc_Dmax - Δc_Dmin`)**: `material` `+11.70 cp`, `king_safety_opp` `+4.06 cp`, `king_safety_mine` `-3.55 cp`, `threats_opp` `-3.17 cp`, `passed_pawns` `+2.25 cp`

| Concept | Dev D=1 | Dev D=6 ± CI | Shift | Base | Dev-Base Diff | Shift Diff |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `material` | `+91.42` | `+103.11 ± 31.23` | `+11.70` | `+102.05` | `+1.06` | `+1.06` |
| `imbalance` | `+4.75` | `+5.18 ± 2.24` | `+0.43` | `+5.20` | `-0.02` | `-0.02` |
| `pst` | `+5.34` | `+5.05 ± 2.54` | `-0.28` | `+4.84` | `+0.21` | `+0.21` |
| `pawns` | `+3.97` | `+3.56 ± 1.81` | `-0.41` | `+3.47` | `+0.08` | `+0.08` |
| `passed_pawns` | `+1.31` | `+3.56 ± 3.27` | `+2.25` | `+3.49` | `+0.07` | `+0.07` |
| `mobility` | `+12.05` | `+11.48 ± 2.88` | `-0.57` | `+11.53` | `-0.04` | `-0.04` |
| `king_safety_mine` | `+3.52` | `-0.03 ± 3.52` | `-3.55` | `+0.11` | `-0.14` | `-0.14` |
| `king_safety_opp` | `+15.74` | `+19.80 ± 9.98` | `+4.06` | `+18.87` | `+0.92` | `+0.92` |
| `threats_mine` | `+7.58` | `+7.16 ± 3.04` | `-0.42` | `+6.93` | `+0.23` | `+0.23` |
| `threats_opp` | `+1.19` | `-1.98 ± 2.98` | `-3.17` | `-2.21` | `+0.22` | `+0.22` |
| `space` | `+0.98` | `+0.74 ± 0.21` | `-0.23` | `+0.71` | `+0.04` | `+0.04` |
| `total` | `+112.95` | `+122.89 ± 36.72` | `+9.95` | `+120.23` | `+2.67` | `+2.67` |
| `coordination` | `+1.22` | `+1.62 ± 0.83` | `+0.41` | `+1.59` | `+0.03` | `+0.03` |
| `outpost` | `+0.58` | `+0.53 ± 0.58` | `-0.05` | `+0.55` | `-0.02` | `-0.02` |
| `initiative` | `+0.83` | `+0.72 ± 0.59` | `-0.12` | `+0.70` | `+0.02` | `+0.02` |
| `tempo` | `-37.43` | `-37.44 ± 0.50` | `-0.01` | `-37.45` | `+0.00` | `+0.00` |

## Forgotten Solutions & Pruning Audit

* Checked puzzles with `bm`: `388` (`min_shallow_depth = 2`)
* Solved at `D_max`: `164`
* Never solved in scan: `137`
* **Forgotten Solutions**: `87` (child signals in `87` traces; neutral-TT noise in `0` traces; determinism ok `87/87`)
* Base (`classical_old`): forgotten=`92` / solved=`158` / never=`138`

| Move Category | Forgotten Count | Top Toggle Fixes | Top Child Pruning Signals |
| :--- | :---: | :--- | :--- |
| `Capture` | `6` | `no_rfp`(2), `no_lmp`(2), `no_nmp`(1) | `LMR`(6), `RFP`(6), `LMP`(6) |
| `Check` | `1` | `no_rfp`(1) | `LMR`(1), `RFP`(1), `Razoring`(1) |
| `PassedPawnPush` | `6` | `no_fp`(2), `no_lmp`(2), `no_nmp`(2) | `LMR`(6), `RFP`(6), `Razoring`(6) |
| `Quiet` | `67` | `no_lmp`(29), `no_lmr`(25), `no_see`(19) | `LMR`(67), `LMP`(67), `SEECap`(67) |
| `Sacrifice` | `7` | `no_lmp`(2), `no_lmr`(1), `no_see`(1) | `LMR`(7), `RFP`(7), `Razoring`(7) |

| ID | Category | Best@Shallow | Chosen@Dmax | Scores (Shal→Dmax vs Win) | Rank | LMR | Restored By |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| `Position 2` | `Sacrifice` | `c1c5`@D2 | `e2f1`@D6 | `-112→-378` vs `-101` | `5` | `3742` | `—` |
| `kaufman.1` | `Quiet` | `d1b3`@D2 | `g1e2`@D6 | `+45→+45` vs `+55` | `1` | `0` | `no_nmp,no_razoring,no_fp` |
| `kaufman.18` | `Capture` | `g5f6`@D4 | `d4b3`@D6 | `+55→+43` vs `+53` | `2` | `2210` | `no_nmp,no_rfp,no_razoring,no_lmp,no_see` |
| `hard-mates-blass-uri.1` | `Sacrifice` | `h8c8`@D2 | `c1d2`@D6 | `+321→+289` vs `+417` | `2` | `2210` | `—` |
| `hard-mates-blass-uri.5` | `Quiet` | `c1a1`@D2 | `b3h3`@D6 | `+478→+582` vs `+604` | `1` | `0` | `no_lmr,no_nmp,no_razoring,no_fp,no_see` |
| `hard-mates-blass-uri.9` | `PassedPawnPush` | `c3c4`@D2 | `c5d6`@D6 | `+608→+257` vs `+426` | `4` | `3393` | `—` |
| `hard-mates-blass-uri.22` | `Quiet` | `c3d4`@D2 | `c3d3`@D6 | `+702→+604` vs `+636` | `1` | `0` | `—` |
| `sbd.002` | `Quiet` | `c5c7`@D2 | `c2d2`@D6 | `+128→+56` vs `+80` | `2` | `2210` | `—` |
| `sbd.003` | `Quiet` | `e8g8`@D2 | `c8e6`@D6 | `+8→-19` vs `-19` | `1` | `0` | `no_lmp,no_see` |
| `sbd.009` | `Quiet` | `c1d2`@D2 | `d4b4`@D6 | `+45→+50` vs `+55` | `4` | `3393` | `no_lmr,no_lmp` |
| `sbd.016` | `Quiet` | `c7d6`@D2 | `g8g7`@D6 | `+24→+16` vs `+41` | `2` | `2210` | `no_razoring,no_fp,no_lmp` |
| `sbd.018` | `Quiet` | `c7d7`@D2 | `c7c8`@D6 | `+46→+60` vs `+60` | `1` | `0` | `no_lmp` |
| `sbd.020` | `Quiet` | `e8g8`@D2 | `d8c8`@D6 | `-0→-7` vs `-6` | `1` | `0` | `no_lmr,no_rfp,no_razoring,no_lmp` |
| `sbd.021` | `Quiet` | `e8g8`@D2 | `d6b4`@D6 | `-27→-29` vs `-29` | `1` | `0` | `—` |
| `sbd.022` | `Quiet` | `d4f5`@D2 | `e4f6`@D6 | `+44→+3` vs `+18` | `2` | `2210` | `—` |
| `sbd.028` | `Check` | `d5f6`@D2 | `b7b8`@D6 | `+77→+57` vs `+77` | `2` | `2210` | `no_rfp` |
| `sbd.032` | `Quiet` | `g8h7`@D2 | `c5f8`@D6 | `-3→-42` vs `-42` | `2` | `2210` | `no_lmr,no_nmp,no_rfp,no_lmp,no_see` |
| `sbd.034` | `Quiet` | `e8g8`@D2 | `b4a5`@D6 | `-20→-63` vs `-53` | `2` | `2210` | `no_lmp,no_see` |
| `sbd.036` | `Quiet` | `e8g8`@D2 | `c7a5`@D6 | `-32→-25` vs `-23` | `1` | `0` | `no_lmr,no_rfp,no_razoring,no_lmp,no_see` |
| `sbd.041` | `Quiet` | `e1g1`@D2 | `f4c7`@D6 | `+60→+24` vs `+41` | `1` | `0` | `no_fp` |
| `sbd.045` | `Quiet` | `e1g1`@D2 | `h2h3`@D6 | `+19→-6` vs `+33` | `2` | `2210` | `—` |
| `sbd.046` | `Quiet` | `e1g1`@D2 | `a1d1`@D6 | `+9→+38` vs `+40` | `1` | `0` | `no_lmr,no_nmp,no_lmp,no_see` |
| `sbd.047` | `Quiet` | `e1g1`@D2 | `b1d2`@D6 | `-34→-52` vs `-46` | `2` | `2210` | `no_lmr` |
| `sbd.048` | `Quiet` | `e1g1`@D2 | `b2b3`@D6 | `-41→-26` vs `-12` | `1` | `0` | `—` |
| `sbd.050` | `Quiet` | `e1g1`@D2 | `c1e3`@D6 | `-5→-30` vs `-27` | `2` | `2210` | `—` |

