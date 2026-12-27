# Classical 引擎除錯、優化與棋力實驗紀錄 (Optimization Experiment Log)

> **用途**：承接 [`CLASSICAL_ENGINE_AUDIT_20261122.md`](CLASSICAL_ENGINE_AUDIT_20261122.md) 之審計發現，完整記錄後續每一波程式碼修復、零變動純 NPS 優化、測試與對戰驗證（SPRT / Depth-10 Benchmark）結果。  
> **起始基準**：Commit `d015345`（Phase 14 Match-SPSA `material` + Lazy SMP E148；`classical/` 與 `classical_old/` 一致）  
> **建立日期**：2026-11-22

---

## 總覽進度表

| 波次 / 編號 | 日期 | 主題與改動摘要 | 節點／評分恆等 | 測試與實測結論 | 狀態 |
| :--- | :---: | :--- | :---: | :--- | :---: |
| **Audit-0** | 2026-11-22 | 全模組純只讀深度審計（31 BUGs / 11 純加速 / 16+3 棋力提案） | — | 產出 `CLASSICAL_ENGINE_AUDIT_20261122.md` | ✅ 完成 |
| **Wave 2A** | 2026-11-22 | 零樹變動純 NPS 優化與死碼清理（搜尋／啟發式／TT／Movegen／SEE／HCE） | **0 差異**（20/20 FENs `1,056,156` nodes 100% 一致） | 96 項測試全過；20 盤面 Depth 10 × 5 次加權 NPS `485,290 → 602,738`（**+24.20%**），算術平均 NPS **+30.35%**，中位數均值 **+28.67%** | ✅ 完成 |
| **Wave 2B** | 2026-11-22 | 補齊剩餘 Wave 2 架構優化（64B AoS `pawn_table`、`SearchContext` 80→65 欄、TT 16B 對齊、`.nbi` 多重特化收斂、`quiets` 展開） | **0 差異**（20/20 FENs `1,056,156` nodes 100% 一致） | 96 項測試熱跑 `21.39s` 全過；中位數均值 NPS `458,684 → 601,128`（**+31.05%**）；**Colab 500ms/move 實戰 780 局 `417.5 - 362.5`（53.53%，`194W 447D 139L`，`+24.54 ± 15.92 Elo`，`LLR=+2.95` H1 Accepted）** | ✅ **SPRT H1 通過** |
| **Wave 1A** | 2026-11-22 | 安全／介面／殘局純正確性 BUG 修復（#4 #5 #6 #14 #15 #16 #17 #18 #25 #29 #30，共 11 項） | **20/20 FENs 節點 `1,056,156` 100% 一致**（一般局面零變動；僅特定殘局／畸形 FEN／開局庫輸出被修正） | 130 項測試全過；20 盤面 Depth 10 × 5 次加權 NPS `607,033`（+1.62%）；**Colab 500ms/move 實戰 2,600 局 `545W 1520D 535L`（`50.19%`，`+1.34 ± 8.24 Elo`，LOS `62.5%`，`SPRT[-10, 0] LLR=+3.58` H1 Accepted）；已同步至 `classical_old/`** | ✅ **無退化驗收 & 已同步基準** |
| **Wave 1B-1** | 2026-11-23 | Bug #1 Part A：修正 `has_best_move` 判定（排除 `TT_FLAG_ALPHA` Fail-Low），啟用負向 Correction History | 20 FENs Depth-10 總節點 `1,056,156 → 1,059,970`（**`+0.36%`**）；`9/20` 變著、`19/20` 變分 | 72 項測試全過；熱匯入 `5.84s` / `0` `.numba.unresolved$`；**Colab `300k nodes` 1,628 局 `303W 1055D 270L`（`51.01%`，`+7.04 ± 9.72 Elo`，LOS `92.2%`，`SPRT[-10, 0] LLR=+4.90` H1 Accepted，`[-5, 0] +1.94`）；已同步至 `classical_old/`** | ✅ **接受並已同步基準** |
| **Wave 1B-2** | 2026-11-24 | Bug #2：禁止 `lazy=True` 粗評寫入 `TT.static_eval` 與校正歷史，並複用 TT 完整靜態分 | 20 FENs Depth-10 總節點 `1,059,970 → 900,152`（**`-15.08%`**）；`7/20` 變著、`18/20` 變分 | 74 項測試全過；Weighted NPS `644,881 → 643,029`（`-0.29%` 近零損失）；熱匯入 `6.51s` / `0` `.numba.unresolved$`；使用者確認無退化並已同步 `classical_old/` | ✅ **已同步基準** |
| **Wave 1B-3** | 2026-11-24 | Bug #3 + #8：禁止 QS 寫入 `TT_FLAG_EXACT` 覆寫深層 TT；修復無鎖 TT RMW 競態、`int16(-32768)` 溢位與 `probe_tt_best_move` TOCTOU | Depth-10 (18 FENs) `+20.44%` nodes；**Depth-14 (40 FENs)** `12.04M → 12.73M`（`+5.75%`），`12/40` 變著、`35/40` 變分（`mean\|dEval\| = 30.1 cp`）；**`d0_EXACT: 242,035 → 0`**、**`TT d≥6: +9.62%`** | **82 / 82** 測試全過（`6.382s`）；熱匯入 `4.30s` / `0` `.numba.unresolved$`；**Colab `300k nodes` 882 局達 `SPRT[-10, 0] +3.13` 並同步（`c464f50`）；2,000 局跑完終局 `350W 1296D 354L`（`49.90%`，`-0.69 ± 8.77 Elo`，`[-12, 0] +3.17` H1、`[-10, 0] +2.15`，無退化持平）** | ✅ **無退化驗證 & 已同步基準** |
| **Wave 1B-4** | 2026-11-24 | Bug #7：於 `score_captures_lazy` 與 `score_captures_with_tt_lazy` 補齊升變價值增量，並將無吃子升變納入 `QS_EVASION_CAPTURE_BUCKET` | 20 標準 FENs Depth-10 `1,080,177 → 1,079,934`（**`-0.02%`**）；5 升變專題 FENs `216,505 → 201,459`（**`-6.95%`**，`Promo_QSEvasion -20.17%`、`eval 1258 → 11385`） | **84 / 84** 測試全過（`16.504s`）；Weighted NPS `643,139 → 654,694`；熱匯入 `7.11s` / `0` `.numba.unresolved$`；**Colab `400k nodes` 3,090 局 `548W 2004D 538L`（`50.16%`，`+1.12 ± 7.26 Elo`，LOS `62.3%`，`SPRT[-10, 0] LLR=+4.76` H1 Accepted，`[-5, 0] +1.41`）；已正式驗收並同步 `classical_old/`（`f7d271a`）** | ✅ **無退化驗收 & 已同步基準** |
| **Wave 1B-5** | 2026-11-24 | Bug #9：移除 PV 節點零窗口 Fail-High 兩處 `and evaluation < beta` 守衛，強制以 `is_pv=True` 全窗口重搜驗證並補全 PV | 20 標準 FENs Depth-10 `1,080,177 → 990,157`（**`-8.33%`**）；`7/20` 變著、`17/20` 變分 | **86 / 86** 測試全過（`5.278s`）；熱匯入 `8.41s` / `1` 過載 / `0` `.numba.unresolved$`；**Colab `400k nodes` 1,178 局 `200W 757D 221L`（`49.11%`，`-6.19 ± 11.86 Elo`，LOS `15.5%`，`SPRT[0, +10] LLR=-3.00` H0 Rejected，`[-5, 0] -0.50`，`[-3, +3] -1.00`）；已依方案 A 回退至 Wave 1B-4** | ❌ **已回退 (REVERTED)** |
| **Wave 1B-6** | 2026-11-25 | Bug #10：ProbCut 堆疊狀態隔離與 QS 呼叫順序修正 | 20 標準 FENs Depth-10 `1,080,177 → 1,085,209`（`+0.47%`）；`0/20` 變著、`1/20` 變分 | **86 / 86** 測試全過；**Colab `400k nodes` 1,278 局 `218W 825D 235L`（`49.33%`，`-4.60 ± 11.30 Elo`，LOS `19.8%`，`SPRT[0, +10] LLR=-3.25` H0 Rejected）；已依方案 A 回退至 Wave 1B-4** | ❌ **已回退 (REVERTED)** |
| **Wave 1B-7** | 2026-11-25 | Bug #11：Lazy SMP 根節點首著所有權與根層 Fail-Low `(score, move)` 一致性 | 20 FENs Depth-15 `10,543,761 → 11,034,468`（`+4.65%`）；`4/20` 變著、`11/20` 變分 | **90 / 90** 測試全過；**Colab 2T `500 ms/move` 526 局 `87W 321D 118L`（`47.05%`，`-20.50 ± 18.52 Elo`，LOS `1.4%`，`SPRT[0, +10] -2.96` H0 Rejected）；已回退至 Wave 1B-4** | ❌ **已回退 (REVERTED)** |
| **Wave 1B-8** | 2026-11-26 | Bug #12：QSearch 重複局面偵測與 `move_stack`/`piece_stack` 追蹤 | 20 FENs Depth-15 `10,380,617 → 9,215,297`（**`-11.23%`**）；`5/20` 變著、`11/20` 變分 | **87 / 87** 測試全過（`12.775s`）；**Colab `400k nodes` 3,198 局 `564W 2121D 513L`（`50.80%`，`+5.54 ± 6.55 Elo`，LOS `95.1%`，`SPRT[-3, +3] LLR=+2.98` H1 Accepted）；已同步基準** | ✅ **SPRT H1 通過 & 已同步基準** |
| **Wave 1B-9** | 2026-11-26 | Bug #13 + #22：條件式過路兵雜湊（Polyglot/SF 對齊）與 `make_null_move` 保留半步鐘 | 20 FENs Depth-15 `9,215,297 → 10,383,390`（`+12.68%`）；2 輪交替 TT 命中率 `5.47% → 6.21%`（`+13.5%`） | **93 / 93** `unittest` + **10 / 10** `test_zobrist` 全過；**Colab `400k nodes` 終局 1,406 局（703 對）`249W 893D 264L`（`49.47%`，`-3.71 ± 10.58 Elo`，CI `[-14.29, +6.87]`，`[-5, 0] -0.21`，depth `16.98 vs 16.99 p=0.63`）；正確性修復接納並已同步基準（`5fa3945`）** | ✅ **正式接納 & 已同步基準** |
| **Wave 1C** | 2026-11-26 | P2 安全／契約／SMP 清理包（Bug `#20, #21, #24, #26, #27, #28, #31`） | **0 差異**（**30 / 30** FENs Depth-15 `16,023,923` nodes / 著法 / 評分 100% 恆等） | **162 / 162** 全批次測試過（含新 [`test_wave1c_fixes.py`](../../tests/test_wave1c_fixes.py) 14/14）；Numba 各 `1` 過載 / `0` `.numba.unresolved$`；Weighted NPS `538,553 → 576,379` | ✅ **零樹變動驗證完成** |
| **Wave 3-1 (`S-1`)** | 2026-11-26 | 雙側 Non-Pawn Correction History（白方絕對視角雙向讀寫 `np_white_key` + `np_black_key`） | 20 FENs Depth-15 `10,383,390 → 9,605,255`（`-7.49%`）；30 FENs Depth-15 `-9.30%`；**實戰同深度比 `1.001–1.006`** | **109 / 109** 測試全過；**Colab `400k nodes` 1,492 局（746 對）`236W 1009D 247L`（`49.63%`，`-2.56 ± 9.93 Elo`，`SPRT[0, +10] LLR=-2.95 H0`，`mean_d -0.05 p=0.0052`）；已依選項 A 回退（保留 Wave 1C）** | ❌ **已回退 (REVERTED)** |
| **Wave 3-2 (`S-10`)** | 2026-11-27 | SF19 effort 加權 `averageScore` 期望窗口中心＋緊縮線性視窗（`MIN=10, BASE=14, GROW=47`） | 20 FENs Depth-15 `10,383,390 → 8,464,667`（**`-18.48%`**）；**120 FENs 多核 Depth-15 `39.85M → 38.18M`（`-4.20%`, 幾何均值 `0.8962`）** | **126 / 126** 測試全過；`warm_import = 5.41s` / 各 `1` 過載 / `0` `.numba.unresolved$`；**Colab `300k nodes` 1,584 局（792 對）`337W 970D 277L`（`51.89%`, `+13.17 ± 10.33 Elo`, CI `[+2.85, +23.51]`, `SPRT[0, +10] LLR=+2.95` H1 Accepted, `mean_d +0.11 p=2.48e-10`）；已同步 `classical_old/`（`c052c97`）** | ✅ **SPRT H1 通過 & 已同步基準** |
| **Wave 3-3a (`S-4` 評估)** | 2026-11-28 | SF19 `evalDiff` 安靜歷史（單編譯 120 FENs D14/15 ＋ 暖序列 24×8 消融） | **未進提交**：`off=+10..+38` 暖歷史膨脹 `+14.4% ~ +22.0%`；`off<=0` 靠壓低 `main`（`-842 ~ -2232`）過剪；單更新 `bf`/`pawn` 均負效益（`+0.85% ~ +7.33%`） | 受 `(piece, to)` 主歷史表與 `PRUNING_HISTORY_THRESHOLD = -7000` 直連影響，暫緩至 `S-9` 分色 butterfly 後再議 | ⏸️ **暫緩（未改實作）** |
| **Wave 3-3 (`S-3`)** | 2026-11-28 | Cuckoo `upcoming_repetition` 早期重複和棋偵測（80 KiB 表＋`_has_upcoming_repetition_jit`＋`_search` `alpha < 0` 入口） | 20 FENs D15 `+15.34%`、24×8 暖序列 `+7.36%`；120 FENs 多核 D15 `-7.30%`（`gm=0.9237`）；Oracle `8,350/8,350` `0 FP/0 FN` | **Colab `300k nodes` 終局 2,216 局（1,108 對）：`New 1106.0 - 1110.0 Old`（`398W 1416D 402L`, `49.91%`, `Elo=-0.63 ± 8.47`, CI `[-9.10, +7.85]`, `SPRT[0,+10]=-3.01 H0`, `[-3,+3]=-0.20`, `[-5,0]=+0.50`, `mean_d +0.06 p=2.42e-5`）；統計持平並續留作 `S-5` 基準** | ✅ **無退化持平 & 續留基準** |
| **Wave 3-4 (`S-5`)** | 2026-11-28 | QSearch 戰術剪枝與精化（Non-PV TT 守衛、TT 界限精化 `best_eval`、`moveCount > 2`＋`prev_sq`/將軍/升變豁免、SEE-vs-Alpha delta、非吃子逃將略過、吃子後逼和檢查；嚴守 E82 無 Correction History） | 對 `S-10`：120 FENs D15 `-21.73%`, 24×8 `-9.03%`, 300k 深度 `+0.30 ply`；**對 `S-3`（`S-3 + S-5` vs `S-3`）：120 FENs D15 `37.67M → 36.04M`（`-4.33%`, `gm=0.9622`, `68W/52L`, Open `-5.88%`）、24×8 D12 暖序列 `24.29M → 19.84M`（`-18.34%`, `gm=0.8255`）、300k 平均深度 `16.55 → 16.75`（`+0.20 ply`）** | **135 / 135** 測試全過（`13.077s`）；`warm_import = 7.21s` / 各 `1` 過載 / `0` `.numba.unresolved$`；**Colab `300k nodes` 972 局（486 對）`New 513.0 - 459.0 Old`（`222W 582D 168L`, `52.78%`, `Elo=+19.32 ± 13.63`, CI `[+5.72, +32.99]`, `SPRT[0,+10]=+2.98` H1 Accepted, `mean_d +0.36 p=4.75e-66`, `NPS +2.2%`）；已同步 `classical_old/`** | ✅ **SPRT H1 通過 & 已同步基準** |
| **Wave 3-5 (`S-2`)** | 2026-11-29 | SF19 吃子／升變排序尺度（`14 * MG[victim] + cap_hist`）、安靜欠升變拆出吃子生成／QS、歷史導引 `STAGE_GOOD_CAPTURES` SEE 門檻（`-score // 50`） | **120 FENs 多核 D15 `36.04M → 32.29M`（`-10.39%`, `gm=0.8870`, `74W/46L`）**；**24×8 D12 暖序列 `19.84M → 17.88M`（`-9.84%`, `gm=0.8994`）**；300k 平均深度 `16.75 → 16.80`（`+0.05 ply`） | **140 / 140** 測試全過（`8.574s`）；`warm_import = 6.56s` / 各 `1` 過載 / `0` `.numba.unresolved$`；**Colab `300k nodes` 4,056 局（2,028 對）`New 2077.5 - 1978.5 Old`（`785W 2585D 686L`, `51.22%`, `Elo=+8.48 ± 6.44`, CI `[+2.31, +14.66]`, `SPRT[0,+10]=+3.01` H1 Accepted, `mean_d +0.04 p=6.34e-4`, `NPS +1.5% p=1.70e-31`）；已同步 `classical_old/`** | ✅ **SPRT H1 通過 & 已同步基準** |
| **Wave 3-6a (`S-8` 評估)** | 2026-11-29 | 20 組 12 核消融驗證 SF19 `S-8`（LMR 負延伸、`smaller`/`SE`、`MC` 深度校正、`shuffling` 等）；所有非恆等組皆在 `24×8 D12` 暖序列膨脹（`+3.94%..+133.51%`），不合入搜尋 | —（已完整還原暫時 hook，基準無改動） | 20 組消融（120-FEN D14 + 24×8 D12）顯示於目前 HCE 引擎全面回歸，暫緩並轉入 `S-7` | ⏸️ **暫緩（未改實作）** |
| **Wave 3-6 (`S-7`)** | 2026-11-29 | 18 組消融 + 5 點掃描後採單贏項 **`S-7a`**：TT fail-high 對早期安靜前步（`mc < 5`）追加 5 槽連續歷史懲罰 `TT_CUT_PRIOR_QUIET_MALUS = 1100`；抽出共用 `update_continuation_histories_all`（捨棄 `S-7b..e` 膨脹項） | **120 FENs 多核 D15 `32.29M → 30.49M`（`-5.59%`, `gm=0.9818`, `61W/58L/1T`）**；**24×8 D12 暖序列 `17.88M → 17.40M`（`-2.70%`, `gm=0.9722`）**；300k 平均深度 `16.80 → 16.75`（`-0.05 ply`） | **146 / 146** 測試全過（13 套件 `14.604s`）；`warm_import = 5.93s` / `warmup_search_jit = 0.19s` / 各 `1` 過載 / `0` `.numba.unresolved$`；**Colab `400k nodes` 412 局（206 對）`New 224.5 - 187.5 Old`（`83W 283D 46L`, `54.49%`, `Elo=+31.29 ± 18.58`, CI `[+12.78, +49.98]`, `SPRT[0,+10]=+2.96` H1 Accepted, `mean_d 18.00 vs 17.55 (+0.44 ply) p=3.80e-37`, NPS `-0.1% p=0.775`）；已同步 `classical_old/`** | ✅ **SPRT H1 通過 & 已同步基準** |
| **Wave 3-7 (`S-9a`)** | 2026-11-30 | 24 + 18 組消融後採 SF19 對局歷史衰減（`search.cpp:326-330`）：`ht/bh * 729 // 1024`、`low_ply_history.fill(102)`、跨步保留 `continuation/capture/pawn` 歷史（捨棄膨脹之 `GOOD_QUIET_THRESHOLD`/深度部分排序） | **120 FENs 多核 D15 `30.49M → 29.51M`（`-3.21%`, Open `-4.95% gm=0.9609`）**；**24×8 D12 暖序列 `17.40M → 16.74M`（`-3.78%`, `gm=0.9622`）**；**300k 平均深度 `16.75 → 16.85`（`+0.10 ply`）** | **162 / 162** 測試全過（14 套件 `6.009s`）；`warm_import = 6.01s` / `warmup_search_jit = 0.17s` / `0` `.numba.unresolved$`；**Colab `300k nodes` 1,218 局（609 對）`256W 745D 217L`（`51.60%`, `Elo=+11.13 ± 11.93`, CI `[-0.79, +23.08]`, `[-5,0]=+1.84`, `[0,+10]=+1.66`, `mean_d +0.45 ply`）；使用者拍板提前接納並已同步 [`classical_old/`](../classical_old/) 作為 `S-9b` 基準** | ✅ **提前接納 & 已同步基準** |
| **Wave 3-8 (`S-9b`)** | 2026-11-30 | 針對 `variant_ab` 消融發現 `lph.fill(102)` 導致戰術掉題（`164→152/240`, `lph=0` McNemar `p=0.0357`）與 `-1238` 未減半推高歷史剪枝，改採 `s9a_pawn_half_lph0`：`LOW_PLY_HISTORY_AGE_RESET = 0` + `pawn_history // 2`（維持 `ht/bh * 729//1024` 與 `cont/cap` 0% 衰減） | 相對 `S-9a` 基準：**48×24 D13 長暖序列 `84.48M → 79.18M`（`-6.27%`, `gm=0.9508`, Late `-7.71%`）**；**240 題戰術 EPD @ D12 `152/240 → 164/240`（`+12` 題，與舊全半衰基準 `0/0` 無退化）**；**154 題要塞 EPD `8/154 → 9/154`** | **167 / 167** 測試全過（15 套件 `25.690s`）；`warm_import = 6.66s` / `warmup_search_jit = 0.25s` / `0` `.numba.unresolved$`；**Colab `400k nodes` 4,774 局（2,387 對）`880W 3036D 858L`（`50.2%`, `Elo=+1.6 ± 5.9`, 單局 `[-5,0]=+2.23`, `[-5,+5]=+1.74`, `[-3,+3]=+1.04`）；使用者拍板接納並已同步 [`classical_old/`](../classical_old/) 作為 `S-12` 基準** | ✅ **接納 & 已同步基準** |
| **Wave 3-9 (`S-12`)** | 2026-12-01 | 12 組單編譯消融後僅採雙贏／安全子軸 **`S-12a + S-12c`**：Post-NMP `improving \|= static >= beta` 及 `_value_from_tt` 高 50 步將死分降級至 `±VALUE_KNOWN_WIN`（含 QS `not is_win/is_loss` 守衛）；淘汰掉題／膨脹之 `S-12b`（`opp_worsening` / `abs(corr)`） | 相對 `S-9b` 基準：**48×24 D13 長暖序列 `-0.76%`（`gm=0.9922`, Late `-8.86%`）**；**240 題戰術 EPD @ D12 `164/240 → 168/240`（`+4` 題，節點 `-1.65%`）**；**600 盤面 D6 遺忘解法 `101 → 95`（解出 `152 → 156/388`）** | **170 / 170** 測試全過（15 套件 `23.037s`）；`warm_import = 5.54s` / `warmup_search_jit = 0.21s` / 6 函式各 `1` 過載 / `0` `.numba.unresolved$`；經後續 Route A / C-1～C-4 演進取代 | ✅ **已演進整併** |
| **Wave 4-9 (`Track 2B #6`)** | 2026-12-09 | Quiet FP 改以 `lmrDepth < 12` 門控（`FP_MAX_LMR_DEPTH=12`）、移除 Step 14/15 `PRUNING_SHALLOW_DEPTH=12` 硬上限、LMP 觸發後 `skip_quiets`；`parallel_warmup`／`tournament` 預設 `--workers 8` | `48×24 D13` `-3.35%`（`gm=0.9684`）；`16×24 300k n` `mean_d 16.99→17.02`, `NPS +11.8%`；300k Fortress `9→13/154` | **63 passed**；`perft d5` **5/5**；**本機 `250ms` 300 局 `67W-192D-41L`（`54.3%`, `+30.19 ± 23.52 Elo`, `+0.35 ply`, `NPS +7.6%`）**；已同步 `classical_old/`（`29c6a76`） | ✅ **已接納並同步基準** |
| **Wave 4-10 (`Track 2B #5`)** | 2026-12-10 | 對流 RFP 對齊：`RFP_MAX_DEPTH=16`, `RFP_BASE_MULT=150`, `RFP_NO_TT_PENALTY=-20`, `RFP_SCORE_BETA_WEIGHT=661`, `d=1` `max(0, depth - imp)` | `48×24 D13` **`-30.96%`**（`gm=0.7193`）；`300k n` **`+1.232 ± 0.141 ply`**；D12 Fortress `8→9/154`、Tactical `164→160/240` | **64 passed**；**Colab `2T 500ms` 490 局 `103W-342D-45L`（`55.92%`, `+41.32 ± 16.09 Elo`, `nElo +79.76`, `SPRT[0,10]=+5.51 / [0,5]=+2.95 H1 ✅`）** | ✅ **SPRT H1 通過** |
| **Wave 4-11 (`412 vs 661`)** | 2026-12-10 | 單軸對測 `RFP_SCORE_BETA_WEIGHT = 412`（`classical/`）vs `661`（`classical_old/`），決斷後統一兩者為 `412` | 相對 `661`：`48×24 D13` `-1.98%`、`NPS +1.7%`；D12 Tactical `160→164/240 (+4)`、300k Tactical `178→180/240 (+2)` | **Colab `2T 500ms` 1,082 局（541 對）`150W-787D-145L`（`50.23%`, `+1.61 ± 10.36 Elo`, `nElo +3.21`, `SPRT[0,5]=-0.16`, `[-5,0]=+0.73` 持平）**；採 `412` 統一新舊引擎 | ✅ **已統一基準 (`412`)** |
| **Wave 4-12 (`Track 2B #9`)** | 2026-12-10 | TT fail-high 安靜著法獎勵收斂至 SF19 `min(112 * depth, 695)`（`TT_FH_BONUS_SCALE = 112`, `TT_FH_BONUS_CAP = 695`） | 相對 `412` 統一基準：`48×24 D13` `+3.24%`（`gm=1.0202`, `W/L=534/534`）；300k Tactical `180→191/240 (+11)`、Fortress `11→14/154 (+3)` | **Colab `2T 500ms` 4,676 局 `709W-3250D-717L`（`49.9%`, `-0.6 ± 5.5 Elo`, `SPRT[0,5]=-2.11`）**；樹膨脹 `+3.24%` 抵銷戰術紅利，已回退至 `412` 基準 | ❌ **已回退 (REVERTED)** |
| **Wave 4-13a (`ProbCut Fast-Path`)** | 2026-12-11 | 零搜尋樹變動重建原 `34416a2` ProbCut 位元遮罩預過濾於零 NRT `_probcut_prepare_captures_jit`（保持同分排序順序與 `tt_hit` TT 探測跳過） | **`0` 差異（`0/0` 位元等價）**：`48×24 D13` `45,356,723` nodes `W/L=0/0`、`16×24 300k` `Δd=+0.000 ± 0.000`、D12/300k 戰術與要塞 `0` 誤差 | **67 passed**（`19.41s`）；`warm_import = 2.46s`, `warnings = 0`, `unresolved = 0`；`48×24 D13` 耗時 `5.7s → 5.4s`、300k Tactical NPS `+2.8%`；**已同步 [`classical_old/`](../classical_old/)** | ✅ **已同步 `0/0` 基準** |
| **Wave 4-13 (`Step 15 Quiet SEE`)** | 2026-12-11 | Step 15 安靜步 SEE 門檻對齊 SF19 `search.cpp:1229`：`PRUNING_QUIET_SEE_MARGIN: -36 → -23` | 相對 `412` 基準：`48×24 D13` `-0.53%`（`Early -3.14%`, `W/L=539/506`）；D12 戰術 `164→167/240`、要塞 `8→10/154` | **Colab `2T 500ms` 358 局 `54W-246D-58L`（`49.4%`, `-3.9 ± 20.1 Elo`, `SPRT[0,5]=-0.33`）**；無優勢，依指示回退至 `-36`（保留並同步 `0/0` ProbCut Fast-Path） | ❌ **已回退 (REVERTED)** |
| **Wave 4-14 (`Step 15 動態 lmr_d`)** | 2026-12-11 | 維持現有調校常數不變，將 Step 15 改為動態機制：吃子／安靜納入 `STEP15_TTPV_REDUCTION = 929`、移除 `depth=1,2` 靜態 `fp_fast_active` 旁路改全深度動態歷史調節、Quiet FP 前不夾平 `r` 與 `lmr_d`（延至 SEE 前保底 `>= 0`） | 相對 `412 + Fast-Path` 基準：`48×24 D13` `+2.44%`（`gm=1.0138`, `W/L=519/544`）；`16×24 300k` `mean_d 18.19→18.20 (+0.013 ± 0.130)` | **68 passed**（`41.49s`）；`59.71s | warnings=0`；**Colab `2T 300k n` 1,934 局（967 對）`344W-1271D-319L`（`50.65%`, `Elo = +4.5 ± 9.1`, Penta `[16, 195, 523, 214, 19]`, `SPRT[0,+5]=+0.51`, `[-5,0]=+1.92`, `[-3,+3]=+1.46`）**；使用者核准保留並已同步 [`classical_old/`](../classical_old/) | ✅ **已保留並同步基準** |
| **Wave 4-15a (`0/0 低延遲優化`)** | 2026-12-11 | 消除 8–14 ms 淺層啟動延遲：`pawn_history` `-32768` 懶哨兵＋`8 KiB` dirty-bucket 老化、常駐 Lazy SMP `_LazySMPWorker` 池（Depth 1 後派發）、`Event.wait(0.002)` 計時器與 `time.perf_counter()`；新增 `tools/eval_only_match.py` | **`0` 差異（`0/0` 位元等價）**：`48×24 D13` `46,465,574` nodes `W/L=0/0`、`16×24 300k` `Δd=+0.000 ± 0.000`、D12/300k EPD `0` 誤差 | **88 passed**（7 套件 `21.00s`）；`parallel_warmup 10.87s | warnings=0 | unresolved=0`；**`1T` 老化 `0.78–0.95 → 0.0080 ms`、8 核併發老化 `5.32 → 0.110 ms`、`1T d=1` `0.98 → 0.061 ms`、`12T d=1` `0.079 ms`（UCI `0 ms`）**；**已同步 [`classical_old/`](../classical_old/)** | ✅ **已同步 `0/0` 基準** |
| **Wave 4-16 (`SF11 Threats 對齊`)** | 2026-12-11 | 單軸對齊 SF11 `÷ 2.08` 威脅權重：`THREAT_SAFE_PAWN [83,45]`、`THREAT_HANGING [33,17]`、`THREAT_PAWN_PUSH [23,19]`、`THREAT_RESTRICTED_PIECE [3,3]`、`THREAT_SLIDER_ON_QUEEN [28,9]`、`THREAT_KNIGHT_ON_QUEEN [8,6]` | 0-ply vs SF11 HCE（200 局）：`ctrl 52.75%` → **`56.00% (+41.9 Elo)`**；0-ply vs `Old_HCE`（1,000 局）：`502W-97D-401L (55.05%)`, `+35.2 ± 20.6 Elo`, Penta `[53,39,264,42,102]` | `unittest` **55/55 OK**；`pytest` **59 passed**；**Colab `2T 300k n, TT 64 MB` 4,562 局（2,281 對）`833W-2992D-737L`（`51.05%`, `Elo=+7.31 ± 5.91`, CI `[+1.71,+12.92]`, `SPRT[0,+5]=+2.95 H1 ✅`）；已同步 [`classical_old/`](../classical_old/)** | ✅ **SPRT H1 通過 & 已同步基準** |
| **Wave 4-17 (`SF11 King Safety` + Notebook 規範對齊)** | 2026-12-12 | 單軸對齊 SF11 王安全係數（`KING_ATTACK_WEIGHTS[B/Q]`、`SAFE_CHECK_*`、`KING_DANGER_{UNSAFE_CHECK,BLOCKERS,OFFSET}`、`FLANK_ATTACKS`）；同步升級 `texel_tuner_runner.ipynb`（強制 `STATIC_FEATURES_ONLY=True`、`USE_SF_LABELS="auto"`） | **0-ply vs Wave 4-16 `Old_HCE`（2,000 局）**：`853W-192D-955L (47.45%)`, **`-17.7 ± 14.5 Elo`**（CI `[-32.2, -3.2]`）, Penta `[127,79,653,51,90]`；差異 `84.2%`, `MAE=17.16 cp`, `r=0.99873`, 分歧率 `5.0%` | `unittest` **90/90 OK**；`pytest` **24 passed**；**依使用者指示回退 9 組王安全常數至 Wave 4-16，僅保留 `texel_tuner_runner.ipynb` 升級** | ❌ **已回退 (REVERTED，保留 Notebook 升級)** |
| **Wave 4-18 (`Non-PV Move-1 cut_node 修復`)** | 2026-12-12 | 補完 E72 與 SF19 Step 19 語意：[`search.py`](search.py#L2124) 首步改傳 `_b_false() if is_pv else (not cut_node)`（修正 Non-PV All-node 首步硬寫 `_b_false()` 中斷 `Cut<->All` 交替、封鎖 NMP 與 TT cut_node 檢查的缺陷） | 相對 `Wave 4-16` 基準：`48×24 D13` `Total=+1.81%`（`Early -4.48%` / `Mid +5.26%` / `Late +5.14%`）；`16×24 300k` `Δd=+0.029 ± 0.139`；D12 戰術 `152→156/240 (+4)`、300k 戰術 `172→175/240 (+3)` | **72 passed**；`warnings=0`；**Colab `2T 500 ms/move, TT 64 MB` 162 局（81 對）`18W-114D-30L`（`46.3%`, `Elo=-25.8 ± 29.0`, `SPRT[0,+5] LLR=-0.73`）**；依使用者指示回退至 `Wave 4-16` 基準準備調參 | ❌ **已回退 (REVERTED)** |
| **Wave 4-19 (`靜態 HCE 再校準 + Codegen 保護`)** | 2026-12-13 | 基於 `Wave 4-16` 啟動 `STATIC_FEATURES_ONLY=True` + `SF_LAMBDA=0.15` 靜態調參，接納 5 區（`6f_material`, `6a_knight`, `6e_pawn`, `2b_outposts_coordination`, `8_nbrq_joint_polish`，共 11 組常數）；修復 [`generate_tunable_eval.py`](../../tuner/codegen/generate_tunable_eval.py) raw-pointer 保護與超參數收斂 | 累計相對 `Wave 4-16`：Material (`N/B/Q MG`, `N/B/R/Q EG`)、PST (`118/384 MG`, `102/384 EG`)、`BISHOP_PAIR`、`OUTPOST_*`、`MINOR_BEHIND_PAWN`、`ROOK_ON_QUEEN_FILE`、`KING_PROTECTOR`；Block 8+累計 holdout `z=-27.85`、`val_pgn z=-19.67` | `unittest` **91/91 OK**、`pytest` **24 passed**；**Colab `2T 500 ms/move, TT 64 MB` 5,660 局（2,830 對）`898W-3927D-835L`（`50.56%`, Penta `[40,586,1524,631,49]`, `Elo=+3.87 ± 4.77`, `SPRT[-5,0]=+5.38 H1 ✅`, `SPRT[-3,+3]=+3.92 H1 ✅`, `SPRT[0,+5]=+1.15`）**；依指示已同步 [`classical_old/`](../classical_old/) | ✅ **已接納（[-5,0] / [-3,+3] H1）& 已同步基準** |
| **Wave 4-20 (`Section 10a 拆分靜態補調`)** | 2026-12-13 | 基於 `Wave 4-19` 基準於 Colab 跑 `# 10a` 拆分專調：僅 `block4a_connected_mg`（`CONNECTED_BONUS` 3 格 `-1` cp）與 `block6b_bishop_eg`（`PST_EG[B]` 5 格 `±1` cp）`PASS`（`1a_mild` `CAUTION`、`4a_penalties` 因 `K+P z=+11.95` `REJECT`） | 0-ply vs `Wave 4-19`（4,000 局）：`1791W-421D-1788L (50.04%)`, `+0.3 ± 10.2 Elo`, `MAE=0.08 cp`, `0/200` 分歧率（幾近飽和） | **Colab `2T 500 ms/move, TT 64 MB` 1,696 局（848 對）`222W-1212D-262L`（`48.82%`, Penta `[10,196,476,156,10]`, `Elo=-8.20 ± 8.33`, `nElo=-16.27`, `SPRT[0,+5]=-2.96 H0 ❌`, `[0,+10]=-7.31 H0 ❌`, `[-3,+3]=-2.72`）**；依實戰結果捨棄，維持 `Wave 4-19` 基準（未合入本機） | ❌ **H0 拒絕（未合入）** |
| **Wave 5-0 (`P0 + W1`)** | 2026-12-13 | 修復 [`search.py`](search.py) 固定 `movetime` 早停（`optimum <= 0` 或 `>= maximum` 停用 `2.0x` 預測早停＋補 `elapsed >= maximum` 保底）並解除 `MAX_QUIESCENCE_DEPTH: 5 → 32` | `16×16 D12`: `+2.66%` (`gm=1.0226`)；`8×16 100k`: `Δd=-0.102±0.179`, `NPS +7.2%`；240 戰術 `159→156/240 (D12)`, `170→172/240 (300k)`；154 要塞 `7→10/154 (D12)` | `parallel_warmup 67.39s` (`warnings=0`)；**Stash 100k 200 局 `121.5/200` (`60.75%`, `+75.88 ± 36.71 Elo`)**；新舊自對弈 `100k` 278 局 `48.02%` (`-13.75±27.04`)、`500ms (QS32 vs QS5)` 602 局 `50.17%` (`+1.15±14.52`, `505.5ms`)；**SF11 基準（`500ms vs 250ms` 648 局）：`86W-378D-184L (42.44%, -52.95 ± 15.93 Elo)`**；已同步 [`classical_old/`](../classical_old/) | ✅ **無退化驗證 & 已同步基準** |
| **Wave 5-1 (`W2: RFP + NMP`)** | 2026-12-13 | 純 HCE 對齊：`RFP_MAX_DEPTH: 16→8`、加非兵子力護欄與正 `d=1` 邊界；`NMP_R_BASE: 7→4`, `NMP_R_DIV: 3→4`, `NMP_EVAL_MARGIN_MAX: 4→3`, `NMP_VERIFICATION_DEPTH: 16→12`、`tt_refined_eval >= beta` | `48×24 D13`: **`+19.74%`** (`gm=1.1739`)；`16×24 300k`: **`Δd=-0.810 ± 0.136`**；240 戰術 `170→171/240 (300k)`；48 題冷 `D12` `24→25/48 (+6.7% n)` | **SF11 `500ms vs 250ms` 700 局：`81W-373D-246L`（`38.21%`, `-83.46 ± 17.44 Elo`, Penta `[44,126,137,37,6]`，較 Wave 5-0 `-30.5 ± 23.6 Elo`, `p=0.011`）**；**Colab `2T 500ms` 合併 1,046 局：`127W-748D-171L`（`47.90%`, `-14.6 ± 11.2 Elo`, `LLR ≈ -2.94`）**；已回退至 Wave 5-0 | ❌ **已回退 (REVERTED)** |
| **Wave 5-2 (`W3: LMR 手調`) + Async SPSA 重建** | 2026-12-13 | 先回退 Wave 5-2（`LMR_TABLE_SCALE_PERCENT: 105→113`, `LMR_TTPV_PV_BONUS: 1004→768`, 移除 `search.py` `+(1 if is_pv else 0)`）；重建 `SearchContext.tune` **50 槽位 (`0..49`)** 零重編譯執行期參數與 `fishtest_core`（22 軸），並升級 [`tune_search/`](../../tune_search/README.md) 為 **Fishtest Async SPSA** + Colab 8 核 runner | **`0` 差異（`0/0` 位元等價 vs Wave 5-0 `classical_old/`）**：Startpos/Kiwipete `d=7` 完全一致；`16×16 @ D12` `7,163,507` n `Total=+0.00%, W/L=0/0`；`8×16 @ 100k` `Δd=+0.000 ± 0.000`；D12/300k EPD `0` 誤差 | `parallel_warmup 17.77s` (`warnings=0`, `0` `.numba.unresolved$`)；`unittest` **44/44 OK**（`6.389s`）；`test_time_limit.py` `104.27 ms` PASS；Wave 5-2 Colab 初期 22 對 `-31.7 ± 43.1 Elo` 已回退並轉入 Async SPSA | ✅ **0/0 回退 & Async SPSA 就緒** |
| **Wave 5-3 (`Async SPSA 候選 2`: `v3 @ 160k avg50`)** | 2026-12-14 | 合入三路合計 97,516 局下之 `v3 @ 160k avg50`（18 項搜尋常數微調）至 `classical/constants.py`（`classical_old/` 維持 Wave 5-0） | `16×16 D12`: **`-3.17%`**（`gm=0.9564`）；`8×16 100k`: `Δd=+0.172±0.192`, `NPS +1.6%`；D12 戰術 `156→162/240 (+6)`、300k 戰術 `172→169/240`；要塞 D12 `10→7`, 300k `13→9` | **Colab `2T 500 ms/move, TT 64 MB`（326 局 / 163 對）：`41W 234D 51L`（`48.5%`, `Elo=-10.7 ± 20.0`, `SPRT[0,+5] LLR=-0.71`）無進步**；已將 18 項常數回退至 **Wave 5-0** 基準（保留 50 槽位 `SearchContext.tune` 與 Async SPSA） | ❌ **已回退 (REVERTED)** |
| **Wave 5-4 (`QSearch q_ply==0 靜態將軍`)** | 2026-12-14 | 實作 **SF11 風格 QSearch `q_ply == 0` 靜態將軍**（`ENABLE_QS_QUIET_CHECKS`、`int8` TT 深度 `0/-1`、零 NRT `generate_quiet_checks_raw`、`_qs_in_check_raw` `evasionPrunable`）；同步將 `core.py` 遞迴 Perft 改為 `cache=False` 修復 `.numba.unresolved$` 暖載崩潰 | `16×16 D12`: `+5.54%` (`Mid +15.01%`)；D12 戰術 `156→159/240`、300k 戰術 `172→169/240`；Game 4 `d=9` 看穿 `b5c6 (+626)` | **SF11 `500ms vs 250ms`（340 局）：`48W 177D 115L`（`40.15%`, `-69.4 ± 25.5 Elo` vs Wave 5-0 1,454 局 `43.09%, -48.3 ± 11.4 Elo`）**；**Colab `2T 500ms`（62 局）：`6W 49D 7L`（`49.2%`, `-5.6 ± 39.6`, `LLR=-0.10`）**；已回退至 **Wave 5-0**（保留 `core.py` Perft 修復與 `0/0` 等價） | ❌ **已回退 (REVERTED，保留 `core.py` Perft 修復)** |
| **Wave 6-0 (`HCE 拆檢修復` + Fishtest Async HCE SPSA)** | 2026-12-14 | 修復 `evaluation.py` 與 `tunable_eval.py` SF11 `kingRing` 雙兵攻統計順序；`set_eval_params` 補齊 `pawn_table` 失效；將 `SearchContext.eval_weights` 由 `99` 擴充至 **128 槽位全滿 (`0..127`)**（12 組 Pieces/Coordination + KingPawnDist + Initiative）；升級 [`tune_eval_match/`](../../tune_eval_match/README.md) 為 **Fishtest Async HCE SPSA**（`--async-spsa`, `r_end=0.002`, 5 組策展 Profile, `summarize_run.py` 容錯＋`meta_z`＋顯著過濾與 Colab 8 核工作台） | `kingRing` 僅影響含雙兵防護＋敵兵攻入王環之局面（Kiwipete 等；其餘 HCE 與 `128` 槽位預設對 `evaluate_position` **`0/0` 等價**，Parity **9/9 OK**） | `parallel_warmup --workers 8` **`24.05s`**（`cache_files=606`, `warnings=0`, `0` `.numba.unresolved$`）；`unittest` 8 套件 **100 / 100 OK**；`test_time_limit.py` `100.94 ms` PASS；`classical_old/` 維持凍結 | ✅ **完成（待 Colab Async HCE SPSA 調優）** |

---

## Wave 2：零搜尋樹／零評估變動純 NPS 優化與死碼清理（2026-11-22）

### 1. 實施範圍與設計原則
* **嚴格不變量**：所有改動必須維持 **100% 搜尋樹與評估分數恆等**（固定深度下 `nodes_searched`、`quiescence_nodes`、`best_eval`、`best_move` 均 `0` 差異），因此**不改動** `SearchContext` StructRef 的 `pawn_table_*` 欄位介面（留待測試契約同步時再處理 AoS 打包），亦**暫不引入**會改變葉節點計數的 `depth <= 0` 直接分派 QS。
* **納入改動明細**：
  1. `search.py`：
     * 延遲計算敵方 `pinned_*`、`check_sq_*` 與 `blockers_for_their_king_s`（僅於離開 `STAGE_TT_MOVE` / 進入 Step 14 / 吃子 LMR 時才準備），跳過大量 Move-1 TT 截斷與 Multi-Cut 的魔術位元板查表。
     * 將 `is_giving_check_after_move` 從 `make_move` 後無條件計算移至 LMR 的 `if lmr > 0:` 分支內延遲計算。
     * Step 14d Quiet SEE 複用 Step 14c 已計算的 `fp_lmr_d`。
     * `pv_table` 子列複製改為僅在 `if is_pv:` 執行。
     * 新增 `@njit` 整數老化函式 `_age_history_tables_jit(search_context)`，取代 `iterative_deepening_search` 中 6 條會配置 `float64` 暫存陣列的 `np.divide(..., 2)`。
     * 移除已確認不可達分支（`L1553-1558`、`L2841-2846`）與無用區域變數。
  2. `search_heuristics.py`：
     * `score_quiets` 將 5 組 Continuation History 堆疊查詢（`ply-1, 2, 3, 4, 6`）外提至著法迴圈之外。
     * `score_captures_lazy` 與 `score_captures_with_tt_lazy` 先檢查 `(opp_occ & BB_SQUARES[to_sq]) != 0` 再呼叫 `find_piece_type_on_square_side`。
  3. `transposition_table.py`：
     * `store_tt` `else:` 分支追蹤是否有實際變更，無變更時不再重算並回寫 `padding` checksum；移除死函式 `estimate_tt_occupancy_percentage`。
  4. `move_generator.py` / `see.py` / `bitboard_utils.py` / `zobrist.py` / `core.py`：
     * `generate_pseudo_legal_captures_buffer` 的滑動子預先用 `BISHOP_RAYS` / `ROOK_RAYS & opponent_pieces_bb` 過濾再查 Magic 表；移除經全倉 grep 驗證為 0 呼叫者的死函式與死表（約 450+ 行）。
     * `_see_ge_jit` 以 `has_promo_pawn` 取代單純 `is_promo_rank`，恢復約 99% 底線吃子的 O(1) Pre-Magic 早退；移除 `get_attackers_for_see` 等死碼。
     * `bitboard_utils.py`、`zobrist.py`、`core.py` 移除 0 呼叫者死函式與重複定義。
  5. `evaluation.py` / `pawns.py` / `endgame.py` / `constants.py`：
     * `SliderOnQueen` 與 `_evaluate_king_attackers` 加入 `ROOK_RAYS` / `BISHOP_RAYS` 前置過濾。
     * 門控 `THREAT_RESTRICTED_PIECE`（僅非零權重時計算）、複用兵攻擊左/右位移、單次載入 `mat_1..4`、別名 `BLACK_KING_ZONES = WHITE_KING_ZONES`。
     * `evaluate_piece_coordination` 改為僅遍歷有車的直線，避免空轉 16 次 `count_bits`；`endgame.py` 複用預計算遮罩與模組級 `_KRPPKRP_SCALE`；移除 `constants.py` 中 `SCALE_FACTOR_KRPKR_FORTRESS` 與 `CAPTURE_HISTORY_VICTIM_TYPES`，並同步 `tuner/constants_snapshot.py` 與 `tuner/tunable_eval.py`。

### 2. 實驗設計（Depth-10 × 5 Runs Baseline vs Wave 2）
* **盤面組（共 20 個多樣化盤面）**：16 個等距抽樣自 `data/openings.epd`（行號 `1, 2001, ..., 30001`）＋ 4 個經典標準盤面（`Startpos`、`Kiwipete`、複雜戰術中局、車兵殘局）。
* **量測協定**：完成 JIT 預熱後，每個盤面於確定性重置狀態（清除 TT、`reset_search_context`、重置 Pawn Table）下執行 **固定深度 `depth = 10` × 5 次獨立重複**，驗證 `nodes_searched`、`quiescence_nodes`、`best_eval`、`best_move` 100% 一致並統計平均與中位數 NPS。
* **旁路工具同步**：同步執行 `python -m tuner.sync_constants_snapshot` 與 `python -m tuner.codegen.generate_tunable_eval`。

### 3. 驗證結果
1. **單元與契約測試**（`python -m unittest tests.test_tunable_eval_parity tests.test_endgame_conformance tests.test_pinned_eval_geometry tests.test_see tests.test_search_core_contracts tests.test_lazy_smp -v`）：**96 / 96 項全數通過 (`OK`)**。
2. **跨進程熱快取重載**：`warm_import = 7.43s`，`warmup_search_jit() = 0.35s`，`0` `.numba.unresolved$` 符號錯誤。
3. **行尾衛生檢查**：所有修改檔 `0` 筆 `\r\r\n`（CRCRLF）。

### 4. Depth-10 × 5 Runs 修改前後基準對照表（20 盤面）

* **總節點一致性**：修改前總計 **`1,056,156`** nodes vs 修改後總計 **`1,056,156`** nodes（**`0 / 20`** 差異，包含 `nodes_searched`、`quiescence_nodes`、`best_eval`、`best_move` 全部 100% 吻合）。
* **總平均耗時**：`2.176s → 1.752s`（預熱 `1.97s → 0.40s`）。
* **加權總 NPS**（`Σnodes / Σmean_dt`）：`485,290 → 602,738`（**`+24.20%`**）。
* **20 盤面算術平均 NPS**：`452,295 → 589,545`（**`+30.35%`**）；**各盤面中位數均值**：`458,684 → 590,195`（**`+28.67%`**）。

| 盤面 | 著法 (`eval`) | 總節點 (`QS` 節點) | 修改前均值耗時 | 修改後均值耗時 | 修改前 Mean NPS | 修改後 Mean NPS | NPS 增幅 |
| :--- | :---: | ---: | ---: | ---: | ---: | ---: | :---: |
| `EPD_1` | `b1d2` (`105`) | 33,355 (16,315) | 82.5 ms | 51.8 ms | 407,339 | 646,277 | **+58.66%** |
| `EPD_2001` | `c1d2` (`18`) | 44,564 (19,427) | 87.8 ms | 81.7 ms | 511,995 | 550,105 | **+7.44%** |
| `EPD_4001` | `f3e5` (`-15`) | 58,769 (25,336) | 118.8 ms | 96.9 ms | 498,874 | 611,148 | **+22.51%** |
| `EPD_6001` | `f1c4` (`-7`) | 85,703 (43,571) | 173.9 ms | 162.8 ms | 496,269 | 530,169 | **+6.83%** |
| `EPD_8001` | `d1d4` (`42`) | 60,435 (24,494) | 127.3 ms | 110.2 ms | 476,166 | 560,270 | **+17.66%** |
| `EPD_10001` | `d2c4` (`15`) | 62,313 (31,621) | 116.6 ms | 108.9 ms | 545,548 | 586,100 | **+7.43%** |
| `EPD_12001` | `a2a3` (`-6`) | 81,219 (40,220) | 153.9 ms | 128.6 ms | 532,129 | 633,871 | **+19.12%** |
| `EPD_14001` | `e2e4` (`60`) | 106,482 (59,896) | 190.8 ms | 164.8 ms | 563,161 | 648,201 | **+15.10%** |
| `EPD_16001` | `e2d4` (`13`) | 77,928 (40,325) | 153.9 ms | 136.7 ms | 508,985 | 574,951 | **+12.96%** |
| `EPD_18001` | `e1g1` (`44`) | 85,657 (59,054) | 154.7 ms | 114.1 ms | 557,603 | 752,373 | **+34.93%** |
| `EPD_20001` | `a4b3` (`32`) | 44,746 (22,658) | 95.8 ms | 74.9 ms | 478,752 | 605,422 | **+26.46%** |
| `EPD_22001` | `c1e3` (`32`) | 63,387 (30,321) | 119.0 ms | 90.7 ms | 535,425 | 700,835 | **+30.89%** |
| `EPD_24001` | `e2d2` (`55`) | 18,750 (6,578) | 57.4 ms | 40.9 ms | 333,096 | 506,231 | **+51.98%** |
| `EPD_26001` | `f1d3` (`-16`) | 37,116 (20,678) | 75.6 ms | 66.4 ms | 491,945 | 569,352 | **+15.73%** |
| `EPD_28001` | `f1d3` (`65`) | 12,276 (4,145) | 38.3 ms | 25.2 ms | 321,159 | 496,824 | **+54.70%** |
| `EPD_30001` | `f3d2` (`-13`) | 57,723 (29,652) | 127.6 ms | 101.9 ms | 458,566 | 577,586 | **+25.95%** |
| `Startpos` | `d2d4` (`30`) | 41,360 (16,186) | 97.0 ms | 66.8 ms | 437,527 | 627,553 | **+43.43%** |
| `Kiwipete` | `e2a6` (`-117`) | 66,878 (41,887) | 140.2 ms | 103.9 ms | 482,075 | 648,384 | **+34.50%** |
| `Tactical_MG` | `f4f8` (`29999`) | 587 (65) | 20.6 ms | 4.5 ms | 28,932 | 132,171 | **+356.83%** |
| `Rook_EG` | `b4f4` (`21`) | 16,908 (6,194) | 44.8 ms | 20.5 ms | 380,359 | 833,077 | **+119.02%** |

> **註**：`Tactical_MG` 僅 587 nodes（根節點將死），先前因 `np.divide` 老化每次呼叫額外耗費 ~17 ms 導致實測僅 ~29k NPS；改用 `_age_history_tables_jit` 後短步耗時從 20.6 ms 降至 4.5 ms。其餘標準中長盤與殘局盤面（如 `Rook_EG` +119%、`Startpos` +43%、`Kiwipete` +34.5%）則體現延遲計算敵方幾何、`is_giving_check_after_move`、外提 `score_quiets` 查詢與射線前置過濾的綜合加速效果。

---

## Wave 2B：補齊剩餘 Wave 2 架構優化（64B AoS `pawn_table`、TT 對齊、Numba `.nbi` 特化收斂、`quiets` 展開）（2026-11-22）

### 1. 實施範圍與架構變更明細
1. **`engine_types.py` & `pawns.py` — 64B 單 Cache-Line AoS `pawn_table` 打包與緩衝區縮容**：
   * 定義 64-byte 結構化型別 `pawn_table_entry_dtype`（5×`uint64` 位元板 + 2×`int32` `mg`/`eg` + 4×`int16` 兵盾分數 + 2×`int8` 王格 + `uint8` 易位權 + 5B padding = **64 Bytes**，精確對齊單一 CPU Cache Line），將原本分散於 14 條獨立陣列（每次查詢跨 14 條 cache line、總計 17.56 MiB/thread）的 `pawn_table_*` 合併為單一欄位 `('pawn_table', numba_pawn_table_entry_type[::1])`（16.00 MiB/thread）。
   * 於 `SearchContextProxy` 自動綁定 14 個向後相容的 Python `@property` 欄切片視圖（`pawn_table_keys`、`pawn_table_w_king_sq` 等），使 `main.py`、`tools/match_core.py`、`tune_eval_match/inprocess_match.py` 與既有測試契約零摩擦相容。
   * 移除 0 呼叫者死欄位 `aggressor_cache` 與 `victim_cache`（省 64 KiB/thread），將 `SearchContext` StructRef 欄位數由 **80 欄縮減至 65 欄**；並將 `quiet_moves_tried` 與 `quiet_pieces_tried` 由 `(MAX_PLY, 256)` 縮減至 `(MAX_PLY, 64)`（對齊搜尋迴圈 64 步上限，再省 72 KiB/thread）。
2. **`transposition_table.py` — 16B TT 條目自然對齊修復**：
   * 對調 `tt_entry_dtype` 中 `best_move` (`uint16`) 與 `is_pv` (`bool_`) 的欄位順序，使 `is_pv` 位於 offset `11`、`best_move` 對齊至偶數 offset `12..13`，消除每次 TT 讀寫的跨界未對齊 16-bit 存取。
3. **Numba `.nbi` / `.nbc` 多重特化風暴收斂**：
   * `pawns.py`：新增 `inline="never"` 字面量消解輔助 `_p_i64` 與 `_p_bool` 包裝 `evaluate_shelter_aligned` 與 `evaluate_pawn_structure` 呼叫點，將 `evaluate_shelter_aligned` 由 **24 過載收斂至 2 過載**（含 SearchContext 與 standalone 兩路）。
   * `move_generator.py`：為 `is_square_attacked` 與 `get_pinned_pieces` 補上顯式 Numba 簽名並正規化呼叫端型別，使 `is_square_attacked` 由 **13 過載收斂至 1 過載**、`get_pinned_pieces` 由 **4 過載收斂至 1 過載**。
   * `search_heuristics.py`：為 `update_continuation_history` 補上顯式簽名，由 **5 過載收斂至 1 過載**。
   * `search.py`：正規化全部 5 處 `store_tt` 與 7 處 `_see_ge_jit` 熱路徑呼叫端型別，使 `store_tt` 由 **6 過載降至 3 過載**（熱路徑僅 1 過載）、`_see_ge_jit` 由 **12 過載降至 7 過載**（搜尋熱路徑僅 1 過載）。
   * `tuner/codegen/generate_tunable_eval.py`：修正 `_fix_numba_signatures` 僅對實際注入 `theta` 的函式附加 `numba.float64[:]`，並重新生成 `tuner/tunable_eval.py`。
4. **`move_generator.py` & `evaluation.py` 熱路徑微優化**：
   * `generate_pseudo_legal_quiets_buffer`：當單側同時具備短易位與長易位路徑淨空時共享 `e1`/`e8` 未受攻檢查（避免重複呼叫 `is_square_attacked`），並將 `for piece_type in range(5):` 展開為 `N → B → R → Q → K` 5 段直接位元迴圈（維持 100% 相同著法生成順序）。
   * `evaluation.py`：`KnightOnQueen` / `SliderOnQueen` 以 `bb != 0 and (bb & (bb - 1)) == 0` 取代 `count_bits(bb) == 1`。

### 2. 驗證結果
1. **Numba 過載與 `.numba.unresolved$` 檢查**：
   * `unresolved: []`（**`0`** 個 `.numba.unresolved$` 符號）。
   * 磁碟 `.nbi` 過載數：`_search = 1`、`quiescence_search = 1`、`_lazy_smp_helper_loop_jit = 1`、`is_square_attacked = 1`、`get_pinned_pieces = 1`、`update_continuation_history = 1`、`evaluate_shelter_aligned = 2`、`store_tt = 3`、`_see_ge_jit = 7`。
2. **單元與契約測試**（`tests.test_tunable_eval_parity`、`tests.test_endgame_conformance`、`tests.test_pinned_eval_geometry`、`tests.test_see`、`tests.test_search_core_contracts`、`tests.test_lazy_smp`）：
   * 冷編譯後熱快取重跑 **96 / 96 項全數通過（`Ran 96 tests in 21.389s, OK`）**（僅同步更新 `tests/test_search_core_contracts.py:333` 對 Step 14d `_see_ge_jit` 參數正規化字串之斷言）。

### 3. Wave 2B Depth-10 × 5 Runs 完整基準對照表（20 盤面：Baseline vs Wave 2A vs Wave 2B）

* **總節點與評分恆等**：**`mismatches = 0 / 20`**（Baseline / Wave 2A / Wave 2B 總節點數皆為 **`1,056,156`**，20 盤面 `nodes_searched`、`quiescence_nodes`、`best_eval`、`best_move` 100% 一致）。
* **各盤面中位數均值 NPS（Mean-of-Medians，抗背景抖動指標）**：`458,684`（Baseline）→ `590,195`（Wave 2A, `+28.67%`）→ **`601,128`（Wave 2B, `+31.05%`）**。
* **20 盤面算術平均 NPS**：`452,295`（Baseline）→ `589,545`（Wave 2A, `+30.35%`）→ **`592,026`（Wave 2B, `+30.89%`）**。
* **加權總 NPS**（`Σnodes / Σmean_dt`）：`485,290`（Baseline）→ **`597,371`（Wave 2B, `+23.10%`）**（總均值耗時 `2.176s → 1.768s`，預熱 `1.97s → 0.38s`）。

| 盤面 | 著法 (`eval`) | 總節點 (`QS` 節點) | Baseline Mean NPS | Wave 2A Mean NPS | Wave 2B Mean NPS | Wave 2B vs Baseline |
| :--- | :---: | ---: | ---: | ---: | ---: | :---: |
| `EPD_1` | `b1d2` (`105`) | 33,355 (16,315) | 407,339 | 646,277 | **658,545** | **+61.67%** |
| `EPD_2001` | `c1d2` (`18`) | 44,564 (19,427) | 511,995 | 550,105 | **527,638** | **+3.06%** |
| `EPD_4001` | `f3e5` (`-15`) | 58,769 (25,336) | 498,874 | 611,148 | **640,687** | **+28.43%** |
| `EPD_6001` | `f1c4` (`-7`) | 85,703 (43,571) | 496,269 | 530,169 | **590,595** | **+19.01%** |
| `EPD_8001` | `d1d4` (`42`) | 60,435 (24,494) | 476,166 | 560,270 | **601,716** | **+26.37%** |
| `EPD_10001` | `d2c4` (`15`) | 62,313 (31,621) | 545,548 | 586,100 | **608,055** | **+11.46%** |
| `EPD_12001` | `a2a3` (`-6`) | 81,219 (40,220) | 532,129 | 633,871 | **646,296** | **+21.45%** |
| `EPD_14001` | `e2e4` (`60`) | 106,482 (59,896) | 563,161 | 648,201 | **652,129** | **+15.80%** |
| `EPD_16001` | `e2d4` (`13`) | 77,928 (40,325) | 508,985 | 574,951 | **508,442** | **-0.11%** |
| `EPD_18001` | `e1g1` (`44`) | 85,657 (59,054) | 557,603 | 752,373 | **703,235** | **+26.12%** |
| `EPD_20001` | `a4b3` (`32`) | 44,746 (22,658) | 478,752 | 605,422 | **567,603** | **+18.56%** |
| `EPD_22001` | `c1e3` (`32`) | 63,387 (30,321) | 535,425 | 700,835 | **599,447** | **+11.96%** |
| `EPD_24001` | `e2d2` (`55`) | 18,750 (6,578) | 333,096 | 506,231 | **567,439** | **+70.35%** |
| `EPD_26001` | `f1d3` (`-16`) | 37,116 (20,678) | 491,945 | 569,352 | **569,980** | **+15.86%** |
| `EPD_28001` | `f1d3` (`65`) | 12,276 (4,145) | 321,159 | 496,824 | **583,259** | **+81.61%** |
| `EPD_30001` | `f3d2` (`-13`) | 57,723 (29,652) | 458,566 | 577,586 | **577,654** | **+25.97%** |
| `Startpos` | `d2d4` (`30`) | 41,360 (16,186) | 437,527 | 627,553 | **574,734** | **+31.36%** |
| `Kiwipete` | `e2a6` (`-117`) | 66,878 (41,887) | 482,075 | 648,384 | **615,140** | **+27.60%** |
| `Tactical_MG` | `f4f8` (`29999`) | 587 (65) | 28,932 | 132,171 | **180,475** | **+523.78%** |
| `Rook_EG` | `b4f4` (`21`) | 16,908 (6,194) | 380,359 | 833,077 | **867,460** | **+128.06%** |

---

### 4. Wave 2 固定時間（`500 ms/move`）Colab SPRT 實戰對戰驗證（Commit `0f4c2eb` vs `d015345`）

* **實驗目的**：由於 Wave 2（含 2A + 2B）為嚴格「零搜尋樹／零評估變動」的純加速與記憶體佈局優化（固定節點下為 0 差異），因此以**固定每步時間 `--time 500`（`500 ms/move`）**進行成對換先 SPRT 錦標賽，直接檢驗 **NPS 提升轉化為搜尋深度與實戰棋力（Elo）** 的幅度。
* **硬體與對戰配置**（記錄於 [`tournament_colab_runner_se_multicut.ipynb`](../../tournament_colab_runner_se_multicut.ipynb)）：
  * **環境**：Google Colab 8-vCPU `AMD EPYC 7B12`（50 GiB RAM，Python 3.13.18）
  * **引擎對照**：`New` = `chess_engine.classical`（Commit `0f4c2eb`，Wave 2 完整版）vs `Old` = `chess_engine.classical_old`（Commit `d015345` 基準）
  * **對局參數**：`--time 500`（每步固定 0.5 秒）、`--concurrency 7`（7 組平行對局 Worker）、`--tt-mb 64`、開局庫 `data/openings.epd`（成對換先）、預設裁決開啟、SPRT `elo0 = 0.0, elo1 = 10.0`（$\alpha = \beta = 0.05$，邊界 `[-2.94, +2.94]`）。
* **對局結果與統計檢定（於第 780 局 / 390 對正式觸發 `H1 Accepted` 早停）**：
  * **總戰績**：**`New 417.5 - 362.5 Old`**（**780 局：194 勝 447 和 139 負**，得分率 **`53.53%`**，淨勝 **`+55` 局**，和局率 `57.31%`）。
  * **Elo 增益**：**`+24.54 ± 15.92 Elo`**（成對換先群聚 95% CI：**`[+8.54, +40.64]`**，下界顯著 $> 0$）。
  * **SPRT `[0, 10]`**：**`LLR = +2.95`**（突破上界 `+2.94`）→ **`H1 Accepted (Engine improved)` 🏆**。
  * **先後手對稱表現**：
    * `New` 持白：**`55.00%`**（`103W - 223D - 64L`，淨勝 `+39` 局）
    * `New` 持黑：**`52.05%`**（`91W - 224D - 75L`，淨勝 `+16` 局）
  * **成對換先九宮格（共 390 對唯一開局 FEN，0 重複對局）**：
    * `DD: 135 (34.6%)` | `WD: 54 (13.8%)` | `DW: 51 (13.1%)` | `DL: 37 (9.5%)` | `LD: 35 (9.0%)` | `WW: 26 (6.7%)` | `WL: 23 (5.9%)` | `LL: 15 (3.8%)` | `LW: 14 (3.6%)`
    * **雙勝對比**：`WW : LL = 26 : 15`（淨勝 **`+11` 對雙勝**，比值 `1.73x`）
    * **單勝對比**：`(WD + DW) : (DL + LD) = 105 : 72`（淨勝 **`+33` 對單勝**）
    * **成對總淨勝**：`131` 勝對 vs `87` 負對（**淨勝 `+44` 對**）。
  * **對局長度分桶（平均 `51.2` 回合，$\sigma = 20.7$）**：
    * `short (<=25m)`：`n=68`，`3W-59D-6L`（`score = 0.478`）
    * `medium (26-50m)`：`n=354`，**`97W-203D-54L`（`score = 0.561`，淨勝 `+43` 局）**
    * `long (51-80m)`：`n=297`，**`82W-142D-73L`（`score = 0.515`，淨勝 `+9` 局）**
    * `very_long (>80m)`：`n=61`，**`12W-43D-6L`（`score = 0.549`，淨勝 `+6` 局）**
  * **序列穩定性**：前半場 195 對（390 局）`score = 0.532`（`100W-215D-75L`），後半場 195 對（390 局）`score = 0.538`（`94W-232D-64L`）；Lag-1 自相關 `0.0161`、游程檢定 `p = 0.4265`（全程穩定無漂移）。
* **搜尋遙測對比（`parse_search_stats.py`，`New` 39,689 步 vs `Old` 39,707 步，`draw_depth_cap=40`）**：

| 遙測指標 | `Old` (`classical_old`) | `New` (`classical` Wave 2) | 差異 / 增幅 | 統計顯著性 (Welch $t$-test) |
| :--- | :---: | :---: | :---: | :---: |
| **每步平均耗時 (ms)** | `355.8 ms` ($\sigma=81.6$) | `356.3 ms` ($\sigma=82.1$) | `+0.5 ms` (+0.1%) | $t = +0.861, p = 0.3895$（**等時一致**） |
| **7 並發實戰平均 NPS** | `260,640` (med `216,966`) | **`290,074`** (med **`242,205`**) | **`+11.3%`** (med `+11.6%`) | $t = +32.060, p = 4.47 \times 10^{-224}$ (**極顯著**) |
| **每步平均節點數 (Nodes)** | `91,829` (med `79,081`) | **`102,294`** (med **`88,047`**) | **`+11.4%`** (med `+11.3%`) | $t = +30.097, p = 7.03 \times 10^{-198}$ (**極顯著**) |
| **每步平均搜尋深度 (Depth)** | `14.22` ($\sigma=3.14$, med `14`) | **`14.53`** ($\sigma=3.08$, med `14`) | **`+0.31 ply`** | $t = +13.985, p = 2.17 \times 10^{-44}$ (**極顯著**) |
| **深層搜尋比例 (`depth >= 14`)** | `50.5%` | **`56.0%`** | **`+5.5%`** | `16-20 ply`: `20.9% → 23.9%` |

> **結論**：在 8 邏輯核心跑滿 7 對局並發（14 個引擎 Context 共享 L3 Cache 與記憶體頻寬）的嚴苛環境下，Wave 2 的熱路徑延遲計算、64B 單 Cache-Line AoS `pawn_table`、`.nbi` 特化收斂與整數歷史老化仍穩定提供 **`+11.3%` 實戰並發吞吐量**，推升搜尋深度 **`+0.31 ply`**，並在 780 局直接以 **`+24.54 ± 15.92 Elo`（`LLR = +2.95`）擊穿 SPRT H1 上界通過驗收**。待使用者確認後，即可執行 `python tools/sync_classical_old.py --sync` 將 Wave 2 正式固化至 `classical_old/` 生產基準，作為後續 Wave 1A / 1B 除錯的全新對照基線。

---

## Wave 1A：安全／介面／殘局純正確性 BUG 修復（2026-11-22）

> **性質**：搜尋與評估對「一般中局／開局局面」零變動（節點恆等已驗證）；只修正 (a) `boundscheck=False` 下的越界風險、(b) UCI／開局庫／FEN 介面輸出非法資料、(c) 稀有殘局（KBNK、KXK、KBPsK b/g 線、KRPKN、KRPPKRP）的錯誤評分／縮放。對應審計報告 [`CLASSICAL_ENGINE_AUDIT_20261122.md`](CLASSICAL_ENGINE_AUDIT_20261122.md) 的 Wave 1A。

### 1. 修改明細

| Bug | 檔案 | 修復內容 | SF 對照 |
| :---: | :--- | :--- | :--- |
| **#4** | [`search.py`](search.py) `_search` | 將 `ply >= MAX_PLY` 守衛改為 `ply >= MAX_PLY - 1` 並**前移至任何 per-ply 堆疊存取之前**（原本在 `cutoff_cnt[ply+2]`、`follow_pv_stack[ply]` 之後才檢查，且 `ply == 127` 時 6 處 `[ply+1]` 越界）。QSearch 在 `ply >= MAX_PLY` 守衛前無堆疊存取，維持不動 | — |
| **#5** | [`opening_book.py`](opening_book.py) | Polyglot 以「王吃己方車」編碼易位：依 `board_state` 映射 `e1h1/e1a1/e8h8/e8a8 → e1g1/e1c1/e8g8/e8c8` 並設 `SPECIAL_MOVE_FLAG_CASTLING`；兵斜走至空格設 `SPECIAL_MOVE_FLAG_EN_PASSANT`。實測西班牙／義大利開局原回傳非法 `e1h1`，現為合法 `e1g1` | Polyglot 規格 |
| **#6** | [`endgame.py`](endgame.py) `mate_kbnk` | (1) 逃生格不再以 `~strong_pieces` 排除（**無保護**的象可被弱王吃掉 → 非將死；有保護的子本來就落在 `strong_attacks`）；(2) 新參數 `weak_to_move`，逼和／將死捷徑僅在弱方行棋時成立（原強方行棋亦回傳 `0` 幻覺逼和）；(3) 象攻擊以 `occ ^ weak_king` 計算 X-Ray | SF11 `endgame.cpp` KBNK |
| **#14** | `endgame.py` `KBPsK` | b/g 線堡壘改為檢查**雙方所有兵**皆在該線（`(piece_bbs[0] \| piece_bbs[6]) & ~FILE_MASKS[f] == 0`） | SF11 `endgame.cpp:363` |
| **#15** | `endgame.py` | 移除非 SF 的 `KRPKN` 縮放歸零規則（白方／黑方兩段） | SF11 無此規則 |
| **#16** | `endgame.py` `_eval_kxk` | 弱方行棋時：孤王所有鄰格被攻擊（含穿透自身 X-Ray）且未被將軍 → 回傳 `0`（逼和）。利用既有 `is_square_attacked_with_occ` | SF11 `endgame.cpp:124` |
| **#25** | `endgame.py` `KRPPKRP` | `if 1 < r < 6` → `if 0 < r < 6`（第 2 橫排 `sf = 9` 現可達；白／黑兩段） | SF11 `r > RANK_1 && r < RANK_7` |
| **#17** | [`engine_types.py`](engine_types.py) | `eval_weights` 取得失敗不再靜默降級為 `np.zeros(64)`（`evaluation.py` 會在 `boundscheck=False` 下讀到索引 98）；改為明確 `RuntimeError`，並檢查長度 `>= 128` | — |
| **#18** | [`fen_parser.py`](fen_parser.py) | (1) 易位權需王／車位於原位才保留；(2) EP 格需符合行棋方對應橫排、後方有剛雙步之兵、且兩格皆空，否則忽略（**保留標準 FEN 的 EP 設定行為，不改 Zobrist 策略**；EP 雜湊策略屬 Wave 1B Bug #13）；(3) 半步鐘夾限 `[0, 255]`（負值原觸發 `OverflowError`） | SF19 `position.cpp` 驗證 |
| **#29** | `engine_types.py` `reset_search_context` | 補清 `game_history`、`game_history_count`、`tt_generation`、`nmp_min_ply`、`diag_stats`，另含 `cutoff_cnt`、`move_count_stack`、`tt_hit_stack`、`move_is_capture_stack` | — |
| **#30** | [`move.py`](move.py) | `move_to_uci(NO_MOVE)` 回傳 `"0000"`（原為不可能的 `"a1a1"`，將死／逼和盤面 UCI 輸出非法 `bestmove`） | UCI null move |

### 2. 驗證

* **新增回歸測試** [`tests/test_wave1a_fixes.py`](../../tests/test_wave1a_fixes.py)（27 項）：Polyglot 易位／EP／真實開局庫著法皆為合法著法、`NO_MOVE → "0000"`、FEN 畸形輸入消毒、KBNK 三個審計反例與真將死／真逼和、KXK 雙方逼和與有逃生格仍判勝、KBPsK／KRPKN／KRPPKRP 縮放、`eval_weights` 完整表與 `reset_search_context`、`MAX_PLY` 守衛順序契約。
* **審計反例實測（修復前 → 修復後，白方視角）**：
  * `k7/B1K5/1N6/8/8/8/8/8 b - - 0 1`：`+29871`（幻覺將死）→ `+14890`（正常大優勢）
  * `k7/2K5/2N5/8/8/8/8/6B1 w - - 0 1`：`0`（幻覺逼和）→ `+14855`
  * `k7/2Q5/1K6/8/8/8/8/8 b - - 0 1`（逼和）：`-11515` → `0`
  * `1k6/1p6/1P6/4p3/8/3B4/8/4K3 w - - 0 1`：`sf = 0` → `sf = 43`；`8/4k3/4P3/3nK3/8/8/8/4R3 w - - 0 1`（KRPKN）：`sf = 0` → `sf = 43`
  * KRPPKRP `r = 1`：不可達 → `sf = 9`
* **全批次單元測試**（一個 process，`tests.test_wave1a_fixes tests.test_tunable_eval_parity tests.test_endgame_conformance tests.test_pinned_eval_geometry tests.test_see tests.test_search_core_contracts tests.test_lazy_smp tests.test_history`）：**130 項全過**。因 `endgame.py`／`search.py`／`engine_types.py` 變動（Numba 磁碟快取僅以「定義檔」mtime 判定失效，不會偵測被呼叫端變更），已先清除 `chess_engine/classical/__pycache__` 與 `tuner/__pycache__` 全部 `.nbi/.nbc` 後**冷編譯**重跑，耗時 `1516 s`（約 25 分鐘；受背景 CPU 競爭影響偏慢）。
* **節點恆等（20 盤面 Depth 10，與 Wave 2 後基準比對）**：`mismatches = 0 / 20`，總節點 `1,056,156`，`best_move` / `best_eval` / `quiescence_nodes` 逐盤面 100% 一致 — 證明修復對一般局面（開局庫 EPD、Startpos、Kiwipete、戰術中局、Rook 殘局）完全無搜尋樹影響。
* 未執行 Perft：本波未更動 `board_operations` / `move_generator` / `zobrist`。

### 3. 風險與後續

* **#17 行為改變**：`tune_eval_match.eval_weights` 不可匯入時 `SearchContext` 現在會直接失敗（原本靜默產出無意義評估）。部署／打包時務必隨附 `tune_eval_match/eval_weights.py`（或日後改為內建於 `classical/`）。
* **#16 / #6 / #14 / #15 / #25 為稀有殘局修正**：預期對 Elo 影響極小（< 數 Elo、需極多局才可量測）；建議不單獨跑 SPRT，併入 Wave 1B 之後的整合對戰（以 `[-5, 0]` 非退化檢定）一併驗證。
* **#5** 影響 `OwnBook=True` 的 UCI 對局（`tools/tournament.py` 預設關閉 OwnBook，故過去 SPRT 未受影響）。

### 4. 重測效能基準與 Colab 實戰對戰驗證（Wave 1A vs Wave 2）

* **重測效能基準（20 盤面 Depth 10 × 5 次，系統回復正常負載後重跑）**：
  * 總節點數：**`1,056,156`**，`mismatches = 0 / 20`（與 Wave 2 完全一致），總耗時 **`1.740 s`**（Wave 2 為 `1.768 s`）。
  * 加權平均 NPS：`597,371 → 607,033`（**`+1.62%`**）；算術平均 NPS：`592,026 → 594,421`（**`+0.40%`**）；中位數均值 NPS：`601,128 → 598,558`（`-0.43%`）。（與熱路徑無變動預期完全相符；該輪稍早因 25 分鐘冷編譯後筆電降頻 `% Processor Performance = 55.6%` 所測之 `307,009` 已確認屬降頻暫態，本次回復至 `% Processor Performance = 83.56%`、`2187.00 MHz`。）
* **Colab 固定時間（`500 ms/move`，7 並發 Worker，64 MB TT）實戰驗證（Commit `b8b8717` vs `0f4c2eb`，2026-11-22 ~ 11-23）**：
  * **對局規模與總成績**：**2,600 局（1,300 組嚴格成對換先，0 重複對局）**，得分 **`1,305.0 / 2,600`**（**`50.19%`**，**`545W 1520D 535L`**，淨勝 **`+10` 局**，和局率 `58.46%`）。
  * **Pentanomial 五項分佈 `[LL, LD/DL, DD/WL, WD/DW, WW]`**：`[48, 298, 598, 308, 48]`（`WW - LL = 0` 對，`WD - LD = +10` 對；詳細九宮格 `DD:457`, `DL:180`, `WD:166`, `DW:142`, `LD:118`, `WL:88`, `LW:53`, `WW:48`, `LL:48`）。
  * **相對 Elo 與 LOS**：Pentanomial **`+1.34 ± 8.24 Elo`**（成對換先群聚 95% CI **`[-6.91, +9.58]`**，**LOS = `62.5%`**）。
  * **多區間非退化 SPRT（[tools/sprt_calc.py](../../tools/sprt_calc.py)）**：
    * `SPRT[-10.00, +0.00]`：**`LLR = +3.5828`**（`H1 Accepted`）
    * `SPRT[-5.00, +0.00]`：**`LLR = +1.0850`**（正向推進）
    * `SPRT[-3.00, +0.00]`：**`LLR = +0.4813`** / `SPRT[-2.00, +0.00]`：**`+0.2643`** / `SPRT[-1.75, +0.25]`：**`+0.2360`**
  * **搜尋遙測（`New` 131,740 步 vs `Old` 131,718 步）**：平均耗時 `356.9 ms` vs `357.2 ms`（`p = 0.4196`）、平均深度 `14.48` vs `14.46`（`p = 0.3769`）、每步節點 `100,597` vs `100,250`（`p = 0.0751`）、NPS `284,946` vs `283,780`（`+0.4%`, `p = 0.0241`）— 兩版搜尋速度與深度完全持平。
  * **結論與基準同步**：由於 Wave 1A 11 項修復中有 6 項為介面／防崩潰安全守衛（`OwnBook` 預設關閉且未觸發極深越界／畸形 FEN），另外 `KBNK`/`KXK` 亦多數被 `±500 cp` Adjudication 提早裁定，因此主要剩 `KBPsK` / `KRPKN` / `KRPPKRP` 貢獻微幅正增益；2,600 局 `+1.34 Elo` / `+10` 局淨勝已充分完成無退化驗收，並已同步固化至 [`classical_old/`](../classical_old/) 作為後續 **Wave 1B** 的全新對照基線。

---

## Wave 1B-1：修復 Bug #1 Part A — 啟用 Fail-Low 負向 Correction History（2026-11-23）

> **對照基準**：Commit `b212150`（`classical_old/` 已同步至 Wave 1A；本項為嚴格單軸修復，**未改動** `ply > 0` `best_move` 更新邏輯，留待 Part B 獨立驗證）。

### 1. 修復內容（[`search.py`](search.py) `# --- Update Correction History ---`）

* **問題根因**：在 `ply > 0` 時，Step 14 受 `not is_loss(max_eval)` 保護，第 1 個合法著法在 `evaluation > -INFINITY` 下必將 `best_move` 設為非 `NO_MOVE`。原本寫 `has_best_move = (best_move != NO_MOVE)` 導致在全部 `TT_FLAG_ALPHA`（Fail-Low）節點中 `has_best_move` 仍為 `True`，不僅使 `(max_eval > static_score) == has_best_move` 在 `max_eval < static_score` 時 100% 拒絕更新負向校正（`CORRECTION_BONUS_NO_MOVE_DIV = 8` 完全死碼），還會在未證實上界 `static_score < max_eval <= original_alpha` 時錯誤寫入正向校正。
* **單軸修法**：
  * 改為 `has_best_move = (final_flag != TT_FLAG_ALPHA) and (best_move != NO_MOVE)`（對齊 SF19 `search.cpp:1631-1637`：僅於提高 `alpha` 時才認定存在已證實最佳著法）。
  * 僅在 `if has_best_move:` 下檢查 `is_capture_or_promo`（Fail-Low 無 `bestMove`，即使第 1 步碰巧試了吃子也不阻斷全域結構性負向校正）。
  * 加入 `if diff != 0:` 避免無意義寫入（不改動 `test_search_core_contracts.py` 所驗證之核心契約行）。

### 2. 驗證與診斷結果

* **單元測試**：`python -m unittest tests.test_wave1b_fixes tests.test_search_core_contracts tests.test_wave1a_fixes tests.test_lazy_smp tests.test_history -v` — **72 / 72 項全過**（`2.343s` 熱跑）。
  * 新增 [`tests/test_wave1b_fixes.py`](../../tests/test_wave1b_fixes.py)（2 項）：契約檢查 `has_best_move` 條件，並驗證實搜 `Startpos depth=9` 下全部 5 張校正表均同時存在正項（`pos > 0`）與負項（`neg > 0`），且絕對值 $\le 1024$。
* **Numba 快取與符號檢查**：跨進程 `warm_import = 5.84s`、`warmup_search_jit = 0.22s`；`_search` / `quiescence_search` / `_lazy_smp_helper_loop_jit` 均維持 **1** 過載、`unresolved: []`（**`0`** 個 `.numba.unresolved$`）。
* **基準差異與衛生**：`python tools/sync_classical_old.py --diff` 顯示僅 `search.py` 上述單處差異；修改與新增檔案 `CRCRLF = 0`。
* **20 盤面 Depth 10 搜尋樹與校正符號對比（`classical_old` Wave 1A vs `classical` Wave 1B-1）**：
  * **總節點數**：`1,056,156 → 1,059,970`（**`+0.36%`**，樹規模極為穩定）；Weighted NPS `568,866 → 606,272`；著法變動 `9 / 20`、評分變動 `19 / 20`（唯一無變動為 `Tactical_MG` 步殺 `587` 節點）。
  * **Kiwipete Depth-10 校正表分佈 `(pos, neg, min, max, nonzero_mean)`**：

| Correction Table | Wave 1A (`classical_old`) | Wave 1B-1 (`classical`) | 變化判讀 |
| :--- | :--- | :--- | :--- |
| `pawn_correction_history` (W-abs) | `(10, 6, -245, +500, +37.3)` | `(1, 8, -366, +9, -173.0)` | 不再誤寫假正向，反映白方靜態微高估 |
| `minor_correction_history` (W-abs) | `(17, 6, -479, +460, +40.9)` | `(1, 7, -608, +11, -230.2)` | 同上，恢復下修方向 |
| `non_pawn_correction_history_white` | `(18, 0, 0, +513, +155.6)` | **`(1, 6, -551, +13, -275.9)`** | **由 0 負項解除死碼** |
| `non_pawn_correction_history_black` | `(5, 0, 0, +538, +326.6)` | `(2, 0, 0, +148, +109.5)` | Startpos d9 亦確認正負兼具 `(4, 2)` |
| `continuation_correction_history` | `(36, 0, 0, +489, +111.8)` | **`(6, 10, -407, +119, -88.2)`** | **由 0 負項解除死碼** |

### 3. Colab 固定節點（`300k nodes`）SPRT 實戰驗證（Commit `d896770` vs `b212150`）

* **實驗配置**：`--nodes 300000`、`--concurrency 7`、`--tt-mb 64`、成對換先開局（`data/openings.epd`）。
* **總戰績（1,628 局 / 814 對）**：**`New 830.5 - 797.5 Old`**（**`303W 1055D 270L`**，得分率 **`51.01%`**，淨勝 **`+33` 局**）。
* **Pentanomial 五項分佈 `[LL, LD/DL, DD/WL, WD/DW, WW]`**：`[17, 177, 402, 192, 26]`（`WW - LL = +9` 對、`WD - LD = +15` 對，淨勝 **`+24` 對**；九宮格：`WW=26, WD=111, DW=81, WL=40, DD=343, LW=19, DL=93, LD=84, LL=17`）。
* **相對 Elo 與 LOS**：Pentanomial **`+7.04 ± 9.72 Elo`**（95% CI **`[-2.68, +16.76]`**，**LOS = `92.2%`**）；前半場（814 局）`51.66%`、後半場（814 局）`50.37%` 全程穩定為正。
* **多區間 SPRT（[tools/sprt_calc.py](../../tools/sprt_calc.py)）**：
  * `SPRT[-10.00, +0.00]`：**`LLR = +4.8977`**（`H1 Accepted`）
  * `SPRT[-5.00, +0.00]`：**`LLR = +1.9411`** / `SPRT[-3.00, +3.00]`：**`+1.7191`** / `SPRT[0.00, +5.00]`：**`+0.9241`** / `SPRT[0.00, +10.00]`：**`+0.8314`**
* **結論與同步決策**：已以 `92.2%` LOS 確認無退步並取得實質正增益（預期在修復 Bug #2 移除 `lazy=True` 粗評污染後校正訊號會進一步純化）；已依使用者確認執行 `python tools/sync_classical_old.py --sync` 將 [`classical_old/`](../classical_old/) 推進至 Wave 1B-1 基準，準備進入 **Wave 1B-2（Bug #2）**。

---

## Wave 1B-2：修復 Bug #2 — 禁止 `lazy=True` 粗評寫入 `TT.static_eval` 與校正歷史（2026-11-24）

> **對照基準**：Commit `648d8ac`（`classical_old/` 已同步至 Wave 1B-1；嚴格單軸修復，未混入 Bug #3 QSearch `TT_FLAG_EXACT` 修正）。

### 1. 修改明細（[`search.py`](search.py) 三處）

1. **TT 完整靜態分複用**（TT Probe 後）：當 `tt_hit and tt_static_eval_raw != 32767` 時，設定 `static_eval_is_full = True`（因日後寫入 TT 的靜態分保證為 `lazy=False` 完整 HCE，可安全避免 RFP/Razoring/NMP/FP 重複計算完整評估；所有 `cached_pinned_*` 下游均已具備 `PINNED_UNCOMPUTED_SENTINEL` 檢查）。
2. **Correction History 更新前升級完整評估**（`# --- Update Correction History ---`）：於安靜深度 $\ge 4$ 節點且 `not static_eval_is_full` 時，在執行校正更新前呼叫 `_evaluate_position_jit(..., False, search_context)` 與 `apply_correction_history_score(...)` 升級至完整 HCE 並設 `static_eval_is_full = True`（使校正歷史不再針對缺少 Tempo／兵型／王安全／機動性／威脅的粗評訓練，並讓 `store_tt` 一併寫入精確完整靜態分）。
3. **阻斷 `lazy=True` 寫入 `TT.static_eval`**：`store_tt` 前僅當 `static_eval_is_full and raw_static_eval != -INFINITY and abs(raw_static_eval) < MATE_SCORE - MAX_PLY` 才寫入 `raw_static_eval`，否則存哨兵 `32767`，防止 QSearch 葉節點把 `lazy=True` 粗評當作 `stand_pat`。

### 2. 驗證與診斷結果

* **單元測試**：`python -m unittest tests.test_wave1b_fixes tests.test_search_core_contracts tests.test_wave1a_fixes tests.test_lazy_smp tests.test_history -v` — **74 / 74 項全過**。
  * 新增 [`TestBug2LazyEvalTTIsolation`](../../tests/test_wave1b_fixes.py)：驗證結構契約，並於審計反例 `r4rk1/ppp3p1/2n4p/4p1Nq/2B2Q2/8/PPP3PP/R4R1K w - - 0 1` 與 `Kiwipete` 以 `depth = 2 / 6` 實搜確認 `probe_tt_snapshot` 讀回之 `tt_static_eval` 絕不為 `lazy_eval`（僅為 `32767` 或 `full_eval`）。
* **Numba 快取與符號檢查**：`warm_import = 6.51s`、`warmup_search_jit = 0.23s`；`_search` / `quiescence_search` / `_lazy_smp_helper_loop_jit` 各 **1** 過載、`unresolved: []`。
* **20 盤面 Depth 10 對照（`classical_old` Wave 1B-1 vs `classical` Wave 1B-2）**：
  * **總節點數**：`1,059,970 → 900,152`（**`-15.08%`**，搜尋樹顯著收斂！）
  * **Weighted NPS**：`644,881 → 643,029`（`-0.29%`，靠 TT 完整靜態分複用幾乎完全抵銷 `Correction History` 升級完整評估的開銷）
  * **著法／評分變化**：`7 / 20` 盤面改變最佳著法、`18 / 20` 盤面改變評分（`EPD_6001 f1c4→f1b5`, `EPD_8001 e3d4→d1d4`, `EPD_10001 h2h3→d2c4`, `EPD_14001 d1a4→f4e5`, `EPD_16001 e2f4→e1g1`, `EPD_18001 c3b5→e1g1`, `EPD_22001 a2a3→c1e3`）。
  * **Kiwipete Depth-10 校正表分佈**：5 張校正表均維持穩定負向修正（`pawn (1,10)`, `minor (1,9)`, `np_white (1,9)`, `np_black (2,0)`, `cntcv (6,14)`），且不致因 `lazy=True` 缺特徵而過度外推（`non_pawn_correction_history_white` nonzero mean 由 `-275.9` 收斂至 `-184.9`）。

> **後續紀錄**：使用者於 2026-11-24 確認 Wave 1B-2 測試結果無退步，已執行 `python tools/sync_classical_old.py --sync` 將 [`classical_old/`](../classical_old/) 同步至 Wave 1B-2，作為 Wave 1B-3（Bug #3 + #8）的對照基準。

---

## Wave 1B-3：修復 Bug #3（QS `TT_FLAG_EXACT` 覆寫深層 TT）與 Bug #8（無鎖 TT 競態與欄位完整性）（2026-11-24）

> **對照基準**：`classical_old/` 已同步至 Wave 1B-2；本波維持 `classical_old/` 於 Wave 1B-2 不動，以便單軸 SPRT 驗證 Bug #3 + #8。

### 1. 修改明細

1. **[`transposition_table.py`](transposition_table.py)（Bug #8 + Bug #3 防禦守衛）**：
   * **`penalize_tt`**：進入槽位先以區域純量快照全欄位；遇 `TT_FLAG_NONE` 跳過（`continue`）、`> TT_FLAG_BETA` 終止；先驗算 16-bit XOR checksum 才允許修改（拒絕把 SMP 撕裂條目「封成合法 checksum」）；深度未變時不寫回；有變動時以已驗證區域純量重算 checksum 並完整寫回。
   * **`probe_tt_snapshot`**：於 `e_key == key32` 且 `e_flag == TT_FLAG_NONE` 時改為 `continue`（避免 `key32 == 0` 空格提前中斷 4-way 掃描）。
   * **`probe_tt_best_move`**：移除經 `probe_tt(...)` 回傳可變結構指標的 TOCTOU 讀取，改為直接於區域純量快照並驗算 checksum（保留 `probe_tt` / `_EMPTY_TT_ENTRY` 匯出及 `flag == TT_FLAG_NONE` 測試契約）。
   * **`store_tt`**：
     * 精確匹配條件改為 `e_key == key32 and e_flag != TT_FLAG_NONE`，快照並驗證舊 checksum（`e_valid`）；若舊條目損毀則強制乾淨覆寫，不繼承撕裂的 `best_move` 或 `static_eval`。
     * **Bug #3 守衛**：`flag == TT_FLAG_EXACT and (depth > 0 or e_depth == 0)` 禁止 `depth=0` 的 `EXACT` 條目覆寫 `depth > 0` 主搜尋條目。
     * `replace=True` 無條件寫回 `static_eval`（來值為 `32767` 且舊條目合法時沿用 `e_static_eval`），消除算進 checksum 卻漏寫欄位的不一致。
     * `else:`（不覆寫）路徑僅在 `updated == True` 時才以已驗證區域純量重算 checksum 並寫回；允許 `bm_u16 != 0 and flag != TT_FLAG_ALPHA` 在 `(e_best_move == 0 or (depth > 0 and e_flag == TT_FLAG_ALPHA))` 時補寫較可靠 `best_move`；次級將死老化改用 `abs(np.int32(e_score))` 修正 Numba 中 `int16(-32768)` 溢位問題。
     * 碰撞替換迴圈改用無符號區域純量快照 `c_flag` / `c_gen` / `is_pv`。
2. **[`search.py`](search.py) `quiescence_search`（Bug #3）**：
   * 移除未用變數 `original_alpha`，並自 `probe_tt_snapshot` 解包 `qs_tt_is_pv`，於全部 3 處 `store_tt` 呼叫保留 `bool(qs_tt_is_pv)` 並統一傳入 `int(_i32(...))` 型別。
   * Stand-pat beta 截斷之 `store_tt` 改為僅於 `qs_tt_flag == TT_FLAG_NONE` 時寫入（對齊 SF19 `search.cpp:1750`）。
   * 無吃子葉節點（`move_count == 0`）改存 `TT_FLAG_ALPHA`（原誤存 `TT_FLAG_EXACT`）。
   * 著法迴圈結尾改存 `TT_FLAG_BETA if best_eval >= beta else TT_FLAG_ALPHA`（永不於 QS 寫入 `TT_FLAG_EXACT`，對齊 SF19 `search.cpp:1877`）。

### 2. 驗證與診斷結果

* **單元測試**：`python -m unittest tests.test_wave1b_fixes tests.test_search_core_contracts tests.test_lazy_smp tests.test_wave1a_fixes tests.test_history -v` — **82 / 82 項全過**（`6.382s`）。
  * 於 [`tests/test_wave1b_fixes.py`](../../tests/test_wave1b_fixes.py) 新增 `TestBug3QSearchTTNoExactOverwrite`（3 項）與 `TestBug8LocklessTTSafety`（5 項），涵蓋 QS 無 `TT_FLAG_EXACT` 契約、`depth=0` 守衛、實搜保留 `depth=12` TT 與零 `d0_EXACT`、`penalize_tt` 拒封撕裂條目、`store_tt` 撕裂清理、`static_eval` 寫回一致、`int16(-32768)` 次級老化及 `probe_tt_best_move` 純量快照；另於 `TestBug1PartANegativeCorrectionHistory` 補入黑先中局盤面（`r2q1rk1/ppp2ppp/2n1bn2/2bpp3/4P3/2NP1NP1/PPP1QPBP/R1B2RK1 b - - 0 8`）以穩定覆蓋 `non_pawn_correction_history_black` 負向樣本（Bug #3 清除 QS 假截斷後，原兩盤白先 depth-9 測試已不足以固定產生黑方非兵負向節點）。
* **Numba 快取與符號檢查**：跨進程 `warm_import = 4.30s`、`warmup_search_jit = 0.12s`；`.nbi` 磁碟過載數 `_search = 1`、`quiescence_search = 1`、`_lazy_smp_helper_loop_jit = 1`、`probe_tt_best_move = 1`、`probe_tt_snapshot = 1`、`penalize_tt = 2`、`store_tt = 3`；LLVM IR 檢查 `unresolved_ir_lines: []`（`0` `.numba.unresolved$`）。
* **基準差異與衛生**：`python tools/sync_classical_old.py --diff-code` 僅顯示 `search.py` 與 `transposition_table.py` 上述修復；`CRCRLF = 0`。

### 3. Depth-10 連續性與 Depth-14 多資料集對照（Wave 1B-2 `classical_old` vs Wave 1B-3 `classical`，64 MB TT）

* **Depth-10 連續性基準（18 盤面：16 抽樣 `data/openings.epd` + `Startpos` + `Kiwipete`）**：
  * Total nodes：`882,030 → 1,062,334`（**`+20.44%`**，幾何平均 `1.2280x`）；QS nodes：`439,402 → 533,892`（`+21.50%`）；Weighted NPS：`785,241 → 802,418`（**`+2.19%`**）；`mv_chg = 4/18`、`eval_chg = 14/18`、`mean|dEval| = 10.6 cp`；**`d0_EXACT: 16,243 → 0`**；**`TT d≥6: 1,101 → 1,534`（`+39.33%`）**；`TT_hits: 41,225 → 46,879`。
* **Depth-14 多資料集測試（共 40 盤面：`.epd` 與 `tuner/data/hce/val_pgn.npz`）**：

| 資料集來源 | 盤面數 | 總節點 (`Old → New`) | 變動 (Geomean) | Weighted NPS | 變著 / 變分 (`mean\|dEval\|`) | `d0_EXACT` (`Old → New`) | `TT d≥6` 保留量 |
| :--- | :---: | ---: | :---: | :---: | :---: | :---: | :---: |
| `data/openings.epd` | 10 | `4,181,301 → 4,044,130` | `-3.28%` (`0.9898x`) | `766,596 → 756,303` (`-1.34%`) | `4/10` / `10/10` (`13.1 cp`) | `59,682 → 0` | `14,034 → 13,108` (`-6.60%`) |
| `data/sts/STS1-STS15_LAN_v6.epd` | 10 | `2,535,525 → 3,390,789` | `+33.73%` (`1.2971x`) | `794,046 → 780,147` (`-1.75%`) | `4/10` / `8/10` (`30.2 cp`) | `43,773 → 0` | `10,840 → 15,405` (`+42.11%`) |
| `data/hist_diag_puzzles_500.epd` | 10 | `1,484,445 → 1,667,647` | `+12.34%` (`0.9584x`) | `774,645 → 806,115` (`+4.06%`) | `2/10` / `8/10` (`69.7 cp`) | `31,532 → 0` | `6,230 → 5,872` (`-5.75%`) |
| `val_pgn.npz` MG (`18..26` 子) | 5 | `1,758,508 → 1,940,656` | `+10.36%` (`1.3153x`) | `789,700 → 801,659` (`+1.51%`) | `2/5` / `5/5` (`14.8 cp`) | `21,596 → 0` | `7,209 → 8,352` (`+15.86%`) |
| `val_pgn.npz` EG (`7..13` 子) | 5 | `2,078,235 → 1,687,408` | `-18.81%` (`0.9958x`) | `1,550,485 → 1,465,878` (`-5.46%`) | `0/5` / `4/5` (`8.0 cp`) | `85,452 → 0` | `4,703 → 4,417` (`-6.08%`) |
| **總計 (`D14_ALL`)** | **40** | **`12,038,014 → 12,730,630`** | **`+5.75%`** (`1.0893x`) | **`851,886 → 830,209`** (`-2.54%`) | **`12/40` / `35/40` (`30.1 cp`)** | **`242,035 → 0`** | **`43,016 → 47,154` (`+9.62%`)** |

* **關鍵判讀**：
  * 舊版在 40 個 Depth-14 盤面合計產生 **`242,035` 筆 `depth=0, TT_FLAG_EXACT` 條目**（尤以殘局 `val_pgn_EG` 單組高達 `85,452` 筆、`VAL_EG_5000` 單盤 `51,764` 筆最甚）；修復後完全清零為 **`0`**，全庫 `depth >= 6` 深層 TT 保留量提升 **`+9.62%`**（STS 更達 `+42.11%`），`TT_hits` 由 `633,939` 增至 `651,798`。
  * 消除 QS 誤標 `EXACT`（把帶 Delta/SEE 剪枝的界限錯當精確值）引發的假截斷後，Depth-14 總節點僅微增 `+5.75%`（殘局反降 `-18.81%`、開局 `-3.28%`），並修正多盤明顯估值失真（如 `PUZ_200 +522 → +55`、`STS_360 +38 → -35`、`OPEN_6000 +30 → -6`、`PUZ_250 e8b8(+68) → h6e6(-14)`）。

### 4. 固定節點（`300k nodes`）實戰對戰驗證（`tournament_analysis/wave1b3_300k.pgn`，Wave 1B-3 vs Wave 1B-2）

* **882 局中段紀錄（同步決策點，`c464f50`）**：`452.5 - 429.5`（`51.30%`，`164W 577D 141L`，`+9.06 ± 13.15 Elo`，LOS `91.2%`，`SPRT[-10, 0] LLR = +3.1255` 觸發 `H1 Accepted`），當場歸檔 `chess_numba_20261124.bundle` 並同步 `classical_old/`。
* **2,000 局完整收斂結果（`tools/sprt_calc.py`，1,000 對成對換先）**：
  * **總戰績與得分**：**`New 998.0 - 1002.0 Old`**（**`49.90%`**，**`350W 1296D 354L`**，淨差 `-4` 局）。
  * **Pentanomial 五項分佈 `[LL, LD/DL, DD/WL, WD/DW, WW]`**：`[28, 229, 483, 239, 21]`（`WW - LL = -7` 對、`WD - LD = +10` 對）。
  * **相對 Elo 與 LOS**：Pentanomial **`-0.69 ± 8.77 Elo`**（95% CI **`[-9.47, +8.08]`**，**LOS = `43.8%`**；WDL `-0.69 ± 9.03`，LOS `44.0%`）。
  * **多區間 SPRT（Pentanomial）**：`[-12.00, +0.00] LLR = +3.1744`（**`H1 Accepted`**）、`[-10.00, +0.00] +2.1472`、`[-5.00, +0.00] +0.4504`、`[-3.00, +0.00] +0.1205`、`[-3.00, +3.00] -0.2081`、`[+0.00, +5.00] -0.7971`、`[+0.00, +10.00] -2.8406`。
* **對局結構與序列穩定性（`game_stats_report.txt`，2,000 局完整報告）**：
  * 和局率 `64.80%`、平均局數 `51.2` 回合（$\sigma = 21.5$）；持白 `53.45%`（`213W 643D 144L`）、持黑 `46.35%`（`137W 653D 210L`）。
  * 序列穩定性（1,000 對）：前半 500 對 `0.518`、後半 500 對 `0.480`；Lag-1 自相關 `0.0241`、游程檢定 `p = 0.2925`。
* **搜尋遙測對比（`search_stats_report.txt`，2,000 局樣本：`New` 101,910 步 vs `Old` 101,864 步）**：
  * 平均搜尋深度 `16.25`（$\sigma=3.40$）vs `16.23`（$\sigma=3.37$）（`+0.02`, Welch $t=+1.101, p=0.2707$；`depth >= 14`：`86.2%` vs `86.1%`）。
  * 每步平均節點 `183,383` vs `183,428`（`-0.0%`, $p=0.7192$）、每步耗時 `336.2 ms` vs `335.9 ms`（$p=0.3481$）、平均 NPS `606,495` vs `608,530`（`-0.3%`, $p=0.1041$）；同深度（`d = 12..24`）節點比穩定落於 **`0.995–1.002`**。
* **結論**：Bug #3（禁止 QS 寫 `TT_FLAG_EXACT`）與 Bug #8（無鎖 TT 競態與 `int16(-32768)` 溢位）在單執行緒 `300k nodes / 64 MB TT` 實戰下與 Wave 1B-2 持平無退化（`-0.69 ± 8.77 Elo`、`[-12, 0]` H1 通過），其正確性與 SMP 並發防護已正式納入 [`classical_old/`](../classical_old/) 基線，隨後推進 **Wave 1B-4（Bug #7）**。

---

## Wave 1B-4：修復 Bug #7 — 升變步於吃子與 QSearch 排序評分修正（2026-11-24）

> **對照基準**：Commit `c464f50`（`classical_old/` 已同步至 Wave 1B-3；本波維持 `classical_old/` 於 Wave 1B-3 不動，以便單軸驗證 Bug #7）。

### 1. 修改明細（[`search_heuristics.py`](search_heuristics.py)）

1. **`score_captures_lazy`（[#L329-L360](search_heuristics.py#L329-L360)）**：
   * 單次讀取 `special_flag = get_special_move_flag(move)` 並供吃過路兵與升變共用。
   * 當 `special_flag == SPECIAL_MOVE_FLAG_PROMOTION` 時，於 `mvv_lva` 加上 **`MG_MATERIAL_VALUES[get_promotion_piece(move) + 1] - MG_MATERIAL_VALUES[PAWN]`**（使無吃子升變依 `Q > R > B > N` 排序而非全部並列 `0` 分，吃子升變亦不再 `Q/R/B/N` 同分）。
2. **`score_captures_with_tt_lazy`（[#L362-L416](search_heuristics.py#L362-L416)）**：
   * 同樣為 `is_promotion = (special_flag == SPECIAL_MOVE_FLAG_PROMOTION)` 加上升變價值增量（`MG_MATERIAL_VALUES[promo + 1] - MG_MATERIAL_VALUES[PAWN]`）。
   * 新增 **`elif is_promotion: base_score += QS_EVASION_CAPTURE_BUCKET`**（位於 `if victim_rel != -1:` 與 `elif aggressor_type >= 0:` 之間），使無吃子升變不再落入安靜逃將分支（原本會誤吃 `pawn_history` 負分而排在虧損吃子 `QxP` 之後），同時完整保留既有安靜逃將（`get_quiet_stat_score` + `QS_EVASION_QUIET_CLAMP`）契約。

### 2. 驗證與診斷結果

* **單元與契約測試**（清除 `*search*` / `*transposition_table*` 過期 `.nbi/.nbc` 後冷編譯重跑 `tests.test_wave1b_fixes tests.test_search_core_contracts tests.test_lazy_smp tests.test_wave1a_fixes tests.test_history`）：**84 / 84 項全過**（`16.504s`）。
  * 於 [`tests/test_wave1b_fixes.py`](../../tests/test_wave1b_fixes.py) 新增 `TestBug7PromotionScoring`（2 項）：驗證 `score_captures_lazy` 的無吃子／吃子升變嚴格滿足 `Q > R > B > N > 0`，以及 `score_captures_with_tt_lazy` 中無吃子變后嚴格高於 `QS_EVASION_CAPTURE_BUCKET`、虧損吃子 `QxP` 與安靜逃將，且升變子類滿足 `Q > R > B > N`。
* **Numba 快取與符號檢查**：`warm_import = 7.11s`、`warmup_search_jit = 0.33s`；`_search` / `quiescence_search` / `_lazy_smp_helper_loop_jit` 各 **1** 過載、`unresolved: []`（`0` 個 `.numba.unresolved$`）。
* **基準差異與衛生**：`python tools/sync_classical_old.py --diff` 確認僅 `search_heuristics.py` 上述修復；`CRCRLF = 0`。
* **Depth-10 對照基準（`classical_old` Wave 1B-3 vs `classical` Wave 1B-4）**：
  * **20 個標準盤面**：總節點 `1,080,177 → 1,079,934`（**`-0.02%`**），`0 / 20` 變著、`0 / 20` 變分；Weighted NPS `643,139 → 654,694`（無額外熱路徑開銷）。
  * **5 個升變專題盤面**：總節點 `216,505 → 201,459`（**`-6.95%`**），其中將軍下含無吃子升變的 `Promo_QSEvasion`（`3rk3/P7/4p3/3p4/4Q3/8/8/3K4 w - - 0 1`）節點數從 `80,920 → 64,599`（**`-20.17%`**），Depth-10 評估從 `1258 → 11385`（更早搜出 `VALUE_KNOWN_WIN` 升變線路）。

### 3. Colab 固定節點（`400k nodes`）實戰對戰最終紀錄（[`tournament_colab_runner_se_multicut copy.ipynb`](../../tournament_colab_runner_se_multicut%20copy.ipynb)，Commit `754255c` vs `c464f50`）

* **實驗配置**：`--nodes 400000`、`--concurrency 7`、`--tt-mb 64`、嚴格成對換先開局（`data/openings.epd`），跑至第 **3,090 局 / 1,545 對**終止。
* **總戰績與統計檢定**：
  * **得分**：**`New 1550.0 - 1540.0 Old`**（**`548W 2004D 538L`**，勝率 **`50.16%`**，淨勝 **`+10` 局**，和局率 `64.85%`）。
  * **成對九宮格與 Pentanomial `[LL, LD/DL, DD/WL, WD/DW, WW]`**：`[39, 348, 761, 358, 39]`（九宮格：`DD:649, WD:205, DL:202, DW:153, LD:146, WL:74, LL:39, WW:39, LW:38`；`WW - LL = 0` 對、`WD - LD = +10` 對）。
  * **相對 Elo 與 LOS**：Pentanomial **`+1.12 ± 7.26 Elo`**（95% CI **`[-5.91, +8.16]`**，**LOS = `62.3%`**）。
  * **多區間 SPRT（`tools.match_core.SPRTTest`）**：
    * **`SPRT[-10, 0]`**：**`LLR = +4.76`**（**`H1 Accepted` — 確認無退化**）
    * `SPRT[-5, 0]`：**`+1.41`** | `SPRT[-3, 0]`：**`+0.61`** | `SPRT[-1.75, +0.25]`：**`+0.29`** | `SPRT[-3, +3]`：**`+0.52`**
    * `SPRT[0, +5]`：`-0.53` | `SPRT[0, +10]`：**`-3.01`**（`H0 Accepted` — 因升變局佔比有限：整體對局和局平均升變僅 `0.05` 次、決勝局 `0.14–0.17` 次）
* **序列穩定性與執色分析**：
  * 前半 772 對 `0.504`、後半 773 對 `0.499`（Lag-1 自相關 `0.0196`、游程檢定 `p = 0.5950`）；持白 `53.07%`（`318W 1004D 223L`）、持黑 `47.25%`（`230W 1000D 315L`）。
* **搜尋遙測對比（`New` 155,101 步 vs `Old` 155,128 步）**：
  * 平均深度 `16.99` vs `16.98`（`p = 0.3591`）、每步節點 `243,571` vs `243,373`（`+0.1%`, `p = 0.1396`）、耗時 `870.9 ms` vs `887.5 ms`、平均 NPS `322,514` vs `315,949`（**`+2.1%`**）；同深度（`d=12..24`）節點比 `0.998–1.005`。
* **結論**：正式通過 **`SPRT[-10, 0]`（`LLR = +4.76`）無退化驗收**，先前同步 [`classical_old/`](../classical_old/) 至 Commit `f7d271a` 的基準決策完全成立。

---

## Wave 1B-5：修復 Bug #9 — PV 節點零窗口 Fail-High 強制全窗口驗證（2026-11-24）— ❌ 已回退（REVERTED）

> **對照基準**：Commit `f7d271a`（`classical_old/` 已同步至 Wave 1B-4；本波維持 `classical_old/` 於 Wave 1B-4 不動，以便單軸驗證 Bug #9）。

### 1. 修改明細（[`search.py`](search.py) `_search` 兩處）

1. **非 LMR / 首段零窗口 Fail-High 分支（[#L2979-L2983](search.py#L2979-L2983)）**：
   * 移除 `and evaluation < beta`，將 `do_full_pv_search = is_pv and evaluation < beta` 改為 **`do_full_pv_search = is_pv`**（對齊 SF19 `search.cpp:1409` `if (PvNode && (moveCount == 1 || value > alpha))`）。
2. **LMR 重搜後全窗口判斷（[#L3044](search.py#L3044)）**：
   * 移除 `and evaluation < beta`，將原本的 `if is_pv and evaluation > alpha and evaluation < beta: ...` 收斂為 **`do_full_pv_search = is_pv and evaluation > alpha`**。
* **修復原理**：第 2 步以後的非 PV 零窗口搜尋允許 RFP / NMP / ProbCut / LMP / FP / SEE / TT-cut 等激進剪枝，其 fail-soft 回傳的 `evaluation >= beta` 可能帶有不精確界限或缺乏真實 `pv_table[ply+1]` 主變；過去因 `evaluation < beta` 跳過 `is_pv=True` 全窗口驗證，會直接讓未驗證的 fail-soft 高分決定 PV 截斷與根著法排序。

### 2. 驗證與診斷結果

* **單元與契約測試**（清除 `*search*` 舊 `.nbi/.nbc` 後冷編譯並執行 `tests.test_wave1b_fixes tests.test_search_core_contracts tests.test_lazy_smp tests.test_wave1a_fixes tests.test_history`）：**86 / 86 項全過**（熱跑 `5.278s`）。
  * 於 [`tests/test_wave1b_fixes.py`](../../tests/test_wave1b_fixes.py) 新增 `TestBug9PVFailHighFullWindowVerification`（2 項）：契約驗證兩處不再出現 `evaluation < beta`；於對稱兵殘局（`4k3/4p3/8/8/8/8/4P3/4K3 w - - 0 1`）對非首步子節點植入 `TT_FLAG_ALPHA (-5000, depth=10)` 誘發零窗口 fail-soft `+5000 >= beta (50)`，實測 `depth=3`（無 LMR）與 `depth=5`（含 LMR）皆確實觸發 `is_pv=True` 全窗口重搜驗證，不再回傳未驗證的 `5000`。
* **Numba 快取與符號檢查**：`warm_import = 8.41s`、`warmup_search_jit = 0.27s`；`_search` / `quiescence_search` / `_lazy_smp_helper_loop_jit` 各維持 **`1`** 過載、`unresolved: []`、`unresolved_llvm: []`。
* **基準差異與衛生**：`python tools/sync_classical_old.py --diff-code` 僅顯示 `search.py` 上述 Bug #9 修復；`CRCRLF = 0`。
* **20 盤面 Depth-10 對照（`classical_old` Wave 1B-4 vs `classical` Wave 1B-5，64 MB TT）**：
  * **總節點數**：`1,080,177 → 990,157`（**`-8.33%`**，顯著收斂且無節點膨脹）。
  * **Weighted NPS**：`362,590 → 451,323`（無異常額外負擔）。
  * **著法／評分變化**：`7 / 20` 盤面改變最佳著法、`17 / 20` 盤面改變評分；`Tactical_MG`（`588` nodes）與 `Startpos` 著法維持不變，中盤多處高節點盤面大幅收斂（如 `EPD_14001 -73.94%`, `EPD_28001 -71.59%`, `EPD_1 -51.12%`）。

### 3. Colab 固定節點（`400k nodes`）實戰對戰驗證（[`tournament_colab_runner_se_multicut.ipynb`](../../tournament_colab_runner_se_multicut.ipynb)，Commit `62473d5` vs `f7d271a`）

* **實驗配置**：`--nodes 400000`、`--concurrency 7`、`--tt-mb 64`、嚴格成對換先開局（`data/openings.epd`），於第 **1,178 局 / 589 對**觸發 `SPRT[0, +10]` 下界早停。
* **總戰績與統計檢定**：
  * **得分**：**`New 578.5 - 599.5 Old`**（**`200W 757D 221L`**，勝率 **`49.11%`**，淨負 **`-21` 局**，和局率 `64.26%`）。
  * **成對九宮格與 Pentanomial `[LL, LD/DL, DD/WL, WD/DW, WW]`**：`[24, 132, 295, 117, 21]`（九宮格：`DD:254, DL:71, WD:70, LD:61, DW:47, WL:25, LL:24, WW:21, LW:16`；`WW - LL = -3` 對、`WD - LD = -15` 對）。
  * **相對 Elo 與 LOS**：Pentanomial **`-6.19 ± 11.86 Elo`**（95% CI **`[-18.18, +5.78]`**，**LOS = `15.5%`**）。
  * **多區間 SPRT（`tools.match_core.SPRTTest`）**：`[0, +10] LLR = -3.00`（**`H0 Accepted` 拒絕**）、`[0, +5] -1.17`、`[-3, +3] -1.00`、`[-5, 0] -0.50`、`[-3, 0] -0.38`、`[-10, 0] -0.32`。
* **序列穩定性與遙測（`New` 59,890 步 vs `Old` 59,872 步）**：
  * 前半 294 對 `0.494`、後半 295 對 `0.488`（前後雙半皆負，Lag-1 `-0.0274`、游程檢定 `p = 0.4433`）。
  * 平均深度 `16.94` vs `16.94`（`p = 0.8376`）、每步節點 `242,881` vs `243,531`（`-0.3%`）、NPS `313,137` vs `312,002`（`+0.4%`）；同深度（`d=13..21`）節點比 `0.994–0.999`。
* **初步技術診斷與處置建議**：
  * 與 Wave 1B-4 不同，Wave 1B-5 屬於全局每次搜尋都會觸發的 PV 重搜機制，卻在固定節點對戰呈現前後雙半均劣於基線（`LOS = 15.5%`, `-6.19 ± 11.86 Elo`, `SPRT[-3, +3] = -1.00`）。
  * 主因研判：(1) 在根節點 `ply == 0` 外層已有 Aspiration Window 迴圈，非首步在窄視窗 Fail-High（`>= beta`）時強制先用原窄視窗跑一次 `is_pv=True` 全窗口重搜（依 H9 關閉 TT 分數截斷＋全套前向剪枝）再於外層放寬視窗重搜，會形成雙重重複搜尋消耗固定節點預算；(2) 本機在 LMR 已先經 `adjusted_depth` 非 PV 驗證達 `>= beta` 後再啟重型 `is_pv=True` 全窗口驗證，於固定節點預算下投資報酬率為負。
  * **處置結果（❌ 已回退／REVERTED，方案 A）**：依用戶決議採取方案 A，已將 [`search.py`](search.py) 與 [`tests/test_wave1b_fixes.py`](../../tests/test_wave1b_fixes.py) 中的 Bug #9 修改全數回退並還原至已驗收之 Wave 1B-4 基線（[`classical_old/`](../classical_old/) Commit `f7d271a`），同時完整保留本節 1,178 局 `-6.19 ± 11.86 Elo` 實測與診斷紀錄以免重蹈退化覆轍，隨後直接推進 **Wave 1B-6（Bug #10）**。

---

## Wave 1B-6：修復 Bug #10 — ProbCut 堆疊狀態隔離與 QS 呼叫順序修正（2026-11-25）— ❌ 已回退（REVERTED）

> **對照基準**：Commit `f7d271a` / `1c95172`（`classical_old/` 維持於已驗收之 Wave 1B-4，Wave 1B-5 已回退；本波單軸驗證 Bug #10）。

### 1. 修改明細（[`search.py`](search.py) `_search` Step 12 ProbCut）

1. **將堆疊設置提前至 `quiescence_search` 之前，並補齊 4 欄完整保存／還原（[#L1965-L2013](search.py#L1965-L2013)）**：
   * 在呼叫 `quiescence_search` 之前即保存並設定 `move_stack[ply] = pc_move`、`piece_stack[ply] = pc_moved_piece_type`、`move_is_capture_stack[ply] = True`、`move_count_stack[ply] = 0`（對齊 SF19 `search.cpp:1074-1085` `capture_stage(move)` 語意），確保 ProbCut 預檢 QS 期間逃將著法排序與重複/延續歷史查詢讀到正確的當前吃子上下文。
   * 以單一匯合出口改寫 ProbCut QS／`_search` 流程，在 `stop_flag[0]`、`pc_q_score < probcut_beta` 及 `_search` 返回／beta 截斷等**所有路徑**於 `unmake_move` 前無條件還原上述 4 欄堆疊值；修補先前遺漏 `move_is_capture_stack[ply]` 與 `move_count_stack[ply]` 殘留 `False` 時，導致子節點 fail-low（`#L3388`）與 refutation malus（`#L3208`）把 ProbCut 吃子寫進全部 quiet history 表的汙染問題。

### 2. 驗證與診斷結果

* **單元與契約測試**（清除 `*search*` 舊 `.nbi/.nbc` 後冷編譯並執行 `tests.test_wave1b_fixes tests.test_search_core_contracts tests.test_lazy_smp tests.test_wave1a_fixes tests.test_history`）：**86 / 86 項全過**（`14.100s`）。
  * 於 [`tests/test_wave1b_fixes.py`](../../tests/test_wave1b_fixes.py) 新增 `TestBug10ProbCutStackIsolation`（2 項）：契約檢查 4 欄堆疊的保存／設置皆位於 `quiescence_search(` 之前且無條件還原於 `_search(` 之後／`pc_score >= probcut_beta` 之前；實搜於 `4k3/3q1ppp/2n5/8/8/2N5/PPP1PPPP/3RK3 w - - 0 1`（depth 6、`ply=1`、預埋哨兵）實測觸發 `DIAG_PROBCUT > 0`，確認 `ply=1` 4 欄哨兵完整還原且 `Rd1xd7` 未寫入 `history_table`／`butterfly_history`。
* **Numba 快取與符號檢查**：`warm_import = 7.06s`、`warmup_search_jit = 0.29s`；`_search` / `quiescence_search` / `_lazy_smp_helper_loop_jit` 各維持 **`1`** 過載、`unresolved: []`。
* **基準差異與衛生**：`python tools/sync_classical_old.py --diff-code` 僅顯示 `search.py` 上述 Bug #10 ProbCut 單塊修改；`CRCRLF = 0`。
* **20 盤面 Depth-10 對照（`classical_old` Wave 1B-4 vs `classical` Wave 1B-6，64 MB TT）**：
  * **總節點數**：`1,080,177 → 1,085,209`（**`+0.47%`**，僅 `EPD_24001` 單盤變動 `+5.40%` 與 `eval 8 -> 19`）。
  * **著法／評分變化**：`0 / 20` 變著、`1 / 20` 變分；Weighted NPS `552,064 → 618,492`（零額外熱路徑開銷）。

### 3. Colab 固定節點（`400k nodes`）實戰結果與處置（❌ 已回退／REVERTED，方案 A）

* **Colab `400k nodes` 對戰結果（[`tournament_colab_runner_se_multicut copy.ipynb`](../../tournament_colab_runner_se_multicut%20copy.ipynb)，`THREADS = 1`, `workers = 7`, 64 MB TT，第 1,278 局 / 639 對換先）**：
  * **得分**：`New 630.5 - 647.5 Old`（**`218W 825D 235L`**，得分率 **`49.33%`**，淨負 **`-17` 局**）。
  * **Elo 與檢定**：Pentanomial **`-4.60 ± 11.30 Elo`**（95% CI `[-15.90, +6.70]`，`z = -0.849`，**`LOS = 19.8%`**），Pentanomial 分佈 `[15, 146, 337, 123, 18]`。
  * **前後半場與軌跡**：前半 319 對 `49.61%`、後半 320 對 `49.06%`（雙半皆負，自 400 局起長期停於 `-3.5` 至 `-5.6 Elo` 區間）；`SPRT[0, +10] = -3.25`（**`H0 Accepted`**）、`SPRT[-3, +3] = -0.94`、`[-5, 0] = -0.36`、`[-10, 0] = +0.13`。
* **處置決議（❌ 已回退／REVERTED，方案 A）**：曾於 598 局時暫定同步至 [`classical_old/`](../classical_old/)（`c011bf1`），但至 1,278 局仍呈雙半偏負且無轉正跡象。依用戶方案 A 決議，已將 `classical/search.py` 與 `classical_old/search.py` 一併回退至經 3,090 局驗證的 **Wave 1B-4 黃金基線（`f7d271a`）**，不再將未通過驗證的負偏移帶入基準。

---

## Wave 1B-7：修復 Bug #11 — Lazy SMP 根節點首著所有權與根層 Fail-Low `(score, move)` 一致性（2026-11-25）— ❌ 已回退（REVERTED）

> **對照基準**：Commit `c011bf1`（對戰期間為暫定 Wave 1B-6 基準；已於方案 A 一併回退至 Wave 1B-4）。

### 1. 修改明細（[`search.py`](search.py) 4 處協同修復）

1. **根節點無條件優先使用己方上一輪 PV 首著（`_search`）**：
   * 對齊 SF19 `search.cpp:820-823`：當 `ply == 0 and search_context.last_iteration_pv_len > 0 and search_context.last_iteration_pv[0] != NO_MOVE` 時，無條件將 `tt_move` 設為 `search_context.last_iteration_pv[0]`，並改在 `if tt_move != NO_MOVE:` 下計算 `tt_capture`。
2. **完成態根層 Fail-Low 的 `(score, move)` 配對一致性（`_search`）**：
   * 保留 `max_eval` 寫入 `store_tt` 作為節點上界，於 `ply == 0 and root_cand_valid` 且 `final_flag == TT_FLAG_ALPHA` 時回傳 `(np.int32(root_cand_score), np.uint16(root_cand_move))`。
3. **Aspiration Fail-High 同步提升 `last_iteration_pv`（`_lazy_smp_helper_loop_jit` / `iterative_deepening_search`）**：
   * 於 Aspiration Fail-High（`score >= beta`）時將候選 `cand_pv` 寫入 `search_context.last_iteration_pv`。
4. **中斷時異質 Fail-Low 候選防禦回滾（`_lazy_smp_helper_loop_jit` / `apply_root_iteration_guards`）**：
   * 加入 `aborted_foreign_fail_low` 回滾至上一輪已完成 `last_best_move`。

### 2. 驗證與診斷結果

* **單元與契約測試**（清除 `*search*` 舊 `.nbi/.nbc` 後冷編譯並執行 `tests.test_wave1b_fixes tests.test_search_core_contracts tests.test_lazy_smp tests.test_wave1a_fixes tests.test_history`）：**90 / 90 項全過**（`3.705s`）。
  * 於 [`tests/test_wave1b_fixes.py`](../../tests/test_wave1b_fixes.py) 曾新增 `TestBug11RootFirstMoveAndFailLowConsistency`（4 項）。
* **Numba 快取與符號檢查**：`warm_import = 6.15s`、`warmup_search_jit = 0.21s`；`_search` / `quiescence_search` / `_lazy_smp_helper_loop_jit` 各維持 **`1`** 過載、`unresolved: []`。
* **基準差異與衛生**：`python tools/sync_classical_old.py --diff-code` 僅顯示 `search.py` 上述 Bug #11 修改；`CRCRLF = 0`。
* **20 盤面 Depth-10 對照（`classical_old` Wave 1B-6 vs `classical` Wave 1B-7，64 MB TT）**：
  * **總節點數**：`1,085,209 → 1,103,553`（**`+1.69%`**）；`4 / 20` 變著、`10 / 20` 變分；Weighted NPS `602,770 → 600,135`。
* **20 盤面 Depth-15 對照（新基準深度，`classical_old` Wave 1B-6 vs `classical` Wave 1B-7，64 MB TT）**：
  * **總節點數**：`10,543,761 → 11,034,468`（**`+4.65%`**）；總搜尋耗時 `18.51s → 19.29s`。
  * **著法／評分變化**：`4 / 20` 盤面變著（`EPD_2001`, `EPD_16001`, `EPD_18001`, `EPD_20001`）、`11 / 20` 盤面變分；`Startpos`（`344,387`）、`Tactical_MG`（`848`）及多處開中局保持完全一致，`Kiwipete` 節點數 `-22.66%`（`867,338 → 670,764`）、`EPD_28001` `-30.57%`、`EPD_14001` `-26.93%`。
  * **Weighted NPS**：`569,529 → 572,178`（無熱路徑負載退化）。
  * （註：依用戶指示，後續所有新舊基準對照皆統一採 **Depth 15**。）

### 3. Colab 2T 限時（`500 ms/move`）實戰結果與根因診斷（❌ 已回退／REVERTED，方案 A）

* **Colab `500 ms/move`（`THREADS = 2`, `workers = 4`, 64 MB TT）實戰驗證（[`tournament_colab_runner_se_multicut.ipynb`](../../tournament_colab_runner_se_multicut.ipynb)，於 526 局 / 263 對換先觸線停機）**：
  * **得分**：`New 247.5 - 278.5 Old`（**`87W 321D 118L`**，勝率 **`47.05%`**，淨負 **`-31` 局**）。
  * **Elo 與顯著性**：Pentanomial **`-20.50 ± 18.52 Elo`**（95% CI **`[-38.86, -2.25]`**，`z = -2.203`，**`LOS = 1.4%`** — **95% 統計顯著退步**）；Pentanomial `[16, 63, 125, 54, 5]`（`WW:5 vs LL:16`）。
  * **前後半場與 SPRT**：前 131 對 `49.81%` → 後 132 對 **`44.32%`**；`SPRT[0, +10] = -2.96`（**`H0 Accepted`**）、`[-10, 0] = -1.80`、`[-3, +3] = -1.43`。
  * **遙測**：均深 `14.88 vs 14.88`、`mean_nps = 543,880 vs 541,743`（`+0.4%`），但 `51–80` 步長局勝率驟降至 **`43.6%`**（`35W 100D 60L`）。
* **技術根因**：
  1. 在 `ply == 0` 強行以己方舊深度 `last_iteration_pv[0]` 蓋掉共享 TT `tt_move_raw`，使 Thread 0 無法優先使用 Helper 執行緒先算出寫入 TT 的更深層最佳著，切斷了 2T Lazy SMP 共享 TT 紅利。
  2. 完成態根層 Fail-Low 直接將 Move 1 較低分數（`root_cand_score`）回傳給外層 Aspiration Window（而非 `max_eval`），導致 Move 1 大跌時過早大幅放寬重搜視窗（與 Depth-15 基準總節點 `+4.65%` 一致；SF19 僅將 `rootMoves[0]` 與回傳給 Aspiration 的 `bestValue` 解耦而非以 Move 1 低分擴窗）。
* **處置結果（❌ 已回退／REVERTED，方案 A）**：依用戶決議，已將 [`search.py`](search.py)、[`classical_old/search.py`](../classical_old/search.py) 與 [`tests/test_wave1b_fixes.py`](../../tests/test_wave1b_fixes.py) 全面回退至 **Wave 1B-4 黃金基線（`f7d271a`）** 並保留本戰報與診斷以免重蹈覆轍，同時進入 **Wave 1B-8（Bug #12）**。

---

## Wave 1B-8：修復 Bug #12 — QSearch 重複局面偵測與 `move_stack`/`piece_stack` 追蹤（2026-11-26）— ✅ 已通過 SPRT H1 驗收並同步基準

> **對照基準**：Commit `f7d271a` / `c0220e4`（[`classical_old/`](../classical_old/) 已回退並維持於經 3,090 局驗證之 **Wave 1B-4**，本波單軸驗證 Bug #12）。

### 1. 修改明細（[`search.py`](search.py) `quiescence_search` 兩處）

1. **TT 探測前更新 `ply_path_stack[ply]` 並檢查 `_is_repetition_jit`（[`search.py`](search.py#L532-L542)）**：
   * 在 `quiescence_search` 入口檢查 50 步規則與探測 `probe_tt_snapshot` 之前，寫入 `search_context.ply_path_stack[ply] = zobrist_key`；當 `ply > 0 and halfmove_clock_qs >= 2` 時呼叫 `_is_repetition_jit(zobrist_key, np.int32(halfmove_clock_qs), np.int32(ply), search_context)`，命中樹內二次或根前三次重複循環立即返回和棋 `0`。
   * 杜絕被將軍強制進入 QS 後反覆逃將循環撐滿 `q_ply` 上限並以靜態評估折返，以及防止無路徑感知的 TT 條目掩蓋路徑重複和棋（維持 E82 禁令：QS 保持不啟用 Correction History）。
2. **遞迴 `quiescence_search` 前後保存／設定／還原 `move_stack[ply]` 與 `piece_stack[ply]`（[`search.py`](search.py#L994-L1011)）**：
   * 於呼叫子節點 `quiescence_search` 前保存 `saved_qs_stack_move` / `saved_qs_stack_piece` 並寫入當前 `move` 與依 `qs_side` 校正後的 `qs_moved_piece_type`，使子節點 `_is_repetition_jit` 的空步邊界檢查（`NO_MOVE`）與 `q_ply >= 1` 逃將安靜著法排序（Continuation History）取得正確上下文，返回後即刻於 `stop_flag` 檢查與 `unmake_move` 前完整還原。

### 2. 驗證與診斷結果

* **單元與契約測試**（清除雙方 `*search*` 舊 `.nbi/.nbc` 後冷編譯並執行 `tests.test_wave1b_fixes tests.test_search_core_contracts tests.test_lazy_smp tests.test_wave1a_fixes tests.test_history`）：**87 / 87 項全過**（`12.775s`）。
  * 於 [`tests/test_wave1b_fixes.py`](../../tests/test_wave1b_fixes.py) 新增 `TestBug12QSearchRepetitionAndStack`（3 項）：契約檢查 `ply_path_stack[ply]` / `_is_repetition_jit` 位於 `probe_tt_snapshot` 之前且兩欄堆疊保存／還原嚴格包夾遞迴呼叫；實搜驗證在 `ply=3` 即使植入 `TT_FLAG_EXACT (-600)` 誘餌仍先測得重複返回 `0`，而 `ply=0` 維持虧損（`< -200`）；並以被將軍局面 `4k3/8/8/8/8/3p4/4r3/4K3 w - - 4 20` 預埋 `move_stack[2] = NO_MOVE` 哨兵實測子層重複救和（`0`）與雙欄哨兵完整還原。
* **Numba 快取與符號檢查**：`warm_import = 6.76s`、`warmup_search_jit = 0.32s`；`_search` / `quiescence_search` / `_lazy_smp_helper_loop_jit` 各維持 **`1`** 過載、`unresolved: []`。
* **基準差異與衛生**：`python tools/sync_classical_old.py --diff-code` 僅顯示 `search.py` 上述 Bug #12 兩處修復；`CRCRLF = 0`。
* **20 盤面 Depth-15 對照（`classical_old` Wave 1B-4 vs `classical` Wave 1B-8，64 MB TT）**：
  * **總節點數**：`10,380,617 → 9,215,297`（**`-11.23%`**）；總搜尋耗時 `18.05s → 16.60s`。
  * **著法／評分變化**：`5 / 20` 盤面變著、`11 / 20` 盤面變分；顯著收斂盤面包括 `Kiwipete` **`-43.69%`**（`684,822 → 385,595`）、`EPD_24001` **`-47.69%`**、`EPD_18001` **`-46.50%`**、`EPD_8001` `-21.36%`、`EPD_16001` `-15.09%`、`EPD_28001` `-12.58%`。
  * **Weighted NPS**：`575,032 → 555,022`（`-3.48%`）。

### 3. Colab 固定節點（`400k nodes`）實戰 SPRT 驗收紀錄（✅ `H1 Accepted` 並同步基準）

* **實驗配置（[`tournament_colab_runner_se_multicut copy.ipynb`](../../tournament_colab_runner_se_multicut%20copy.ipynb)，Commit `e4a4ee8` vs `c0220e4`）**：`--nodes 400000`、`--concurrency 7`、`--tt-mb 64`、`--sprt-elo0 -3 --sprt-elo1 3`、`THREADS = 1`，嚴格成對換先開局（`data/openings.epd`），於 **`2026-11-25`–`11-26`** 跑至第 **3,198 局 / 1,599 對**觸及 `H1` 上界終止。
* **總戰績與成對結構**：
  * **得分**：**`New 1624.5 - 1573.5 Old`**（**`564W 2121D 513L`**，得分率 **`50.80%`**，淨勝 **`+51` 局**，和局率 `66.32%`）。
  * **Pentanomial `[0, 0.5, 1, 1.5, 2]`**：**`[26, 331, 847, 356, 39]`**（九宮格 W 後 B：`DD:717 | DL:205 | WD:204 | DW:152 | LD:126 | WL:95 | WW:39 | LW:35 | LL:26`；`WW - LL = +13` 對、`WD + DW - (LD + DL) = +25` 對）。
* **相對 Elo 與多區間 SPRT**：
  * **Elo / nElo / LOS**：Pentanomial **`+5.54 ± 6.55 Elo`**（95% CI `[-1.01, +12.09]`）、`nElo = +10.19 ± 12.04`、Trinomial `+5.54 ± 6.99`（變異數比 `0.878`），`z = +1.658`，**`LOS = 95.1%`**。
  * **`SPRT[-3, +3]`**：**`LLR = +2.98`**（**`H1 Accepted`**，於 1,597 對 / 3,194 局首觸 H1 上界）
  * **`SPRT[-5, 0]`**：**`LLR = +3.60`**（**`H1 Accepted`**，於 1,507 對 / 3,014 局首觸 H1） | **`SPRT[-10, 0]`**：**`LLR = +9.44`**（**`H1 Accepted`**）
  * `SPRT[-2, +2] = +1.99` | `SPRT[0, +5] = +1.36` | `SPRT[0, +10] = +0.49`
* **前後半場、執色與步長穩定性**：
  * 前半 799 對 `50.25%` → 後半 800 對 **`51.34%`**（雙半正且後程持續拉開）；持白 `54.72%`（`338W 1074D 187L`）、持黑 `46.87%`（`226W 1047D 326L`）；長局 `51–80` 步 **`51.5%`**（`287W 627D 252L`，淨勝 `+35` 局）。
* **搜尋遙測（`New` 159,935 步 vs `Old` 159,989 步）**：
  * 平均深度 `17.01` vs `17.02`（`p = 0.4047`）、平均節點 `243,324` vs `243,333`（`-0.0%`, `p = 0.9507`）、每步耗時 `907.7 ms` vs `894.7 ms`、平均 NPS `308,323` vs `312,216`（`-1.2%`）；同深度（`d=12..24`）節點比 `0.991–1.004`。
* **結論**：正式通過 `SPRT[-3, +3]`、`SPRT[-5, 0]` 與 `SPRT[-10, 0]` 驗收，已執行 `python tools/sync_classical_old.py --sync` 將 [`classical_old/`](../classical_old/) 同步至 **Wave 1B-8** 作為後續對照基線。

---

## Wave 1B-9：修復 Bug #13 + #22 — 條件式過路兵雜湊（Polyglot/SF 對齊）與 `make_null_move` 保留半步鐘（2026-11-26）

> **對照基準**：Commit `38d865a`（[`classical_old/`](../classical_old/) 已同步並維持於經 3,198 局驗證之 **Wave 1B-8**，本波驗證 Bug #13 + #22）。

### 1. 修改明細（[`board_operations.py`](board_operations.py)、[`zobrist.py`](zobrist.py)、[`fen_parser.py`](fen_parser.py)）

1. **條件式過路兵方格與雜湊鍵（Bug #13，Polyglot / Stockfish 對齊）**：
   * [`board_operations.py`](board_operations.py)：新增 `_ADJACENT_SQ_MASK`（`64 × uint64`，`512 B << 1 MB` 快取限制）；在 [`make_move`](board_operations.py#L249-L260) 中僅當雙步推進兵鄰近格確實存在敵方兵時才設定 `new_ep_square` 並 XOR `EN_PASSANT_FILE_KEYS`，否則保持 `64`（解決 `1. e4` / `1. e4 e5` / `1. e4 c5` 漏查 `polyglot.bin` 與雙步起手回撤重複雜湊不一致問題）。
   * [`zobrist.py`](zobrist.py#L115-L132)：`compute_initial_hash` 僅於過路兵橫排有效且鄰近格存在可吃過路兵之己方兵時才 XOR `EN_PASSANT_FILE_KEYS`。
   * [`fen_parser.py`](fen_parser.py#L92-L124)：`parse_fen` 同步要求鄰近格確實存在可吃過路兵之兵才保留 `en_passant_square`，否則歸為 `64`。
2. **`make_null_move` 保留半步鐘（Bug #22，SF19 `Position::do_null_move` 對齊）**：
   * [`board_operations.py`](board_operations.py#L401-L420)：移除 `make_null_move` 內的 `game_state[3] += 1`，防止空著推高 `halfmove_clock` 觸發 `>= 100` 假和棋與 `get_tt_key` 分桶錯位。

### 2. 驗證與診斷結果

* **單元與回歸測試**：
  * `unittest`（`tests.test_wave1b_fixes tests.test_wave1a_fixes tests.test_search_core_contracts tests.test_lazy_smp tests.test_history tests.test_sync_classical_old`）：**93 / 93 項全過**（`108.916s`，含冷編譯）。
    * 於 [`tests/test_wave1a_fixes.py`](../../tests/test_wave1a_fixes.py) 更新 `test_valid_en_passant_kept` 對齊 Bug #13；於 [`tests/test_wave1b_fixes.py`](../../tests/test_wave1b_fixes.py) 新增 `TestBug13And22ConditionalEPAndNullMoveHalfmove`（5 項），驗證 `1. e4`/`1. e4 e5`/`1. e4 c5`/`1. d4 d5` 直接命中 `polyglot.bin`、邊界直行無環繞誤判、`1. e4 e5 2. Nf3 Nf6 3. Ng1 Ng8` 雜湊與 `1. e4 e5` 完全相等、及 `make_null_move` 維持 `halfmove_clock=99` 不變。
  * `pytest tests/test_zobrist.py -v`：**10 / 10 passed**（`3.20s`）。
  * Perft + 逐節點 `compute_initial_hash` 一致性檢查：`Startpos d=3: 8,902`、`Kiwipete d=3: 97,862`、`Pos3_EP d=4: 43,238` 全數通過。
* **Numba 快取與符號檢查**：`warm_import = 6.50s`、`warmup_search_jit = 1.30s`；`_search` / `quiescence_search` / `_lazy_smp_helper_loop_jit` / `make_move` / `make_null_move` / `compute_initial_hash` 各維持 **`1`** 過載、`_ADJACENT_SQ_MASK` 為 `512 B` C-contiguous、`unresolved: []`。
* **基準差異與衛生**：`python tools/sync_classical_old.py --diff-code` 僅顯示 `board_operations.py`、`zobrist.py`、`fen_parser.py` 上述 Bug #13 + #22 修改；`CRCRLF = 0`。
* **20 盤面 Depth-15 對照與交替診斷（`classical_old` Wave 1B-8 vs `classical` Wave 1B-9，64 MB TT）**：
  * **20 盤面 Depth-15**：總節點數 `9,215,297 → 10,383,390`（**`+12.68%`**）、`6 / 20` 變著、`16 / 20` 變分；總耗時 `15.01s → 18.58s`、Weighted NPS `613,960 → 558,929`（受雙步推兵轉置鍵統一與 `make_null_move` TT 分桶修復重塑搜尋樹影響）。
  * **2 輪交替 Depth-14 覆驗**（`Startpos` / `Kiwipete` / `Rook_EG`，消除單輪時脈抖動）：TT 命中率由 **`5.47%`（`38,373 / 701,718`）提升至 `6.21%`（`51,957 / 836,945`，相對 `+13.5%`）**；兩輪交替均速 `551,506 → 537,915 NPS`（`-2.46%`，屬正常誤差範圍）。

### 3. Colab 固定節點（`400k nodes`）實戰紀錄與接納同步（✅ 已正式接納並同步基準）

* **期中紀錄（572 局 / 286 對，Commit `129e245` vs `38d865a`）**：`--nodes 400000`、`--concurrency 8`、`--tt-mb 64`、`THREADS = 1`，嚴格成對換先開局（`data/openings.epd`），打出 `New 285.5 - 286.5 Old`（`106W 359D 107L`，`49.91%`，`-0.61 ± 15.79 Elo`，`LOS = 47.0%`，`SPRT[-10, 0] +0.51`、`[-5, 0] +0.06`）。
* **完整跑完終局（[`tournament_colab_runner_se_multicut.ipynb`](../../tournament_colab_runner_se_multicut.ipynb)，`1,406` 局 / `703` 對換先，和棋率 `63.51%`）**：
  * **總戰績**：**`249W 893D 264L`（`49.47%`）**；持白 `52.35%`（`147W-442D-114L`）／持黑 `46.59%`（`102W-451D-150L`）；前後半場穩定（`0.496` → `0.494`）。
  * **Pentanomial `[LL, LD/DL, DD/WL, WD/DW, WW]`**：**`[20, 168, 340, 157, 18]`**（`Elo = -3.71 ± 10.58`，95% CI **`[-14.29, +6.87]`**，`nElo = -6.37 ± 18.16`）。
  * **多區間 SPRT**：`[0, +10] LLR = -2.99`（H0）、`[0, +5] -1.07`、`[-3, +3] -0.76`、`[-5, 0] -0.21`、`[-1.75, +0.25] -0.20`。
  * **搜尋遙測**：平均深度 `16.98` vs `16.99`（`p = 0.63`）、同深度節點比 `0.995 – 1.006`、NPS `268,211` vs `270,216`（`-0.7%`, `p = 0.0020`）。
* **處置決議**：依選項 A 維持接納（修正 Polyglot 開局庫相容性與 SF19 `Position::do_null_move` 半步鐘語意，深度與樹結構完全持平、CI 含 0 且無顯著退步），[`classical_old/`](../classical_old/) 維持同步於 **Wave 1B-9（`5fa3945`）**。

---

## Wave 1C：P2 安全、契約與 SMP 衛生清理包（2026-11-26）— ✅ 30 盤面 Depth 15 零變動驗證完成

> **對照基準**：Commit `5fa3945`（[`classical_old/`](../classical_old/) 已同步至 **Wave 1B-9**；本波不異動 `classical_old/`，嚴格驗證單核搜尋樹零變動）。

### 1. 修改明細（Bug `#20, #21, #24, #26, #27, #28, #31`）

1. **Bug #20（[`move_generator.py`](move_generator.py) `get_blockers_for_king`）**：對齊 SF19 `Position::update_slider_blockers`，排除敵方 snipers 後計算阻擋子並回填 `pinners_bb`。
2. **Bug #21（`move_generator.py` `is_move_pseudo_legal`）**：拒絕非升變步夾帶非零 `promotion_piece`；EP 嚴格驗證 `ep_sq < 64`、目標格為空且存在敵方目標兵。
3. **Bug #24（[`search.py`](search.py) `select_best_thread`）**：修復 `(-MATE_IN_MAX_PLY, -VALUE_KNOWN_WIN]` 投票死區，允許非將死落敗特化殘局正常參與投票。
4. **Bug #26（`search.py` Step 14b）**：將 `DIAG_HP_MARGIN_SUM` 與距離分桶限制於 `hp_margin > 0`，消除 `uint64` 下溢。
5. **Bug #27（`search.py`）**：移除未用匯入 `TUNE_LMR_TTMOVE_RED`（維持 Slot 19 ABI 與 `FROZEN_RUNTIME_PARAMS` 凍結）。
6. **Bug #28（`search.py` + [`engine_types.py`](engine_types.py)）**：將 `_SMP_HELPER_CONTEXT_CACHE` 改為容量上限 `4` 之 `OrderedDict` LRU 並掛接 `reset_search_context` 同步清空（新增 `clear_smp_helper_cache()`）；多執行緒 `nodes_limit > 0` 時以共享監視執行緒與 Helper `nodes_searched_array[1]` 上限同步中止，杜絕 2T+ 固定節點失控。
7. **Bug #31（多檔邊界守衛）**：`unmake_info_signature` / `make_move` 半步鐘欄位升級為 `uint16`；[`evaluation.py`](evaluation.py) 非特化 HCE（含 lazy / early exit / 完整返回）統一夾限於 `±(VALUE_KNOWN_WIN - 1)` 並同步重新生成 [`tuner/tunable_eval.py`](../../tuner/tunable_eval.py)；`compute_full_corrected_static_eval` 遇 `PINNED_UNCOMPUTED_SENTINEL` 自動回填 `get_pinned_pieces`；QSearch 平滑補上 `abs(beta) < MATE_IN_MAX_PLY`；`enable_see_pruning` 收斂至實際 3 處 SEE 剪枝點而不誤鎖 LMP/FP；`format_score_for_uci` 改採 `>=`；[`debug_utils.py`](debug_utils.py) 消除 `uint64` 一元負號警告。

### 2. 驗證與 30 盤面 Depth-15 零變動閘門

* **單元與契約測試**（`test_wave1b_fixes`, `test_wave1a_fixes`, `test_tunable_eval_parity`, `test_search_core_contracts`, `test_lazy_smp`, `test_history`, `test_endgame_conformance`, `test_see` 全清重編 `148 / 148` ＋新增 [`tests/test_wave1c_fixes.py`](../../tests/test_wave1c_fixes.py) `14 / 14`）：**162 / 162 項全過**。
* **Numba 快取與符號檢查**：`warm_import = 7.95s`、`warmup_search_jit = 1.61s`；`_search` / `quiescence_search` / `_lazy_smp_helper_loop_jit` 各維持 **`1`** 過載、`unresolved: []`。
* **30 盤面 Depth-15 單核零樹變動對照**（`classical_old` Wave 1B-9 vs `classical` Wave 1C，20 標準 FENs ＋ 8 抽樣 `openings.epd` ＋ 2 複雜中殘局 FENs，64 MB TT）：
  * **變動數**：**`mismatches = 0 / 30`**（總節點數 `16,023,923 → 16,023,923`、`nodes_searched`、`quiescence_nodes`、`best_eval`、`best_move` 逐盤面 100% 恆等）。
  * **搜尋耗時與吞吐**：`29.75s → 27.80s`，Weighted NPS `538,553 → 576,379`。
* **結論**：已達成零搜尋樹變動與全測試通過雙重閘門，[`classical_old/`](../classical_old/) 續留於 Wave 1B-9 不動，直接進入 **Wave 3-1（`S-1`）**。

---

## Wave 3-1（`S-1`）：雙側 Non-Pawn Correction History（2026-11-26）

> **對照基準**：Commit `5fa3945`（[`classical_old/`](../classical_old/) 維持於 Wave 1B-9；前置為已完成零變動驗證之 Commit `6b78708` Wave 1C）。

### 1. 修改明細（[`search.py`](search.py) 兩處）

1. **`apply_correction_history_score`（[#L260-L283](search.py#L260-L283)）**：
   * 統一以**白方絕對視角**儲存並同時讀取 `non_pawn_correction_history_white[np_white_key & mask]` 與 `non_pawn_correction_history_black[np_black_key & mask]`，合計 `np_sum = global_np_w + global_np_b`（白方加權、`BLACK` 負號對稱），對齊 SF19 `search.cpp:91-100` `12906 * (wnpcv + bnpcv)`，不改動 `SearchContext` StructRef 結構。
2. **`_search` Correction History 更新路徑（[#L3536-L3550](search.py#L3536-L3550)）**：
   * 移除原本只更新行棋方單側非兵表的 `if side == WHITE:` 分支，對任何行棋方同時以 `white_bonus` 經 `trunc_div` 重力更新白側與黑側 Non-Pawn 校正表。

### 2. 驗證與診斷結果

* **單元與回歸測試**（`tests.test_wave3_improvements` `3 / 3` ＋ `tests.test_wave1c_fixes`, `tests.test_wave1b_fixes`, `tests.test_wave1a_fixes`, `tests.test_search_core_contracts`, `tests.test_lazy_smp`, `tests.test_history` `106 / 106`）：**109 / 109 項全過**（於 [`tests/test_wave3_improvements.py`](../../tests/test_wave3_improvements.py) 驗證白黑對稱查表與實搜雙表正負填充）。
* **Numba 快取與符號檢查**：`warm_import = 5.67s`、`warmup_search_jit = 0.19s`；`_search` / `quiescence_search` / `_lazy_smp_helper_loop_jit` 各維持 **`1`** 過載、`unresolved: []`。
* **20 盤面 Depth-15 對照（`classical_old` Wave 1B-9 vs `classical` Wave 3-1 `S-1`，64 MB TT）**：
  * **總節點數**：`10,383,390 → 9,605,255`（**`-7.49%`**）；總搜尋耗時 `17.70s → 16.36s`；Weighted NPS `586,627 → 587,144`。
  * **著法／評分變化**：`7 / 20` 盤面變著、`18 / 20` 盤面變分；多處開中局顯著收斂（`EPD_1 -65.45%`、`EPD_2001 -47.88%`、`EPD_10001 -45.02%`、`EPD_4001 -41.36%`、`EPD_28001 -31.03%`、`Rook_EG -11.53%`、`Kiwipete -8.00%`）。
  * **Kiwipete Depth-15 校正表符號平衡**：`non_pawn_correction_history_black` 由舊版反相正偏 `(79, 26, -447..513, mean=+93.90)` 修正為與其他表同向的白方絕對分佈 `(70, 92, -521..624, mean=-22.40)`（對比 `np_white` `mean=-23.43`、`pawn` `mean=-32.27`、`minor` `mean=-27.81`）。

### 3. Colab 固定節點（`400k nodes`）實戰檢定與回退分析（❌ 已回退 REVERTED，保留 Wave 1C）

* **實驗配置（[`tournament_colab_runner_se_multicut copy 2.ipynb`](../../tournament_colab_runner_se_multicut%20copy%202.ipynb)，Commit `5f7b847` vs `5fa3945` Baseline）**：`--nodes 400000`、`--concurrency 8`、`--tt-mb 64`、`THREADS = 1`，嚴格成對換先開局（746 組獨立 FEN），測至 **1,492 局 / 746 對**觸發 `SPRT[0, +10]` 早停。
* **總戰績與統計檢定**：
  * **得分**：**`New 740.5 - 751.5 Old`**（**`236W 1009D 247L`**，得分率 **`49.63%`**，和棋率 `67.63%`）；持白 `52.68%`（`137W-512D-97L`）／持黑 `46.58%`（`99W-497D-150L`）；前半 `0.494` / 後半 `0.499`。
  * **Pentanomial `[0, 0.5, 1, 1.5, 2]`**：**`[19, 167, 384, 158, 18]`**（`Elo = -2.56 ± 9.93`，95% CI **`[-12.49, +7.36]`**，`nElo = -4.55 ± 17.63`）。
  * **多區間 SPRT**：`[0, +10] LLR = -2.95`（**H0 ❌**，Penta 精確 `-2.93`）、`[0, +5] -0.99`、`[-3, +3] -0.60`、`[-5, 0] -0.01`、`[-1.75, +0.25] -0.14`。
* **搜尋遙測與負效應根因**：
  * `parse_search_stats.py`（`New` 75,128 步 vs `Old` 75,153 步）：平均深度 **`16.98` vs `17.03`（`-0.05 ply`, Welch `t = -2.793, p = 5.22e-3` 顯著變淺）**、同深度節點比 **`1.001 – 1.006`**（單盤面冷測 `-7.5% ~ -9.3%` 省點在實戰整盤對局中完全消失）、NPS `280,259` vs `280,075`（`+0.1%`, `p = 0.78`）。
  * **根因定位**：(1) 未隨雙表相加（`global_np_w + global_np_b`）重平衡 `CORRECTION_HISTORY_NON_PAWN_WEIGHT = 12749`，使 Non-Pawn 上限倍增至 `±199.2 cp`（約 ±2 兵），超越 Pawn+Minor 合計權重並在整盤對局累積後造成過度校正；(2) 未如 SF19 `search.cpp:91-92` 依行棋方 `[us]` 分離儲存白/黑先手偏差。
* **處置決議**：依選項 A **只回退 [`search.py`](search.py) 中 `S-1` 兩處雙側讀寫還原至行棋方單側表**，保留已驗證 `0/30` 零樹變動的 **Wave 1C（`6b78708`）** 與 [`classical_old/`](../classical_old/) 的 **Wave 1B-9（`5fa3945`）** 基線。

---

## Wave 3-2（`S-10`）：SF19 effort 加權 `averageScore` 期望窗口（2026-11-27）

> **對照基準**：Commit `5fa3945`（[`classical_old/`](../classical_old/) 維持於 Wave 1B-9；建立於已驗證零樹變動的 **Wave 1C** 之上，並已先回退 Wave 3-1 `S-1`）。

### 1. 修改明細（[`constants.py`](constants.py) ＋ [`search.py`](search.py)）

1. **多核心正交參數掃描發現（120 / 200 盤面 Depth 14–15）**：
   * 單純放大或套用 SF19 二次方 `meanSquaredScore / 5000..25000` 會在高分戰術局面過度放寬窗口（戰術題節點反而暴增 `+14% ~ +25%`）；不平滑而直接縮窄 `base=14` 也會在開中局引發重搜膨脹 `+3.33%`。
   * 當把**期望窗口中心**改為 **SF19 effort-weighted `averageScore` EMA** 後，能安全搭配**緊縮線性起始窗口**（`BASE=14`, `MIN=10`, `SCALE_DIV=120`）與 SF19 擴張步幅 `GROW_NUM=47`（`delta += max(1, 47 * delta // 128)`）。
2. **[`constants.py`](constants.py#L787-L796) 與 [`tuner/constants_snapshot.py`](../../tuner/constants_snapshot.py)**：
   * `ASPIRATION_WINDOW_MIN = 10`（原 `15`）、`ASPIRATION_WINDOW_BASE = 14`（原 `20`）、`ASPIRATION_WINDOW_SCALE_DIV = 120`（維持線性）、`ASPIRATION_WINDOW_GROW_NUM = 47`（原硬編碼 `44`）。
   * EMA 常數：`ASPIRATION_EMA_SCALE = 32`、`ASPIRATION_EMA_CHI_NUM = 3`、`ASPIRATION_EMA_CHI_DEN = 2`、`ASPIRATION_EMA_MIN_WEIGHT = 12`、`ASPIRATION_EMA_MAX_WEIGHT = 24`。
3. **[`search.py`](search.py)**：
   * 主搜尋 `iterative_deepening_search` 透過 `_update_aspiration_average_score()`、`@njit` Helper 迴圈 `_lazy_smp_helper_loop_jit` 透過純 `int64` 整數就地更新 `average_score` 與累積 `avg_effort`（對稱零截斷整數除法、跨入/離開 `VALUE_KNOWN_WIN` 或將殺區間時直接重設不混合），各迭代以 `center_score = average_score` 取代原本震盪較大的 `last_score`。

### 2. 驗證與基準測試結果

* **單元與回歸測試**（`tests.test_wave3_improvements` 3/3 ＋ `test_wave1c_fixes`、`test_wave1b_fixes`、`test_wave1a_fixes`、`test_search_core_contracts`、`test_lazy_smp`、`test_history`、`test_sync_constants_snapshot`、`test_search_param_registry`）：**126 / 126 項全過（`Ran 126 tests in 6.171s, OK`）**（於 [`tests/test_wave3_improvements.py`](../../tests/test_wave3_improvements.py) 驗證 `S-1` 回退合約、EMA 邊界/負數對稱截斷/決戰重設與 1T/2T 實搜；並同步更新 [`tests/test_search_core_contracts.py`](../../tests/test_search_core_contracts.py) `ASPIRATION_WINDOW_BASE = 14` 及 [`tests/test_lazy_smp.py`](../../tests/test_lazy_smp.py) `alt_move = a2a3` 避免與 `Startpos` 主線著法衝突）。
* **Numba 快取與符號檢查**：`warm_import = 5.41s`、`warmup_search_jit = 0.21s`；`_search` / `quiescence_search` / `_lazy_smp_helper_loop_jit` 各維持 **`1`** 過載、`unresolved: []`。
* **20 標準盤面 Depth-15 對照（`classical_old` Wave 1B-9 vs `classical` Wave 3-2 `S-10`）**：
  * **總節點數**：`10,383,390 → 8,464,667`（**`-18.48%`**）；`4 / 20` 變著、`19 / 20` 變分；總耗時 `17.38s → 14.84s`（Weighted NPS `597,553 → 570,295`）。
  * 代表降幅：`EPD_2001 -52.96%`、`EPD_10001 -52.54%`、`EPD_4001 -46.88%`、`EPD_12001 -45.69%`、`Rook_EG -44.57%`、`EPD_28001 -36.86%`、`EPD_26001 -36.14%`、`EPD_16001 -26.34%`、`EPD_8001 -24.41%`、`Startpos -17.95%`、`Kiwipete -6.90%`。
* **120 盤面多核心實搜 Depth-15 實戰基準（12 Workers，60 `hist_diag_openings_500.epd` ＋ 60 `hist_diag_puzzles_500.epd`，呼叫正式 `iterative_deepening_search`）**：
  * **總節點數**：`39,854,125 → 38,181,475`（**`-4.20%`**），**幾何均值節點比 `0.8962`（單盤幾何平均省 `-10.38%`）**，`68 勝 / 51 負 / 1 平`，`15 / 120` 變著、`104 / 120` 變分（耗時 `10.25s → 10.05s`）。
  * **分桶**：開局 `31,094,930 → 31,139,247`（`+0.14%`, 幾何均值 **`0.9955`**）、戰術 `8,759,195 → 7,042,228`（**`-19.60%`**, 幾何均值 **`0.8067`**）。

### 3. Colab 固定節點（`300k nodes`）實戰檢定（✅ `SPRT[0, +10] H1 Accepted` & 已同步基準）

* **實驗配置（[`tournament_colab_runner_se_multicut copy 2.ipynb`](../../tournament_colab_runner_se_multicut%20copy%202.ipynb)，Commit `b667603` vs `5fa3945` Baseline）**：`--nodes 300000`、`--concurrency 8`、`--tt-mb 64`、`THREADS = 1`，嚴格成對換先開局（792 組獨立 FEN），跑至 **1,584 局 / 792 對**觸發 **`SPRT[0, +10]` H1 驗收早停**。
* **總戰績與統計檢定**：
  * **得分**：**`New 822.0 - 762.0 Old`**（**`337W 970D 277L`**，得分率 **`51.89%`**，和棋率 `61.24%`，淨勝 `+60` 局）；持白 `54.86%`（`192W-485D-115L`）／持黑 `48.93%`（`145W-485D-162L`）；前半 `50.7%` / 後半 `53.1%`。
  * **Pentanomial `[0, 0.5, 1, 1.5, 2]`**：**`[21, 165, 371, 203, 32]`**（`Elo = +13.17 ± 10.33`，95% CI **`[+2.85, +23.51]`**，`nElo = +21.83 ± 17.11`；Trinomial `+13.17 ± 10.65`）。
  * **多區間 SPRT**：`[0, +10] LLR = +2.95`（**H1 ✅**，Penta 精確 `+2.93`，首次觸線 `@ 791 對 / 1,582 局`）、`[-3, +3] +2.85`、`[-5, 0] +2.83`、`[-3, +1] +2.05`、`[0, +5] +1.93`、`[-2, +2] +1.90`。
* **搜尋遙測**：`New` 78,749 步 vs `Old` 78,690 步 — 平均深度 **`16.32` vs `16.21`（`+0.11 ply`, Welch `t = +6.329, p = 2.48e-10` 顯著加深，`d>=14: 89.2% vs 86.2%`）**、NPS `267,868` vs `264,674`（`+1.2%`, `p = 4.95e-8`）。
* **處置決議**：正式通過 **`SPRT[0, +10] H1 Accepted`**，[`classical_old/`](../classical_old/) 已同步至 **Wave 1C + Wave 3-2（`S-10`）**（Commit `c052c97`）作為 Wave 3-3 對照基準。

---

## Wave 3-3a（`S-4` 消融評估）：`evalDiff` 靜態評估差值安靜歷史（2026-11-28）— ⏸️ 暫緩

* **單次編譯 120 盤面多核消融（Depth 14/15 ＋ 24 開局×8 步 Depth 12 暖上下文）**：
  * 若採用正偏移對齊 TEMPO（`off = +10 ~ +38`）：Depth 14 總節點 `+9.79% ~ +68.94%`、Depth 15 `+2.86% ~ +59.25%`（`off=10, m=28, p=12` 為 `+6.11% / gm=0.9970`），暖上下文 24 局全部膨脹 **`+14.41% ~ +21.96%`**（`gm = 1.1728 ~ 1.2312`），將 `history_table` 均值由 `-548.8` 上推至 `-210.4 ~ -357.6`，過度削弱 LMR／History Pruning。
  * 若強壓偏移至負區（`off = 0..-30`）：暖上下文雖降 `-3.16% ~ -21.78%`，但實為將 `history_table` 均值壓低至 `-842.2 ~ -2231.8` 導致 `PRUNING_HISTORY_THRESHOLD = -7000` 過量剪枝。
  * 若只單獨更新 `butterfly_history`（`+1.49% ~ +7.33%`）或 `pawn_history`（`+0.85% ~ +3.16%`），D14 總節點亦未出現淨優勢。
* **結論**：因現行 `history_table[12, 64]` 為 `(piece, to)` 且直接以 3 倍權重接入剪枝閘門（異於 SF19 分色 `butterfly[from, to]`），故依消融結論暫不合入 `S-4`，留待 `S-9` 分色 butterfly 與歷史剪枝解耦後再重評，改直接推進 `S-3`。

---

## Wave 3-3（`S-3`）：Cuckoo `upcoming_repetition` 早期重複偵測（2026-11-28）— ✅ 恢復接納並同步基準

> **對照基準**：Commit `c052c97`（[`classical_old/`](../classical_old/) 已同步至 **Wave 1C + Wave 3-2 `S-10`**）。

### 1. 修改明細（[`zobrist.py`](zobrist.py)、[`search_heuristics.py`](search_heuristics.py)、[`search.py`](search.py)）

1. **[`zobrist.py`](zobrist.py)**：
   * 依 Marcel van Kervinck / SF19 `Position::init()` 於模組載入期建立 `CUCKOO_KEYS`（`uint64[8192]`, 64 KiB）與 `CUCKOO_MOVES`（`uint16[8192]`, 16 KiB），精確容納 3,668 筆可逆非兵走步 Zobrist 差鍵（合計 **80 KiB** `<< 1 MB` Numba 常數表快取上限，純幾何建立不循環匯入 `move_generator.py`）。
2. **[`search_heuristics.py`](search_heuristics.py)**：
   * 新增 `@njit(cache=True, nogil=True)` `_has_upcoming_repetition_jit(...)`：對 `i = 3, 5, ..., min(halfmove_clock, ply + count - 1)` 滾動計算可逆路徑差值 `other`，遇 `other == 0` 查 Cuckoo 雙槽 `H1/H2`，驗證 `SQUARES_BETWEEN[s1, s2]` 無阻擋子且 `our_occ` 具出發棋子；樹內（`ply > i`）以 2-fold 判定、`ply <= i`（跨入根節點或 `game_history`）嚴格掃描可逆區間檢查 3-fold（`>= 2` 次出現），並遵守 `NO_MOVE` 空步屏障與行棋方奇偶一致。
3. **[`search.py`](search.py)**：
   * 於 `_search` `if ply > 0:` 重複／50 步檢查之後，對 `not is_exclusion_search and alpha < 0 and halfmove_clock >= 3` 呼叫 `_has_upcoming_repetition_jit`；命中時提高 `alpha = 0`，若 `alpha >= beta` 立即截斷回傳 `0`。

### 2. 驗證與基準測試結果

* **單元與 Oracle 等價測試**（11 組套件含 [`test_wave3_improvements.py`](../../tests/test_wave3_improvements.py) 4 項 `S-3` 測試，含 120 組隨機種子可逆棋局逐層比對 1-ply brute-force `_is_repetition_jit` Oracle）：**`131 / 131` 項全過（`9.873s, OK`）**（後續追加 9 種特例與預置歷史擴大檢驗 **`8,350 / 8,350` 合法狀態 `0 FP / 0 FN`**）。
* **Numba 快取與符號檢查**：`warm_import = 5.42s`、`warmup_search_jit = 0.17s`；`_search` / `quiescence_search` / `_lazy_smp_helper_loop_jit` / `_has_upcoming_repetition_jit` 各維持 **`1`** 過載、`unresolved: []`。
* **120 盤面多核心實搜 Depth-15 對照（`classical_old` `S-10` vs `classical` `S-3`，12 Workers，`game_history=[root]`）**：
  * **總節點數**：`40,632,293 → 37,665,336`（**`-7.30%`**），**幾何均值節點比 `0.9237`**，`66 勝 / 52 負 / 2 平`，`12 / 120` 變著、`102 / 120` 變分（耗時 `8.75s → 8.35s`）。
  * **分桶**：開局 `31,701,764 → 29,750,532`（**`-6.15%`**, `gm = 0.9544`）、戰術 `8,930,529 → 7,914,804`（**`-11.37%`**, `gm = 0.8940`）。
* **長將／重複局面專題小測（6 FENs Depth-15）**：`1,073,328 → 996,930`（**`-7.12%`**，其中 `PerpetualQ_1 -40.02%`）。
* **20 標準盤面 Depth-15 & 24 開局暖序列（`S-3` 期望邊界效應備註）**：
  * 20 標準盤面總節點 `8,464,667 → 9,762,972`（`+15.34%`, Weighted NPS `633,822 → 632,575` 僅 **`-0.20%`** 零效能開銷），主因 `Startpos`、`EPD_6001` 與 `EPD_18001` 提前攔截 2-fold 逼和界限、連帶移動 `S-10` 窄期望視窗；24 開局×8 步 Depth 12 暖序列為 `23,881,870 → 25,638,609`（`+7.36%`, `gm = 1.1053`）。

### 3. Colab 固定節點（`300k nodes`）實戰檢定追蹤與終局結論（✅ 無退化持平 & 續留基準）

* **實驗配置（[`tournament_colab_runner_se_multicut copy 6.ipynb`](../../tournament_colab_runner_se_multicut%20copy%206.ipynb)，Commit `8ea284a` vs `c052c97` Baseline）**：`--nodes 300000`、`--concurrency 8`、`--tt-mb 64`、`THREADS = 1`，嚴格成對換先開局。
* **序貫節點**：
  * **308 對（616 局，曾短暫回退 `71b2e32`）**：`New 304.5 - 311.5 Old`（`104W 401D 111L`, `49.43%`, `Elo = -3.95`, `SPRT[0,+10] LLR = -1.27`）。
  * **581 對（1,162 局，反彈轉正點）**：`New 585.0 - 577.0 Old`（`210W 750D 202L`, `50.34%`, `penta=[18, 129, 278, 139, 17]`, `Elo = +2.39`, 95% CI `[-9.46, +14.25]`, `SPRT[-10, 0] +2.03`, `[0, +10] -0.71`）。
* **終局總戰績與統計檢定（2,216 局 / 1,108 對，100% 成對無重複）**：
  * **得分**：**`New 1106.0 - 1110.0 Old`**（**`398W 1416D 402L`**，得分率 **`49.91%`**，和棋率 **`63.90%`**）；持白 `53.93%`（`250W-695D-163L`）／持黑 `45.89%`（`148W-721D-239L`）；前後半 `50.0% / 49.8%`。
  * **Pentanomial `[0, 0.5, 1, 1.5, 2]`**：**`[33, 256, 528, 264, 27]`**（`Elo = -0.63 ± 8.47`，95% CI **`[-9.10, +7.85]`**，`nElo = -1.07 ± 14.47`，Trinomial `-0.63 ± 8.69`）。
  * **多區間 SPRT（Penta 常態 / 精確）**：`[0, +10] = -3.01`（**H0 ❌ `@1108對/2216局`**，精確 `-3.01`）、`[-3, +3] = -0.20`、`[0, +5] = -0.84`、`[-5, 0] = +0.50`、`[-3, +1] = +0.08`、`[-1.75, +0.25] = +0.01`。
* **搜尋遙測（`New` 109,521 步 vs `Old` 109,576 步）**：平均深度 **`16.40` vs `16.34`（`+0.06 ply`, Welch `t = +4.222, p = 2.42e-5`）**、`d>=14: 89.3% vs 89.3%`、平均節點 `184,931 vs 184,915 (+0.0%)`、NPS `259,921 vs 268,240 (-3.1%, p=1.17e-65)`、同深度節點比 `0.979–1.005`（`d=15..20: 0.996–1.000`）。
* **處置決議**：對 `+10 Elo` 達 H0 排除但對 `±3 Elo` / 非退步區間統計持平，續留於 [`classical/`](.) 與 [`classical_old/`](../classical_old/) 作為 `S-5` 單軸基準。

---

## Wave 3-4（`S-5`）：QSearch 戰術剪枝與精化組（2026-11-28）— ✅ 已通過 SPRT[0, +10] H1 驗收並同步基準

> **對照基準**：Commit `c052c97`（初始開發，無 `S-3`）→ Commit `c70988e` 起已同步 [`classical_old/`](../classical_old/) 為 **`S-3`**，以 **`S-3 + S-5` vs `S-3`** 進行 Colab 嚴格單軸檢定，並於 972 局（486 對）觸發 `SPRT[0, +10] H1` 驗收與同步基準。

### 1. 修改明細（[`constants.py`](constants.py)、[`tuner/constants_snapshot.py`](../../tuner/constants_snapshot.py)、[`search.py`](search.py)）

對齊 SF19 `stockfish_repo/src/search.cpp:1709, 1733-1735, 1784-1821, 1855-1869`，並**嚴守 E82 禁令（QSearch 維持不套用 Correction History）** 與 Bug #3／Bug #12 不變量：

1. **[`constants.py`](constants.py#L993-L996) 與 [`tuner/constants_snapshot.py`](../../tuner/constants_snapshot.py)**：
   * 新增 `QS_MOVE_COUNT_LIMIT = 2`（維持既調參 `DELTA_PRUNING_MARGIN = 365`，已由下方 11 組消融確認優於 `160–300` 與 `mc=3/off`）。
2. **[`search.py`](search.py)**（`_is_qs_stalemate_jit`、`quiescence_search` 與全部 4 處內部呼叫點）：
   * **PV 與非 PV 區分（`is_pv`）＋ TT Bound 精化 `best_eval`**：為 `quiescence_search` 新增第 9 參數 `numba.boolean` `is_pv`（遞迴／深度 `0` 傳入 `is_pv`，Razoring／ProbCut 傳 `_b_false()`）；僅於 `not is_pv` 允許 Step 3 早期 TT 截斷，同時對非將軍節點使用非決戰區間（`not is_decisive(qs_tt_score)`）之 TT Bound 精化 `best_eval` 後判定 stand-pat 截斷與 `alpha = max(alpha, best_eval)`，寫回 TT 時仍保存未調整之 raw `stand_pat`（絕不寫 `TT_FLAG_EXACT`）。
   * **前置合法性與 `qs_legal_moves_seen` 計數**：在循環前讀取 `prev_sq`（`move_stack[ply - 1]` 目標格），於選擇排序後執行精確 Pre-Make 合法性檢查（含被將軍下 EP 暫態檢驗與非將軍 O(1) 雙移除射線檢驗）後才遞增 `qs_legal_moves_seen += 1`，確保每個進剪枝與計算著法數的候選皆為合法步，亦避免將被剪後無實搜步誤判為將殺。
   * **SF19 Step 6 三重戰術剪枝（`if not is_loss(best_eval):`）**：
     * 延遲計算 `gives_check` 僅於實際將觸發剪枝時執行，`qs_to_sq != prev_sq`（回吃）與 `is_promotion`（升變）全面豁免：
       (a) `qs_legal_moves_seen > QS_MOVE_COUNT_LIMIT`（`> 2`）剪枝；
       (b) Futility / Delta：`futility_base + qs_vic_val <= alpha` 且 Fail-Soft 更新 `best_eval = max(best_eval, futility_value)`；
       (c) **SEE-vs-Alpha**（`see_alpha_thr = alpha - futility_base > tune[TUNE_QS_SEE]`）：若 `not _see_ge_jit(..., see_alpha_thr)` 且不將軍，剪枝並 Fail-Soft 更新 `best_eval = max(best_eval, min(alpha, futility_base))`。
     * **非吃子／非升變跳過（`if not is_capture_or_promo: continue`）**：於獲得任一非必敗得分（`not is_loss(best_eval)`）後略過剩餘安靜逃將（首步逃將與絕境逃將均受 `not is_loss(best_eval)` 保護）；其後對非 TT 吃子／升變與吃子逃將套用既有 `TUNE_QS_SEE` 門檻。
   * **吃子後逼和偵測（`_is_qs_stalemate_jit`）**：無合法吃子／升變時檢查無非兵子力、無單步推兵、王無合法空鄰格，精確判定逼和並回傳 `0`。

### 2. 120 盤面單次編譯多核消融（Depth 14 ＋ 24×8 暖序列 D12）

| 消融組態 | D14 120 盤面總節點 (`gm` / 勝敗) | 開局 60 盤面 (`gm`) | 戰術 60 盤面 (`gm`) | 24×8 D12 暖序列 (`gm`) |
| :--- | :---: | :---: | :---: | :---: |
| **`S5_full_dm365_mc2`（採用）** | **`-16.97%`** (`0.8408`, `79W/41L`) | **`-15.65%`** (`0.834`) | **`-21.46%`** (`0.847`) | `-9.03%` (`0.920`) |
| `S5_full_dm300_mc2` | `-8.36%` (`0.8987`, `71W/49L`) | `-5.56%` (`0.916`) | `-17.97%` (`0.882`) | `-10.68%` (`0.901`) |
| `S5_full_dm250_mc2` | `-9.67%` (`0.9041`, `71W/49L`) | `-6.81%` (`0.937`) | `-19.50%` (`0.872`) | `-2.25%` (`0.990`) |
| `S5_full_dm200_mc2` | `-11.61%` (`0.8701`, `77W/42L`) | `-9.58%` (`0.909`) | `-18.57%` (`0.833`) | `-7.13%` (`0.934`) |
| `S5_full_dm160_mc2` | `-15.42%` (`0.8507`, `81W/38L`) | `-14.12%` (`0.865`) | `-19.89%` (`0.837`) | `-15.77%` (`0.864`) |
| `S5_full_dm365_mc3` | `-8.36%` (`0.8978`, `70W/49L`) | `-6.00%` (`0.934`) | `-16.47%` (`0.863`) | `-9.77%` (`0.906`) |
| `S5_full_dm365_mcoff` | `-7.22%` (`0.8794`, `71W/48L`) | `-6.18%` (`0.887`) | `-10.79%` (`0.871`) | `-6.91%` (`0.924`) |
| `S5_noSkipQEv_dm365` | `-6.94%` (`0.8959`, `72W/48L`) | `-5.23%` (`0.938`) | `-12.79%` (`0.855`) | `-7.79%` (`0.926`) |
| `S5_noTTRef_dm365` | `-7.84%` (`0.9701`, `62W/58L`) | `-8.82%` (`0.887`) | `-4.51%` (`1.061`) | `-9.61%` (`0.912`) |
| `S5_noSeeAlpha_dm365` | `-3.21%` (`0.9244`, `62W/58L`) | `+1.23%` (`1.003`) | `-18.44%` (`0.852`) | `-7.48%` (`0.927`) |
| `S5_only_TTRef_dm365` | `-2.37%` (`0.9147`, `64W/55L`) | `+0.29%` (`0.989`) | `-11.49%` (`0.846`) | `+1.88%` (`1.000`) |

> 每一項子機制（SEE-vs-Alpha、`tt_refine`、非吃子逃將跳過、`moveCount <= 2`）皆貢獻正向減節點收益，且保留既有 `DELTA_PRUNING_MARGIN = 365` 同時保有最高戰術安全性與最佳整體表現。

### 3. 正式驗證與最終基準測試結果（移除消融掛鉤後重測）

* **單元與合約測試**（11 組套件含 [`test_wave3_improvements.py`](../../tests/test_wave3_improvements.py) 新增 `TestWave3S5QSearchRefinement` 4 項測試，並同步 [`test_wave1b_fixes.py`](../../tests/test_wave1b_fixes.py) 與 [`test_search_core_contracts.py`](../../tests/test_search_core_contracts.py) 合約）：**`131 / 131` 項全過（`Ran 131 tests in 4.562s, OK`）**（GUI/Tk 與會清快取之參數掃描套件依隔離原則除外）。
* **Numba 快取與符號檢查**：`warm_import = 5.88s`、`warmup_search_jit = 0.19s`；`_search`、`quiescence_search`、`_lazy_smp_helper_loop_jit`、`_is_qs_stalemate_jit` 各維持 **`1`** 過載、`unresolved: []`。
* **120 盤面多核心實搜 Depth-15 對照（`classical_old` `S-10` vs `classical` `S-5`，12 Workers，`game_history=[root]`）**：
  * **總節點數**：`40,632,293 → 31,802,387`（**`-21.73%`**），**幾何均值節點比 `0.8084`**，`80 勝 / 40 負 / 0 平`，`17 / 120` 變著、`107 / 120` 變分（耗時 `8.78s → 7.43s`）。
  * **分桶**：開局 `31,701,764 → 25,097,818`（**`-20.83%`**, `gm = 0.8063`）、戰術 `8,930,529 → 6,704,569`（**`-24.93%`**, `gm = 0.8105`）。
* **24 開局 × 8 步 Depth 12 暖序列**：`22,522,922 → 20,488,093`（**`-9.03%`**, `gm = 0.9202`，耗時 `5.74s → 4.82s`）。
* **20 標準盤面固定 `300,000 nodes` 平均深度**：全 20 盤面 **`16.50 → 16.80`（`+0.30 ply`）**；排除將殺題 **`14.00 → 14.32`（`+0.32 ply`）**。
* **20 標準盤面 Depth-15 對照（`bench_wave1b1_vs_old.py 15`）**：`8,464,667 → 7,804,368`（**`-7.80%`**），`4 / 20` 變著、`19 / 20` 變分（代表降幅：`EPD_1 -74.83%`, `EPD_20001 -49.11%`, `EPD_24001 -48.97%`, `Kiwipete -35.62%`, `EPD_30001 -31.38%`, `Rook_EG -17.65%`）；耗時 `14.67s → 14.31s`，Weighted NPS `577,096 → 545,317`。
* **⏳ 狀態（`S-3 + S-5` vs `S-3` 單軸基準對照）**：
  * **11 組 `unittest` 套件**：**`135 / 135 OK`（`13.077s`）**（含 `S-3` 4 項 + `S-5` 4 項與 `S-10` 3 項）。
  * **Numba 快取與符號檢查**：`warm_import = 7.21s`、`warmup_search_jit = 0.21s`；`_search`、`quiescence_search`、`_lazy_smp_helper_loop_jit`、`_is_qs_stalemate_jit`、`_has_upcoming_repetition_jit` 各 **`1`** 過載、`unresolved: []`。
  * **120 盤面多核實搜 D15（`S-3` vs `S-3 + S-5`）**：`37,665,336 → 36,035,593`（**`-4.33%`**，幾何均值 **`0.9622`**，`68W / 52L / 0T`；開局 `-5.88%` `gm=0.9472`、戰術 `+1.53%` `gm=0.9774`）。
  * **24 開局 × 8 步 D12 暖序列（`S-3` vs `S-3 + S-5`）**：`24,289,126 → 19,835,441`（**`-18.34%`**，幾何均值 **`0.8255`**，徹底消除純 `S-3` 暖序列 `+7.36%` 膨脹）。
  * **20 標準盤面固定 `300,000 nodes` 平均深度（`S-3` vs `S-3 + S-5`）**：全 20 盤面 **`16.55 → 16.75`（`+0.20 ply`）**；排除殺局 **`14.05 → 14.26`（`+0.21 ply`）**。
* **4. Colab 固定節點（`300k nodes`）實戰檢定（`S-3 + S-5` vs `S-3`，✅ `SPRT[0, +10] H1 Accepted` & 已同步基準）**：
  * **實驗配置（[`tournament_colab_runner_se_multicut copy 7.ipynb`](../../tournament_colab_runner_se_multicut%20copy%207.ipynb)，Commit `c70988e`）**：`--nodes 300000`、`--concurrency 8`、`--tt-mb 64`、`THREADS = 1`，嚴格成對換先開局。
  * **總戰績（972 局 / 486 對，100% 成對無重複，觸線早停）**：**`New 513.0 - 459.0 Old`**（**`222W 582D 168L`**，得分率 **`52.78%`**，和棋率 `59.88%`，淨勝 `+54` 局）；持白 `56.58%`（`137W-276D-73L`）／持黑 `48.97%`（`85W-306D-95L`）；前後半 **`53.1% / 52.5%`**；對局長度 `medium(26-50) 54.3%`、`long(51-80) 53.9%`、`very_long(>80) 50.0%`、`short(<=25) 44.9%`。
  * **Pentanomial `[0, 0.5, 1, 1.5, 2]`**：**`[19, 85, 227, 133, 22]`**（**`Elo = +19.32 ± 13.63`**，95% CI **`[+5.72, +32.99]`** 下界 `> 0`，`nElo = +31.03 ± 21.84`，Trinomial `+19.32 ± 13.82`）。
  * **多區間 SPRT（Penta 常態 / 精確）**：**`[0, +10] = +2.98`（H1 ✅ `@486對/972局`，精確 `+2.90`）**、`[-3, +3] = +2.41`（`+2.33`）、`[-5, 0] = +2.27`（`+2.17`）、`[0, +5] = +1.75`（`+1.70`）、`[-3, +1] = +1.69`（`+1.63`）、`[-2, +2] = +1.61`（`+1.55`）。
  * **搜尋遙測（`New` 48,751 步 vs `Old` 48,832 步）**：平均深度 **`16.63` vs `16.26`（`+0.36 ply`, Welch `t = +17.179, p = 4.75e-66` 顯著加深，`d>=14: 92.4% vs 88.0%` +4.4 pp）**、平均完成步數節點 `195,597 vs 184,239 (+6.2%)`、**NPS `272,875 vs 266,899`（`+2.2%`, Welch `t = +8.396, p = 4.69e-17` 顯著提速）**；同深度平均節點比 `1.012–1.120`（因 QSearch 剪枝更快推升主搜進入深層且降低無效 QS 空耗）。
  * **處置決議**：正式通過 **`SPRT[0, +10] H1 Accepted`**，已執行 `python tools/sync_classical_old.py --sync-code` 並驗證 `--diff-code` 一致，[`classical_old/`](../classical_old/) 已同步為 **Wave 1C + `S-10` + `S-3` + `S-5`**，作為 **Wave 3-5（`S-2`）** 單軸基準。

---

## Wave 3-5（`S-2`）：SF19 吃子／升變排序尺度、安靜欠升變分離與歷史導引 Good-Capture SEE（2026-11-29）

> **對照基準**：Commit `25865f1`（[`classical_old/`](../classical_old/) 已同步至 **Wave 1C + `S-10` + `S-3` + `S-5`**，進行嚴格單軸對照）。

### 1. 修改明細（[`constants.py`](constants.py)、[`tuner/constants_snapshot.py`](../../tuner/constants_snapshot.py)、[`move_generator.py`](move_generator.py)、[`search_heuristics.py`](search_heuristics.py)、[`search.py`](search.py)）

對齊 SF19 `stockfish_repo/src/movegen.cpp:86-103` 與 `movepick.cpp:225-226, 307`：

1. **[`constants.py`](constants.py#L691-L694) 與 [`tuner/constants_snapshot.py`](../../tuner/constants_snapshot.py)**：
   * 新增 `CAPTURE_ORDER_VICTIM_MULT = 14`（對應 SF19 `7 * PieceValue[victim]` 縮放至本引擎 `MG_MATERIAL_VALUES` ≈ 1/2.15 尺度）、`CAPTURE_ORDER_AGGRESSOR_MULT = 0`（同目標多吃子大小優劣交由 SEE 階段分流，不再於排序階段壓低 `QxR` 低於 `PxP`）、`CAPTURE_GOOD_SEE_DIV = 50`（`STAGE_GOOD_CAPTURES` 動態門檻 `-candidate_score // 50`）。
   * 區間不變量檢查：最高分 `14 * (1179 + 1179 - 100) + 10240 + 20000 = 61,852 < SCORE_TT_MOVE (100,000)`；最低分 `14 * 100 - 0 - 10240 + 20000 = 11,160 > QS_EVASION_QUIET_CLAMP (5,000)`。
2. **[`search_heuristics.py`](search_heuristics.py#L333-L410)**：
   * 於 `score_captures_lazy` 與 `score_captures_with_tt_lazy` 套用 `CAPTURE_ORDER_VICTIM_MULT * MG_MATERIAL_VALUES[victim_rel] - CAPTURE_ORDER_AGGRESSOR_MULT * MG_MATERIAL_VALUES[aggressor_type % 6]`（含升變價值增量），搭配 `capture_history`。
3. **[`move_generator.py`](move_generator.py#L911-L975, L1085-L1160)**：
   * 將**無吃子安靜欠升變**（`PROMO_ROOK` / `PROMO_BISHOP` / `PROMO_KNIGHT`）自 `generate_pseudo_legal_captures_buffer` 移入 `generate_pseudo_legal_quiets_buffer`（非將軍 QS 不再展開安靜欠升變）；吃子升變與無吃子後升變保留在 `captures_buffer`，`generate_pseudo_legal_moves_buffer` 維持不變以保 `full == captures + quiets` 零重複契約。
4. **[`search.py`](search.py#L1204-L1241)**：
   * 於 `get_next_move` `STAGE_GOOD_CAPTURES` 讀取選定著法評分 `candidate_score = scores[current_idx]`，計算 `see_thr = np.int32(-trunc_div(np.int32(candidate_score), CAPTURE_GOOD_SEE_DIV))`。
   * **快路徑安全守衛**：為 O(1) `SEE_PIECE_VALUES[vic] >= SEE_PIECE_VALUES[att]` 快路徑加上 **`see_thr <= 0 and ...`** 守衛，確保嚴重負 `capture_history`（`candidate_score < 0 → see_thr > 0`）的等價吃子不會誤走 `SEE >= 0` 快路徑，能確實下放至 `STAGE_BAD_CAPTURES`。

### 2. 120 盤面單次編譯多核消融（Depth 14 ＋ 24×8 暖序列 D12 ＋ 5 升變專題 D14）

| 消融組態 | D14 120 盤面總節點 (`gm` / 勝敗) | 開局 60 (`gm`) | 戰術 60 (`gm`) | 24×8 D12 暖序列 (`gm`) | 5 升變專題 (`gm`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `C_only_K1_L1_D0`（僅拆安靜欠升變） | `-1.69%` (`0.9953`, `34W/24L`) | `-1.02%` (`0.990`) | `-3.98%` (`1.001`) | `+1.50%` (`1.012`) | `-16.61%` (`0.706`) |
| `K10_L0_D0` | `-8.35%` (`0.9233`, `66W/54L`) | `-6.64%` (`0.938`) | `-14.16%` (`0.909`) | `-1.15%` (`0.989`) | `+2.67%` (`0.822`) |
| `K14_L0_D0` | `-8.21%` (`0.9135`, `77W/43L`) | `-6.12%` (`0.957`) | `-15.34%` (`0.872`) | `+5.31%` (`1.041`) | `-18.13%` (`0.684`) |
| `K14_L1_D0` | `-8.74%` (`0.9163`, `69W/50L`) | `-5.50%` (`0.955`) | `-19.75%` (`0.879`) | `+10.31%` (`1.104`) | `-20.46%` (`0.676`) |
| `K10_L0_D30` | `-8.33%` (`0.9181`, `65W/55L`) | `-8.33%` (`0.937`) | `-8.31%` (`0.900`) | `-1.33%` (`0.981`) | `+2.09%` (`1.078`) |
| `K12_L0_D52` | `-10.09%` (`0.8971`, `73W/47L`) | `-6.89%` (`0.958`) | `-20.95%` (`0.840`) | `-3.41%` (`0.959`) | `-1.52%` (`0.982`) |
| **`K14_L0_D50`（採用）** | `-9.02%` (`0.8979`, `74W/46L`) | `-7.53%` (`0.940`) | `-14.10%` (`0.858`) | **`-9.84%` (`0.899`)** | **`-4.77%` (`0.963`)** |
| `K14_L0_D52` | **`-15.42%`** (`0.8643`, `78W/42L`) | **`-14.30%`** (`0.886`) | `-19.24%` (`0.843`) | `+1.78%` (`1.023`) | `-2.83%` (`0.976`) |
| `K14_L0_D60` | `-10.25%` (`0.9041`, `75W/45L`) | `-8.31%` (`0.935`) | `-16.85%` (`0.874`) | `-2.76%` (`0.985`) | `-1.56%` (`0.981`) |

> 子功能 `B`（`D = 50`）徹底消弭純升倍 `K=14` 在暖對局序列的 `+5.31% ~ +10.31%` 膨脹並反降 **`-9.84%`**；`K14_L0_D50` 在 120 盤面、24×8 暖序列與 5 升變專題皆同步呈現明確正向減節點。

### 3. 正式驗證與最終基準測試結果（移除消融掛鉤後重測）

* **單元與合約測試**（11 組套件含 [`test_wave3_improvements.py`](../../tests/test_wave3_improvements.py) 新增 `TestWave3S2CaptureOrderingAndUnderpromotions` 5 項測試，並同步調整 [`tests/test_lazy_smp.py`](../../tests/test_lazy_smp.py) `test_root_partial_iteration_preservation_live` 至 `depth=10, node_budget=8192` 因 Kiwipete D6 已縮至 865 節點）：**`140 / 140` 項全過（`Ran 140 tests in 8.574s, OK`）**（GUI/Tk 與清快取參數掃描套件依隔離原則除外）。
* **Numba 快取與符號檢查**：`warm_import = 6.56s`、`warmup_search_jit = 0.18s`；`_search`、`quiescence_search`、`_lazy_smp_helper_loop_jit`、`_is_qs_stalemate_jit`、`_has_upcoming_repetition_jit` 各 **`1`** 過載、`unresolved: []`。
* **120 盤面多核實搜 D15（`S-3 + S-5` vs `S-3 + S-5 + S-2`，12 Workers）**：
  * **總節點數**：`36,035,593 → 32,293,013`（**`-10.39%`**），**幾何均值節點比 `0.8870`**，`74 勝 / 46 負 / 0 平`，`15 / 120` 變著、`104 / 120` 變分（耗時 `8.03s → 7.10s`）。
  * **分桶**：開局 `27,999,771 → 25,759,915`（**`-8.00%`**, `gm = 0.9260`）、戰術 `8,035,822 → 6,533,098`（**`-18.70%`**, `gm = 0.8496`）。
* **24 開局 × 8 步 D12 暖序列（含 `game_history`）**：`19,835,441 → 17,882,662`（**`-9.84%`**, `gm = 0.8994`，耗時 `4.42s → 4.15s`）。
* **20 標準盤面固定 `300,000 nodes` 平均深度**：全 20 盤面 **`16.75 → 16.80`（`+0.05 ply`）**；排除將殺題 **`14.26 → 14.32`（`+0.05 ply`）**。
* **4. Colab 固定節點（`300k nodes`）實戰檢定（`S-3 + S-5 + S-2` vs `S-3 + S-5`，✅ `SPRT[0, +10] H1 Accepted` & 已同步基準）**：
  * **實驗配置（[`tournament_colab_runner_se_multicut copy 8.ipynb`](../../tournament_colab_runner_se_multicut%20copy%208.ipynb)，Commit `4ca7422` vs `25865f1` Baseline）**：`--nodes 300000`、`--concurrency 8`、`--tt-mb 64`、`THREADS = 1`，嚴格成對換先開局。
  * **總戰績（4,056 局 / 2,028 對，100% 成對無重複）**：**`New 2077.5 - 1978.5 Old`**（**`785W 2585D 686L`**，得分率 **`51.22%`**，和棋率 `63.73%`，淨勝 **`+99` 局**）；持白 `54.73%`（`464W-1292D-272L`）／持黑 `47.71%`（`321W-1293D-414L`）；前後半 **`51.3% / 51.2%`**；對局長度 `short(<=25) 50.0%`、`medium(26-50) 51.9%`、`long(51-80) 50.7%`、`very_long(>80) 51.1%`。
  * **Pentanomial `[0, 0.5, 1, 1.5, 2]`**：**`[48, 414, 1028, 467, 71]`**（`WW:71 | WD:276 | WL:117 | DW:191 | DD:852 | DL:249 | LW:59 | LD:165 | LL:48`；**`Elo = +8.48 ± 6.44`**，95% CI **`[+2.31, +14.66]`** 下界 `> 0`）。
  * **多區間 SPRT（Penta 常態）**：**`[0, +10] = +3.01`（H1 ✅ `@2028對/4056局`**，多項式全配對檢定 `+3.51`）、**`[0, +5] = +3.01`（H1 ✅）**、**`[-3, +3] = +5.13`（H1 ✅）**、**`[-5, 0] = +5.53`（H1 ✅）**、**`[-3, +1] = +3.82`（H1 ✅）**、**`[-2, +2] = +3.42`（H1 ✅）**、`[0, +3] = +2.11`。
  * **搜尋遙測（`New` 202,249 步 vs `Old` 202,358 步）**：平均深度 **`16.78` vs `16.74`（`+0.04 ply`, Welch `t = +3.417, p = 6.34e-4` 顯著加深，`d>=14: 93.5% vs 93.0%`）**、平均完成步數節點 `197,198 vs 196,052 (+0.6%)`、**NPS `276,624 vs 272,641`（`+1.5%`, Welch `t = +11.677, p = 1.70e-31` 顯著提速）**、每步耗時 `775.2 vs 783.4 ms`。
  * **處置決議**：正式通過 **`SPRT[0, +10] H1 Accepted`**，已執行 `python tools/sync_classical_old.py --sync-code` 並驗證 `--diff-code` 一致，[`classical_old/`](../classical_old/) 已同步為 **Wave 1C + `S-10` + `S-3` + `S-5` + `S-2`**，作為 **Wave 3-6（`S-8`／`S-7`）** 單軸基準。

---

### Wave 3-6a：`S-8` 消融評估（LMR 負延伸與 SE 精細化 — 暫緩）

* **研究動機**：對照 [`stockfish_repo/`](../../stockfish_repo/)（SF19）評估 `S-8`（LMR 負延伸 `negExt`、`smaller`／奇異搜尋 `SE` 條件強化、multi-cut 深度校正 `mcCorr`、`cutoffGuard` 與 `shuffling` 等）是否能進一步降低節點數並保留搜尋精度。
* **20 組 12 核消融實測**（相對已同步 `classical_old` 基準 `D14 = 21,744,178 (6.51s)` / `24×8 D12 暖序列 = 17,882,662`）：
  * `S8_identity`：`D14 +0.00% (gm=1.0000)` / `Warm24x8 +0.00% (1.000)`（hook 零偏差驗證）。
  * `S8a_negExt2` / `S8a_negExt3`：`D14 -3.09% (gm=0.9719, 59W/45L)` / `-4.48% (gm=0.9618, 57W/47L)`，但 **`Warm24x8` 分別膨脹 `+13.49% (1.128)` / `+14.30% (1.138)`**。
  * `S8b_minD6/D7/D8_ttpv1`：`D14 +12.49% / +3.57% / +7.50%`；`Warm24x8 +32.05% / +8.43% / +21.60%`。
  * `S8c_shuffling`：`0.00% / 0.00%`（無實質增益）。
  * `S8d_seDepthInc`：`D14 +13.61% (gm=1.1082)`、`Warm24x8 +19.34% (1.201)`；`S8e_mcCorr`：`+4.57%` / `+9.43%`；`S8f_cutoffGuard`：`+3.10%` / `+3.94%`。
  * `S8g_lmrNeg1 / Neg2 / Neg1_pv / Neg2_pv`：`D14 +8.95%..+93.20%`、`Warm24x8 +29.39%..+133.51%`；所有 6 組組合態（`S8_SE_d6_n3`..`S8_full_d7_n3_lmr3`）亦全數膨脹（`D14 +12.11%..+87.42%`、`Warm24x8 +21.42%..+102.79%`）。
* **結論與處置**：目前 HCE 搜索樹下 `S-8` 所有非恆等組皆使暖序列樹規模惡化，故 **暫緩 `S-8` 且未改動正式搜尋實作**（所有暫時消融 hook 已完整還原），直接轉進 **Wave 3-6（`S-7`）**。

---

### Wave 3-6：`S-7` 歷史回饋深化（`S-7a` TT Fail-High 前步安靜連續歷史懲罰）

#### 1. 動機與消融設計
* 對照 SF19 `search.cpp` 歷史更新路徑，針對 [`search.py`](search.py) 與 [`search_heuristics.py`](search_heuristics.py) 進行 **18 組 12 核消融＋5 點尺度微調**，獨立檢驗 5 類 `S-7` 子機制（基準 `D14 = 21,744,178 (5.94s)` / `Warm24x8 = 17,882,662`）：
  * **`S7a`（TT fail-high 對早期安靜前步追加連續歷史懲罰）**：僅在 **`tt_cut_malus = 1100`** 同時於 **120-FEN D14（`-5.37%`, `gm=0.9721`, `63W/56L`, 開局 `-4.20%`, 殘局謎題 `-9.64%`）** 與 **24×8 D12 暖序列（`-2.70%`, `gm=0.972`）** 雙贏；微調兩側 `550 (+2.64%/+16.47%)`、`800 (-2.23%/+5.20%)`、`950 (-0.17%/+12.31%)`、`1250 (-0.65%/+5.80%)`、`1650 (-3.23%/+6.47%)`、`2210 (-3.97%/+8.87%)` 皆遜於 `1100`。
  * **其餘子項全數淘汰**（暖序列皆明顯膨脹）：`S7b_inCheckCap`（`+2.30%/+8.95%`）、`S7b_plyWeights`（`+4.67%/+9.01%`）、`S7b_sf19CMHC`（`+0.62%/+12.22%`）、`S7c_ttMoveBoost`（`+8.95%/+30.85%`）、`S7d_failLowDyn1/2`（`+11.73%/+20.45%`、`+9.72%/+18.15%`）、`S7e_refute713`（`+3.16%/+11.68%`），以及全部 7 組複合組（`Warm24x8 +5.19%..+26.29%`）。

#### 2. 核心實作與變更檔案
1. [`constants.py`](constants.py) 與 [`tuner/constants_snapshot.py`](../../tuner/constants_snapshot.py)：新增 **`TT_CUT_PRIOR_QUIET_MALUS = 1100`** 與 **`TT_CUT_PRIOR_QUIET_MAX_MC = 5`**（已同步 `python -m tuner.sync_constants_snapshot`）。
2. [`search_heuristics.py`](search_heuristics.py)：抽出共用 `@numba.njit` 函式 **`update_continuation_histories_all(search_context, target_ply, move, piece_type, bonus)`**（同時服務 `update_quiet_stats_on_tt_hit` 與 `search.py` 多處連續歷史更新，消除重複 5 槽展開邏輯）。
3. [`search.py`](search.py)：在 `tt_flag == TT_FLAG_BETA and tt_score >= beta and tt_move != NO_MOVE` 剪枝分支中，當 `ply > 0` 且前一手非空、為早期候選步（`move_count_stack[ply - 1] < TT_CUT_PRIOR_QUIET_MAX_MC`）、非吃子且非升變時，對 `ply - 1` 的 `(move_stack[ply - 1], piece_stack[ply - 1])` 施加 `-TT_CUT_PRIOR_QUIET_MALUS` 連續歷史懲罰；同步以 `update_continuation_histories_all` 取代搜尋內 4 處重複連續歷史更新區塊。
4. [`tests/test_wave3_improvements.py`](../../tests/test_wave3_improvements.py)：新增 `TestWave3S7HistoryFeedback`（4 項測試，涵蓋常數契約、共用 5 槽更新、早／晚／吃子前步懲罰邊界與 1T／2T 冒煙搜尋），並統一以 `np.uint64(get_tt_key(...))` 避免 `store_tt` 產生 `int64` 過載與 `uint64` 鍵衝突。

#### 3. 驗證與實測數據（相對 `S-3+S-5+S-2` `classical_old` 基準）
* **單元測試**：13 套件聯合批次（`test_search_core_contracts`, `test_search`, `test_history`, `test_see`, `test_lazy_smp`, `test_nodes_limit_reset`, `test_time_limit`, `test_wave1a_fixes`, `test_wave1b_fixes`, `test_wave1c_fixes`, `test_wave3_improvements`, `test_sync_constants_snapshot`, `test_sync_classical_old`）**`Ran 146 tests in 14.604s OK`**。
* **JIT Cache / 過載驗證**：`warm_import = 5.93s`、`warmup_search_jit = 0.19s`；`_search`、`quiescence_search`、`_lazy_smp_helper_loop_jit`、`_is_qs_stalemate_jit`、`_has_upcoming_repetition_jit` 與 `update_continuation_histories_all` 皆為 **`1` 過載**、**`0` `.numba.unresolved$`**。
* **120-FEN 多核 Depth 15**：`Old 32,293,013 (8.64s) → New 30,487,430 (7.15s)`，**`-5.59%`（`gm=0.9818`, `W/L/T = 61/58/1`, `m = 21`, `e = 105`）**；開局 `25.76M → 23.93M (-7.11%, gm=0.9162)`、殘局謎題 `6.53M → 6.56M (+0.41%, gm=1.0522)`。
* **24×8 D12 暖序列（含 `game_history`）**：`Old 17,882,662 (4.35s) → New 17,400,158 (4.01s)`，**`-2.70%`（`gm=0.9722`）**。
* **20 標準局面 300k Nodes 平均深度**：`OLD = 16.80 → NEW = 16.75 (-0.05 ply)`（不含將殺 `14.32 → 14.26`）。

#### 4. Colab SPRT 實戰對戰與基準同步決議（✅ H1 Accepted @ 206 對 / 412 局）
* **實驗配置（[`tournament_colab_runner_se_multicut.ipynb`](../../tournament_colab_runner_se_multicut.ipynb)，Commit `3d4449b` vs `12a8087` `classical_old` Baseline）**：`--nodes 400000`、`--concurrency 8`、`--tt-mb 64`、`THREADS = 1`，嚴格成對換先開局。
* **總戰績（412 局 / 206 對，100% 成對無重複）**：**`New 224.5 - 187.5 Old`**（**`83W 283D 46L`**，得分率 **`54.49%`**，和棋率 `68.69%`，淨勝 **`+37` 局**）；持白 `54.85%`（`W43-D140-L23`）／持黑 `54.13%`（`W40-D143-L23`）；前後半 **`53.9% / 55.1%`**；對局長度 `short(<=25) 51.5%`、`medium(26-50) 55.6%`、`long(51-80) 55.2%`、`very_long(>80) 48.7%`。
* **Pentanomial `[0, 0.5, 1, 1.5, 2]`**：**`[2, 32, 108, 55, 9]`**（`WW:9 | WD:29 | WL:5 | DW:26 | DD:98 | DL:16 | LW:5 | LD:16 | LL:2`；**`Elo = +31.29 ± 18.58`**，95% CI **`[+12.78, +49.98]`** 下界 `> 0`，`nElo = +56.79 ± 33.55`）。
* **多區間 SPRT（Penta 常態）**：**`[0, +10] = +2.96`（H1 ✅ `@206對/412局`**，Penta 精確 `+2.89`、WDL 常態 `+2.93`）、`[-3, +3] = +2.12`、`[-5, 0] = +1.91`、`[0, +5] = +1.62`、`[-3, +1] = +1.46`、`[-2, +2] = +1.41`、`[0, +3] = +1.01`。
* **搜尋遙測（`New` 20,891 步 vs `Old` 20,933 步）**：平均深度 **`18.00` vs `17.55`（`+0.44 ply`, Welch `t = +12.747, p = 3.80e-37` 顯著加深，`d>=14: 98.4% vs 97.6%`, `d 21-39: 16.8% vs 13.8%`）**、同深度平均節點比 `d=14..21` 穩定低於基準（`0.972..0.987`）、平均完成步數節點 `261,494 vs 263,252 (-0.7%, p = 1.64e-9)`、每步耗時 `1059.9 vs 1060.1 ms`、NPS `271,908 vs 272,219`（`-0.1%, p = 0.775`）。
* **處置決議**：正式通過 **`SPRT[0, +10] H1 Accepted`**，已執行 `python tools/sync_classical_old.py --sync-code` 並驗證 `--diff-code` 一致，[`classical_old/`](../classical_old/) 已同步為 **Wave 1C + `S-10` + `S-3` + `S-5` + `S-2` + `S-7a`**，作為下一波（**Wave 3-7 `S-9a`**）單軸基準。

---

### Wave 3-7：`S-9a` SF19 多步歷史衰減策略（捨棄放寬 `GOOD_QUIET_THRESHOLD`／深度部分排序）

#### 1. 動機與消融設計
* 檢驗 SF19 `S-9a` 三條正交子軸（保持 `SearchContext` ABI 不變，分色 `butterfly_history[2, 64, 64]` 留待 `S-9b`），先執行 **24 組 12 核單編譯消融** 再補 **11 + 7 組歷史衰減微調掃描**（相對已同步基準 `D14 = 20,576,859`、`Warm24x8 = 17,400,158`）：
  * `S9a_identity`：`D14 +0.00% (gm=1.0000)` / `Warm24x8 +0.00% (1.000)`（零偏差驗證）。
  * **Axis A（放寬 `GOOD_QUIET_THRESHOLD` `-3000 .. -1000000` 以化解 Bug #19 `-1238 * 2` 先驗）**：全部顯著膨脹（`D14 +3.59%..+15.96%`、`Warm24x8 +16.65%..+25.44%`）。在目前 HCE 排序下，將負 `pawn_history` 安靜步提前至虧損吃子（`STAGE_BAD_CAPTURES`）之前反而惡化排序，故**維持 `GOOD_QUIET_THRESHOLD = -1200`**。
  * **Axis B（深度縮放 `partial_insertion_sort_moves(-K * depth)`，含 SF19 兩段掃描與 `min` 截斷）**：同樣全面回歸（`D14 +4.13%..+15.05%`、`Warm24x8 +12.22%..+21.98%`），連同 A+C 複合組亦全數惡化，故**均予捨棄**。
  * **Axis C（`_age_history_tables_jit` 衰減比例微調，共 16 種策略）**：
    * 細微殘局調比 `age_3_sf19_ph78`（`ph * 7//8`）雖測得 `D14 -2.46%`（`Puz -4.83%`），但 `Warm24x8` 僅 `-1.70%`；
    * **完全對齊 SF19 `search.cpp:326-330` 之 `S9a_age1_sf19`**（`history_table` / `butterfly_history` 乘 `729 // 1024`、`low_ply_history` 重設為 `102`，跨步完整保留 `continuation_history`、`capture_history` 與 `pawn_history`）在連續對局暖序列達成最佳 **`Warm24x8 = -3.78% (gm=0.962)`**、開局 **`-3.43% (gm=0.993)`** 與 **`D14 -0.48%`**，並直接省去每步根搜尋對 `continuation_history`（3.15M 元素）與 `pawn_history`（6.29M 元素）共約 **9.44M 次** `trunc_div(..., 2)` 掃描。

#### 2. 核心實作與變更檔案
1. [`constants.py`](constants.py) 與 [`tuner/constants_snapshot.py`](../../tuner/constants_snapshot.py)：新增 **`HISTORY_AGE_MAIN_NUM = 729`**、**`HISTORY_AGE_MAIN_DEN = 1024`**、**`LOW_PLY_HISTORY_AGE_RESET = 102`**（已同步 `python -m tuner.sync_constants_snapshot`）。
2. [`search.py`](search.py)：改寫 [`_age_history_tables_jit`](search.py#L4302-L4316) 為對 `history_table` 與 `butterfly_history` 套用 `trunc_div(val * HISTORY_AGE_MAIN_NUM, HISTORY_AGE_MAIN_DEN)`、對 `low_ply_history` 填入 `LOW_PLY_HISTORY_AGE_RESET`，並跨步保留 `continuation_history`、`capture_history` 與 `pawn_history`。
3. [`tests/test_wave3_improvements.py`](../../tests/test_wave3_improvements.py)：新增 **`TestWave3S9aHistoryAging`**（3 項測試：常數／原始碼契約、`trunc_div` 正負衰減與 `lph=102` 及三表保留驗證、連步 1T/2T 冒煙測試）。
4. [`tests/test_wave1b_fixes.py`](../../tests/test_wave1b_fixes.py)：將 `test_live_search_populates_both_positive_and_negative_correction_entries` 的共享 context 測試深度由 `9` 調整為 `10`（因 `S-9a` 改變 `lph=102` 與 `ph=-1238` 後，原本 3 個均衡局面於深度 `9` 下 `non_pawn_correction_history_black` 剛好無 fail-low 寫入；深度 `10` 穩定涵蓋正負雙向 `pos=10, neg=1`）。

#### 3. 驗證與實測數據（相對 `S-3+S-5+S-2+S-7a` `classical_old` 基準）
* **單元測試**：14 套件聯合批次（Wave 3-6 13 套件 ＋ `test_search_param_registry`）**`Ran 162 tests in 6.009s OK`**。
* **JIT Cache / 過載驗證**：`warm_import = 6.01s`、`warmup_search_jit = 0.17s`；`_search`、`quiescence_search`、`_lazy_smp_helper_loop_jit`、`_is_qs_stalemate_jit`、`_has_upcoming_repetition_jit`、`get_next_move` 與 `_age_history_tables_jit` 共 7 函式皆為 **`1` 過載**、**`0` `.numba.unresolved$`**；`sync_classical_old.py --diff-code` 確認僅含預期 `S-9a` 差異（[`classical_old/`](../classical_old/) 維持 `S-3+S-5+S-2+S-7a` 未同步）。
* **120-FEN 多核 Depth 15**：`Old 30,487,430 (7.98s) → New 29,508,958 (7.42s)`，**`-3.21%`（`gm=1.0008`, `W/L/T = 51/67/2`, `m = 15`, `e = 105`）**；開局 `23,927,471 → 22,741,945 (-4.95%, gm=0.9609)`、殘局謎題 `6,559,959 → 6,767,013 (+3.16%, gm=1.0424)`。
* **24×8 D12 暖序列（含 `game_history`）**：`Old 17,400,158 (4.22s) → New 16,743,054 (4.14s)`，**`-3.78%`（`gm=0.9622`）**。
* **20 標準局面 300k Nodes 平均深度**：`OLD = 16.75 → NEW = 16.85 (+0.10 ply)`（不含將殺 `14.26 → 14.37, +0.11 ply`）。
#### 4. Colab 實戰對戰與基準同步決議（✅ 於 609 對 / 1,218 局提前接納並同步基準）
* **實驗配置（[`tournament_colab_runner_se_multicut.ipynb`](../../tournament_colab_runner_se_multicut.ipynb)，`S-9a` vs `S-3+S-5+S-2+S-7a` `classical_old` 基準）**：`NODES = 300000`、`CONCURRENCY = 8`、`TT_MB = 64`、`THREADS = 1`，嚴格成對換先開局。
* **總戰績（1,218 局 / 609 對，100% 成對換先）**：**`256W 745D 217L`**（得分率 **`51.60%`**，和棋率 `61.17%`，淨勝 **`+39` 局**）；持白 `55.91%`（`W158-D365-L86`）／持黑 `47.29%`（`W98-D380-L131`）。
* **Pentanomial `[0, 0.5, 1, 1.5, 2]`**：**`[17, 134, 275, 159, 24]`**（`WW:24 | WD:100 | WL:34 | DW:59 | DD:226 | DL:80 | LW:15 | LD:54 | LL:17`；**`Elo = +11.13 ± 11.93`**，95% CI **`[-0.79, +23.08]`**，`nElo = +18.21 ± 19.51`）。
* **多模型 SPRT（Penta 常態，邊界 `[-2.94, +2.94]`）**：`[-5, 0] = +1.84`、`[-3, +3] = +1.80`、`[0, +10] = +1.66`、`[-3, +1] = +1.31`、`[-2, +2] = +1.20`、`[0, +5] = +1.17`、`[0, +3] = +0.78`、`[-1.75, +0.25] = +0.64`。
* **搜尋遙測**：`mean_d = 17.53 vs 17.08`（**`+0.45 ply`**，`med = 17 vs 16`，`d>=14 = 96.3% vs 94.5%`，`d 21-39 = 14.6% vs 12.0%`）；同深度平均節點比於 `d=11..22` 穩定 `< 1.0`（`0.987..0.996`）。
* **處置決議**：雖尚未觸線 `+2.94`，因優勢穩定（`+11.13 Elo`、全正區間 LLR 偏正）且下一步立即針對診斷發現之戰術掉題進行針對性修正測試，經使用者授權**提前接納 `S-9a`** 並執行 `python tools/sync_classical_old.py --sync-code` 同步 [`classical_old/`](../classical_old/) 作為 **`S-9b`** 基準。

---

### Wave 3-8：`S-9b` 修復低層歷史重置與兵歷史衰減（`s9a_pawn_half_lph0`）

#### 1. 診斷依據與消融（`diagnostics/` 大樣本基準）
* 透過 [`diagnostics/variant_ab.py`](../../diagnostics/variant_ab.py) 進行 7 組控制變因消融（240 題戰術 EPD @ D12 + 154 題要塞 EPD @ D12 + 48×24 D13 長暖序列，詳見 [`variant_ab_20261130_220359.md`](../../tournament_analysis/diagnostics/variant_ab_20261130_220359.md)）：
  * `S-9a` 在 240 題戰術 EPD 從舊全半衰基準 `164/240` 跌至 `152/240`（`-12` 題），且將 60 題前綴的 `hist_prune` 推高至 `44.13 / 1k nodes`（舊版 `38.57`）。
  * 單獨將 `low_ply_history` 改回 `0`（`s9a_lph0`）即可顯著救回至 `164/240`（相對 `S-9a` 的 McNemar 精確檢定 **`b=8, c=20, p = 0.0357`**）；單獨還原 `pawn_history` 減半（`s9a_pawn_half`）則可避免 `-1238` 初始基底貼近 `PRUNING_CONTINUATION_THRESHOLD = -1400`，將 `hist_prune` 降至 `34.57 / 1k` 並取得最大長暖節點降幅 `-26.48%`。
  * 複合方案 **`s9a_pawn_half_lph0`（本波 `S-9b`）** 兼顧戰術 **`164/240`**（與舊全半衰基準呈現 **`0/0` 無任何退化差異**）、要塞 **`9/154`** 與更深的 **`-22.70%`** 長暖節點減幅（相較 `S-9a` 再減 **`-6.27%`**）。

#### 2. 核心實作與變更檔案
1. [`constants.py`](constants.py) 與 [`tuner/constants_snapshot.py`](../../tuner/constants_snapshot.py)：將 **`LOW_PLY_HISTORY_AGE_RESET`** 由 `102` 改為 **`0`**（已執行 `python -m tuner.sync_constants_snapshot` 同步快照並清除舊快取）。
2. [`search.py`](search.py)：更新 [`_age_history_tables_jit`](search.py#L4302-L4321)——保留 `history_table` / `butterfly_history` 乘 `729 // 1024` 與 `continuation_history` / `capture_history` 跨步不衰減，並恢復 `pawn_history` 整數減半（`trunc_div(np.int32(val), 2)`）與 `low_ply_history.fill(0)`。
3. [`tests/test_wave3_improvements.py`](../../tests/test_wave3_improvements.py)：將 `TestWave3S9aHistoryAging` 更新為 **`TestWave3S9bHistoryAging`**，驗證 `LOW_PLY_HISTORY_AGE_RESET == 0`、`pawn_history` 正負半衰及 `cont/cap` 保留不變量。
4. [`diagnostics/variant_ab.py`](../../diagnostics/variant_ab.py)：固定 `_age_s9a_exact` 與 `_age_s9a_pawn_half` 的 `102` 重置常數並將 `s9a_pawn_half_lph0` 指向線上版本，使未來回歸重測不隨線上常數漂移。

#### 3. 驗證與 Pre-Match 診斷數據（相對已同步 `S-9a` `classical_old/` 基準）
* **單元測試**：15 套件聯合批次（Wave 3-7 14 套件 ＋ `test_diagnostics`）**`Ran 167 tests in 25.690s OK`**。
* **JIT Cache / 過載驗證**：`warm_import = 6.66s`、`warmup_search_jit = 0.25s`；`_search`、`quiescence_search`、`_lazy_smp_helper_loop_jit`、`_is_qs_stalemate_jit`、`_has_upcoming_repetition_jit` 與 `_age_history_tables_jit` 皆為 **`1` 過載**、**`0` `.numba.unresolved$`**；`sync_classical_old.py --diff-code` 僅含預期 `S-9b` 差異。
* **長暖序列（`48×24 @ D13`, TT 保留）**：`Old (S-9a) 84,480,312 (18.0s) → New (S-9b) 79,184,656 (16.1s)`，**`-6.27%`（`gm=0.9508`，Early `-6.05%`、Mid `-5.18%`、Late `-7.71%`）**。
* **完整 EPD 解題（@ D12）**：**Tactical `240 EPDs` 由 `152/240 → 164/240`（`+12` 題，節點 `+2.05%`）**；**Fortress `154 EPDs` 由 `8/154 → 9/154`（`+1` 題，節點 `+3.11%`）**。
* **600 盤面 5 模組 HCE 診斷（[`report_classical_s9b_20261130_234224.md`](../../tournament_analysis/diagnostics/report_classical_s9b_20261130_234224.md)）**：`tactical_sacrifices (n=200)` `Dev-Base` `material` **`+1.98 cp`**、`total` **`+1.85 cp`**；`endgame_passed_pawns (n=200)` `king_safety_opp` **`+1.12 cp`**、`total` **`+1.61 cp`**；`general_balanced (n=200)` 對 SF Oracle `total` 偏差僅 **`+0.39 cp`**（`+118.79` vs `+118.40`）。
#### 4. Colab 實戰對戰與基準同步決議（✅ 於 4,774 局 / 2,387 對接納並同步基準）
* **實驗紀錄（[`tournament_colab_runner_se_multicut copy.ipynb`](../../tournament_colab_runner_se_multicut%20copy.ipynb)，`S-9b` vs `S-9a` `classical_old` 基準）**：`NODES = 400000`、7 Workers、64 MB TT。
* **對戰結算（4,774 局 / 2,387 對）**：**`New 2398.0`（`880W 3036D 858L`，得分率 `50.2%`，淨勝 `+22` 局）**，**`Elo = +1.6 ± 5.9`**；以相同勝負和統計換算單局 SPRT：`[-5, 0] = +2.23`、`[-5, +5] = +1.74`、`[-3, +3] = +1.04`。
* **處置決議**：確認修正了 `S-9a` 掉題同時在 4,774 局 400k 對局上略優且 `[-5, 0] = +2.23` 無退化，經使用者授權接納並執行 `python tools/sync_classical_old.py --sync-code` 同步 [`classical_old/`](../classical_old/) 作為 **`S-12`** 基準。

---

### Wave 3-9：`S-12` Post-NMP `improving` 修正與高 50 步 TT 將死降級（`S-12a + S-12c`，捨棄 `S-12b`）

#### 1. 1-Compile 消融設計與結果（相對 `S-9b` `identity` 控制組）
針對 SF19 `S-12` 三條正交子軸進行單編譯 12 組消融（48 局×24 ply @ D13 長暖序列 + 240 題戰術 @ D12 + 154 題要塞 @ D12）：

| 組別 | Tac (@D12) | McNemar vs `identity` (b/c, p) | Frt (@D12) | Warm Nodes (48×24 @D13) | E / M / L (%) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `identity` (`0,0,0,0`) | `164/240` | `ref` | `9/154` | `79,184,656` (`+0.00%`) | `+0.0 / +0.0 / +0.0` |
| **`s12a`** (`improving \|= static >= beta`) | **`168/240`** | `17/21 (0.6271)` | `8/154` | **`78,497,582` (`-0.87%`)** | `+1.8 / +3.7 / -9.2` |
| `s12b_opp200` | `159/240` | `22/17 (0.5224)` | `9/154` | `78,325,750` (`-1.08%`) | `+4.2 / -1.6 / -6.9` |
| `s12b_opp335` (SF19) | `156/240` | `25/17 (0.2800)` | `8/154` | `79,303,905` (`+0.15%`) | `+0.7 / -5.1 / +5.4` |
| `s12b_opp512` | `159/240` | `24/19 (0.5424)` | `8/154` | `82,849,170` (`+4.63%`) | `+1.9 / +3.3 / +9.5` |
| `s12b_corr128` | `161/240` | `9/6 (0.6072)` | `8/154` | `81,293,258` (`+2.66%`) | `-3.3 / +3.3 / +9.1` |
| `s12b_corr256` | `158/240` | `14/8 (0.2863)` | `7/154` | `81,895,690` (`+3.42%`) | `+2.2 / -2.3 / +11.2` |
| `s12b_corr512` | `156/240` | `17/9 (0.1686)` | `6/154` | `84,466,644` (`+6.67%`) | `+4.4 / +2.8 / +13.7` |
| **`s12c`** (`_value_from_tt`) | **`164/240`** | **`0/0 (1.0000)`** | **`9/154`** | **`79,184,656` (`+0.00%`)** | `+0.0 / +0.0 / +0.0` |
| `s12a_opp335` | `164/240` | `21/21 (1.0000)` | `6/154` | `79,173,142` (`-0.01%`) | `-2.7 / -2.5 / +6.0` |
| `s12a_opp335_corr256` | `161/240` | `24/21 (0.7660)` | `8/154` | `81,565,763` (`+3.01%`) | `+0.8 / -0.4 / +9.5` |
| `s12_all` | `161/240` | `24/21 (0.7660)` | `8/154` | `81,565,763` (`+3.01%`) | `+0.8 / -0.4 / +9.5` |

* **結論**：`S-12b`（`opponent_worsening` 扣減 RFP 與 `abs(corr)` 寬放 RFP）在所有設定均造成戰術掉題（`156–161/240`）與／或長暖膨脹（最高 `+6.67%`）並抵銷 `s12a` 增益，**全數淘汰**；僅合入 **`S-12a + S-12c`**。

#### 2. 核心實作與變更檔案
1. [`search.py`](search.py)：
   * **`S-12c`（[`_value_from_tt`](search.py#L541-L553)）**：新增 `@numba.njit(cache=True, inline='always')`  helper，當 TT 將死分剩餘步數 `(MATE_SCORE - abs(score)) > (FIFTY_MOVE_RULE_LIMIT - halfmove_clock)` 時，降級為 `±VALUE_KNOWN_WIN`（滿足 `is_win`/`is_loss` 但非 `is_decisive`），替換 QS TT bound、`TT cutoff`、`Deep Verify child`、`H2 tt_score_adj` 與 `ProbCut TT shortcut` 共 5 處雜湊讀取換算；並將 QS TT bound 精化條件從 `not is_decisive(qs_tt_score)` 提升為 `not is_win(qs_tt_score) and not is_loss(qs_tt_score)`（確保降級分數與 `KNOWN_WIN` 殘局分絕不誤抬非將軍 `stand_pat`）。
   * **`S-12a`（[`search.py`](search.py#L1983-L1985)）**：在 Step 10 NMP 結束後、Step 11 IIR 與 Step 12 ProbCut 之前加入 `if not is_currently_in_check and static_score != -INFINITY and static_score >= beta: improving = True`。
2. [`tests/test_wave3_improvements.py`](../../tests/test_wave3_improvements.py)：新增 **`TestWave3S12SearchRefinements`**（3 項測試：原始碼契約、`_value_from_tt` 高 50 步將死降級／近殺保留邊界、`hmc=90` 1T/2T 搜尋冒煙測試）。

#### 3. 驗證與 Pre-Match 診斷數據（相對已同步 `S-9b` `classical_old/` 基準）
* **單元測試**：15 套件聯合批次（含新增 3 項與既有 167 項）**`Ran 170 tests in 23.037s OK`**。
* **JIT Cache / 過載驗證**：`warm_import = 5.54s`、`warmup_search_jit = 0.21s`；`_search`、`quiescence_search`、`_lazy_smp_helper_loop_jit`、`_is_qs_stalemate_jit`、`_has_upcoming_repetition_jit` 與 `_age_history_tables_jit` 皆為 **`1` 過載**、**`0` `.numba.unresolved$`**；`sync_classical_old.py --diff-code` 僅含預期 `S-12a + S-12c` 差異。
* **長暖序列（`48×24 @ D13`, TT 保留）**：`Old (S-9b) 79,184,656 (16.8s) → New (S-12)`, **`Total = -0.76%`（`gm=0.9922`，Early `+1.83%`、Mid `+3.72%`、Late `-8.86% gm=0.881`）**。
* **完整 EPD 解題（@ D12）**：**Tactical `240 EPDs` 由 `164/240 (25,110,182 n) → 168/240 (24,696,719 n, -1.65%)`**（**`+4` 題且更省節點**）；Fortress `154 EPDs` `9/154 → 8/154`（`+3.24%`）。
* **600 盤面 5 模組 HCE 診斷（[`report_classical_s12_20261201_183145.md`](../../tournament_analysis/diagnostics/report_classical_s12_20261201_183145.md)）**：`endgame_passed_pawns (n=200)` `Dev-Base` `material` **`+2.30 cp`**、`total` **`+2.73 cp`**；`general_balanced (n=200)` `total` **`+0.73 cp`**（對 SF Oracle 偏差僅 `+0.64 cp`）；388 題 `bm` D6 遺忘解法從 `101 → 95`（解出 **`152 → 156`**）。

#### 4. Colab 實戰對戰與基準同步決議（✅ 於 1,714 局 / 857 對觸線 `H1 Accepted` 並同步基準）
* **實驗紀錄（[`tournament_colab_runner_se_multicut.ipynb`](../../tournament_colab_runner_se_multicut.ipynb)，`S-12` vs `S-9b` `classical_old` 基準）**：`NODES = 300000`。
* **對戰結算（1,714 局 / 857 對）**：**`New 875.0 - 839.0 Old`（`324W 1102D 288L`，得分率 `51.05%`，和棋率 `64.29%`，淨勝 `+36` 局）**，**`Pentanomial [0, 0.5, 1, 1.5, 2] = [22, 176, 431, 200, 28]`**（`WW:28 | WD:119 | WL:48 | DW:81 | DD:363 | DL:112 | LW:20 | LD:64 | LL:22`），**`Elo (Penta) = +7.30 ± 9.53`**（95% CI `[-2.23, +16.83]`，`nElo = +12.60 ± 16.45`）。
* **SPRT 與搜尋遙測**：Runner **`SPRT LLR = +3.09` 觸發 `H1 Accepted`**；多模型 Penta 常態：`[-5, 0] = +2.08`、`[-3, +3] = +1.85`、`[-3, +1] = +1.41`、`[-2, +2] = +1.24`、`[0, +5] = +1.02`、`[0, +10] = +0.97`。搜尋 `mean_d = 17.45 vs 17.44 (+0.01, p=0.44)`、`NPS = 267,839 vs 267,296 (+0.2%, p=0.31)`、`d=13..24` 同深度節點比 `0.998–1.006`。
* **處置決議**：經使用者授權正式接納 `Wave 3-9 (S-12)` 作為衛冕基準，並執行 `python tools/sync_classical_old.py --sync-code` 同步 [`classical_old/`](../classical_old/)（`--diff` 顯示兩目錄邏輯完全一致）。

---

### Wave 3-10：`S-6a` 搜尋節點前置完整靜態評估（中立 Stockfish D8 固定重播 5 路拆解驗證）

#### 1. 診斷方法升級（消除 Generator-PV TT 偏誤）與 5 路 `S-6` 拆解結果
1. 先前在 `next_wave_eval_20261201_223003.md`（[`diagnostics/long_warm_bench.py`](../../diagnostics/long_warm_bench.py)）發現：若使用基準引擎自身選步作為固定重播軌跡，基準引擎在保留 TT 的 `48×24 @ D13` 序列上會因每步踏入自己剛搜完的 PV 子樹而取得約 `10–15%` 預熱紅利。故為 `long_warm_bench.py` 新增 **`generate_neutral_replay_moves`**（使用 Stockfish D8 固定走法並快取於 `data/neutral_replay_sf8.json`）與 **`_solve_epd_budget(..., nodes_limit=300000)`**（固定節點 EPD 檢查）。
2. 於中立 Stockfish D8 重播（`48×24`, `1,092` plies）＋固定深度 `D12`＋固定節點 `300k` 下，單編譯 5 路拆解結果（[`s6_decomp_20261201_231837.md`](../../tournament_analysis/diagnostics/s6_decomp_20261201_231837.md)）：

| 設定 | 48×24 @D13 (`gm_ply`, `W/L`) | 16×24 @300k (`Δd`, `NPS Δ`) | Tac `@D12` | Tac `@300k` (`p`, `mean_d`) | Fort `@300k` |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `s12_base` (`lazy=True`) | `100,356,741` (`1.0000`) | `15.917` (`460,208`) | `168/240` | `180/240` (`15.18d`) | `6/154` |
| **`s6_nolazy_only`（前置全評估、不寫 `EVAL_ONLY`）** | **`-11.09%` (`0.8875`, `628/450`)** | **`16.292` (`+0.375 ± 0.138`, `+3.3%`)** | `159/240` (`-13.16%`) | `170/240` (`p=0.154`, `15.65d`) | **`10/154` (`+7/-3`)** |
| `s6_early_exits` | `-2.24%` (`0.9791`, `540/508`) | `15.958` (`+0.042 ± 0.131`, `-1.4%`) | `164/240` | `179/240` (`p=1.000`, `15.11d`) | `7/154` |
| `s6_full_entry_cons` | `-10.69%` (`0.8882`, `630/448`) | `16.365` (`+0.448 ± 0.136`, `-0.3%`) | `160/240` | `168/240` (`p=0.088`, `15.66d`) | `7/154` |
| `s6_full_entry_sfrep` | `-10.68%` (`0.8890`, `629/449`) | `16.323` (`+0.406 ± 0.132`, `-0.0%`) | `160/240` | `168/240` (`p=0.088`, `15.66d`) | `7/154` |

* **關鍵決策**：`s6_nolazy_only`（本波 `Wave 3-10`）拿下最大的中立 D13 節點降幅（`-11.09%`）、`+0.375 ply` 與最高的暖 NPS（`+3.3%`）與要塞表現（`6→10/154`），且未引入 `EVAL_ONLY` 額外寫入對 NPS 與冷戰術（`170` vs `168`）造成的負面開銷。

#### 2. 核心實作與變更檔案
1. [`search.py`](search.py#L1664-L1674)：在 `_search` Step 5 `!tt_hit` 非將軍分支由強制 `lazy=True` 改為直接呼叫 `_evaluate_position_jit(piece_bbs, occupancy_bbs, game_state, False, search_context)` 並快取 `(cached_pinned_white, cached_pinned_black)` 與設置 `static_eval_is_full = True`（仍保留 [`evaluation.py`](evaluation.py#L1732-L1749) 內部 `abs(v) > LAZY_EVAL_THRESHOLD + npm // 64` 動態早退）。
2. [`tests/test_wave3_improvements.py`](../../tests/test_wave3_improvements.py#L1011-L1063)：新增 **`TestWave3S6aUpfrontFullEval`**（3 項：原始碼契約、depth=2 淺層非將軍搜尋即填入完整 `TT.static_eval`、1T/2T Lazy SMP 冒煙測試）；並將 [`tests/test_lazy_smp.py`](../../tests/test_lazy_smp.py#L622-L640) `test_root_partial_iteration_preservation_live` 由 Kiwipete `D10 / 8192`（在 `S-6a` 下僅需 `7,627` 總節點即完成 D10）調整為 `D11 / 10240`。
3. [`diagnostics/long_warm_bench.py`](../../diagnostics/long_warm_bench.py)：加入 Stockfish 中立固定重播（`--replay-source stockfish`）與固定節點 EPD 評測（`--puzzle-nodes`）。

#### 3. 驗證與 Pre-Match 診斷數據（相對已同步 `S-12` `classical_old/` 基準）
* **單元測試**：21 個引擎與契約測試套件聯合批次 **`Ran 224 tests in 26.852s OK`**。
* **JIT Cache / 過載驗證**：`warm_import = 5.98s`、`warmup = 0.18s`；`_search`、`quiescence_search`、`_lazy_smp_helper_loop_jit`、`_is_qs_stalemate_jit`、`_has_upcoming_repetition_jit` 與 `_age_history_tables_jit` 皆為 **`1` 過載**（`eval_s6_decomp.py` 編譯態已驗 `0` `.numba.unresolved$`）；`sync_classical_old.py --diff-code` 僅含 [`search.py`](search.py#L1664-L1674) 預期差異。
* **中立 Stockfish D8 重播（`48×24 @ D13`, TT 保留）**：`Old (S-12) 100,356,741 (20.9s) → New (S-6a) (18.6s)`，**`Total = -11.09%`（`gm=0.8869`, `gm_ply=0.8875`, `W/L=628/450`, Early `-11.09%`, Mid `-9.07%`, Late `-13.12%`）**；`16×24 @ 300k` `Old mean_d=15.92 (NPS 475,717) → New 16.29 (471,771 -0.8%)`，配對 **`Δd = +0.375 ± 0.138 ply`**。
* **完整 EPD 解題**：**`D12`**：Tactical `168/240 (24,696,719 n) → 159/240 (21,447,245 n, -13.16%)`、Fortress `8/154 → 9/154 (-12.61%)`；**`300k nodes`**：Tactical `180/240 (15.18d, NPS 426,769) → 170/240 (15.65d Δd=+0.47, NPS 428,299 +0.4%)`、Fortress **`6/154 (16.72d) → 10/154 (17.08d Δd=+0.36, NPS +0.8%)`**。
* **600 盤面 5 模組 HCE 診斷（[`report_classical_s6a_20261201_234724.md`](../../tournament_analysis/diagnostics/report_classical_s6a_20261201_234724.md)）**：`tactical_sacrifices` `Dev-Base` `material +2.30 cp`、`total +1.74 cp`；`endgame_passed_pawns` `total -4.13 cp`（`Oracle Bias +2.06 cp`）；`general_balanced` `total -0.28 cp`（對 SF Oracle 偏差僅 **`+0.38 cp`**）；388 題 `bm` D6 遺忘解法 `95 → 98`（解出 `156 → 154`）。

#### 4. Colab 實戰對戰與基準同步決議（✅ 於 844 局 / 422 對快速觸線 `H1 Accepted` 並同步基準）
* **實驗紀錄（[`tournament_colab_runner_se_multicut copy 6.ipynb`](../../tournament_colab_runner_se_multicut%20copy%206.ipynb)，`S-6a` (`96026d9`) vs `S-12` `classical_old` 基準）**：`NODES = 300000`、8 Workers、64 MB TT、`--sprt-elo0 0 --sprt-elo1 5`。
* **對戰結算（844 局 / 422 對換先）**：**`New 460.0 - 384.0 Old`（`195W 530D 119L`，得分率 `54.5%`，淨勝 `+76` 局）**，**`Elo = +31.4 ± 14.3`**，**`SPRT[0, +5] LLR = +2.95`（邊界 `[-2.94, +2.94]`）觸發 `H1 Accepted (Engine improved)`**。
* **處置決議**：實戰強勢驗證了中立重播（`-11.09%`）與固定節點暖深度（`+0.375 ply`）所預告之棋力躍升；經使用者授權正式接納 `Wave 3-10 (S-6a)` 並執行 `python tools/sync_classical_old.py --sync-code` 同步 [`classical_old/`](../classical_old/)（`--diff` 顯示兩目錄邏輯完全一致）作為下一波評估基準（待選 `E-1` / `E-2` / `E-3` / `S-11`）。

---

### Wave 3-11：`E-2` 統一評估層線性 50 步衰減並移除搜尋端 `fifty_move_scale`

#### 1. 動機與設計
1. 解決 [`SEARCH_EVAL_INTERFACE.md`](SEARCH_EVAL_INTERFACE.md#L267-L272) P7 之 fifty-move 雙通道問題：原先搜尋端於 `halfmove_clock >= 80`（`FIFTY_MOVE_SCALE_THRESHOLD`）啟用 `fifty_move_scale`（`search.py` 同時縮放 `tt_score`、ProbCut `tt_score_s12` 與回傳 `max_eval`），產生 `hmc=79→80` 斷崖與評估層疊加失真。
2. 參考 Stockfish 19 [`evaluate.cpp:63`](../../stockfish_repo/src/evaluate.cpp#L63)（`v -= v * rule50 / 199`），於評估層以單一平滑線性衰減統一處理；明確排除 [`E-1`](CLASSICAL_ENGINE_AUDIT_20261122.md#L203)（風格性自戰效應不確定）、[`S-11`](CLASSICAL_ENGINE_AUDIT_20261122.md#L196)（TT 重構幅寬大）與 [`E-4`](CLASSICAL_ENGINE_AUDIT_20261122.md#L206)（窄殘局邊際增益較小），優先驗證風險低且直接修補介面契約之 `E-2`。
3. 對正負分數使用 `_trunc_div` 維持色彩對稱性，僅作用於一般評估、lazy／動態早退及多兵 K+P 路徑（位於 `VALUE_KNOWN_WIN` 鉗制之前），不衰減特殊殘局直出（`evaluate_special_endgame_with_material`）與 `SCALE_FACTOR_DRAW` 零分回傳，並保留 [`endgame.py`](endgame.py#L1252-L1255) SF11 `sf - (rule50 - 12) // 4`、[`zobrist.py`](zobrist.py) `RULE50_KEYS`、`TT_CUTOFF_HALFMOVE_MAX = 96` 與 `>= 100` 和棋規則。

#### 2. 核心實作與變更檔案
1. [`constants.py`](constants.py#L718)：新增 `EVAL_RULE50_DAMPING_DIV = 199`（保留既有 `FIFTY_MOVE_SCALE_THRESHOLD` / `FIFTY_MOVE_MAX_SCALE` 供凍結 [`classical_old/`](../classical_old/) 相容）。
2. [`evaluation.py`](evaluation.py#L1573-L1580)：新增 `@numba.njit(..., inline='always')` `_apply_rule50_damping(value, game_state)`，並接入多兵 K+P（L1649）、`lazy` 檢查點（L1718）、動態門檻早退（L1757）及完整評估總結出口（L1847）。
3. [`search.py`](search.py)：移除 `FIFTY_MOVE_SCALE_THRESHOLD`、`FIFTY_MOVE_MAX_SCALE` 匯入與 `fifty_move_scale` 計算、`TT cutoff`、`ProbCut shortcut` 與出口 `max_eval` 縮放共 4 處 M3 區塊（`_search` 遞迴簽名維持不變）。
4. Sidecars 同步：執行 `python -m tuner.sync_constants_snapshot` 更新 [`tuner/constants_snapshot.py`](../../tuner/constants_snapshot.py)，並執行 `python -m tuner.codegen.generate_tunable_eval` 重建 [`tuner/tunable_eval.py`](../../tuner/tunable_eval.py)。
5. [`tests/test_wave3_improvements.py`](../../tests/test_wave3_improvements.py)：新增 **`TestWave3E2Rule50Damping`**（3 項：正負雙色 `hmc=0` vs `hmc=10` 精確線性衰減驗證、KQK 特殊殘局免衰減、以及 `search.py` M3 雙通道移除源碼契約）。

#### 3. 驗證與 Pre-Match 診斷數據（相對已同步 `S-6a` `classical_old/` 基準）
* **單元測試**：21 個引擎／評估／Tuner／契約套件聯合批次 **`Ran 260 tests in 357.309s OK`**（無失敗／無跳過；依規範排除 GUI Tkinter `tests/test_vision_and_assistant.py` 與清快取掃描 `tests/test_search_param_sweep.py`）。
* **JIT Cache / 過載驗證**：`warm_import_s = 6.660s`、`warmup_s = 0.382s`；`_search`、`quiescence_search`、`_lazy_smp_helper_loop_jit` 皆為 **`1` 過載**（`hits=1, misses=0`）與 **`0` `.numba.unresolved$`**（LLVM IR 與 `.nbc` 皆潔淨）；`sync_classical_old.py --diff` 僅顯示 [`constants.py`](constants.py)、[`evaluation.py`](evaluation.py)、[`search.py`](search.py) 預期差異。
* **中立 Stockfish D8 重播（`48×24 @ D13`, TT 保留，[`diagnostics/long_warm_bench.py`](../../diagnostics/long_warm_bench.py)）**：`Old (S-6a) 89,224,051 (20.1s) → New (E-2) prod (19.7s)`：**`Total = +1.26%`（`gm=1.0222`, `gm_ply=1.0289`, `W/L=536/542`；Early `-0.57%`, Mid `-0.32%`, Late `+4.92%`）**；`16×24 @ 300k` `Old mean_d=16.29 (NPS 471,413) → New 16.26 (NPS 460,330 -2.4%)`，配對 **`Δd = -0.031 ± 0.132 ply`**。
* **完整 EPD 解題**：**`D12`**：Tactical `159/240 (21,447,245 n) → 158/240 (21,192,389 n, -1.19%)`、Fortress `9/154 (11,821,048 n) → 8/154 (11,518,537 n, -2.56%)`；**`300k nodes`**：Tactical `170/240 (mean_d=15.65, NPS 421,223) → 166/240 (mean_d=15.62, Δd=-0.02, NPS 438,824 +4.2%)`、Fortress `10/154 (mean_d=17.08, NPS 446,419) → 8/154 (mean_d=17.07, NPS 450,785 +1.0%)`（`variant_ab` 未改動歷史衰減或 `tune` 參數故依規略過；另 `E-2` 主要作用於長局高半步鐘殘局，低半步開局重播訊號有限，仍以實戰對戰為最終仲裁）。
* **600 盤面 5 模組 HCE 診斷（[`report_classical_e2_20261202_192214.md`](../../tournament_analysis/diagnostics/report_classical_e2_20261202_192214.md)）**：`general_balanced` `Dev-Base total +0.06 cp`（對 SF Oracle 偏差 `+0.46 cp`）、`tactical_sacrifices` `Dev-Base total -1.41 cp`、`endgame_passed_pawns` `Dev-Base total +3.34 cp`（`king_safety_opp +3.18 cp`）；388 題 `bm` D6 遺忘解法 `98 → 102`（解出 `154 → 150`，`never=136` 不變）。

#### 4. Colab 實戰對戰與基準同步決議（✅ 於 5,680 局 / 2,840 對以非退化性質正式接納並同步基準）
* **實驗紀錄（[`tournament_colab_runner_se_multicut copy 6.ipynb`](../../tournament_colab_runner_se_multicut%20copy%206.ipynb)，`E-2` (`7dc1dce`) vs `S-6a` `classical_old` 基準）**：`NODES = 300000`、8 Workers、64 MB TT、`--sprt-elo0 0 --sprt-elo1 5`。
* **對戰結算（5,680 局 / 2,840 對換先）**：**`New 2849.0 - 2831.0 Old`（`1041W 3616D 1023L`，得分率 `50.16%`，和棋率 `63.66%`，淨勝 `+18` 局）**，Runner 三項式 `Elo = +1.1 ± 5.4`、`SPRT[0,+5] LLR = -0.98`；精確五項式統計 **`Pentanomial [LL, LD, DD+WL, WD, WW] = [70, 646, 1405, 634, 85]`**、**`Penta Elo = +1.10 ± 5.23`**（`95% CI [-4.12, +6.33]`），五項式 LLR：`[-5, 0] = +2.53`、`[-3, +1] = +1.18`、`[-3, +3] = +0.93`、`[0, +5] = -0.98`、`[0, +10] = -5.48`。
* **處置決議**：`E-2` 屬修補 P7 雙重扣減與 `hmc >= 80` 斷崖之簡化修正（且 5,680 局雙分均微幅為正 `+1.10 Elo`、明顯無退步）；經使用者授權正式接納並執行 `python tools/sync_classical_old.py --sync-code` 同步 [`classical_old/`](../classical_old/)（`--diff` 確認邏輯完全一致）作為 Wave 3-12 衛冕基準。

---

### Wave 3-12：`E-1` 動態 Optimism / Contempt（SF11/SF19 `SearchContext` + HCE 整合）

#### 1. 動機、零重編消融與設計
1. 現行基準對戰（如 `E-2` vs `S-6a`）和棋率達 `63.66%`；相比風格化靜態 Contempt，`E-1` 參考 SF11 [`search.cpp:441-444`](../../stockfish_11/src/search.cpp#L441-L444) 與 SF19 [`search.cpp:381-383`](../../stockfish_repo/src/search.cpp#L381-L383)，依根搜尋 `averageScore` 動態調整進攻／保和偏好，在有實質優劣局避開早期重複和棋、劣勢局維持複雜度，均勢開局保持近似零偏移。同時相比 `S-11`（`64 MB TT` 4M 格於 `300k` 節點壓力小）、`E-4`（僅純異色格象殘局）與 `E-3`（僅變動 2.9% 局面），`E-1` 覆蓋面最廣且與高和棋率痛點直連。
2. 初版試跑（`K=48, C=75, min_depth=2`）暴露深度 2 `center_score` 在不穩定局預早放大，導致 [`tests/test_wave1b_fixes.py`](../../tests/test_wave1b_fixes.py#L92-L122) 單側 `non_pawn_correction_history_black` 負向樣本歸零（`10+ / 0-`）。為避免多次重編，利用暖快取在 Python 層對 `_compute_dynamic_optimism` 與 `OPTIMISM_MIN_DEPTH` 執行零重編消融（`min_depth=4` 對齊 SF11 `rootDepth >= 4` 後立即恢復負向更新）：
   * 3-FEN `D10` 檢核：`K=48, md=2` `np_b=(10+/0-)` 失敗；`K=32/48, md=4` 皆恢復正常分佈。
   * `8×24 @ D11` 中立重播 + `48 EPDs @ 150k` 零重編比較（`md=4, C=75`）：`K=0` `7,723,387`（`22/48`, `d=13.73`）、`K=16` `-2.22%`（`22/48`）、`K=24` `+5.76%`（`25/48`）、**`K=36` `-8.01% (gm=0.9091)`（`23/48`, `d=13.75`）**、`K=48` `-2.30%`（`19/48`）。故拍板 **`K=36, C=75, min_depth=4`**（且後續僅需重編 `classical/search.py` 單一模組，不再全庫重編）。

#### 2. 核心實作與變更檔案
1. [`constants.py`](constants.py#L720-L723)：新增 `OPTIMISM_SCALE_K = 36`、`OPTIMISM_OFFSET_C = 75`、`OPTIMISM_MIN_DEPTH = 4`。
2. [`engine_types.py`](engine_types.py)：在 `SearchContext`（82 欄 StructRef）末端新增 `optimism_mg`、`optimism_eg`（`numba.int32`），重用既有 `_sc_get_i32` / `_sc_set_i32`（`idx 3/4`）與 `reset_search_context`，未新增任何公開建構位置參數或 `.nbc` accessor blob。
3. [`evaluation.py`](evaluation.py)：在 `_evaluate_position_jit` 從 `search_context` 讀取 `optimism_mg` / `optimism_eg`（`search_context is None` 時為 `0`，Texel 零影響）；於主評估（Lazy 檢查點前）與多兵 K+P 縮放前注入，豁免特殊殘局（`hit_special`）與 `SCALE_FACTOR_DRAW` 零分回傳，並自動承接 `endgame.py` `sf` 與 `E-2` 線性 50 步衰減。
4. [`search.py`](search.py)：新增 `_compute_dynamic_optimism(avg_score, side_to_move)`（於 `avg=0` 及正負雙色嚴格維持白方 POV 對稱性），在 `_prepare_search_context_jit`、`_lazy_smp_helper_loop_jit` 與 `iterative_deepening_search` 於深度 `>= OPTIMISM_MIN_DEPTH` 動態更新並在搜尋結束一律歸零（遞迴核心簽名零更動）。
5. Sidecars 與測試：更新 [`tuner/constants_snapshot.py`](../../tuner/constants_snapshot.py) 與 [`tuner/tunable_eval.py`](../../tuner/tunable_eval.py)；於 [`tests/test_wave3_improvements.py`](../../tests/test_wave3_improvements.py) 新增 **`TestWave3E1DynamicOptimism`**（3 項：飽和邊界與雙色對稱性、主評估注入與 KQK 特殊殘局豁免、1T/2T 搜後歸零冒煙測試）。

#### 3. 驗證與 Pre-Match 診斷數據（相對已同步 `E-2` `classical_old/` 基準）
* **單元測試**：21 個套件聯合批次 **`Ran 263 tests in 50.888s OK`**（僅單次重編 `classical/search.py`，其餘全程暖快取；無失敗／無跳過；依規範排除 `tests/test_vision_and_assistant.py` 與 `tests/test_search_param_sweep.py`）。
* **JIT Cache / 過載驗證**：`warm_import_s = 6.901s`、`warmup_s = 0.347s`、`warnings = 0`；`_search`、`quiescence_search`、`_lazy_smp_helper_loop_jit` 皆為 **`signatures=1, hits=1, misses=0, ir_unresolved=0`**、`nbc_unresolved_files=[]`；`numba.typeof(ctx) == search_context_type` 與 Python `optimism_mg`/`optimism_eg` 存取子驗證通過；`sync_classical_old.py --diff` 僅含 `constants.py` / `engine_types.py` / `evaluation.py` / `search.py` 預期差異。
* **中立 Stockfish D8 重播（`48×24 @ D13`, TT 保留，[`diagnostics/long_warm_bench.py`](../../diagnostics/long_warm_bench.py)）**：`Old (E-2) 90,350,392 (19.1s) → New (E-1) prod (18.2s)`：**`Total = -1.62%`（`gm=0.9817`, `gm_ply=0.9850`, `W/L=557/524`；Early `+1.19%`, Mid `-2.24%`, Late `-3.93%`）**；`16×24 @ 300k` `Old mean_d=16.26 (NPS 455,054) → New 16.38 (NPS 475,097 +4.4%)`，配對 **`Δd = +0.117 ± 0.126 ply`**。
* **完整 EPD 解題**：**`D12`**：Tactical `158/240 (21,192,389 n) → 163/240 (21,929,068 n, +3.48%)`、Fortress **`8/154 → 17/154`**（`+6.37%` 節點，解題倍增）；**`300k nodes`**：Tactical **`166/240 → 173/240`（`+7` 題**、`mean_d 15.62 → 15.56`, `NPS 417,167 → 442,375 +6.0%`）、Fortress **`8/154 → 13/154`（`+5` 題**、`mean_d 17.07 → 16.89`, `NPS -1.6%`）。（`variant_ab` 未改動歷史衰減或 `tune` 參數故依規略過；`E-1` 實效主要體現於實戰不等勢局拒和／挽和選擇，仍以實戰 SPRT 為最終仲裁。）
* **600 盤面 5 模組 HCE 診斷（[`report_classical_e1_20261204_012338.md`](../../tournament_analysis/diagnostics/report_classical_e1_20261204_012338.md)）**：`tactical_sacrifices` `Dev-Base total -4.37 cp`、`endgame_passed_pawns` `Dev-Base total +2.43 cp`、`general_balanced` `Dev-Base total +3.16 cp`；388 題 `bm` D6 **遺忘解法自 `102 → 92`（解出 `150 → 163` `+13` 題**、`never=136 → 133`）。

#### 4. Colab 實戰對戰與基準同步決議（❌ 於 4,338 局 / 2,169 對未達增益且顯著掉 NPS，依紀律回退 `REVERTED` 至 `Wave 3-11 E-2`）
* **實驗紀錄（[`tournament_colab_runner_se_multicut.ipynb`](../../tournament_colab_runner_se_multicut.ipynb)，`E-1` (`3c81c51`) vs `E-2` `classical_old` 基準）**：`NODES = 300000`、8 Workers、64 MB TT、`--sprt-elo0 0 --sprt-elo1 5`。
* **對戰結算（4,338 局 / 2,169 對換先）**：**`New 2175.5 - 2162.5 Old`（`768W 2815D 755L`，得分率 `50.15%`，和棋率 `64.89%`，淨勝 `+13` 局）**；執色 `持白 53.57% (W461 D1402 L306)` / `持黑 46.73% (W307 D1413 L449)`；前後半 `1,084 對 50.2% → 1,085 對 50.1%`。
* **五項式統計與 SPRT**：**`Pentanomial [0, 0.5, 1, 1.5, 2] = [68, 462, 1088, 491, 60]`**（`WW:60 | WD:290 | WL:111 | DW:201 | DD:931 | DL:270 | LW:46 | LD:192 | LL:68`），**`Penta Elo = +1.04 ± 6.01`**（`95% CI [-4.97, +7.05]`）、`nElo = +1.79 ± 10.34`、`Trinomial Elo = +1.04 ± 6.13`。多模型 Penta LLR：`[0, +10] = -4.21 H0 ❌`（`@459 對 / 918 局`）、`[0, +5] = -0.78 Cont`（`P(H1)=8.5%`，預估仍需 `9,335g`）、`[0, +3] = -0.15`、`[-3, +3] = +0.66`、`[-3, +1] = +0.87`、`[-5, 0] = +1.88`。
* **搜尋遙測**：`mean_d = 17.83 vs 17.85 (-0.02 ply)`、**`NPS = 272,609 vs 274,244 (-0.6%, Welch t = -4.591, p = 4.41e-6 [顯著下降])`**、`d=10..24` 同深度節點比 `0.988–1.003`。
* **失敗根因與處置決議**：`E-1` 屬新增 StructRef 欄位與搜尋/評估邏輯之投機型修改，實戰未能降低和棋率（`64.89%` 反高於 `E-2` `63.66%`）、出現雙輸高於雙勝（`LL=68 > WW=60`，推測缺少類似 SF19 `nnueComplexity` 的局面複雜度加權，純常數偏移偶爾將均勢／微劣局拉進冒險分枝），且造成顯著 `-0.6%` NPS 損耗。依紀律將 `constants.py`、`engine_types.py`、`evaluation.py`、`search.py`、`tuner/{constants_snapshot,tunable_eval}.py` 與 [`tests/test_wave3_improvements.py`](../../tests/test_wave3_improvements.py) 完整還原至 **`045865a`（`Wave 3-11 E-2`）**（`git diff 045865a` 零位元組差異、`sync_classical_old.py --diff` 邏輯完全一致），並於 [`CLASSICAL_ENGINE_AUDIT_20261122.md`](CLASSICAL_ENGINE_AUDIT_20261122.md#L257) **§六** 明確規劃後續升級路線圖供跨機接續。

---

## Wave 4：路線 A（純 NPS 優化 T-1 → T-2 → T-3，2026-12-04）

> **策略**：依 [`CLASSICAL_ENGINE_AUDIT_20261122.md`](CLASSICAL_ENGINE_AUDIT_20261122.md) §6 路線 A 逐階段實作，每階段嚴格先過單元測試、再過 **5 盤面 Perft depth 1–6**（`11,915,979,654` 節點零誤差）與 **成對交替 NPS 基準** 才進下一階段。`classical_old/` 基準目錄維持凍結未同步。

### 1. 各階段實作與門檻數據

| 階段 | 核心改動 | 5 盤面 Perft D6 | Wave2-20 D10×5（vs `classical_old`） | Diverse-30 D12×3（vs `classical_old`） | 階段間對比 |
| :---: | :--- | :---: | :---: | :---: | :--- |
| **`T-1`** | [`constants.py`](constants.py) 新增 `PST_PACKED`（6,144 B）、`PSQT_SCORE_INDEX=9`、`MATERIAL_TABLE_SIZE=8192`；[`fen_parser.py`](fen_parser.py) / [`board_operations.py`](board_operations.py) 增量維護打包雙 32-bit MG/EG PST（11 元組 `unmake_info`）；[`material.py`](material.py) 新增 `probe_material_table`（60-bit 計數 + `ew_sig`）；[`evaluation.py`](evaluation.py) 非王殘局 O(1) 位元檢查早退 + 查表評估（`search_context is None` 保留給 Tuner 路徑）；Sidecar 同步 [`tuner/constants_snapshot.py`](../../tuner/constants_snapshot.py) / [`tuner/tunable_eval.py`](../../tuner/tunable_eval.py) | `11,915,979,654` 節點 `26.154s`（`455.6M NPS`）**all_ok=True** | Weighted `588,511 → 605,673` (**`+2.92%`**)<br>MeanMed `594,845 → 613,229` (**`+3.09%`**)<br>合法局 0/49 節點差異 | Weighted `551,277 → 578,368` (**`+4.91%`**)<br>MeanMed `558,615 → 584,482` (**`+4.63%`**)<br>0/30 節點差異 | Baseline (`classical_old`) → T-1 |
| **`T-2`** | [`move_generator.py`](move_generator.py) 新增專用將軍解將產生器 `generate_evasions_buffer`、`generate_evasion_captures_buffer`、`generate_evasion_quiets_buffer` 與 O(1) `generate_legal_moves_buffer`；[`search.py`](search.py) QSearch 與主搜尋 `is_in_check` 分支接線使用（並讓 `main_checker_count_s` / `main_evasion_targets_s` 于將軍時無條件計算；`generate_evasions_buffer` 先產生王著法使 QSearch 同分打破平手順序略異，6,053 盤面 / 172 將軍盤面及 147 吃子／靜止分割與 Oracle 100% 集合等價、0 重複） | `11,915,979,654` 節點 `27.233s`（`437.5M NPS`）**all_ok=True** | Weighted `635,328 → 721,788` (**`+13.61%`**)<br>MeanMed `629,142 → 720,107` (**`+14.46%`**)<br>總節點 `778,957 → 773,677` | Weighted `658,048 → 696,241` (**`+5.80%`**)<br>MeanMed `712,899 → 757,039` (**`+6.19%`**) | vs T-1：Wave2-20 `+19.17%` / Diverse-30 `+20.38%` |
| **`T-3`** | [`move_generator.py`](move_generator.py) 將 `generate_pseudo_legal_moves_buffer` 與 `generate_pseudo_legal_quiets_buffer` 內之易位路徑攻擊檢查移除（僅保留易位權與空格位元掩碼，交由 `generate_legal_moves_buffer` 與 [`search.py`](search.py) 實際走步時驗證）；`is_move_pseudo_legal` 保持完整檢查守護 TT Deep Verify | `11,915,979,654` 節點 `30.730s`（`387.8M NPS`）**all_ok=True** | Weighted `573,640 → 640,679` (**`+11.69%`**)<br>MeanMed `581,348 → 646,534` (**`+11.21%`**)<br>（緊接 D6 溫降期兩側同降，交替比仍 `+11.69%`） | Weighted `679,961 → 754,202` (**`+10.92%`**)<br>MeanMed `757,122 → 838,289` (**`+10.72%`**)<br>`Open_*` / `Cst_2` 全面轉正（+5.5%~+20.3%） | vs T-2：Diverse-30 `+8.32%`（Weighted）/ `+10.73%`（MeanMed） |

### 2. 最終整合驗證（T-1 + T-2 + T-3）
* **單元測試**：新增 [`tests/test_route_a_nps.py`](../../tests/test_route_a_nps.py) 並與 12 個相關引擎／Tuner／搜尋契約套件合批執行：**`Ran 208 tests in 19.617s OK`**（Zobrist 獨立檢查 10/10 通過）。
* **JIT 快取與編譯品質**：冷靜重匯 `warm_import_s = 5.253s`、`warmup_s = 0.165s`（共 **`5.418s`**）；`_search`、`quiescence_search`、`_lazy_smp_helper_loop_jit`、`is_square_attacked`、`get_pinned_pieces` 皆維持 **`1` 過載**；`__pycache__/*.nbc` 掃描 **`0` `.numba.unresolved$`** 符號。
* **長序列診斷（`python -m diagnostics.long_warm_bench --games 48 --plies 24 --depth 13 --puzzle-depth 12 --nodes-limit 300000 --depth-games 16 --workers 12`）**：
  * `16×24 @ 300,000 n` 固定重播暖深度：`Old mean_d=16.09 (NPS 590,601) → New mean_d=16.06 med=16 (NPS 632,279, +7.1%)`（`Δd = -0.029 ± 0.155`）。
  * 完整 EPD 解題：
    * `@ D12`：Tactical `158/240 → 162/240`、Fortress `8/154 → 10/154`（`-0.54%` 節點）。
    * `@ 300k nodes`：Tactical `166/240 (NPS 580,095) → 173/240 (NPS 599,018, +3.3%)`、Fortress `8/154 (NPS 586,247) → 10/154 (NPS 643,109, +9.7%)`。
  * **處置決議**：於實戰驗證與審計確認不退步後正式接納，執行 `python tools/sync_classical_old.py --sync-code` 並補齊衍生常數表 `PST_PACKED` 至 [`classical_old/constants.py`](../classical_old/constants.py)（`--diff-constants` 與 `--diff-code` 完全一致），固化為 Wave 4-2 基準。

---

## Wave 4-2：`S-9c` 分色 `butterfly_history` + `S-9d` 單編譯消融決策（2026-12-04，已回退 `REVERTED`）

> **基準**：已同步 Route A（`T-1 + T-2 + T-3`）[`classical_old/`](../classical_old/)。

### 1. `S-9c`：分色 `butterfly_history[2, 64, 64] int16`（Bug #19）
* **設計與修改**：
  1. [`engine_types.py`](engine_types.py)：將 `SearchContext.butterfly_history` 由 `(64, 64) int32` 改為 `(2, 64, 64) int16`（維持 **16 KiB**、重用 `_sc_get_i16_3d`、`create_smp_helper_context` 同步更新，並對舊型別傳入保留安全回退）。
  2. [`search_heuristics.py`](search_heuristics.py)：`update_butterfly_history(butterfly_table, side, from_sq, to_sq, bonus)` 改以 `np.int32` 中間值計算重力公式避免 `int16` 乘法溢位；`update_quiet_stats_on_tt_hit`、`get_quiet_stat_score`、`get_quiet_ordering_score`、`get_quiet_stat_components` 與 `score_quiets` 統一依行棋色／`piece_type < 6` 索引 `side`（`get_lmr_stat_score` 保持不含 `butterfly_history` 契約）。
  3. [`search.py`](search.py)：最佳靜止步、fail-low 靜止步懲罰、對手前步 fail-low 獎勵（使用 `prev_piece < 6` 而非當前行棋方）、P4 影子診斷與 `_age_history_tables_jit`（3D `int16` 截斷衰減 `729/1024`）全面對齊分色索引。
  4. 呼叫端與診斷測試同步：[`main.py`](../../main.py)、[`tools/hist_diag_bench.py`](../../tools/hist_diag_bench.py)、[`tune_eval_match/inprocess_match.py`](../../tune_eval_match/inprocess_match.py)、[`diagnostics/long_warm_bench.py`](../../diagnostics/long_warm_bench.py)、[`diagnostics/variant_ab.py`](../../diagnostics/variant_ab.py)、[`tests/test_history.py`](../../tests/test_history.py) 與 [`tests/test_wave3_improvements.py`](../../tests/test_wave3_improvements.py)（新增 `TestWave4S9cColorButterflyHistory`）。
* **診斷結果（vs 已同步 Route A `classical_old/`）**：
  * **單向重播自偏澄清**：因本機未設 Stockfish 執行檔，`long_warm_bench` 預設走 `old-PV` 重播（`OLD-PV` `80.22M → 89.29M, +11.30%`），實測 `NEW-PV` 反向卻為 `85.66M → 73.27M (-14.46%)`；經核對 10,000 次隨機 `int16` 重力計算 100% 位元一致、FEN 16 在 `d=1..3` 零分歧、`d=4` 起於跨色格產生合理排序分支。
  * **對稱雙軌交叉重播（`OLD-PV` + `NEW-PV` 無偏合併）**：
    * **`48×24 @ D13`（TT 保留）**：`165,883,909 → 162,564,422`（**`-2.00%`** 總節點）。
    * **`16×24 @ 300k n`（`n = 768` plies）**：NPS `648,213 → 665,058`（`+2.6%`）與 `652,831 → 681,384`（`+4.4%`），`Δd = -0.122 ± 0.101`。
  * **完整 EPD 解題（`S-9c` vs Route A `classical_old`）**：
    * **`@ D12`**：Tactical `163/240 (21,662,883 n) → 159/240 (21,582,137 n, -0.37%)`；Fortress `10/154 (11,504,596 n) → 10/154 (12,306,306 n, +6.97%)`。
    * **`@ 300k n`**：Tactical **`171/240 → 175/240`（+4 題）**；Fortress `10/154 (17.08d) → 9/154 (17.15d, NPS +4.1%)`。

### 2. `S-9d`：深度縮放 `partial_insertion_sort_moves` / `GOOD_QUIET_THRESHOLD` 單編譯消融（❌ 駁回）
在 `S-9c` 上以單次編譯掃描鉤子共享 `classical_old` 中立軌跡（`48×24 @ D13`）與 240/154 EPD（D12 & 300k），結果均未達接納門檻（D13 `>= -1.5%` 且 300k / EPD 不退步）：

| 變體 | `sort_limit` / `good_thr` | `48×24 @ D13` vs `ctrl_s9c` | Stage B（300k `Δd` & EPD） | 處置 |
| :--- | :---: | :---: | :--- | :---: |
| `ctrl_s9c` | `-1200` / `-1200` | `89,292,709` (`+0.00%`, `gm=1.0000`) | `16.09d` / Tac `159@D12, 175@300k` / Fort `10@D12, 9@300k` | **保留** |
| `coupled_{300..1800}` | `-K*d` / `-K*d` | `+0.36% .. +3.21%`（全數膨脹） | — | ❌ 淘汰 |
| `floor2400_{1200..3560}` | `-K*d` / `-2400` | `+2.40% .. +6.53%`（全數膨脹） | — | ❌ 淘汰 |
| `sortonly_600` / `2000` | `-K*d` / `-1200` | `+2.34%` / `+2.80%` | — | ❌ 淘汰 |
| `sortonly_1200` | `-1200*d` / `-1200` | `88,614,478` (`-0.76%`, `gm=1.0100`, `gm_ply=1.0490`) | `16.14d (+0.047)` / Tac `163@D12, 175@300k` / Fort `11, 14` | ❌ 未達 `-1.5%` 且 `gm_ply` 劣於 1 |
| `sortonly_3560` | `-3560*d` / `-1200` | `88,062,275` (`-1.38%`, `gm=0.9959`, `gm_ply=1.0249`) | `16.13d (+0.042)` / Tac `155@D12 (-4), 172@300k (-3)` | ❌ 戰術雙退步且未達 `-1.5%` |

* **決議**：全面移除 `S-9d` 臨時掃描鉤子，僅保留純淨 **`S-9c`**。

### 3. 純淨 `S-9c` 實戰對抗驗證與回退決策（❌ 已回退 `REVERTED`）
* **單元測試（合入時）**：14 個相關套件聯合批次 **`Ran 218 tests in 26.608s OK`**（含 [`tests/test_history.py`](../../tests/test_history.py) 與 `TestWave4S9cColorButterflyHistory`）。
* **JIT 快取與潔淨度**：`warm_import_s = 5.494s`、`warmup_s = 0.173s`（共 **`5.667s`**）；`_search`、`quiescence_search`、`_lazy_smp_helper_loop_jit` 與 `_age_history_tables_jit` 皆為 **`1` 過載**、`__pycache__/*.nbc` 為 **`0` `.numba.unresolved$`**；確認無任何臨時掃描鉤子殘留。
* **Colab `300k nodes` 實戰對抗（[`tournament_colab_runner_se_multicut.ipynb`](../../tournament_colab_runner_se_multicut.ipynb)，1T / 64 MB TT / 8 concurrency，`SPRT[0, +5]` vs Route A [`classical_old/`](../classical_old/) `b464e47`）**：
  * 跑至 **106 局（53 對換先）**：**`New 45.0`（`15W 60D 31L`, 得分率 `42.5%`, `Elo = -52.8 ± 43.4`, `SPRT LLR = -0.59`）**，實戰早期表現大幅落後（`31L` vs `15W`；亦與預診斷 `16×24 @ 300k` 暖深度 `Δd = -0.122 ± 0.101`、`Tactical@D12` `163→159`、`Fortress@300k` `10→9` 趨勢吻合）。
* **回退處置**：依使用者指令完整回退 `S-9c`，恢復 `butterfly_history (64, 64) int32` 與原有呼叫介面（[`engine_types.py`](engine_types.py)、[`search.py`](search.py)、[`search_heuristics.py`](search_heuristics.py)、[`main.py`](../../main.py)、[`tools/hist_diag_bench.py`](../../tools/hist_diag_bench.py)、[`tune_eval_match/inprocess_match.py`](../../tune_eval_match/inprocess_match.py)、[`diagnostics/long_warm_bench.py`](../../diagnostics/long_warm_bench.py)、[`diagnostics/variant_ab.py`](../../diagnostics/variant_ab.py)、[`tests/test_history.py`](../../tests/test_history.py)、[`tests/test_wave3_improvements.py`](../../tests/test_wave3_improvements.py)）；**保留 Route A（`T-1 + T-2 + T-3`）**，使 [`classical/`](.) 與 [`classical_old/`](../classical_old/) 維持 100% 一致基準。

---

## Wave 4-3：`Route C-1` Lazy SMP `SharedHistories`（✅ 已接納並同步）＋ `Route C-2` SF19 二輪審計與零重編 `ctx.tune` 掃描（2026-12-04）

> **基準與處置**：由 Commit `43eccc1`（已回退 `S-9c` 並保留 Route A `T-1 + T-2 + T-3`）出發；經使用者核准接納 Track 1（`Route C-1` `SharedHistories`），已執行 `python tools/sync_classical_old.py --sync-code` 同步 [`classical_old/`](../classical_old/) 作為 Wave C-1 對照基準。

### 1. `Route C-1`：SF19 對齊 `SharedHistories` 與單次老化競爭修復
* **修改檔案**：
  1. [`engine_types.py`](engine_types.py)：[`create_smp_helper_context`](engine_types.py#L912) 以 `np.frombuffer(arr.data, dtype=np.int16).reshape(arr.shape)` 零拷貝共享 6 張 SF19 `SharedHistories`（`pawn_history` 12.00 MiB、`continuation_history` 5.625 MiB、`pawn_correction_history`、`minor_correction_history`、`non_pawn_correction_history_white`、`non_pawn_correction_history_black` 共 **`18,612,224` bytes = `17.75 MiB / Helper`**），保留各自獨立 `NRT_MemInfo` 標頭，並維持 `continuation_correction_history`、`history_table`、`butterfly_history`、`capture_history`、`low_ply_history` 執行緒私有；[`reset_search_context`](engine_types.py#L986) 新增 `reset_shared=True` 預設參數。
  2. [`search.py`](search.py)：新增 [`_age_helper_private_histories_jit`](search.py#L4314) 供 [`_prepare_search_context_jit`](search.py#L4352) 僅衰減 Helper 私有歷史，使共享 `pawn_history` 僅由 Thread 0 單線程呼叫 `_age_history_tables_jit` 衰減一次（消除與主執行緒併發競爭及 `÷2^N` 過度衰減，並保留 `tests/test_wave3_improvements.py` 源碼切片契約）；[`_reset_cached_helper_contexts`](search.py#L4682) 改傳 `reset_shared=False`；[`_get_or_create_helper_contexts`](search.py#L4701) 新增 `_helper_shares_main_buffers` 檢查 6 張共享表指標一致。
  3. [`tests/test_lazy_smp.py`](../../tests/test_lazy_smp.py)：更新 `test_create_smp_helper_context_shares_tt_and_stop_flag_via_frombuffer` 分別驗證 6 張共享表位址一致／寫入互通與其餘私有表隔離，並新增 `test_shared_histories_no_helper_double_aging_and_reset_shared_flag`（驗證 4T 實搜未訪問 `pawn_history[777, 11, 0]` 嚴格 `1000 → 500` 僅衰減一次）。
* **測試與 JIT 快取驗證**：
  * 單批次單元測試（`test_lazy_smp`、`test_wave1c_fixes`、`test_wave3_improvements`、`test_history`、`test_route_a_nps`、`test_sync_classical_old`、`test_sync_constants_snapshot`）：**`Ran 73 tests in 37.305s OK`**。
  * 暖重匯與編譯品質：`warm_import_s = 8.221s`，`_search` / `quiescence_search` / `_lazy_smp_helper_loop_jit` 皆 **`1` 過載**，`275` 個 `.nbc` 檔掃描 **`0` `.numba.unresolved$`**。
* **本機 1T–8T 擴展基準（64 MB TT，Startpos / Kiwipete / Middlegame / Endgame 共 4 局面）**：

| 執行緒數 | Fixed Movetime `1500 ms`（總節點 / 耗時 / 綜合 NPS / 加速比 / 殘局 NPS / 平均深度） | Fixed Depth `12`（總節點 / 耗時 / TTD 加速 / 綜合 NPS / NPS 加速） |
| :---: | :--- | :--- |
| **1T** | `1,735,523` / `3.924s` / `442,308` (`1.00x`) / `722,349` / `16.00d` | `362,530` / `0.928s` (`1.00x`) / `390,486` (`1.00x`) |
| **2T** | `3,546,664` / `4.055s` / `874,588` (`1.98x`) / `1,493,770` / `17.00d` | `423,374` / `0.539s` (`1.72x`) / `785,710` (`2.01x`) |
| **4T** | `7,782,523` / `3.760s` / `2,069,627` (`4.68x`) / `3,622,656` / `17.75d` | `843,591` / `0.526s` (`1.77x`) / `1,604,760` (`4.11x`) |
| **8T** | `12,152,752` / `3.267s` / `3,719,375` (**`8.41x`**) / `5,905,002` / **`18.25d (+2.25)`** | `1,316,818` / `0.477s` (**`1.95x`**) / `2,760,066` (`7.07x`) |

* **Colab 4T 實戰驗證（Commit `71f71a5` vs Route A `classical_old/`，`4T vs 4T`, `--time 500 --concurrency 2 --tt-mb 64`，AMD EPYC 7B12 8 vCPU，session 時限斷線前完成 `567` 對 / `1,134` 局）**：
  * **總戰績**：**`204W 768D 162L`**（`588.0 / 1134 = 51.85%`，淨勝 **`+42` 局**，和棋率 `67.7%`）；執白 `54.85%` / 執黑 `48.85%`；前半 `52.56%` → 後半 `51.14%`（四分位 `[50.89, 54.08, 51.24, 51.22]`）。
  * **Pentanomial**：`[10, 110, 297, 128, 22]`（`WW:LL = 22:10`, `WD:LD = 128:110`；九宮格 `DD:265, DL:67, DW:46, LD:43, LL:10, LW:14, WD:82, WL:18, WW:22`）。
  * **相對 Elo**：**`+12.87 ± 11.46 Elo`**（**`95% CI [+1.43, +24.35]`**，嚴格大於 0）。
  * **多模型 SPRT LLR**（門檻 `[-2.944, +2.944]`）：`[0, +5] = +1.522`、`[0, +10] = +2.310`、`[-5, 0] = +2.256`、`[-3, +3] = +2.266`。
  * **結論**：4T 實戰顯著正收益，無需重跑，維持已同步至 [`classical_old/`](../classical_old/)（`4fa85ac`）之基準地位。

### 2. `Route C-2`：SF19 二輪審計與零重編 `ctx.tune` 初篩（保留原參數待單軸開波）
在不觸動程式碼常數下於暖快取掃描 9 組 `SearchContext.tune` 候選（詳細 10 項結構清單見 [`CLASSICAL_ENGINE_AUDIT_20261122.md`](CLASSICAL_ENGINE_AUDIT_20261122.md) §七）：

| 變體 | `warm_24x12@D11`（vs `ctrl-PV`） | `Tac@D11 (240)` | `Frt@D11 (154)` |
| :--- | :---: | :---: | :---: |
| `ctrl`（現行生產預設） | `8,001,135` (`+0.00%`, `gm_ply=1.0000`) | `156` (`13,916,431`) | `13` (`7,677,389`) |
| **`T-A1_rfp150_b661`**（`RFP_MULT=150, BLEND_BETA=661`） | `8,390,466` (`+4.87%`, `gm_ply=1.0467`) | **`161`** (`13,148,623`) | **`14`** (`7,370,215`) |
| `T-A2_rfp_b661` | `9,195,979` (`+14.93%`, `gm_ply=1.1209`) | `159` (`13,824,273`) | `9` (`7,701,515`) |
| `T-B1_lmr_cut2600_mc45` | `9,228,589` (`+15.34%`, `gm_ply=1.1269`) | `156` (`15,292,660`) | `7` (`8,931,336`) |
| `T-B2_lmr_hist280` | `9,095,917` (`+13.68%`, `gm_ply=1.0930`) | `153` (`14,163,195`) | `11` (`7,594,081`) |
| `T-C1_malus1400_d921` | `8,639,925` (`+7.98%`, `gm_ply=1.0839`) | `149` (`14,015,633`) | `9` (`7,578,086`) |
| `T-D1_probcut_style1` | `9,327,434` (`+16.58%`, `gm_ply=1.1195`) | `154` (`13,689,739`) | `12` (`7,643,501`) |
| `T-E1_killer50k_cnt30k` | `8,939,100` (`+11.72%`, `gm_ply=1.0805`) | `153` (`12,886,205`) | `9` (`7,334,591`) |
| `T-E2_killer0_cnt0` | `8,975,606` (`+12.18%`, `gm_ply=1.0997`) | `145` (`13,850,589`) | `12` (`7,343,102`) |
| `T-F1_lmr_relief512` | `8,935,020` (`+11.67%`, `gm_ply=1.0511`) | `153` (`13,732,025`) | `12` (`8,041,707`) |

* **結論**：僅 **`T-A1`** 在 `Tactical (+5)` 與 `Fortress (+1)` 同時增解並降低節點；`Route C-1`（`SharedHistories`）已接納並同步至 [`classical_old/`](../classical_old/)，緊接著依 §七順序推進 **Wave C-1**。

---

## Wave 4-4：`Wave C-1` `_search` 入口 `depth <= 0` 快退 ＋ QS Cuckoo 重複 ＋ 死分支清理 ＋ `_value_from_tt` 補齊（2026-12-04，✅ 已接納並同步）

> **對照與處置**：由 Commit `4fa85ac`（`SharedHistories`）出發；實戰表現良好且獲使用者核准接納，已執行 `python tools/sync_classical_old.py --sync-code` 同步 [`classical_old/`](../classical_old/) 作為 Wave C-2 對照基準。

### 1. 修改內容
1. **前置 `depth <= 0` 快退（[`search.py`](search.py) `_search` 入口）**：
   * 在 `_search` 入口（`nodes_searched += 1`、MDP、重複檢查、TT Probe 與 `_is_in_check_jit` 之前）加入 `if depth <= 0 and ply > 0:`，直接清空 `pv_table[ply, ply]` 並轉入 `quiescence_search`，回傳 `(eval_score, NO_MOVE, 0, q_nodes, 0)`；移除原本 `is_currently_in_check` 之後的重複 `if depth <= 0:` 分支，同時修復過去 `_search` 與 `quiescence_search` 對同一葉節點雙重計數（double counting）的問題。
2. **QSearch Cuckoo 即將重複偵測（[`search.py`](search.py) `quiescence_search`）**：
   * 對齊 SF19 `search.cpp:1662`，於 50 步／不足子力檢查之後、TT Probe 之前，加入 `ply > 0 and alpha < 0 and halfmove_clock_qs >= 3` 的 `_has_upcoming_repetition_jit` 和棋收斂檢查。
3. **移除 5 處 `S-6a` 後不可達的 `static_eval_is_full` 死分支（[`search.py`](search.py)）**：
   * 清除 PR-C、Razoring、RFP、NMP 與 Quiet FP 內部 5 段冗餘 `if not static_eval_is_full: compute_full_corrected_static_eval(...)` 區塊縮減 LLVM IR；保留 `def compute_full_corrected_static_eval`、TT Probe `static_eval_is_full = True` 及 Correction History 區段，維持既有單元測試契約完整。
4. **補齊 4 處 `_value_from_tt(tt_score_raw, ply, halfmove_clock)`（[`search.py`](search.py)）**：
   * 將 Dissonance、ProbCut TT Defense、Singular Extensions 與 LMR `tt_pv` 4 處手動 `MATE_IN_MAX_PLY` 距離換算統一替換為 `_value_from_tt`，確保高 50 步半步鐘情境下一致的不可達將死分降級。
5. **單元測試（[`tests/test_wave3_improvements.py`](../../tests/test_wave3_improvements.py)）**：新增 `TestWave4C1SearchEntryAndHygiene`（含源碼契約檢查、`depth=0, ply=1` 無雙重計數驗證、QS 即將重複截斷與 1T/2T 實搜煙霧測試）。

### 2. 驗證與診斷數據
* **單元測試（9 套件聯合批次）**：**`Ran 125 tests in 8.738s OK`**（含 `test_wave1a/1b/1c_fixes`、`test_wave3_improvements`、`test_lazy_smp`、`test_history`、`test_route_a_nps`、`test_sync_classical_old`、`test_sync_constants_snapshot`）。
* **JIT 快取與潔淨度**：`warm_import_s = 8.458s`；`_search`、`quiescence_search` 與 `_lazy_smp_helper_loop_jit` 各 **`1` 過載**；`282` 個 `__pycache__/*.nbc` 檔掃描 **`0` `.numba.unresolved$`**。
* **長序列預診斷（`python -m diagnostics.long_warm_bench --games 48 --plies 24 --depth 13 --puzzle-depth 12 --nodes-limit 300000 --depth-games 16 --workers 12`，vs 已同步 `SharedHistories` `classical_old/`）**：
  * **`48×24 @ D13`（中立 SF-D8 重播，保留 TT）**：`88,650,696 nodes (40.8s)` → **總耗時 `37.1s`（`-9.1%` 實測牆鐘時間 / Time-to-Depth 提速 `+10.0%`）**；回報節點 **`-17.63%`**（`gm=0.8361`, `gm_ply=0.8373`, `W/L=695/397`; `Early=-17.89%`, `Mid=-16.02%`, `Late=-18.94%`）。
  * **`16×24 @ 300k n`（固定重播，`n = 384` plies）**：`Old mean_d = 16.29 (med 16, NPS 216,697)` → `New mean_d = 16.90 (med 17, NPS 184,368, -14.9%)`（**`paired Δd = +0.612 ± 0.134`**）。
    * *節點計數差異說明*：Wave C-1 消除 `depth <= 0` 葉節點在 `_search` 與 `quiescence_search` 之間的雙重計數，使相同真實搜尋樹回報節點數減少約 18%，因此在名目 `300k` 固定節點下實質可多推進 `+0.612 ply`、且名目 `回報節點 / 耗時` 會看似 `-14.9%`，實測等深度牆鐘耗時其實快 **`9.1%`**（`40.8s → 37.1s`）。
  * **完整 EPD 解題**：
    * **`@ D12`**：Tactical `163/240 (21,662,883 n) → 160/240 (17,543,493 n, -19.02%)`；Fortress `10/154 (11,504,596 n) → 9/154 (9,500,013 n, -17.42%)`。跨全集 394 題逐題成對統計為 **`25L / 21G`（McNemar `p = 0.66`，統計持平雜訊）**。
    * **`@ 300k n`**：Tactical `171/240 (15.57d) → 169/240 (16.19d, Δd=+0.62)`；Fortress `10/154 (17.08d) → 8/154 (17.70d, Δd=+0.62)`。
* **Colab 2T 實戰驗證（Commit `17b2bf6` vs 已同步 `SharedHistories` `classical_old/`，`2T vs 2T`, `--time 500 --concurrency 4 --tt-mb 64`，AMD EPYC 7B12 8 vCPU，session 時限斷線前完成 `674` 對 / `1,348` 局）**：
  * **總戰績**：**`273W 807D 268L`**（`676.5 / 1348 = 50.19%`，淨勝 `+5` 局，和棋率 `59.9%`）；執白 `53.56%` / 執黑 `46.81%`；前半 `49.70%` → 後半 `50.67%`（四分位 `[51.34, 47.92, 49.85, 51.62]`）。
  * **Pentanomial**：`[26, 159, 297, 168, 24]`（`WW:LL = 24:26`, `WD:LD = 168:159`；九宮格 `DD:240, DL:88, DW:60, LD:71, LL:26, LW:22, WD:108, WL:35, WW:24`）。
  * **相對 Elo**：**`+1.29 ± 11.60 Elo`**（`95% CI [-10.31, +12.89]`）。
  * **多模型 SPRT LLR**（門檻 `[-2.944, +2.944]`）：`[0, +5] = -0.173`、`[0, +10] = -1.059`、`[-5, 0] = +0.541`、`[-3, +3] = +0.221`。
  * **處置**：經 `--time 500` 等時實戰確認無任何退化訊號（非退化 `[-5, 0]` 與對稱 `[-3, +3]` 皆偏正且牆鐘提速 `+10.0%`），維持已接納並同步至 [`classical_old/`](../classical_old/)（`04ea893`）作為 **Wave C-2** 基線，無需回退或重跑（注意：後續跨版比較實測 NPS 時須留意舊版 `4fa85ac` 含 `depth <= 0` 葉節點雙重計數）。

---

## Wave 4-5：`Wave C-2` Correction History（分色 `pawn`/`minor` ＋ `NO_MOVE_DIV=7`）（2026-12-04 ～ 12-05，✅ 已接納並同步）

> **對照基準**：Commit `04ea893`（已同步 Wave C-1 與 `SharedHistories` 之 [`classical_old/`](../classical_old/)）；Colab `300k nodes` 實戰 4,066 局（2,033 對）通過 **`SPRT[-5, 0] = +3.829 H1 ✅`**（`+4.19 ± 5.79 Elo`），已接納並同步 [`classical_old/`](../classical_old/)。

### 1. 初版 C-2（Commit `75d686e`：`UPDATE_DEPTH=1` ＋ 共享 `16,384` 半桶分色 `8,192`/色）
* **初版改動**：`CORRECTION_HISTORY_UPDATE_DEPTH = 1`、`CORRECTION_COLOR_MASK = 8191` / `SHIFT = 13`（每色 `8,192` 桶）、`CORRECTION_BONUS_NO_MOVE_DIV = 7`；單元測試 `127/127 OK`。
* **本機 `long_warm_bench`**：`48×24 @ D13` `Total = -0.84%`（`Early = +6.25%` 偏膨脹、`Mid = -2.83%`、`Late = -6.02%`）；`16×24 @ 300k n` `paired Δd = -0.076 ± 0.133`；EPD `@ 300k` 戰術 `169→170 (+1)`、要塞 `8→12 (+4)`。
* **Colab 斷線對戰（Commit `75d686e` vs `classical_old/`，`1T × conc=8 --nodes 300000 --tt-mb 64 --sprt-elo0 0 --sprt-elo1 5`，斷線前完成 `333` 對 / `666` 局）**：
  * **總戰績**：`116W 430D 120L`（`331.0 / 666 = 49.70%`），Penta `[6, 87, 151, 83, 6]`（`WW:LL = 6:6`），**`-2.09 ± 15.10 Elo`（`95% CI [-17.20, +13.01]`）**；前半 `47.44%` → 後半 `51.95%`（四分位 `[46.08, 48.80, 49.40, 54.46]`）。
  * **SPRT LLR**（門檻 `[-2.944, +2.944]`）：`[0, +5] = -0.387`、`[0, +10] = -1.194`、`[-5, 0] = +0.035`、`[-3, +3] = -0.211`（樣本不足未定案，暴露 `8,192`/色碰撞翻倍＋`depth 1..3` 淺層雜訊）。

### 2. 修訂版 C-2（每色完整 `16,384` 桶 `CORRECTION_COLOR_SIZE=32768` ＋ 維持 `CORRECTION_HISTORY_UPDATE_DEPTH=4`）
1. **擴容分色桶數與還原更新深度（[`constants.py`](constants.py#L791-L802)、[`tuner/constants_snapshot.py`](../../tuner/constants_snapshot.py)）**：
   * 新增 `CORRECTION_COLOR_SIZE = 32768`（`64 KiB`/表，雙色共 `128 KiB`），調整 `CORRECTION_COLOR_MASK = 16383`、`CORRECTION_COLOR_SHIFT = 14`，讓白方（`0..16383`）與黑方（`16384..32767`）各自擁有完整 **`16,384` 桶**（與 `non_pawn_correction_history_white/black` 一致）。
   * 將 `CORRECTION_HISTORY_UPDATE_DEPTH` 恢復為 **`4`** 排除 `depth 1..3` 淺層雜訊；保留 `CORRECTION_BONUS_NO_MOVE_DIV = 7` 與完整 side-relative 讀寫。
2. **向下相容擴容與呼叫端對齊（[`engine_types.py`](engine_types.py)、[`search.py`](search.py)、[`main.py`](main.py)、[`tools/match_core.py`](../../tools/match_core.py)）**：
   * [`SearchContext`](engine_types.py#L676) 新增長度保護：若舊版測試／腳本傳入 `< 32768` 長度的 `pawn_correction_history` / `minor_correction_history` 自動擴容至 `CORRECTION_COLOR_SIZE`，不變動 StructRef 欄位簽名與 ABI；同步更新 `main.py`、`warmup_search_jit`、`tools/match_core.py`（依 `self.constants.CORRECTION_COLOR_SIZE` 兼容 `classical` 32K 與 `classical_old` 16K）、`diagnostics/*` 與測試案例。
3. **單元測試與 JIT 快取驗證（[`tests/test_wave3_improvements.py`](../../tests/test_wave3_improvements.py)）**：
   * 更新 `TestWave4C2CorrectionHistory`（驗證 `UPDATE_DEPTH=4`、`CORRECTION_COLOR_SIZE=32768 / MASK=16383 / SHIFT=14`、舊版 16K 輸入自動擴容、`depth=3` 不寫入與 `depth=6` 寫滿雙色兩半區及 2T SMP 煙霧）。
   * 11 套件聯合批次（含冷啟動重編）：**`Ran 160 tests in 26.124s OK`**（總耗時 `6m21s`）；暖重匯 `warm_import_s = 6.648s`，`_search` / `quiescence_search` / `_lazy_smp_helper_loop_jit` 各 **`1` 過載**，`269` 個 `.nbc` 檔 **`0` `.numba.unresolved$`**。
4. **修訂版 `long_warm_bench`（vs 已同步 Wave C-1 `classical_old/`）**：
   * **`48×24 @ D13`（保留 TT）**：**`Total = -3.05%`**, `gm = 0.9731`, `gm_ply = 0.9877`, `W/L = 552/529`（`Early = +0.09%`, `Mid = -2.82%`, **`Late = -6.45%`** — 徹底消除初版 `Early +6.25%` 膨脹並進一步加深省節點）。
   * **`16×24 @ 300k n`（固定重播，`n = 384` plies）**：`Old mean_d = 16.90 (NPS 377,377)` → **`New mean_d = 17.09 (NPS 395,313, +4.8%)`**（**`paired Δd = +0.188 ± 0.135`**，統計顯著深度提升）。
   * **完整 EPD 解題**：
     * **`@ D12`**：Tactical **`160/240 → 161/240`（+1）**、Fortress **`9/154 → 12/154`（+3）**。
     * **`@ 300k n`**：Tactical **`169/240 → 176/240`（+7）**、Fortress **`8/154 → 13/154`（+5）**（雙項合計 `177 → 189`, **`+12` 題**）。
   * **Colab `300k nodes` 終局實戰統計（Commit `2b32f32` vs Wave C-1 `classical_old/`，`1T × conc=8 --nodes 300000 --tt-mb 64`，[`tournament_colab_runner_se_multicut.ipynb`](../../tournament_colab_runner_se_multicut.ipynb)，共 `2,033` 對 / `4,066` 局）**：
     * **總戰績**：**`672W 2771D 623L`**（`2057.5 / 4066 = 50.60%`，淨勝 **`+49` 局**，和棋率 `68.2%`）；執白 `53.81%` / 執黑 `47.39%`；前半 `50.05%` → 後半 **`51.16%`**（四分位 `[50.10, 50.00, 50.54, 51.77]`）。
     * **Pentanomial**：`[39, 410, 1094, 443, 47]`（`WW:LL = 47:39`, `WD:LD = 443:410`；九宮格 `DD:959, DL:258, DW:181, LD:152, LL:39, LW:49, WD:262, WL:86, WW:47`）。
     * **相對 Elo**：**`+4.19 ± 5.79 Elo`**（`95% CI [-1.60, +9.98]`）。
     * **多模型 SPRT LLR**（門檻 `[-2.944, +2.944]`）：**`[-5, 0] = +3.829`（H1 Accepted ✅）**、`[-3, +3] = +2.877`、`[0, +5] = +0.966`、`[0, +10] = -0.929`。
   * **處置**：以 `[-5, 0] H1`（`+3.829`）與 `+49` 淨勝確認正收益並無任何退化，正式接納並同步 [`classical_old/`](../classical_old/)（`2b32f32` → `d08b3ad`）。

---

## Wave 4-6：`Wave C-3` 移除 `low_material_pruning_guard` ＋ `side_non_pawn_count > 0` 門控 ＋ 最後單子逼和犧牲 SEE 防護（2026-12-05 ～ 12-06，✅ 已接納並同步）

> **對照基準**：Commit `2b32f32`（已同步 Wave C-2 之 [`classical_old/`](../classical_old/)）；Colab `500 ms` 2T 實戰 **5,748 局**通過 **`SPRT[-5, 0] = +3.66 H1 ✅`**（`+3.20 ± 5.47 Elo`，實戰 `+0.44 ply` / 長殘局 `53.4%–53.6%`），經使用者核准已執行 `python tools/sync_classical_old.py --sync-code` 同步 [`classical_old/`](../classical_old/) 作為後續 **Wave C-4** 對照基準。

### 1. 修改內容
1. **移除 `total_piece_count` 與 `low_material_pruning_guard`（`total_piece_count <= 7` 全關殘局剪枝）**：
   * 刪除 [`constants.py`](constants.py) 中未再使用的 `LOW_MATERIAL_PRUNING_PIECE_COUNT = 7`（並同步 [`tuner/constants_snapshot.py`](../../tuner/constants_snapshot.py)）。
   * 於 [`search.py`](search.py) 移除 Step 8（Razoring）、Step 9（RFP）、Step 14 Capture Futility、P1 Quiet SEE 預檢與 Step 14 Quiet 剪枝（LMP / History / FP / Quiet SEE）之 `not low_material_pruning_guard` 閘門，讓 `KRPPvKR`、`KBNvKR` 等 `<= 7` 子含非兵棋殘局恢復正常淺層與節點剪枝（對齊 SF19 `search.cpp:991, 996`）。
2. **Step 14/15 外層 `side_non_pawn_count > 0` 守衛（[`search.py`](search.py)）**：
   * 對齊 SF19 `search.cpp:1166`（`!rootNode && pos.non_pawn_material(us) && !is_loss(bestValue)`），在 Step 14 淺層移動迴圈外層加上 `side_non_pawn_count > 0`，保護己方無非兵棋之純兵殘局（`K+P`）免於 Capture Futility / Capture SEE / LMP / History / FP / Quiet SEE 誤剪迫移陷阱。
3. **最後非兵單子逼和犧牲 SEE 防護（[`search.py`](search.py) `_is_stalemate_last_piece_sac`）**：
   * 新增 `@numba.njit(..., inline='always')` [`_is_stalemate_last_piece_sac`](search.py)（對應 SF19 `search.cpp:1193` `alpha >= VALUE_DRAW || pos.non_pawn_material(us) != PieceValue[movedPiece]`）：當 `alpha < 0`、`side_non_pawn_count == 1` 且著法棋子（`piece_type % 6`）為唯一剩餘非兵棋（`KNIGHT..QUEEN`）時，保護 Capture SEE 與 Quiet-Check SEE 不剪除逼和棄子著法。
4. **單元測試（[`tests/test_wave3_improvements.py`](../../tests/test_wave3_improvements.py)）**：新增 `TestWave4C3EndgamePruningAndStalemateSee`（驗證源碼契約、`_is_stalemate_last_piece_sac` 雙色真值表、`8/8/8/8/1q1p4/p1kp4/P1b1R3/K7 w - - 0 1` `Re2xc2+` SEE `-200` 棄車強制逼和 `score == 0`、6 子 `KRPPvKR` 啟用 RFP，以及純兵殘局 `2T` SMP 煙霧）。

### 2. 驗證與診斷數據
* **單元測試（11 套件聯合批次）**：**`Ran 162 tests in 16.557s OK`**（含冷啟動重編總耗時 `5m43s`）。
* **JIT 快取與潔淨度**：`warm_import_s = 7.181s`；`_search`、`quiescence_search` 與 `_lazy_smp_helper_loop_jit` 各 **`1` 過載**；`292` 個 `.nbc` 檔掃描 **`0` `.numba.unresolved$`**。
* **長序列預診斷（`python -m diagnostics.long_warm_bench --games 48 --plies 24 --depth 13 --puzzle-depth 12 --nodes-limit 300000 --depth-games 16 --workers 12`，vs 已同步 Wave C-2 `classical_old/`）**：
  * **`48×24 @ D13`（保留 TT）**：`70,797,779 nodes (18.7s)` → **`Total = -2.24%`（`17.1s`, `-8.6%` 時間）**、`gm = 0.9774`、`gm_ply = 0.9665`（`Early = -1.63%`, `Mid = -1.33%`, **`Late = -3.87%`** 殘局收斂顯著加速）。
  * **`16×24 @ 300k n`（固定重播，`n = 384` plies）**：`Old mean_d = 17.09 (NPS 386,183)` → **`New mean_d = 17.13 (NPS 397,817, +3.0%)`**（`paired Δd = +0.044 ± 0.088`）。
  * **完整 EPD 解題**：
    * **`@ D12`**：Tactical `161/240 (17.62M) → 160/240 (17.32M, -1.69%)`；Fortress `12/154 (9.56M) → 9/154 (9.40M, -1.75%)`。
    * **`@ 300k n`**：Tactical **`176/240 → 176/240`（`mean_d 16.17 → 16.25`, `NPS +2.5%`）**；Fortress `13/154 → 9/154`（`mean_d 17.78 → 17.94`, `NPS +5.1%`；逐題成對 `Both=6, Gained=3, Lost=7`，僅 1 題 `idx 2` 屬 7 子 `Bg4` 非將軍安靜棄子，其餘 6 題 `Lost` 與全部 3 題 `Gained` 均為 `10..21` 子樹內雜訊波動，McNemar `p = 0.34`）。
  * **Colab 2T 實戰驗證（Commit `d08b3ad` vs Wave C-2 `classical_old/`，`2T vs 2T, --time 500 --concurrency 4 --tt-mb 64`，[`tournament_colab_runner_se_multicut copy 8.ipynb`](../../tournament_colab_runner_se_multicut%20copy%208.ipynb)，完整 `2,874` 對 / `5,748` 局）**：
    * **總戰績**：**`1117W - 3567D - 1064L`**（得分率 **`50.46%`**，淨勝 **`+53` 局**，和棋率 `62.06%`）；執白 `52.31%`（`600W-1807D-467L`）/ 執黑 `48.61%`（`517W-1760D-597L`）；前 2,872 對前／後半穩定（`50.3% → 50.6%`）。
    * **Pentanomial**：`[93, 647, 1361, 660, 113]`（`WW:LL = 113:93`, `WD:LD = 660:647`；九宮格 `WW:113 | WD:354 | WL:133 | DW:306 | DD:1130 | DL:371 | LW:98 | LD:276 | LL:93`）。
    * **相對 Elo**：**`+3.20 ± 5.47 Elo`**（`95% CI [-2.26, +8.67]`, `nElo = +5.26 ± 8.98`）。
    * **多模型 SPRT LLR**（門檻 `[-2.944, +2.944]`）：**`[-5, 0] = +3.66`（H1 Accepted @ 2,205 對 / 4,410 局 ✅）**、`[-3, +3] = +2.47`、`[-3, +1] = +2.16`、`[-1.75, +0.25] = +1.02`、`[0, +3] = +0.66`、`[0, +5] = +0.45`、`[0, +10] = -2.31`（於 `5,442` 局曾觸 `[0, 10]` `H0`）。
    * **殘局與搜尋實測（5,744 局完整 PGN `parse_search_stats.py`）**：
      * 長殘局對局表現：`long (51–80 步) = 53.4% (578W-1011D-441L)`、`very_long (>80 步) = 53.6% (72W-302D-42L)`（`medium 26–50 步` 為 `48.0%`，優勢確實集中兌現於長殘局）。
      * 搜尋深度：**`16.77 vs 16.33`（`+0.44 ply`**, `p = 0.0000e+00`, `med 16 vs 15`, `depth >= 14: 82.3% vs 81.5%`, `21–39 ply: 13.7% vs 10.0%`）。
      * 實戰 NPS：**`352,269 vs 345,356`（`+2.0%`**, `p = 3.43e-111`）；同深度節點比在 `d=10..18` 全面低於 `1.0`（`0.717..0.996`），省下的節點有效轉化為更深搜尋。
  * **處置**：通過 `[-5, 0] H1`（`+3.66`）、淨勝 `+53` 局並於實戰兌現 `+0.44 ply` 與長殘局 `53.4%–53.6%` 勝率，已接納並同步至 [`classical_old/`](../classical_old/) 作為 **Wave C-4** 基線。

---

## Wave 4-7：`Wave C-4` `score_quiets` `threatByLesser` 排序 ＋ Bug #23 / `priorCapture` Fail-Low 獎勵 ＋ `low_ply_history` 縮容與 TT 更新（2026-12-06）

> **對照基準**：Commit `1e1b215`（已同步 Wave C-3 之 [`classical_old/`](../classical_old/)）；`classical_old/` **尚未同步** Wave C-4，待 Colab 實戰 SPRT 驗收。

### 1. 修改內容
1. **`score_quiets` 加入 `threatByLesser` 威脅逃離／送吃排序（[`search_heuristics.py`](search_heuristics.py)、[`constants.py`](constants.py)）**：
   * 新增 `_compute_threat_by_lesser_masks(piece_bbs, side_to_move, all_occ)`（按我方是否存在 `N/B/R/Q` 惰性展開敵兵、馬象、車攻防位元板，零不必要 Magic 查表）。
   * 於 `score_quiets` 尾端對齊 SF19 `movepick.cpp:244`（`QUIET_THREAT_BY_LESSER_MULT = 45`，將 SF19 `20 × SF_PieceValue` 等比換算至 `MG_MATERIAL_VALUES` 與 `CHECK_BONUS = 20000` 尺度），加分獎勵脫離低階棋子威脅、減分將走入低階威脅的盲動推至 `STAGE_BAD_QUIETS`。
2. **修復 Bug #23 與補齊 `priorCapture` Fail-Low 獎勵（[`engine_types.py`](engine_types.py)、[`search.py`](search.py)、[`main.py`](main.py)、[`tools/match_core.py`](../../tools/match_core.py)）**：
   * 於 `SearchContext` 新增 `captured_piece_stack`（128 B `int8[MAX_PLY]`，於 Null Move 重置為 `-1`、一般著法寫入 `unmake_info[1] % 6`，不更動任何外部建構子簽名與呼叫端）。
   * 解除 `_search` Fail-Low 對手著法獎勵中 `history_table`、`butterfly_history` 與 5 層 `continuation_history` 對推進步的非兵棋限制（Bug #23，僅 `pawn_history` 保留非兵棋限定，對齊 SF19 `search.cpp:1599-1600`）；若前步為敵方吃子步且造成本層 Fail-Low，對其 `capture_history` 施以 `PRIOR_CAPTURE_FAIL_LOW_BONUS = 560` 獎勵（對應 SF19 `892` 縮放至 `HISTORY_MAX_CAPTURE = 10240`）。
3. **`low_ply_history` 縮容為 `(5, 4096)` ＋ `update_low_ply_history` 共用與 TT Fail-High 同步寫入（[`constants.py`](constants.py)、[`engine_types.py`](engine_types.py)、[`search_heuristics.py`](search_heuristics.py)、[`search.py`](search.py)）**：
   * 以 `LOW_PLY_HISTORY_MOVE_SLOTS = 4096`、`LOW_PLY_HISTORY_MASK = 4095`（僅取 `(from_sq | to_sq << 6)` 低 12 位元）取代 `(5, 65536)`，單執行緒記憶體由 **640 KiB → 40 KiB**（16× 縮容進 L1/L2 快取，正常步與王車易位零碰撞）。
   * 抽離共用 `update_low_ply_history` 供 `search.py` best-move / malus 與 `update_quiet_stats_on_tt_hit` 統一呼叫。
4. **單元測試（[`tests/test_wave3_improvements.py`](../../tests/test_wave3_improvements.py)、[`tests/test_history.py`](../../tests/test_history.py)、[`tests/test_search_core_contracts.py`](../../tests/test_search_core_contracts.py)）**：新增 `TestWave4C4QuietThreatFailLowAndLph`（驗證 `threatByLesser` 脫離／送吃差值精確等於 `MG_MATERIAL_VALUES[ROOK] * 45`、`(5, 4096)` 王車易位高位遮罩與 TT 更新、Bug #23 兵步歷史寫入及 `captured_piece_stack` 重置），同步 `low_ply_history.shape` 與 `update_low_ply_history` 契約。

### 2. 驗證與診斷數據
* **單元測試（11 套件聯合批次）**：**`Ran 164 tests in 11.575s OK`**。
* **JIT 快取與潔淨度**：`warm_import_s = 6.841s`；`_search`、`quiescence_search` 與 `_lazy_smp_helper_loop_jit` 各 **`1` 過載**；`300` 個 `.nbc` 檔掃描 **`0` `.numba.unresolved$`**。
* **長序列預診斷（`python -m diagnostics.long_warm_bench --games 48 --plies 24 --depth 13 --puzzle-depth 12 --nodes-limit 300000 --depth-games 16 --workers 12`，vs 已同步 Wave C-3 `classical_old/`）**：
  * **`48×24 @ D13`（保留 TT）**：`69,209,023 nodes (17.9s)` → `Total = +0.19%`、`gm = 0.9955`、**`gm_ply = 0.9831`**、`W/L = 544/539`（`Early = +1.74%`, **`Mid = -2.59% (gm=0.975)`**, `Late = +1.45%`）。
  * **`16×24 @ 300k n`（固定重播，`n = 384` plies）**：`Old mean_d = 17.13 (NPS 365,544)` → **`New mean_d = 16.99 (med 17, NPS 394,678, +8.0%)`**（`paired Δd = -0.138 ± 0.133`；L1/L2 縮容使實測吞吐大幅提升 `+8.0%`）。
  * **完整 EPD 解題**：
    * **`@ D12`**：Tactical **`160/240 (17.32M) → 163/240 (17.01M, -1.78%)`**（**`+3` 題且節點少 `1.78%`**）；Fortress **`9/154 → 9/154`**（0 題損失）。
    * **`@ 300k n`**：Tactical **`176/240 → 181/240`（`+5` 題新高！`NPS +2.8%`）**；Fortress **`9/154 → 9/154`**（0 題損失，`NPS +1.9%`）。
  * **處置**：Tactical 解題在 D12（`+3`）與 300k（`+5`）雙創近期最佳、Fortress 零失題且 NPS 在 `16×24` 實測提升 **`+8.0%`**，待 Colab 實戰（建議 1T/2T 等時對戰以兼吃 `+8.0% NPS` 紅利）SPRT 驗收。
* **Colab 實戰驗收（[`tournament_colab_runner_se_multicut.ipynb`](../../tournament_colab_runner_se_multicut.ipynb)，`e94283d` vs C-3 `classical_old`，`2T vs 2T, 500 ms`）**：
  * **`4,304` 局（`2,152` 對）**：`876W - 2627D - 801L`（得分率 **`50.87%`**、和棋率 `61.04%`），Pentanomial `[69, 480, 996, 521, 86]`，**`Elo = +6.05 ± 6.37`（`95% CI [-0.31, +12.42]`）**、**`nElo = +9.87 ± 10.38`**。
  * **SPRT 判定**：**`[-3, 3] = +3.44 H1 ✅`**（第 `3,634` 局首觸）、**`[-5, 0] = +4.06 H1 ✅`**（第 `3,510` 局首觸）、`[0, 5] = +1.69 Cont`、`[-2, 2] = +2.30 Cont`（PGN 檢索 `4,268` 局確認 `depth 16.48 vs 16.51 [-0.03]`、`NPS -1.1%`）。
  * **處置**：✅ **正式接納並將 [`classical_old/`](../classical_old/) 同步至 Wave C-4（`e94283d`）**（更新 4 支 `.py` 並清理 543 個舊版快取）作為後續基準。

---

## Wave 4-8：`Wave C-5` ProbCut `d≥3`/QS/靜評寫回 ＋ IIR `!allNode` ＋ LMR `alpha - eval` 與 PV `tt_move` 保底延伸（2026-12-06）

> **對照基準**：Commit `1e1b215`（[`classical_old/`](../classical_old/) 仍停在 Wave C-3）；下述診斷為 **Wave C-4 ＋ Wave C-5 累積相對 Wave C-3** 之實測（Wave C-5 依使用者指示刻意保留 `RFP_BASE_MULT = 185` / `RFP_SCORE_BETA_WEIGHT = 412` 不變，留待後續單獨調參）。

### 1. 修改內容
1. **ProbCut 降檻 `depth >= 3`、QS-only 分支與靜評寫回（[`constants.py`](constants.py)、[`search.py`](search.py)）**：
   * 新增 `PROBCUT_MIN_DEPTH = 3`，移除 `probcut_r + 1` 對 `improving=True` 在 `d=3..5` 的門檻封鎖（對齊 SF19 `search.cpp:1058`）。
   * 僅當 `probcut_sub_depth > 0` 才進入子樹 `_search`，`probcut_sub_depth <= 0` 直接仰賴已跑完之 ProbCut QS 結果（對齊 `search.cpp:1080`）。
   * ProbCut fail-high `store_tt` 改寫入真實 `raw_static_eval`（停搜尋除外）而非固定 `32767`（對齊 `search.cpp:1090`）。
2. **IIR 限縮為 `!allNode`（[`search.py`](search.py)）**：`ENABLE_IIR` 條件補上 `(is_pv or cut_node)`（對齊 SF19 `search.cpp:1051`），避免對無 TT 著法的 `allNode` 反駁路徑減深。
3. **LMR 靜態評估項與 PV `tt_move` `d=0` 保底延伸（[`constants.py`](constants.py)、[`search.py`](search.py)）**：
   * 新增 `LMR_EVAL_DIFF_MULT = 4`、`LMR_EVAL_DIFF_MIN = -50`、`LMR_EVAL_DIFF_MAX = 75`；對非吃子、非決定性 `alpha` 節點加入 `r += LMR_EVAL_DIFF_MULT * clamp(alpha - tt_refined_eval, -50, 75)`（對齊 `search.cpp:1354-1355`）。
   * 於 Move-1 PVS 與 LMR 失敗全視窗重搜共用 `pv_tt_extend`（`is_pv and tt_hit and move == tt_move and ((is_decisive(tt_score_adj) and tt_depth > 0) or tt_depth > 1)`），使子層深度保底 `>= 1` 避免視界盲點（對齊 `search.cpp:1417-1420`）。
4. **快照同步與單元測試（[`tuner/constants_snapshot.py`](../../tuner/constants_snapshot.py)、[`tests/test_wave3_improvements.py`](../../tests/test_wave3_improvements.py)）**：執行 `python -m tuner.sync_constants_snapshot` 同步常數快照；新增 `TestWave4C5ProbCutIirAndLmr` 驗證新常數、`RFP_BASE_MULT=185`/`RFP_SCORE_BETA_WEIGHT=412` 未變動契約與 1T/2T `d=6` 搜尋煙霧測試。

### 2. 驗證與診斷數據
* **單元測試（11 套件聯合批次）**：**`Ran 166 tests in 42.755s OK`**（含冷編譯總計 `15m41s`）。
* **JIT 快取與潔淨度**：`warm_import = 14.05s`；`_search`、`quiescence_search` 與 `_lazy_smp_helper_loop_jit` 各 **`1` 過載**；`chess_engine/classical/__pycache__/*.nbc` 掃描 **`0` `.numba.unresolved$`**。
* **長序列預診斷（`python -m diagnostics.long_warm_bench --games 48 --plies 24 --depth 13 --puzzle-depth 12 --nodes-limit 300000 --depth-games 16 --workers 12`，C-4+C-5 vs Wave C-3）**：
  * **`48×24 @ D13`（保留 TT）**：`69,209,023 nodes (37.8s)` → `Total = +3.24%`、`gm = 1.0485`、`gm_ply = 1.0323`、`W/L = 506/582 (35.3s)`（`Early = +4.51%`, `Mid = +4.50%`, `Late = +0.47%`）。
  * **`16×24 @ 300k n`（固定重播，`n = 384` plies）**：`Old mean_d = 17.13 (NPS 409,759)` → `New mean_d = 16.92 (med 17, NPS 408,442, -0.3%)`（`paired Δd = -0.214 ± 0.141`）。
  * **完整 EPD 解題**：
    * **`@ D12`**：Tactical **`160/240 (17.32M) → 167/240 (17.48M, +0.90%)`**（**`+7` vs C-3、`+4` vs C-4 `163/240` 新高！**）；Fortress `9/154 → 8/154`。
    * **`@ 300k n`**：Tactical **`176/240 → 180/240`（`+4`, `NPS +2.6%`）**；Fortress `9/154 → 7/154`。
* **淺層剪枝與 Forgotten Solutions 稽核（`python -m diagnostics.run_diagnostics --depths 1,2,4,6 --multipv 5 --compare-old --limit 200 --workers 8`，見 [`report_classical_20261206_162654.md`](../../tournament_analysis/diagnostics/report_classical_20261206_162654.md)）**：
  * **Forgotten Solutions**：**`87` vs Base `92`（`-5` 改善）**；`Solved at D_max = 164` vs Base `158`（**`+6`**）；`Never solved = 137` vs Base `138`（`388` 題受檢）。
  * **處置**：Tactical@D12 再推高至 `167/240` 且 Forgotten Solutions 減少 `5` 題（`D6` 多解 `6` 題），交由 Colab 實戰 SPRT 檢驗 `+3.24%` 節點展開是否能穩定兌現為正 Elo。

### 3. 後續純加速補丁：ProbCut 零節點開銷快速拒斥（Wave C-5 Pure Speedup，2026-12-06）
* **現象診斷**：Colab `1000ms` 對戰（`tournament_colab_runner_se_multicut copy.ipynb`，`1,004` 局）顯示 C-5 相對 C-3 `NPS -5.0%`（`328.6k` vs `345.9k`）、`depth -0.15`，但得分仍維持 `50.75%`（`+5.19 ± 11.52 Elo`, `nElo +9.68`）。本機消融確認 C-5 將 ProbCut 門檻降至 `d>=3` 後，`pc_see` 檢查暴增 `3.3x ~ 3.5x`（非節點計數的吃子生成、`get_pinned_pieces` ×2、`score_captures_lazy` 與未過 SEE 門檻檢查拉低 NPS）。
* **純加速修改（100% 搜尋樹等價，[`search.py`](search.py)）**：
  1. **TT flag / depth 前置守衛**：`TT-based ProbCut Shortcut` 與 `ProbCut TT Defense` 皆先檢查 `tt_hit` 與 flag/depth 再呼叫 `_value_from_tt(...)`。
  2. **目標子力位元遮罩前置拒斥**：依 `see_threshold_pc = probcut_beta - static_score` 建構 `pc_valid_targets`（僅含價值 `>= see_threshold_pc` 之敵方棋子）並檢查升變兵 `pc_promo_pawns`；若皆空且門檻無法觸及，直接跳過 `generate_pseudo_legal_captures_buffer`、針腳計算與吃子排序迴圈。
  3. **候選過濾與延遲計算**：若生成著法數 `pc_move_count > 0`，先以 `pc_valid_targets` / `excluded_move` / `see_threshold_pc > PAWN` 原地過濾出 `pc_kept`；僅於 `pc_kept > 0` 時才計算 `get_pinned_pieces` ×2，且僅於 `pc_kept > 1` 時才呼叫 `score_captures_lazy`。
* **驗證結果**：
  * **搜尋樹完全等價**：`15` 個 `data/openings.epd` 局面 `@ d=11`（`771,996` nodes）與改動前 **`15/15` 逐位元完全一致**；`40` 局開局 `@ 150k n` 中 `pc_see` 降幅達 **`-59.8% ~ -61.1%`**（`T=1: 692,467 → 269,660`；`T=2: 375,405 → 150,850`），`pc` 剪枝次數完全不變（`77,906` / `44,340`），`T=2` 本機實測相對 `Old (C-3)` 達 **`+2.05%` (`150k n`) / `+2.06%` (`400ms`)** NPS（`4 workers × 2T @ 800ms` 為 `+0.23%`）。
  * **單元測試**：11 套件聯合批次 **`Ran 167 tests in 19.383s OK`**（含 [`tests/test_wave3_improvements.py`](../../tests/test_wave3_improvements.py) 新增之合約與快速路徑測試）。
  * **JIT 快取潔淨度**：`warm_import = 6.60s`，`_search` / `quiescence_search` / `_lazy_smp_helper_loop_jit` 各 **`1` 過載**，**`0` `.numba.unresolved$`**。

### 4. Wave C-5 方案 2A：還原 All-node IIR（對照同步後 Wave C-4 基準，2026-12-06）
* **動機**：`tournament_colab_runner_se_multicut copy.ipynb`（`a13113d` 加速前 C-5 vs C-3，`1000ms`）至 `1,186` 局回落至 `+2.93 ± 10.55 Elo`（`50.42%`, `NPS -5.0%`, `Depth -0.15`）；而同期 `C-4` 單獨對 C-3 已達 `+6.05 Elo` 且 `48×24 @ D13` 僅 `+0.19%`，加入 C-5（`!allNode` IIR）後卻膨脹至 `+3.49%`（`Mid +4.75%`）。依方案 2A 暫時**還原全節點 IIR**（移除 `search.py` `ENABLE_IIR` 上的 `(is_pv or cut_node)` 限制），保留 ProbCut `d>=3` + fast-path、`LMR eval_diff` 與 `pv_tt_extend`，以獨立對戰新版 `Wave C-4 classical_old/` 檢驗淨貢獻。
* **驗證數據（vs 新基準 Wave C-4 `e94283d`）**：
  * **單元測試與 JIT**：11 套件聯合批次 **`Ran 167 tests in 18.921s OK`**；`warm_import = 6.57s`，`1` 過載，**`0` `.numba.unresolved$`**。
  * **`long_warm_bench`（`48×24 @ D13` + `16×24 @ 300k n` + 完整 EPD）**：
    * **`48×24 @ D13`**：Old (`C-4`) `69,339,894 nodes (19.2s)` → **`Total = -2.54% (16.3s)`**、`gm = 1.0157`、`W/L = 536/553`（`Early = -2.85%`, **`Mid = -3.99%`**, `Late = -0.70%`）— 由原本 `+3.49%` 樹膨脹反轉為較 C-4 精簡 **`-2.54%`**。
    * **`16×24 @ 300k n`（`n = 384` plies）**：Old (`C-4`) `mean_d = 16.99 (NPS 408,650)` → **`New mean_d = 17.05 (NPS 423,202, +3.6%)`**（`paired Δd = +0.057 ± 0.134`，深度與速度雙贏 C-4）。
    * **EPD 解題**：`@ D12` Tactical `163/240 → 162/240 (+1.35% nodes)`、Fortress `9/154 → 8/154 (-5.00%)`；`@ 300k n` Tactical `181/240 → 178/240 (Δd=+0.01, NPS +2.0%)`、Fortress `9/154 → 8/154 (NPS +1.9%)`。
  * **Colab 實戰驗收（[`tournament_colab_runner_se_multicut copy.ipynb`](../../tournament_colab_runner_se_multicut%20copy.ipynb)，`6ed3a08` vs Wave C-4 `classical_old`，`2T vs 2T, 700 ms, TT 64 MB`，`2,634` 局 / `1,317` 對）**：
    * **總戰績**：**`458W - 1691D - 485L`**（`1303.5 / 2634 = 49.5%`，淨負 **`-27` 局**）。
    * **Pentanomial**：`[41, 290, 669, 289, 28]`（`WW:LL = 28:41`, `WD:LD = 289:290`；九宮格 `WW:28 | WD:174 | WL:79 | DW:115 | DD:556 | DL:175 | LW:34 | LD:115 | LL:41`）。
    * **相對 Elo**：**`-3.56 ± 7.56 Elo`**（`95% CI [-11.12, +4.00]`）、**`nElo = -6.25 ± 13.27`**。
    * **多模型 SPRT LLR**：`[0, 10] = -5.76`（**`H0 ❌`** @ 532 對 / 1,064 局）、`[0, 5] = -2.04`、`[-3, 3] = -1.44`、`[-5, 0] = -0.36`。
  * **處置（❌ 完整回退至 Wave C-4）**：實戰明確顯示 C-5 方案 2A 相對 Wave C-4 偏弱（`WW:LL = 28:41`、淨負 `27` 局、`-3.56 Elo`）。依使用者決議將 `chess_engine/classical/{search.py,constants.py}`、`tuner/constants_snapshot.py` 與 `tests/test_wave3_improvements.py` 回退至 **Wave C-4（`e94283d`）**，維持 `classical/` 與 `classical_old/` 完全一致（`python tools/sync_classical_old.py --diff-code` 零差異）；`34416a2` 之 ProbCut 位元遮罩 fast-path 可保留於 git 歷史，待日後若有需要再對 Wave C-4 獨立抽離驗證。

---

## Wave 4-9：Track 2B #6 Quiet FP `lmrDepth < 12` ＋ 解除 `PRUNING_SHALLOW_DEPTH` 上限 ＋ LMP `skip_quiets`（2026-12-10）

> **對照基準**：M6+M7 B1 之 Wave C-4 基準（`classical_old/` 位於 M6 Wave C-4 `718e885`，`engine_types.py` 含 M7 B1）。本輪依「單軸推進、不改變搜尋樹即過關、改變搜尋樹則以 `250ms` 等時對戰驗證」原則推進 `Track 2B #6`。

### 1. 修改內容
1. **Quiet Futility Pruning 改以 `lmrDepth < 12` 門控（[`constants.py`](constants.py)、[`search.py`](search.py)）**：
   * 新增 `FP_MAX_LMR_DEPTH = 12`（保留 `FP_MAX_DEPTH = 6` 與 `PRUNING_SHALLOW_DEPTH = 12` 於 `constants.py` 以相容 `tune_search.search_param_registry`）；同步執行 `python -m tuner.sync_constants_snapshot` 更新 [`tuner/constants_snapshot.py`](../../tuner/constants_snapshot.py)。
   * `_prune_shallow_quiet_noncheck_jit` 由 `if depth <= FP_MAX_DEPTH` 改為 `if lmr_d < FP_MAX_LMR_DEPTH`；`_search_raw` 的 `fp_fast_active`（`depth < LMR_MIN_DEPTH` 快速路徑）同步改為 `depth < FP_MAX_LMR_DEPTH`。
2. **解除 Step 14/15 `PRUNING_SHALLOW_DEPTH = 12` 硬上限（[`search.py`](search.py)）**：
   * 移除 `_search_raw` 淺層剪枝外層門控之 `depth <= PRUNING_SHALLOW_DEPTH` 及 `lmp_limit` 的 `if depth <= PRUNING_SHALLOW_DEPTH else 9999`，讓 LMR 降深後的 Quiet FP、Capture FP／SEE、History Pruning 與 LMP 依各自深度函式自然收斂（對齊 SF19 `search.cpp:1166-1231`）。
3. **LMP 觸發後啟用 `skip_quiets`（[`search.py`](search.py)）**：
   * 於 `_search_raw` 節點迴圈維護 `skip_quiets = False`；當 `quiet_move_counter >= lmp_limit` 時設為 `True`。
   * `STAGE_GOOD_QUIETS` 見 `skip_quiets == True` 時跳過剩餘安靜著法掃描，直接轉進 `STAGE_BAD_CAPTURES`（保留壞吃子搜尋，對齊 SF19 `movepick.cpp:330-356`）；`STAGE_BAD_QUIETS` 見 `skip_quiets == True` 時直接設 `STAGE_DONE` 並 `break`，省去後續全部安靜著法的合法性／`pre_move_gives_check` 探測與 `_call_prune_quiet_sym`。
4. **診斷匯入相容修復（[`diagnostics/__init__.py`](../../diagnostics/__init__.py)）**：`diagnostics.eval_breakdown` 仍匯入 M5/M6 已移除之 `_DUMMY_EW`；為避免 `diagnostics.long_warm_bench` 被 `__init__.py` 阻斷，改為 PEP 562 `__getattr__` 延遲匯入 `eval_breakdown` 符號。
5. **合約測試（[`tests/test_search_core_contracts.py`](../../tests/test_search_core_contracts.py)）**：新增 `test_step14_15_lmr_depth_fp_no_depth_cap_and_skip_quiets`。

### 2. 驗證與實測數據
* **JIT 冷編譯與暖重載**：
  * `parallel_warmup --clear-cache --workers 4`：`57.52s | cache_files=253 (11.10 MiB) | warnings=0`；暖重載 `warm_import=3.35s, warmup=0.55s, warnings=0, unresolved=0, overloads=1,1,1`。
  * 將 [`parallel_warmup.py`](parallel_warmup.py) 預設進程數提升至 `--workers 8`，並於 [`tools/tournament.py`](../../tools/tournament.py)（`--compile-workers 8`）與 [`tools/match_core.py`](../../tools/match_core.py)（`create_engine_pairs` `warmup_workers=8`）加入開賽前 8-worker 平行預編譯與並行 Kiwipete d14／per-instance UCI 暖機；全清重建 `parallel_warmup --clear-cache`（預設 `--workers 8`）降至 **`46.26s | cache_files=254 (11.11 MiB) | warnings=0`**（較 4-worker `57.52s` 再快 **`-19.6%`**）。
* **單元測試與 Perft**：`pytest tests/test_tournament_threads.py tests/test_search.py tests/test_search_core_contracts.py tests/test_texel_parameterization.py -q` **`63 passed in 24.56s`**；`perft depth 5` **`5/5 PASSED`**。
* **長序列與 EPD 診斷（`python -m diagnostics.long_warm_bench --games 48 --plies 24 --depth 13 --puzzle-depth 12 --nodes-limit 300000 --depth-games 16 --workers 12`，vs `classical_old/` M6 Wave C-4）**：
  * **`48×24 @ D13`（保留 TT）**：Old `69,339,894 nodes (10.2s)` → `prod` **`Total = -3.35% (8.1s)`**、`gm = 0.9684`、`gm_ply = 0.9900`、`W/L = 569/499`（`Early = -2.97%`, `Mid = -1.86%`, `Late = -5.31%`）。
  * **`16×24 @ 300k n` 暖序列（`n = 384` plies）**：Old `mean_d = 16.99 (NPS 872,518)` → **`New mean_d = 17.02 (med 17, NPS 975,763, +11.8%)`**（`paired Δd = +0.029 ± 0.129`）。
  * **完整 EPD 解題**：
    * `@ D12`：Tactical **`163/240 (17.01M) → 164/240 (16.77M, -1.45%)`**；Fortress `9/154 (9.87M) → 8/154 (9.73M, -1.41%)`。
    * `@ 300k n`：Tactical `181/240 (mean_d 16.25, NPS 756,722) → 177/240 (mean_d 16.26, NPS 810,598, +7.1%)`；Fortress **`9/154 → 13/154 (NPS 843,496, +7.8%)`**。
* **本機 `250ms` 等時實戰對戰（`python -u tools/tournament.py --backend inprocess --time 250 --games 300 -c 8 --threads 1 --tt-mb 64 --sprt-elo0 -3 --sprt-elo1 5 --pgn tournament_analysis/match_track2b6_250ms.pgn`）**：
  * **總戰績（`300` 局 / `150` 對）**：**`67W - 192D - 41L`**（`163.0 / 300 = 54.3%`，淨勝 **`+26` 局**）。
  * **Pentanomial `[LL, LD, WL/DD, WD, WW]`**：**`[4, 25, 72, 39, 10]`**（`WW:LL = 10:4`、`WD:LD = 39:25`）。
  * **相對 Elo**：**`+30.19 ± 23.52`（`95% CI [+6.67, +53.71]`）**，信心區間下界嚴格大於 `0`。
  * **多模型 SPRT LLR**：`[+0, +10] = +1.62`、`[+0, +5] = +0.89`、`[-3, +3] = +1.17`、`[-5, 0] = +1.05`、`[-3, +5] = +1.50`（皆正且持續走高，300 局達標結束）。
  * **實戰深度與速度（PGN `300` 局統計）**：平均深度 **`17.88 vs 17.53（+0.35 ply）`**、平均 NPS **`587,877 vs 546,542（+7.6%）`**。
  * **處置**：✅ **正式接納並同步 [`classical_old/`](../classical_old/)**（`python tools/sync_classical_old.py --sync-code`，含 `M7 B1`、`Wave 4-9 Track 2B #6` 與 `parallel_warmup.py --workers 8`，`--diff-code` 零邏輯差異）成為新衛冕基準；準備推進下一項單軸搜尋改動（`Track 2B #5` 對流 RFP 或 `#9` TT fail-high bonus 收斂）。

---

## Wave 4-10：Track 2B #5 對流 RFP 對齊（2026-12-10，待 Colab 對戰驗收）

> **對照基準**：Commit `29c6a76`（[`classical_old/`](../classical_old/) 已同步為 Wave 4-9 `Track 2B #6` 基準）。本輪不跑本機對戰，僅完成實作、8-worker 編譯／測試與 `long_warm_bench` 預診斷，交由 Colab 對戰驗收。

### 1. 修改內容
1. **對流 RFP 常數對齊 `T-A1` + SF19（[`constants.py`](constants.py)、[`tune_search/search_param_registry.py`](../../tune_search/search_param_registry.py)、[`tuner/constants_snapshot.py`](../../tuner/constants_snapshot.py)）**：
   * `RFP_MAX_DEPTH`: `8 → 16`、`RFP_BASE_MULT`: `185 → 150`、`RFP_NO_TT_PENALTY`: `+30 → -20`（修正無 TT 命中時符號反轉，對齊 SF19 `futilityMult -= 20 * !ss->ttHit`）、`RFP_SCORE_BETA_WEIGHT`: `412 → 661`（對齊 SF19 `(661 * beta + 363 * eval) / 1024`）。
   * 同步放寬 `tune_search/search_param_registry.py` 之 `RFP_MAX_DEPTH` 上限（`10 → 20`）與 `RFP_NO_TT_PENALTY` 下限（`0 → -40`），並更新 `tuner/constants_snapshot.py`。
2. **`d=1` 解鎖 `improving` 減免（[`search.py`](search.py)）**：
   * `_search_preloop_prune_raw` 將 `max(1, depth - (1 if improving else 0))` 改為 `max(0, depth - (1 if improving else 0))`，讓 `d=1` 且 `improving` 且 `tt_refined_eval >= beta` 的非 PV／無安靜 TT 節點可執行 `margin = 0` RFP 剪枝。
3. **合約測試（[`tests/test_search_core_contracts.py`](../../tests/test_search_core_contracts.py)）**：新增 `test_track2b5_convective_rfp_alignment`。

### 2. 驗證與預診斷數據（vs Wave 4-9 `classical_old/`）
* **JIT 編譯與潔淨度**：`parallel_warmup --workers 8` **`31.70s | cache_files=306 (14.85 MiB) | warnings=0`**；暖重載 `warm_import=2.65s, warmup=0.16s, warnings=0, unresolved=0, overloads=1,1,1`。
* **單元測試**：`pytest tests/test_search.py tests/test_search_core_contracts.py tests/test_tournament_threads.py tests/test_texel_parameterization.py -q` → **`64 passed in 23.60s`**（註：`tests/test_search_param_registry.py` 因 M5 已移除 `constants.TUNE_SIZE` 無法單獨收集，屬既有環境問題）。
* **長序列與 EPD 預診斷（`python -m diagnostics.long_warm_bench --games 48 --plies 24 --depth 13 --puzzle-depth 12 --nodes-limit 300000 --depth-games 16 --workers 12`）**：
  * **`48×24 @ D13`（保留 TT）**：Old `67,016,395 nodes (9.3s)` → `prod` **`Total = -30.96% (6.1s)`**、`gm = 0.7193`、`gm_ply = 0.7320`、`W/L = 778/307`（`Early = -31.74%`, `Mid = -33.88%`, `Late = -26.93%`）。
  * **`16×24 @ 300k n` 暖序列（`n = 384` plies）**：Old `mean_d = 17.02 (NPS 969,149)` → **`New mean_d = 18.26 (med 18, NPS 954,111, -1.6%)`**（**`paired Δd = +1.232 ± 0.141 ply`**）。
  * **完整 EPD 解題**：
    * `@ D12`：Tactical `164/240 (16.77M) → 160/240 (11.03M, -34.24%)`；Fortress **`8/154 (9.73M) → 9/154 (7.01M, -27.96%)`**。
    * `@ 300k n`：Tactical **`177/240 (mean_d 16.26) → 178/240 (mean_d 17.45, +1.19 ply)`**；Fortress `13/154 (mean_d 17.70) → 11/154 (mean_d 19.01, +1.30 ply)`。
* **Colab 實戰驗收（[`tournament_colab_runner_se_multicut.ipynb`](../../tournament_colab_runner_se_multicut.ipynb)，`2T vs 2T, 500ms, TT 64 MB`，vs Wave 4-9 `classical_old/`）**：
  * **終局戰績（`490` 局 / `245` 對）**：**`103W - 342D - 45L`**（`274.0 / 490 = 55.92%`，和棋率 `69.80%`；持白 `W64-D165-L16` `59.80%`、持黑 `W39-D177-L29` `52.04%`）。
  * **Pentanomial `[0, 0.5, 1, 1.5, 2]`**：**`[0, 35, 125, 77, 8]`**（`WW:8 | WD:48 | WL:8 | DW:29 | DD:115 | DL:21 | LW:2 | LD:14`）。
  * **相對 Elo**：**`+41.32 ± 16.09`（`95% CI [+25.31, +57.51]`）**、`nElo = +79.76 ± 30.76`。
  * **多模型 SPRT（邊界 `[-2.94, +2.94]`）**：`[0, 10] = +5.51 H1 ✅ (@ 314g)`、`[-3, 3] = +3.77 H1 ✅ (@ 374g)`、`[-5, 0] = +3.33 H1 ✅ (@ 410g)`、`[0, 5] = +2.95 H1 ✅ (@ 490g)`。
  * **處置**：✅ **已正式接納並進入 Wave 4-11 單軸對測 `RFP_SCORE_BETA_WEIGHT: 412 vs 661`**。

---

## Wave 4-11：`RFP_SCORE_BETA_WEIGHT` 單軸比較（`412` vs `661`，2026-12-10，已決斷統一為 `412`）

> **對照基準**：已同步之 Wave 4-10 [`classical_old/`](../classical_old/)（`RFP_SCORE_BETA_WEIGHT = 661`）。本輪僅調整單一常數 `RFP_SCORE_BETA_WEIGHT: 661 → 412`（沿用先前記錄之歷史較佳混合權重），檢驗是否較 `661` 進一步改善戰術解題與實戰 Elo。

### 1. 修改內容
* **[`constants.py`](constants.py) 與 [`tuner/constants_snapshot.py`](../../tuner/constants_snapshot.py)**：`RFP_SCORE_BETA_WEIGHT` 由 `661` 改為 `412`（其餘 `RFP_MAX_DEPTH=16`、`RFP_BASE_MULT=150`、`RFP_NO_TT_PENALTY=-20` 與 `search.py` 皆與 `classical_old/` 完全一致）。
* **[`tests/test_search_core_contracts.py`](../../tests/test_search_core_contracts.py)**：更新 `test_track2b5_convective_rfp_alignment` 斷言為 `RFP_SCORE_BETA_WEIGHT = 412`。

### 2. 驗證與預診斷數據（vs Wave 4-10 `661`）
* **JIT 預編譯**：`parallel_warmup --workers 8` **`37.94s | cache_files=312 (15.10 MiB) | warnings=0`**。
* **單元測試**：`pytest tests/test_search.py tests/test_search_core_contracts.py tests/test_tournament_threads.py tests/test_match_core_failure_headers.py tests/test_texel_parameterization.py -q` → **`67 passed in 18.45s`**。
* **長序列與 EPD 預診斷（`python -m diagnostics.long_warm_bench --games 48 --plies 24 --depth 13 --puzzle-depth 12 --nodes-limit 300000 --depth-games 16 --workers 12`）**：
  * **`48×24 @ D13`（保留 TT）**：Old (`661`) `46,270,853 nodes (6.5s)` → `prod` **`Total = -1.98% (5.8s)`**、`gm = 0.9856`、`gm_ply = 0.9779`、`W/L = 563/517`（`Early = -4.14%`, `Mid = +0.30%`, `Late = -1.88%`）。
  * **`16×24 @ 300k n` 暖序列（`n = 384` plies）**：Old (`661`) `mean_d = 18.26 (NPS 924,383)` → `New (412)` `mean_d = 18.19 (NPS 939,667, +1.7%)`（`paired Δd = -0.068 ± 0.139`）。
  * **完整 EPD 解題**：
    * `@ D12`：Tactical **`160/240 (11.03M) → 164/240 (11.19M, +1.50%)`**（**`+4` 題**，補回先前 `661` 所失戰術題！）；Fortress `9/154 (7.01M) → 8/154 (6.33M, -9.64%)`。
    * `@ 300k n`：Tactical **`178/240 (mean_d 17.45) → 180/240 (mean_d 17.36)`**（**`+2` 題**）；Fortress `11/154 (mean_d 19.01) → 11/154 (mean_d 18.77)`。
* **Colab 實戰比較（[`tournament_colab_runner_se_multicut copy.ipynb`](../../tournament_colab_runner_se_multicut%20copy.ipynb)，`2T 500ms, TT 64 MB`）**：
  * **終局戰績（`1,082` 局 / `541` 對）**：`New (412)` **`150W - 787D - 145L`**（`543.5 / 1082 = 50.23%`，和棋率 `72.74%`；持白 `W91-D389-L61` `52.77%`、持黑 `W59-D398-L84` `47.69%`）。
  * **Pentanomial `[0, 0.5, 1, 1.5, 2]`**：**`[9, 99, 318, 108, 7]`**（`WW:7 | WD:67 | WL:17 | DW:41 | DD:290 | DL:58 | LW:11 | LD:41 | LL:9`）。
  * **相對 Elo 與多模型 SPRT（邊界 `[-2.94, +2.94]`）**：**`Elo = +1.61 ± 10.36`（`95% CI [-8.76, +11.97]`）**、`nElo = +3.21 ± 20.70`；`[-3, 3] = +0.34`、`[0, 10] = -1.21`、`[0, 5] = -0.16`、`[0, 3] = +0.01`、`[-5, 0] = +0.73`（`P(過H1|現率) = 99.8%`）、`[-3, 1] = +0.37`（`98.7%`）。
  * **對戰搜尋統計（`parse_search_stats.py`，`51,449 vs 51,511` 步）**：`mean_d = 20.35 vs 20.41 (-0.06, med 19)`、`mean_n = 514,150 vs 518,402 (-0.8%)`、`mean_nps = 1,522,235 vs 1,535,065 (-0.8%)`、同深度節點比全區間 `0.981–0.998`。
* **決斷與處置**：✅ **定案保留 `RFP_SCORE_BETA_WEIGHT = 412` 並執行 `python tools/sync_classical_old.py --sync-code` 統一新舊引擎**（`--diff-code` 零差異，同步清除 `classical_old/__pycache__/search.*.nb*` 確保基準重編不殘留 `661` 快取）；實戰統計持平略正（`+1.61 ± 10.36 Elo`，同深度節點再省 `0.2%–1.9%`）同時取回 `412` 之 D12 `+4`／300k `+2` 戰術解題優勢。

---

## Wave 4-12：Track 2B #9 TT Fail-High 安靜著法獎勵收斂（2026-12-10 — ❌ 已回退 REVERTED）

> **對照基準**：已統一為 `RFP_SCORE_BETA_WEIGHT = 412` 之 [`classical_old/`](../classical_old/)（清除陳舊 `search.*.nb*` 後實測重編）。本輪推進 `Track 2B #9` 單軸改動，依舊維持「只送 Colab 對戰驗證、不跑本機對戰」。

### 1. 修改內容
1. **TT Fail-High 安靜著法歷史獎勵收斂（[`constants.py`](constants.py)、[`search.py`](search.py)、[`tuner/constants_snapshot.py`](../../tuner/constants_snapshot.py)）**：
   * 新增 `TT_FH_BONUS_SCALE = 112`、`TT_FH_BONUS_CAP = 695`（對齊 SF19 `search.cpp:884` `std::min(112 * depth, 695)`）。
   * `_update_tt_fail_high_history` 將 `min(HISTORY_BONUS_SCALE * depth, HISTORY_BONUS_CAP)`（`min(137 * d, 2026)`）改為 `min(TT_FH_BONUS_SCALE * depth, TT_FH_BONUS_CAP)`，避免未展開子樹的 TT 截斷以滿額 `2026` 過度強化單一安靜著法於 `mainHistory` / `butterflyHistory` / `pawnHistory` / `lowPlyHistory` / `continuationHistory`，降低歷史剪枝與 LMR 過早鎖死戰術反擊的風險。
2. **合約測試（[`tests/test_search_core_contracts.py`](../../tests/test_search_core_contracts.py)）**：新增 `test_track2b9_tt_fail_high_bonus_convergence`。

### 2. 驗證與預診斷數據（vs 統一 `412` 基準 [`classical_old/`](../classical_old/)）
* **JIT 編譯與潔淨度**：`parallel_warmup --workers 8` **`29.71s | cache_files=312 (15.10 MiB) | warnings=0`**；暖重載 `warm_import=16.52s, warmup=0.75s, warnings=0, overloads=[1, 1, 1], unresolved=0`。
* **單元測試**：`pytest tests/test_search.py tests/test_search_core_contracts.py tests/test_tournament_threads.py tests/test_match_core_failure_headers.py tests/test_texel_parameterization.py -q` → **`68 passed in 19.36s`**（註：`tests/test_search_param_registry.py` 因既有 M5 移除 `TUNE_SIZE` 無法單獨收集，其餘非 GUI 搜尋／合約／比賽與調參測試全數通過）。
* **長序列與 EPD 預診斷（`python -m diagnostics.long_warm_bench --games 48 --plies 24 --depth 13 --puzzle-depth 12 --nodes-limit 300000 --depth-games 16 --workers 12`）**：
  * **`48×24 @ D13`（保留 TT）**：Old (`412`) `45,356,723 nodes (7.2s)` → `prod` **`Total = +3.24% (6.9s)`**、`gm = 1.0202`、`gm_ply = 1.0114`、`W/L = 534/534`（`Early = +0.95%`, `Mid = +4.08%`, `Late = +4.79%`）。
  * **`16×24 @ 300k n` 暖序列（`n = 384` plies）**：Old (`412`) `mean_d = 18.19 (NPS 922,414)` → `New` `mean_d = 18.16 (med 18, NPS 913,286, -1.0%)`（`paired Δd = -0.031 ± 0.130`）。
  * **完整 EPD 解題**：
    * `@ D12`：Tactical `164/240 (11,191,220 n) → 162/240 (11,047,706 n, -1.28%)`；Fortress **`8/154 (6,334,567 n) → 9/154 (6,437,409 n, +1.62%)`**。
    * **`@ 300k n`**：Tactical **`180/240 (mean_d 17.36, NPS 760,324) → 191/240 (mean_d 17.54, Δd=+0.18, NPS 776,161 +2.1%)`**（**`+11` 題**）；Fortress **`11/154 (mean_d 18.77, NPS 787,649) → 14/154 (mean_d 18.99, Δd=+0.22, NPS 775,199 -1.6%)`**（**`+3` 題**）。
* **Colab 實戰驗收（[`tournament_colab_runner_se_multicut copy.ipynb`](../../tournament_colab_runner_se_multicut%20copy.ipynb)，`2T 500ms, TT 64 MB`）**：
  * **終局停賽戰績（`4,676` 局 / `2,338` 對）**：`New 2334.0`（**`709W - 3250D - 717L`**, `49.9%`, **`Elo = -0.6 ± 5.5`**, **`SPRT[0, 5] LLR = -2.11`**）。
* **處置**：❌ **已回退（REVERTED）至統一 `412` 基準**。雖然 300k 定節點下戰術解題跳升 `+11` 題，但弱化 TT fail-high 獎勵導致限時實戰搜尋樹膨脹（D13 `+3.24%`, `mean_d -0.031 ply`），長期 4,676 局淨負 8 局且 SPRT 穩定朝 `H0` 推進，已完整回退 `constants.py` / `search.py` / `test_search_core_contracts.py` / `tuner/constants_snapshot.py`。

---

## Wave 4-13a：嚴格 `0/0` 位元等價 ProbCut Fast-Path 預過濾（2026-12-11，✅ 零變動純加速驗證完成）

> **對照基準**：統一 `412` 基準 [`classical_old/`](../classical_old/)（尚未執行 `--sync-code`，遵循對戰／使用者核准後同步原則）。將原 `34416a2` 之 ProbCut 位元遮罩預過濾整合入零 NRT `_probcut_prepare_captures_jit`，並於選擇排序時保留原始同分次序以維持 **100% 搜尋樹等價**。

### 1. 修改內容
* **[`search.py`](search.py)**：
  * `_probcut_prepare_captures_jit`：依 `see_thr_pc` 與 `_ld_see_val(PAWN..QUEEN)` 預建 `pc_valid_targets` 與 `pc_promo_pawns`；若皆無可能候選則直接回傳 `(0, cached_pinned_white, cached_pinned_black)`（跳過 `_call_gen_caps_sym`、雙側 `_call_get_pinned_sym`、`score_captures_lazy_raw`、排序與 SEE）；生成後先掃描是否至少有一手可能過閘，若無則早退；若 `pc_move_count == 1` 則跳過評分／排序直跑 `_see_ge_ptr`；多手時先依原始順序完成選擇排序再對不可行目標跳過 `_see_ge_ptr`（確保同分次序與基準完全一致）。
  * `_search_preloop_prune_raw`：ProbCut TT shortcut 與 skip-ProbCut 檢查補齊前置 `tt_hit`／`tt_flag`／`tt_depth` 門控，避免未命中或深度不足時呼叫 `_value_from_tt`。

### 2. 驗證數據（vs 統一 `412` 基準 [`classical_old/`](../classical_old/)）
* **JIT 與測試**：`parallel_warmup --workers 8` **`27.74s | cache_files=350 (18.46 MiB) | warnings=0`**；暖重載 `warm_import=2.46s, warmup=0.14s, warnings=0, overloads=[1, 1, 1], unresolved=0`；`pytest` **`67 passed in 19.41s`**。
* **`diagnostics.long_warm_bench`（48×24 @ D13 ＋ 16×24 @ 300k ＋ 完整 EPD）**：
  * **`48×24 @ D13`**：Old `45,356,723 nodes (5.7s)` → New **`Total = +0.00%, gm = 1.0000, gm_ply = 1.0000, W/L = 0/0 (5.4s)`**（嚴格零變動）。
  * **`16×24 @ 300k n`**：`paired Δd = +0.000 ± 0.000`（`18.19 → 18.19`）。
  * **完整 EPD**：D12 Tactical **`164/240 (11,191,220 n → 11,191,220 n, +0.00%)`**、Fortress **`8/154 (6,334,567 n → 6,334,567 n, +0.00%)`**；300k Tactical **`180/240 (Δd=+0.00, NPS 803,991 → 826,711 +2.8%)`**、Fortress **`11/154 (Δd=+0.00)`**。

---

## Wave 4-13：Step 15 安靜步 SEE 門檻對齊 SF19（`PRUNING_QUIET_SEE_MARGIN = -23`，2026-12-11 — ❌ 已回退 REVERTED）

> **對照基準**：統一 `412` 基準 [`classical_old/`](../classical_old/)（[`classical/`](.) 另含 `Wave 4-13a` 之 `0/0` 位元等價 ProbCut Fast-Path）。依「搜尋與參數改動一律交由對戰決定保留」原則送交 Colab 實戰驗證。

### 1. 修改內容
* **[`constants.py`](constants.py) 與 [`tuner/constants_snapshot.py`](../../tuner/constants_snapshot.py)**：`PRUNING_QUIET_SEE_MARGIN` 由 `-36` 調整為 **`-23`**（對齊 `stockfish_repo/src/search.cpp:1229` `-23 * lmrDepth * lmrDepth`，使 `lmr_d = 2` 時門檻 `-92` 得以剪除白送一兵 `-100` 的安靜步）。
* **[`tests/test_search_core_contracts.py`](../../tests/test_search_core_contracts.py)**：新增 `test_wave4_13_quiet_see_margin_sf19_alignment`。

### 2. 驗證與健康度預診斷（vs 統一 `412` 基準 [`classical_old/`](../classical_old/)）
* **JIT 與單元測試**：`parallel_warmup --workers 8` **`28.32s | cache_files=312 (15.16 MiB) | warnings=0`**；`pytest tests/test_search.py tests/test_search_core_contracts.py tests/test_tournament_threads.py tests/test_match_core_failure_headers.py tests/test_texel_parameterization.py -q` → **`68 passed in 18.40s`**。
* **`diagnostics.long_warm_bench`**：
  * **`48×24 @ D13`**：Old (`412`) `45,356,723 nodes (6.0s)` → `prod` **`Total = -0.53% (5.7s)`**、`gm = 0.9921`、`gm_ply = 0.9924`、`W/L = 539/506`（`Early = -3.14%`, `Mid = +0.26%`, `Late = +1.41%`）。
  * **`16×24 @ 300k n`**：`mean_d = 18.19 → 18.11`（`NPS 946,338 → 958,840 +1.3%`, `paired Δd = -0.076 ± 0.127`）。
  * **完整 EPD**：
    * `@ D12`：Tactical **`164/240 (11,191,220 n) → 167/240 (10,769,135 n, -3.77%)`**；Fortress **`8/154 (6,334,567 n) → 10/154 (6,120,557 n, -3.38%)`**。
    * `@ 300k n`：Tactical `180/240 (mean_d=17.36) → 178/240 (mean_d=17.53, Δd=+0.18)`；Fortress **`11/154 (mean_d=18.77) → 14/154 (mean_d=18.91, Δd=+0.14, NPS +4.6%)`**。
* **Colab 實戰驗收（[`tournament_colab_runner_se_multicut copy.ipynb`](../../tournament_colab_runner_se_multicut%20copy.ipynb)，`2T 500ms, TT 64 MB`）**：
  * **停賽戰績（`358` 局 / `179` 對）**：`New 177.0`（**`54W - 246D - 58L`**, `49.4%`, **`Elo = -3.9 ± 20.1`**, **`SPRT[0, 5] LLR = -0.33`**）。
* **處置**：❌ **依指示回退 `PRUNING_QUIET_SEE_MARGIN = -36`**，並保留同時執行 `python tools/sync_classical_old.py --sync-code` **將嚴格 `0/0` 位元等價的 `Wave 4-13a`（ProbCut Fast-Path）同步至 [`classical_old/`](../classical_old/)**，作為後續 Step 15 動態參數重構的新基準。

---

## Wave 4-14：Step 15 動態 `lmr_d` 與 `tt_pv` 偏移重構（2026-12-11 — ✅ 已保留並同步基準）

> **對照基準**：已同步 `412` + `Wave 4-13a`（`0/0` ProbCut Fast-Path）之 [`classical_old/`](../classical_old/)。本輪不調整既有已調常數（維持 `FP_BASE=165`、`FP_MULTIPLIER=96`、`PRUNING_QUIET_SEE_MARGIN=-36` 等），專注將 Step 15 靜態截斷與固定旁路改為動態公式，交由 Colab 對戰決定是否保留。

### 1. 修改內容
1. **Step 15 動態 `tt_pv` 縮減偏移（[`constants.py`](constants.py)、[`search.py`](search.py)、[`tuner/constants_snapshot.py`](../../tuner/constants_snapshot.py)）**：
   * 新增 `STEP15_TTPV_REDUCTION = 929`（對齊 `stockfish_repo/src/search.cpp:1161` `if (ss->ttPv) r += 929;`）。
   * `_prune_shallow_capture_jit` 與 `_prune_shallow_quiet_noncheck_jit` 直接自 `ns[13]` 解析 `_NSF_TT_PV`（免改函式簽章），於 `tt_pv == True` 時動態加計 `STEP15_TTPV_REDUCTION`。
2. **全深度動態歷史調節 `lmr_d`（[`search.py`](search.py)）**：
   * 移除 `_search_raw` 於 `depth < 3`（`depth = 1, 2`）使用靜態 `depth` 計算的 `fp_fast_active` 旁路，讓 `depth >= 1` 的安靜步全數進入 `_prune_shallow_quiet_noncheck_jit` 依歷史統計動態調整 `lmr_d`。
   * `_prune_shallow_quiet_noncheck_jit` 改以 `depth >= 1` 啟用動態 `lmr_d`，移除計算 `r` 與 `lmr_d` 時於 Quiet FP 之前的 `max(0, ...)` 硬夾（及 `margin > 0` 門控），讓正歷史著法可動態抬升 `lmr_d` 免於誤剪、負歷史著法可動態下壓 `lmr_d` 收緊邊界，並在 Quiet FP 之後、Quiet SEE 之前再行保底 `lmr_d_see = max(0, lmr_d)`（對齊 `search.cpp:1226`）。
3. **合約測試（[`tests/test_search_core_contracts.py`](../../tests/test_search_core_contracts.py)）**：新增 `test_wave4_14_step15_dynamic_lmr_depth`。

### 2. 驗證與健康度數據（vs 已同步 `412 + 0/0 Fast-Path` [`classical_old/`](../classical_old/)）
* **JIT 與單元測試**：`parallel_warmup --workers 8` **`59.71s | cache_files=312 (15.15 MiB) | warnings=0`**；`pytest tests/test_search.py tests/test_search_core_contracts.py tests/test_tournament_threads.py tests/test_match_core_failure_headers.py tests/test_texel_parameterization.py -q` → **`68 passed in 41.49s`**。
* **`diagnostics.long_warm_bench`**：
  * **`48×24 @ D13`**：Old `45,356,723 nodes (11.7s)` → `prod` **`Total = +2.44% (12.1s)`**、`gm = 1.0138`、`gm_ply = 1.0116`、`W/L = 519/544`。
  * **`16×24 @ 300k n`**：`mean_d = 18.19 → 18.20`（`paired Δd = +0.013 ± 0.130`, `NPS 449,776 → 428,192 -4.8%`）。
  * **完整 EPD**：
    * `@ D12`：Tactical `164/240 (11,191,220 n) → 159/240 (10,945,381 n, -2.20%)`；Fortress **`8/154 (6,334,567 n) → 9/154 (6,141,909 n, -3.04%)`**。
    * `@ 300k n`：Tactical `180/240 (mean_d=17.36) → 176/240 (mean_d=17.62, Δd=+0.27)`；Fortress `11/154 (mean_d=18.77) → 9/154 (mean_d=18.90, Δd=+0.13, NPS +2.1%)`。
* **Colab 實戰驗收（[`tournament_colab_runner_se_multicut.ipynb`](../../tournament_colab_runner_se_multicut.ipynb)，`2T 300k nodes, TT 64 MB, concurrency 4`）**：
  * **停賽戰績（`1,934` 局 / `967` 對）**：`New 979.5`（**`344W - 1271D - 319L`**, `50.65%`, **`Elo = +4.5 ± 9.1`**, Pentanomial `[16, 195, 523, 214, 19]`）；`SPRT[0, +5] LLR = +0.51`、`SPRT[-5, 0] LLR = +1.92`、`SPRT[-3, +3] LLR = +1.46`。
* **決斷與處置**：✅ **使用者確認保留並執行 `python tools/sync_classical_old.py --sync-code` 同步至 [`classical_old/`](../classical_old/)**（清除陳舊 `classical_old/__pycache__/{constants,search}.*.nb*` 確保重編一致）。

---

## Wave 4-15a：嚴格 `0/0` 位元等價低延遲修復＋純靜態評估基準對戰（2026-12-11 — ✅ 已同步 `0/0` 基準）

> **對照基準**：已同步 `Wave 4-14` 之 [`classical_old/`](../classical_old/)。依使用者要求優先在不更動搜尋樹前提下消除淺層（`d=1..5`）每步 8–14 ms 固定延遲，並建立 `0-ply` 純靜態評估對戰基準。

### 1. 修改內容
1. **`pawn_history` `-32768` 懶哨兵＋`8 KiB` Dirty-Bucket 老化（[`engine_types.py`](engine_types.py), [`search_heuristics.py`](search_heuristics.py), [`search.py`](search.py), [`main.py`](../../main.py), [`tools/match_core.py`](../../tools/match_core.py)）**：
   * 新增 `PAWN_HIST_UNINIT = np.int16(-32768)` 與 `RP_PAWN_DIRTY = 46`／`RP_PAWN_BG = 47`（追蹤全域衰減背景值與 `8,192` 桶 dirty 位元組，乾淨桶讀取與每步衰減皆為 $O(1)$ 背景追蹤；舊有以 `-1238` 傳入之呼叫者維持 `pawn_dirty=1, bg=0` 向下相容）。
   * `_age_history_tables_jit` 改以 `uint64` 掃描 `1,024` qwords（`8 KiB`）dirty 遮罩，僅衰減曾寫入之桶，並於全桶衰減歸合 `bg` 時自動回收為乾淨哨兵。
   * 同步打包 `_score_one_quiet_core` 參數（`ph_state = (ph_bg << 1) | ph_is_dirty` 與內聯威脅遮罩檢查）維持 29 參數以符合 Python 3.10 / Numba 內聯限制。
2. **常駐 Lazy SMP Worker Pool、Depth 1 後派發與低延遲計時器（[`search.py`](search.py)）**：
   * 新增 `_LazySMPWorker` 常駐守護執行緒池（預配置緩衝與 `Event` 喚醒），消除每步重建 OS Thread 開銷。
   * 多執行緒搜尋改於 Thread 0 完成 `current_depth == 1` 後才喚醒 Helper Workers（`max_depth == 1` 零額外啟動）。
   * `timer_worker` 由 `time.sleep(0.002)` 改為 `threading.Event.wait(0.002)` 避免 Windows 15.6 ms `join` 尾延遲，且 `iterative_deepening_search` 計時全面切換為 `time.perf_counter()`。
3. **測試與純靜態評估基準工具（[`tests/test_search_core_contracts.py`](../../tests/test_search_core_contracts.py), [`tests/test_lazy_smp.py`](../../tests/test_lazy_smp.py), [`tools/eval_only_match.py`](../../tools/eval_only_match.py)）**：
   * 新增 `test_wave4_15_lazy_pawn_aging_and_low_latency` 驗證 15 步連續搜尋與 eager `-1238` 基準嚴格 `0` 誤差、dirty 桶回收及短時控無卡頓。
   * 新增 `tools/eval_only_match.py`（`0-ply` 零搜尋／零 QSearch 純靜態對戰＋SF11 `eval` 分項差異審計）。

### 2. 驗證與量測數據（vs `Wave 4-14` [`classical_old/`](../classical_old/)）
* **JIT 與潔淨度**：`parallel_warmup --workers 8` **`10.87s | cache_files=382 (21.33 MiB) | warnings=0`**；暖重載 `warm_import=2.65s, warmup=0.15s, warnings=0, overloads=[1, 1, 1], unresolved=0`。
* **每步延遲實測改善**：
  * `1T _age_history_tables_jit`：`0.7813–0.9510 ms → 0.0080 ms`（**~100×**）。
  * `8-worker` 併發老化：`mean 5.318 ms (max 6.158 ms) → mean 0.1096 ms (max 0.1736 ms)`（**~48×**）。
  * `1T d=1..5` 中位耗時：`d=1` `0.975 → 0.0606 ms`、`d=2` `1.419 → 0.0874 ms`、`d=3` `1.036 → 0.1475 ms`、`d=4` `1.230 → 0.1951 ms`、`d=5` `1.036 → 0.1976 ms`。
  * `12T Lazy SMP d=1`：`median 0.0794 ms`（UCI `info depth 1 ... time 0`）。
* **嚴格 `0/0` 位元等價（`diagnostics.long_warm_bench`）**：
  * **`48×24 @ D13`**：Old `46,465,574 nodes (6.6s)` → `prod` **`Total = +0.00% | gm = 1.0000 | gm_ply = 1.0000 | W/L = 0/0 (6.1s)`**（Early/Mid/Late 皆 `+0.00%`）。
  * **`16×24 @ 300k n`**：`mean_d = 18.20 → 18.20`（`paired Δd = +0.000 ± 0.000`, `NPS 897,535 → 917,461 +2.2%`）。
  * **完整 EPD**：D12 Tactical `159/240 (10,945,381 n → 10,945,381 n, +0.00%)`、Fortress `9/154 (6,141,909 n → 6,141,909 n, +0.00%)`；300k Tactical `176/240 (Δd=+0.00, NPS +1.4%)`、Fortress `9/154 (Δd=+0.00, NPS +2.9%)`。
* **單元測試**：`pytest tests/test_search.py tests/test_search_core_contracts.py tests/test_tournament_threads.py tests/test_match_core_failure_headers.py tests/test_texel_parameterization.py tests/test_history.py tests/test_wave1c_fixes.py -q` → **`88 passed in 21.00s`**（註：`test_lazy_smp.py::test_root_partial_iteration_preservation_live` 與 `test_wave3_improvements.py` 7 項受先前 Wave 4／M5 剪枝與符號重構影響之既有過時測試未改動，將於後續清理）。
* **純靜態評估 `0-ply` 對戰初版（`evaluate_position(..., ctx)` 誤觸發 `lazy=True` PSQT+Material，後於 Wave 4-16 修正為完整 HCE `_evaluate_position_jit(..., False, ctx)`）**：
  * **`lazy=True` 對 `SF11_HCE`（200 局, `44.60s`）**：`58W - 17D - 125L`（`33.25%`）, `Elo = -121.1 ± 48.6`（`MAE = 91.7 cp`）。
* **處置**：✅ **使用者確認並執行 `python tools/sync_classical_old.py --sync-code` 同步至 [`classical_old/`](../classical_old/)**（清除 `classical_old/__pycache__/{engine_types,search_heuristics,search}.*.nb*` 175 檔，`--diff-code` 零差異）。

---

## Wave 4-16：SF11 對齊威脅評估權重修復（`sf11_threats`，2026-12-11 — ✅ SPRT H1 通過 & 已同步基準）

> **對照基準**：已同步 `Wave 4-15a` 之 [`classical_old/`](../classical_old/)。修正 [`tools/eval_only_match.py`](../../tools/eval_only_match.py) 改以 `_evaluate_position_jit(pb, ob, gs, False, ctx)` 執行完整 HCE，並於同一 100 對開局完成四組免重編 `0-ply` 對照後，擇優推進單軸 `sf11_threats` 送交 Colab SPRT 驗證。

### 1. 四組 `0-ply` 完整 HCE vs SF11 HCE 消融對照（200 局／組，`--workers 4`）

| 變體 (`--preset`) | 戰績 (W-D-L, 勝率) | Elo ± 95% CI | Pentanomial `[LL,LD,DD/WL,WD,WW]` | MAE / Mid (cp) | `\|diff\| >= 100` | `r` | `King safety` corr | `Threats` corr |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`ctrl`**（現行基線） | `94W-23D-83L` (`52.75%`) | `+19.1 ± 45.4` | `[10, 12, 51, 11, 16]` | `46.7 / 33.5` | `15/120` | `0.9932` | `-0.542` | `-0.380` |
| **`sf11_ks`** | `87W-24D-89L` (`49.50%`) | `-3.5 ± 45.2` | `[12, 12, 53, 12, 11]` | `38.2 / 28.5` | `7/120` | `0.9955` | **`-0.021`** | `-0.507` |
| **`sf11_threats` ✅** | **`105W-14D-81L` (`56.00%`)** | **`+41.9 ± 46.7`** | **`[13, 8, 47, 6, 26]`** | `40.2 / 30.0` | `11/120` | `0.9950` | `-0.439` | **`+0.082`** |
| **`sf11_ks_threats`** | `105W-11D-84L` (`55.25%`) | `+36.6 ± 47.1` | `[11, 5, 57, 6, 21]` | **`35.5 / 24.0`** | `8/120` | **`0.9957`** | `-0.036` | `+0.090` |

* 實證發現：現行完整 HCE 在純靜態 `0-ply` 下已略勝 SF11（`52.75%`, `MAE = 46.7 cp`, `r = 0.9932`），對戰 SF11 到 `d=10`/`300k` 落後主因仍在搜尋樹而非總體 HCE 失效；而在單項 HCE 中，`sf11_threats` 同時將 `Threats` 系統相關性由 `-0.380` 收斂至 `+0.082` 並帶來最高靜態勝率增益（`+22.8 Elo` over `ctrl`）。

### 2. 修改內容（單軸 `sf11_threats`）
* **[`constants.py`](constants.py) 與 [`tuner/constants_snapshot.py`](../../tuner/constants_snapshot.py)**：還原靜態 EPD 過往壓縮的中殘局威脅係數至 SF11 `÷ 2.08` 等效尺度：
  * `THREAT_SAFE_PAWN`：`[58, 41] → [83, 45]`
  * `THREAT_HANGING`：`[4, 17] → [33, 17]`
  * `THREAT_PAWN_PUSH`：`[11, 14] → [23, 19]`
  * `THREAT_RESTRICTED_PIECE`：`[0, 0] → [3, 3]`
  * `THREAT_SLIDER_ON_QUEEN`：`[15, 0] → [28, 9]`
  * `THREAT_KNIGHT_ON_QUEEN`：`[8, 0] → [8, 6]`
* **[`tools/eval_only_match.py`](../../tools/eval_only_match.py)**：修正改用 `_evaluate_position_jit(pb, ob, gs, False, ctx)` 並新增 `--preset`（`ctrl`, `sf11_ks`, `sf11_threats`, `sf11_ks_threats`）、`--opponent {sf11,old}`（支援新舊引擎直球純靜態對戰）與 `--progress-every`（即時戰況 `flush=True` 輸出）。

### 3. 本地單元驗證與下一步
* **同步快照**：`python -m tuner.sync_constants_snapshot`（無 `@njit` 常量重編）。
* **測試結果**（避開高系統負載下的本地 NPS/重暖序列量測）：
  * `python -m unittest tests.test_endgame_conformance tests.test_phase4_sf11_alignment tests.test_runtime_eval_weights tests.test_tunable_eval_parity -v` → **55 tests OK (`26.365s`)**。
  * `pytest tests/test_search_core_contracts.py tests/test_texel_parameterization.py -q` → **59 passed (`29.30s`)**。

### 4. 新舊引擎純靜態 `0-ply` 1,000 局直球對戰（`New_HCE` vs `Old_HCE`）
* **指令與條件**：`python tools/eval_only_match.py --opponent old --games 1000 --workers 4 --component-sample 400 --seed 42`（500 對開局交換先後手，`backend=classical_old-module`，僅 `eval_weights` 中對應 6 組 `THREAT_*` 的 `10/128` 槽位不同）。
* **戰績（1,000 局, `303.96s`）**：
  * **`New_HCE` vs `Old_HCE`**：**`502W - 97D - 401L`（勝率 `55.05%`）**
  * **Elo 差距**：**`+35.2 ± 20.6`（95% CI `[+14.6, +55.8]`）**
  * **Pentanomial `[LL, LD, DD/WL, WD, WW]`**：**`[53, 39, 264, 42, 102]`**
  * **平均局數與終局**：`34.5 plies`（`adjudicated +800cp`: `325`、`adjudicated -800cp`: `401`、`normal`: `274`），PGN 存於 [`tournament_analysis/eval_only_new_vs_old.pgn`](../../tournament_analysis/eval_only_new_vs_old.pgn)。
* **靜態評估差異審計（`n=400` 非將軍局面）**：
  * `changed: 348/400 (87.0%)` | `|diff| >= 25cp: 168/400 (42.0%)` | `>= 50cp: 62/400 (15.5%)` | `>= 100cp: 1/400 (0.2%)`
  * `Mean diff (New - Old): +10.58 cp` | `MAE: 24.62 cp` | `Median |diff|: 20.0 cp` | `Max |diff|: 100 cp`
  * `Std(New)=558.9 vs Std(Old)=563.6 (ratio=0.992)` | `r=0.99852` | `Fit: New ≈ 0.9901 * Old + (+13.65)`
  * **`0-ply` 最佳著法分歧率**：**`18/200 (9.0%)`**
### 5. Colab 搜尋實戰 SPRT 驗收與基準同步（2026-12-12）
* **對局規格**：Colab `2T 300k nodes`, `TT 64 MB`, `CONCURRENCY = 4`, 成對交換先後手（`--sprt-elo0 0 --sprt-elo1 5`），對戰基準為 `Wave 4-15a` [`classical_old/`](../classical_old/)。
* **實戰成績（4,562 局 / 2,281 對，H1 Accepted）**：
  * **總戰績**：**`833W - 2992D - 737L`**（得分 **`2329.0 - 2233.0`**，勝率 **`51.05%`**，和局率 `65.59%`）
  * **Elo 差距**：**`+7.31 ± 5.91`**（pair-clustered 95% CI **`[+1.71, +12.92]`**，下界嚴格 `> 0`）
  * **SPRT / LLR**：**`SPRT[0, +5] = +2.95 H1 ✅`**（`[-3, +3] = +5.37 H1 ✅`、`[-5, 0] = +6.01 H1 ✅`、`[-2, +2] = +3.58 H1 ✅`、`[0, +10] = +2.83`、`nElo = +3.08`）
  * **Pentanomial `[LL, LD, DD/WL, WD, WW]`**：**`[36, 491, 1154, 541, 59]`**（明細：`DD=980, WD=325, DL=284, DW=216, LD=207, WL=121, WW=59, LW=53, LL=36`）
  * **各局數區間穩定正勝率**：`short(<=25) 0.510`、`medium(26-50) 0.512`、`long(51-80) 0.509`、`very_long(>80) 0.505`（平均 `49.1` full moves；執白 `54.58%`、執黑 `47.52%`）。
* **處置**：✅ **依使用者核准執行 `python tools/sync_classical_old.py --sync` 同步至 [`classical_old/`](../classical_old/)，確立為 `Wave 4-17` 對戰基準**。

---

## Wave 4-17：SF11 王安全係數對齊（`sf11_ks`）與 Texel Notebook 規範升級（2026-12-12 — ❌ 已回退常數，保留 Notebook 升級）

> **對照基準**：已同步 `Wave 4-16`（`sf11_threats`）之 [`classical_old/`](../classical_old/)。

### 1. 修改內容
* **[`constants.py`](constants.py) 與 [`tuner/constants_snapshot.py`](../../tuner/constants_snapshot.py)**（共 9 組常數 / `eval_weights` 10/128 槽位）：
  * `KING_ATTACK_WEIGHTS`：`[0, 0, 56, 19, 29, 20] → [0, 0, 56, 33, 29, 10]`
  * `SAFE_CHECK_QUEEN`：`356 → 494`、`SAFE_CHECK_ROOK`：`451 → 684`、`SAFE_CHECK_BISHOP`：`358 → 402`、`SAFE_CHECK_KNIGHT`：`463 → 500`
  * `KING_DANGER_UNSAFE_CHECK`：`80 → 94`、`KING_DANGER_BLOCKERS`：`43 → 62`、`KING_DANGER_OFFSET`：`0 → 23`
  * `FLANK_ATTACKS`：`[-2, 0] → [-4, 0]`
* **[`tuner/texel_tuner_runner.ipynb`](../../tuner/texel_tuner_runner.ipynb)**：
  * Cell 3（`# 0`）：`STATIC_FEATURES_ONLY` 改回預設 `True`（凍結 47 組非靜態／搜尋耦合權重，避免覆寫 SF11 對齊之威脅與王安全）；`USE_SF_LABELS` 改為 `"auto"`（偵測 `.sf19.npz` 側車檔有無，缺檔優雅退回純 WDL）。
  * Cell 35（`Block 5a_grid`）：範圍對齊新常數 `KING_DANGER_OFFSET=21:25` 與 `KING_DANGER_THRESHOLD=64:70`。
  * Cell 0 / Cell 70 / Cell 75 / Cell 76：更新雙調參系統分工說明與安全 `.sf19.npz` 自動判定（維持 24 個 `run_block` 與全部參數覆蓋率測試通過）。

### 2. 本地測試與 2,000 局 `0-ply` 純靜態對戰（vs `Wave 4-16 Old_HCE`）
* **單元測試**：
  * `python -m unittest tests.test_endgame_conformance tests.test_phase4_sf11_alignment tests.test_runtime_eval_weights tests.test_tunable_eval_parity tests.test_texel_parameterization -v` → **90 tests OK (`28.519s`)**
  * `pytest tests/test_search_core_contracts.py -q` → **24 passed (`7.54s`)**
* **`0-ply` 對戰成績**（`python tools/eval_only_match.py --opponent old --games 2000 --workers 4 --progress-every 100 --component-sample 500 --seed 42`，耗時 `385.33s`）：
  * **`New_HCE` vs `Old_HCE`**：**`853W - 192D - 955L`（勝率 `47.45%`）**
  * **Elo 差距**：**`-17.7 ± 14.5`（95% CI `[-32.2, -3.2]`，純靜態顯著負向）**
  * **Pentanomial `[LL, LD, DD/WL, WD, WW]`**：**`[127, 79, 653, 51, 90]`**
  * **平均局數與終局**：`35.2 plies`（`adjudicated +800cp`: `701`、`adjudicated -800cp`: `791`、`normal`: `507`、`adjudicated draw`: `1`），PGN 存於 [`tournament_analysis/eval_only_wave4_17_ks_vs_old.pgn`](../../tournament_analysis/eval_only_wave4_17_ks_vs_old.pgn)。
* **靜態評估差異審計（`n=500` 非將軍局面）**：
  * `changed: 421/500 (84.2%)` | `|diff| >= 25cp: 108/500 (21.6%)` | `>= 50cp: 52/500 (10.4%)` | `>= 100cp: 8/500 (1.6%)`
  * `Mean diff (New - Old): +6.83 cp` | `MAE: 17.16 cp` | `Median |diff|: 7.0 cp` | `Max |diff|: 134 cp`
  * `Std(New)=556.7 vs Std(Old)=548.4 (ratio=1.015)` | `r=0.99873` | `Fit: New ≈ 1.0139 * Old + (+2.39)`
  * **`0-ply` 最佳著法分歧率**：**`10/200 (5.0%)`**
* **處置結論**：❌ **依使用者指示回退 9 組王安全常數至 `Wave 4-16` 基準**（[`classical/`](.) 與 [`classical_old/`](../classical_old/) 恢復完全一致，`tuner/constants_snapshot.py` 與 `Block 5a_grid` 已同步還原），僅保留 [`tuner/texel_tuner_runner.ipynb`](../../tuner/texel_tuner_runner.ipynb) 的雙調參系統安全升級，直接進入下一步 `Wave 4-18`。

---

## Wave 4-18：修復 Non-PV 首步 `cut_node` 傳遞缺陷（補完 E72 / SF19 Step 19，2026-12-12 — ❌ 已回退）

> **對照基準**：`Wave 4-16` [`classical_old/`](../classical_old/)。

### 1. 問題根因與修改內容
* **缺陷根因**：E72 曾修復 Move 2+ 的 `cut_node` 傳遞（`_b_true() if lmr > 0 else (not cut_node)`，`+7.53 Elo`），但 [`search.py`](search.py#L2124) 在 `if searched_legal_moves == 1:` 分支仍硬編碼傳入 `cut_node = _b_false()`。這導致所有 **Non-PV All-node**（`is_pv=False, cut_node=False`）的首步子節點誤被當成 All-node 而非 Cut-node，沿著首步主幹全面切斷 `Cut ↔ All` 交替，連帶失效：
  1. 首步子節點的 Null Move Pruning（`if cut_node:`）。
  2. 淺層 TT 截斷一致性檢查（`cut_node == tt_score_ge_beta`）。
  3. Cut-node LMR 加深減步與非 PV Cut-node 奇異負延伸（`ext = -1`）。
* **修復**（[`search.py`](search.py#L2124) 對齊 SF19 `search.cpp:1395-1422`）：
  * `_b_false()` → **`_b_false() if is_pv else (not cut_node)`**。
* **合約測試**：[`tests/test_search_core_contracts.py`](../../tests/test_search_core_contracts.py) 新增 `test_wave4_18_move1_cut_node_propagation`。

### 2. JIT、單元測試與確定性搜尋診斷（vs `Wave 4-16` [`classical_old/`](../classical_old/)）
* **JIT 與潔淨度**：`python -m chess_engine.classical.parallel_warmup --workers 4` **`25.91s | cache_files=491 (29.41 MiB) | warnings=0`**；暖重載 `warm_import=2.48s, warmup=0.13s, warnings=0, overloads=[1, 1, 1], unresolved=0`。
* **單元測試**：`pytest tests/test_search.py tests/test_search_core_contracts.py tests/test_texel_parameterization.py tests/test_wave1c_fixes.py -q` → **`72 passed in 18.82s`**。
* **確定性長暖序列與 EPD（`diagnostics.long_warm_bench --workers 4`，註：系統負載期間不以本機時間 NPS 作比較基準）**：
  * **`48×24 @ D13`**：Old `47,276,245` nodes → `prod` **`Total = +1.81% | gm = 1.0262 | gm_ply = 1.0340 | W/L = 508/569`**（`Early -4.48% (0.964)`, `Mid +5.26% (1.076)`, `Late +5.14% (1.034)`）。
  * **`16×24 @ 300k n`**：`Old mean_d = 18.03 → New mean_d = 18.05`（`paired Δd = +0.029 ± 0.139`）。
  * **完整 EPD**：
    * **D12 Tactical (240)**：`152/240 (11,255,309 n) → 156/240 (11,587,931 n, +2.96%)`（**`+4` 題**）。
    * **D12 Fortress (154)**：`11/154 (6,560,096 n) → 9/154 (6,625,328 n, +0.99%)`。
    * **300k Tactical (240)**：`172/240 (mean_d=17.45) → 175/240 (mean_d=17.48, Δd=+0.03)`（**`+3` 題**）。
    * **300k Fortress (154)**：`12/154 (mean_d=18.95) → 9/154 (mean_d=18.82, Δd=-0.13)`。
### 3. Colab 實戰 SPRT 驗證與回退結論
* **Colab 對戰結果**（`2T 500 ms/move, TT 64 MB`, `CONCURRENCY = 4`, `--sprt-elo0 0 --sprt-elo1 5`）：
  * 跑至 **162 局（81 對）**：**`New 75.0 - 87.0 Old`（`18W - 114D - 30L`，勝率 `46.3%`）**
  * **Elo 差距**：**`-25.8 ± 29.0`**、**`SPRT[0, +5] LLR = -0.73`**
* **處置結論**：❌ **初期實戰表現明顯偏弱，依使用者指示完整回退 [`search.py`](search.py#L2124) 與測試合約至 `Wave 4-16` 基準**（[`classical/`](.) 與 [`classical_old/`](../classical_old/) 保持完全一致），並進入靜態／對局 HCE 調參階段。

---

## Wave 4-19：靜態 HCE 再校準（`6f+6a+6e+2b+8`）、`generate_tunable_eval` 修復與基準同步（2026-12-13 — ✅ 已同步基準）

> **對照基準**：`Wave 4-16` [`classical_old/`](../classical_old/)。在對齊 SF11 威脅權重（`THREAT_*`）後，於 [`tuner/texel_tuner_runner.ipynb`](../../tuner/texel_tuner_runner.ipynb) 以 `STATIC_FEATURES_ONLY = True`、`USE_SF_LABELS = "auto"`（`SF_LAMBDA = 0.15`, `K_sf = 0.747`）對 66 組純靜態特徵實施第一輪再校準，接納 5 區候選並經 5,660 局對戰驗證無退化微升後同步基準。

### 1. 本輪接納區塊與 11 組常數變化（vs `Wave 4-16`）
* **已套用 5 個區塊**：
  1. `block6f_material`（`PASS` ✅）
  2. `block6a_knight`（`PASS` ✅）
  3. `block6e_pawn`（`PASS` ✅）
  4. `block2b_outposts_coordination`（`PASS` ✅）
  5. `block8_nbrq_joint_polish`（`CAUTION`：holdout `z=-27.85`、`val_pgn z=-19.67` 且 `castling!=0 z=-2.91` 雙向大勝，僅 `val_zurichess z=+3.62` / `castling!=0 z=+12.20`；手動確認套用）
* **11 組變動明細（[`constants.py`](constants.py) & [`tuner/constants_snapshot.py`](../../tuner/constants_snapshot.py)）**：
  * `MG_MATERIAL_VALUES`：`[100, 358, 366, 562, 1179, 0] → [100, 359, 365, 562, 1182, 0]`
  * `EG_MATERIAL_VALUES`：`[117, 419, 435, 695, 1315, 0] → [117, 416, 437, 702, 1322, 0]`
  * `PST_MG`：`118/384`（`L1=170`, 範圍 `[-5, +5]`）、`PST_EG`：`102/384`（`L1=112`, 範圍 `[-2, +2]`）
  * `BISHOP_PAIR_BONUS`：`[9, 14] → [10, 13]`、`REACHABLE_OUTPOST_BONUS`：`[13, 6] → [12, 6]`
  * `OUTPOST_BONUS_KNIGHT`（4 格微調：`+1/-1/-1/-1`）、`OUTPOST_BONUS_BISHOP`（`[2,1]: 6→5`）
  * `MINOR_BEHIND_PAWN`：`[6, 19] → [5, 18]`、`ROOK_ON_QUEEN_FILE`：`[4, 3] → [3, 3]`、`KING_PROTECTOR`：`[1, 1] → [2, 1]`
* **本輪未接納區塊診斷（作為 Wave 4-20 第二輪超參數修正依據）**：
  * `4a` 兵型（`REJECT`）：三驗證集全體大勝（holdout `z=-10.15`, `val_pgn z=-10.46`, `val_zurichess z=-17.58`），唯一崩潰為 `CONNECTED_BONUS_EG` 拖垮三邊 `pure king+pawns`（`+15.24 / +7.90 / +13.39`）→ 須改用 Section 10 拆分跑 `block4a_pawn_penalties` + `block4a_connected_mg`。
  * `1a` 通路兵（`CAUTION`：holdout `-4.38`、`val_pgn -5.67`，但 `zurichess +16.52`）、`6b_bishop`（`holdout -11.21, val_pgn -8.72, zurichess +8.18`）、`6c_rook`（`-14.88 / -3.36 / -7.54`，`val_pgn castling +4.42`）、`6d_queen`（`-25.94 / -20.49 / -3.94`，`zurichess castling +5.44`）。
  * 真退步拒絕：`3` 機動性（`val_pgn +3.89`, `zurichess +4.33`）、`5b` 兵盾/王PST（`val_pgn +3.38`, `castling +5.84`）、`7b` 主動權（`val_pgn +0.33`, `phase=0 +11.53`）；無操作：`1d`/`1e`（`NO-OP`）。

### 2. 工具修復、本地測試與 Colab 對戰驗收
* **Codegen 修復（`1bece1d`）**：修復 [`tuner/codegen/generate_tunable_eval.py`](../../tuner/codegen/generate_tunable_eval.py) 於 M5/M6 raw-pointer `@njit_sig` 下重建 `tunable_eval.py` 會產生 `eval_weights=None, theta` `SyntaxError` 的問題，補上 raw-pointer eval 保護與寫前 `ast.parse` 檢查；[`tests/test_tunable_eval_parity.py`](../../tests/test_tunable_eval_parity.py) 新增 `test_codegen_build_produces_valid_python_and_preserves_mirror`。
* **單元測試**：
  * `unittest`（`test_texel_parameterization`, `test_endgame_conformance`, `test_tunable_eval_parity`, `test_runtime_eval_weights`, `test_phase4_sf11_alignment`）：**91 / 91 OK（`48.459s`）**
  * `pytest tests/test_search_core_contracts.py -q`：**24 passed（`85.78s`）**
* **Colab 實戰對戰（`2T 500 ms/move, TT 64 MB`, `--sprt-elo0 0 --sprt-elo1 5`）**：
  * **5,660 局（2,830 對換先）**：**`New 2861.5 - 2800.5 Old`**（**`898W - 3927D - 835L`**，勝率 **`50.56%`**，淨勝 `+63` 局）
  * **Pentanomial `[LL, LD, DD/WL, WD, WW]`**：**`[40, 586, 1524, 631, 49]`**（`WW=49 > LL=40`、`WD=631 > LD=586`）
  * **Elo 差距**：Penta **`+3.87 ± 4.77`**（95% CI **`[-0.90, +8.64]`**）；WDL `+3.87 ± 5.01`（前半 `51.31%`、後半 `49.81%`）
  * **多區間 SPRT LLR**（`tools.match_core.SPRTTest`）：**`[-5, 0] = +5.38 H1 ✅`**、**`[-3, +3] = +3.92 H1 ✅`**、`[-2, +2] = +2.61`、`[-1, +3] = +1.94`、`[0, +5] = +1.15`、`[0, +10] = -1.91`
* **處置與同步**：✅ **依使用者明確指示將 Wave 4-19 成果同步至 [`classical_old/`](../classical_old/)**（`--sync` 更新 `constants.py`、清除 `291` 個過時快取檔，`--diff` 完全一致），並微調 [`tuner/texel_tuner_runner.ipynb`](../../tuner/texel_tuner_runner.ipynb) 第二輪超參數作為後續 Wave 4-20 起點。

---

## Wave 4-20：Section 10a 拆分靜態補調（`block4a_connected_mg + block6b_bishop_eg`）（2026-12-13 — ❌ H0 拒絕，維持 Wave 4-19 基準）

> **對照基準**：`Wave 4-19` [`classical_old/`](../classical_old/)。於 Colab 執行 [`tuner/texel_tuner_runner.ipynb`](../../tuner/texel_tuner_runner.ipynb) `# 10a` 拆分專調，驗證剩餘純靜態特徵是否仍有實戰增益。

### 1. 各拆分區塊 Gate 表現與微調幅度
* **`block1a_passed_tables_mild`（`CAUTION`，未套用）**：`holdout z=-3.37`、`val_pgn z=-3.83`（`castling!=0 z=+2.98`），但 `val_zurichess z=+17.64`。
* **`block4a_pawn_penalties`（`REJECT`，未套用）**：三驗證集整體皆大幅改善（`holdout z=-7.67`、`val_pgn z=-13.41`、`val_zurichess z=-10.03`），但 `holdout` 純兵殘局 `pure king+pawns` 仍退步（`z=+11.95`）。
* **`block4a_connected_mg`（`PASS` ✅，Colab 暫採）**：`CONNECTED_BONUS` `[0, 2, 7, 7, 8, 35, 68, 0] → [0, 2, 7, 7, 7, 34, 67, 0]`（`holdout z=-6.64`, `val_zurichess z=-14.54`, `val_pgn z=+1.07`）。
* **`block6b_bishop_eg`（`PASS` ✅，Colab 暫採）**：`PST_EG[BISHOP]` 僅 5 格各變動 `±1 cp`（`holdout z=-3.97`, `val_pgn z=-2.74`, `val_zurichess z=-2.74`）。

### 2. 純靜態 `0-ply` 與 Colab 實戰對戰結論
* **Colab `0-ply`（4,000 局, `--component-sample 400 --seed 402`）**：`1791W - 421D - 1788L`（`50.04%`, `Elo = +0.3 ± 10.2`, Penta `[1, 0, 1996, 1, 2]`）；差異僅 `changed 25/400 (6.2%)`、`MAE = 0.08 cp`、`Max |diff| = 5 cp`、`0-ply` 著法分歧率 **`0/200 (0.0%)`**，顯示靜態 Texel 調參於 `Wave 4-19` 後已達飽和邊際。
* **Colab 搜尋實戰 SPRT（`2T 500 ms/move, TT 64 MB`, `CONCURRENCY = 3`, `--sprt-elo0 0 --sprt-elo1 5`）**：
  * **1,696 局（848 對換先）**：**`222W - 1212D - 262L`**（得分率 **`48.82%`**，和棋率 `71.46%`）
  * **Elo 差距**：Penta **`-8.20 ± 8.33`**（95% CI `[-16.53, +0.13]`，`nElo = -16.27 ± 16.54`；前半 `49.2%`、後半 `48.5%`）
  * **Pentanomial `[0, 0.5, 1, 1.5, 2]`**：`[10, 196, 476, 156, 10]`
  * **多區間 SPRT**：**`[0, +5] = -2.96 H0 ❌`**（@847對）、**`[0, +10] = -7.31 H0 ❌`**（@422對）、`[-3, +3] = -2.72`、`[-5, 0] = -1.58`
* **處置結論**：❌ **實戰對戰表現不佳且靜態變動僅 `MAE = 0.08 cp` 已無邊際紅利，本波不合入本機倉庫**；[`classical/`](.) 與 [`classical_old/`](../classical_old/) 維持完全一致的 **`Wave 4-19` 基準**。靜態 66 組 Texel 調參階段至此宣告收斂，後續重心轉向 **對局式 Match-SPSA（[`tune_eval_match/`](../../tune_eval_match/README.md)）／搜尋結構改進（[`search.py`](search.py)）／搜尋參數 SPSA（[`tune_search/`](../../tune_search/README.md)）**。

---

## Wave 5-0：固定時間早停修復（P0）與解除 QSearch 5-ply 硬上限（W1）（2026-12-13 — ✅ 無退化驗證 & 已同步基準）

> **背景與設計**：承接 [`SEARCH_ANTI_HOLLOWING_PLAN_20261213.md`](SEARCH_ANTI_HOLLOWING_PLAN_20261213.md) 外部純 HCE 引擎實戰診斷，解決固定 `movetime` 僅耗時 ~334 ms（浪費 ~30% 時間）與 QSearch 5-ply 硬截斷問題。

### 1. 修改明細
* [`search.py`](search.py)：`iterative_deepening_search()` 區分固定 `movetime`（`is_fixed_movetime = optimum_time_ms <= 0 or optimum_time_ms >= maximum_time_ms`），固定配額下停用 `elapsed_time_ms * 2.0 > maximum_time_ms` 預測早停並補 `elapsed_time_ms >= maximum_time_ms` 保底。
* [`constants.py`](constants.py)：`MAX_QUIESCENCE_DEPTH: 5 → 32`（`_qs_in_check_raw` 上限隨動為 `64`）；同步放寬 [`tune_search/search_param_registry.py`](../../tune_search/search_param_registry.py) 上限至 `64` 並重產生 [`tuner/constants_snapshot.py`](../../tuner/constants_snapshot.py)。

### 2. 驗證、診斷與實戰紀錄
* **編譯與測試**：`parallel_warmup --workers 8` 耗時 `67.39s`（`Verify 6.75s`, `cache_files=435`, `warnings=0`）；`test_time_limit.py` `103.55 ms` 止搜；`test_search_core_contracts` + `test_search_p0_qs_depth` 全數通過。
* **`diagnostics.long_warm_bench`**：`16×16 @ D12` `Total = +2.66%`（`gm=1.0226`）；`8×16 @ 100k` 深度 `15.32 → 15.22`（`paired Δd = -0.102 ± 0.179`, `NPS +7.2%`）；240 戰術 EPD `159→156/240 (D12)`, `170→172/240 (300k)`；154 要塞 EPD `7→10/154 (D12)`, `14→13/154 (300k)`。
* **外部等節點對戰 Stash v37.0（200 局, `100k vs 100k`, `match_stash_p0_qs_100k.pgn`）**：**`121.5 / 200`（`79W 85D 36L`, `60.75%`, Elo `+75.88 ± 36.71`）**，平均深度 `16.43 vs 14.77`。
* **本機新舊自對弈**：
  * `new_vs_old_p0_qs_100k.pgn`（278 局 / 139 對, `100k nodes`）：`61W 145D 72L`（`133.5/278`, `48.02%`），Penta `[8, 38, 54, 35, 4]`，Elo `-13.75 ± 27.04`（95% CI `[-40.88, +13.20]`），`SPRT[-5,0]=-0.30`、`[-3,+3]=-0.44`。
  * `new_vs_old_qs32_vs_qs5_500ms.pgn`（602 局 / 301 對, `500 ms/move`，新舊皆含 P0 修復、純測 `QS 32 vs 5`）：`100W 404D 98L`（`302.0/602`, `50.17%`），Penta `[4, 60, 176, 52, 9]`，Elo `+1.15 ± 14.52`（95% CI `[-13.36, +15.67]`），`SPRT[-5,0]=+0.33`、`[-3,+3]=+0.13`；496 局搜尋統計耗時 `505.5 ms vs 505.5 ms`、深度 `19.89 vs 19.89`、節點 `294.3k vs 293.4k (+0.3%)`。
* **處置與同步**：✅ 確認無退化並已依使用者指示執行 `python tools/sync_classical_old.py --sync` 同步至 [`classical_old/`](../classical_old/)，作為後續 `Wave 5-1`（RFP / NMP 對齊）對照基準。

---

## Wave 5-1：W2 — RFP 與 NMP 純 HCE 對齊（2026-12-13 — ❌ 已回退至 Wave 5-0）

> **對照基準**：`Wave 5-0` [`classical_old/`](../classical_old/)。完整診斷與分析同步紀錄於 [`SEARCH_ANTI_HOLLOWING_PLAN_20261213.md`](SEARCH_ANTI_HOLLOWING_PLAN_20261213.md) §五。

### 1. 改動摘要
* [`constants.py`](constants.py)：`RFP_MAX_DEPTH: 16→8`、`NMP_VERIFICATION_DEPTH: 16→12`、`NMP_EVAL_MARGIN_MAX: 4→3`、`NMP_R_BASE: 7→4`、`NMP_R_DIV: 3→4`。
* [`search.py`](search.py)：RFP 新增 `side_non_pawn_count > 0` 護欄並修正 `d=1, improving=True` 零邊界；NMP 入口改為 `tt_refined_eval >= beta and static_score >= nmp_threshold`。

### 2. 診斷與實戰結果（雙軌一致否定）
* **`diagnostics.long_warm_bench`**：`48×24 @ D13` `Total = +19.74%`（`gm=1.1739`）；`16×24 @ 300k` 深度 `18.19 → 17.38`（`paired Δd = -0.810 ± 0.136`, `NPS +0.2%`）；240 戰術 EPD `159→158/240 (D12)`, `170→171/240 (300k)`；154 要塞 EPD `7→8/154 (D12)`, `14→8/154 (300k)`；冷態 48 題 `D12` `24→25/48 (+6.7% n)`（前 36 題 `22→24/36, +13.9% n`）。
* **外部基準（`MyEngine 500ms vs SF11 250ms`）**：
  * **Wave 5-0**（`match_sf11_w50_250ms.pgn`, 648 局 / 324 對）：`86W 378D 184L`（**`42.44%`, `-52.95 ± 15.93 Elo`**），Penta `[19, 114, 139, 50, 2]`，Depth `21.24 vs 18.34`（`445.5k vs 369.5k n`），敗局中 SF11 先見 `≥+1.50` 為 `172/185`（lag `13.23` plies）。
  * **Wave 5-1**（`match_sf11_w51_250ms.pgn`, 700 局 / 350 對）：`81W 373D 246L`（**`38.21%`, `-83.46 ± 17.44 Elo`**），Penta `[44, 126, 137, 37, 6]`，Depth `20.46 vs 18.41`（`434.8k vs 363.9k n`），敗局中 SF11 先見 `≥+1.50` 為 `233/246`（lag `12.80` plies）。
  * **差值**：**`-30.5 ± 23.6 Elo`**（`z = -2.53, p = 0.011`；`LL` 由 `19` 升至 `44`）。
* **Stash 37.0（`MyEngine 500ms vs Stash 250ms`, `match_stash_w51_250ms.pgn`, 128 局）**：`41W 70D 17L`（`59.38%`, `+65.92 ± 39.08 Elo`），Depth `20.51 vs 17.63`。
* **Colab 新舊自對弈（`2T 500 ms/move`, `--sprt-elo0 0 --sprt-elo1 5`）**：
  * `copy.ipynb`：516 局（258 對）`63W 362D 91L`（`47.29%`, **`-18.9 ± 16.3 Elo`**, `LLR = -1.77`）。
  * `main.ipynb`：530 局（265 對）`64W 386D 80L`（`48.49%`, **`-10.5 ± 15.4 Elo`**, `LLR = -1.17`）。
  * **合併 1,046 局（523 對）**：`127W 748D 171L`（`47.90%`, **`-14.6 ± 11.2 Elo`**, `LLR ≈ -2.94` 達 H0 拒絕水準）。
* **處置結論**：❌ **已完整回退至 `Wave 5-0` 基準**（還原 `constants.py`、`search.py`、`tuner/constants_snapshot.py` 與 `tests/test_search_core_contracts.py`，移除 `tests/test_search_wave5_1_rfp_nmp.py`），確認 `classical/` 與 `classical_old/` 邏輯完全一致；後續聚焦於「虛深 / 戰術漏算」取證（如 Game 4 / Game 39 的 LMR 過度減深與 `mate=0 vs 65`），而非粗放放寬 RFP/NMP 付出 `-0.8 ply` 深度代價。

---

## Wave 5-2 回退與 Fishtest Async SPSA 50 槽位管線重建（2026-12-13 — ✅ 0/0 等價驗證通過）

> **背景與決策**：Wave 5-2（`LMR_TABLE_SCALE_PERCENT: 113→105`, `LMR_TTPV_PV_BONUS: 1004→768`, `+(1 if is_pv else 0)`）於 Colab `tournament_colab_runner_se_multicut copy 7.ipynb` 初期 `22` 對（`44` 局）回報 `New 20.0 (2W 36D 6L), score=45.5%, Elo=-31.7 ± 43.1, SPRT LLR=-0.38`。依指示先完整回退 Wave 5-2 至 **Wave 5-0** 基準，並恢復零重編譯 `SearchContext.tune`（擴展至 `50` 槽位 `0..49`）與 Fishtest 風格 Async SPSA，供 8 核心 Colab 長距離聯合調優數千對自對弈。

### 1. 修改明細
* **Wave 5-2 回退**：[`constants.py`](constants.py) 還原 `LMR_TABLE_SCALE_PERCENT = 113`、`LMR_TTPV_PV_BONUS = 768`；[`search.py`](search.py) 移除 `_compute_lmr_reduction_jit` 的 `+ (1 if is_pv else 0)`；刪除 `tests/test_search_wave5_2_lmr.py`。
* **50 槽位 `SearchContext.tune`（零重編譯）**：
  * [`constants.py`](constants.py) 新增 `TUNE_*` 槽位 `0..49`、`TUNE_SIZE = 50` 及 `default_search_tune_array()`（含新增槽位 `44..49`：`RFP_MAX_DEPTH`, `RFP_NO_TT_PENALTY`, `PRUNING_HISTORY_THRESHOLD`, `LMR_TTPV_DECREASE_BASE`, `LMR_TTPV_PV_BONUS`, `STEP15_TTPV_REDUCTION`）。
  * [`engine_types.py`](engine_types.py) 擴增 `RAW_PTRS_LEN = 49`、`RP_TUNE = 48`、`SearchContextProxy.tune`、`_ctx_tune(ptrs)` 及 Lazy SMP helper `tune[:]` 同步。
  * [`search.py`](search.py) 與 [`search_heuristics.py`](search_heuristics.py) 全面改讀 `_ctx_tune(ptrs)`（`_score_one_quiet_core` 透過傳入 `t` 指標維持 30 參數以符合 CPython / Numba inline 限制）；更新 [`tune_eval_match/inprocess_match.py`](../../tune_eval_match/inprocess_match.py) `reset_ctx_tables()` 為 `clear_transposition_table` + `reset_search_context`。
* **Fishtest Async SPSA 升級**：
  * [`tune_search/search_param_registry.py`](../../tune_search/search_param_registry.py) 將槽位 `44..49` 升格為 runtime 並新增 22 軸 `fishtest_core` profile。
  * [`tune_search/search_tuner.py`](../../tune_search/search_tuner.py) 新增 `sample_pair_probe()`、`apply_pair_outcome()`、`_run_async_spsa()`、`--async-spsa`、`--r-scale`、`--checkpoint-every` 與完整 `--resume` 相容守衛；同時補上 [`tune_search/fishtest_spsa_colab_runner.ipynb`](../../tune_search/fishtest_spsa_colab_runner.ipynb)（8 核 Colab 一鍵流程）與 [`tests/test_async_spsa.py`](../../tests/test_async_spsa.py)。

### 2. 編譯、測試與 0/0 等價驗證
* **JIT 預編譯與快取**：`python -m chess_engine.classical.parallel_warmup --workers 8` 耗時 **`17.77s`**（`Verify: 5.23s`, `cache_files=406 (23.38 MiB)`, `warnings=0`, `0` `.numba.unresolved$`）。（註：同步清除了 `classical_old/__pycache__/` 中時間戳早於 Wave 5-0 `constants.py` 的過時 `.nb*` 快取並以 `parallel_warmup` 重建，未更動任何 `classical_old/*.py`。）
* **單元與合約測試**：`unittest`（`test_search_core_contracts`, `test_search_p0_qs_depth`, `test_search_param_registry`, `test_async_spsa`）**44 / 44 OK（`6.389s`）**；`tests/test_time_limit.py` **`104.27 ms` PASS**。
* **`diagnostics.long_warm_bench`（vs Wave 5-0 `classical_old/`）**：
  * `16×16 @ D12`（TT 保留）：Old `7,163,507` n → New `prod` **`Total = +0.00%` (`gm=1.0000`, `W/L=0/0`)**。
  * `8×16 @ 100k` 暖深度：`mean_d = 15.22 → 15.22`（`paired Δd = +0.000 ± 0.000`）。
  * `240` 戰術 EPD：`D12` `156/240 (11,602,516 n, +0.00%)`、`300k` `172/240 (mean_d=17.37, Δd=+0.00)`；`154` 要塞 EPD：`D12` `10/154 (6,503,881 n, +0.00%)`、`300k` `13/154 (mean_d=18.86, Δd=+0.00)`。

---

## Wave 5-3：Fishtest Async SPSA 候選 2（`v3 @ 160k avg50`）試驗合入與回退（2026-12-14 — ❌ 已回退至 Wave 5-0 常數）

> **調參來源**：三路過夜獨立 Async SPSA 合計 **`48,758` 對（`97,516` 局）**：
> * `fishtest_core_v1`（`80k, N=50k, r_scale=1.5`）：`20,101` 對（`40,202` 局，`mean_score=0.5004`），因 `r=1.5` 過衝僅作交叉參考。
> * `fishtest_core_v2`（`80k, N=50k, r_scale=0.4`）：`18,779` 對（`37,558` 局，`mean_score=0.5009`，`0` 次撞邊界）。
> * `fishtest_core_v3`（`160k, N=20k, r_scale=0.5`）：`9,878` 對（`19,756` 局，`mean_score=0.5031`，`0` 次撞邊界）。
> * 三路聯合顯著共識：`LMR_TABLE_SCALE_PERCENT`（`ALL+`, `z_all3=+3.13`, `z_v2v3=+2.68` → `116`）、`PRUNING_QUIET_SEE_MARGIN`（`ALL+`, `z_v2v3=+2.34` → `-28/-29`）、`NMP_BASE`（`ALL-`, `z_v2v3=-2.15` → `220..223`），且 `v3 @ 160k` 成功揪出 80k 線下壓 `RFP_BASE_MULT`（`150→144`）但在高深度應微幅放寬至 `155`（`z=+1.30`）的低節點偏差。

### 1. 修改明細（僅作用於 `classical/`，凍結 `classical_old/` 於 Wave 5-0）
* [`constants.py`](constants.py)（18 項更新，`RFP_NO_TT_PENALTY=-20`, `FP_MULTIPLIER=96`, `PROBCUT_MARGIN=170`, `NMP_DEPTH_COEF=12` 維持不變）：
  * LMR：`LMR_TABLE_SCALE_PERCENT: 113→116`、`LMR_NOT_IMP_NUM: 205→203`、`LMR_BASE_OFFSET: 432→433`、`LMR_TTPV_DECREASE_BASE: 2048→2023`、`LMR_TTPV_PV_BONUS: 768→753`、`LMR_CUTNODE_BONUS: 1833→1874`、`LMR_NO_TTMOVE_BONUS: 1068→1050`、`LMR_HISTORY_SCALE: 198→203`、`LMR_DIVISOR_DEPTH_STEP: 128→124`。
  * 剪枝 / QS / NMP：`PRUNING_QUIET_SEE_MARGIN: -36→-28`、`STEP15_TTPV_REDUCTION: 929→974`、`RFP_BASE_MULT: 150→155`、`RFP_SCORE_BETA_WEIGHT: 412→389`、`RAZORING_COEFF: 506→525`、`FP_BASE: 165→167`、`LMP_SCALE_PERCENT: 165→166`、`QS_SEE_THRESHOLD: -86→-77`、`NMP_BASE: 230→223`。
* 同步 [`tuner/constants_snapshot.py`](../../tuner/constants_snapshot.py)（`0` 個 `@njit` 快取失效），並更新 [`tests/test_search_core_contracts.py`](../../tests/test_search_core_contracts.py)、[`tests/test_search_param_registry.py`](../../tests/test_search_param_registry.py) 與 [`tests/test_async_spsa.py`](../../tests/test_async_spsa.py)。

### 2. 編譯、測試與實戰驗證結果（❌ 已回退至 Wave 5-0 常數）
* **JIT 與離線診斷**：`parallel_warmup --workers 8` `24.19s`；`16×16 @ D12` `Total = -3.17%`、`8×16 @ 100k` `Δd = +0.172 ± 0.192`、D12 戰術 `156 → 162/240`，但 300k 戰術 `172 → 169/240`、要塞 `13 → 9/154`。
* **Colab 新舊實戰對戰**（`tournament_colab_runner_se_multicut copy 8.ipynb`, `500 ms/move, 2T, TT 64 MB`）：**`326` 局（`163` 對）`41W 234D 51L`（`48.5%`, `Elo = -10.7 ± 20.0`, `SPRT[0,+5] LLR = -0.71`）** — 顯示既有 22 軸常數已處於平坦局部最優解（`obs_sd / exp_sd = 1.000`），單靠調參無法突破戰術漏算（如 `mate = 0 vs 65`）。
* **處置**：已將上述 **18 項常數全數還原至 Wave 5-0 基準**（保留 `50` 槽位 `SearchContext.tune` 與 Fishtest Async SPSA 管線），並轉入 **Wave 5-4** 結構性戰術補強。

---

## Wave 5-4：QSearch `q_ply == 0` 靜態將軍＋SF11 `evasionPrunable`（2026-12-14 — ❌ 已回退，保留 `core.py` Perft 修復）

> **上游參考核實（SF19 vs SF11）**：
> * **Stockfish 19（[`stockfish_repo/src/search.cpp`](../../stockfish_repo/src/search.cpp#L1653)、[`movepick.cpp`](../../stockfish_repo/src/movepick.cpp#L287)）已無 QSearch `q_ply == 0` 靜態將軍**：`qsearch()` 移除 `depth` 參數、`MovePicker` 僅保留 `QSEARCH_TT → QCAPTURE_INIT → QCAPTURE`（`movegen.cpp` 亦刪除 `generate<QUIET_CHECKS>`），僅靠 NNUE 與深度搜尋補齊。
> * **Stockfish 11（純 HCE，[`stockfish_11/src/search.cpp`](../../stockfish_11/src/search.cpp#L1391)、[`movepick.cpp`](../../stockfish_11/src/movepick.cpp#L252-L266)、[`movegen.cpp`](../../stockfish_11/src/movegen.cpp#L283)）完整保留 QSearch 雙層深度**：TT 區分 `DEPTH_QS_CHECKS = 0`（`inCheck || depth >= 0`）與 `DEPTH_QS_NO_CHECKS = -1`（`depth < 0`），於 `depth == 0`（`q_ply == 0`）在吃子之後懶產生 `QUIET_CHECKS`（含直接將軍、閃將與騎士欠升變），繞過 Delta Pruning 並施以 `see_ge(move, 0)` 篩選；同時被將軍節點採用 `evasionPrunable`（僅當 `(!inCheck || evasionPrunable) && !see_ge(0)` 時剪除負 SEE 非吃子逃將，**絕不在敗著吃子逃將設下 `not is_loss(best_eval)` 後盲目略過安全王躲避／安全擋將**）。

### 1. 修改明細（僅作用於 `classical/`，凍結 `classical_old/` 於 Wave 5-0）
* [`constants.py`](constants.py)：還原 Wave 5-3 18 項常數至 Wave 5-0 數值並新增 `ENABLE_QS_QUIET_CHECKS = True`；同步 [`tuner/constants_snapshot.py`](../../tuner/constants_snapshot.py)。
* [`transposition_table.py`](transposition_table.py)：維持 16 位元組佈局並將 `tt_entry_dtype['depth']` 由 `uint8` 轉為 `int8`，支援儲存 `DEPTH_QS_NO_CHECKS = -1`、`DEPTH_QS_CHECKS = 0` 與主搜尋 `1..127`；同步更新 `_read_verified_slot`、`_write_tt_entry`、`clear_transposition_table`、`_pack_tt_words`、`_verify_tt_words`、`penalize_tt_raw`（僅對 `depth > 0` 衰減，保留 `-1`）與 `store_tt_raw`。
* [`move_generator.py`](move_generator.py) 與 [`parallel_warmup.py`](parallel_warmup.py)：新增零 NRT `_emit_pawn_knight_promos`、`generate_quiet_checks_raw`（`fn_sym="chess_fn_gen_qchecks"`）及 `generate_quiet_checks_buffer`，產生所有合法／偽合法非吃子將軍（兵單雙推直將／閃將、底線升變騎士直將、`N/B/R/Q` 直將與閃將、王閃將，排除吃子、易位與 R/B/Q 升變），並納入 `parallel_warmup` DAG 與符號註冊。
* [`search.py`](search.py)：
  * `_qs_in_check_raw`：移除在 `not is_loss(best_eval)` 下無條件跳過所有非吃子逃將的舊限制，改為對齊 SF11 `evasionPrunable`（僅當 `(q_ply != 0 or qs_legal_moves_seen > 2) and qs_from_sq != our_king_sq_qs` 時以 `SEE >= 0` 過濾負 SEE 擋將，保留所有安全王逃與安全擋將，杜絕靜態將軍配對時誤判白贏高價子）。
  * `_quiescence_search_raw`：TT 截斷守衛要求 `qs_tt_depth >= 0 or (q_ply > 0 and not is_currently_in_check)`（或關閉旗標），回寫深度於 `q_ply == 0` 為 `0`、`q_ply > 0` 為 `-1`；無吃子時於 `q_ply == 0` 不再早退，而在 Stage 1 吃子未發生 Beta 截斷時執行 Stage 2 `generate_quiet_checks_raw`（TT 著法移至首位、合法性檢查、略過 Delta/LMP 並執行 `SEE >= 0`）。
* [`core.py`](core.py)：將 `_perft_jit_rec`、`_perft_jit`、`_perft_divide_jit` 改為 `cache=False`，修復原遞迴 `@njit(cache=True)` 無顯式簽名在寫入 `.nbc` 後於第二進程暖載引發 `.numba.unresolved$` access violation 的問題。
* 測試與合約：還原 [`tests/test_search_core_contracts.py`](../../tests/test_search_core_contracts.py)、[`tests/test_search_param_registry.py`](../../tests/test_search_param_registry.py) 與更新 [`tests/test_async_spsa.py`](../../tests/test_async_spsa.py)；新增 [`tests/test_search_wave5_4_qs_checks.py`](../../tests/test_search_wave5_4_qs_checks.py)（6 項：Wave 5-3 回退核對、`generate_quiet_checks_buffer` 18 盤面 Oracle 精準等價、TT `-1` vs `0`、`q_ply == 0` 靜態將殺與皇家捉雙、抗幻覺逃將驗證、`.nbc` 零 `.numba.unresolved$`）。

### 2. 編譯、測試與診斷基準（vs Wave 5-0 `classical_old/`）
* **JIT 與快取**：`python -m chess_engine.classical.parallel_warmup --workers 8` 耗時 **`36.27s`**（`Verify: 5.52s`, `cache_files=482 (30.82 MiB)`, `warnings=0`, `0` `.numba.unresolved$`）。
* **單元測試／限時／Perft**：
  * `unittest`（`test_search_core_contracts`, `test_search_p0_qs_depth`, `test_search_param_registry`, `test_async_spsa`, `test_search_wave5_4_qs_checks`）：**50 / 50 OK（`6.221s`）**。
  * `tests/test_time_limit.py`：**`108.38 ms` PASS**。
  * Perft depth 5：Startpos **`4,865,609 -> OK`**（`0.144s`）、Kiwipete **`193,690,690 -> OK`**（`1.704s`, `113.8M NPS`）。
* **`diagnostics.long_warm_bench`**：
  * `16×16 @ D12`（TT 保留）：Old `7,163,507` n → `prod` **`Total = +5.54%`**（`gm=1.0439`, `gm_ply=1.0195`, `W/L=119/128`, `Early -4.20%`, `Mid +15.01%`, `Late +6.51%`）。
  * `8×16 @ 100k` 暖深度：`mean_d = 15.22 → 15.27`（`paired Δd = +0.055 ± 0.181`, **`NPS 1,010,091 → 1,045,193 (+3.5%)`**）。
  * `240` 戰術 EPD：`D12` **`156 → 159/240（+3 題, 11,709,551 n, +0.92%）`**、`300k` `172 → 169/240 (mean_d 17.37 → 17.32, Δd=-0.05, NPS +1.0%)`。
  * `154` 要塞 EPD：`D12` **`10 → 12/154（+2 題, 6,904,277 n, +6.16%）`**、`300k` `13 → 11/154 (mean_d 18.86 → 18.91, Δd=+0.06, NPS +0.8%)`。
* **Game 4 實盤鐵證**（`1k3r2/2p3q1/3p4/1BPP3n/1P2P2P/Q3B2b/2K3p1/5nR1 w - - 2 34`）：
  * **Wave 5-0（`classical_old`）**：`d=8..14`（至 `45,529 n`）全面失明（`c5d6 -150 cp`）。
  * **Wave 5-4（`classical`）**：**於 `d=9（12,065 n）` 即看穿 `b5c6（+626 cp）`**（與 **SF11 `d=9` 同深度發現**！`d=14` 穩定 `b5c6 +875 cp`, `42,259 n`）。
* **實戰驗證與回退結論（❌ 已回退至 Wave 5-0）**：
  * **SF11 `500ms vs 250ms`**（[`match_sf11_w5-4_250ms.pgn`](../../tournament_analysis/tournament_analysis/match_sf11_w5-4_250ms.pgn), 340 局）：`48W 177D 115L`（**`40.15%`, `Elo = -69.4 ± 25.5`**, `penta=[20, 57, 67, 22, 4]`），較 **Wave 5-0 合併基準 1,454 局**（[`match_sf11_w50_250ms.pgn`](../../tournament_analysis/tournament_analysis/match_sf11_w50_250ms.pgn) + [`match_sf11_spsa_250ms.pgn`](../../tournament_analysis/tournament_analysis/match_sf11_spsa_250ms.pgn)：`200W 853D 401L`, **`43.09%`, `Elo = -48.3 ± 11.4`**）落後約 **`-21.1 ± 27.9 Elo`**（平均深度 `21.62 → 21.34 (-0.28 ply)`）。
  * **Colab 新舊自對弈**（`tournament_colab_runner_se_multicut copy 7.ipynb`, 62 局 / 31 對）：`6W 49D 7L`（`49.2%`, `Elo = -5.6 ± 39.6`, `LLR = -0.10`）。
  * **回退確認**：已將 `constants.py`、`transposition_table.py`、`move_generator.py`、`parallel_warmup.py`、`search.py` 與對應測試還原至 **Wave 5-0**（`a9a9a33`），**保留 `core.py` 的 `cache=False` Perft 修復**；重建快取 `parallel_warmup 34.41s (warnings=0)`、`unittest` **44 / 44 OK（`2.839s`，`test_wave5_0_bit_identical_parity` 恢復 `0/0` 等價）**、`test_time_limit.py` `101.74 ms` PASS、Perft d5 Startpos (`4,865,609`) & Kiwipete (`193,690,690`) 全過；並依敗局拆解數據（`185` 敗局中 **`61.6%` 為中局漸進局面壓制、`21.6%` 為殘局落敗、`16.8%` 才是突發戰術跳變**）轉向 **方向 A：SF11 vs MyEngine HCE 逐項評估拆解**。

---

## Wave 6-0：方向 A 十項 HCE 拆檢修復＋128 槽位擴充＋Fishtest Async HCE SPSA（2026-12-14）

> **背景拆檢（328 盤面 SF11 `eval` trace）**：將 `Pieces` 從 `Mobility` 徹底分離後，與 SF11 落差前三名為 `KingSafety`（`RMSE_MG = 47.8 cp`, `sdR_MG = 0.85`）、`Pieces`（`r = 0.852/0.811`, `RMSE = 19.1/20.9 cp`）與 `Passed`（`r = 0.950`, `sdR = 0.81–0.86`, `RMSE = 17.8/19.8 cp`），另有 `Space`（`sdR_MG = 0.34`）。

### 1. HCE 修正與運行期 128 槽位擴充
* **SF11 `kingRing` 雙兵攻統計順序修復**（[`evaluation.py`](evaluation.py)、[`tuner/tunable_eval.py`](../../tuner/tunable_eval.py)）：在 `_eval_mob_att_core_ptr` 改於**未裁切** `~double_pawn` 前之 `w_raw_kz`/`b_raw_kz` 統計敵兵攻入王環數，對齊 SF11 [`evaluate.cpp:241-247`](../../stockfish_11/src/evaluate.cpp#L241-L247)（並將 `kaws`/`piece_swar` 打包為 Tuple 以避開 Python 3.10 >30 參數 `CALL_FUNCTION_EX` 在 Numba `inline='always'` 的編譯限制）。
* **Pawn Table 快取失效補強**：[`tune_eval_match/inprocess_match.py`](../../tune_eval_match/inprocess_match.py) `set_eval_params` 於寫入 `eval_weights` 時一併清空 `pawn_table_keys` 與國王快取欄，避免更換 `SHELTER_*`/`BLOCKED_STORM*` 時沿用舊盾快取。
* **擴充 `eval_weights` 至 128 槽位全滿（`0..127`）**：[`eval_weights.py`](../../tune_eval_match/eval_weights.py)、[`evaluation.py`](evaluation.py)、[`pawns.py`](pawns.py)、[`export_constants.py`](../../tune_eval_match/export_constants.py) 接入 12 組 `Pieces`/`Coordination` 權重（`99..122`）、`KING_PAWN_DIST_PENALTY_EG`（`123`）與 4 項 `INITIATIVE_*`（`124..127`）；預設值維持 `0/0` 等價且無任何結構體佈局變動。

### 2. Fishtest Async HCE SPSA 系統（[`tune_eval_match/`](../../tune_eval_match/README.md)）
* [`param_config.py`](../../tune_eval_match/param_config.py)：補齊全 128 槽規格、導入 Fishtest `ASYNC_CANONICAL_R_END = 0.002`、相容 `get_spec`，並新增 5 組實戰調優組合（`hce_core_async`, `hce_ks_space`, `hce_pieces`, `hce_endgame_passed`, `hce_material_imb`）。
* [`spsa_match.py`](../../tune_eval_match/spsa_match.py)：新增 `--async-spsa`、`HCEAsyncSPSAOptimizer`（`classic_fishtest_v5`）、8 執行緒 `nogil` 換先配對池與嚴格 `--resume` 檢查（完整保留舊版批次 L1/L2 模式）。
* [`summarize_run.py`](../../tune_eval_match/summarize_run.py) & [`fishtest_hce_spsa_colab_runner.ipynb`](../../tune_eval_match/fishtest_hce_spsa_colab_runner.ipynb)：實作 Drive FUSE 斷行自動搶救、`RW1s%`、`drift_z`、顯著門檻過濾候選（`significant_params`）、尺度飄移警報（`scale_drift_summary`）、多路 **Stouffer `meta_z`** 共識與 8 核 Colab 一鍵執行／SPRT／匯出工作台；新增 [`tests/test_async_hce_spsa.py`](../../tests/test_async_hce_spsa.py) 驗證全數行為。
* 同步與驗證：`tuner.sync_constants_snapshot`、`tuner.codegen.generate_tunable_eval`、`parallel_warmup --workers 8` **`24.05s`**（`cache_files=606`, `warnings=0`, `0` `.numba.unresolved$`）、`test_time_limit.py` `100.94 ms`、`unittest` 8 套件 **100 / 100 OK**；`classical_old/` 維持凍結（Wave 5-0）。

---

## Wave 6-1：Fishtest Async HCE SPSA（`hce_core_async` 26 維）首輪階段驗證與方法論教訓（2026-12-15 ~ 16，進行中）

### 1. 基準同步與 Async HCE SPSA 系統修正（Commit `d68bd44`）
* **經授權同步 `classical_old/`**：執行 `python tools/sync_classical_old.py --sync-code` 同步 7 支檔案，將 Wave 6-0 的 SF11 `kingRing` 雙兵統計順序修正與 `50` / `128` 槽位可調管線納入凍結基準（預設權重下搜尋行為與 `classical/` 完全一致）。
* **`penta` 視角與日誌修正**（[`tune_eval_match/spsa_match.py`](../../tune_eval_match/spsa_match.py)）：修正 `match["penta"]` 原以 `pts_minus` 視角計算導致報表左右鏡像的問題，統一改為 `pts_plus * 2.0`（對齊 `score_plus` / `mean_score`）；`start`/`resume` 紀錄同步寫入 `"seed"`。
* **跟進 Stockfish Fishtest `last` 候選輸出**（[`tune_eval_match/summarize_run.py`](../../tune_eval_match/summarize_run.py)、[`export_constants.py`](../../tune_eval_match/export_constants.py)、[`tools/run_eval_param_match.py`](../../tools/run_eval_param_match.py)、[`fishtest_hce_spsa_colab_runner.ipynb`](../../tune_eval_match/fishtest_hce_spsa_colab_runner.ipynb)）：實證爬坡期 `tail_avg` 會產生 lag bias 並將有效推進拉回原點，改以 SF 風格最新 `theta`（`latest_params` / `latest_significant_params` 及多跑 `meta_latest_*`）為主候選；Colab Cell 5 補入獨立 `SEED` / `OPENING_SEED` 欄位與預設 `R_SCALE = 3.0`。

### 2. 三路 Async HCE SPSA 觀測與階段共識（2026-12-15）
* **三路匯總（合計 `14,148` pairs / `28,296` 局，`opening_seed=20260804`）**：
  * `hce_core_v1`（`80k, r=2.0`）：`4,384 / 40,000` pairs（`mean_score = 0.5031, z = +0.83`）— 斷線待續。
  * `hce_core_v2_n200k`（`200k, r=2.0`）：`1,965 / 40,000` pairs（`mean_score = 0.5109, z = +2.12`）— 斷線。
  * `hce_core_v3_n200k`（`200k, r=3.0`）：續跑至 **`10,342 / 40,000` pairs（`25.86%`, 20,684 局, `mean_score = 0.5019, z = +0.83`）**。
* **三路 Stouffer `meta_z` 共識（14,148 pairs）**：
  * 三跑 `ALL+` 強訊號（`|meta_z| > 3.0`）：`KING_DANGER_OUT_MG_NUM`（`+4.33`, `120→136`）、`WEAK_QUEEN_MG`（`+3.55`, `21→26`）、`SAFE_CHECK_QUEEN`（`+3.10`, `356→401`）。
  * 次強同向軸：`SAFE_CHECK_KNIGHT`（`-1.77`, `463→430`）、`SPACE_BONUS_DIVISOR`（`-1.74`, `15→13`）、`KING_ATTACK_WEIGHT_Q`（`+1.47`, `20→24`）、`SPACE_SCALE_DIVISOR`（`-1.45`, `6→5`）、`PASSED_DYNAMICS_MULT`（`+1.42`, `4→5` 對齊 SF11）。
  * 初期大樣本後成功濾除偽訊號：`KING_PROTECTOR_EG` 與 `KING_DANGER_OUT_EG_NUM` 皆轉為方向分歧（`mix`）。

### 3. 實戰對照實驗：4 維殘缺抽樣（❌）vs 完整 26 維整包套用（✅）

> 基準皆為 `d68bd44` `classical_old/`。

| 候選組態 | 測試環境 | 局數（對） | 戰績 (W-D-L / 得分率) | Pentanomial `[LL,LD,DD/WL,WD,WW]` | Elo (95% CI) | SPRT LLR (`[0,+5]`) | 結論 |
| :--- | :--- | ---: | :--- | :--- | :---: | :---: | :--- |
| **`b861772`（僅抽 4 維）**<br>`SAFE_CHECK_QUEEN=431`, `KING_DANGER_OUT_MG_NUM=136`, `SPACE_BONUS_DIVISOR=11`, `THREAT_SAFE_PAWN_MG=73` | Colab `500ms × 2T, 64MB TT` | 1,074 (537) | `134-770-170` (`48.3%`) | — | **`-11.7 ± 11.0`** | `-2.64` | ❌ 單邊王安全共振失衡 |
| **`cf2579b`（`v3 @ 10,342 pairs` 完整 26 維 `latest`）** | **本地 `200k` 固定節點**（[`n200k_v3_26d_vs_old.pgn`](../../tournament_analysis/n200k_v3_26d_vs_old.pgn)） | 1,000 (500) | **`215-612-173` (`52.10%`)** | **`[11, 111, 223, 135, 20]`** | **`+14.6 ± 13.1`** | **`+1.37`** (`[0,+10]=+2.17`, `[-5,0]=+1.93`, `[-3,+3]=+1.98`) | ✅ 95% CI 全大於 0 |
| **`cf2579b`（同上完整 26 維）** | Colab `500ms × 2T, 64MB TT`（[`copy 7.ipynb`](../../tournament_colab_runner_se_multicut%20copy%207.ipynb)，進行中） | 266 (133) | **`42-192-32` (`51.9%`)** | — | **`+13.1 ± 22.0`** | **`+0.46`** | ⏳ 穩定遷移至長時控（較 4 維翻轉 `+25 Elo`） |
| **`cf2579b`（同上完整 26 維）** | 0-ply 純靜態（[`eval_only_v3_26d_vs_old.pgn`](../../tournament_analysis/eval_only_v3_26d_vs_old.pgn)） | 2,000 (1,000) | `859-220-921` (`48.45%`) | `[93, 62, 731, 42, 72]` | `-10.8 ± 9.4` | `-2.89` | ⚠️ 證實 0-ply 無法評測搜尋耦合權重 |

* **4 維退步機制拆解**（250 盤面 `hist_diag_puzzles_500.epd` 靜態分析）：[`evaluation.py`](evaluation.py) 中局王安全採 `king_danger² × KING_DANGER_OUT_MG_NUM` 平方乘法模型；單抽 `SAFE_CHECK_QUEEN (356→431, std=11.59 cp)` 與 `KING_DANGER_OUT_MG_NUM (120→136, std=13.69 cp)` 造成乘積共振（合併 `std = 23.54 cp`、`p95 = 57.1 cp`、`max = 110 cp`，28.8% 局面偏移 ≥ 15 cp），同時卻捨棄了 `v3` 用於對沖平衡的 `SAFE_CHECK_KNIGHT (463→410)` 與 `KING_DANGER_THRESHOLD (66→64)`，導致長時控虛假棄子與剪枝門檻錯位。

### 4. 核心工程與調參經驗總結
1. **SPSA 必須「整包套用與送測」**：高耦合區塊（特別是平方放大的王安全）不可只挑 3–4 個高 `z` 軸拆出，必須連同補償／降權軸一起送實戰。
2. **嚴禁以 0-ply `eval_only_match` 作為 SPSA 權重門檻**：0-ply 和棋率僅 11%、缺乏搜尋保護，`eval_only`（`-10.8 Elo`）會誤殺真實搜尋明確 `+14.6 Elo` 的動態評價改進；應以 `200k` 固定節點 + `500ms` 實戰為準。
3. **跟進 SF Fishtest 採用 `latest` 而非 `tail_avg`**：參數還在單調爬坡期時，50% 線性尾部平均會將進度拉回原點；取最新 `theta` 搭配小學習率更能即時保留有效方向。
4. **訓練節點不可過淺**：`80k` 容易在早盤過度拉高靜態王攻係數，而 `200k + r_scale=3.0`（即便是 25.8% 進度的 `10,342 pairs`）已證明能以幾乎零衰減遷移到 `500ms × 2T`（`+14.6 → +13.1 Elo`）。
5. **多開與續跑紀律**：多開獨立 run 必須各自指定不同 `--seed` 與 `--opening-seed`；`--resume` 時須維持原 `nodes`、`r_scale`、`concurrency` 一致，且 `--iters` 代表「本輪新增 pairs」（應設為 `SCHEDULE_ITERS - done_iters`）。

---

## 2026-12-21 ~ 2026-12-22：SF11 評估對齊 + Zero-Tree-Change NPS 優化（Plan B 接納並同步）與 `threats_core_v1` 結案

### 1. SF11 評估修復與 NPS 微優化對戰總表

| 候選分支 / 提交 | 內容摘要 | 對戰基準 / 條件 | 局數（pairs） | W-D-L（勝率） | Penta `[LL,LD,DD/WL,WD,WW]` | Elo ± 95% CI | 結論 |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| `9ae6251` | KP 競速 cap（Fix-1）+ quiet FP `lmr_d>=0` clamp（Fix-2） | vs `cf2579b` / 本機 500ms | 1,004 (502) | `140-719-145` (`49.75%`) | `[11, 90, 304, 87, 10]` | `-1.73` | ❌ Fix-2 滿子力中局淨輸 `-14`，剔除 |
| `5271c5f` (`SF11 K+P`) | 移除純王兵方格捷徑 + `INITIATIVE_NO_NPM_WEIGHT_EG=29` | vs `9ae6251` / Colab 500ms | 4,392 (2,196) | `629-3127-636` (`49.92%`) | — | `-0.6 ± 5.5` | ⚪ `[-5,0] LLR=+1.31`，保留 |
| `35895f9` (`A1–A3`) | `KBPsK`/`KQKRPs`/fast-path + 拔重複 `rule50` 衰減 + 100cp 尺度 | vs `5271c5f` / Colab 500ms | 1,002 (501) | `146-703-153` (`49.7%`) | — | `-2.4 ± 11.8` | ❌ `[0,5] LLR=-0.80`，疑 `A2` 放寬殘局，剔除 |
| `382035e` (`A4–A5`) | 通路兵王距無截斷（`max_dist=5`, `±500`）+ SF11 閃將阻擋 | vs `35895f9` / 本機 500ms | 2,000 (1,000) | `316-1370-314` (`50.05%`) | `[18, 202, 560, 200, 20]` | `+0.35 ± 8.01` | ⚪ `[-5,0] LLR=+0.85`，保留 |
| `9285f04` (`nps-opt`) | LPH magic shift / check-filter / `c0+c6` 重用（零搜尋樹改變） | 30/30 搜尋樹位元一致 | — | — | — | NPS `+0.0%~+0.8%` | ✅ 零風險保留 |
| `31bbfbe` (Full Bundle) | 上述 5 項全包 | vs `cf2579b` / 本機 300ms | 914 (457) | `152-582-180` (`48.47%`) | `[13, 114, 229, 90, 11]` | `-10.6 ± 12.9` | ❌ 滿子力中局淨輸 `-19`，不採用 |
| **`ec1212f` (Plan B)** | **`SF11 K+P` + `A4–A5` + `nps-opt`（剔除 Fix-2 與 `A1–A3`）** | vs `cf2579b` / Colab 500ms × 2T, TT 64MB | **3,524 (1,762)** | **`594-2398-532` (`50.88%`)** | **`[31, 346, 953, 394, 38]`** | **`+6.11 ± 6.15`** | **✅ 接納並同步 `classical_old/`** |

* **Plan B (`ec1212f`) 多視窗 SPRT 結果**（`sf11_plan_b_vs_cf2579b_500ms.pgn`）：`LLR[-5, 0] = +4.37`（H1✅）、`LLR[-3, +3] = +3.72`（H1✅）、`LLR[0, +5] = +1.83`、`LLR[0, +10] = +1.13`、`LLR[-1.75, +0.25] = +1.39`。
* **操作與驗證**：已 fast-forward 合併 `exp/sf11-plan-b-vs-cf2579b` (`ec1212f`) 進入 `main`，並以 `python tools/sync_classical_old.py --sync` 將 `classical_old/` 同步至 `ec1212f`（`constants.py`、`evaluation.py`、`search.py`、`search_heuristics.py` 四檔 `--diff` 完全一致，AST 通過，`CRCRLF=0`）。

### 2. `threats_core_v1_n100k` Async SPSA 結案（❌ 平頂不採用）
* **SPSA 統計**（`24,914 / 25,000` unique pairs, 49,828 局, `active=25.82h`）：`Omnibus χ²=13.74 (dof=15, ratio=0.92, p=0.546)`、`0/15` 軸 `|z|>=2.0`、`q_FDR >= 0.619`、`Half-Split r=-0.358 (p=0.190)`。
* **SPRT 驗證**（`sprt_validation_latest.json`, `200k nodes`, 2,000 局 / 1,000 pairs）：`49.95%`、**`-0.35 ± 8.93 Elo`**、`Penta=[30, 230, 477, 238, 25]`、`LLR[0,+5]=-0.69`、`LLR[0,+10]=-2.57`。
* **本機 `500ms` 複驗最終結果**（[`500ms_threats_v1_vs_cf2579b.pgn`](../../tournament_analysis/500ms_threats_v1_vs_cf2579b.pgn), `exp/threats-v1-vs-cf2579b` / `053a8b2`, 1T, TT 64MB）：**4,000 局（2,000 pairs）**，`630W-2735D-635L`（`49.94%`），**`-0.43 ± 5.80 Elo`**，`Penta=[40, 421, 1085, 412, 42]`，`LLR[0,+5]=-1.67`、`LLR[0,+10]=-6.20`（H0❌）、`[-3,+3]=-0.30`、`[-5,0]=+1.18`（NPS `939,682` vs `939,671`，深度 `22.05` vs `22.04`）。
* **跨時控合併**（`200k` 2,000 局 + `500ms` 4,000 局 = **6,000 局 / 3,000 pairs**）：Pooled `Penta=[70, 651, 1562, 650, 67]`（`49.94%`），**`IVW Elo = -0.41 ± 4.86 Elo`**（`Cochran Q = 0.000, df=1, p=0.9872`），Pooled `LLR[0,+5]=-2.34`、`LLR[0,+10]=-8.71`（H0❌）→ **正式結案棄用，不合併**。

---

## 2026-12-22 ~ 2026-12-23：`material_imb_v2_n100k`（12 維）Async SPSA 與 `iter=6566` Omnibus 峰值（✅ 接納並同步 `classical_old/`）

### 1. SPSA 訓練摘要（`fishtest_hce_spsa_colab_runner.ipynb` / `spsa_log (5).jsonl`）
* **設定**：`block=material_imb_v2`（12 維）、`nodes=100,000`、`r_scale=1.5`、`A_ratio=0.1`、`concurrency=8`、`tt_mb=16`、`schedule=15,000 pairs`（實收 `14,967` 筆更新）。
* **關鍵節點**：
  * `iter=6566`（有效 Omnibus 最高點，排除 `iter=10` 極早期樣本雜訊）：**`χ²=24.52 (dof=12, ratio=2.0435, p=0.01726)`**；`IMBALANCE_SCALE_MG (+2.90)`、`TEMPO_BONUS (+2.27)`、`MAT_N_EG (-1.97)`、`INITIATIVE_OFFSET_EG (+1.75)`。
  * `iter=10,360`（中期快照，`5295db3`）：`χ²=13.77 (ratio=1.15, p=0.3155)`、`half_split_r=-0.133`。
  * `iter=15,000`（終點）：`χ²=16.08 (ratio=1.3402, p=0.1875)`；後半段 `MAT_Q_EG` 單獨拉升至 `1340 (+18)`（`dz_H1=+0.25, dz_H2=+2.50`）。

### 2. 三場獨立隔離對戰總表（全部 vs Plan B 基準 `classical_old/`）

| 候選版本 | 環境 / PGN | 局數（pairs） | W-D-L（勝率 / 淨勝） | Penta `[LL,LD,DD/WL,WD,WW]` | Elo ± 95% CI（penta） | 多視窗 SPRT LLR | 結論 |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- | :--- |
| **`10,360` latest** (`5295db3`, 12 軸) | Colab `500ms × 2T, 64MB`（[`material_imb_v2_10360_vs_old_500ms.pgn`](../../tournament_analysis/material_imb_v2_10360_vs_old_500ms.pgn)） | 6,000 (3,000) | `999-4035-966` (`50.28%` / `+33`) | `[62, 625, 1594, 656, 63]` | **`+1.91 ± 4.79`** (`[-2.88, +6.70]`) | `[-5,0]=+3.693` **H1✅**、`[-3,+3]=+1.920`、`[0,+5]=-0.493`、`[0,+10]=-5.170` H0❌ | ✅ 確認非退步、微幅正向 |
| `15,000` latest (12 軸，中途停) | 本機 `500ms × 1T, 64MB`（[`500ms_material_imb_v2_15k_vs_old.pgn`](../../tournament_analysis/500ms_material_imb_v2_15k_vs_old.pgn)） | 480 (240) | `67-341-72` (`49.48%` / `-5`) | `[6, 48, 135, 47, 4]` | `-3.62 ± 16.49` | `[-5,0]=-0.079`、`[0,+5]=-0.434` | ⏸ 樣本小且含 H2 `MAT_Q_EG +18` 漂移 |
| **`iter=6566` Omnibus 峰值** (11 軸變動) | 本機 `500ms × 1T, 64MB`（[`500ms_material_imb_v2_omnibus6566_vs_old.pgn`](../../tournament_analysis/500ms_material_imb_v2_omnibus6566_vs_old.pgn)） | **2,000 (1,000)** | **`328-1388-284`** (`51.10%` / `+44`) | **`[12, 198, 548, 218, 24]`** | **`+7.64 ± 8.05`** (`[-0.40, +15.70]`) | `[-5,0]=+3.011` **H1✅**、`[-3,+3]=+2.723`、`[0,+5]=+1.527`、`[0,+10]=+1.570` | **✅ 接納並同步 `classical_old/`** |

* **四分位穩定性**：
  * `10,360`（6,000 局）：`[50.97%, 49.70%, 50.40%, 50.03%]`（白 `53.60%` / 黑 `46.95%`）。
  * `iter=6566`（2,000 局）：`[50.00%, 51.10%, 51.70%, 51.60%]`（白 `55.00%` / 黑 `47.20%`）。
* **已接納並同步至 `classical_old/constants.py` 的 11 個常數**（`IMBALANCE_SCALE_EG` 維持 `80`）：
  * `MG_MATERIAL_VALUES`: `[100, 359, 365, 562, 1182, 0]` → **`[100, 363, 369, 558, 1183, 0]`**（`N+4, B+4, R-4, Q+1`）
  * `EG_MATERIAL_VALUES`: `[117, 416, 437, 702, 1322, 0]` → **`[117, 407, 434, 704, 1325, 0]`**（`N-9, B-3, R+2, Q+3`）
  * `INITIATIVE_OFFSET_EG`: `-48` → **`-44`**（`+4`）
  * `TEMPO_BONUS`: `19` → **`21`**（`+2`）
  * `IMBALANCE_SCALE_MG`: `55` → **`65`**（`+10`）
* **操作與隔離保護**：因主工作區尚有未接納的 Mechanism 4（`engine_types.py`、`search.py`、`ASPIRATION_MSS_*`）與 `pawns.py` 實驗改動，本次**僅將隔離 worktree 驗證過的 11 個評估常數**同步寫入 `chess_engine/classical_old/constants.py`（`+5/-5` 行），並清除 515 個過期 `classical_old/__pycache__` 快取檔；未觸動 `classical_old/` 任何程式碼檔。

---

## 2026-12-24 ~ 2026-12-25：`pawn_advance_v1_n100k`（12 維）Async SPSA 與 `h1h2_consistent` 3 軸精選（✅ 接納並同步 `classical_old/`）

### 1. SPSA 訓練與子集訊號拆解（`pawn_advance_v1_n100k/spsa_log.jsonl`）
* **設定與全域統計**：`block=pawn_advance_v1`（12 維：`PAWN_PST_R2..R4_{MG,EG}_DELTA` 6 軸 + `PASSED_RANK{3..6}` 6 軸）、`nodes=100,000`、`r_scale=1.5`、`A_ratio=0.1`、`19,912 / 20,000 pairs`（`39,824` 局，覆蓋率 `99.56%`）。全域 Omnibus `χ²=10.18`（`dof=12, ratio=0.85, p=0.5997`），`H1/H2 r=-0.411`（`sign_agree=4/12`）。
* **子集訊號拆解**：
  * `PAWN_PST`（6 軸）：`χ²=1.94`（`ratio=0.324, p=0.9249`），`H1/H2 same=1/6, r=-0.734` → 純均值回歸雜訊。
  * `PASSED_RANK`（6 軸）：`χ²=8.24`（`ratio=1.374, p=0.2209`），`H1/H2 same=3/6, r=-0.146` → 訊號集中於 `PASSED_RANK5/6`：
    * `PASSED_RANK5_EG`（`102 → 91` tail50）：四分位 **`4/4` 全負**（`Q1=-0.97, Q2=-1.01, Q3=-1.40, Q4=-1.71`，全程 `drift_z=-2.31`）。
    * `PASSED_RANK6_EG`（`95 → 91` tail50）：`dz_H1=-1.06, dz_H2=-0.08`（全程 `drift_z=-0.95`）。
    * `PASSED_RANK5_MG`（`66 → 63` tail50）：`dz_H1=-0.29, dz_H2=-0.51`（全程 `drift_z=-0.51`）。
* **前向續航診斷**：全部 15 個檢查點（`iter=1k..18k`）的 `fwd_r`（`1..k` vs `k+1..20k`）全為負（`-0.043` 至 `-0.490`），證實整包 12 軸中多數雜訊軸持續均值回歸並稀釋真實訊號。

### 2. 四組候選對戰總表（全部 C++17 LTO+PGO vs `material_imb_v2` `classical_old/` @ `400k nodes/move`）

| 候選版本 | 分支 / PGN | 局數（pairs） | W-D-L（勝率 / 淨勝） | Penta `[LL,LD,DD/WL,WD,WW]` | Elo ± 95% CI（penta） | 多視窗 SPRT LLR | 結論 |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- | :--- |
| `latest` (`iter=20k`, 12 軸) | `exp/pawn-advance-v1-vs-old` | 982 (491) | — | — | `-3.2 ± 12.3` | `LLR=-0.80` | ❌ 雜訊稀釋，棄用 |
| `omni_peak` (`iter=3,643`, 12 軸) | `tournament_colab_runner_pawn_adv_chi2_peak.ipynb` | 832 (416) | `120-574-138` (`48.9%` / `-18`) | — | `-7.5 ± 13.1` | `LLR=-1.20` | ❌ 停止時間選擇偏差，棄用 |
| 單軸 `PASSED_RANK5_EG=89` | `exp/passed-rank5-eg-89-vs-old` (`eb107fe`) | 514 (257) | `69-361-84` (`48.5%` / `-15`) | — | `-10.1 ± 16.4` | `LLR=-0.92` | ❌ 破壞 6→7 排相對斜率，棄用 |
| **`h1h2_consistent` 3 軸 (`tail50`)** | `exp/pawn-adv-h1h2-3axis-vs-old` (`d5a2fa1`) / `pawn_adv_h1h2_3axis_vs_old_cpp_n400k.pgn` | **2,080 (1,040)** | **`377-1400-303`** (`51.78%` / **`+74`**) | **`[15, 195, 555, 251, 24]`** | **`+12.37 ± 8.01`** (`[+4.36, +20.38]`, `nElo=+23.08 ± 14.93`) | **`[0,+5]=+2.96` H1✅** (`Exact=+2.94`)、`[0,+10]=+4.42` **H1✅**、`[-3,+3]=+4.45` **H1✅**、`[-5,0]=+4.46` **H1✅**、`[-2,+2]=+2.97` **H1✅**、`[-3,+1]=+3.21` **H1✅** | **✅ 接納並同步 `classical_old/` + `cpp_engine/`** |

* **穩定度與盤長結構（`h1h2_consistent` 3 軸，2,080 局）**：
  * 前半 `520` 對 `51.0%` / 後半 `520` 對 `52.5%`（Lag-1 ACF `-0.0056`，游程 `p=0.8377`）；白 `56.54%`（`243W-690D-107L`）/ 黑 `47.02%`（`134W-710D-196L`）。
  * 盤長分桶：`<=25`: `6-173-4`（`50.5%`）｜`26-50`: `142-767-123`（`50.9%`）｜**`51-80`: `213-356-155`（`54.0%`, `+58` 局，貢獻 `78.4%` 淨勝！）**｜`>80`: `16-104-21`（`48.2%`）。
  * 搜尋統計（`102,661` vs `102,703` 步）：深度 `21.16 vs 21.13`（`+0.03, p=0.060`）、節點 `402,043 vs 402,039`（`1.000×`）、耗時 `469.2 vs 472.3 ms`、NPS `882,554 vs 876,192`（`+0.7%`）；`d=22..24` 同深度節點比完美持平 `1.000`。
* **已接納並同步之 3 個常數**（`classical/`、`classical_old/`、`tuner/constants_snapshot.py`、`cpp_engine/`）：
  * `PASSED_PAWN_BONUS[5]`: `[66, 102]` → **`[63, 91]`**（`PASSED_RANK5_MG -3`, `PASSED_RANK5_EG -11`）
  * `PASSED_PAWN_BONUS[6]`: `[126, 95]` → **`[126, 91]`**（`PASSED_RANK6_EG -4`）
* **方法論啟示**：
  * 多維 SPSA 中「**1–3 個真實高排軸被 9–15 個高原雜訊軸稀釋**」會讓整包 `latest` / `omni_peak` 看似平頂甚至負分；改用 **`H1/H2` 同向過濾 + 低方差 `tail50`**，並保持第 6/7 橫排相對斜率一致降溫，才成功釋放殘局通路兵的真實增益（註：因從同一份 20k log 篩選 4 組候選，保守考量贏家詛咒後的真實增益估約 `+5 ~ +10 Elo`；後續 `fishtest_slim14` 等 SPSA 結案時應固定並列檢驗 `h1h2_consistent` 過濾版與整包 `tail50`）。



---

## 2026-12-27：`fishtest_slim_pruning_hce_mt300` 2 軸殘差（`RFP_BASE_MULT=147`, `NMP_BASE=226`）（⚠️ 依使用者指示併入並同步）

### 1. SPSA 背景（`copy 4.ipynb`，`6,168 / 12,000 pairs`）
* **設定**：`profile=fishtest_slim_pruning`（6 軸）、`MOVETIME_MS=300`、`R_SCALE=0.25`、`rounding=stochastic`、`mean_score=0.49980 (SE=0.00258, z=-0.08, p=0.9375)`、`penta=[164, 1379, 3086, 1376, 163]`。
* **訊號**：其餘 4 軸（`FP_MULTIPLIER`, `FP_BASE`, `LMP_SCALE_PERCENT`, `RFP_NO_TT_PENALTY`）皆持平（推翻先前 E155 過剪假象）；僅 2 軸呈 `H1/H2` 同向負漂移：
  * `RFP_BASE_MULT`: `150 → 147.21`（`t_avg=147.65, drift_z=-2.31, H1=-1.93 / H2=-1.28, q_FDR=0.124`）
  * `NMP_BASE`: `230 → 226.17`（`t_avg=227.00, drift_z=-1.67, H1=-0.81 / H2=-1.75, q_FDR=0.287`）

### 2. 對戰驗證（C++17 HCE vs `Base_HCE`，`2,000` 局 @ `300ms/move`, `tt=16MB`）
* **PGN / 報告**：`tournament_analysis/cand_rfp147_nmp226_mt300.pgn`
* **總體戰績**：**`317W - 1372D - 311L`**（得分 **`50.15%`**, 淨勝 `+6` 局, 和局率 `68.60%`）
* **Elo 與信賴區間**：**`+1.04 Elo`**, 95% pair-clustered CI **`[-6.79, +8.87]`**（`n=1000` pairs；CI 含 0，統計上未達顯著）
* **配對結果（W-then-B）**：`DD=466`, `WD=137`, `DL=131`, `DW=90`, `LD=82`, `WL=51`, `LW=21`, `LL=13`, `WW=9`（`first 500 pairs=0.506`, `second 500 pairs=0.497`, Lag-1 ACF `-0.0323`, runs `p=0.4097`）
* **多視窗 SPRT LLR**（bounds `[-2.944, +2.944]`）：
  * `SPRT[0, +10]`: **`LLR = -2.4824`**（Continue，接近 reject）
  * `SPRT[0, +5]`: **`LLR = -0.4574`**（Continue）
  * `SPRT[-3, +3]`: **`LLR = +0.3925`**（Continue）
  * `SPRT[-5, 0]`: **`LLR = +1.1115`**（Continue）
* **搜尋統計**（`96,845` vs `96,872` 步，主統計排除 `#N` 與和棋 `d>=40`）：
  * Depth: `21.57 vs 21.52` (**`+0.05`**, Welch `t=+2.287, p=0.0222` 顯著)
  * Nodes: `449,901 vs 449,672` (`+0.1%`, `p=0.575`)｜Time: `301.0 vs 301.0 ms`｜NPS: `1,492,528 vs 1,491,747` (`+0.1%`, `p=0.566`)
  * 同深度節點比：`d=17..23` 為 `0.998–1.000`
* **FEN 查重**：`1,000` 組獨立 FEN 各測 1 組換先配對，無重複測試。

### 3. 併入與同步範圍
* 依使用者明確指示，併入以下 2 個常數：
  * `RFP_BASE_MULT`: `150` → **`147`**
  * `NMP_BASE`: `230` → **`226`**
* 已同步：`chess_engine/classical/constants.py`、`chess_engine/classical_old/constants.py`、`tuner/constants_snapshot.py`、`cpp_engine/src/tables_generated.h`（註：目前 `NNUE_SEARCH_TUNE_OVERRIDES` 未定義此兩軸，故 `DEFAULT_SEARCH_TUNE_NNUE` 亦一併繼承；**未同步** `classical/` 其餘 5 個平行最佳化程式碼檔至 `classical_old/`）。
* **註記**：`+1.04 Elo`（CI `[-6.79, +8.87]`）在統計上屬於中性偏正／微幅增益且未通過 SPRT H1；後續若有重跑或 NNUE 搜尋調參可再驗證。
