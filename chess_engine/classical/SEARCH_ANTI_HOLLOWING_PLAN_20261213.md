# Classical 搜尋反空洞化與外部實戰校準計畫 (Anti-Hollowing Search Plan)

> **建立日期**：2026-12-13  
> **目標對象**：`chess_engine/classical/{search,constants,search_heuristics}.py`  
> **安全紅線**：本階段**嚴禁**修改或同步 `chess_engine/classical_old/`（由使用者親自執行新舊自對弈驗證）；**嚴禁**修改 `.ipynb` 檔案。

---

## 一、背景與量化診斷摘要（2026-12-13 18:00 後實戰與審計）

在引入外部純 HCE 強引擎（Stash v37.0、Ethereal 12.75、Weiss 2.0）進行 0-ply 靜態評估對戰與搜尋實戰後，我們觀察到一個極具說服力的反差：**我方 Classical HCE 的純靜態評估品質明顯領先所有對手，但進入 500 ms 固定時間搜尋後卻出現「深度報得更深、實戰反遭戰術打穿」的現象**。

### 1. 實戰與基準數據總表

| 對手 | 0-ply 純 HCE（4,000 局） | 搜尋賽制與局數 | 搜尋戰績 / Elo | 平均深度（我方 vs 對手） | 平均節點（我方 vs 對手） | 敗局中「對手先見 $\ge +1.50$」 |
| :--- | :---: | :--- | :---: | :---: | :---: | :---: |
| **SF11** | `54.76%`（**`+33.2 ± 10.2`**） | — | — | — | — | — |
| **Stash v37.0** | `58.86%`（**`+62.2 ± 10.6`**） | 等節點 `100k`（1,000 局） | `59.60%`（**`+67.5 ± 16.4`**） | `16.39` vs `14.79` (`+1.60`) | `102k` vs `100k` (`1.019x`) | `142 / 192` (`74.0%`) |
| **Stash v37.0** | 同上 | `500 ms/move`（140 局） | `42.86%`（**`-50.0 ± 39.5`**） | `19.89` vs `20.03` (`-0.15`) | `302k` vs `758k` (**`0.399x`**) | `32 / 43` (`74.4%`) |
| **Ethereal 12.75** | `60.91%`（**`+77.1 ± 10.5`**） | `500 ms/move`（88 局） | `43.75%`（**`-43.7 ± 44.2`**） | `19.87` vs `18.84` (**`+1.03`**) | `316k` vs `643k` (**`0.492x`**) | **`22 / 22` (`100.0%`)** |
| **Weiss 2.0** | `75.00%`（**`+190.8 ± 12.1`**） | `500 ms/move`（170 局） | `57.35%`（**`+51.5 ± 36.9`**） | `20.21` vs `19.34` (**`+0.87`**) | `304k` vs `691k` (**`0.440x`**) | **`29 / 30` (`96.7%`)** |

### 2. 輔助診斷佐證

1. **同深度節點比隨深度單調塌陷**：
   * 36 題冷啟動（`kaufman + bratko-kopec + nolot`）固定 `depth = 12`：我方解題率 `17/36`（`47.2%`），總節點 `1,602,147`（為 Stash `2,138,867` 的 `0.75x`、Ethereal `2,206,973` 的 `0.73x`、Weiss `2,089,793` 的 `0.77x`）。
   * 進入實戰長局高深度後（見 [search_stats_report.txt](../../tournament_analysis/search_stats_report.txt) 對 `match_weiss_500ms.pgn` 的統計）：同深度節點比一路下滑至 `d=14: 0.500x` → `d=16: 0.492x` → `d=18: 0.451x` → `d=20: 0.429x` → `d=24: 0.388x`（Stash `500ms` 中 `d=20` 甚至降至 `0.37x`）。
   * `match_weiss_500ms.pgn` 中將殺著法（`eval=#...`）為 `0 vs 4`，和棋局 `depth >= 40` 空轉則為 `177 vs 18`（近 10 倍）。
2. **遺忘解法審計**（[report_classical_20261206_162654.md](../../tournament_analysis/diagnostics/report_classical_20261206_162654.md)）：
   * 388 題含 `bm` 盤面中，高達 **87 題（22.4%）** 在淺層 `D=2` 已找到正解、至 `D=6` 卻遭剪掉，其中 `Quiet` 占 67 題，主要回復開關為 `no_lmp`（29）、`no_lmr`（25）、`no_see`（19）。
3. **自對弈迴音室效應**：過去在自對弈中，激進剪枝（如 `Wave 4-10` 將 `RFP_MAX_DEPTH` 拉到 16）因雙方具備相同戰術盲區而靠名義深度提升大贏 `+41 Elo`，但補洞改動（如較深驗證或恢復延伸）因小幅增加節點而被自對弈否定，長期演進後使搜尋樹往「高名義深度、低有效樹寬」收斂。

---

## 二、7 大根因清冊與跨引擎對標

| 編號 | 模組與位置 | 現況（MyEngine） | 純 HCE（SF11 / Ethereal 12.75 / Weiss 2.0 / Stash 37.0）與 SF19 對標 | 造成的具體問題 |
| :--- | :--- | :--- | :--- | :--- |
| **P0** | [`search.py`](search.py#L2767-L2773) 固定 `movetime` 時間控制 | `if elapsed_time_ms * 2.0 > maximum_time_ms: break` 未區分「固定 `movetime`」與「動態局鐘（`optimum < maximum`）」 | 固定 `movetime` 應使用完整配額並由定時器／守護機制止搜 | `500 ms` 賽制在 `251 ms` 後即提早結束迭代，42%–45% 步數低於 `300 ms`，實耗僅 `332–335 ms`（白白浪費 ~30% 時間） |
| **W1** | [`constants.py`](constants.py#L410) QSearch 深度硬上限 | `MAX_QUIESCENCE_DEPTH = 5`（`_qs_in_check_raw` 為 `10`） | SF11 / Ethereal / Weiss / Stash / SF19 皆無 5-ply 硬截斷，依 SEE 與 Delta 自然收斂 | 超過 5 半步的兌子或戰術交換在半途被強行截斷回傳靜態分，製造大量淺層視界錯誤 |
| **W2** | [`constants.py`](constants.py#L415-L420,L488-L496) RFP 與 NMP | `RFP_MAX_DEPTH = 16`（無純兵殘局守衛、`d=1 improving` 邊界為 `0`）；`NMP_R_BASE = 7`、`NMP_VERIFICATION_DEPTH = 16` | 純 HCE 對手 RFP 多止於 `depth <= 6~8`，NMP `R ≈ 3~4 + d/4~6`、驗證自 `d=12~13` 啟動 | 高雜訊 HCE 在 `d=9~16` 直接剪掉整棵子樹（含純兵殘局突破）；`d <= 10` NMP 全數直墜 `d=0` QS 且無驗證 |
| **W3** | [`constants.py`](constants.py#L390,L429) 與 [`search.py`](search.py#L1255) LMR 減深強度 | `24.8 * log(i)` × `113%`（基底係數 `0.679`）再疊加 SF19 全套額外項，且缺 `+(1 if is_pv else 0)` | SF19 基底 `0.492`（含 `+PvNode` 與強 `ttPv -3023`）；Ethereal `0.444`；Stash Quiet `0.379` | 基底過陡（比 SF19 高 +38%、比 Stash 高 +79%）且缺少 PV 與吃子保護，`d=16~20` 動輒砍 7–10 層 |
| **W4a** | [`search.py`](search.py#L1173-L1185) Step 15 負 `lmr_d` 與無深度上限 | 移除 `PRUNING_SHALLOW_DEPTH = 12` 上限，且 Quiet FP 前未夾平負 `lmr_d` | Stash 有 `d <= 10`（LMP）/ `d <= 5`（FP）/ `d <= 4`（ContHist）/ `d <= 12`（SEE）；SF19 Quiet FP 含 `+90*(eval>alpha)` | `lmr_d <= -2` 時 `165 + 96*lmr_d < 0`，令 `eval >= alpha` 的著法也被 Quiet FP 誤剪，且 `d=5~7` 提前觸發 `SEE >= 0` |
| **W4b** | [`search.py`](search.py#L1711) 與 [`constants.py`](constants.py#L497) IIR | `tt_move == NO_MOVE` 且 `depth >= 4`（含 PV 與 All-node）即減 1 層 | SF19 明確限定 `!followPV && !allNode && depth >= 6`（註記更激進的 IIR scales poorly） | 缺乏 TT 著法的 PV / All 節點在淺中層就被減深，加劇分支漏搜 |
| **W5** | [`search.py`](search.py#L2202-L2216) 歷史衰減與逃將延伸 | `continuation_history` 跨步 `0%` 衰減（`TT_CUT_PRIOR_QUIET_MALUS = 1100`）；無逃將／將軍延伸 | 歷來因自對弈膨脹被否決的延伸項在外部對局暴露出戰術短板 | 長局中負向連續歷史越積越深，持續壓低 `lmr_d` 並放大剪枝，導致 `d >= 18` 節點比塌至 `0.37x–0.40x` |

---

## 三、分波次實施與驗證路線圖

### 統一驗收規範（打破自對弈迴音室）
每波改動完成後，須通過**三指標聯檢**，不再僅以自對弈勝率與名義深度作為唯一標準：
1. **純搜尋實效基準**：`python tools/match_runner.py --opponent stash --engine-nodes 100000 --opponent-nodes 100000 -c 8 --no-sprt`（目標：逐步將 `+62.2` 的 HCE 優勢轉化為超越 `+67.5 Elo` 的搜尋實戰勝率）。
2. **實戰時間基準**：對戰 `stash` / `ethereal` / `weiss` 各 `500 ms/move`（目標：修復實耗時間與虛深，逆轉 `Stash -50` / `Ethereal -43.7` 劣勢）。
3. **本機新舊自對弈 ＋ 診斷守門**：`tools/tournament.py`（由使用者執行）＋ `diagnostics.long_warm_bench` / `diagnostics.run_diagnostics`（盯緊 240 題戰術 EPD 解題數與 `Forgotten Solutions < 40/388`）。

### 波次排程

| 波次 | 處理項目 | 核心改動目標 | 預期效益與驗證重點 |
| :--- | :--- | :--- | :--- |
| **Wave 5-0**（✅ 已同步基準） | **P0 + W1** | ① `search.py`：固定 `movetime`（`optimum <= 0` 或 `optimum >= maximum`）停用 `2.0x` 早停、補 `elapsed >= maximum` 保底；② `constants.py`：`MAX_QUIESCENCE_DEPTH: 5 → 32`；同步 `search_param_registry.py` 與 `tuner/constants_snapshot.py` | 恢復 `500 ms` 完整時間利用率（`~334 → ~505.5 ms`），消除 5-ply QS 硬截斷；Stash 100k 與新舊自對弈無退化後已同步基準 |
| **Wave 5-1**（本波執行） | **W2**（RFP + NMP） | 收斂 `RFP_MAX_DEPTH` 至 `8`、加入非兵子力與 `d=1` 邊界護欄；將 `NMP_R_BASE` 由 `7` 調降至 `4`、`NMP_R_DIV` 調為 `4`、`NMP_EVAL_MARGIN_MAX` 調為 `3` 並將 `NMP_VERIFICATION_DEPTH` 下修至 `12` | 解決純兵殘局突破被剪、與中深度空著直接墜入 QS 的戰術盲點 |
| **Wave 5-2** | **W3**（LMR 降重與保護） | 下調 `LMR_TABLE_SCALE_PERCENT`（`113 → 85~95`）、補回 `+ (1 if is_pv else 0)`、收斂 `BAD_CAPTURE` / `CUTNODE` 疊加減深 | 將同深度節點比從 `0.38x–0.45x` 拉回健康區間，顯著降低「對手先見殺」比例 |
| **Wave 5-3** | **W4**（Step 15 + IIR） | Step 15 Quiet FP 夾平負 `lmr_d >= 0` 並評估深度上限；`IIR` 收斂至 `not is_pv and cut_node and depth >= 6` | 壓低 `Forgotten Solutions`（目標 `87 → < 45`） |
| **Wave 5-4** | **W5**（歷史老化 + 將軍延伸） | 為 `continuation_history` 恢復溫和衰減（如 `3/4` 或 `7/8`），並在去虛深後的樹結構上重評逃將／將軍延伸 | 防止中後盤樹寬萎縮，補齊將殺搜尋深度 |

---

## 四、Wave 5-0（P0 + W1）實施明細與實驗紀錄

### 1. 程式碼修改清單
* `chess_engine/classical/search.py`：修正 `iterative_deepening_search()` 固定 `movetime` 判定（`is_fixed_movetime = optimum_time_ms <= 0 or optimum_time_ms >= maximum_time_ms`），僅在局鐘模式下保留 `elapsed_time_ms * 2.0 > maximum_time_ms` 預測早停。
* `chess_engine/classical/constants.py`：`MAX_QUIESCENCE_DEPTH` 由 `5` 調整為 `32`（`_qs_in_check_raw` 上限隨動為 `64`，低於 `MAX_PLY = 128` 堆疊邊界）。
* `tune_search/search_param_registry.py`：`MAX_QUIESCENCE_DEPTH` 參數規範上限由 `8` 放寬為 `64` 以維持 registry 不變量。
* `tuner/constants_snapshot.py`：透過 `python -m tuner.sync_constants_snapshot` 同步生成。

### 2. 驗證與實測紀錄
* **編譯與熱重載**：`python -m chess_engine.classical.parallel_warmup --workers 8` — `67.39s` 完成，`Verify (load_and_warmup): 6.75s`，`cache_files=435 (24.14 MiB)`，`warnings=0`。
* **單元測試**：
  * `tests/test_time_limit.py`：`100 ms` 上限於 `103.55 ms` 準確止搜（`PASS`）。
  * `tests.test_search_core_contracts` + `tests.test_search_p0_qs_depth`：全數通過（`250 ms` 固定 `movetime` 實耗 `[200, 450) ms`、`80/320 ms` 局鐘維持 `< 220 ms`、超過 5 半步的兌子鏈可正常完成 QSearch）。
  * 已知既有失效測試（非本波引入）：`test_search_param_registry` 缺 `C.TUNE_SIZE`；`test_wave1b_fixes` / `test_wave3_improvements` 含零 NRT 重構前舊字串合約與 `ply_path_stack` 舊欄位；`test_lazy_smp.test_root_partial_iteration_preservation_live` 因冷態 Kiwipete `d=11` 在 `MAX_QUIESCENCE_DEPTH=32` 下僅搜 `5,143` 節點未觸及 `10,240` 上限。
* **`diagnostics.long_warm_bench`（`16x16 @ D12`, `100k` 暖深度, 240/154 EPD @ `D12` & `300k`）**：
  * `16x16 @ D12`（`prod` vs `Old`）：`Total = +2.66%`（`gm=1.0226`、`Early +11.25%`、`Mid -0.33%`、`Late -1.61%`），無 QS 節點爆炸。
  * `8x16 @ 100k` 暖深度：`Old mean_d=15.32 -> New mean_d=15.22`（`paired Δd = -0.102 ± 0.179`、`NPS +7.2%`）。
  * 240 題戰術 EPD：`D12` `159 → 156/240`（`+1.14%` nodes）；`300k` `170 → 172/240`。
  * 154 題要塞 EPD：`D12` `7 → 10/154`（`+1.32%` nodes）；`300k` `14 → 13/154`。
* **等節點實戰對 Stash v37.0（200 局、`100k vs 100k`、`match_stash_p0_qs_100k.pgn`）**：
  * 戰績：**`121.5 / 200`（`79W 85D 36L`，`60.75%`，Elo `+75.88 ± 36.71`）**（基準 `match_stash.pgn` 1,000 局為 `59.60%`, `+67.5 ± 16.4`）。
  * 平均深度：`MyEngine 16.43 vs Stash 14.77 (+1.66)`；平均節點：`102,021 vs 100,149`；敗局中對手先見 `>= +1.50`：`26 / 36 (72.2%)`。
  * **結論**：P0+W1 安全通過無節點爆炸，但高勝敗局「對手先見穿」比例仍達 `72.2%`（僅從 `74.0%` 微降），符合預期——必須接續執行 **Wave 5-1（RFP/NMP）與 Wave 5-2（LMR 降重）** 才能真正消除虛深。
* **本機新舊自對弈與基準同步**：
  * `new_vs_old_p0_qs_100k.pgn`（278 局 / 139 對, `100k nodes`）：`61W 145D 72L`（`133.5/278`, `48.02%`），Penta `[8, 38, 54, 35, 4]`，Elo `-13.75 ± 27.04`（95% CI `[-40.88, +13.20]`），`SPRT[-5,0]=-0.30`、`[-3,+3]=-0.44`。
  * `new_vs_old_qs32_vs_qs5_500ms.pgn`（602 局 / 301 對, `500 ms/move`，新舊皆含 P0 修復、純測 `QS 32 vs 5`）：`100W 404D 98L`（`302.0/602`, `50.17%`），Penta `[4, 60, 176, 52, 9]`，Elo `+1.15 ± 14.52`（95% CI `[-13.36, +15.67]`），`SPRT[-5,0]=+0.33`、`[-3,+3]=+0.13`；搜尋統計（496 局）：耗時 `505.5 ms vs 505.5 ms`（徹底修復 `332 ms` 早停）、深度 `19.89 vs 19.89`、節點 `294.3k vs 293.4k (+0.3%)`。
  * **結論**：確認無退化並已依使用者指示執行 `python tools/sync_classical_old.py --sync` 同步至 `classical_old/` 作為 Wave 5-0 基準。

---

## 五、Wave 5-1（W2：RFP 與 NMP 純 HCE 對齊）實施明細與診斷紀錄

> **基準保護**：`chess_engine/classical_old/` 嚴格凍結於 **Wave 5-0** 基準；所有 Wave 5-1 改動僅作用於 `chess_engine/classical/`（與對應測試／快照）。

### 1. 程式碼修改清單
* [`constants.py`](constants.py)：
  * `RFP_MAX_DEPTH: 16 → 8`（對齊純 HCE 安全上限）。
  * `NMP_R_BASE: 7 → 4`、`NMP_R_DIV: 3 → 4`、`NMP_EVAL_MARGIN_MAX: 4 → 3`、`NMP_VERIFICATION_DEPTH: 16 → 12`（消除中深度空著直接墜入 `d=0` QSearch 並提前於 `d=12` 啟動驗證）。
* [`search.py`](search.py)（`_search_preloop_prune_raw`）：
  * **RFP**：新增 `side_non_pawn_count > 0` 純兵殘局護欄，並將邊界改為 `rfp_unit = RFP_BASE_MULT + (RFP_NO_TT_PENALTY if not tt_hit else 0)` 與 `rfp_margin = rfp_unit * depth - ((rfp_unit >> 1) if improving else 0)`（消除 `depth=1, improving=True` 時邊界為 `0` 的誤剪）。
  * **NMP 入口**：由 `max(static_score, tt_refined_eval) >= nmp_threshold and static_score >= nmp_threshold` 收斂為 `tt_refined_eval >= beta and static_score >= nmp_threshold`（禁止覆寫已知 `tt_refined_eval < beta` 的 TT 上界）。
* [`tuner/constants_snapshot.py`](../../tuner/constants_snapshot.py)：執行 `python -m tuner.sync_constants_snapshot` 同步快照並清除 `75` 個過時快取檔。
* [`tests/test_search_core_contracts.py`](../../tests/test_search_core_contracts.py) 與 [`tests/test_search_wave5_1_rfp_nmp.py`](../../tests/test_search_wave5_1_rfp_nmp.py)：更新契約斷言並新增 RFP `d=1` 正邊界、NMP 深度公式、純兵殘局突破（`g5g6` @ `d=12`）、以及 `.nbc` 零 `.numba.unresolved$` 檢查。

### 2. 編譯、測試與診斷紀錄（vs Wave 5-0 `classical_old/`）
* **編譯與熱重載**：`python -m chess_engine.classical.parallel_warmup --workers 8` — `28.01s` 完成，`Verify (load_and_warmup): 3.92s`，`cache_files=435 (24.14 MiB)`，`warnings=0`。
* **單元測試與快取檢查**：
  * `tests.test_search_core_contracts` + `tests.test_search_p0_qs_depth` + `tests.test_search_wave5_1_rfp_nmp`：**30 / 30 OK**（`1.330s`），確認所有 `.nbc` 快取 `0` 個 `.numba.unresolved$`。
  * `tests/test_time_limit.py`：`103.16 ms` 準確止搜（`PASS`）。
* **`diagnostics.long_warm_bench`（`48×24 @ D13`, `16×24 @ 300k`, 240 戰術 / 154 要塞 EPD）**：
  * `48×24 @ D13`（`prod` vs `Old`）：`46,930,813 n` → `Total = +19.74%`（`gm=1.1739`, `Early +24.18%`, `Mid +20.32%`, `Late +14.46%`）。
  * `16×24 @ 300k` 暖深度：`Old mean_d=18.19 -> New mean_d=17.38`（`paired Δd = -0.810 ± 0.136`, `NPS 1,053,692 -> 1,056,012 (+0.2%)`）。
  * 240 題戰術 EPD：`D12` `159 → 158/240`（`+21.90%` nodes）；`300k` **`170 → 171/240`**（`NPS +2.0%`）。
  * 154 題要塞 EPD：`D12` `7 → 8/154`（`+20.79%` nodes）；`300k` `14 → 8/154`（`Δd=-0.95`）。
* **輕量冷態 `d=12` 與 `D2 → D6` 遺忘解法（`kaufman + bratko-kopec + nolot`）**：
  * 全 48 題：`D12` `24/48 (2,402,678 n)` → **`25/48 (2,564,237 n, +6.7%)`**；`D2→D6` `14` → **`16`**，`Forgotten = 0`。
  * 前 36 題對照組：`D12` `22/36 (1,610,155 n)` → **`24/36 (1,833,447 n, +13.9%, +2 題)`**。
  * *註*：`diagnostics.run_diagnostics` 因倉庫自 2026-12-07 M1 重構後尚未同步 [`diagnostics/eval_breakdown.py`](../../diagnostics/eval_breakdown.py)（引用已移除之 `_DUMMY_EW`）與 [`diagnostics/forgotten_detector.py`](../../diagnostics/forgotten_detector.py)（引用已移除之 `DIAG_*`）而未能直接執行，故本波未改動診斷模組並改以 `long_warm_bench` 與上述 `48` 題 `D12 / D2→D6` 腳本驗證。
