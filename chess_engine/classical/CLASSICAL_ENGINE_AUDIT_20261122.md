# Classical HCE 引擎深度工程審計報告 (2026-11-22)

> **文檔屬性**：`chess_engine/classical/` 全模組靜態審計、交叉反證與架構演進藍圖（Read-Only Audit + Adversarial Cross-Check）  
> **基準狀態**：Commit `d015345`（Phase 14 Match-SPSA `material` + Lazy SMP E148；與 `classical_old/` 同步）  
> **審計範圍**：`chess_engine/classical/` 全 **20** 支 `.py` 原始碼（不含 `nnue/`、`classical_old/`；本次暫略過 `time_manager.py`）  
> **對照參考**：搜尋架構對照 `stockfish_repo/src/`（SF19）；手工評估與殘局對照 `stockfish_11/src/`（SF11）  
> **既有保留約束**：保留全部 SPSA `tune[]`（44 軸）、對局 HCE `eval_weights`（99 軸）、Texel 調參鉤子與 `DIAG_*` 診斷計數器；僅檢舉其中真實 BUG 或非調參用途之死碼／熱路徑冗餘。  
> **相關紀錄**：後續修復與實測數據見 [`CLASSICAL_OPTIMIZATION_EXP_LOG.md`](CLASSICAL_OPTIMIZATION_EXP_LOG.md)；歷史評估審計見 [`EVAL_AUDIT_AND_FIX_PLAN_20261031.md`](EVAL_AUDIT_AND_FIX_PLAN_20261031.md)；搜尋單項實驗史見 [`SEARCH_EXP_LOG.md`](../../tournament_analysis/SEARCH_EXP_LOG.md)。

---

## 執行摘要 (Executive Summary)

本次審計將 `chess_engine/classical/` 拆為四大領域（搜尋核心 `search.py`、搜尋基礎設施 `transposition_table.py` / `search_heuristics.py` / `engine_types.py`、棋盤與著法產生器 `move_generator.py` / `board_operations.py` / `see.py` / `zobrist.py` / `bitboard_utils.py` / `move.py` / `fen_parser.py` / `opening_book.py` / `core.py` / `debug_utils.py`、手工評估與殘局 `evaluation.py` / `pawns.py` / `endgame.py` / `material.py` / `constants.py`）平行清查，並逐行複核與全倉 grep 驗證，最終確認：

1. **已確認 BUG 共 31 項**（**P0 級 6 項、P1 級 12 項、P2 級 13 項**）：
   * 最嚴重的系統性缺陷包括：**負向 Correction History 100% 死碼**（導致對行棋方評分單調正向偏誤）、**`lazy=True` 粗評（僅 Material+PST+Imbalance）寫入 `TT.static_eval` 並被 QSearch 直接當作 `stand_pat` 使用**（實測誤差可達 `370 cp`）、**QSearch 以 `depth=0, TT_FLAG_EXACT` 無條件洗掉深層主搜尋 TT 條目**、`MAX_PLY (128)` 邊界堆積越界寫入、Polyglot 開局庫易位輸出非法 UCI 著法 `e1h1`、以及 `mate_kbnk` 送子被吃幻覺為將死（`+29871`）。
2. **純加速（零搜尋樹／零評估變動）與死碼清理**：
   * 識別出 **11 項熱路徑純 NPS 優化**（含延遲計算 `check_sq_*` / `get_blockers_for_king` / `pinned_them` 與僅於 `lmr > 0` 才算 `is_giving_check_after_move`、`pawn_table_*` 14 條 SoA 合併為 64B 單 Cache-Line AoS、以 JIT 整數除法取代每步 `17.1 ms` `np.divide` float64 暫存配置、Magic Bitboard 射線前置過濾、恢復 `_see_ge_jit` 底線 O(1) 早退、外提 `score_quiets` 迴圈不變量、消除無鎖 TT `else` 分支空寫、收斂 Numba `.nbc` 多重特化風暴等）及 **500+ 行已驗證 0 呼叫者死碼／冗餘常數**。
3. **高 ROI 棋力提升提案（16 項）**：
   * 嚴格剔除 NNUE 專屬機制、時間管理以及歷史上已實戰否決項目（如 P4 post-LMR continuation history、E82 QSearch Correction History、E41 FP `max_eval=futility` 等），保留 **12 項搜尋／排序強化（`S-1`～`S-12`）**、**4 項 HCE／評估↔搜尋介面強化（`E-1`～`E-4`）**，以及 **3 項純限時 NPS 架構升級（`T-1`～`T-3`）**。

---

## 一、已確認 BUG 清單（共 31 項）

### 🔴 P0 — 關鍵正確性／記憶體安全／嚴重搜尋汙染（6 項）

#### Bug #1：負向 Correction History 100% 死碼，導致評分單調正向偏誤（以及 Fail-Low TT `best_move` 寫入）
* **位置**：[`search.py:3036-3041, 3389-3407`](search.py#L3389-L3407)、[`search.py:3489`](search.py#L3489) → [`transposition_table.py:280-282`](transposition_table.py#L280-L282)
* **根因與數學推導**：
  * 著法迴圈起始時 `max_eval = -INFINITY (-32000)`（`L2094`）。Step 14 全部 7 個剪枝點都受 `not is_loss(max_eval)`（`L2188`）保護，故第 1 個合法著法永不被剪枝。
  * 在 `ply > 0` 時，只要合法著法數 $\ge 1$，第 1 步必有 `evaluation > -32000`，且 `L3037` 無條件執行 `max_eval, best_move = np.int32(evaluation), move`（不像 `ply == 0` 的 `L3030` 或 SF19 `search.cpp:1518-1520` 要求 `evaluation > alpha`）。因此就算整個節點 Fail-Low，`best_move` 仍必為非 `NO_MOVE`。
  * 結果導致 `L3400` 的 `has_best_move = (best_move != NO_MOVE)` **在 100% 節點恆為 `True`**，產生四重連鎖破壞：
    1. Fail-Low 負向校正（`max_eval < static_score`）從未觸發，`CORRECTION_BONUS_NO_MOVE_DIV = 8`（`L3406`）完全死碼；
    2. Fail-Low 時若 `static_score < max_eval <= original_alpha`，反而在未證實的上界節點錯誤寫入正向校正；
    3. `non_pawn_correction_history_white`、`non_pawn_correction_history_black` 與 `continuation_correction_history` 永遠只能寫入正數，形成對行棋方（STM）的單調正向評分膨脹；
    4. Fail-Low 將非零 `best_move` 傳入 `store_tt`（`L3489`），削弱 E105 保護既有 TT 著法的機制（`transposition_table.py:281`）。
* **建議修法（拆為兩次獨立 SPRT）**：
  * **Part A（必先獨立修復）**：在 `L3390` 前計算 `has_best_move = (final_flag != TT_FLAG_ALPHA and best_move != NO_MOVE)` 並將 `L3390` 的 `is_capture_or_promo` 檢查包入 `if has_best_move:`（注意首次啟用負向校正後，可再檢驗校正除數，參考 E79）。
  * **Part B（獨立開 SPRT，勿與 Part A 混包）**：`L3037` 僅在 `evaluation > alpha` 時更新 `best_move` 與 `pv_table`（SF19 `search.cpp:1518-1524`）。因 E73/E80 曾顯示 Fail-Low `best_move` 會與 `!tt_hit` IIR 及迭代快取連動，故必須單軸驗證。

#### Bug #2：`lazy=True` 粗評（僅 Material+PST+Imbalance）寫入 `TT.static_eval`，被 QSearch 當作葉節點 `stand_pat`
* **位置**：[`search.py:1487, 1496-1499, 3479-3481, 608-610`](search.py#L1487-L1501)、[`evaluation.py:1699-1711`](evaluation.py#L1699-L1711)
* **根因與反例**：
  * `_search` 在 TT 未命中時呼叫 `_evaluate_position_jit(..., lazy=True)`（`L1499`），僅計算 Material + PST + Imbalance（不含兵型、通路兵、王安全、機動性、威脅、空間、主動權及 `+19` Tempo）。
  * 在 PV 節點及 `depth > 8` 節點（RFP/Razoring/NMP/FP 未觸發完整評估升級），`static_eval_is_full` 維持 `False`，但 `L3480-3481` 仍把該 `raw_static_eval` 寫入 `TT.static_eval`（違背 `SEARCH_EVAL_INTERFACE.md §5 P4`），`L3382` 也拿它更新 Correction History。
  * 當 `quiescence_search` 隨後命中該 TT 條目並進入葉節點（`L608-609`），便直接採用 `qs_tt_static_eval` 作為 `stand_pat`（甚至在無吃子時存為 `TT_FLAG_EXACT`）。
  * **實測反例**：局面 `r4rk1/ppp3p1/2n4p/4p1Nq/2B2Q2/8/PPP3PP/R4R1K w - - 0 1` 下，完整 HCE 為 **`+702`**，而 `lazy=True` 為 **`+332`**，單步靜態誤差高達 **`370 cp`**！同時也污染 `static_eval_stack`（混用有無 Tempo 與完整特徵的分數），扭曲 `improving`、`opponent_worsening`、hindsight `depth±1`、ProbCut SEE 與 Capture FP。
* **建議修法**：`search.py:3480` 僅在 `static_eval_is_full` 為真時寫入 `TT.static_eval`（否則存 `32767`）；同步視情況將 `L3382` 校正歷史更新限制於 `static_eval_is_full`。一旦保證 TT 僅存完整評估，`L1496` 命中有效 `tt_static_eval_raw != 32767` 時即可安全設 `static_eval_is_full = True`，避免 RFP/NMP/Razoring/FP 重算完整 HCE。

#### Bug #3：`quiescence_search` 寫入 `depth=0, TT_FLAG_EXACT`，無條件覆寫深層主搜尋 TT 條目
* **位置**：[`search.py:635-640, 1008, 1013`](search.py#L635-L640) → [`transposition_table.py:286-287`](transposition_table.py#L286-L287)
* **根因與反例**：
  * `store_tt:286-287` 設定 `if flag == TT_FLAG_EXACT: replace = True`。
  * 當 QSearch 碰到無吃子葉節點（`move_count == 0`, `L639`）或因 `stand_pat` 抬升過 `alpha` 後所有吃子 Fail-Low（`L632` → `L1008`）時，直接以 `depth=0, TT_FLAG_EXACT, is_pv=False` 呼叫 `store_tt`，**無條件覆寫主搜尋留下的 `depth=12+` 深層 TT 條目**（且會把已套用 Delta / SEE 剪枝的 QS 分數錯標成 `EXACT`）。對照 SF19 `search.cpp:1876-1878`，QS 永遠只寫 `BOUND_LOWER` 或 `BOUND_UPPER`，永不寫 `BOUND_EXACT`。
* **建議修法**：在 `quiescence_search` 中絕不存入 `TT_FLAG_EXACT`（`L639` 改存 `TT_FLAG_ALPHA`；`L1008` 改依 `best_eval >= beta` 存 `TT_FLAG_BETA` 或 `TT_FLAG_ALPHA`；保留 `qs_tt_is_pv`；`L630` 僅於 `qs_tt_flag == TT_FLAG_NONE` 時寫入）；並在 `transposition_table.py:286` 加守衛 `depth > 0 or existing_entry['depth'] == 0`。

#### Bug #4：`boundscheck=False` 下 `ply == MAX_PLY (128)` 與 `ply == 127` 堆積緩衝區越界讀寫
* **位置**：[`search.py:1234`](search.py#L1234)（在 `L1247` 守衛之前）及 7 處未防護的 `[ply + 1]` 存取（[`L1748, 1969, 2758, 2833, 2886, 2941, 2991`](search.py#L2833)）
* **根因**：`follow_pv_stack`、`reduction_stack` 與 `cutoff_cnt` 長度皆為 `MAX_PLY = 128`。當 `_search` 在 `ply == 128` 進入時，`L1234` 先執行 `follow_pv_stack[128] = False` 才到 `L1247` 的 `if ply >= MAX_PLY:`；而在 `ply == 127` 時，6 處 `reduction_stack[128]` 寫入與 `L2833` 的 `cutoff_cnt[128]` 讀取全數越界（因 `@njit(boundscheck=False)` 直接覆寫相鄰記憶體）。
* **建議修法**：將 `if ply >= MAX_PLY - 1:` 移至 `L1215` 入口之前，並可將堆疊陣列配置加寬至 `MAX_PLY + 2`。

#### Bug #5：Polyglot 開局庫易位輸出非法 UCI 著法（`e1h1`/`e1a1`/`e8h8`/`e8a8`）且漏標易位／吃過路兵旗標
* **位置**：[`opening_book.py:74-114`](opening_book.py#L74-L114) → [`main.py:321`](../../main.py#L321)
* **實測重現（已於 `chess_engine/polyglot.bin` 驗證）**：
  * 西班牙開局（`1. e4 e5 2. Nf3 Nc6 3. Bb5 a6 4. Ba4 Nf6`）：`book.lookup()` 僅回傳 `[('e1h1', 2)]`，導致 UCI（`OwnBook=True`）直接輸出 `bestmove e1h1` 遭判非法著敗北；義大利開局（`1. e4 e5 2. Nf3 Nc6 3. Bc4 Bc5`）亦回傳 `('e1h1', 46)`。（註：`tools/tournament.py` 預設關閉 OwnBook，故未反映在過去 SPRT。）
* **根因**：Polyglot 格式以王吃車（`e1h1`/`e1a1`/`e8h8`/`e8a8`）編碼易位，而 `_convert_polyglot_move_to_engine_move(poly_move, board_state)` 忽略已傳入的 `board_state`，直接以 `SPECIAL_MOVE_FLAG_NORMAL` 與車格編碼，也未對斜進至 `ep_sq` 的兵標記 `SPECIAL_MOVE_FLAG_EN_PASSANT`。
* **建議修法**：利用 `board_state` 判斷王移動 `e1→h1/a1` / `e8→h8/a8` 時映射為 `g1/c1` / `g8/c8` 並設 `SPECIAL_MOVE_FLAG_CASTLING`；兵斜進至 `game_state[2]` 時設 `SPECIAL_MOVE_FLAG_EN_PASSANT`。

#### Bug #6：`mate_kbnk` 三重邏輯錯誤：無保護象被吃和棋幻覺為將死（`+29871`）、己方行棋幻覺逼和（`0`）、漏算主教 X-Ray
* **位置**：[`endgame.py:202-225, 530, 534`](endgame.py#L202-L225)
* **實測反例**：
  1. `k7/B1K5/1N6/8/8/8/8/8 b - - 0 1`（`Nb6` 將軍 `Ka8`，但 `Ba7` 無保護，`1... Kxa7` 立刻變 KN vs K 理論和棋）：`L215` 使用 `~strong_pieces` 把 `a7` 從逃生格排除，導致 `safe_sq_count == 0 and is_check` 誤判為將死並回傳 **`+29871`**！
  2. `k7/2K5/2N5/8/8/8/8/6B1 w - - 0 1`（白棋走且必勝）：未傳入 `side_to_move`，`L220` 見弱王 0 安全格且未被將軍即回傳 **`0`**（逼和幻覺）。
  3. `8/1k6/2BN4/1K6/8/8/8/8 b - - 0 1`：`L209` 計算 `get_bishop_attacks(bishop_sq, occ_all)` 未扣除 `BB_SQUARES[weak_king_sq]`，使主教背後非法格 `a8` 未被標記為受攻。
* **建議修法**：傳入 `side_to_move` 與 `strong_side`；僅在 `side_to_move != strong_side` 時才執行逼和／將死捷徑；`L215` 改用 `~BB_SQUARES[strong_king_sq]`；`L209` 改以 `occ_all ^ BB_SQUARES[weak_king_sq]` 算象攻擊。

---

### 🟠 P1 — 高影響搜尋／並發／排序／雜湊／殘局 BUG（12 項）

7. **升變步於 `score_captures_lazy` 與 `score_captures_with_tt_lazy` 嚴重誤評（[`search_heuristics.py:326-399`](search_heuristics.py#L326-L399)）**
   * 無吃子變后（`a7a8=Q`）目標格無敵子（`victim_rel == -1`），在 `score_captures_with_tt_lazy` 跳過 `QS_EVASION_CAPTURE_BUCKET (+20000)` 掉入安靜逃將分支，吃到尚未更新的 `pawn_history = -1238`（約 `-2476/-1238`），導致免費升變后在 QSearch 排在所有虧損吃子（`QxP ≈ +13921`）之後！同時在 `score_captures_lazy` 中，無吃子升變為 `0` 分，且吃子升變 `Q/R/B/N` 全數同分，在不穩定選擇排序下（`search.py:798-805, 1916-1923`）經常把升變車／象／馬排在皇后前面。
   * **修法**：檢查 `SPECIAL_MOVE_FLAG_PROMOTION` 並加上升變價值增量（`MG[promo] - MG[PAWN]`），且在 `score_captures_with_tt_lazy` 納入吃子 bucket（建議與提案 `S-2` 協同）。

8. **無鎖 Lazy SMP 的 TT Read-Modify-Write 競態與 `probe_tt_best_move` TOCTOU（[`transposition_table.py:133-149, 245-248, 300-335`](transposition_table.py#L245-L335)）**
   * (a) `store_tt` 的 `else:`（`L324-334`）與 `penalize_tt`（`L138-148`）未先驗證舊 checksum 即重讀現場記憶體欄位重算 checksum 回寫，在 4T Lazy SMP 下可把平行執行緒寫了一半的撕裂條目「封成合法 checksum」，或將碰撞替換的新 `keyB` 條目用舊 `keyA` 覆寫 `padding` 毀掉；(b) `replace=True` 在 `static_eval == 32767` 時用 `existing_entry['static_eval']` 算進 `chk` 卻不回寫 `tt[idx]['static_eval']`；(c) `probe_tt_best_move` 在 Helper 尚未 join 前（`search.py:5133`）仍經由回傳可變記錄指標的 `probe_tt` 讀取欄位（TOCTOU）；(d) `store_tt` 的 `else:` 算完 `final_best_move`（`L280-282`）卻直接丟棄未存。（另 `L322` `abs(int16(-32768))` 在 Numba 會溢位。）
   * **修法**：在 `store_tt` `else:` 與 `penalize_tt` 先完整快照並驗算舊 checksum 再修改，無變動時完全不寫；`replace=True` 無條件寫 `static_eval`；`else:` 於合理條件保存非零 `best_move`；`probe_tt_best_move` 直接做純量快照（同時維持 `test_search_core_contracts.py:583-589` 測試契約）。

9. **PV 節點零窗口 Fail-High 跳過 `is_pv=True` 全窗口驗證（[`search.py:2922, 2984`](search.py#L2922-L2984)）**
   * 兩處皆多寫 `and evaluation < beta`。當第 2 步以後在非 PV 零窗口（啟用 RFP/NMP/ProbCut/LMP/FP/SEE/TT-cut）出現 fail-soft `evaluation >= beta` 時，會跳過 `is_pv=True` 全窗口重搜驗證並截斷 `pv_table[ply+1]`。對齊 SF19 `search.cpp:1409`，應移除 `and evaluation < beta`。

10. **ProbCut 遺留舊 `move_is_capture_stack[ply]`（以吃子污染安靜歷史）且先呼 QS 再寫堆疊（[`search.py:1947-1976`](search.py#L1947-L1976)）**
    * `L1967-1968` 未重設 `move_is_capture_stack[ply] = True` 與 `move_count_stack[ply] = 0`，殘留 `False` 會導致子節點 fail-low（`L3330`）與 fail-high（`L3151`）把 ProbCut 吃子寫進全部 quiet history 表；且 `L1947` 在更新 `move_stack[ply]`/`piece_stack[ply]` 前即先呼叫 QS。
    * **修法**：於 `L1947` 與 `L1970` 前後完整備份、設定並還原上述四個堆疊欄位。

11. **Lazy SMP 根節點首著遭 Helper 劫持 + 根層完成時 Fail-Low `(score, move)` 錯配（[`search.py:1322-1324, 3007-3034, 4699-4705`](search.py#L1322-L1324)）**
    * SMP 下 `L1323` 僅在 `tt_move == NO_MOVE` 時取用 `last_iteration_pv[0]`。若 Helper 將另一著法 `B` 寫入共享根 TT，Thread 0 會先搜 `B`；若 `B` 虧損 `-400 <= alpha` 後於第 2 步超時，因 `-400 > -10000` 不觸發 `aborted_loss_search` 回滾，直接送出漏著 `B`。此外在完整結束的根層 Aspiration Fail-Low 若 Move 1=`A (-500)`、Move 2=`B (+55 <= alpha)`，`L3028-3030` 會更新 `max_eval=+55` 卻不更新 `best_move`，回傳錯配 `(+55, A)`。
    * **修法**：對齊 SF19 `search.cpp:820`，`ply == 0 and last_iteration_pv_len > 0` 時無條件優先使用 `last_iteration_pv[0]`；並防護中斷 fail-low 候選覆寫。

12. **QSearch 缺少重複局面偵測（`_is_repetition_jit`）、`ply_path_stack[ply]` 與 `move_stack`/`piece_stack` 更新（[`search.py:501-561, 961-978`](search.py#L501-L561)）**
    * 被將軍進入 QS 可在重複逃將循環下撐滿 `q_ply == 10` 後回傳靜態分而非和棋 `0`（違背 `search-constraints.md §3`）；且 `q_ply >= 1` 逃將排序（`search_heuristics.py:389`）讀到跨分支殘留的 `move_stack`/`piece_stack`。
    * **修法**：`ply > 0 and halfmove_clock_qs >= 2` 時更新 `ply_path_stack[ply]` 並呼叫 `_is_repetition_jit`；`L974` 前後保存／更新／還原 `move_stack[ply]` 與 `piece_stack[ply]`。（**嚴禁**於 QS 啟用 Correction History，E82 已確認 `-204.75 Elo`。）

13. **無條件設定 En Passant 格與雜湊鍵，破壞 `polyglot.bin`、TT 轉置與 FIDE 三次重複（[`board_operations.py:240-251`](board_operations.py#L240-L251)、[`zobrist.py:139-141`](zobrist.py#L139-L141)、[`fen_parser.py:64-66`](fen_parser.py#L64-L66)）**
    * 實測開局庫重現：`1. e4` 後無黑兵在 `d4`/`f4` 卻仍設 `ep=20` 並 XOR `EN_PASSANT_FILE_KEYS[4]`，造成 `1. e4`、`1. e4 e5`、`1. e4 c5` 100% 錯失 `polyglot.bin`；亦造成 `1. e4 e5 2. Nf3 Nf6 3. Ng1 Ng8` 與 `1. e4 e5` 雜湊不同，漏判內部二次與三次重複以及 TT 轉置。
    * **修法**：僅當相鄰格確實存在敵兵可吃過路兵時才設定 `ep_sq` 與 XOR `EN_PASSANT_FILE_KEYS`（同步對齊 `make_move`、`compute_initial_hash` 與 `parse_fen`；注意須一併核對 Zobrist/FEN 單元測試）。

14. **`KBPsK` b/g 直線堡壘未檢查弱方兵（[`endgame.py:677-701, 750-773`](endgame.py#L677-L701)）**
    * 漏檢查 SF11 `endgame.cpp:363` 的 `!(pos.pieces(PAWN) & ~file_bb(pawnsFile))`。反例 `1k6/1p6/1P6/4p3/8/3B4/8/4K3 w - - 0 1` 誤判 `sf = 0`（`eval = 19`）。應檢查 `(piece_bbs[0] | piece_bbs[6]) & ~FILE_MASKS[1/6] == 0`。

15. **非 SF 的 `KRPKN` 縮放規則誤將必勝車兵對馬殘局歸零（[`endgame.py:1058-1079`](endgame.py#L1058-L1079)）**
    * 只要弱王與弱馬靠近 `p+8` 即回傳 `sf = 0`，連黑馬白送（`8/4k3/4P3/3nK3/8/8/8/4R3 w - - 0 1`）或被牽制（`8/4k3/R3n3/4P3/4K3/8/8/8 w - - 0 1`）都被判和棋。SF11 無此規則且 0 測試依賴，應移除。

16. **`_eval_kxk` 缺孤王逼和守衛，QSearch 對逼和局面回傳 `±11515`（[`endgame.py:269-314`](endgame.py#L269-L314) ↔ [`search.py:611-640`](search.py#L611-L640)）**
    * `_eval_kxk` 忽略 `side_to_move`（對照 SF11 `endgame.cpp:124-125`）。逼和 `k7/2Q5/1K6/8/8/8/8/8 b - - 0 1` 回傳 `-11515`，非將軍 QSearch 0 吃子後直接回傳 `-11515`，誘使 depth-1 走逼和 `Qc7??`。輪弱方走時須檢查孤王是否至少有一未受攻鄰格（扣除 `wk`），否則回 `0`。

17. **`SearchContext` 靜默降級 `eval_weights = np.zeros(64)` 致 `boundscheck=False` 越界讀取 `64..98`（[`engine_types.py:789-794`](engine_types.py#L789-L794)）**
    * `evaluation.py:1118-1359` 在 `boundscheck=False` 下讀至索引 `98`；應將長度 128 的 `default_eval_weights` 內建至 `chess_engine/classical/` 或移除錯誤的 64 維零填充降級。

18. **`fen_parser.py` 畸形 FEN 破壞棋盤不變量與 `OverflowError` 崩潰（[`fen_parser.py:57-74`](fen_parser.py#L57-L74)）**
    * 殘留無車易位權在 `board_operations.py:218` XOR 憑空生出 2 隻白車；無目標兵的假 EP 在 `L210` 破壞 `occ[0]|occ[1] == occ[2]`；負 `halfmove`（`-1`）於 NumPy 2.x 觸發未攔截的 `OverflowError`。對齊 SF19 `position.cpp:336-418` 補齊驗證與 `max(0, int(parts[4]))`。

---

### 🟡 P2 — 中／低嚴重度與邊界 BUG（13 項）

19. **`pawn_history` 初始先驗（`-1238`）與 `GOOD_QUIET_THRESHOLD = -1200` 衝突**（[`search_heuristics.py:217, 431`](search_heuristics.py#L217)、[`constants.py:690`](constants.py#L690)）：開局或重設後未見安靜步（即經一次減半 `-619 * 2 = -1238 < -1200`）全被降級至 `STAGE_BAD_CAPTURES` 之後且不排序，直至第 11 步隨每次減半漂回 `0`。（修法須單軸 SPRT 驗證。）
20. **`get_blockers_for_king` 永不填充 `pinners_bb`（恆回 `0`）且漏 `^ snipers`**（[`move_generator.py:437-497`](move_generator.py#L437-L497)）：違反 `(blockers, pinners)` 契約並異於 SF19 `position.cpp:624`（目前因呼叫端僅查敵方並丟棄 `pinners` 而被掩蓋）。
21. **`is_move_pseudo_legal` 未拒絕非升變步帶非零 `promotion_piece` 且 EP 未驗目標格為空**（[`move_generator.py:500-650`](move_generator.py#L500-L650)）：TT 碰撞或撕裂步可破壞 `candidate == tt_move` 去重與 `low_ply_history` 索引。
22. **`make_null_move` 誤遞增 `halfmove_clock`（`game_state[3] += 1`）**（[`board_operations.py:388-407`](board_operations.py#L388-L407)）：SF19 `position.cpp:1344-1373` 不更動 `rule50`；`hmc == 99` 且 `beta <= 0` 時 NMP 子節點會因 `hmc == 100` 誤回 `0` 形成 zugzwang 假截斷，且偏移 `get_tt_key` 桶位。
23. **Fail-Low 對手著法獎勵過度將非兵歷史表包入 `if (prev_piece % 6) != 0:`**（[`search.py:3332-3377`](search.py#L3332-L3377)）：剝奪安靜推兵步在 `history_table`、`butterfly_history` 與 5 張 `continuation_history` 的獎勵（SF19 `search.cpp:1594-1600` 僅限 `update_pawn_history`）。
24. **`select_best_thread` 在 HCE `(-29872, -10000]` 存在投票死區**（[`search.py:4648-4658, 4785`](search.py#L4648-L4658)）：落敗特化殘局同時滿足 `is_exact_decisive() == False` 與 `is_loss() == True`，導致拒斥全部 Helper 票。
25. **`KRPPKRP` 差一錯誤 `if 1 < r < 6:` 使第 2 橫排（`r=1, sf=9`）不可達**（[`endgame.py:956-971`](endgame.py#L956-L971)）：應改為 `if 0 < r < 6:`。
26. **`DIAG_HP_MARGIN_SUM` 在 Continuation History 剪枝觸發時發生 `uint64` 下溢**（[`search.py:2333, 2410, 2417`](search.py#L2410-L2417)）：負 `hp_margin` 轉 `uint64` 變 `~1.84e19` 並誤歸類至 `DIAG_HP_MARGIN_NEAR`。
27. **`TUNE_LMR_TTMOVE_RED`（Slot 19）在現行 SPSA 中為 100% 不可達空轉軸**（[`search.py:2841-2846`](search.py#L2841-L2846)、[`tune_search/search_param_registry.py:135`](../../tune_search/search_param_registry.py#L135)）：`tt_move` 永遠只會在 `searched_legal_moves == 1` 搜尋；應維持 ABI 槽位但從活躍 SPSA 擾動凍結或改接有用訊號（亦須注意 `LMR_R_FLOOR = -10` 在 1024 尺度下的意義）。
28. **多執行緒固定節點超標（~2.5–4x）與 `_SMP_HELPER_CONTEXT_CACHE` 記憶體洩漏**（[`search.py:4503-4552, 4994-5006`](search.py#L4503-L4552)）：Helper 節點無上限且以 `id(ctx)` 快取每條 ~36 MB，短生命週期 context 會洩漏且 `reset_search_context` 不會重置快取內 Helper。
29. **`reset_search_context` 漏清 `game_history`、`game_history_count`、`tt_generation`、`nmp_min_ply`、`diag_stats`**（[`engine_types.py:992-1024`](engine_types.py#L992-L1024)）。
30. **`move_to_uci(NO_MOVE)` 回傳 `"a1a1"` 而非 `"0000"`**（[`move.py:135-163`](move.py#L135-L163) → `main.py:337` 在將死／逼和盤面輸出非法 `bestmove a1a1`）。
31. **其餘細微邊界與契約守衛**：
    * [`search.py:624, 1001`](search.py#L624)（QSearch 平滑缺 `abs(beta) < MATE_IN_MAX_PLY`，使逼和／均勢反駁將死時把 TT 下界壓低跨過 `-VALUE_KNOWN_WIN`）；
    * [`evaluation.py:1705-1832`](evaluation.py#L1819-L1832)（多后極端局面非特化 HCE 未夾限於 `±(VALUE_KNOWN_WIN - 1)`）；
    * [`board_operations.py:271`](board_operations.py#L271)（`old_halfmove_clock` `uint8` 於 `hmc >= 256` 合成局面溢位回捲）；
    * [`search.py:325-339`](search.py#L325-L339)（`compute_full_corrected_static_eval` 未對哨兵回填 `get_pinned_pieces`）、[`search.py:2188`](search.py#L2188)（`enable_see_pruning` 誤鎖全部 Step 14 剪枝）、[`search.py:5343`](search.py#L5343)（`format_score_for_uci` 應與 `is_decisive` 一致用 `>=`）、[`core.py:17`](core.py#L17)（缺 `king_bb == 0` 守衛）、[`debug_utils.py:25`](debug_utils.py#L25)（`np.uint64` 一元負號警告）。

---

## 二、已確認冗餘、死碼與「零搜尋樹／零評估變動」純加速機會

### A. 高效益熱路徑純加速（11 項）

| # | 位置 | 瓶頸描述與優化做法 | 樹／分變動 |
| :-: | :--- | :--- | :---: |
| 1 | [`search.py:2024-2093, 2644-2711, 2881`](search.py#L2024-L2093) | 延遲敵方 `pinned_*`、`check_sq_*`、`blockers_for_their_king_s` 至離開 `STAGE_TT_MOVE` / Step 14 後；將 `is_giving_check_after_move` 延遲到 `if lmr > 0:` 時才算 | **0 變動** |
| 2 | [`engine_types.py:139-152`](engine_types.py#L139-L152)、[`pawns.py:435-530`](pawns.py#L435-L530) | 將 14 條獨立 SoA `pawn_table_*`（16.75 MiB/thread）打包為單一 64B Cache-Line AoS 結構陣列（14 條 cache line → 1 條；需注意現有測試契約需同步更新） | **0 變動** |
| 3 | [`search.py:4819-4824`](search.py#L4819-L4824)、[`engine_types.py:721, 744-745`](engine_types.py#L721) | 以 `@njit` 整數 `trunc_div(..., 2)` 取代 Python 層每步 `np.divide(..., 2)`（省 ~17.1 ms/move float64 配置）；縮小過度配置的 `low_ply_history`（93.75% 為 0）與 `quiet_*_tried`（`256 → 64`） | **0 變動** |
| 4 | [`move_generator.py:1418-1424`](move_generator.py#L1418-L1424)、[`evaluation.py:382-383, 1244-1268`](evaluation.py#L1244-L1268) | Magic Bitboard 射線前置過濾（`ROOK_RAYS`/`BISHOP_RAYS`）；拆開 `for piece_type in range(5)` 迴圈與 `pawnsOn7`；跳過 ~85–95% `SliderOnQueen` 與 `kingAttackers` Magic 查表 | **0 變動** |
| 5 | [`see.py:318, 351-354, 396-415`](see.py#L318-L354) | 以 `has_promo_pawn`（檢查目標格實際是否有可升變兵攻擊）取代寬鬆 `is_promo_rank`，恢復約 99% 底線吃子的 O(1) Pre-Magic 早退 | **0 變動** |
| 6 | [`search_heuristics.py:209-254, 334, 367, 424-432`](search_heuristics.py#L402-L432) | 將 `score_quiets` 5 組 `(prev_piece, prev_to)` 查詢外提至迴圈外；`score_captures_*` 先測 `(opp_occ & BB_SQUARES[to_sq]) != 0` 再掃 6 個棋子位元板 | **0 變動** |
| 7 | [`transposition_table.py:22-24, 316-335`](transposition_table.py#L316-L335) | `store_tt` `else:` 僅在資料確實更新時才重算與回寫 `padding` checksum（消弭 SMP MESI 快取行抖動）；`is_pv` 與 `best_move` 交換順位修復 offset-11 未對齊 | **0 變動** |
| 8 | [`search.py:3041-3050`](search.py#L3041-L3050) | 僅在 `if is_pv:` 時才複製 `pv_table[ply+1]` 列（省去 >95% 非 PV 節點複製） | **0 變動** |
| 9 | [`search.py:1289-1476` → `533-560`](search.py#L533-L560) | 待 Bug #12 為 QS 補上重複偵測後，於 `_search` 頂部直接 `if depth <= 0: return quiescence_search(...)`，消除 `depth <= 0` 的雙重 TT 探測／將軍檢查／子力檢查（會改變 leaf 節點數與 depth-0 cutoff，故列為 Wave 1B 後續項目） | *微幅節點變動* |
| 10 | [`__pycache__/*.nbc`](.) 實查 | 收斂 Numba `.nbc` 多重特化風暴：`pawns.evaluate_shelter_aligned`（**18 過載**）、`is_square_attacked`（**13 過載**）、`_see_ge_jit`（**9 過載**）、`update_continuation_history` / `store_tt`（各 **5 過載**）、`get_pinned_pieces`（**4 過載**） | **0 變動** |
| 11 | 多模組微優化 | `search.py:2429/2464` 複用 `fp_lmr_d`、合併重複 26 行合法性檢查與 5× `trusted_tt_score`；`pawns.py:567-590` 改遍歷車位元；`evaluation.py:1603-1673` 單次載入 `mat_1..4`、門控 `THREAT_RESTRICTED_PIECE`、Pawn Hash 快取 `Endgame King Proximity`、去重雙位移；`endgame.py` 複用預計算通路遮罩與模組級 `_KRPPKRP_SCALE`；`bitboard_utils.py` 增設 `lsb_nonzero` | **0 變動** |

### B. 已驗證 0 呼叫者的純死碼與冗餘常數（全倉 grep 確認）
* `engine_types.py`：`aggressor_cache`、`victim_cache`（共 64 KiB/thread，全倉 0 讀寫）。
* `transposition_table.py:387-404`：`estimate_tt_occupancy_percentage`。
* `move_generator.py`（約 370 行）：`GLOBAL_ATTACK_TABLES`、`check_legality_and_gives_check`、`_generate_tactical_moves_jit` / `generate_tactical_moves`、`generate_captures_buffer` / `generate_captures`、`get_all_{pawn,knight,bishop,rook}_attacks`。
* `zobrist.py`（約 60 行）：import 即編譯卻 0 呼叫的 `compute_initial_{pawn,minor,non_pawn}_hash`、與 `bitboard_utils.py` 重複的 `count_trailing_zeros` / `get_lsb_index`。
* `see.py`（約 45 行）：`get_attackers_for_see`、`DIAGONAL_DIRECTIONS`、`ORTHOGONAL_DIRECTIONS`、未用 import（`find_piece_type_on_square`、`SQUARES_BETWEEN`、`count_bits`）。
* `bitboard_utils.py:212-228` & `core.py:10-25`：`find_piece_type_on_square`、`_is_king_in_check_jit` / `is_king_in_check`。
* `constants.py`：`SCALE_FACTOR_KRPKR_FORTRESS`（`L441`）、`CAPTURE_HISTORY_VICTIM_TYPES`（`L763`）、`_sf_danger_to_ours`（`L321`）；以及不可達的 `OUTPOST_BONUS_{KNIGHT,BISHOP}[2],[6]`（建議在 `tuner/tuner.py:571` 一併鎖死 `(0,1,2,6,7)` 消除 8 個無效 SPSA 維度）。
* `evaluation.py` & `endgame.py`：死包裝 `evaluate_space`（需同步從 `tuner/codegen/generate_tunable_eval.py:300` 移除）、重複的 `DARK_SQUARES`/`LIGHT_SQUARES`、6 個未使用局部 `_EW_*` 別名（`evaluation.py:59-62, 84-85`；註：這些名稱在 `pawns.py`/`material.py` 中正常使用）、18 個未用 import。
* `search.py`：不可達的 `L1553-1558`（`depth >= 2` 內的 `if depth <= 0:`）、`L2841-2846`（`searched_legal_moves >= 2` 內的 `elif move == tt_move:`）、被 `L2884` 抵銷的 `+ LMR_D_MAX_EXTRA`（`L2877`）、以及未用區域變數（`moves_generated`、`can_prune_quiet`、`score_val`、`num_sorted`、`pinners_for_their_king_qs`）。

---

## 三、高 ROI 棋力提升提案（Classical HCE 適用，對照 SF19 / SF11）

### A. 搜尋與排序演算法（固定 Nodes 可直接單軸 SPRT 驗證）

| 優先序 | 提案內容 | SF19 參考位置 | 預估 Elo / 難度 | Numba JIT 與實驗要點 |
| :-: | :--- | :--- | :---: | :--- |
| **S-1** | **雙側 Non-Pawn Correction History**：對任意行棋方同時讀取並更新 `np_white_key` 與 `np_black_key`（搭配 Bug #1 Part A） | `search.cpp:91-100, 121-122` | **+8–15 Elo** / 極低 | 兩個鍵已於 `make_move` 增量維護；`SearchContext` 增加 0–64 KiB。 |
| **S-2** | **SF19 吃子／升變排序尺度（`K*MG[victim] + cap_hist`）、將無吃子欠升變移出吃子／QS、歷史導引 Good-Capture SEE 門檻（`-score // D`）** | `movegen.cpp:86-103`, `movepick.cpp:224-226, 306-308` | **+8–18 Elo** / 低 | 拆成 2–3 個單軸 SPRT（配 Bug #7 修復，維持 `full == staged` 契約）。 |
| **S-3** | **Cuckoo 即將重複偵測（`upcoming_repetition`）**（與 Bug #13 條件式 EP 雜湊協同） | `position.cpp:106-163, 1527-1568`, `search.cpp:737-742` | **+8–15 Elo** / 中 | `CUCKOO_KEYS` + `CUCKOO_MOVES` 共 **80 KiB**（`<< 1 MB` 快取限制）。 |
| **S-4** | **靜態評估差值 `evalDiff` 安靜歷史更新（`-(parent_eval + child_eval)`）**（搭配 Bug #2 完整評分一致化） | `search.cpp:979-986` | **+8–15 Elo** / 低 | 夾限於 HCE cp 尺度；限定非將軍／非吃子／非升變／非 SE。 |
| **S-5** | **QSearch 戰術剪枝與精化組**：`moveCount > 2` 剪非將軍非回吃、SEE-vs-Alpha delta 門檻 `!see_ge(m, alpha - futilityBase)`、TT 界限精化 `stand_pat` + `is_pv`、吃子後逼和檢查（**維持 E82 禁令不接 Correction History**） | `search.cpp:1709, 1733-1735, 1790-1811, 1864-1868` | **+8–15 Elo** / 低 | 為 `quiescence_search` 增加 `is_pv` 時須更新簽名並重驗 `0` `.numba.unresolved$`。 |
| **S-6** | **SF19 `DEPTH_UNSEARCHED` 純評估 TT 快取 + 非覆寫時保留 `best_move`**（搭配 Bug #2、#3、#8） | `types.h:234-241`, `tt.cpp:51-52, 104-121`, `search.cpp:853, 1750` | **+5–12 Elo + NPS** / 低–中 | 利用既有 16B `tt_entry_dtype` 的 `uint8 depth` 編碼，零 schema 破壞。 |
| **S-7** | **歷史回饋升級（已排除 P4 post-LMR）**：(a) 動態 `bonusScale` fail-low 安靜步 + 先前吃子 fail-low 獎勵；(b) 深度加權 Continuation History + `CMHCMultipliers` + `inCheck` 2-ply 上限；(c) TT 截斷時懲罰對手前手早期安靜步 | `search.cpp:886-888, 1579-1609, 2017-2041` | **+6–15 Elo** / 低 | 嚴格單軸 SPRT + warm-sequence 檢驗；新增 128B `captured_piece_stack`。 |
| **S-8** | **LMR 負減步延伸（`d = search_depth + 1` + `PvNode` 寬免）與 SE 精化**（奇異 `depth++`、`cutoffCnt += (ext < 2) || PvNode`、Multi-Cut 校正歷史、`is_shuffling`、`MIN_SINGULAR_DEPTH + tt_pv`） | `search.cpp:153-160, 1246-1287, 1369-1373, 1529` | **+6–12 Elo** / 低–中 | 純整數邏輯；避開已否決的 E52 `double_ext_min_depth=7`。 |
| **S-9** | **分色 `butterfly_history[2, 64, 64] int16`（❌ `S-9c` 實戰回退）**、隨深度縮放 `partial_insertion_sort(-K*depth)`（❌ `S-9d` 消融駁回）、及歷史老化策略（✅ `S-9a/S-9b` 已同步） | `history.h:128, 132`, `movepick.cpp:280, 324`, `search.cpp:326-330` | **+5–12 Elo** / 低–中 | `S-9c` Colab `300k nodes` 106 局（53 對）打出 `15W 60D 31L`（`42.5%`, `-52.8 ± 43.4 Elo`, `LLR = -0.59`）已回退（保留 Route A）；`S-9d` 12 組消融最高僅 `-1.38%` 且掉戰術已駁回。 |
| **S-10** | **Lazy SMP `SharedHistories`（以 `np.frombuffer` 共享 `pawn_history`、`continuation_history` 與 4 張 hash `correction_history`，✅ 已接納並同步）** + SF19 `averageScore` 根層抱負視窗（✅ 已同步） | `search.cpp:88, 117, 171, 376, 2056` | **+5–15 Elo（4T+ SMP）** / 低 | 零 StructRef 欄位變動，每條 Helper 省 **17.75 MiB**，並修正 `_prepare_search_context_jit` 雙重老化競爭（8T 定時達 **8.41x NPS** / `+2.25 ply`）。 |
| **S-11** | **精簡 TT 條目打包（12B 含校驗 5-way 或 10B 3-way）+ `mul_hi64` 支援非 2 的冪次 Hash 大小** | `tt.cpp:37-95, 168-175, 294-296` | **+4–10 Elo（固定 Hash）** / 中 | 每 MB 多存 25–50% 條目；5 行 LLVM `@intrinsic` 實作 `mul_hi64`。 |
| **S-12** | **NMP 後 `improving |= static >= beta`、RFP 納入 `opponentWorsening` 與 `abs(corr)` 裕度、50 步高半步時降級 TT 將死分** | `search.cpp:1002-1004, 1046, 1928-1949` | **+4–8 Elo** / 極低 | 各 1–10 行，防止 8-ply `RULE50_KEYS` 分桶引發將死幻覺。 |

### B. Classical HCE 與評估↔搜尋介面（固定 Nodes 可直接單軸 SPRT 驗證）

| 優先序 | 提案內容 | SF11 / SF19 參考 | 預估 Elo / 難度 | 備註 |
| :-: | :--- | :--- | :---: | :--- |
| **E-1** | **動態 Optimism / Contempt**：每層根搜尋更新 `optimism[us] = K * avg / (abs(avg) + C)`，評估端依 SF11 材質／階段公式縮放 | SF19 `search.cpp:381-383, 1901-1904`; SF11 `evaluate.cpp:784` | **+8–15 Elo** / 低 | 加 2 個 `int32` StructRef 欄位，`search_context is None` 時為 0（Texel 零影響），鎖定現行 66% 高和棋率。 |
| **E-2** | **統一評估層線性 50 步衰減（`v -= v * rule50 // 200`）並移除 `search.py` `hmc >= 80` 斷崖** | SF19 `evaluate.cpp:63` | **+5–10 Elo** / 低 | 解決 `SEARCH_EVAL_INTERFACE.md` P7 雙重扣減問題；保留 `TT_CUTOFF_HALFMOVE_MAX=96` 與 `>=100` 和棋規則。 |
| **E-3** | **將敵方閃將阻擋子（`blockers_for_king`）納入 `kingDanger` 與 `mobility_area`**（與 Bug #20 協同） | SF11 `evaluate.cpp:230, 449`, `position.cpp:447-478` | **+4–8 Elo** / 低–中 | 單次射線回傳 `(pinned_friendly, all_blockers)`；對 `search.py` 維持僅回傳友方牽制子。 |
| **E-4** | **通路兵感知的異色格象縮放因子**：純 OCB `18 + 4 * strong_passed_cnt`、OCB+他子 `22 + 3 * strong_non_pawn_cnt` | SF11/SF12 `evaluate.cpp` | **+2–5 Elo**（純象殘局） / 低 | 複用 `evaluation.py:1814` 已算好的 `w_passed`/`b_passed`。 |

### C. 純限時／NPS 結構升級（固定 Nodes 為 0 Elo，須以節點恆等＋限時賽驗證）
* **T-1**：增量 PST + 每執行緒 8,192 格 Material Hash Table（SF11 `material.cpp:118-217`，~192 KiB StructRef，僅變動 `eval_weights` 時清空）→ 預估 **評估提速 +12–20% / 限時 +8–15 Elo**。
* **T-2**：專屬 `generate_evasions_buffer`（SF19 `movegen.cpp:207-240`，直接在生成端排除 84.27% 被將軍非法候選，避開 P3 已回退的生成後壓縮）→ 預估 **+4–8% NPS / 限時 +5–10 Elo**。
* **T-3**：將易位路徑受攻檢查自 MoveGen 延遲至 pre-make 合法性驗證（SF19 `movegen.cpp:234-237`）→ 預估 **開中局 +1–2% NPS**。

---

## 四、交叉反證過濾與注意事項（Audit Transparency）

1. **已剔除誤報**：Post-LMR Continuation History 更新（`search.cpp:1390`）已在 **P4** 實測 3 種變體並回退（見 [`HISTORY_HEURISTICS_CN.md`](HISTORY_HEURISTICS_CN.md#L9)），`DIAG_POST_LMR_*` 為刻意保留的影子診斷。
2. **拆軸警告（Bug #1 Part B）**：Bug #1 **Part A**（恢復 `search.py:3390-3407` 負向 Correction History）可直接修復；**Part B**（fail-low 不將 `best_move` 寫入 TT）因與 ALL-node IIR 及迭代快取互動（E73 `-7.99 Elo`、E80 `-4.63 Elo` 曾因綑綁回退），**必須另開單軸 SPRT**。
3. **測試契約鎖定提醒**：`transposition_table.py` 的 `probe_tt` / `_EMPTY_TT_ENTRY` 被 `tests/test_lazy_smp.py:33` 匯入；`probe_tt_best_move` 的 `TT_FLAG_NONE` 契約鎖定於 `tests/test_search_core_contracts.py:583-589`；`pawn_table_*` 欄位名稱鎖定於 `test_search_core_contracts.py`、`test_endgame_conformance.py`、`test_lazy_smp.py`。任何重構須同步維護測試契約。
4. **條件式 EP 雜湊（Bug #13）提醒**：修正後雙步推兵無鄰近敵兵的盤面 Zobrist key 會改變，施行時須同步核對既有 Zobrist / FEN 單元測試。

---

## 五、分階段工程推進路線圖

1. **Wave 2（零樹／零分變動純 NPS 優化 + 死碼清理）— ✅ 已完成並通過 SPRT H1 驗收（Commit `0f4c2eb`）**：
   * 20 盤面 Depth 10 × 5 次基準測試：`mismatches = 0 / 20`（總節點數 `1,056,156` 100% 恆等），中位數均值 NPS `458,684 → 601,128`（**`+31.05%`**），算術平均 NPS `452,295 → 592,026`（**`+30.89%`**）。
   * Colab 固定時間（`500 ms/move`，7 並發 Worker，64 MB TT）新舊引擎實戰對抗：**780 局（390 對換先）** 打出 **`417.5 - 362.5`（53.53%，`194W 447D 139L`，淨勝 `+55` 局 / `+44` 對）**，**`+24.54 ± 15.92 Elo`**（95% CI `[+8.54, +40.64]`），**`SPRT[0, 10] LLR = +2.95` 觸發 `H1 Accepted`**；高並發下實戰平均深度推進 **`+0.31 ply`**（`14.22 → 14.53`, `p = 2.17e-44`），每步節點數與 NPS 雙雙提升 **`+11.4% / +11.3%`**（`p < 1e-197`）。詳見 [`CLASSICAL_OPTIMIZATION_EXP_LOG.md`](CLASSICAL_OPTIMIZATION_EXP_LOG.md)。
2. **Wave 1A（安全／介面／殘局純正確性 BUG 修復）— ✅ 已完成、通過 2,600 局無退化驗證並同步至 `classical_old/`**：Bug #4（`MAX_PLY` 越界）、#5（Polyglot 易位／EP）、#6（`mate_kbnk`）、#14–#16（`KBPsK` / `KRPKN` / `KXK`）、#17–#18（`eval_weights` fallback / `fen_parser`）、#25（`KRPPKRP`）、#29–#30（`reset_search_context` / `NO_MOVE`）共 11 項全數修復；20 盤面 Depth 10 節點 `1,056,156` 100% 恆等、回歸測試 [`tests/test_wave1a_fixes.py`](../../tests/test_wave1a_fixes.py)（27 項）與 130 項批次測試全過；Colab `500 ms/move` 實戰 2,600 局打出 `545W 1520D 535L`（**`+1.34 ± 8.24 Elo`**，LOS `62.5%`，`SPRT[-10, 0] LLR=+3.58` H1 Accepted）。詳見 [`CLASSICAL_OPTIMIZATION_EXP_LOG.md`](CLASSICAL_OPTIMIZATION_EXP_LOG.md) Wave 1A。
3. **Wave 1B（高影響搜尋 BUG — 逐項固定節點 SPRT 驗證）**：
   * **Wave 1B-1（Bug #1 Part A：啟用 Fail-Low 負向 Correction History）— ✅ 已通過固定節點驗證並同步 `classical_old/`**：`300k nodes` 1,628 局打出 `303W 1055D 270L`（`51.01%`，`+7.04 ± 9.72 Elo`，LOS `92.2%`，`SPRT[-10, 0] LLR=+4.90` H1 Accepted、`[-5, 0] +1.94`）。詳見 [`CLASSICAL_OPTIMIZATION_EXP_LOG.md`](CLASSICAL_OPTIMIZATION_EXP_LOG.md) Wave 1B-1。
   * **Wave 1B-2（Bug #2：禁止 `lazy=True` 粗評寫入 `TT.static_eval` 與校正歷史）— ✅ 已確認無退化並同步 `classical_old/`**：20 FENs Depth-10 總節點降 **`-15.08%`**、Weighted NPS `-0.29%` 近零開銷，已同步作為 Wave 1B-3 對照基線，見 [`CLASSICAL_OPTIMIZATION_EXP_LOG.md`](CLASSICAL_OPTIMIZATION_EXP_LOG.md) Wave 1B-2。
   * **Wave 1B-3（Bug #3 + #8：禁止 QS 寫入 `TT_FLAG_EXACT` + 無鎖 TT 競態／TOCTOU／溢出修復）— ✅ 無退化驗收並已同步 `classical_old/`（`c464f50`）**：40 盤面 Depth-14 `d0_EXACT` 由 `242,035 → 0`、`TT d>=6` 保留量 `+9.62%`、總節點 `+5.75%`；`300k nodes` 於 882 局達 `SPRT[-10, 0] LLR=+3.13` H1 Accepted（`+9.06 ± 13.15 Elo`）後同步，2,000 局最終收斂為 `350W 1296D 354L`（`49.90%`，`-0.69 ± 8.77 Elo`，`[-12, 0] LLR=+3.17` H1、`[-10, 0] +2.15`，同深度節點比 `0.995–1.002`）。見 [`CLASSICAL_OPTIMIZATION_EXP_LOG.md`](CLASSICAL_OPTIMIZATION_EXP_LOG.md) Wave 1B-3。
   * **Wave 1B-4（Bug #7：升變步於 `score_captures_lazy` 與 `score_captures_with_tt_lazy` 排序評分修正）— ✅ 無退化驗收並已同步 `classical_old/`（`f7d271a`）**：84 項測試全過；20 標準 FENs `-0.02%` 節點、5 升變專題 FENs `-6.95%` 節點（`Promo_QSEvasion -20.17%`）；Colab `400k nodes` 完整 **3,090 局**打出 `548W 2004D 538L`（`50.16%`，`+1.12 ± 7.26 Elo`，LOS `62.3%`，**`SPRT[-10, 0] LLR=+4.76` H1 Accepted**、`[-5, 0] +1.41`），正式驗收並已固化為 `classical_old/` 基線。
   * **Wave 1B-5（Bug #9：PV 節點零窗口 Fail-High 強制 `is_pv=True` 全窗口驗證）— ❌ 已回退（REVERTED，方案 A）**：86 項測試全過（`5.278s`）、Depth-10 總節點 `-8.33%`，但 Colab `400k nodes` 至 **1,178 局**打出 `200W 757D 221L`（`49.11%`，`-6.19 ± 11.86 Elo`，LOS `15.5%`，`SPRT[0, +10] LLR=-3.00` H0 Rejected、`[-3, +3] -1.00`）；已回退 Bug #9 程式碼與測試至 Wave 1B-4 基線（保留完整實驗數據與診斷），[`classical_old/`](../classical_old/) 維持於 Wave 1B-4（`f7d271a`），見 [`CLASSICAL_OPTIMIZATION_EXP_LOG.md`](CLASSICAL_OPTIMIZATION_EXP_LOG.md) Wave 1B-5。
   * **Wave 1B-6（Bug #10：ProbCut 堆疊狀態隔離與 QS 呼叫順序修正）— ❌ 已回退（REVERTED，方案 A）**：Colab `400k nodes` 跑至 **1,278 局（639 對）**打出 `218W 825D 235L`（`49.33%`，`-4.60 ± 11.30 Elo`，95% CI `[-15.90, +6.70]`，`z = -0.849`, `LOS = 19.8%`，`SPRT[0, +10] = -3.25` H0、前後半雙負 `49.61% / 49.06%`）；依方案 A 將 `classical/` 與 `classical_old/` 一併回退至 **Wave 1B-4（`f7d271a`）**。見 [`CLASSICAL_OPTIMIZATION_EXP_LOG.md`](CLASSICAL_OPTIMIZATION_EXP_LOG.md) Wave 1B-6。
   * **Wave 1B-7（Bug #11：Lazy SMP 根節點首著所有權與根層 Fail-Low `(score, move)` 一致性）— ❌ 已回退（REVERTED，方案 A）**：90 項測試全過、20 盤面 Depth-15 `+4.65%` 節點，但 Colab 2T `500 ms/move` 至 **526 局（263 對）**打出 `87W 321D 118L`（`47.05%`，**`-20.50 ± 18.52 Elo`**，95% CI `[-38.86, -2.25]`，`LOS = 1.4%`，`SPRT[0, +10] = -2.96` H0 Rejected，長局 `51–80` 步跌至 `43.6%`）；已將 `classical/`、[`classical_old/`](../classical_old/) 與測試全部回退至 **Wave 1B-4 黃金基線（`f7d271a`）**（根因：強覆寫根 TT 切斷 2T SMP 共享紅利且以 Move 1 低分過度擴寬 Aspiration Window），見 [`CLASSICAL_OPTIMIZATION_EXP_LOG.md`](CLASSICAL_OPTIMIZATION_EXP_LOG.md) Wave 1B-7。
   * **Wave 1B-8（Bug #12：QSearch 重複局面偵測與 `move_stack`/`piece_stack` 追蹤）— ✅ 已通過 SPRT H1 驗收並同步 `classical_old/`**：87 項測試全過、20 盤面 Depth-15 總節點 **`-11.23%`**；Colab `400k nodes` 至 **3,198 局（1,599 對）**打出 `564W 2121D 513L`（`50.80%`，**`+5.54 ± 6.55 Elo`**，95% CI `[-1.01, +12.09]`，`LOS = 95.1%`，**`SPRT[-3, +3] LLR = +2.98` H1 Accepted**、`[-5, 0] +3.60` H1、`[-10, 0] +9.44` H1，雙半皆正 `50.25% → 51.34%`），已同步 [`classical_old/`](../classical_old/) 作為 Wave 1B-9 對照基線，見 [`CLASSICAL_OPTIMIZATION_EXP_LOG.md`](CLASSICAL_OPTIMIZATION_EXP_LOG.md) Wave 1B-8。
   * **Wave 1B-9（Bug #13 + #22：條件式過路兵雜湊＋`make_null_move` 保留半步鐘）— ✅ 已正式接納並同步 `classical_old/`**：對齊 Polyglot／Stockfish 僅於鄰近有敵兵可吃時記錄 EP 格與 XOR 雜湊鍵，並移除 `make_null_move` 內錯誤的 `game_state[3] += 1`；**`unittest` 93 / 93 全過**＋**`test_zobrist.py` 10 / 10 全過**＋Perft／逐節點雜湊一致性全過；各熱路徑函式 `1` 過載、`unresolved: []`；20 盤面 Depth-15 `9,215,297 → 10,383,390`（`+12.68%`、`6/20` 變著、`16/20` 變分），2 輪交替 Depth-14 實測 TT 命中率由 `5.47% → 6.21%`（`+13.5%`）、交替 NPS 均值 `551,506 → 537,915`（`-2.46%`）；Colab `400k nodes` 完整 **1,406 局（703 對）**打出 `249W 893D 264L`（`49.47%`，`-3.71 ± 10.58 Elo`，CI `[-14.29, +6.87]`，`[-5, 0] -0.21`，depth `16.98 vs 16.99 p=0.63`），維持正式接納並同步 [`classical_old/`](../classical_old/)，見 [`CLASSICAL_OPTIMIZATION_EXP_LOG.md`](CLASSICAL_OPTIMIZATION_EXP_LOG.md) Wave 1B-9。
   * **後續待辦**：Wave 1B 核心 P0／P1 修復已告一段落；**Wave 1C（P2 清理 `#20, #21, #24, #26, #27, #28, #31`）已完成且通過 30 盤面 Depth-15 `0 / 30` 零變動驗證**；現推進 **Wave 3 高 ROI 項目**（剩餘 `#19` 留待 `S-9`、`#23` 可併入 `S-7`、`#1 Part B` 因 E73/E80 互動風險暫緩）。
4. **Wave 1C（零樹變動 P2 安全／契約／SMP 清理包 `#20, #21, #24, #26, #27, #28, #31`）— ✅ 已完成並通過 30 盤面 Depth-15 零變動驗證**：162 / 162 測試全過（含 [`tests/test_wave1c_fixes.py`](../../tests/test_wave1c_fixes.py) 14/14），30 盤面 Depth-15 `16,023,923` 總節點／著法／評分 **0 / 30 差異**，詳見 [`CLASSICAL_OPTIMIZATION_EXP_LOG.md`](CLASSICAL_OPTIMIZATION_EXP_LOG.md) Wave 1C。
5. **Wave 3（高 ROI 搜尋／HCE 強化 — 嚴格單軸 SPRT）**：
   * **Wave 3-1（`S-1`：雙側 Non-Pawn Correction History）— ❌ 已回退（REVERTED，選項 A）**：雖然冷盤面 Depth-15 省 `-7.49% ~ -9.30%` 節點，但 Colab `400k nodes` 1,492 局打出 `236W 1009D 247L`（`49.63%`，`-2.56 ± 9.93 Elo`，`SPRT[0, +10] LLR=-2.95 H0`，`mean_d -0.05 p=0.0052`，同深度節點比 `1.001–1.006`）；已依選項 A 回退 `S-1` 至單側儲存並保留 Wave 1C，詳見 [`CLASSICAL_OPTIMIZATION_EXP_LOG.md`](CLASSICAL_OPTIMIZATION_EXP_LOG.md) Wave 3-1。
   * **Wave 3-2（`S-10` 單核/Helper 期望窗口：`averageScore` EMA＋緊縮線性視窗 `MIN=10, BASE=14, GROW=47`）— ✅ 已通過 `SPRT[0, +10] H1` 驗收並同步 `classical_old/`**：**126 / 126** 測試全過、`warm_import = 5.41s` / 各 `1` 過載 / `0` `.numba.unresolved$`；20 標準盤面 Depth-15 `-18.48%`（`10,383,390 → 8,464,667`），120 盤面多核心實搜 Depth-15 `-4.20%`（`39,854,125 → 38,181,475`，幾何均值 `0.8962`，戰術 `-19.60%` / `68W-51L`）；Colab `300k nodes` 至 **1,584 局（792 對）**打出 `337W 970D 277L`（`51.89%`，**`+13.17 ± 10.33 Elo`**，95% CI `[+2.85, +23.51]`, **`SPRT[0, +10] LLR = +2.95` H1 Accepted**, `mean_d +0.11 p=2.48e-10`）；已同步 [`classical_old/`](../classical_old/)（`c052c97`）作為 Wave 3-3 對照基準，見 [`CLASSICAL_OPTIMIZATION_EXP_LOG.md`](CLASSICAL_OPTIMIZATION_EXP_LOG.md) Wave 3-2。
   * **Wave 3-3a（`S-4` `evalDiff` 安靜歷史消融）— ⏸️ 暫緩**：120 盤面 Depth 14/15 ＋ 24 開局×8 步暖上下文消融顯示正偏移會膨脹暖歷史 `+14.4% ~ +22.0%`、負偏移僅靠過度壓低 `(piece, to)` 主歷史均值觸發過剪，暫緩至 `S-9` 分色 butterfly 後再評。
   * **Wave 3-3（`S-3` Cuckoo `upcoming_repetition` 早期重複偵測）— ✅ 無退化持平 & 續留基準**：80 KiB Cuckoo 表＋`_has_upcoming_repetition_jit`＋`_search`（`ply > 0, not is_exclusion_search, alpha < 0`）截斷；Oracle `8,350 / 8,350` `0 FP / 0 FN`、120 盤面 D15 `-7.30%`；Colab `300k nodes`（[`tournament_colab_runner_se_multicut copy 6.ipynb`](../../tournament_colab_runner_se_multicut%20copy%206.ipynb)）581 對反彈後跑至終局 **2,216 局（1,108 對）**收斂為 `398W 1416D 402L`（`49.91%`, `Elo = -0.63 ± 8.47`, 95% CI `[-9.10, +7.85]`, `SPRT[0, +10] = -3.01` H0, `[-3, +3] = -0.20`, `[-5, 0] = +0.50`, `mean_d 16.40 vs 16.34 +0.06 ply p=2.42e-5`），統計持平無退化並續留於 [`classical/`](.) 與 [`classical_old/`](../classical_old/)，見 [`CLASSICAL_OPTIMIZATION_EXP_LOG.md`](CLASSICAL_OPTIMIZATION_EXP_LOG.md) Wave 3-3。
   * **Wave 3-4（`S-5` QSearch 戰術剪枝與精化組）— ✅ 已通過 `SPRT[0, +10] H1` 驗收並同步 `classical_old/`**：Non-PV TT 截斷守衛、非決戰 TT 界限精化 `best_eval`（嚴守 E82 不接 Correction History）、`QS_MOVE_COUNT_LIMIT = 2`（豁免回吃／升變／將軍）、SEE-vs-Alpha delta 剪枝＋Fail-Soft `best_eval`、非吃子逃將跳過與 `_is_qs_stalemate_jit`；**135 / 135** 測試全過（`13.077s`）、5 函式各 `1` 過載 / `0` `.numba.unresolved$`；對 `S-3` 120 盤面 D15 `-4.33%`／24×8 D12 `-18.34%`／300k `+0.20 ply`；Colab `300k nodes`（[`tournament_colab_runner_se_multicut copy 7.ipynb`](../../tournament_colab_runner_se_multicut%20copy%207.ipynb)）至 **972 局（486 對）**打出 **`New 513.0 - 459.0 Old`（`222W 582D 168L`, `52.78%`, `penta=[19, 85, 227, 133, 22]`, `Elo = +19.32 ± 13.63`, 95% CI `[+5.72, +32.99]`, `SPRT[0,+10]=+2.98` H1 Accepted, `mean_d 16.63 vs 16.26 +0.36 ply p=4.75e-66`, `NPS +2.2% p=4.69e-17`）**；已同步至 [`classical_old/`](../classical_old/) 作為 Wave 3-5（`S-2`）單軸對照基準，見 [`CLASSICAL_OPTIMIZATION_EXP_LOG.md`](CLASSICAL_OPTIMIZATION_EXP_LOG.md) Wave 3-4。
   * **Wave 3-5（`S-2` SF19 吃子／升變排序尺度、安靜欠升變分離與歷史導引 Good-Capture SEE）— ✅ 已通過 `SPRT[0, +10] H1` 驗收並同步 `classical_old/`**：依 26 組 12 核消融選定 `CAPTURE_ORDER_VICTIM_MULT = 14`、`CAPTURE_ORDER_AGGRESSOR_MULT = 0`、`CAPTURE_GOOD_SEE_DIV = 50` 並將無吃子欠升變自 `captures_buffer`/QS 移入 `quiets_buffer`（保留 `see_thr <= 0` 快路徑守衛）；**140 / 140** 測試全過（`8.574s`）、5 核心函式各 `1` 過載 / `0` `.numba.unresolved$`；對 `S-3 + S-5` 120 盤面 D15 `-10.39%`／24×8 D12 `-9.84%`／300k `+0.05 ply`；Colab `300k nodes`（[`tournament_colab_runner_se_multicut copy 8.ipynb`](../../tournament_colab_runner_se_multicut%20copy%208.ipynb)）至 **4,056 局（2,028 對）**打出 **`New 2077.5 - 1978.5 Old`（`785W 2585D 686L`, `51.22%`, `penta=[48, 414, 1028, 467, 71]`, `Elo = +8.48 ± 6.44`, 95% CI `[+2.31, +14.66]`, `SPRT[0,+10]=+3.01` H1 Accepted, `mean_d +0.04 p=6.34e-4`, `NPS +1.5% p=1.70e-31`）**；已同步至 [`classical_old/`](../classical_old/) 作為 Wave 3-6（`S-8`）單軸對照基準，見 [`CLASSICAL_OPTIMIZATION_EXP_LOG.md`](CLASSICAL_OPTIMIZATION_EXP_LOG.md) Wave 3-5。
   * **Wave 3-6a（`S-8` 評估，暫緩）**：20 組 12 核消融（LMR 負延伸、`smaller`/SE、`MC` 深度校正、`shuffling`）於目前 HCE 引擎的 `24×8 D12` 暖序列全數膨脹（`+3.94%..+133.51%`），已完整還原暫時 hook，暫不合入。
   * **Wave 3-6（`S-7` 歷史回饋深化）— ✅ 已通過 `SPRT[0, +10] H1` 驗收並同步 `classical_old/`**：經 18 組消融＋5 點微調僅保留單贏項 **`S-7a`**（[`constants.py`](constants.py) 新增 `TT_CUT_PRIOR_QUIET_MALUS = 1100`、`TT_CUT_PRIOR_QUIET_MAX_MC = 5`；[`search_heuristics.py`](search_heuristics.py) 抽出 `update_continuation_histories_all`；[`search.py`](search.py) 於 TT fail-high 剪枝時對早期安靜前步施加 5 槽連續歷史懲罰並合併重複更新區塊；[`tests/test_wave3_improvements.py`](../../tests/test_wave3_improvements.py) 新增 `TestWave3S7HistoryFeedback`）。實測相對 `S-3+S-5+S-2` 基準：120-FEN D15 **`-5.59%`**（`32.29M → 30.49M`, 開局 `-7.11%`）、24×8 D12 暖序列 **`-2.70%`**（`17.88M → 17.40M`, `gm=0.9722`）、146/146 單元測試全過；Colab `400k nodes`（[`tournament_colab_runner_se_multicut.ipynb`](../../tournament_colab_runner_se_multicut.ipynb)）至 **412 局（206 對）**打出 **`New 224.5 - 187.5 Old`（`83W 283D 46L`, `54.49%`, `penta=[2, 32, 108, 55, 9]`, `Elo = +31.29 ± 18.58`, 95% CI `[+12.78, +49.98]`, `SPRT[0,+10]=+2.96` H1 Accepted, `mean_d 18.00 vs 17.55 (+0.44 ply) p=3.80e-37`, NPS `-0.1% p=0.775`）**；已同步至 [`classical_old/`](../classical_old/) 作為下一波單軸對照基準，見 [`CLASSICAL_OPTIMIZATION_EXP_LOG.md`](CLASSICAL_OPTIMIZATION_EXP_LOG.md) Wave 3-6。
   * **Wave 3-7（`S-9a` SF19 對局歷史衰減）— ✅ 於 1,218 局（609 對）提前接納並同步 `classical_old/`**：經 24 + 18 組 12 核消融驗證僅合入 SF19 `search.cpp:326-330` 之歷史衰減策略（`ht/bh * 729//1024`、`low_ply_history.fill(102)`、保留 `cont/cap/pawn`）。Colab `300k nodes`（[`tournament_colab_runner_se_multicut.ipynb`](../../tournament_colab_runner_se_multicut.ipynb)）至 **1,218 局（609 對）**打出 **`256W 745D 217L`（`51.60%`, `penta=[17, 134, 275, 159, 24]`, `Elo = +11.13 ± 11.93`, `[-5,0]=+1.84`, `[-3,+3]=+1.80`, `[0,+10]=+1.66`, `mean_d 17.53 vs 17.08 +0.45 ply`）**；經使用者授權提前接納並同步 [`classical_old/`](../classical_old/) 作為 **`S-9b`** 基準，見 [`CLASSICAL_OPTIMIZATION_EXP_LOG.md`](CLASSICAL_OPTIMIZATION_EXP_LOG.md) Wave 3-7。
   * **Wave 3-8（`S-9b` 修復 `lph=0` ＋ `pawn_history` 減半）— ✅ 於 4,774 局（2,387 對）接納並同步 `classical_old/`**：依 `variant_ab` 消融調整 `LOW_PLY_HISTORY_AGE_RESET = 0` 與 `_age_history_tables_jit` 追加 `pawn_history` 減半（`48×24 D13` `-6.27%`、240 題戰術 `152→164/240`）；Colab `400k nodes`（[`tournament_colab_runner_se_multicut copy.ipynb`](../../tournament_colab_runner_se_multicut%20copy.ipynb)）至 **4,774 局（2,387 對）**打出 **`New 2398.0`（`880W 3036D 858L`, `50.2%`, `Elo=+1.6 ± 5.9`, 單局 `[-5,0]=+2.23`, `[-5,+5]=+1.74`）**，經使用者授權接納並同步 [`classical_old/`](../classical_old/) 作為 **`S-12`** 基準，見 [`CLASSICAL_OPTIMIZATION_EXP_LOG.md`](CLASSICAL_OPTIMIZATION_EXP_LOG.md) Wave 3-8。
   * **Wave 3-9（`S-12a + S-12c` Post-NMP `improving` 與高 50 步 TT 將死降級）— ✅ 通過 SPRT H1 驗收並同步 `classical_old/`**：經 12 組單編譯消融淘汰掉題／膨脹之 `S-12b` 後僅合入 `S-12a`（NMP 後 `improving |= static >= beta`）與 `S-12c`（`_value_from_tt` 將不可達將死分降級至 `±VALUE_KNOWN_WIN` 及 QS `is_win/is_loss` 守衛）；**170 / 170** 測試全過（`23.037s`）、240 題戰術 `164 → 168/240`（`-1.65%` 節點）、D6 遺忘解法 `101 → 95`；Colab `300k nodes`（[`tournament_colab_runner_se_multicut.ipynb`](../../tournament_colab_runner_se_multicut.ipynb)）至 **1,714 局（857 對）**打出 **`New 875.0 - 839.0 Old`（`324W 1102D 288L`, `51.05%`, `penta=[22, 176, 431, 200, 28]`, `Elo = +7.30 ± 9.53`, 95% CI `[-2.23, +16.83]`, Runner `SPRT LLR = +3.09` H1 Accepted；Penta `[-5,0]=+2.08`, `[-3,+3]=+1.85`, `[0,+5]=+1.02`, `[0,+10]=+0.97`, `mean_d 17.45 vs 17.44`, NPS `+0.2%`）**；經使用者授權正式接納並執行 `python tools/sync_classical_old.py --sync-code` 同步 [`classical_old/`](../classical_old/) 作為 Wave 3-10 衛冕基準，見 [`CLASSICAL_OPTIMIZATION_EXP_LOG.md`](CLASSICAL_OPTIMIZATION_EXP_LOG.md) Wave 3-9。
   * **Wave 3-10（`S-6a` 搜尋節點前置完整靜態評估）— ✅ 已通過 `SPRT[0, +5] H1` 驗收並同步 `classical_old/`**：經中立 Stockfish D8 固定重播之 5 路 `S-6` 拆解實驗淘汰未帶來額外增益之 `TT_FLAG_EVAL_ONLY` 寫入路徑，僅保留在 [`search.py`](search.py#L1664-L1674) `!tt_hit` 非將軍節點改直接呼叫 `_evaluate_position_jit(..., False, search_context)` 並快取 `pinned_white/black`（保留 [`evaluation.py`](evaluation.py) 內部 `LAZY_EVAL_THRESHOLD` 早退）；**224 / 224** 單元測試全過（`26.852s`，含 [`tests/test_wave3_improvements.py`](../../tests/test_wave3_improvements.py) 新增 3 項 `TestWave3S6aUpfrontFullEval`）、`warm_import = 5.98s`、6 核心函式均為 `1` 過載；相對 `S-12` 中立 `48×24 @ D13` 節點 **`-11.09%`**、`16×24 @ 300k` 暖深度 **`+0.375 ± 0.138 ply`**、`Fortress 154 @ 300k` `6/154 → 10/154`；Colab `300k nodes`（[`tournament_colab_runner_se_multicut copy 6.ipynb`](../../tournament_colab_runner_se_multicut%20copy%206.ipynb)）至 **844 局（422 對換先）**即快速打出 **`New 460.0 - 384.0 Old`（`195W 530D 119L`, 得分率 `54.5%`, 淨勝 `+76` 局, `Elo = +31.4 ± 14.3`, `SPRT[0,+5] LLR = +2.95` H1 Accepted）**；經使用者授權正式接納並執行 `python tools/sync_classical_old.py --sync-code` 同步 [`classical_old/`](../classical_old/) 作為 Wave 3-11 衛冕基準，見 [`CLASSICAL_OPTIMIZATION_EXP_LOG.md`](CLASSICAL_OPTIMIZATION_EXP_LOG.md) Wave 3-10。
   * **Wave 3-11（`E-2` 統一評估層線性 50 步衰減並移除搜尋端 `fifty_move_scale` 雙通道）— ✅ 非退化接納並同步 `classical_old/`**：針對 [`SEARCH_EVAL_INTERFACE.md`](SEARCH_EVAL_INTERFACE.md) P7 雙重扣減問題，在 [`constants.py`](constants.py#L718) 新增 `EVAL_RULE50_DAMPING_DIV = 199`、於 [`evaluation.py`](evaluation.py#L1573-L1580) 新增對稱截斷線性衰減 `_apply_rule50_damping`（對齊 SF19 `evaluate.cpp:63`，僅套用於一般／早退／多兵 K+P 評估路徑並保留 `endgame.py` SF11 `sf` 衰減與特殊殘局估值），並移除 [`search.py`](search.py) M3 `fifty_move_scale`（`hmc >= 80`）雙通道及完成 `tuner/` 同步；**260 / 260** 單元測試全過（`357.309s`）、`warm_import_s = 6.660s`、`warmup_s = 0.382s`、3 核心遞迴/SMP 函式均 `1` 過載 / `0` `.numba.unresolved$`；Colab `300k nodes`（[`tournament_colab_runner_se_multicut copy 6.ipynb`](../../tournament_colab_runner_se_multicut%20copy%206.ipynb)）至 **5,680 局（2,840 對換先）**打出 **`New 2849.0 - 2831.0 Old`（`1041W 3616D 1023L`, 得分率 `50.16%`, 和棋率 `63.66%`, Runner `Elo = +1.1 ± 5.4`, `SPRT[0,+5] = -0.98`；精確五項式 `Pentanomial = [70, 646, 1405, 634, 85]`, `Penta Elo = +1.10 ± 5.23`, `95% CI [-4.12, +6.33]`, `Penta LLR[-5, 0] = +2.53`, `[-3, +1] = +1.18`, `[-3, +3] = +0.93`）**；經使用者授權接納並執行 `python tools/sync_classical_old.py --sync-code` 同步 [`classical_old/`](../classical_old/) 作為 Wave 3-12 衛冕基準，見 [`CLASSICAL_OPTIMIZATION_EXP_LOG.md`](CLASSICAL_OPTIMIZATION_EXP_LOG.md) Wave 3-11。
   * **Wave 3-12（`E-1` 動態 Optimism / Contempt）— ❌ 於 4,338 局（2,169 對）未達增益且顯著掉 NPS，已回退（REVERTED）至 `Wave 3-11 (E-2)`（`045865a`）**：曾加入 `OPTIMISM_SCALE_K = 36`、`OPTIMISM_OFFSET_C = 75`、`OPTIMISM_MIN_DEPTH = 4`、`SearchContext` `optimism_mg/eg` 與 HCE/搜尋更新；雖預診斷 `48×24 D13` `-1.62%`、`D6 bm` `150→163`、`Tactical@300k` `166→173`，但 Colab `300k nodes`（[`tournament_colab_runner_se_multicut.ipynb`](../../tournament_colab_runner_se_multicut.ipynb)）實戰跑至 **4,338 局（2,169 對換先）**打出 **`New 2175.5 - 2162.5 Old`（`768W 2815D 755L`, 得分率 `50.15%`, 和棋率 `64.89%`, 淨勝 `+13` 局；持白 `53.57%` / 持黑 `46.73%`；前後半 `50.2% → 50.1%`）**、**`Pentanomial = [68, 462, 1088, 491, 60]`**（`WW:60 | WD:290 | WL:111 | DW:201 | DD:931 | DL:270 | LW:46 | LD:192 | LL:68`）、**`Penta Elo = +1.04 ± 6.01`**（`95% CI [-4.97, +7.05]`, `nElo = +1.79 ± 10.34`）、多模型 LLR `[0,+10] = -4.21 H0 ❌`（@459對）、`[0,+5] = -0.78`（`P(H1)=8.5%`）、`[-3,+3] = +0.66`、`[-5,0] = +1.88`，且並未降低和棋率（`64.89%` vs `E-2` `63.66%`）、出現 `LL (68) > WW (60)` 並使實戰 NPS 顯著下降 **`-0.6%`（`272,609 vs 274,244, p = 4.41e-6`）**。依投機型修改驗收紀律將 `constants.py`、`engine_types.py`、`evaluation.py`、`search.py`、`tuner/{constants_snapshot,tunable_eval}.py` 與 [`tests/test_wave3_improvements.py`](../../tests/test_wave3_improvements.py) 完整還原至 [`045865a`](CLASSICAL_OPTIMIZATION_EXP_LOG.md) `Wave 3-11 (E-2)` 衛冕基準（與 [`classical_old/`](../classical_old/) 邏輯完全一致），見 [`CLASSICAL_OPTIMIZATION_EXP_LOG.md`](CLASSICAL_OPTIMIZATION_EXP_LOG.md) Wave 3-12。
   * 原清單高 ROI 固定節點搜尋項已收割完畢；後續升級方向詳見下方 **§六、Wave 3 收斂後的後續升級路線圖**（`T-1/T-2/T-3` 限時 NPS 升級、以 `S-6a + E-2` 重調 HCE 權重、SF19 搜尋二輪審計＋4T+ `SharedHistories`、`S-11`/`E-3`/`E-4` 條件項；`S-8`、`S-12b`、`S-9c`/`S-4 +60`、`TT_FLAG_EVAL_ONLY`、`E-1` 初版均已實證淘汰或暫緩）。

---

## 六、Wave 3 收斂後的後續升級路線圖（交接基準：`Wave 3-11 E-2`，`045865a`）

> 截至 `Wave 3-11 (E-2)` 同期，`classical/` 與 [`classical_old/`](../classical_old/) 已達完全一致且乾淨的衛冕基準；從 `Wave 3-2` 至 `3-11`（`S-10`、`S-5`、`S-2`、`S-7`、`S-9a`、`S-9b`、`S-12`、`S-6a`、`E-2`）累計吃下原清單絕大多數高 ROI 固定節點搜尋紅利。接下來要再顯著突破棋力，**推薦按以下四條主線推進**（跨機 `git pull origin main` 後即可直接接續）：

### 路線 A（最高確定性限時紅利 — ✅ `T-1 / T-2 / T-3` 已同步至 `classical_old/` 成為新基準，2026-12-04）：限時 NPS 架構升級（`T-1`、`T-2`、`T-3`）

固定 `300k nodes` 已接近現行單步效率平台；**改在限時賽（例如 `--time-ms 500` 或 `250`, `--sprt-elo0 0 --sprt-elo1 5`）直接把 eval 與 movegen 省下的時間換成更深搜尋**，確定性最高：

| 代號 | 升級內容 | SF 參考 | 預期效益 | 驗證關卡與實測狀態 |
| :---: | :--- | :--- | :---: | :--- |
| **`T-1`** | **增量 PST（6,144 B `PST_PACKED` + `PSQT_SCORE_INDEX=9`）+ 每執行緒 8,192 格 `MaterialTable` Hash（60-bit 計數 + `ew_sig`）+ 非王殘局 O(1) 位元檢查早退** | `stockfish_11/src/material.cpp:118-217` | 評估提速 **`+12–20%`／限時 `+8–15 Elo`** | ✅ **已實作並同步基準**（181 單元測試、Zobrist 10/10、5 盤面 Perft d1–6 `11,915,979,654` 節點零誤、`49/49` 合法 FEN 節點恆等；成對 NPS `Wave2-20 +2.92%` / `Diverse-30 +4.91%`） |
| **`T-2`** | **專屬 `generate_evasions_buffer`、`generate_evasion_captures_buffer`、`generate_evasion_quiets_buffer` 與 O(1) `generate_legal_moves_buffer`** | `stockfish_repo/src/movegen.cpp:207-240` | **`+4–8% NPS`／限時 `+5–10 Elo`** | ✅ **已實作並同步基準**（181 單元測試、Zobrist 10/10、5 盤面 Perft d1–6 零誤、6,053 盤面 / 172 將軍盤面集合與分割 100% 等價；成對 NPS `Wave2-20 +13.61%` [vs T1 +19.17%]、`Diverse-30 +5.80%` [vs T1 +20.38%]） |
| **`T-3`** | **延遲 `generate_pseudo_legal_moves_buffer` / `generate_pseudo_legal_quiets_buffer` 易位路徑受攻檢查至合法性驗證**（保留 `is_move_pseudo_legal` 守護 TT Deep Verify） | `stockfish_repo/src/movegen.cpp:234-237` | 開中局 **`+1–2% NPS`** | ✅ **已實作並同步基準**（208 單元測試含 `test_route_a_nps.py`、Zobrist 10/10、5 盤面 Perft d1–6 零誤；成對 NPS `Wave2-20 +11.69%`、`Diverse-30 +10.92%` [vs T2 `+8.32%`]；`long_warm_bench` `@300k` `590,601 → 632,279 (+7.1%)`、Tactical `166→173/240`、Fortress `8→10/154`） |

> * **最新進度（2026-12-04）**：已將 Route A（`T-1 + T-2 + T-3`）正式同步至 `classical_old/`；後續實作的 **Wave 4-2 (`S-9c` 分色 `butterfly_history[2, 64, 64] int16`)** 於 Colab `300k nodes` 實戰 106 局打出 `15W 60D 31L`（`42.5%`, **`-52.8 ± 43.4 Elo`**）已完整回退（`S-9d` 消融亦已駁回），恢復與 Route A `classical_old/` 一致基準，見 [`CLASSICAL_OPTIMIZATION_EXP_LOG.md`](CLASSICAL_OPTIMIZATION_EXP_LOG.md) Wave 4-2。

### 路線 B（評估品質躍升）：基於 `S-6a + E-2` 新搜尋基線重調 HCE 權重

`Wave 3-10 (S-6a)` 將每個非將軍內部節點改為前置完整靜態評估，使 HCE 直接決定 `improving`、`hindsight`、`Correction History` 與各種剪枝邊界；現行 `constants.py` 評估權重與 `eval_weights` 是在舊搜尋基線下調校的：

1. **Match-SPSA（[`tune_eval_match/`](../../tune_eval_match)）**：直接針對對戰分數優化 99 槽運行時 `eval_weights`（不觸發搜尋/評估重編），或局部調整片組（`king_safety` / `passed_pawns` / `mobility` / `threats`），最後於 Colab **`300k nodes` SPRT `[0, +5]`** 驗收。
2. **Texel Tuner（[`tuner/`](../../tuner)）**：若重訓靜態監督權重，須嚴格遵守 [`.agents/rules/texel-tuner.md`](../../.agents/rules/texel-tuner.md)（混合／純 WDL `K*` 分離、無 `K=1.000`、`generate_tunable_eval` 與 `test_tunable_eval_parity.py` 校驗）後再上對戰驗證。

### 路線 C（搜尋二輪審計與多核心 SMP — ✅ Track 1 `SharedHistories` 已接納並同步至 `classical_old/`，2026-12-04）：對照 `stockfish_repo/` 重啟搜尋與多核審查

1. **Lazy SMP 4T+ `SharedHistories`（原 `S-10` 後半）— ✅ 已接納並同步至 [`classical_old/`](../classical_old/)**：用 `np.frombuffer(...).reshape(...)` 零拷貝共享 `pawn_history`（12.00 MiB）、`continuation_history`（5.625 MiB）與 4 張 hash `correction_history`（128 KiB），並鎖定 Thread 0 單次老化 `pawn_history`、對齊 SF19 保留 `continuation_correction_history` 執行緒私有（每條 Helper 省 **17.75 MiB**；**73/73** 測試全過、`8.221s` 暖重匯、`0` `.numba.unresolved$`；8T 定時達 **8.41x NPS / +2.25 ply**，詳見 §七與 [`CLASSICAL_OPTIMIZATION_EXP_LOG.md`](CLASSICAL_OPTIMIZATION_EXP_LOG.md) Wave 4-3）。
2. **新一輪 SF19 剪枝／延伸／歷史差異審計（Post-`S-6a + E-2 + Route A`）— ✅ 完整清單與零重編初篩見下方 §七**：已定位 10 項高／中 ROI 結構候選與 `ctx.tune` 零重編消融結果（確認 `T-A1` RFP `150 / blend 661` 於 `@D11` Tactical `+5` 題 / Fortress `+1` 題），建議按 **Wave C-1 → C-5** 逐軸推動。

### 路線 D（特定條件低優先項與 `E-1` 重訪前提）

* **`S-11`（12B/10B 精簡 TT + `mul_hi64`）**：`64 MB TT`（4M 條目）在 `300k nodes` 下幾乎無 Hash 覆寫壓力，僅在低 Hash（`<= 16 MB`）或更深長局（`>= 1M nodes`）才有預期 `+4–10 Elo` 紅利。
* **`E-3`（敵方閃將 `blockers_for_king`）與 `E-4`（通路兵感知 OCB 縮放）**：涵蓋率極窄（`E-3` 僅 2.9% 盤面變動；`E-4` 僅純異色格象殘局），實作前建議先在預診斷驗證無退步並於賽前鎖定 `[-5, 0]` 非退步檢定。
* **`E-1`（Dynamic Optimism）重訪條件**：若未來再測 Optimism，**不得使用純常數 MG/EG 平移**（已證實造成 `LL > WW` 與 `-0.6%` NPS 損耗），必須搭配類似 SF19 `nnueComplexity` 的局面複雜度／不平衡度門控，僅於高複雜非均勢線條放大偏好。

### 跨機接續（公司電腦）標準操作與編譯紀律

1. **接續起手式**：`git pull origin main` 後即處於乾淨衛冕基準（`classical/` == `classical_old/` == `Wave 3-11 E-2`）。
2. **開賽前預先鎖定 SPRT 假設**：
   * **投機／新增機制／架構複雜度增加** → 開賽前固定 `--sprt-elo0 0 --sprt-elo1 5`（觸及 `H1` 才接納）。
   * **修補已知 Bug／移除重複通道／簡化重構** → 開賽前固定 `--sprt-elo0 -5 --sprt-elo1 0`（證明無退步即可接納）。
3. **JIT 測試與調參紀律（避免重複冷編譯）**：
   * 參數微調先在既有暖快取下用 Python 覆寫常數做**零重編**消融掃描，定案常數後才修改檔案。
   * 變更 `constants.py` 若只影響 `search.py`，僅執行 `python -m tuner.sync_constants_snapshot`（自動只失效 `classical/search.*.nb*`）；切勿無差別清空整個 `chess_engine/classical/__pycache__/*.nb*`，且未更動 `classical_old/` 時避免不必要的 `classical_old` 重編。
   * 維持 `_search`、`quiescence_search`、`_lazy_smp_helper_loop_jit` 嚴格 **`1` 過載**與 **`0` `.numba.unresolved$`**。

---

## 七、路線 C：搜尋二輪審計報告（Post-`S-6a + E-2 + Route A` vs SF19，2026-12-04）

> 對照 [`stockfish_repo/src/`](../../stockfish_repo/src/)（`search.cpp`, `search.h`, `history.h`, `movepick.cpp`, `thread.cpp`）完成二輪搜尋與 SMP 差異審查（已主動排除 E52 / E73 / E80 / E82 / P4 / Bug #9–#11 / `S-1` / `S-4` / `S-7b–e` / `S-8` / `S-9c` / `S-9d` / `S-12b` / `TT_FLAG_EVAL_ONLY` / `E-1` 等既否決或暫緩項）。

### 1. Track 1：Lazy SMP `SharedHistories`（✅ 已接納並同步至 [`classical_old/`](../classical_old/)）
* **SF19 對齊表結構（`history.h:250-252`, `search.h:352-356`）**：
  * **跨執行緒共享（6 張 `int16` 表，每 Helper 省 `18,612,224 B = 17.75 MiB`）**：`pawn_history`（12.00 MiB）、`continuation_history`（5.625 MiB）、`pawn_correction_history`、`minor_correction_history`、`non_pawn_correction_history_white`、`non_pawn_correction_history_black`（4 × 32 KiB）。
  * **保持執行緒私有**：`history_table`、`butterfly_history`、`capture_history`、`low_ply_history`、`counter_moves`、以及 SF19 同樣維持私有的 `continuation_correction_history`（`search.h:352`）。
* **關鍵並發修復（消除 $2^N$ 過度衰減競爭）**：原 [`_prepare_search_context_jit`](search.py#L4352) 在每個 Helper 啟動時呼叫 `_age_history_tables_jit`，若共享 `pawn_history` 將導致主執行緒搜尋期間被 N-1 條 Helper 同時執行 N 次減半（`÷2^N`）。現新增 [`_age_helper_private_histories_jit`](search.py#L4314) 僅衰減 Helper 私有歷史，共享 `pawn_history` 嚴格由 Thread 0 單線程衰減一次，並於 [`reset_search_context`](engine_types.py#L986) 新增 `reset_shared=True` 旗標避免 Helper 重置互覆；注意共享表為定長 16K（非 SF19 的 `next_pow2(T)` 擴容），高核心下熱鍵可能略有快取爭用需以 4T/8T 實戰驗證。
* **本機實測結果**：`73/73` 測試全過（`test_lazy_smp.py` 新增 4T 單次衰減與 `reset_shared=False` 驗證）；`warm_import_s = 8.221s`、`0` `.numba.unresolved$`；4 盤面 1500 ms 定時 `1T 442k NPS (16.00d) → 2T 875k (1.98x, 17.00d) → 4T 2.07M (4.68x, 17.75d) → 8T 3.72M (8.41x, 18.25d)`，Depth 12 Time-to-Depth 達 `1.95x`（`0.928s → 0.477s`）。

### 2. Track 2A：零重編 `ctx.tune` 初篩結果（HCE Post-`S-6a + E-2`）
以單進程暖快取在 `24×12 @ D11`、`240` Tactical EPD `@ D11` 與 `154` Fortress EPD `@ D11` 驗證無須重編即可調整的 `SearchContext.tune` 槽位：

| 變體 | `ctx.tune` 調整 | `warm_24x12@D11`（vs `ctrl-PV`） | `Tac@D11 (240)` | `Frt@D11 (154)` | 結論 |
| :--- | :--- | :---: | :---: | :---: | :--- |
| `ctrl` | 現行預設值 | `8,001,135` (`+0.00%`, `gm=1.0000`) | `156` (`13.92M`) | `13` (`7.68M`) | 基準 |
| **`T-A1`** | `RFP_MULT=150, RFP_BLEND_BETA=661` | `8,390,466` (`+4.87%`, `gm=1.0467`) | **`161 (+5)`** (`13.15M, -5.5%`) | **`14 (+1)`** (`7.37M, -4.0%`) | **雙向增解且省節點（Wave C-5 首選）** |
| `T-A2` / `T-D1` / `T-B2` / `T-F1` | 單調 `BLEND=661` / `PROBCUT_STYLE=1` / `HIST_SCALE=280` / `LMR_RELIEF=512` | `+11.67% .. +16.58%` | `153..159` | `9..12` | ❌ 各自略傷戰術／要塞 |
| `T-C1` / `T-E1` / `T-E2` / `T-B1` | 強 `malus 1400` / 降殺手反制分 / 強 `cutNode 2600` | `+7.98% .. +15.34%` | `145..156` | `7..12` | ❌ HCE 排序下殺手／溫和懲罰不可過度移除或暴力放大 |

### 3. Track 2B：Top 10 結構性候選項目（建議後續 Wave C-1 ～ C-5 推進順序）

| 順位 | Wave | 項目與關鍵程式碼位置 | SF19 差異核心 | 預估效益 / 風險 |
| :-: | :---: | :--- | :--- | :---: |
| **1** | **C-1** | **前置 `if depth <= 0: return quiescence_search(...)` + QS Cuckoo + 清除死分支 `static_eval_is_full` + `_value_from_tt` 補齊**（`search.py`） | 消除 ~50% `_search` 呼叫重複執行 MDP/重複檢查/TT/將軍判定與葉節點雙重計數；縮減 LLVM IR；補全 4 處 50 步將死降級呼叫（`search.cpp:730, 1662`） | **✅ 已接納並同步基準**（`48×24 D13` 耗時 `40.8s→37.1s [-9.1%]`、394 EPD McNemar `25L/21G p=0.66`、`125/125` 測試、`0 unresolved`） |
| **2** | **C-2** | **Correction History：分色完整 `16,384`/色 `pawn`/`minor` 校正 + Fail-Low `NO_MOVE_DIV = 7` 比例（`UPDATE_DEPTH = 4`）**（`search.py`, `constants.py`, `engine_types.py`） | 初版 `UPDATE_DEPTH=1` + 每色 `8,192` 桶於 Colab `300k n` 666 局 `-2.09 ± 15.10 Elo`；修訂為 `CORRECTION_COLOR_SIZE=32768`（每色完整 16K 桶）並恢復 `UPDATE_DEPTH=4`（`search.cpp:89-100`） | **✅ 已接納並同步基準**（4,066 局 `300k n`: `672W 2771D 623L`, `50.60%`, **`+4.19 ± 5.79 Elo`**, **`SPRT[-5,0]=+3.83 H1 ✅`**, `[-3,+3]=+2.88`） |
| **3** | **C-3** | **移除 `low_material_pruning_guard`（`<=7` 子全關殘局剪枝）+ `side_non_pawn_count > 0` 門控 + `_is_stalemate_last_piece_sac` SEE 防護**（`search.py`, `constants.py`） | 恢復 `KRPPvKR`/`KBNvKR` 殘局之 Razoring/RFP/Step 14 剪枝；以 `side_non_pawn_count > 0` 守護 `K+P` 純兵殘局並於 `alpha < 0` 保護最後非兵單子逼和犧牲（`search.cpp:991, 996, 1166, 1193`） | **✅ 已接納並同步基準**（5,748 局 `2T 500ms`: `1117W 3567D 1064L`, `50.46%`, **`+3.20 ± 5.47 Elo`**, **`SPRT[-5,0]=+3.66 H1 ✅`**, `+0.44 ply`, 長殘局 `53.4%–53.6%`） |
| **4** | **C-4** | **`score_quiets` 加入 `threatByLesser` 威脅逃離／送吃排序 + 修復 Bug #23 & `priorCapture` Fail-Low 獎勵 + `low_ply_history` `(5, 4096)` 縮容與 TT 更新**（`search_heuristics.py`, `search.py`, `engine_types.py`, `constants.py`） | `_compute_threat_by_lesser_masks` (`mult=45`)；新增 `captured_piece_stack` 128B 實作 Bug #23 與 `PRIOR_CAPTURE_FAIL_LOW_BONUS=560`；`low_ply_history` 640→40 KiB 並抽共用 `update_low_ply_history` 至 TT fail-high（`movepick.cpp:201-210`, `search.cpp:1599-1609, 2051`） | **✅ 已接納並同步基準（`e94283d`）**（`4,304` 局 `2T 500ms`: `876W 2627D 801L`, `50.87%`, **`+6.05 ± 6.37 Elo`**, `nElo +9.87`, **`SPRT[-3,3]=+3.44 H1 ✅`**, **`[-5,0]=+4.06 H1 ✅`**） |
| **5** | **C-7** | **對齊對流 RFP（結合 `T-A1`：`RFP_MAX_DEPTH = 16`、`RFP_BASE_MULT = 150`、`RFP_NO_TT_PENALTY = -20`、`RFP_SCORE_BETA_WEIGHT = 412`、`d=1` 允許 `improving`）**（[`search.py`](search.py), [`constants.py`](constants.py)） | `RFP_NO_TT_PENALTY` 修正符號為 `-20`、`max(0, depth - imp)` 解鎖 `d=1 improving`、對齊對流 RFP 邊界（`search.cpp:996-1008`）；Wave 4-11 單軸對測 `412 vs 661` 後採 `412` 統一新舊基準 | **✅ 已接納並統一基準（`412`）**（Wave 4-10 Colab `2T 500ms` `490` 局 **`103W-342D-45L` (`55.92%`)**, **`+41.32 ± 16.09 Elo`**, `nElo +79.76`, **`SPRT[0,10]=+5.51 / [-3,3]=+3.77 / [0,5]=+2.95 H1 ✅`**；Wave 4-11 `412 vs 661` `954` 局 `136W-685D-133L` `+1.1 ± 11.7 Elo` 持平且 `412` D12 戰術 `+4`／300k `+2`） |
| **6** | **C-6** | **Step 14/15 Quiet FP 改用 `lmrDepth < 12`（`FP_MAX_LMR_DEPTH = 12`）、解除 `PRUNING_SHALLOW_DEPTH=12` 硬上限、LMP 後 `skip_quiets`**（[`search.py`](search.py), [`constants.py`](constants.py)） | Quiet FP 由 raw `depth <= 6` 改為 `lmr_d < 12`；移除 Step 14/15 `depth <= 12` 與 `lmp_limit` 硬截斷；LMP 後設 `skip_quiets = True` 跳往 `STAGE_BAD_CAPTURES`／提早結束 `STAGE_BAD_QUIETS`（`search.cpp:1166-1231`） | **✅ 已接納並同步基準**（`48×24 D13` 節點 `-3.35%`、暖序列 `NPS +11.8%`；`250ms` 300 局 **`67W-192D-41L`**, **`+30.19 ± 23.52 Elo`**, `+0.35 ply`, `NPS +7.6%`） |
| **7** | **C-5** | **ProbCut `depth >= 3`（`probCutDepth <= 0` 僅跑 QS）、`raw_static_eval` 寫回 ＋ 位元遮罩 fast-path**（`search.py`, `constants.py`） | 曾實作 `PROBCUT_MIN_DEPTH = 3`、`if probcut_sub_depth > 0`、`raw_static_eval` 寫回及 `pc_valid_targets`/`pc_kept`；2T `700 ms` Colab 2,634 局 `-3.56 ± 7.56 Elo` 後已隨 C-5 整體回退至 Wave C-4（fast-path 可日後獨立評估）（`search.cpp:1057-1105`） | **❌ 已回退至 C-4（`6ed3a08` 2,634 局 `-3.56 ± 7.56 Elo`）** |
| **8** | **C-5** | **LMR 二階項：`alpha - tt_refined_eval` 靜止項**（`search.py`, `constants.py`）；剩餘：`searched_legal_moves > 1`、`LMR_RESEARCH_SHALLOWER_MARGIN` 收緊、Non-PV Move-1 Step 19 | 曾實作 `LMR_EVAL_DIFF_MULT = 4` × `clamp(alpha - tt_refined_eval, -50, 75)`，已隨 C-5 回退至 Wave C-4；未來須與其他子項拆軸單獨驗證（`search.cpp:1316-1404`） | **❌ 已回退至 C-4** |
| **9** | **Wave 4-12** | **TT fail-high 安靜著法獎勵收斂（`TT_FH_BONUS_SCALE = 112`, `TT_FH_BONUS_CAP = 695`）**（[`search.py`](search.py), [`constants.py`](constants.py)） | 將 `_update_tt_fail_high_history` 由 `min(137*d, 2026)` 收斂至 SF19 `min(112*d, 695)`（`search.cpp:884`），減輕未展開節點 TT 截斷對全域安靜歷史的過飽和污染 | **⏳ 已實作並完成預診斷（待 Colab SPRT）**（`68/68` 測試、`0 unresolved`；300k Tactical **`180→191/240 (+11)`**、Fortress **`11→14/154 (+3)`**；`48×24 D13` `+3.24%`） |
| **10** | **C-5** | **PV `tt_move` `d=0` 保底延伸（`pv_tt_extend`）**（`search.py`）；剩餘：`IIR !allNode`、`IIR_MIN_DEPTH`、`HINDSIGHT_EVAL_SUM_MARGIN`、QS `tt_depth == 0` 精化 | `pv_tt_extend` 保底 `>= 1` 已隨 C-5 整體回退至 Wave C-4；`IIR` 維持 All-node（`search.cpp:1051, 1417`） | **❌ 已回退至 C-4** |
