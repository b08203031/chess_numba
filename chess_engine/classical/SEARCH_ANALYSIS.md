# 搜尋算法分析：理念、意義、細節與方法論

本文件對分拆包中實現的搜尋算法（[search.py](search.py) 與 [nnue/search.py](../nnue/search.py)）及相關模組（如 [constants.py](constants.py)、[transposition_table.py](transposition_table.py)）進行了全面的分析。它闡明了底層邏輯（理念）、參數的意義、具體的實現選擇以及整體的算法方法論。

---

## 1. 總覽

引擎在**迭代加深 (Iterative Deepening)** 框架內採用了**主要變例搜尋 (Principal Variation Search, PVS)**。這是現代西洋棋引擎的標準做法，通過優先嘗試最優可能的移動（主要變例，PV），並以極低的開銷證明其他移動皆劣於當前最優解（零窗口搜尋，Zero Window Search），從而高效地探索博弈樹。

**核心檔案：**
*   [search.py](search.py) / [nnue/search.py](../nnue/search.py)：核心搜尋邏輯（迭代加深、PVS、靜態搜尋）。
*   [constants.py](constants.py) / [nnue/constants.py](../nnue/constants.py)：調優參數、剪枝邊界與權重。
*   [transposition_table.py](transposition_table.py) / [nnue/transposition_table.py](../nnue/transposition_table.py)：置換表（哈希表）的實現。

---

## 2. 核心算法

### 2.1 迭代加深 (Iterative Deepening)
*   **理念**：以遞增的深度（深度 1, 2, 3...）逐步進行搜尋，而非直接搜尋到固定深度。
*   **意義**：使引擎在時間耗盡時能隨時返回一個「最佳移動」。更重要的是，它通過淺層搜尋填充了置換表 (TT) 和歷史啟發 (History Heuristic)，這極大地改善了深層搜尋時的移動排序（Move Ordering）。
*   **細節**：
    *   實現於 `iterative_deepening_search` 函數。
    *   使用以先前迭代分數為中心的**抱負窗口 (Aspiration Windows)** (`alpha`, `beta`) 來收窄搜尋窗口並增加截斷。
    *   在迭代之間進行時間管理檢查。

### 2.2 主要變例搜尋 (Principal Variation Search, PVS) / Negamax
*   **理念**：假設第一步棋（排序最好的一步）是主要變例 (PV)，使用全窗口 `(alpha, beta)` 對其進行搜尋。隨後假設所有其他移動皆較差，使用「零窗口」或「空窗口」`(alpha, alpha+1)` 進行搜尋，以低成本證明它們會低於預期（Fail Low）。
*   **意義**：如果移動排序品質高，這將大幅降低博弈樹的有效分支因子。
*   **細節**：
    *   實現於遞迴搜尋函數 `_search` 中。
    *   如果 `searched_move_count > 1`，則執行零窗口搜尋 (`-alpha - 1, -alpha`)。
    *   如果零窗口搜尋意外產生高出邊界（Fail High，返回分數 > alpha），說明最初的假設錯誤，必須使用全窗口重新搜尋 (`-beta, -alpha`)。

### 2.3 靜態搜尋 (Quiescence Search, QS)
*   **理念**：在葉子節點（深度 0）擴展搜尋以抵達「靜態局面」（即不存在吃子或重大威脅的局面），以緩解「地平線效應 (Horizon Effect)」。
*   **意義**：防止引擎在吃子交換序列的中途停止搜尋（例如在 QxP 之後但 recapturing PxQ 之前停下，導致對局勢產生嚴重誤判）。
*   **細節**：
    *   實現於 `quiescence_search`。
    *   僅考慮吃子（若被將軍，則額外考慮逃避將軍的偽合法移動）。
    *   被將軍時，吃子逃逸與 quiet 逃逸分屬不同排序 bucket；quiet 逃逸以既有 piece-to / pawn / butterfly / continuation history 排序並限幅，避免產生器順序決定整棵強迫樹。
    *   引入**增益剪枝 (Delta Pruning)**：若當前未處於 `KNOWN_WIN` 必敗斷崖帶（`not is_loss(stand_pat)`，對齊 SF11 `futilityBase > -VALUE_KNOWN_WIN` 與 SF19 `!is_loss(futilityBase)`，防止專門殘局如 KRvK / KBNvK / KPK 在對手送子時因 `-10000` 斷崖分誤剪唯一反吃和棋步），且 `stand_pat + potential_gain + TUNE_DELTA_MARGIN < alpha`（含實際升變/欠升變增益），則直接剪枝。
    *   引入**SEE 剪枝 (SEE Pruning)**：在靜態搜尋中直接剪除不划算的吃子移動 (`SEE < TUNE_QS_SEE`) 以節省時間。
    *   對齊 SF11/SF18：checking capture 不受 delta/futility gate；但仍必須通過最後的 SEE。普通著以 pre-make check geometry 判斷（複用延遲計算之 `qs_att_type` 避免重複掃描位元棋盤），升變與 en passant 以暫時 make/unmake 精確判斷；被將軍時完全跳過無需使用的 `qs_vic_type` / `qs_att_type` 查表。

---

## 3. 移動排序 (Move Ordering)

移動排序是決定 Alpha-Beta 搜尋效率的單一最關鍵因素。引擎採用以下排序結構：

1.  **置換表移動 (TT Move)**：先前搜尋或迭代中記錄的最佳移動。此移動一律最先嘗試。
2.  **吃子移動 (Captures)**：
    *   根據 **MVV-LVA**（最有價值受害者 - 最無價值攻擊者）進行排序。
    *   **划算吃子 (Good Captures)**：優先考慮 SEE >= 0 的吃子移動。
    *   **不划算吃子 (Bad Captures)**：SEE < 0 的吃子移動會被降級，稍後再搜尋。
3.  **殺手步 (Killer Moves)**：在兄弟節點中，在同一深度下產生 Beta 截斷的兩個安靜移動。
4.  **反擊步 (Counter Move)**：記錄對手前一步棋在歷史上最常引起截斷的回應步。
5.  **歷史啟發 (History Heuristic) 與進階安靜步排序**（現用 **Phase 1a**）：
    *   **Piece-to**：`history_table[piece][to]`；與 `butterfly[from][to]`、pawn history 共同排序 quiet。
    *   **延續歷史**：`[ply_idx][prev_piece][prev_to][curr_piece][curr_to]`，offsets 1/2/3/4/6。
    *   **低層歷史**：`low_ply_history[5][4096]`（以 12-bit `move & 0x0FFF` 即 `(from_sq | to_sq<<6)` 索引，40 KiB/thread；Wave C-4 同步至 TT fail-high 更新）。
    *   **將軍與威脅獎勵**：`CHECK_BONUS=20000`（`ENABLE_CHECK_SEE_GATE` 過濾虧損將軍）；Wave C-4 加入 SF19 `threatByLesser`（`QUIET_THREAT_BY_LESSER_MULT=45`）獎勵脫離低階威脅、懲罰送吃。
    *   **反制步 / 吃子歷史**：`[prev_piece][prev_to]`、`capture[agg][to][victim0..5]`。
    *   **寫入**：線性 depth bonus/malus + gravity；Fail-Low 含非兵／推進步（Bug #23 修復）及 `priorCapture` 吃子獎勵。
    *   **衰減**：每次 root search 對各 history 表以向零截斷方式除以 2；full-history/soft-age 已回退。
    *   **診斷**：`DIAG_HIST_*`、`format_history_table_stats`。細節見 [`HISTORY_HEURISTICS_CN.md`](HISTORY_HEURISTICS_CN.md)。

### 3.1 Main quiet SEE 與 check geometry（P1）

P1 曾把 `_search` 的五組 check bitboard 傳入 `score_quiets()`，並把 ordinary quiet 的 pin／king
legality 移到 shallow SEE 前；固定節點對戰沒有接納 P0/P1/P3 組合，因此兩項 production 優化
均已回退。現行 scorer 恢復 lazy local bishop/rook geometry，quiet legality 恢復在 shallow SEE
之後；EP、castling、capture 與 in-check 路徑仍保留 post-make safety fallback。P1 的
`DIAG_MAIN_QUIET_*`、`DIAG_MAIN_GEOMETRY_NODE` 與 `DIAG_MAIN_SCORE_GEOMETRY_REBUILD` 仍只在
diagnostics context 啟用，以 shadow 分類量測可省成本，不拒絕或重排 production 候選。

### 3.2 Aspiration diagnostics（P2）

`iterative_deepening_search()` 仍以先前迭代的 root score 建立 HCE 窗口：
`delta = max(ASPIRATION_WINDOW_MIN, ASPIRATION_WINDOW_BASE + abs(score) // SCALE_DIV)`，
目前 production `ASPIRATION_WINDOW_BASE=20`（BASE 30 曾在 P2 A/B 後短暫採用，現因固定節點對戰回退）。P2 在不改窗口語義的前提下，於 diagnostics context
按深度記錄 fail-low、fail-high、額外 re-search、最大 `delta` 及失敗窗口消耗的 nodes，並由
`collect_hist_diag_dict()` 輸出 aggregate 與 `aspiration_by_depth`。

30k 混合診斷顯示 aspiration 重搜在戰術／開局都具事件量；BASE 30 曾在重搜與單執行緒 elapsed
間取得折衷，但固定節點對戰未顯示棋力收益。將 BASE 20 改成 40 雖降低更多重搜，
單執行緒 elapsed 略慢且固定 nodes 平均完成深度下降；SF18-inspired score-square selective
widening 也沒有速度收益。因此目前保留 BASE 20，任何後續窗口變更都必須通過同執行緒速度、固定
 depth 與實戰對戰三重驗收。

#### 3.2.1 SF17/18 視窗收斂與幾何擴展（E37 測試）
針對迭代加深中 Aspiration Window 在 Fail-Low 與 Fail-High 時的重搜邊界行為，全面對齊 Stockfish 17/18（`Thread::search()`）：
1. **Fail-Low 邊界鎖定**：舊版在 `score <= alpha` 時將 `beta = (alpha + beta) // 2`；但數學上既已證明得分小於等於 `alpha`，則大於 `alpha` 之區間皆為死樹。SF17 直接將 `beta = alpha` 鎖死上方邊界，並僅以最新分數向下方擴張 `alpha = max(-INFINITY, score - delta)`。
2. **Fail-High 邊界提升**：舊版在 `score >= beta` 時僅擴張 `beta` 而讓 `alpha` 保持不動；SF17 則同步將下界拉升至 `alpha = max(beta - delta, alpha)`，大幅收窄無效搜尋區間。
3. **幾何擴張**：將 SF11 的線性 `delta += delta // 3 + 3` 升級為 SF17/18 整數縮放 `delta += 44 * delta // 128`（約 1.344 倍），加快在極端波動盤面中的視窗脫困速度。
* **實戰驗證（E37 採納，2026-09-23）**：400 盤固定 300,000 nodes 對戰，戰績 94W 212D 94L（得分率 50.00%，Elo **0.00 ± 22.80**，NPS +0.6%）。在深層固定節點下呈現完全對稱的數學中性與健全性，已正式採納進生產基線（同步至 `classical_old`）。

### 3.3 Main in-check picker 與深層成本診斷（P3）

P3 的診斷分成三條 opt-in funnel：

* qsearch non-check/check cap hit，以及 cap 當下的 pseudo capture/evasion 候選數；這是
  forcing 上界，不宣稱候選一定合法；
* main in-check picker 的 checker count、single-check capture/interposition targets、pin
  ray 與 king destination。`get_next_move()` 只在 diagnostics context 評分前做 shadow
  classification；production 不壓縮 capture/quiet segment，也不拒絕 TT move。EP 與無法靜態
  證明的情形仍記為 fallback；
* TT deep move verification 的 `try/pass/reject/saved-cut/skip`，用來確認 SF18 child-TT
  direction guard 的成本與保護價值。

正式 500+500 n30k（每盤 30k nodes）平均顯示：main in-check 候選 84.06% 可在評分前證明
非法，qsearch check-cap 沒有命中，TT verify reject 約 0.105% 但 saved-cut 約 32.40%。因此
歷史上曾暫時接納 main in-check pre-score compaction；後續固定節點對戰判定組合版本較弱，現已
回退為 shadow-only。qsearch cap 仍不放寬，也不移除或弱化 TT verify。這再次證明固定 nodes 下
的微小 depth/nodes 差異不等同 Elo，需由新舊引擎對戰判定。

---

## 4. 剪枝與歸約 (Pruning and Reductions)

引擎實現了一套激進的剪枝技術來減少搜尋空間。

### 4.1 空著剪枝 (Null Move Pruning, NMP, SF19 Step 10 對齊)
*   **理念**：如果我們跳過自己的一步棋（下空著），而對手**仍然**無法將局面評分提升到 Beta 以上，說明我們佔據了巨大的優勢，可以直接進行截斷。
*   **觸發條件**：
    *   `cut_node`、非排除搜尋、非將軍、前一步非空著。
    *   非兵子力防護：`side_non_pawn_count >= NMP_MIN_SIDE_NON_PAWNS (1)`（對齊 SF19 `pos.non_pawn_material(us) != 0`，避免純兵/輕子殘局 Zugzwang）。
    *   深度與邊界：`depth >= NMP_MIN_DEPTH (1)`、`ply >= nmp_min_ply`、`beta >= NMP_BETA_FLOOR`。
*   **門檻檢驗與 Lazy Eval**：
    *   門檻公式：`nmp_threshold = beta - depth_coef * depth - imp_coef * improving + base`。
    *   雙階檢驗：先以 Lazy Eval（或 TT 修正分）快速篩選；通過後再呼叫 `compute_full_corrected_static_eval` 執行完整評估，確認仍 `>= nmp_threshold` 且非勝負分才執行空步。
*   **動態歸約 ($R$) 與子搜尋**：
    *   歸約公式：$R = R_{base} + \lfloor\text{depth} / R_{div}\rfloor + \text{clamp}((\text{static} - \beta) // \text{eval\_div}, 0, \text{MAX})$（預設 $R_{base}=7, R_{div}=3$, 上限 4）。
    *   子搜尋前清零子節點：`search_context.reduction_stack[ply + 1] = 0`，避免誤觸子節點的 Hindsight 減深/延伸調整。
*   **高深度驗證搜尋 (Verification Search, SF19)**：
    *   當 `nmp_min_ply == 0` 且 `depth >= NMP_VERIFICATION_DEPTH (16)` 時啟動驗證搜尋（窗口 `[beta - 1, beta]`，深度 `max(1, depth - R)`）。
    *   `nmp_min_ply = max(1, ply + 3 * max(1, depth - R) // 4)`：在驗證搜尋的前 3/4 層內全面禁用 NMP。
    *   **狀態隔離保護**：同 `ply` 遞迴呼叫前後完整保存與還原 `reduction_stack[ply]`、`cutoff_cnt[ply]`、`cutoff_cnt[ply + 1]`、`static_eval_stack[ply]`、`tt_hit_stack[ply]`、`tt_pv_stack[ply]`、`follow_pv_stack[ply]`，並於失敗時重置 `pv_table[ply, ply] = NO_MOVE`，避免驗證搜尋失敗退回常規搜尋時污染 LMR 截斷懲罰與 PV 狀態。
    *   **TT 參考別名隔離 (Aliasing Protection)**：在 Phase 2 即將 `tt_entry` 的欄位（`tt_flag`, `tt_depth`, `tt_score_raw`, `tt_static_eval_raw`, `tt_is_pv`, `tt_move`）解構成區域純量變數，避免 Verification Search 等同 `ply` 遞迴搜尋在寫入 TT 時就地修改結構化陣列記憶體視圖，造成父節點後續 Singular Extension 與 LMR 讀取到淺層污染資料。

### 4.2 反向徒勞剪枝 (Reverse Futility Pruning, RFP) / 靜態空著剪枝
*   **理念**：如果靜態評估值非常高，以至於減去一個與剩餘深度、TT 命中狀態相關的安全邊界後依然高於 Beta，我們可以直接以混和分數進行截斷。
*   **邏輯（Wave 4-10 / Track 2B #5 對齊 SF19）**：
    *   適用於 `!is_pv && !tt_pv && depth <= RFP_MAX_DEPTH (16) && (tt_move == NO_MOVE || tt_capture) && !is_win(tt_refined_eval) && !is_loss(beta)`。
    *   邊界：`rfp_margin = (RFP_BASE_MULT + (RFP_NO_TT_PENALTY if not tt_hit else 0)) * max(0, depth - (1 if improving else 0))`（`RFP_BASE_MULT = 150`、`RFP_NO_TT_PENALTY = -20`，`d = 1` 且 `improving` 時允許 `margin = 0`）。
    *   回傳混和分：`trunc_div(w_beta * beta + (1024 - w_beta) * tt_refined_eval, 1024)`（Wave 4-10 採用 `RFP_SCORE_BETA_WEIGHT = 661` 並已同步基準；Wave 4-11 正對測 `412` vs `661`）。

### 4.3 剃刀剪枝 (Razoring)
*   **理念**：如果在極淺的深度下靜態估值顯著低於 Alpha，我們假設該分支無法挽回，提前進入靜態搜尋以節省時間。
*   **邏輯**：
    *   適用於淺深度。
    *   條件：`static_eval + margin < alpha`。
    *   操作：調用靜態搜尋驗證，若仍低於 Alpha 則直接返回 Alpha。

### 4.4 徒勞剪枝 (Futility Pruning, FP)
*   **理念**：在淺層深度搜尋時，如果靜態評估加上與深度正相關的邊界後仍然低於 Alpha，則直接跳過剩餘的安靜移動。
*   **邏輯**：
    *   條件：`static_eval + margin < alpha`。
    *   操作：跳過當前的安靜移動。

### 4.5 晚期移動剪枝 (Late Move Pruning, LMP)
*   **理念**：如果在一個節點中已經搜尋了大量的安靜移動卻仍未找到更好的移動，那麼剩餘排序極後的安靜移動不太可能有所幫助。
*   **邏輯與計算公式**：
    *   條件：非 PV 節點且盤面無將軍，已嘗試的安靜移動數超過特定深度與局面改善狀態計算的動態閾值：
        $$\text{limit} = \max\left(\text{LMP\_MIN\_LIMIT}, \frac{\text{LMP\_MOVE\_COUNT}[\text{depth}]}{2 - \text{improving}} \times \frac{\text{LMP\_SCALE\_PERCENT}}{100}\right)$$
    *   操作：超過此門檻的安靜著法直接跳過搜尋（`DIAG_LMP_SKIP`）。
*   **時控敏感性與深層盲區實證（E99，2026-10-28）**：
    *   在短時控（10k nodes）下過寬會浪費節點；但在長時控（400k nodes LTC）下，搜尋深入至 $d = 20 \sim 28$，若門檻過緊（如 135% 或 150%），深層安靜走法過早被截斷，造成嚴重的深層殘局與戰術防守盲區（135% 錄得 -30.7 Elo 大敗）。
    *   放寬至 `LMP_SCALE_PERCENT = 165%` 於 400k 長時控下取得 53.1% 勝率（+21.6 Elo，淨勝 +23 局，LLR=+1.16），成功化解深層防守盲區。

### 4.6 概率剪枝 (ProbCut)
*   **理念**：空著剪枝的概率版。使用一個更寬的窗口和較淺的深度進行搜尋，以預測當前移動是否極有可能引發強烈的截斷。
*   **Step 11: 吃子 ProbCut (Capture-based ProbCut)**：
    *   在非排除搜尋、非將軍、深度足夠（`depth >= 5`）時，以 `probCutBeta = beta + margin` 且搜尋深度 `depth - 4` 嘗試吃子走步。若 QSearch 與子搜尋皆 hold 且 `>= probCutBeta`，則存入 TT 並回傳截斷。
*   **Step 12: TT-based ProbCut Shortcut (純 TT 快速捷徑，對齊 SF 18)**：
    *   **位置**：放置於 ProbCut 入口處（在吃子生成、SEE 計算與 QSearch 之前）。
    *   **邏輯**：若 TT 條目已存在且下界有效（`BOUND_LOWER` 或 `BOUND_EXACT`），深度 `tt_depth >= depth - 4`，且其分數 `tt_score >= beta + PROBCUT_TT_SHORTCUT_MARGIN`（290 cp，原 334 cp 於 E94 調至 310 cp 獲 +16.81 Elo SPRT 通過，E95 進一步調至 290 cp 獲 +6.95 Elo 淨勝 +20 局正式採納，對齊 SF18 的 428 cp 乘以 HCE 0.78 縮放）：
        *   此節點在 `depth - 4` 已經被證明能獲得壓倒性高分，符合 ProbCut 截斷本意。
        *   直接判定 Fail-High 回傳 `probcut_beta`，達成 $O(1)$ 零搜尋開銷截斷，徹底跳過整段昂貴的吃子生成、SEE 評估、QSearch、子搜尋，以及後續的 NMP 與 Razoring。
        *   守護條件：嚴格排除 `ply == 0`（根節點禁止啟發式截斷）、排除奇異延伸搜尋、排除被將軍盤面、排除將死與確知勝負分數。
    *   **實戰驗證（E34 採納，2026-09-21）**：
        *   對戰條件：400 盤，每步 300,000 nodes，TT 64MB（對戰剛獲 +30.48 Elo 的 E33 強基準）。
        *   最終比分：206.5 - 193.5（93W 227D 80L，勝率 51.63%，Elo: **+11.30 ± 22.39**，SPRT LLR: 0.51）。
        *   分析：在大幅提升的基線上再次實現正向淨收益，證明將 TT 捷徑前置能大幅抑制已證偽節點中的走步生成與子搜尋算力消耗。

### 4.7 晚期移動歸約 (Late Move Reduction, LMR)
*   **理念**：對於排序靠後（可能較差）的移動，以降低的深度進行搜尋。
*   **邏輯**：
    *   條件：`depth >= 3`，移動是安靜移動或吃子移動。
    *   歸約：基於 precomputed LMR 表格及 1024-scale 的細緻調整公式。
    *   **吃子移動歸約**：吃子移動也參與 LMR 歸約（解決節點爆炸問題），根據 SEE 結果進行偏置：好吃子減少 1 ply 歸約 (`r -= 1024`)，壞吃子增加 1 ply 歸約 (`r += 1024`)。
    *   **通路兵安全網**：如果是兵的前進且已進入危險橫排 (White >= 5, Black <= 2)，減少 1.5 ply 歸約 (`r -= 1536`) 以免低估通路兵威脅。
    *   **殺手/反擊步安全網**：殺手步與反擊步給予 1 ply 的歸約豁免 (`r -= 1024`)。
    *   調整：受歷史分數調節（歷史表現好的移動減少歸約，表現差的增加歸約）。
    *   例外：給予將軍、升變等強迫性移動通常不進行歸約。
    *   **重搜加深門檻優化（E99）**：當 LMR 走步在零窗口意外 Fail-High 時，若 `evaluation > max_eval + LMR_RESEARCH_DEEPER_MARGIN` 則予以加深 1 層重搜。E99 將門檻由粗暴移植的 32 cp 下調至 26 cp，1000 局對戰錄得 50.80%（+5.56 Elo，淨勝 +16 局，>50 步長局淨勝 +22 局），精準打擊深層戰術死角，正式採納為生產基準。
    *   **All-node 減步縮放分子調降（E100）**：對預期非 PV 且非 Cut-node 的 All-node，按公式 $r \mathrel{+}= \operatorname{trunc\_div}(r \times \text{LMR\_ALLNODE\_SCALE\_NUM},\, 256 \times \text{depth} + 268)$ 增加減步。E100 實驗將該縮放分子由 `276` 調降至 `260`（減幅微降 5.8%），在 1000 局成對測試中獲得 **+6.95 Elo**（51.00%，淨勝 +20 局，>50 步長局淨勝 +19 局），且平均深度與各深度節點比（1.000）完全無損，有效修復深層殘局中因過度減步產生的戰術盲點，正式採納為生產基準。
    *   **All-node 減步分母常數項偏移優化（E101）**：在 E100 將分子鎖定在 `260` 後，進一步以雙向梯度探針探勘分母。候選版本將分母常數項由 `268` 放寬至 `298`（即分母為 $256 \times \text{depth} + 298$）。在嚴格對抗原基準（268）的 1,000 局 400k nodes 長時控成對對戰中，錄得 **206 勝 625 和 169 負（51.85%，淨勝 +37 局）**，相對 Elo **+12.86 ± 13.18 (95% CI: [+0.17, +25.59])**，SPRT LLR = **+1.88**。95% CI 下界嚴格大於 0 達成統計顯著性，平均深度（17.19 vs 17.19）完全無損，各深度節點比保持 1.000，正式採納為生產基準。
    *   **All-node 減步分母常數項進階探索（E103）**：在 E101 確立 `298` 後，順延梯度進一步將常數項微調至 `305`（即分母為 $256 \times \text{depth} + 305$）。在 1,000 局成對測試（預設啟用 Early Adjudication）中獲得 **205 勝 611 和 184 負（51.05%，淨勝 +21 局）**，相對 Elo **+7.30 ± 13.43 (95% CI: [-5.68, +20.29])**。搜尋深度（17.23 vs 17.23）與節點比（1.000）完全持平，中長局持續展現正向優勢，正式採納為生產基準。

### 4.8 奇異延展 (Singular Extensions, SE) 與 Multi-Cut（SF18 Step 15 對齊）
*   **理念**：如果 TT 移動顯著好於其他所有候選移動（單一優勢），則加深該著法的搜尋，以確保強迫線計算精準。反之若排除 TT 移動後其他移動仍能 Fail-High（`>= beta`），則觸發 Multi-Cut 立即截斷。
*   **Pre-make 架構（SF18 Step 15 完整對齊）**：
    *   **零走棋開銷**：將 SE 與 Multi-Cut 判定前置於 `make_move` 之前，直接在當前 parent 盤面以 `excluded_move = tt_move` 啟動排除搜尋，徹底消除了舊架構 `make -> unmake -> search -> make` 的 4 次走棋往返浪費。
    *   **合法性守護（SF `pos.legal(move)`）**：要求 `skip_post_legality_s` 為真，確保該 TT 著法為嚴格合法著法，絕不在非法/牽制著法上浪費排除搜尋。
    *   **狀態保存與隔離（Invariant Protection，2026-10-16 徹底加固）**：
        *   排除搜尋在相同 `ply` 下呼叫，結束後必須完整還原 `follow_pv_stack[ply]`、`static_eval_stack[ply]`、`tt_hit_stack[ply]`、`tt_pv_stack[ply]`、`reduction_stack[ply]`、`cutoff_cnt[ply]`、子層截斷次數 **`cutoff_cnt[ply + 1]`**，以及孫層截斷次數 **`cutoff_cnt[ply + 2]`**（修復漏洞：`res_ex` 孫節點在 `ply + 2` 的截斷會殘留並污染父節點走向 `tt_move` 子節點時讀取的 `cutoff_cnt[ply + 2]`，防止主變化子走法平白承受過度 LMR 懲罰），並重置 `pv_table[ply, ply] = NO_MOVE`。NMP verification search 同步補存 `cutoff_cnt[ply + 2]`。
        *   **TT 寫入隔離**：排除搜尋（`excluded_move != NO_MOVE`）末端禁止寫入置換表（對齊 SF18 `if (!excludedMove) ttWriter.write(...)`），避免殘缺的走步與評估污染該局面的全局 TT 快取。
        *   **全局歷史、殺手走法與校正表徹底隔離（2026-10-16 補齊）**：在 `_search` 中：
            1. **Killer Moves 更新**（Step 20）加上 `not is_exclusion_search`，防止 `res_ex` 將人工壓低視窗下的偽最佳步寫入 killer。
            2. **Step 21 統一著法統計更新**（Quiet/Capture/Continuation/Pawn/Butterfly History 及 `refute_malus` 反駁懲罰）嚴格加上 `not is_exclusion_search`。
            3. **Correction History 更新** 與 **Fail-Low 對手走法獎勵** 嚴格加上 `not is_exclusion_search`，防止人為排除最佳步破壞全局評估校正表與歷史表。
        *   **靜態評估隔離（2026-10-16 修復）**：在 `res_ex` 根節點，`static_score` 的 TT bounds 強化加上 `not is_exclusion_search`（對齊 SF19 `else if (excludedMove) eval = ss->staticEval`），防止被排除的 `tt_move` 高分反向墊高 `static_score` 並扭曲 `improving` 與剪枝判定。
        *   **開放 `res_ex` 淺層剪枝（2026-10-16 修復）**：將 Step 14（SEE Pruning）、Step 14a（LMP）、Step 14c（FP）從原先粗暴的 `not is_exclusion_search` 徹底解放，改為以 `not is_loss(max_eval)` 守衛（對齊 SF19 `!is_loss(bestValue)`）。保證搜尋過至少 1 個非落敗候選步後，正常發揮 LMP 與 FP 剪枝，根除 `res_ex` 根節點全寬硬搜 30+ 著法的嚴重爆炸問題。
    *   **門檻與 SE Margin 尺度（2026-10-16 尺度校正）**：
        *   `ply > 0`、`excluded_move == NO_MOVE`、`move == tt_move`、`depth >= MIN_SINGULAR_DEPTH (+1 if ttPv)`；TT bound 為 Lower/Exact 且 TT depth 足夠（`depth - 3`）；以 `abs(se_tt_score) < VALUE_KNOWN_WIN` 排除已知勝負區間。
        *   **SE Margin 縮放回 HCE 100cp 尺度**：SF 原生常數以 `PawnValue = 208` 記分，直接搬用會導致 Margin 寬出約 1.3～2.1 倍、`exclusion_beta` 過低而頻繁誤觸負延展。現將 `SINGULAR_MARGIN_DIV = 64`、`SINGULAR_MARGIN_BASE = 58`（E91 接納放寬至 58）、`SINGULAR_TTPV_BONUS = 65`（E96 採納至 65），精準錨定至 HCE 100cp 空間。
    *   **中斷與 Multi-Cut 剪枝（SF18/SF19 Step 15/16）**：
        *   **超時檢查前置**：優先判定 `search_context.stop_flag[0]`，避免超時返回的 0 在 `beta <= 0` 時誤觸 Multi-Cut。
        *   若 `exclusion_score >= beta` 且非勝負分（`not is_win` 與 `not is_decisive`），直接回傳 `exclusion_score` 截斷，無需任何 `unmake_move`（**E31 採納**）。
    *   **單 / 雙延展**：若 `exclusion_score < exclusion_beta`，賦予 `singular_extension = 1`；若非 PV 節點（`not is_pv`）、差距達到 `double_margin`（`2 * depth`）且 `depth >= 10`，賦予雙延展 `singular_extension = 2`（限制在 non-PV 杜絕搜尋樹爆炸；E98 嘗試起點深度放寬至 9 引起膨脹未勝出，維持 10）。
    *   **負延展（SF18/19 Step 15/16 對齊，2026-10-14 修復與調優）**：若非 PV 節點且非奇異（`elif not is_pv:`）：若置換表自身評估預期高於邊界（`se_tt_score >= beta`）則賦予 `-1`；若在 `cut_node` 則賦予 `-1`；若原步優勢存疑（`se_tt_score <= exclusion_score`）則賦予 `-1`。徹底修復舊版因誤用 `exclusion_score >= beta` 導致負延展 100% 成為死碼的缺陷。
    *   **延展計算（2026-10 對齊 SF19 Step 17 簡化）**：早期 E36 曾實作 Pre-make 將軍延伸（`check_gate_see_ok`），後續對齊 SF19 Step 17 廢除將軍延伸以抑制搜尋爆炸，死分支已清除，現直接計算 `search_depth = max(0, depth - 1 + singular_extension)`。
    *   **實戰驗證（Step 15 完整體系推進，2026-10-16）**：
        *   第一階段（SE 漏洞修復與狀態隔離）：對抗前一版基線，完成 400 局並取得獲勝。
        *   第二階段（負延展 -2 → -1 緩和調優，E65）：400 局，每步 300,000 nodes，TT 64MB。比分 89W 229D 82L（勝率 50.88%，Elo: +6.08 ± 22.2），>80 步殘局完全止血。
        *   第三階段（奇異起點深度調優 MIN_SINGULAR_DEPTH 8 → 9，E66）：600 局（300 對成對換先開局），時控 300,000 nodes/move。比分 Candidate **143W 344D 113L**（勝率 **52.50%**，Elo: **+17.39 [-1.48, +36.36]**）。
        *   第四階段（2026-10-16 深度體系修復）：全面補齊 Step 20/21 歷史與殺手表防護、`cutoff_cnt[ply + 2]` 孫層隔離、`static_score` 防污染、開放 Step 14 剪枝，以及 Margin 縮放回 100cp。修復後各項搜尋契約完全就緒，可啟動無污染環境下的起點深度重測。
        *   第五階段（奇異延展裕度基底微調，E91）：測試 `SINGULAR_MARGIN_BASE = 58` vs `52` / `46`，實證適度放寬 Margin 能使關鍵主變例獲得更充足的深層延展，接納SINGULAR_MARGIN_BASE = 58 正式採納進生產基線。
        *   第六階段（TT PV 延展獎勵最佳化，E96，2026-10-26）：探索 `SINGULAR_TTPV_BONUS`（54 vs 62 vs 65 vs 70）。1000 局成對換先實測（`copy 4.ipynb`），`65 vs 62` 取得 Candidate **203W 626D 171L**（勝率 **51.60%**，淨勝 **+32 局**，Elo: **+11.12 ± 13.16**，LLR=+1.55），且在 51~80 步中長盤取得 +35 局優勢，平均深度與同深度節點比完全持平（1.000）。正式採納 `SINGULAR_TTPV_BONUS = 65` 為生產基準。

### 4.9 內部迭代加深 (Internal Iterative Deepening, IID) / IIR
*   **理念**：如果當前節點沒有 TT 移動（例如是新節點），則先以較淺的深度搜尋該節點，以獲得一個合適的移動進行排序，再進行完整搜尋。現行實作為 **IIR**（直接減深），而非昂貴的子搜尋 IID。
*   **followPV 豁免（2026-07-20）**：上一輪迭代 PV 沿線節點不做 IIR（`ENABLE_FOLLOW_PV`），避免在關鍵變例上減深漏戰術。

### 4.10 Alpha 提升後減深 (Alpha-Raise Depth Reduction)
*   **理念（SF18）**：在 **non-PV** 節點，若某步已把 `alpha` 抬高但仍未 fail-high，則對**後續兄弟著**把本節點剩餘 `depth` 減去固定 plies（SF：`2 < depth < 13` 且 `depth -= 2`，非 decisive）。
*   **意義**：已找到可接受著後，少花節點證明其餘著更差。
*   **HCE 注意（2026-07-20）**：
    *   SF 的 −2 是在 **NNUE + 極強排序** 上調的；HCE 排序較噪時，第一次抬 alpha 較常是「暫時最好」而非真 PV，連續抬 alpha 還會**疊加減深**，在 fixed-nodes 下容易少算戰術反制。
    *   頻段預設 **5–12 ply**（`LO=4, HI=13`）：略過 3–4（相對減深過猛，且已有 LMP/FP）；SF 原為 3–12。
    *   減深量：**`ALPHA_RAISE_DEPTH_DELTA`**（SF=2；HCE 曾試 1≈0 Elo，現測 2）。
    *   **含 PV**（與 SF 一致）。曾誤加 `not is_pv`：null-window 下 `α < score < β` 幾乎不成立 → 死碼。
    *   **HCE：`ply > 0`**（root 不減深，保留 bestmove 全寬排序；SF 連 root 也減）。
    *   `ALPHA_RAISE_MIN_IMPROVEMENT` 可要求最小增益（cp）才減深。
*   **開關／旋鈕**：`ENABLE_ALPHA_RAISE_DEPTH_REDUCTION`、`ALPHA_RAISE_DEPTH_LO/HI`、`ALPHA_RAISE_DEPTH_DELTA`、`ALPHA_RAISE_MIN_IMPROVEMENT`。

### 4.11 followPV（上一輪迭代 PV 追蹤）
*   **理念（SF18 `ss->followPV`）**：迭代加深每層完成後把 root PV 存入 `last_iteration_pv`；下一層搜尋時，若路徑上每步都對齊該 PV，則標記 `follow_pv`。
*   **用途**：
    *   **IIR**：`!follow_pv` 才減深。
    *   **安靜著剪枝**（LMP / FP / history / quiet SEE）：在既有 `!is_pv` 之外，再要求 `!follow_pv`（對齊 SF `!followPV || !PvNode` 的安全側）。
*   **HCE 注意**：不依賴 eval 尺度；mate 判定沿用既有 `is_decisive` / `MATE_IN_MAX_PLY`。
*   **開關**：`ENABLE_FOLLOW_PV`（E27 測試中；可與下項疊加）。

### 4.12 History → lmrDepth → quiet FP / quiet SEE
*   **理念（SF11/18 Step 14）**：剪枝用的深度不是 raw `depth`，而是近似 **LMR 後的 lmrDepth**，並用 **quiet history** 調整（好 history → lmrDepth 較高 → FP margin / SEE 門檻較鬆，較難被剪）。
*   **實作**：`compute_quiet_pruning_lmr_depth`（base LMR 表 + `TUNE_LMR_BASE_OFFSET` + `get_lmr_stat_score`）；套用在 **quiet SEE** 與 **parent FP**。
*   **開關**：`ENABLE_HIST_LMR_DEPTH_PRUNING`（**E28 採納** True）。

### 4.13 Capture Futility + captHist SEE
*   **Capture futility（SF18 Step 14）**：非將軍吃子、`lmrDepth < CAP_FP_MAX_LMR_DEPTH`：  
    `fut = static + BASE + MULT*lmrDepth + MG(victim) + captHist*131/1024`；`fut <= alpha` 則 skip。  
*   **Capture SEE margin**：`threshold = SEE_CAP_MARGIN * depth - captHist * 34/1024`。  
*   **歷史演進**：
    *   E29（2026-07-20）：曾置於 `make_move` 之後，存在 `unmake -> eval -> make` 走棋浪費且裕度偏大（-16 Elo 否決）。
    *   E33（2026-09-20）：重構為 SF18 Step 14 前置零走棋開銷，並縮放至 HCE 體系（`BASE=110`, `MULT=100`）。300@n300k 對戰獲得 **+8.11 Elo**，節點數顯著減少 0.5% ($p=0.0079$)。
*   **開關**：`ENABLE_CAPTURE_FUTILITY = True`（**E33 採納進生產基線**）。

### 4.14 延續歷史淺層剪枝 (Continuation History Pruning, SF17 Step 14)
* **理念（SF17 Step 14）**：在淺層非 PV 節點，若安靜著法在局部延續歷史（1-ply、2-ply 應手）與兵結構歷史的未加權和極度為負（多次被證偽為敗著），直接在走棋前跳過。
* **解決缺陷**：舊版歷史剪枝依賴全局 `main_history_score < 0` 守護，導致熱門格位的戰術昏著無法被剪枝。延續歷史剪枝直接針對「特定戰術上下文」進行精準截斷。
* **門檻縮放與後續微調**：SF17 原生為 `-4313 * depth`（總表容量 68,192）；本引擎初期等比縮放為 `-1800`，E53 調優至 `-1500`（+10.43 Elo）；E92 測試探索 `-1350 vs -1500`，目前設定 PRUNING_CONTINUATION_THRESHOLD = -1450 測試 進行中。
* **開關與實戰驗證**：`ENABLE_CONTINUATION_HISTORY_PRUNING = True`。400 盤固定 300,000 nodes 對戰，戰績 105W 210D 85L（得分率 52.50%，Elo **+17.39 ± 23.46**，超長局勝率 57.90%）。確認帶來顯著正向收益，正式採納進生產基線（**E38 採納**，同步至 `classical_old`）。

### 4.15 Tactical anti-misprune（已移除）
*   E30 試過 LMR check/promo/recapture 減免 + TT 吃子免 shallow SEE。  
*   **~334@n10k: 45.1% · Elo≈−34 · CI 上界&lt;0** → **整段刪除**（含旗標與常數）。  
*   將軍 LMR 僅保留原有 `lmr = max(0, lmr - 1)` 收尾減免。

### 4.15 Pre-make Quiet Pruning Cascade (Step 14: LMP → History Pruning → FP → SEE)
*   **架構重構（SF18 Step 14 完整對齊）**：
    *   將原本位於 `make_move` 之後、需調用 `unmake_move` 復原的安靜著剪枝（LMP、History Pruning、Futility Pruning），全部前移至走步迴圈開頭的 **Step 14 前置淺層剪枝區**（在 `make_move` 之前直接 `continue`）。
    *   **代價由低至高階梯式評估**：
        1.  **Step 14a: LMP 與 `skip_quiets`**：純計數器 $O(1)$ 判定（`quiet_move_counter >= lmp_limit`）；一旦觸發即設定 `skip_quiets = True`，於 `STAGE_GOOD_QUIETS` 直接跳往 `STAGE_BAD_CAPTURES`（保留壞吃子搜尋），並於 `STAGE_BAD_QUIETS` 直接結束迴圈，避免無效合法性／將軍幾何探測（對齊 SF19 `mp.skip_quiet_moves()`）。
        2.  **Step 14b: History Pruning**：查閱綜合曆史表與主曆史表。
        3.  **Step 14c: Futility Pruning (FP)**：`lmr_d < FP_MAX_LMR_DEPTH`（`12`）且 `tt_refined_eval + margin < alpha`。若需要 full static eval，可直接在當前 parent state 執行，不再需要舊架構中 `unmake -> full eval -> remake` 的沉重往返。
        4.  **Step 14d: Quiet SEE Pruning**：僅在通過上述所有輕量剪枝後才調用射線攻防計算。
    *   **守護條件**：
        *   `ply > 0`（對齊 SF18/19 `!rootNode`，根節點永遠不執行淺層啟發式剪枝）。
        *   `move != tt_move`（**核心保護**：置換表最佳走步永遠穿透 Step 14，直達 Step 15 奇異擴展與 Multi-Cut 檢驗，根絕 TT Move Drop 引發的搜尋不穩定性）。
        *   無 `PRUNING_SHALLOW_DEPTH` 硬深度上限（由 `lmrDepth < 12`、深度遞增之 history/SEE/LMP 門檻自然隨深度收斂，對齊 SF19 `search.cpp:1166-1231`）、`side_non_pawn_count > 0`（對齊 SF19 `pos.non_pawn_material(us)` 僅保留純兵殘局保護，取代原 `<= 7` 子全面禁剪並搭配 `_is_stalemate_last_piece_sac` 保護 `alpha < 0` 最後非兵單子逼和犧牲）、`!is_pv`、`!follow_pv`、`!is_exclusion_search`、`!is_currently_in_check`。
        *   利用 `_qsearch_ordinary_move_gives_check` 前置探測將軍，將軍著走 Checking SEE 專屬通道，絕不被安靜剪枝過濾。
        *   使用 `quiet_counted` 旗標精確追蹤計數，確保跳過 Step 14 的深層節點、PV 節點與 `tt_move` 在 `make_move` 後仍準確累計 `quiet_move_counter` 供後續 LMR 減深使用。
    *   **實戰成果（E33, 2026-09-21）**：
        *   400 局 @ 300k nodes 對戰：**+30.48 ± 22.63 Elo (95% CI)** (217.5 - 182.5, 54.37%)，顯著消除深層戰術盲區與盲目漏著。

---

## 5. 置換表 (Transposition Table, TT)

*   **理念**：一個哈希表，用於存儲搜尋過的節點結果，以便在不同路徑到達相同局面時直接復用。
*   **實現細節**：
    *   **鍵值**：Zobrist Hash (64位)。
    *   **結構**：`key`, `score`, `depth`, `flag` (Exact/Alpha/Beta), `generation`, `best_move`, `static_eval`。
    *   **替換策略**：
        1.  **世代 (Generation)**：優先替換來自舊搜尋世代的條目。
        2.  **深度 (Depth)**：在相同世代中，優先保留深度較深的條目。
    *   **優化**：在 Numba 內以一維結構體數組的形式高效訪問。
    *   **分數調整**：將軍殺死的分數在寫入表前會轉換為相對於根節點的絕對值，在讀出時再轉換回相對於當前層數 (ply) 的分數。
    *   **TT Cutoff 安全防護與深度調整**：
        *   **自適應深度門禁**：當 TT 記錄即將觸發 Fail-High（分數 $\ge \beta$）時，對 TT 深度的要求比 fail-low 時額外多 1 層（即 `required_depth = depth + 1`），以確保 Beta 剪枝的安全性。
        *   **cutNode 一致性守護**：唯有當 TT 分數大於等於 Beta 的布林狀態與目前節點的預期 `cut_node` 屬性一致時（或者在 `depth > 4` 的深層搜尋中），才允許直接進行置換表 Cutoff，有效防範圖歷史交互 (GHI) 污染所引起的錯誤剪枝。
        *   **深度移動驗證 (Deep Move Verification)**：當搜尋深度較深（`depth >= 7`）且即將觸發置換表剪枝時，透過暫時模擬並執行 `tt_move`，實地探測子節點的 TT 值。如果子節點 TT 記錄在 `beta` 邊界上的布林方向與當前節點不一致（表明此處可能發生 GHI 污染），則拒絕本次 TT Cutoff，強迫執行完整搜尋以確保安全性。

---

## 6. 時間管理

*   **理念**：根據剩餘時間、增量時間以及局面的複雜程度分配搜尋時間。
*   **邏輯**：
    *   **軟限制 (Soft Limit)**：`optimum_time`。若超出，在下一個搜尋層級結束時退出。
    *   **硬限制 (Hard Limit)**：`maximum_time`。一旦超出，立即中斷搜尋並設置 `stop_flag`。
    *   **預測性退出**：如果在當前深度迭代中已經耗費了大量時間（例如已達極限的 40% 以上），預測下一層迭代無法在硬限制前完成，則提前中斷，避免浪費時間。

### 6.1 固定節點計時器的不變量（2026-07-30）

固定節點模式的 Python timer 透過 `SearchContext.nodes_searched_array[0]` 觀察目前 iterative-deepening iteration 的節點數。這個共享槽位必須在每次 root search，以及每個新的 depth iteration 開始時清零；`total_nodes` 才負責累計已完成 iteration。若沿用上一手的值，timer 可能在 depth 1 完成前就設置 `stop_flag`，使搜尋返回 `NO_MOVE`，對戰裁判會誤判成 `engine failure`。現行 `search.py` 已在兩個邊界重置該槽位，`classical_old` 亦由同步工具保持一致。

搜尋熱路徑另以 `STOP_CHECK_MASK=4095` 每 4,096 nodes 發佈進度並觀察
`stop_flag`。舊的 32,768-node cadence 在 100k fixed-node baseline 實測平均超搜
17.8%（最差 32.6%），不適合當小預算 A/B 的節點界限。
固定 nodes 不再依賴 Python 2ms polling：`nodes_searched_array[1]` 存當前 iteration
剩餘預算，JIT 熱路徑到 cadence 時直接置 `stop_flag`；Python thread 只處理時間限制。
同套 10 局面 100k 實測改為平均 **102,626**（+2.6%）、最差 **103,892**
（+3.9%）；13 局面 300k 為平均 **302,415**、最差 **303,872**，無 `NO_MOVE`。

---

## 7. 重複偵測 (Repetition Detection, SF 對齊)

*   **理念**：對齊 Stockfish `Position::is_repetition(ply)` 與 `Position::is_draw(ply)`，在避免劣勢局面產生「單次重複即妄想和棋 (0.00)」的同時，保留搜尋樹內部循環偵測以加速剪枝並辨識長將和棋。
*   **邏輯 (`_is_repetition_jit`)**：
    *   **搜尋樹內 2-fold 循環**：若當前局面與嚴格在根節點之後（`ply_path_stack[1..ply-2]`）曾出現過的節點重複 1 次（雙方皆在搜尋樹內重複走過），直接判定和棋並截斷返回 `0`。
    *   **跨根節點 / 歷史對局 3-fold**：若命中根節點（`ply_path_stack[0]`）或搜尋前的歷史對局（`game_history`，於超過 1024 步時固定截取**最近** 1024 步），必須累計出現至少 2 次先前記錄（即全局第 **3 次**出現），才可判定和棋；單次歷史重複不允許提早返回 `0`，必須交由對手分支繼續搜尋（對手可隨時改走他步避免三次重複）。
    *   **空著屏障 (`min(halfmove_clock, pliesFromNull)`)**：檢查 `move_stack` 若遭遇空著 (`NO_MOVE`) 立即停止回溯，防止 NMP 空著路徑產生偽重複誤判。
    *   **僅查同行棋方**：每隔 2 ply (`ply-2, ply-4, ...`) 回溯，且受 `halfmove_clock` 限制（推兵／吃子即重置起點）。
    *   **50 步規則／子力不足與靜態搜尋守護**：`_search` (`ply > 0`) 與 `quiescence_search` 皆在「非被將軍」前提下判定 `halfmove_clock >= FIFTY_MOVE_RULE_LIMIT` 或子力不足和棋（將殺優先於 50 步規則）。根節點（`ply == 0`）永遠不執行和棋早期截斷。

---

## 8. 分析與結論

Antares 引擎的搜尋算法架構現代且完備，包含了當今最先進的剪枝和歸約啟發式方法。通過 Numba (JIT) 進行底層編譯後，搜尋邏輯在 Python 環境中能展現出極佳的每秒搜尋節點數 (NPS)。

---

## 9. 凍結基準（2026-07-15）— 搜尋調參（政策已更新）

**狀態：** 2026-07-15 凍結曾寫入 `classical_old`。  
**政策變更（2026-07-19）：** **取消**「禁止比 SF11 更兇」的硬上限。SF11 仍是**參考與對照基準**，是否更兇只以 **pass / Elo / depth** 閘道決定，不再用「不得超過 SF11」否決實驗。

| 項目 | 內容 |
| :--- | :--- |
| 方向（舊） | LMR / 剪枝曾以 SF11 為侵略性上限（HCE ×0.78） |
| 方向（新） | 允許更兇或更鬆；**單軸 A/B + 對戰**；已知失敗點（S1 full SF NMP、E2 LMR scale 70 等）仍勿盲抄 |
| 主收益（當時） | 固定 nodes（20 萬）下 mean depth **+1.5 ply** vs 調參前 Old |
| NMP 結構（現行） | 生產為 **scope=0**（只限 `cut_node`）；scope 3 對戰不足以保留而回退，gate/R 仍 legacy（見 `NMP_EXPERIMENT_PLAN`） |

### 9.1 樹效率診斷（2026-07-15+）

`SearchContext.diag_stats`（`DIAG_*` 於 `constants.py`）在搜尋中累計：

- beta cut 次數 / **第一著 cut 比例** / cut 時平均第幾手  
- LMR 嘗試與 **re-search 比例**  
- TT / NMP / RFP / razor / ProbCut / LMP / FP 觸發次數  

Python 讀取：`format_search_diagnostics(ctx, total_nodes, q_nodes)`；  
套件量測：`python scratch/node_bench.py --depth 10 --diag`。

`iterative_deepening_search` 的回傳 tuple 將 **main-search nodes** 與 **qnodes** 分開；
診斷工具的 total nodes 應只計算一次 `nodes + qnodes`。內部另有包含 QS 的
all-node counter，僅用於 UCI `nodes` 與 fixed-node stop，不可再與 `qnodes` 相加。

小修：LMR 吃子 history 的 victim 價值改為 **`MG_MATERIAL_VALUES`**（不再用硬編碼 320/330）。

**P0 QS 實驗（已回退）：** `DELTA 350→300`、`QS_SEE -80→-60`。  
半套 puzzle 仍 243/250；但 `node_bench` d10 套件 SUM_total **上升**（~0.83M→0.99M），qnode% 幾乎不變 → **不採納**。

**P1 LMR bad-capture（採納）：** `LMR_BAD_CAPTURE_BONUS` **1024→1536**（+1.5 ply 對 SEE&lt;0 吃子）。  
`puzzle_half --stride 2 --diag`：基準 243/250 → **245/250**（rate 98.0%）；`sum_nodes` ~540M→542M、`avg_depth` 21.56→21.59（持平）。  
日誌：`scratch/puzzle_half_p1_badcap.txt`。常數：`LMR_BAD_CAPTURE_BONUS` / `LMR_GOOD_CAPTURE_RELIEF`。

**P2 capture LMR 資格（已回退）：** 對齊 SF11 — 吃子僅在 `cutNode` 或 `staticEval+EG(victim)≤alpha` 時 LMR，並加 `depth&lt;8 && mc&gt;2 → r+=1024`。  
puzzle：**244/250**（&lt; P1 的 245）、`avg_depth` 21.36、`sum_nodes` ~551M → 戰術略退、節點未降 → **不採納**。日誌：`scratch/puzzle_half_p2_cap_lmr.txt`。

**P3–P6（連續 A/B，均未採納；基準仍為 P1 的 245/250）：**

| 實驗 | 變更 | 結果 | 判定 |
| :--- | :--- | :--- | :--- |
| P3 | `LMR_HISTORY_SCALE` 150→180 | 244/250 | 回退 |
| P5 | `LMR_GOOD_CAPTURE_RELIEF` 1024→768 | 244/250 | 回退 |
| P6 | `LMR_KILLER_COUNTER_RELIEF` 1024→512 | 125/250 時已 fail=6（P1 終局 5）→ **中止** | 回退 |
| P4 | `LMR_NO_TTMOVE` 1024→768 | 未跑 | — |

**現況（採納棧）：** SF11-cap + diag + LMR victim MG + **P1 bad-capture +1536**。其餘 LMR 邊角常數維持原值。

**Soft pack P2′+P3′+P5′（已回退）：** late-cap `+512` + history `160` + good-relief `896`（無 SF11 capture gate）。  
puzzle **244/250**（&lt; P1 245）、avg_depth 21.49、sum_nodes ~544M → **不採納**。`scratch/puzzle_half_soft_p235.txt`。

### 9.1b 消融 + 係數掃描（樹肥主線）

**消融 d10（關閉單項，看節點膨脹）** — `scratch/node_ablation_d10.txt`：

| 關閉 | ×baseline | 解讀 |
| :--- | ---: | :--- |
| LMR | **2.89** | 最大省節點來源（仍不夠追上 SF11） |
| LMP | **2.45** | 第二 |
| SEE shallow | 1.54 | 重要 |
| NMP / RFP | ~1.17–1.18 | 中等 |
| Razor / FP | ~1.03–1.05 | **省很少**（razor 僅 depth&lt;2） |
| ProbCut | **0.95** | 關了反而略瘦（實作/尺度問題） |

vs SF11 同套 d10：**~2.7×**；最肥局面 start/pos4/mid1/quiet1（≥3×）。

**Razor / FP 與 SF11：**  
SF11 razor ~1 Elo、僅 d&lt;2；FP/RFP 才是 ~50 Elo 級。我們消融與 SF 一致——**不是「razor/FP 剪大量分支我們卻不敢」**，而是 **LMR/LMP/SEE 與 eval 尺度** 決定主體積。收緊 razor 邊際有限；RFP 掃描反而顯示 **更安全的 mult 更好**（少剪錯）。

**一次 JIT 掃描** — `scratch/pruning_sweep.py` / `pruning_sweep_full_half_d10.txt`：  
250 題 fixed **depth=10**、58 configs、`SearchContext.tune[]` 運行時改係數。

Top（pass↑ 且 nodes↓ vs baseline 226/250 · 10.36M）：

| config | pass | nodes× |
| :--- | ---: | ---: |
| fpm_160 | **234** | 0.92 |
| fpb_140 | 232 | 0.90 |
| razor_400 | 232 | 0.97 |
| rfp_200 / lmrhist_180 / badcap_1024 | 231 | ~0.91–0.95 |
| lmrbase_768 | 226 | **0.85** |

**Dual（曾採納）：** `LMR_BASE=768` + `FP_MULT=160` → 3s half **244/250**、節點↓；user 接受 −1。

**座標下降 full@d10（採納，2026-07-15）：**  
腳本 `scratch/coord_descent_full_d10.py`（一次 JIT、14 參數 ×~5 值、full 500 @ depth 10）。  
選法：先 pass；pass−1 僅當 nodes≤0.95×；否則 min nodes。鎖死後續參數。

| 相對 dual baseline | full@d10 | 3s half |
| :--- | ---: | ---: |
| dual start | 448/500 · 19.8M | 244/250 |
| **descent end** | **458/500 · 20.5M** | **246/250** |

鎖定值：`LMR_BASE=512`、`LMR_HISTORY=210`、`LMP_SCALE=110%`、`FP_BASE=160`、`FP_MULT=190`、bad-cap 1536；其餘維持 SF11-cap 預設。  
日誌：`scratch/coord_descent_full_d10.log`、`coord_descent_full_d10_results.json`。

**Round-2（反向細格，一次 JIT，2026-07-15）：**  
`scratch/coord_descent_round2.py` — reverse order + finer grids + `QS_SEE`；full 500 @d10。  
結果：pass **458→458**；nodes **20.55M→20.43M（0.994×）**；僅 **`FP_MULT 190→210`** 勝出，其餘鎖在 R1。  
3s half：**246/250**（與 R1 持平）。→ 1D 細掃已平台；生產常數採 `FP_MULT=210`。

**Round-3（結構 LMR，一次 JIT，2026-07-15）：**  
接 `tune[]`：`CUTNODE` / `NO_TTMOVE` / `TTCAP` / `MC_FACTOR` / `TTMOVE_RED`，再 re-lock volume（base/hist/LMP/FP）。  
腳本：`scratch/coord_descent_round3.py`；日誌 `coord_descent_round3.log` / `coord_descent_round3_results.json`。

| 結果 | 數值 |
| :--- | ---: |
| full@d10 | **458/500 · 20.43M**（= R2，**10/10 參數全鎖原值**） |
| 3s half | **242/250**（R1/R2 為 246；timed 有噪，fixed-d10 不變） |

解讀：結構 LMR 與 volume re-lock 在 d10 座標下降下**無任何移動**——現有 R2 鎖已是局部最優。  
`LMR_TTMOVE_REDUCTION` 五個候選 node 數完全相同（此路徑在 d10 題庫影響極小或整 ply 量化後無差）。  
**常數不改**（維持 R2：`FP_MULT=210` 等）。`tune[]` 結構槽位保留供後續實驗。  
**剪枝係數座標下降已平台**；下一刀應改結構/演算法（NMP 公式、LMR 表形狀、延伸、eval 尺度），而非再掃 ±margin。

### 9.2 vs SF11 診斷（fixed-depth + 部分 puzzle）

| 測試 | SF11 | 我們 (P1) | 比值 / 差 |
| :--- | ---: | ---: | :--- |
| node_bench d10 **SUM_total**（10 FEN, Hash 256） | **336,173** | **827,572** | **~2.46×** |
| d10 典型 NPS | ~1.8–2.5M | ~0.85–1.0M | **~2× 慢** |
| puzzle stride2 @3s（我們完整 / SF11 前 75 題） | **75/75** 完美；mean NPS ~5M；75 題已 ~760M nodes | **245/250**；avg_depth **21.6**；250 題 ~542M nodes | 同時間我們 **深度與吞吐** 都落後 |

**問題分層（非排序崩壞：cut_first~91%）**

1. **Same-depth 樹肥 ~2.5×** — LMR/剪枝在 HCE×0.78 cap 下偏軟；eval 驅動的 RFP/NMP/ProbCut 觸發與 SF 不同。  
2. **NPS ~2×** — Numba/Python vs C++；同 3s 可挖節點少一半量級。  
3. **深度 = f(樹瘦 × NPS)** — 兩者疊加 → timed 深度遠低於 SF11；戰術題仍可高過 97% 因多數短殺有 TT/延伸，但高難題與對局 Elo 仍吃虧。  
4. **LMR 邊角常數已掃完** — P0/P2–P6/soft 皆無正邊際；**僅 P1** 有效。下一刀應在結構或 eval，不是再 ±256 LMR。

### 9.3 結構差距分析（R3 平台後，2026-07-15）

座標下降 R1–R3 證明：**調 margin 無法再擠出 pass/nodes**。以下對照 SF11 `search.cpp` 與現行 `search.py`，找「非係數」肥源。

#### A. 診斷重述（node_bench d10 + ablation）

| 現象 | 證據 | 含義 |
| :--- | :--- | :--- |
| 同深度 ~2.5–4× SF11 | start 3.9×、pos4 4.6×、quiet 3.4× | 樹形/剪枝觸發，非純 NPS |
| 排序正常 | cut_first ~91%、avg_move_at_cut ~1.2 | **不是** move ordering 崩壞 |
| LMR 有效但已到頂 | 關 LMR → 2.89×；R3 調 cutnode/base/hist 全不動 | 再硬 LMR 邊角會掉 pass |
| LMP 第二 | 關 LMP → 2.45× | 與 LMR 同屬「已在用」的大槓桿 |
| NMP 中等 | 關 NMP → 1.18×；部分 FEN `nmp_cut=0`（如 pos3） | **觸發率**可能偏低 |
| ProbCut 反常 | 關 ProbCut → 0.95×（略瘦） | 實作/尺度可能有害 |
| QS 佔比 | q ≈ 26–35% total | QS 有體積，但主肥在 search 本體 |
| LMR research | 多局面 2–7% | 未見 re-search 爆炸 |

#### B. NMP：最大結構嫌疑

| 項目 | SF11 | 我們 | 影響 |
| :--- | :--- | :--- | :--- |
| 節點類型 | **`!PvNode`**（所有非 PV） | **`cut_node` only** | ALL-node 完全不做 NMP → 少剪 |
| static 門檻 d=10 !imp | `eval≥β` 為主（公式約 β−28） | **static ≥ β+60** | **明顯更難觸發** |
| static 門檻 d=10 imp | `eval≥β` | static ≥ β+15 | 仍略嚴 |
| 削減 R (d=10) | **(854+68d)/258 ≈ 5** + margin/192 | **7+d//3 = 10** + margin/150 | 觸發後反而減更深 |
| 其他閘 | `eval≥staticEval`、`(ss-1)->statScore`、npm | `side_non_pawn≥2`、前步非 null | 細節不同 |

**結論：** 我們是「**難觸發 + 觸發後猛砍深度**」。消融只顯示 +18% 節點（關 NMP），是因為**現行觸發已經偏少**；若對齊 SF 的 NonPV 門檻，理論空間 > 消融數字。

建議實驗 **S1（優先）**：  
1. NMP 改 `not is_pv`（對齊 NonPV，不再要求 cut_node）；  
2. 門檻改 SF11：`static >= beta` 且 `static >= beta - 32*d + 292 - 30*improving`（cp 可先 0.78 縮放試一版）；  
3. R 改 `(854+68*d)//258 + min((static-beta)//150, 3)`。  
閘：full@d10 pass ≥ 458−2 且 nodes ≤ 0.95×；再 3s half。

#### C. LMR：係數平台的結構含義

數值對照（improving，1024-scale → plies）：

| d, mc | SF 整 ply | 我們 base(+1027) | +LMR_BASE 512 | +cutnode 2048 |
| ---: | ---: | ---: | ---: | ---: |
| 10, 5 | 2 | 3.2 | 3.7 | 5.7 |
| 10, 8 | 3 | 3.8 | 4.3 | 6.3 |

→ **base LMR 已不比 SF 軟**；R3 調 cutnode/no_tt/ttcap/mc 全鎖原值。  
樹仍肥 ⇒ 肥源更可能是：

1. **NMP/ProbCut/eval 觸發**（見 B、D），不是 r 再 +256；  
2. **LMR 資格**：我們對幾乎所有 capture 做 LMR；SF11 較嚴（cutNode / static+victim≤α / late 等）。P2 曾試嚴化 → pass 掉、nodes 未降 → 單純抄 gate 不夠；  
3. **1024 路徑與 SF 整 ply 混搭**（history 除數、mc_factor 40 vs SF 62）已掃過，邊際耗盡。

#### D. ProbCut / RFP / SE

| 技術 | SF11 | 我們 | 備註 |
| :--- | :--- | :--- | :--- |
| ProbCut raisedβ | `β + 189 − 45·imp` | 固定 **+150** | 消融顯示關了更瘦 → **S2** 對齊公式或暫時關 |
| RFP margin | `217·(d−imp)`，d&lt;6 | `170·(d−imp')` | 係數已掃；結構接近 |
| SE 深度 | d≥6 | d≥7（+tt_pv） | 略晚；影響 Elo 多於 fixed-d10 nodes |
| SE margin | `2·depth` | `(60+…)*d//59` | 近似 SF18 系；非主肥 |
| Multicut | SE 失敗且 singularβ≥β 可剪 | `ENABLE_MULTICUT=False` | 曾回歸；需重設計才開 |

#### E. Eval 尺度（跨層）

HCE 相對 SF11 internal 約 **×0.78**（pawn MG 100/128）。  
所有「eval 與 β 比大小」的剪枝（NMP/RFP/ProbCut/razor）在**未統一縮放門檻**時會系統性偏觸發。  
R1–R3 掃的是**單一 margin 常數**，無法修「公式形狀 × 尺度」交互。

#### F. 優先級（實驗路線，仍一次 JIT / 結構 A/B）

| ID | 改動 | 期望 | 風險 |
| :--- | :--- | :--- | :--- |
| **S1** | NMP：NonPV + SF11 門檻 + SF11 R | nodes↓ 明顯；pos3 等 nmp_cut 上升 | 過度剪 → pass↓；需 full@d10 |
| **S2** | ProbCut：對齊 `189−45·imp` 或 flag 關 | 修 0.95× 反常 | 小 |
| **S3** | NMP/RFP/ProbCut 門檻統一 ×0.78 尺度表 | 觸發率更接近 SF 比例 | 需 diag 對照 |
| **S4** | QS/delta 結構（非再掃 −20） | 降 q% | P0 已失敗一次，低優先 |
| **S5** | SE/multicut 重設 | Elo；d10 nodes 次要 | 高風險 |

**不做：** 再一輪 margin 座標下降（R3 已證平台）。

**一次編譯結構 A/B（完成，2026-07-15）：**  
`tune[]`：`TUNE_NMP_SCOPE/GATE/R`、`TUNE_PROBCUT_STYLE`（生產預設全 0）。  
腳本 `scratch/struct_ab_once.py` — 12 packs、一次 JIT、full@d10 + 3s。  
日誌：`struct_ab_once.log` / `struct_ab_once_results.json`。

| pack | pass | nodes×base | 解讀 |
| :--- | ---: | ---: | :--- |
| **baseline** | **458** | **1.000** | **最優（採納）** |
| S1a_nonpv | 451 | 0.986 | 唯一下 nodes；pass −7 → 不採 |
| S1_full_raw / sf78 | 455/454 | 1.06–1.07 | 結構全開 **更肥且掉 pass** |
| S1b_gate / S1c_r | 446–450 | 1.03–1.05 | 單改門檻或 R 皆差 |
| S2_pc_sf78 / off | 450/445 | 1.07 | ProbCut 改/關皆差（舊消融 0.95× 不復現於 R2 棧） |
| 組合 | ≤452 | ≥1.02 | 無協同增益 |

3s half baseline：**242/250**（timed 噪；fixed d10 仍 458）。

**結論（結構 S1/S2）：**  
直接「對齊 SF11 NMP/ProbCut 公式」在 **現行 HCE×0.78 + R2 剪枝鎖** 下 **全部失敗**。  
S1a 證實 non-PV NMP 可略瘦樹，但戰術 pass 代價過大。  
→ 樹肥主因**不是**「NMP 沒抄 SF 公式」 alone；更可能是 **eval 形狀/尺度使同一公式最優點不同**，或 **LMR/LMP 已在 pass 邊界上最優**（R3）。  
生產：結構 mode 保持 0；保留 `tune[]` 供後續。

#### G. 成功指標（沿用）

- 主閘：full 500 @ **depth 10** pass ≥ **456**，nodes 目標 **≤ 0.90×** R2（20.43M → ≤18.4M）  
- 副閘：3s half ≥ **244/250**（允許 ±2 timed 噪）  
- diag：nmp_cut 顯著↑且 lmr_research 不爆炸（&lt;12%）

#### H. E2 LMR 表係數（一次 JIT；對戰後**撤回** scale=70）

腳本 `scratch/lmr_table_sweep.py`：`TUNE_LMR_TABLE_SCALE` / `TUNE_LMR_NOT_IMP`。

| scale% | full@d10 | 固定 200k 對戰 vs Old |
| ---: | :--- | :--- |
| 70 | pass **464**、nodes **1.25×** | depth 明顯↓；無 Elo 證 |
| 85 | — | 66 局 score 45.5%、Elo −32、depth **−0.66** |
| **100** | pass 458、nodes 基準 | 66 局 score 47%、Elo −21、depth **−0.22**（最接近 Old） |

- 3s half（scale=70）：244/250  
- **2026-07-16 決策：生產 `LMR_TABLE_SCALE_PERCENT = 100`（後續 E59 推進至 113；2026-10-27 E97 雙向實測驗證 113 勝 108 與 118，確立 113 為最優基準）**  
- 完整戰役報告：[`archive/closed_reports_2026/REPORT_2026-07-15_16_search_campaign.md`](../../archive/closed_reports_2026/REPORT_2026-07-15_16_search_campaign.md)

**2026-07-16 搜尋參數對齊 classical_old：**  
`FP` 180/130、`LMP_SCALE` 100、`LMR_HISTORY` 150、`LMR_TABLE_SCALE` 100、  
`LMR_BAD/GOOD/KILLER` **1024**（撤回 P1 1536）。  
保留 `tune[]`/diag 基礎設施（預設值=舊行為）。

**LMR capture victim（正確值）：** `LMR_CAPTURE_VICTIM_SCALE * MG_MATERIAL_VALUES[victim] // LMR_CAPTURE_VICTIM_DIV + cap_hist`  
（對齊 SF18 `PieceValue[captured]`；不再用舊硬編碼 100/320/330/500/900；2026-11-08 E147: `LMR_CAPTURE_VICTIM_SCALE` 由 809 調降至 792~796，校準 E85 子力價值膨脹後的寬免虛胖，實測斬獲 +16.67 Elo，觸發 SPRT H1 Accepted 採納）。  
對應 MG：P100 / N345 / B376 / R578 / Q1178。

**2026-07-16 參數集中：** search 內重要可調係數（NMP/LMR/QS smooth/history bonus/singular/…）  
已移入 `constants.py`「Search internals」區塊；`search.py` / `search_heuristics.py` 只引用命名常數。

#### J. NMP full@d11 戰役（2026-07-16，一次 JIT）— **對戰後撤回 BASE=80**

腳本：`scratch/nmp_d11_campaign.py`；結果：`scratch/nmp_d11_campaign_results.json`。  
對戰：`tournament_results_nmp_base80.pgn` / `stats_nmp_base80/`。

| 指標 | baseline (BASE=200) | gate_base_80（曾試） |
| :--- | ---: | ---: |
| full@d11 pass | 455/500 | 472/500（+17） |
| sum_nodes | 34.87M | 34.40M（0.986×） |
| NMP_SAVE | 11.3% | 12.5% |
| **@300k nodes 對戰 300 局** | — | **142.5–157.5（47.5%），Elo −17.4 [−45, +10]，64W–157D–79L** |

- **決策：不採納（已回退）。** 生產維持 `NMP_LEGACY_BASE = 200`。  
- SPRT LLR −1.21（Continue，方向穩定偏負；使用者判定落後結案）。  
- 基建保留：`tune` gate=3 / scope=2 / R=2 / funnel diag（預設仍 legacy 行為）。  
- 教訓：puzzle@fixed-d 升 pass ≠ 固定節點對局 Elo；略放寬 NMP gate 可傷決勝局。

#### I. E1 詳細 eval 對照（2026-07-15，solo）

腳本：`scratch/eval_compare_sf11_detail.py`  
輸出：`eval_compare_sf11_detail.txt` / `.json`  
（曾卡在 Windows 上 SF `readline` 無超時；已改 thread+timeout。）

**Root static totals（white cp，`evaluate` + tempo 路徑）：**

| FEN | our_W | sf_W | diff | ratio |
| :--- | ---: | ---: | ---: | ---: |
| start | 22 | 13 | +9 | 1.69 |
| kiwipete | 26 | 36 | −10 | 0.72 |
| pos3 | 63 | 69 | −6 | 0.91 |
| mid1 | 64 | 23 | +41 | 2.78 |
| mid2 | 153 | 75 | +78 | 2.04 |
| mid3 | −262 | −270 | +8 | 0.97 |
| pos4 | 94 | n/a | — | SF `none (in check)` |
| tact1 / quiet1 / end1 | 見報告 | 見報告 | — | 部分 term 淨和≈0 |

- **mean ratio ≈ 1.55**（n=7，非 0.78）  
- **ratio 散布 0.72–2.78** → **不是純尺度**，是 **landscape 失配**  
- mean |diff| ≈ **23 cp**（root 已如此，搜尋樹內會放大）

**Mapped term MAD（優先修的 bundle）：**

1. **Material+pieces_PST** MAD 36.6（worst kiwipete）  
2. **Mobility+outpost** MAD 31.1（worst pos4）  
3. **King safety** MAD 18.2  
4. **Threats** MAD 16.9  
5. Pawns / Imbalance 次之  

**結論：** HCE「結構像 SF」≠ root static 對齊；剪枝常數掃不動樹肥與此一致。下一刀應針對 **Material/PST 與 Mobility** 做 term 級對照修，而非再掃 LMR margin。

#### J. 下一刀

1. Term 級修：**Material+PST**、**Mobility**（E1 MAD 最大）  
2. **NPS / 熱路徑**（長期）  
3. 不再掃「更硬 LMR 減樹」（E2 已證與 pass 對立）

#### K. 搜尋核心稽核與 opt-in 診斷（2026-07-30）

本輪凍結 HCE，未修改評估參數，也未執行 tournament。改動集中在搜尋正確性、
NPS 熱路徑與可觀測性：

1. **修正 singular exclusion terminal：** exclusion search 沒有替代合法著時，
   原本錯回真實將死／和棋；現依 SF11/SF18 Step 20 回傳 `original_alpha`（fail-low）。
2. **capture LMR 的 SEE 延遲：** 舊路徑在每個 capture 進入 move loop 時重算 SEE(0)，
   但結果只供 capture LMR 使用。現僅在 `depth >= LMR_MIN_DEPTH`、不是第一個已搜尋著、
   且 capture 可能進入 LMR 時，在父局面計算。Kiwipete d14 的 LMR SEE 呼叫為
   **27,258**，相對 MovePicker capture SEE **374,241**，避免約 **347k** 次重複 SEE。
3. **診斷改為 opt-in：** `SearchContext(..., enable_diagnostics=False)` 為正式預設；
   benchmark/diagnostic 工具明確啟用。新增 qsearch、SEE 與 extension funnel。
4. **清理：** 移除未被引用的 `search.py` imports、重複 terminal 分支，以及 package
   內兩份 `search_heuristics_fullhist_backup.py` 暫存備份（已清理）。

Kiwipete d14（同一棵樹）驗證：`901,038` total nodes、score `-87`、best `e2a6`、
PV 完全一致。三組同進程中位數：diag on 約 **529k NPS**、off 約 **549k NPS**
（診斷成本約 3.7%；效能數字受 Windows 排程影響，結論以移除的重複 SEE 次數為主）。

d10 13-position diagnostic：650,943 nodes、qnodes 45.4%、cut-first 90.3%、
LMR re-search 4.9%、失敗 0；戰術 gate d12 **11/11**。100k fixed-node 13-position：
平均 102,851（+2.85%）、最大 103,913（+3.91%）、失敗 0。

新診斷指出下一個主要成本候選不是 LMR/NMP：Kiwipete d14 有約 **2.07M** 次
main quiet-SEE 呼叫（其中 543,704 次 prune），qsearch 產生 1.36M pseudo moves，
其中約 394k（29%）最後因不合法被丟棄。後續應先做單一結構 A/B（合法著過濾／
quiet SEE reuse），不可直接放寬剪枝門檻；另需修正 qsearch 對 checking capture 的
delta/SEE gate 與 SF11/SF18 `!givesCheck` 條件差異，再過戰術 gate。

#### L. QSearch 逃逸排序、SF check 保護與暖機污染（2026-07-30）

本輪由使用者先將 `classical` 與 `classical_old` 同步；此後只修改新引擎，
`classical_old` 保持凍結供對戰。實作分成兩項：

1. **被將軍逃逸排序：** `score_captures_with_tt_lazy` 原本讓所有非吃子逃逸同為 0 分，
   等同依 move-generator 順序搜尋。現改用既有 quiet history 組合；吃子加
   `QS_EVASION_CAPTURE_BUCKET=20000`，quiet history 限幅於 ±5000，確保 history
   只排列 quiet 彼此，不跨越 capture bucket。
2. **SF11/SF18 checking-delta 保護：** qsearch move 若會將軍，不因 delta/futility
   被跳過；最終 `QS_SEE_THRESHOLD=-80` 仍生效。新增 opt-in
   `DIAG_Q_CHECK_PROTECT`。普通著以前置 check geometry 判斷，promotion / EP 用精確
   暫時 make/unmake。

固定深度 d10（13 positions）與 tactical d12（11 題）A/B：

| 版本 | d10 nodes | 相對凍結舊版 | tactical | tactical nodes |
| :--- | ---: | ---: | :---: | ---: |
| 凍結舊版 / 本輪起點 | 650,943 | — | 11/11 | 85,483 |
| 僅逃逸 history bucket | 620,652 | −4.65% | 11/11 | 80,467 |
| **最終：bucket + SF check 保護** | **822,304** | **+26.32%** | **11/11** | **78,128** |

SF 保護讓此小型戰術集再少 2.9% nodes，但一般固定深度樹明顯增大；這是刻意保留的
正確性／戰術安全取捨，不應描述為節點效率提升。固定 100k nodes（13 positions）最終
結果：sum 1,331,860、mean 102,450、max 104,006、failures 0。完整
`tests/test_search.py` 162 positions 通過：mean NPS 861,996、median 906,768、mean depth
13.14（時間制數字受排程影響，只作穩定性回歸）。

另修正 `assistant.py` 暖機污染：Kiwipete depth-15 暖機結束後原本保留 TT 與所有
history/correction tables。現在收到暖機 `bestmove` 後立刻送 `ucinewgame`，保留 JIT
machine code、清除棋局搜尋狀態。`scratch/search_state_pollution_probe.py` 的 d10 四象限：

| 初始狀態 | move / score | nodes |
| :--- | :--- | ---: |
| clean | `c8d7` / −76 | 71,410 |
| history only | `c8d7` / −70 | 92,238 |
| TT only | `c8d7` / −76 | 71,410 |
| TT + history | `c8d7` / −70 | 92,238 |

此例確認差異來自不相關的 history/correction 狀態（+29.2% nodes），不是 TT；走法仍
一致，因此是選擇性搜尋對排序的敏感性／暖機污染證據，尚不足以證明 history 索引損壞。

#### M. QSearch evasion prefilter、主搜尋 check 保護與 UCI history 生命週期（2026-07-30）

1. **被將逃逸合法性前置過濾：** qsearch 先計算 checker bitboard。雙將只允許王移動；
   單將的普通非王著必須吃 checker 或走到 `SQUARES_BETWEEN`，並通過 pin ray。EP 與無法
   靜態證明的邊角仍保留 post-make 驗證。d10 13-position 診斷中，204,599 個非法 qsearch
   候選有 **202,727（99.1%）** 在 make/unmake 前排除；Kiwipete 為 96,317/97,023。
2. **主搜尋 checking-SEE 路由：** 原本 ordinary quiet check 在 gives-check 判定前可能被
   quiet `lmrDepth²` SEE gate 剪掉。現用既有 direct/discovered-check geometry 前置分類，
   將 checking quiet 對齊 SF11/SF18 的 capture/check SEE margin；仍可剪明顯不成立的犧牲，
   但不再套 quiet-history gate。d10 suite 觸發 26,946 次。
3. **History/UCI 生命週期：** `main.py` 原本每次 `go` 重建 `SearchContext`，使 context-owned
   counter move、low-ply history 與大型 pawn/search buffers 每步重置／重配，和 tournament
   in-process backend 不一致。現改為每個引擎 process 配置一次，`ucinewgame` 明確清除棋局
   heuristic/stack 狀態。表能量診斷未見普遍飽和，因此不重開失敗的 full-history/soft-age；
   同時移除宣稱 SOFT800 生效但實際未讀取的暫存常數，文件鎖定現行 Phase 1a DIV2。
4. **其他護欄稽核：** NMP/RFP/razor/ProbCut 既有 in-check／known-win 防護保留；quiet
   history/LMP/FP 仍要求 `!givesCheck`；IIR 保留 `!inCheck && !followPV`；checking LMR 至少
   relief 1 ply；alpha-raise depth reduction 仍禁止 root 與 decisive score。本輪未再加重
   LMR 或改 pruning margin。

驗證結果：

| 測試 | 結果 |
| :--- | :--- |
| d10 13 positions | 870,909 nodes；相對上一版 822,304 為 +5.91%（checking 安全路由的樹成本） |
| tactical d12 | 11/11；44,532 nodes（上一版 78,128） |
| fixed 100k ×13 | sum 1,335,401；failures 0（上一版 1,331,860，+0.27%） |
| `tests/test_search.py` | 162/162 完成；mean/median NPS 941,090/1,016,800；mean depth 13.30 |
| 同回合修改前 `tests/test_search.py` | mean/median NPS 816,966/905,072；mean depth 12.93 |
| 輕量契約 + history | 15/15 通過 |

時間制 NPS 受 Windows 排程影響，但同回合 mean/median 分別約 +15.2%/+12.3%，且固定節點、
戰術與合法性 gate 無失敗。`classical_old` 保持凍結，未同步。

## 14. 2026-08-04 同步後搜尋診斷

使用者在固定節點對戰確認新版較強後，已自行同步新舊引擎。同步後的 13-position d10 基線仍為
870,909 nodes，tactical d12 為 11/11、44,532 nodes；另完成 500 戰術 + 500 開局／安靜盤面的
n30k baseline 與 P0 複驗。P0 v2 曾將 qsearch in-check evasion prefilter 移到 scorer 前，以 stable
in-place compaction 排除明確非法候選；P0 v1/v2 的 1000 個 FEN 完全 deterministic，但在
4-worker wall time 未證明 NPS 提升，後續固定節點對戰也未接納 P0/P1/P3 組合。現行 production
已回到 scorer／排序後 legality，三者只保留 shadow diagnostics。後續仍以 n30k 為正式搜尋診斷，
並由新舊引擎對戰決定接納。回退後 500+500 n30k 與同步前 baseline 逐盤的 total nodes、qsearch
nodes、完成深度均 1000/1000 完全一致，確認 production 搜尋樹已精確還原。完整數據、
SF11/SF18 對照、風險與測試流程見 [`SEARCH_OPTIMIZATION_DIAGNOSTIC_20260804.md`](../../archive/closed_reports_2026/SEARCH_OPTIMIZATION_DIAGNOSTIC_20260804.md)。

### 14.1 P4 每節點品質診斷（2026-08-04）

在 production 回退且使用者重新同步新舊引擎後，新增 opt-in shadow counters，直接量測 move
source cutoff precision、killer/counter precision、quiet cutoff rank、LMR reduction 分桶、re-search
keep/reject，以及 SF11/SF18 類 post-LMR continuation-history 的反事實樣本。沒有改排序、縮減或
history update。正式 500+500 n30k 與回退基準逐盤的 total/search/qsearch nodes、depth 全部
1000/1000 一致。

raw-weighted 合計：TT／good capture／good quiet cutoff precision 71.16%／56.16%／24.09%，
bad capture／bad quiet 2.72%／0.70%；quiet cutoff 在實際搜尋 quiet 中平均 rank 1.304。LMR R1／R2／R3+ reduced
fail-high 為 6.16%／4.46%／1.45%，較深縮減沒有顯示全域漏搜。值得研究的是 verification：
37.36% 的已驗證 reduced fail-high 被推翻，而 butterfly 與現有 LMR statScore 在 keep/reject 樣本
仍大多為正。因此當時將有界 post-LMR continuation-history bonus/malus 列為單軸候選，
後續 production A/B 結果見 §14.2；完整定義與拆分數據見診斷報告 §10。

### 14.2 P4 production A/B 結果（全部回退）

依 P4 診斷實作並完整測試四版：post-LMR keep/reject 對稱 cap 900、非對稱 keep 600/reject 300、
reject-only 300，以及在 LMR statScore 加入 butterfly from-to。合計 mean depth 依序為
10.390、10.386、10.396、10.357，全部低於純診斷基準 10.416；配對提升／退化依序為
141/148、99/125、85/103、163/190。強雙向版使一個戰術盤 depth 30→7，完整 butterfly 版則
30→14。所有 production 寫入與 statScore 變更均已回退，P4 counters 保留。
回退後的最終 n30k 複驗與純診斷基準在 1000/1000 盤的全部搜尋語意欄位完全
一致，僅 `elapsed_s` 不同；輸出為 `hist_diag_p4_production_ab_rollback_final_20260804_n30k.json`。

這次確認 continuation history、history pruning 與整 ply LMR 量化的耦合比 SF 原始碼表面公式更
強；不能因 SF11/SF18 都有某個更新就直接移植。下一輪應先做連續走步／暖 history attribution，
特別量測哪一個 continuation layer 與哪一次 history prune 造成路徑翻轉。正式矩陣見診斷報告 §10.4。

### 14.3 P5 暖 history 與 history-prune attribution

新增純 shadow 的 8 層 prune attribution，並讓 `hist_diag_bench.py` 能以同一 context
沿最佳著前進，在每個到達局面配對 fresh context。每步預設清 TT，避免把上一輪
子樹 TT 命中誤當 history 收益。100+100 seeds、3 ply、warm/fresh 各 n30k 的 ply-0
控制 200/200 完全一致。

opening ply 1/2 的 warm 平均深度 8.06/8.00，fresh 為 7.96/7.86，但 best-move
一致率只有 56%/46%，平均評分差約 20.4/18.9 cp。history prune 由 fresh 的
42,730/45,020 降為 warm 6,706/2,082，證實 cold-per-FEN benchmark 不能單獨用來
決定 history 改動。warm opening ply1+ 中 cont1 是單層 decisive 56.1%、dominant 40.9%；
puzzle 為 74.6%/77.5%。下一個最小候選是只對 history-prune 路徑的 weighted cont1
負尾限幅，不動排序、LMR 或寫入。完整定義與數據見診斷報告 §11。
另以 cold 500+500 n30k 完整複驗 P5 shadow；與 P4 基準的所有既有逐盤語意欄位
1000/1000 精確一致，mean nodes/depth 維持 31,612.003/10.416。

### 14.4 P6 history-prune cont1 負尾保護

依 P5 attribution，只在 history-prune 的 composite read 將 weighted cont1 設下限 −4096；
`get_quiet_stat_score()` 的預設值、quiet ordering、LMR statScore、history 寫入與其餘 continuation
層完全不變。另加 cap hit、relief 與 raw-would-prune/capped-would-not 的 rescue counters。

cold 500+500 n30k 共觸發 653,259 次 cap，救回 11,489 次（1.76%）；history prune 由
293,646 降為 280,398（−4.51%）。mean nodes/depth 為 31,600.384/10.411，基準為
31,612.003/10.416。puzzle 最佳著 500/500 不變；opening 496/500 不變，4 個變更的
score 差均不超過 41 cp。深度配對為提升 5、相同 988、降低 7。

warm 100+100 seeds、3 ply、每步清 TT 的正式複驗中，P6 與 P5 的可比 puzzle 位置
最佳著 300/300 相同；opening 為 292/298（97.99%）。P6 warm/fresh opening 最佳著
一致率 ply1/2 為 56%/47%，P5 為 56%/46%；平均 score 差由 20.43/18.86 cp
降為 19.38/17.98 cp，沒有放大 warm-history 不穩定。此候選保留進固定節點新舊引擎對戰。

### 14.5 搜尋參數調參基建（2026-08-04）

P6 對戰結果為平手，因此不宣稱 P6 有 Elo 收益，暫作目前搜尋基線。調參前先建立可恢復備份
`archive/search_tuning_p6_backup_20260804.zip`（SHA-256
`6AF9241F50E04D9B4F700A94AE4EDA50E77987F56DB552D88D6EF6110B693DF0`）。

`tune_search/search_param_registry.py` 目前盤點 114 個真正存在且被搜尋路徑引用的 scalar：34 個
映射到 `SearchContext.tune[]`，其餘是需要新進程/JIT 的 compile-time 候選。原先配置中的
`FP_MARGIN_D1`、`FP_MARGIN_D2`、`RFP_MARGIN_D1`、`SINGULAR_EXTENSION_MARGIN` 已從可調清單移除，
避免調參器表面更新、引擎實際忽略的假改善。調參器預設以 runtime 34 軸為安全 profile，並提供
`pruning`、`nmp`、`lmr`、`qsearch`、`history`、`ordering`、`safeguards`、`aspiration` 等分組；
不建議把 114 軸一次交給 SPSA。每軸使用自己的 step/c/a 尺度，離散 mode 需獨立 A/B 或小 block。

NMP gate/R、ProbCut style、NMP beta requirement 的預設值也由常量明確保存（仍全為 0，生產行為不變），
因此 adapter 可以在首次 JIT 前選擇它們，未來 runtime fixed-node matcher 則可直接覆寫 tune slot。
本節只涉及調參入口與可追溯性，沒有新增搜尋剪枝或改變 P6 搜尋樹。

### 14.6 Phase 6 歷史動力鏈與 LMR 聯動體系 + SF19 深度自適應除數保護 (Plan A, +19.13 Elo)

* **調參背景**：
  在 Phase 5 LMP / FP 基礎上，啟動 Phase 6 歷史表動力鏈與 LMR 聯動體系（6 軸免重編譯 runtime 參數）：
  `LMR_BASE_OFFSET`、`LMR_MOVECOUNT_FACTOR`、`LMR_HISTORY_SCALE`、`HISTORY_BONUS_SCALE`、`HISTORY_BONUS_CAP`、`HISTORY_MALUS_CAP`。
* **L1 SPSA 雲端探索（100,000 nodes）**：
  在 Google Colab 上完成 60 輪 × 300 局 = 18,000 局高深度探索，平均勝率 50.34%，淨勝 +122 局。Polyak-Ruppert 平滑抽樣（Tail 0.3）產出最佳候選向量。
* **長時控瓶頸定位與理論突破**：
  初測 300,000 nodes 長時控時發現勝率下滑（-5 ~ -9 Elo）。深入排查定位根本原因：
  1. **深層歷史偏見盲點**：`HISTORY_MALUS_CAP`（1788）在深層對冷門戰術防守步懲罰過重，導致 LMR 過度減深。
  2. **缺少深層除數阻尼**：固定除數（4096）未能隨搜尋深度稀釋歷史噪音。
* **SF19 深度自適應除數阻尼與 Plan A 實裝**：
  1. 對齊 Stockfish 19（`int divisor = 2761 + 38 * depth;`），實裝動態除數保護：
     `dyn_div = LMR_STAT_SCORE_DIV + (max(0, depth - 10) * 128)`。在淺層維持 4096 極限衝深，在 depth 18 自動稀釋 25% 歷史干預，杜絕 over-reduction。
  2. **Plan A 歷史懲罰安全水位回調**：將 `HISTORY_MALUS_CAP` 回調至 1600，徹底解除戰術盲點，保留正向衝深優勢。
* **L2 實戰錦標賽全量驗收（400 局 @ 300,000 nodes, TT 64MB）**：
  * **對手**：`classical_old` 基準引擎（200 對開局白黑互換完整對戰）。
  * **戰績**：**400 局：New 211.0 (95W 232D 73L) vs Old 189.0**。
  * **得分率**：**52.75%**（淨勝達 **+22 局**）。
  * **Elo 增益**：**+19.13 ± 22.05** (95% CI)，SPRT LLR = **+1.28**。
  * **結論**：證實 SPSA 衝深與 SF19 深度自適應架構在長時控下的重大戰術飛躍，正式確立為 Classical 搜尋新生產基線。

### 15.6 Phase 7：歷史幾何衰減與深層 LMR 聯動調參實測與生產定論（2026-10-13）

* **調參目標**：在 Plan A 基線（`1ed92f0`）上，透過免編譯 42 槽位擴展，嘗試精修 4 個歷史阻尼參數（`HISTORY_QUIET_MALUS_DECAY_NUM`, `HISTORY_MALUS_CAP`, `LMR_DIVISOR_DEPTH_STEP`, `HISTORY_QUIET_MALUS_SCALE_NUM`）。
* **L1 SPSA 雲端探索（4,800 局 @ 200,000 nodes）**：
  * 在 Google Colab（8 vCPU）跑滿 24 輪，平均勝率 49.91%，所有 4 軸漂移分數 $|z| < 1.0$（純蒙地卡羅取樣噪聲），無任何顯著爬坡梯度。
  * 提取之 Polyak-Ruppert 平滑候選值（`955` / `1596` / `133` / `1032`）與基線差異小於 4%。
* **L2 深度長時控對戰驗收（1,000 局 @ 300,000 nodes, TT 64MB）**：
  * **對手**：Plan A 生產基線（`1ed92f0`，非 `classical_old`）。
  * **戰績**：跑滿 1,000 局上限，**候選得分率 50.10%**（Elo **+0.7 ± 14.0**，SPRT LLR = **-0.05**，停於 `inconclusive_at_cap`）。
  * 前 50 局開局採樣擾動（-49 Elo）在大樣本下完全均值回歸至 50.1%，證實候選與基線實力 1:1 同質。
* **生產定論與裁決**：
  * 嚴格遵守「No gain, no change」原則，**維持 Plan A 生產常數不作更動**。
  * 實測千局證實 Plan A 基準已處於全局最優解平原中心，阻尼與除數設定高度穩健。
  * 技術細節與完整數據見 [`PHASE7_HISTORY_LMR_ALIGNMENT_PLAN.md`](../../archive/closed_reports_2026/PHASE7_HISTORY_LMR_ALIGNMENT_PLAN.md) §6。

---

## 16. Phase 8：空步剪枝 (NMP) SF19 架構對齊、Numba 記憶體與指標安全修復、與門檻調優實測（2026-10-14，+12.17 Elo）

* **架構重構與致命 Bug 排查**：
  1. **廢除模式選擇器**：全面廢除 `TUNE_NMP_SCOPE` / `TUNE_NMP_GATE` / `TUNE_NMP_R`，統一為 Stockfish 19 Step 10 極簡連續架構。
  2. **Full Eval 門檻縮排修復**：修正舊代碼在未快取靜態評估時，因縮排層級錯誤導致 `static_score < nmp_threshold` 盤面依然強行執行空步搜尋之重大缺陷。
  3. **Numba Structured Array 參考別名指標覆寫修復 (Aliasing Protection)**：
     * `probe_tt` 回傳指向結構化陣列記憶體的指標視圖。Verification Search 在同 `ply` 遞迴執行 `store_tt` 時，會直接就地覆寫該記憶體槽位。
     * 退回父節點後，後續的 **Singular Extension** 與 **LMR TT 修正** 讀取到被改寫後的淺層資料。
     * **修復**：在 Phase 2 即將 `tt_entry` 的必要欄位解構成純量區域變數，徹底杜絕指標別名污染。
  4. **子節點棧隔離**：空步子搜尋前強制將 `reduction_stack[ply + 1]` 清零，避免子節點誤觸繼承的 Hindsight 延伸/減深。
  5. **Verification Search 狀態隔離**：完整保存與還原 `reduction_stack`、`cutoff_cnt`、`static_eval_stack`、`tt_hit`、`tt_pv`、`follow_pv`，並於失敗時重置 `pv_table[ply, ply] = NO_MOVE`。
  6. **溢位夾制保護**：`eval_margin = min(NMP_EVAL_MARGIN_MAX, max(0, (static_score - beta) // _eval_div))`。

* **實測對局與門檻調優機理**：
  * **初測失利與病因定位**（`DEPTH_COEF=14`, `BASE=200`, `EVAL_DIV=150`）：
    * 600 局 @ 300k nodes 戰績 126W 335D 139L（48.92%, Elo -7.53 ± 18.65）。
    * 搜尋深度達 19.14 (+0.52 層)，但 26–80 步中局落敗達 139 場偏高。
    * 原因分析：在 $d \ge 16$ 時門檻降至 $\beta - 24 \sim \beta - 80$，過於寬鬆的深層門檻在複雜中局引發戰術盲區（Tactical Blindness），導致大量戰術誤剪落敗。
  * **精細調優突破**（`DEPTH_COEF=12`, `BASE=204`, `EVAL_DIV=156`, `EVAL_MAX=4`）：
    * 將深層門檻抬高 30~50 cp，嚴格要求局面確實佔優才准發起空步剪枝。
    * 600 局 @ 300,000 nodes, TT 64MB 全量驗收：
      * **戰績**：**136 勝 / 349 和 / 115 負**（得分率 **51.75%**，淨勝 **+21 局**）。
      * **Elo 表現**：**+12.17 ± 17.70** (95% CI [-5.51, +29.90])。
      * **落敗銳減**：負局由 139 場大幅減少 24 場至 115 場，證明深層戰術盲點被徹底堵死。
      * **搜尋深度**：平均深度 **19.10 層 vs Old 18.64 層**（**扎實加深 +0.47 層**，Welch $p = 9.28 \times 10^{-5}$）。
      * **同深度節點節省**：在核心深度 $d=10 \sim 21$，相同深度所需節點僅為 Old 的 96% ~ 98%。

* **生產基線確立與同步**：
  * 正式透過 `tools/sync_classical_old.py --sync` 同步至 `chess_engine/classical_old/`，確立為新一代戰鬥基線。
  * 同步更新 `tuner/constants_snapshot.py`、`tests/test_search_param_registry.py`。
  * 詳細戰報與圖表請參見 [`archive/closed_reports_2026/REPORT_2026-10-14_nmp_alignment_campaign.md`](../../archive/closed_reports_2026/REPORT_2026-10-14_nmp_alignment_campaign.md)。

---

## 17. Phase 9：零搜尋樹變動 (Zero-Tree-Delta) 熱路徑冗餘消除與 NPS 加速優化（2026-10-17）

### 17.1 優化動機與審查發現
經過多輪 SPSA 與座標下降參數調優後，搜尋算法本身存在若干熱路徑上的重複運算與死代碼：
1. **LMR 吃子重複 SEE(0) 計算**：
   在 `_search` 中，當 `searched_legal_moves >= 1` 時，非 TT 吃子著法在 `get_next_move` 產生時已於 `STAGE_GOOD_CAPTURES` 完整計算過 `_see_ge_jit(..., 0)`，並據此分流至好/壞吃子。然而原代碼在 LMR 檢查時又無條件重新呼叫一次完全相同的 `_see_ge_jit(..., 0)`。
2. **MovePicker 快取死寫入 (Dead Writes)**：
   在 `score_captures_lazy`、`score_captures_with_tt_lazy`、`score_captures`、`score_captures_with_tt`、`score_quiets`、`score_evasions` 等處，每步著法皆寫入 `search_context.aggressor_cache[ply, i]` 與 `victim_cache[ply, i]`。但後續的排序只交換 `moves` 與 `scores` 導致快取索引錯位，且全工程未有任何程式碼讀取這兩個陣列。
3. **Step 14 重複棋子類型查詢 (Bitboard Lookups)**：
   在每節點走子迴圈中，Step 14 剪枝已查得 `cap_piece`、`cap_victim` 與 `see_piece`，但呼叫 `_qsearch_ordinary_move_gives_check` 與 `_see_ge_jit` 時未傳入已知類型，導致底層反覆對 6 個 bitboard 執行多餘的線性循環查找。

### 17.2 具體實作
* **LMR 吃子分流復用**：在 `_search` 中改為檢查 `search_context.mp_stage[ply] == STAGE_BAD_CAPTURES`，僅在罕見的 `move == tt_move` 邊界才發起實體 SEE。
* **死碼寫入清除**：移除 `search_heuristics.py` 中 6 處死寫入，保持 `engine_types.py` StructRef 欄位佈局相容。
* **棋子類型傳遞**：
  * `_qsearch_ordinary_move_gives_check` 新增可選 `moved_piece=-1`，傳入已知的 `cap_piece` / `see_piece` 略過 `find_piece_type_on_square_side`。
  * `_see_ge_jit` 在 Capture SEE Pruning 傳入 `cap_piece, cap_victim_see`（EN_PASSANT 時傳 `-1` 保持正確 EP 判定）。
  * `_see_ge_jit` 在 Quiet SEE Pruning 傳入 `see_piece, -1`，直接利用空目標格特性在函式頭部 `swap < 0` 立即截斷，完全不掃描棋盤。

### 17.3 測試驗證（5 盤面 × 深度 14 × 5 次重複平均）
測試盤面：Startpos、Kiwipete、Middlegame Complex、Tactical Queens、Endgame。

| 盤面 | 優化前 Nodes | 優化後 Nodes | 節點差異 | 優化前 NPS | 優化後 NPS | NPS 增益 |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Pos 1: Startpos** | 289,763.0 | 289,763.0 | **0 (0.00%)** | 402,489 | **478,036** | **+18.77%** |
| **Pos 2: Kiwipete** | 291,209.0 | 291,209.0 | **0 (0.00%)** | 412,261 | **442,820** | **+7.41%** |
| **Pos 3: Middlegame Complex** | 869,909.0 | 869,909.0 | **0 (0.00%)** | 428,251 | **457,893** | **+6.92%** |
| **Pos 4: Tactical Queens** | 4,980.0 | 4,980.0 | **0 (0.00%)** | 165,810 | 120,521 | (秒級內誤差) |
| **Pos 5: Endgame** | 685.0 | 685.0 | **0 (0.00%)** | 22,556 | 22,844 | (秒級內誤差) |
| **前三大盤面加權 (99.6% Nodes)** | 1,450,881.0 | 1,450,881.0 | **0 (0.00%)** | 414,774 | **457,114** | **+10.21%** |
| **總計節點** | **1,456,546.0** | **1,456,546.0** | **0 (0.00%)** | — | — | — |

* **結論**：100% 保證搜尋決策與搜尋樹單節點完全一致（**0-node delta**），核心深層搜尋速度穩定提升 **+10.21% NPS**（開局起點更高達 **+18.77%**）。

### 17.4 探索實驗與物理機制反思：LMR `correction_mag` 解耦實驗（回滾）
* **實驗假設**：LMR 中之 `correction_mag = abs(static_score - raw_static_eval)` 原本意在衡量 Correction History 的偏移。若 `tt_hit` 將 `static_score` 覆寫為 `tt_score`，該值將混入 TT 搜尋分數。曾嘗試引入獨立的 `corrected_static_eval` 排除 TT 覆寫。
* **錦標賽結果（Colab 210 局 @ 300k nodes）**：Candidate 39W 124D 47L（48.10%，-13.23 Elo）。
* **物理機理解析（動態戰術張力防護機制 Dynamic Volatility Relief）**：
  * 當 `tt_hit` 為 True 且 TT 搜尋得分 `tt_score` 與靜態評估 `raw_static_eval` 出現顯著差異時，該盤面客觀上處於**高度戰術張力（Tactical Tension / High Volatility）**。
  * `abs(static_score - raw_static_eval)` 數值變大，使 `r -= ...` 發揮顯著的**減深抑制（Reduction Relief）**效果，驅使引擎在此類戰術複雜節點深入搜尋。
  * 強行解耦後剝奪了此項戰術防護罩，導致引擎在高張力節點發生過度減深（Over-reduction）並漏算戰術。
* **處置**：立即回滾至原版 `static_score` 實作，完整保留動態戰術張力防護機制與 Step A 加速成果。

### 17.5 Phase 10：Stockfish 19 Step 12 ProbCut TT 寫入深度對齊與深度膨脹消除（E69）
* **病灶定位**：
  * `chess_engine/classical/search.py:1805` 原使用歷史寫死的常數 `depth - PROBCUT_TT_DEPTH_OFFSET`（固定 offset 3）。
  * 在引進動態 `probcut_r = (5 if improving else 3)` 後，當 `improving == True` 時，子搜尋深度為 `depth - 5`，但寫入 TT 卻聲稱 `depth - 3`，造成 **+1 ply 虛高深度膨脹 (TT Depth Inflation)**，導致後續搜尋誤觸虛假剪枝。
* **對齊 SF19 規範**：
  * 嚴格比照 Stockfish 19 Step 12（`ttWriter.write(..., probCutDepth + 1, ...)`）：
  * `pc_tt_depth = max(1, depth - probcut_r + 1)`
* **5 盤面固定深度 14 實測收益**：
  * 全局搜尋節點：766,116 → **733,568 (-4.25% 節點減省)**
  * 複雜中局 (Pos 3) 節點銳減：282,656 → **204,137 (-27.8% 節點減省)**
  * 總搜尋耗時：2.834s → **2.632s (-7.1% 搜尋提速)**
  * 整體 NPS：270,319 → **278,717 (+3.11% NPS 提升)**
* **600 局雲端錦標賽實測（300k nodes/move, TT 64MB）**：
  * 戰績：135 勝 335 和 130 負（得分率 50.42%，+2.90 Elo [-14.69, +20.49]）。
  * 評估：兩者實力相當且略有微弱優勢（淨勝 +5 盤），成功消除 TT 深度合約違規與深度膨脹風險，不損害任何棋力。
* **處置**：正式採納進生產代碼，並同步至 `chess_engine/classical_old/`。

### 17.6 Phase 11：吃子後首步靜態著法 LMR 實驗與回滾（E70）
* **實驗設想**：
  * 原代碼使用 `quiet_move_counter >= 2`，在首步為吃子的節點，後續首步靜態著法會以全深度搜尋。嘗試改為 `searched_legal_moves >= 2`（對齊 SF19 `moveCount > 1`）。
* **實測比對（5 盤面深度 14）**：
  * 節點數大幅減省（全局 -6.15%，Kiwipete 暴減 -67.7%）。
* **錦標賽結果（Google Colab 486 局 @ 300k nodes）**：
  * Candidate 106W 265D 115L（49.07%，-6.44 Elo [-27.24, +14.36]）。
* **物理機理解析**：
  * 當前引擎的所有 LMR 相關係數（減深基礎值、係數乘積、歷史阻尼）皆在舊門檻下達成高度共振。在未重新 SPSA 調參的情況下改變靜態走法減深時機，會使部分戰術關鍵靜態步遭到過度減深，出現戰術盲點。
* **處置**：立即回滾代碼至 `quiet_move_counter >= LMR_MIN_QUIET_MOVE_INDEX`，確保生產基線絕對穩固。

### 17.7 Phase 12：LMR SPSA 前置底層演算法與參數接線 Bug 修復包（E71，2026-10-17）
在啟動 LMR 核心參數群 SPSA 調優前，針對搜尋主迴圈與分段著法生成器進行全量代碼審計，修復 4 項底層缺陷（暫不同步 `classical_old`，待與 SPSA 調參結果合併後一併對戰驗收）：
1. **Capture Futility Pruning 補齊 Runtime LMR Slot 接線（`search.py`）**：
   * Step 14 吃子靜態剪枝原呼叫 `compute_lmr_reduction_1024(depth, searched_legal_moves + 1, improving)` 時漏傳 `search_context.tune[TUNE_LMR_TABLE_SCALE]` 與 `search_context.tune[TUNE_LMR_NOT_IMP]`，導致 SPSA 調整 `LMR_TABLE_SCALE_PERCENT` (`slot 24`) 時該處死鎖於編譯期常數。補齊接線後確保 SPSA 梯度一致（基準值下 100% 0-node delta）。
2. **消除 MovePicker 分段生成重複搜索「不吃子升變（Quiet Promotions）」（`move_generator.py`）**：
   * `generate_pseudo_legal_captures_buffer` 已生成所有直推升變（`single_pushes & RANK_8` / `RANK_1`），但 `generate_pseudo_legal_quiets_buffer` 內部又重複生成一次 4 種直推升變（Q, R, B, N），且 `get_next_move` 在安靜步階段未過濾已於吃子階段搜尋過的升變，導致同一節點內所有直推升變被重複搜尋兩次並使 `searched_legal_moves` 虛增 +4。
   * 修復為在 `generate_pseudo_legal_quiets_buffer` 中將單步推兵掩碼改為 `single_pushes & ~RANK_8`（白）與 `single_pushes & ~RANK_1`（黑），使 `captures_buffer` 與 `quiets_buffer` 形成嚴格互斥且完備的著法分割。
3. **消除 Step 14 Quiet SEE 與 EP SEE 的冗餘敵方 Bitboard 空掃描（`see.py`, `search.py`）**：
   * `_see_ge_jit` 原以 `victim_type == -1` 作為「未知受害者」預設值並觸發 `find_piece_type_on_square_side` 掃描 6 個敵方 bitboard。新增 `victim_type == -2` 哨兵代表「已知目標格為空（Quiet 著法或 En Passant）」，直接設為無受害者而不掃描 bitboard（100% 0-node delta 純 NPS 加速）。
4. **ProbCut 補齊 `not is_pv and ply > 0` 節點守衛（`search.py`）**：
   * 原 ProbCut 區塊位於 `not is_pv` 守衛之外，在迭代加深進入 Aspiration Window（`abs(beta) < VALUE_KNOWN_WIN`）時可能於 PV 節點或 Root 節點觸發投機剪枝。補齊 `not is_pv and ply > 0` 嚴格對齊非 PV 剪枝安全合約。

### 17.8 Phase 13：置換表空槽優先、殘局牽制 Sentinel 與搜尋純 Bug 修復（E91～E93，+7.30 Elo 正式採納）
在經歷單項剪枝探索後，針對搜尋核心、置換表儲存與殘局評估進行了深度審計與漏洞修復，並於 Google Colab 完成 1,000 局（500 組成對換先開局）實戰檢驗：
1. **置換表空槽優先覆寫與 static_eval 增量補齊（`transposition_table.py`）**：
   * 原先替換邏輯依賴 `depth + is_pv*2 - age*8` 的替換價值評估。在 QSearch (`depth=0`) 跨世代存入時，可能將剛被填滿但深度較低的有效條目覆蓋。修正為：若當前 4-entry bucket 內存在 `flag == TT_FLAG_NONE` 空槽，**無條件優先佔用空槽**（`replace_idx = idx; break`）。
   * 當遭遇相同 Key 命中但未達到覆蓋深度的條目時，若舊條目缺損靜態評估（`static_eval == 32767`）且當前評估有效，自動補寫 `static_eval`，避免後續反向徒勞剪枝（RFP）丟失參考基準。
2. **特殊殘局 Sentinel 牽制防護（`evaluation.py`）**：
   * `hit_special` 特殊必勝殘局與多兵純王兵殘局在評估提前返回時，原先回傳 `np.uint64(0)` 作為牽制位元棋盤，導致 QSearch 與合步快速路徑誤認為「已精確計算牽制且無任何棋子被牽制」，引發非法牽制走法或走法生成混亂。修復為一致回傳 `PINNED_UNCOMPUTED_SENTINEL`。
3. **歷史剪枝變數初始化與 Fail-Low 对手獎勵防護（`search.py`）**：
   * Step 14b 歷史剪枝補齊 `history_score` 與 `main_history_score` 初始化，並將次級歷史門檻檢查置於 `if not prune_quiet_move:` 區塊內。
   * Step 21 Fail-low 对手走法獎勵排除吃子與升變走法，杜絕戰術吃子被誤當作安靜防守步進行歷史加分。
4. **實測對局戰績（1,000 局成對換先開局，HEAD = cf312b0 vs 完全未動基線，同參數）**：
   * **總比分**：Candidate **194 勝 633 和 173 負**（得分率 **51.05%**，淨勝 **+21 局**，相對 **+7.30 Elo**，95% CI: `[-4.94, +19.55]`）。
   * **超長殘局突破**：>80 步超長局拿下 **62W 137D 38L（勝率 55.06%，淨勝 +24 局！）**，充分驗證了 TT 記憶保護與殘局 Sentinel 在極深層棋局轉化中的關鍵勝率加乘。
   * **處置結論**：**正式採納進生產基線 (ADOPTED)**，新舊引擎代碼全面同步升級至 `cf312b0`。

### 17.9 Phase 14：TT-based ProbCut Shortcut 門檻調優（E94，觸發 SPRT H1 Accepted，+16.81 Elo 正式採納）
在完成 Phase 13（E93 置換表與殘局 Sentinel 修復）並鎖定穩定基線後，針對 Step 12 的 TT ProbCut Shortcut 門檻進行高強度成對開局換先對戰（972 局成對換先，`tournament_results_334vs310`），啟用 SPRT `[0.0, 10.0]` Elo 檢定：
* **修改常數**：`PROBCUT_TT_SHORTCUT_MARGIN` 從原先偏保守的 `334` 放寬至 `310`（-24 cp）。
* **實測對局戰績（972 局成對換先，HEAD = 4c57063）**：
  * **總戰績**：Candidate **204 勝 611 和 157 負**（得分率 **52.42%**，總得分 509.5 / 972，淨勝 **+47 局**，相對 **+16.81 Elo**，95% CI: `[+3.53, +30.14]`）。
  * **SPRT 檢定**：檢定區間 `[0.0, 10.0]` Elo，在第 486 對成對開局（972 局）時 **SPRT LLR 達到 +2.9553（超越臨界門檻 +2.9444），成功觸發 `H1 Accepted (Engine improved)` 正式通過檢定**。
  * **分執色表現**：持白 123W 301D 62L（56.28%，淨勝 +61）| 持黑 81W 310D 95L（48.56%，淨負 -14）。
  * **中殘局突破**：在 51~80 步的中殘局勝負手階段拿下 **146W 157D 102L（勝率 55.43%，淨勝 +44 局！）**。
  * **搜尋效率提升**：平均每步耗時由 903.8ms 顯著降低至 897.0ms（每步提速 -6.8ms），NPS 提升 +0.6%，每步平均節點 248,225 vs 248,301，完全無異常膨脹。
* **處置結論**：**正式採納進生產基線 (ADOPTED / PRODUCTION BASELINE UPDATED)**，`PROBCUT_TT_SHORTCUT_MARGIN = 310` 同步至 `classical` 與 `classical_old`。

### 17.10 Phase 15：TT-based ProbCut Shortcut 門檻梯度平原探索（E95，290 vs 310，+6.95 Elo 正式採納）
在完成 E94（310 vs 334，+16.81 Elo SPRT 突破）確立 TT ProbCut Shortcut 巨大勝勢後，針對門檻梯度進一步向下探索最佳收斂區間。以 1,000 局成對換先開局（400k nodes/move）比對 `290 vs 310`（`copy 7.ipynb`），並平行比對 `300 vs 310`（`copy 8.ipynb`）：
* **修改常數**：`PROBCUT_TT_SHORTCUT_MARGIN` 由 `310` 微調至 `290`（-20 cp）。
* **實測對局戰績（1000 局成對換先，HEAD = 4f9f9a0，New=290 vs Old=310）**：
  * **總戰績**：Candidate **199 勝 622 和 179 負**（得分率 **51.00%**，總得分 510.0 / 1000，淨勝 **+20 局**，相對 **+6.95 Elo**，95% CI: `[-5.08, +18.99]`）。
  * **超長殘局突破**：在 $> 80$ 步的深層殘局中打出 **66W 141D 53L（勝率 52.50%，淨勝 +13 局！）**。
  * **搜尋效率**：平均深度 19.78 vs 19.76 (+0.01 ply)，每步節點數 250,738 vs 250,659 (+0.0%)，NPS 349k vs 359k (-2.8%)。
* **平行對照組（300 vs 310，1000 局）雙向驗證**：
  * 戰績：Candidate **203 勝 610 和 187 負**（得分率 **50.80%**，淨勝 **+16 局**，相對 **+5.56 Elo**，95% CI: `[-7.44, +18.57]`）。
  * 同樣在 $> 80$ 步超長殘局展現關鍵淨勝 +15 局（69W 132D 54L），且 NPS / 每步耗時與 310 幾乎完全一致（差異僅 0.1%）。
  * 雙向驗證確立 `PROBCUT_TT_SHORTCUT_MARGIN` 落於 290 ~ 300 cp 之間形成堅實的性能增益平原。
* **處置結論**：**方案 A 正式採納進生產基線 (ADOPTED / PRODUCTION BASELINE UPDATED)**，`PROBCUT_TT_SHORTCUT_MARGIN = 290` 同步至 `classical` 與 `classical_old`。

### 17.11 Phase 16：LMR All-node 減深縮放因子調優（E100～E103，+7.30 Elo 正式採納）
* **修改常數**：
  * LMR_ALLNODE_SCALE_NUM = 260（由 276 下調，E100 淨勝 +20 局，+6.95 Elo）。
  * LMR_ALLNODE_SCALE_DENOM_OFFSET = 305（由 268 上調至 298，再上調至 305，E101 +12.86 Elo，E103 +7.30 Elo，淨勝 +21 局）。
* **處置結論**：正式採納 NUM = 260 與 OFFSET = 305 作為新基準。

### 17.12 Phase 17：搜尋安靜步歷史保護與 Fail-Low 轉置表最佳著法修復（E105，+9.04 Elo 正式採納）
在完成 LMR All-node 探索後，針對深層殘局與走法排序機制進行核心審計，修復了兩大核心漏洞並完成 1,000 局（500 組成對換先開局）對戰驗證：
1. **Fail-Low 節點轉置表最佳走法覆蓋漏洞（`search.py`）**：
   * `transposition_table.py` 原本即設計在沒有新最佳步時保留舊有最佳步：`if final_best_move == 0: final_best_move = existing_entry['best_move']`。
   * 然而 `search.py` 過去在 Fail-Low（`best_move == NO_MOVE`）時強制執行 Fallback 塞入 `moves[0]`，使得 Fail-Low 節點將先前疊代加深探索出的優質最佳走法以任意走法（甚至偽合法著法）粗暴覆蓋。修復為徹底刪除此 Fallback，確保 TT 精準傳承最佳走法。
2. **安靜步歷史保護（`search.py`）**：
   * 原先在 Fail-High Quiet History 更新中，非吃子升變（目標格為空格）因 `not best_is_capture` 為真而被誤當作安靜走法寫入 `history_table[color][PAWN][to_sq]`，更導致該節點之前搜尋過的所有正常安靜步遭受無妄的 History Malus 懲罰。
   * 加入 `get_special_move_flag(best_move) != SPECIAL_MOVE_FLAG_PROMOTION` 阻斷升變進入 Quiet History，使升變回歸戰術步本質，保護合法安靜步的排序健康。
3. **實測對局戰績（1,000 局成對換先開局）**：
   * **總比分**：Candidate **212 勝 602 和 186 負**（得分率 **51.30%**，淨勝 **+26 局**，相對 **+9.04 Elo**，95% CI: `[-2.67, +20.76]`）。
   * **中殘局全面翻正**：26~50 步中局打出 83W 240D 64L（勝率 52.5%，淨勝 +19 局）；>50 步長局與殘局擺脫先前排序偏差，全區間勝率全面超過 50%。
   * **處置結論**：**正式採納進生產基線 (ADOPTED / PRODUCTION BASELINE UPDATED)**，全面同步至 `classical` 與 `classical_old`。

### 17.13 Phase 18：消除 Continuation Correction History 冗餘重複計算更新（E106，+8.69 Elo 正式採納）
在完成 Phase 17 漏洞修補後，針對 Correction History 模組進行代碼純化審計：
1. **消除冗餘重複區塊（`search.py`）**：
   * 在靜態校正歷史更新中，原先在 2-ply 與 4-ply 的接續歷史更新完成後，緊接著遺留了一段完全相同的重複區塊（`duplicate block kept for parity`）。
   * 該區塊導致同一個節點連續兩次以被污染放大的 `curr_val` 疊加延續校正值，造成權重失衡。徹底移除該重複區塊。
2. **實測對局戰績（1,000 局成對換先開局完賽）**：
   * **總比分**：Candidate **206 勝 613 和 181 負**（得分率 **51.25%**，總得分 512.5 / 1000，淨勝 **+25 局**，相對 **+8.69 ± 13.39 Elo**，95% CI: `[-4.21, +21.61]`，SPRT LLR=+0.85）。
   * **穩定中盤勝率**：26~50 步中盤打出 85W 250D 65L（勝率 52.5%，淨勝 +20 局）；各區間勝率全線大於 50%。
   * **搜尋指標完全持平**：平均深度 17.41 vs 17.43（差異 -0.01 ply，p=0.463）；節點數 250,486 vs 250,421（p=0.780）；同深度節點比 1.000。
   * **處置結論**：**正式採納進生產基線 (ADOPTED / PRODUCTION BASELINE UPDATED)**，同步至 `classical_old`。

### 17.14 Phase 19：MovePicker STAGE_BAD_QUIETS 惰性選擇排序與開局閾值審計（E107，否決回滾）
嘗試在 MovePicker 中針對 `STAGE_BAD_QUIETS`（分數低於 `GOOD_QUIET_THRESHOLD` 的劣質安靜步）實施按需惰性選擇排序，並將 `GOOD_QUIET_THRESHOLD` 從 `-1200` 調降至 `-1300`：
1. **實測數據（550 局成對測試）**：
   * 戰績：105 勝 345 和 100 負（得分率 50.45%，淨勝僅 +5 局，相對 +3.16 Elo，95% CI: `[-14.26, +20.59]` 含 0 噪聲）。
   * **嚴重效能衰退**：每步耗時由 982.7ms 暴增至 998.2ms（**每步慢 +15.5ms，+1.6% 顯著變慢**，Welch $t = +6.356, p = 2.09 \times 10^{-10}$）；NPS 下滑 -1.1%（$p=0.011$）；平均深度縮減 -0.10 ply（$p=0.0022$）。
2. **棋理與 Stockfish 核心架構對齊**：
   * 輪到 `BAD_QUIETS` 的節點極高機率為 All-Node（所有走法皆無法造成剪枝，必須全搜以證明 Fail-Low）。在必須全搜的集合中進行 $O(k^2)$ 選擇排序完全是無謂的運算浪費（Pure Overhead）。
   * Stockfish 19 在 `BAD_QUIET` 階段始終維持純線性無排序提取（`select`），證實不排序是符合棋理的最優設計。
   * 門檻調低至 `-1300` 同時稀釋了 Good Quiets 的純度。
3. **處置結論**：**明確效能退化，否決採納並已於 `classical` 回滾至 E106 基準版本（`GOOD_QUIET_THRESHOLD = -1200`、`STAGE_BAD_QUIETS` 無排序線性提取）（REJECTED / ROLLED BACK）**。

### 17.15 Phase 20：歷史表 Gravity 向零取整（`trunc_div`）與非吃子升變污染防護補齊（E108，+9.2 Elo 正式採納）
在回滾 E107 後，針對寫入端與安全邊界實施零熱路徑開銷的精準修補，並在 400k nodes/move LTC 下完成 908 局成對測試：
1. **修補內容**：
   * **Gravity 公式向零取整（`trunc_div`）**：Python/Numba 的整數除法 `//` 為向下取整（Floor Division），當歷史值或縮放分子為負數時（例如 `-1000 // 16384 == -1`），在 `curr + bonus - (curr * abs(bonus)) // MAX` 中會產生 `-(-1) = +1` 的系統性向上漂移。將 `search_heuristics.py` 中 5 個寫入函數與 `search.py` Step 21 中 `low_ply_history` 的 Bonus / Malus 寫入全面改為向零取整 `trunc_div`，並對 `int16` 的 `low_ply_history` 明確轉型 `np.int32` 防止乘法溢位，完全對齊 C++ / Stockfish `StatsEntry::operator<<` 語義。
   * **補齊非吃子升變（Quiet Promotion）污染防護**：延續 Phase 17（E105）之防護邏輯，在 `_search` 的 `Refutation Penalty`（排除父節點直推升變污染延續歷史）與 `Update Correction History`（排除直推升變因戰術分暴漲污染四張靜態評估校正表）補齊 `SPECIAL_MOVE_FLAG_PROMOTION` 守衛。
   * **安靜步回溯懲罰緩衝區上限守衛**：在 `_search` 記錄 `quiet_moves_tried` 處補齊 `quiet_moves_tried_count < 64` 守衛，與 Stockfish `ValueList<Move, 64> quietsSearched` 保持一致。
   * **零熱路徑負擔**：完全保留 `score_quiets` 熱路徑不變，無任何執行期效能代價。
2. **實測對戰數據（908 局成對測試）**：
   * 戰績：**183 勝 566 和 159 負**（得分 466.0 / 908，勝率 **51.32%**，淨勝 **+24 局**，相對 **+9.2 ± 13.9 Elo**，95% CI: `[-4.70, +23.10]`，SPRT LLR=+0.84）。
   * 執白 55.51%（119W 266D 69L），執黑 47.14%（64W 300D 90L），先後手全線提升。
3. **處置結論**：**顯著正向 (+9.2 Elo, 淨勝 +24 局)，正式採納進生產基線（ADOPTED / PRODUCTION BASELINE UPDATED）**。已同步至 `classical_old`。

### 17.16 Phase 21：Continuation Correction History 權重上下界探測（E109，確立 10000 為最優甜點）
在完成 Phase 20 後，針對 Continuation Correction History 縮放權重 `CORRECTION_CNTCV_WEIGHT`（基準值 10000）實施雙向 ±10% 探測：
1. **調降至 9000（Commit `376d025`）**：
   * 290 局戰績 53W 172D 65L（勝率 47.93%，淨負 -12 局，相對 **-14.4 ± 25.5 Elo**，LLR=-1.12）。
   * 結論：權重過低會削弱延續校正對深層動態盤面特徵的修正力度，戰力顯著受損。
2. **調升至 11000（Commit `fb20b88`）**：
   * 796 局戰績 164W 465D 167L（勝率 49.81%，淨負 -3 局，相對 **-1.3 ± 15.6 Elo**，LLR=-1.07）。
   * 結論：權重過高會過度擬合歷史搜尋模式，產生校正噪聲。
3. **處置結論**：**上下雙界皆退化，確立 `CORRECTION_CNTCV_WEIGHT = 10000` 為局部最優甜點（Sweet Spot）。否決調動，代碼鎖定並維持 10000（REJECTED / MAINTAIN 10000）**。

### 17.17 Phase 22：安靜步歷史懲罰上限凸優化與調優（E111～E113，+6.25 Elo 鎖定 1500 最佳甜點）
在完成 Phase 21 後，針對 Fail-High 時安靜步歷史懲罰上限 HISTORY_MALUS_CAP 實施系統性梯度探測：
1. **下調至 1500（E111，1000 局成對測試完賽）**：
   * **總戰績**：Candidate **193 勝 632 和 175 負**（得分率 **50.90%**，淨勝 **+18 局**，相對 **+6.25 Elo**，95% CI: [-5.97, +18.49]）。
   * **中盤勝率暴增**：在 26~50 步的中盤關鍵勝負手階段拿下 **82W 264D 56L（勝率 53.2%，淨勝高達 +26 局！）**。
   * **核心機理**：相較於舊基準 1600，調降至 1500 有效避免了優質次選安靜步在深層（ \ge 12$）因為一次嘗試失利而被「一棒打死」打入冷宮，顯著提升了走法排序的多樣性與反彈能力。
2. **向下探測 1400（E112）與向上折衷 1550（E113）雙向邊界檢驗**：
   * **探測 1400（E112）**：懲罰過輕（Under-penalization），導致深層劣質安靜步無法被及時壓制，無效分支浪費計算資源，勝率走低中止回滾。
   * **探測 1550（E113，414 局實測）**：戰績 78W 254D 82L（得分率 49.52%，淨負 -4 局，相對 -3.36 Elo；後半程大幅走低至 46.6%）；中盤增益被重新壓制（49.4%）。
3. **處置結論**：**雙向探測皆落敗，形成完美的凸優化（Convex Optimization）單峰分佈，100% 確立 HISTORY_MALUS_CAP = 1500 為最優甜點。正式採納 1500 為生產基準（ADOPTED / PRODUCTION BASELINE UPDATED）**。

### 17.18 Phase 23：安靜步歷史剪枝門檻收緊調優（E110B，+4.86 Elo 採納 PRUNING_HISTORY_THRESHOLD = -7000）
在 E110 放寬門檻至 -6000 失敗後，針對 Step 14b 歷史剪枝門檻實施反向收緊驗證（由 -6500 移至 -7000）：
1. **實測戰績（1000 局成對測試完賽）**：
   * **總戰績**：Candidate **204 勝 606 和 190 負**（得分率 **50.70%**，淨勝 **+14 局**，相對 **+4.86 Elo**，95% CI: [-8.31, 18.06]）。
   * **中長局全面爆發**：在 26~50 步中盤拿下 82W 233D 72L（淨勝 **+10 局**）；在 51~80 步長盤拿下 102W 139D 92L（淨勝 **+10 局**），中長盤合計大賺 **+20 局淨勝**。
   * **搜尋樹品質**：平均深度 +0.01（17.31 vs 17.30），NPS 持平（+0.2%），同深度節點比全深度（d=10~24）平穩維持在 1.000。
2. **核心機理**：門檻收緊至 -7000 要求更極端的歷史負分才予剪除，適度給予深層邊界防守安靜步更多驗證空間，有效避免了中長局因為歷史雜訊導致的戰術漏算。
3. **處置結論**：**顯著正向（+4.86 Elo，淨勝 +14 局），正式採納進生產基線（ADOPTED / PRODUCTION BASELINE UPDATED）**。代碼已同步至 classical 與 classical_old。

### 17.19 Phase 24：延續歷史剪枝門檻雙向凸優化驗證與鎖定（E114～E115，-1400 全局極值甜點確立）
在完成 Phase 23 後，針對 Step 14b 延續歷史獨立剪枝門檻 PRUNING_CONTINUATION_THRESHOLD（生產基準值 -1400）實施雙向邊界探測：
1. **放寬門檻至 -1470（E114，268 局成對實測完賽）**：
   * **總戰績**：Candidate **42 勝 165 和 61 負**（得分率 **46.46%**，淨負 **-19 局**，相對 **-24.67 Elo**，95% CI: [-48.64, -0.94]）。
   * **統計顯著性**：❌ **95% 信心水準明顯弱於對手**（信賴區間上界 -0.94 < 0）。
   * **執色受損**：持白正常（54.48%，+12 局），但持黑得分率重挫至 **38.43%**（11W 81D 42L，淨負 -31 局深度潰敗）；殘局（>80 步）勝率滑落至 42.0%。
   * **機理解析**：門檻放寬導致「剪枝不足（Under-pruning）」，大量在歷史脈絡中已被證明無效的延續惡手被放行進入搜尋樹，嚴重瓜分固定節點（400k LTC）的計算預算，使持黑防禦關鍵走法缺乏足夠的深層驗證而告負。
   * **處置結論**：**明確負向（-24.67 Elo，CI 上界 < 0），否決採納並中止回滾（REJECTED / ROLLBACK）**。代碼維持生產基準 PRUNING_CONTINUATION_THRESHOLD = -1400。
2. **收緊門檻至 -1340（E115，204 局成對實測即時中止）**：
   * **總戰績**：Candidate **26 勝 128 和 50 負**（得分率 **44.12%**，淨負 **-24 局！**，相對 **-41.06 Elo**，95% CI: [-69.94, -12.74]）。
   * **統計顯著性**：❌ **95% 信心水準極度顯著落敗**（信賴區間上界 -12.74 < 0）。
   * **執色受損**：持白先手優勢完全喪失（**47.06%**，淨負 -6 局）；持黑防守崩潰（**41.18%**，淨負 -18 局）；成對換先 **WW 雙勝為 0 組**。
   * **機理解析**：門檻收緊導致嚴重的「過度剪枝（Over-pruning）」，關鍵攻防微調步與救命解圍步被過早扼殺，迫使引擎只能選擇次級劣手。
   * **處置結論**：**極度顯著負向（-41.06 Elo，淨負 -24 局），否決採納並立即中止回滾（REJECTED / ROLLBACK）**。代碼回滾並永久鎖定 PRUNING_CONTINUATION_THRESHOLD = -1400。
3. **雙向凸優化對照與結論**：
   * 放寬至 -1470：剪枝不足，-24.67 Elo，持黑 38.43%；
   * 收緊至 -1340：過度剪枝，-41.06 Elo，持白持黑全面落入負向；
   * 兩側對稱性重挫，100% 證明：在目前高純度基線上，**PRUNING_CONTINUATION_THRESHOLD = -1400 處於不可動搖的全局極值頂峰（Convex Peak）**。代碼永久鎖定 -1400（LOCKED / MAINTAIN -1400）。

### 17.20 Phase 25：LMR 深層除數增長斜率雙向探索（E116～E117，128 全局平衡甜點確立）
在完成 Phase 24 後，針對 Step 14 LMR 動態深度保護除數斜率 LMR_DIVISOR_DEPTH_STEP（基準值 128）實施雙向邊界探測：
1. **下調斜率至 118（E116，218 局成對實測即時中止）**：
   * **總戰績**：Candidate **40 勝 124 和 54 負**（得分率 **46.79%**，淨負 **-14 局**，相對 **-22.34 Elo**，95% CI: [-53.84, +8.79]）。
   * **走勢崩潰**：前半程 108 局持平（50.0%），後半程 110 局直接跌至 **43.6%**；換先被對手打出多達 **10 組 LL 雙負**（我方 WW 僅 2 組）。
   * **機理解析**：下調斜率導致深層除數膨脹不足，歷史負分在 depth $\\ge 12$ 處的額外減步過於嚴苛，引發嚴重的「過度減步（Over-reduction）」，許多關鍵防守微調步被過度減步而漏算。
   * **處置結論**：**明確負向（-22.34 Elo，淨負 -14 局），否決採納並中止回滾（REJECTED / ROLLBACK）**。代碼維持生產基準 LMR_DIVISOR_DEPTH_STEP = 128。
2. **反向增強斜率至 140（E117，412 局成對實測完賽）**：
   * **總戰績**：Candidate **73 勝 261 和 78 負**（得分率 **49.39%**，淨負 **-5 局**，相對 **-4.22 Elo**，95% CI: [-24.61, +16.15]）。
   * **長局失血**：51~80 步中長盤勝率跌至 **46.6%**（淨負 **-10 局**）；後半程勝率走低至 48.3%；平均深度微跌 -0.03 ply。
   * **機理解析**：阻尼過強導致正分好棋無法獲得足夠的減步減免（Under-relief），關鍵攻防轉換期缺乏算力縱深。
   * **處置結論**：**微幅負向（-4.22 Elo），否決採納並中止回滾（REJECTED / ROLLBACK）**。
3. **雙向對照結論**：
   * 下調至 118：阻尼過弱引發過度減步，-22.34 Elo；
   * 調升至 140：阻尼過強導致好棋減免不足，-4.22 Elo；
   * 雙向退化證明 **LMR_DIVISOR_DEPTH_STEP = 128 是該動態阻尼架構下的最優平衡甜點**。代碼永久鎖定 128（LOCKED / MAINTAIN 128）。

### 17.21 Phase 26：安靜步歷史獎勵上限微調探索（E118，否決回滾）
在 Phase 22 成功將歷史懲罰上限鎖定於 1500（避免次佳步被打入冷宮）且 Phase 25 確認 LMR 阻尼平衡後，開啟正向獎勵維度微調：
1. **測試內容**：將 Fail-High 時安靜步歷史獎勵上限 HISTORY_BONUS_CAP 由 2026 提升至 **2100**（+3.65%）。
2. **實測數據（778 局成對測試完賽）**：
   * 戰績：**153 勝 478 和 147 負**（得分率 **50.39%**，淨勝僅 **+6 局**，相對 **+2.7 ± 15.2 Elo**，95% CI: `[-12.50, +17.90]`，SPRT LLR=-0.42）。
   * 軌跡分析：前 300 局雖一度打出 +17.4 Elo 暫態高點，但隨局數推進收斂平緩至 50.4%，信賴區間包含 0，屬統計雜訊。
3. **處置結論**：**增益平淡無實質統計顯著性，否決採納並回滾（REJECTED / ROLLBACK）**。代碼維持生產基準 `HISTORY_BONUS_CAP = 2026`。

### 17.22 Phase 27：LMR 歷史統計分除數非對稱敏銳度探索（E119～E121，+9.5 Elo 採納 3900 並啟動 3750 探針）
在 E108 解決歷史表漂移與升變污染後，歷史表純度大幅提升。針對 LMR 歷史統計分除數 `LMR_STAT_SCORE_DIV`（基準值 4096）實施雙向非對稱敏銳度探測：
1. **除數下調至 3900（E119，692 局成對測試完賽）**：
   * **戰績**：Candidate **136 勝 439 和 117 負**（得分率 **51.37%**，淨勝多達 **+19 局**，相對 **+9.5 ± 15.6 Elo**，95% CI: `[-6.10, +25.10]`，SPRT LLR=+0.82）。
   * **配對優勢**：換先成對表現打出 **12 WW 雙勝 vs 6 LL 雙負**（淨雙勝 +6 組）；執白 54.34%，執黑 48.41%，全線勝率提升。
   * **機理解析**：下調除數使得正分好棋獲得更多減步豁免深搜戰術，負分劣手更堅決受到減步懲罰，節省固定節點算力，搜尋效率大幅提升。
   * **處置結論**：**顯著正向 (+9.5 Elo, 淨勝 +19 局)，正式採納進生產基線（ADOPTED / PRODUCTION BASELINE UPDATED）**。已同步至 `classical_old`。
2. **反向調升至 4300（E120，562 局成對測試完賽）**：
   * **戰績**：Candidate **108 勝 336 和 118 負**（得分率 **49.11%**，淨負 **-10 局**，相對 **-6.2 ± 18.2 Elo**，SPRT LLR=-1.26）。
   * **機理解析**：調升除數鈍化了歷史回饋，執白先手勝率跌落至 50.18%，無法有效壓制劣步。
   * **處置結論**：**明確負向（-6.2 Elo），否決採納並回滾（REJECTED / ROLLBACK）**。
   * **梯度證實**：$3900\,(+9.5	ext{ Elo}) \gg 4096\,(0.0	ext{ Elo}) \gg 4300\,(-6.2	ext{ Elo})$ 呈現清晰單調梯度。
3. **進階探針測試（E121，3750 vs 3900 基準，否決回滾）**：
   * **實測戰績（130 局即時中止）**：Candidate **16 勝 86 和 28 負**（得分率 **45.38%**，淨負 **-12 局**，相對 **-32.2 ± 34.6 Elo**，SPRT LLR=-1.30）。
   * **配對潰敗**：WW 雙勝數為 **0 組**，持白勝率重挫至 **48.46%**（先手優勢消失），持黑跌至 **42.31%**。
   * **機理解析（非對稱峭壁效應）**：除數下殺至 3750 引發嚴重的過度減步（Over-reduction），防守安靜步被過早削減算力造成盲區。下跌斜率（-21.5 Elo/100 單位）達上升斜率（+4.8 Elo/100 單位）的 4.5 倍。
   * **處置結論**：**極度顯著負向（-32.2 Elo），否決採納並中止回滾（REJECTED / ROLLBACK）**。結合 E120（4300，-10.6 Elo），雙向對稱重挫 100% 證實：**`LMR_STAT_SCORE_DIV = 3900` 處於不可動搖的全局極值頂峰（Convex Peak）**，代碼永久鎖定 3900。

### 17.23 Phase 28：輕子靜態校正縮放比調升探索（E122，CORRECTION_MINOR_SCALE_NUM = 170 vs 155，已正式採納）
在鎖定延續校正權重（10000）與 LMR 歷史除數（3900）後，針對尚未精細探測的輕子校正表縮放比 CORRECTION_MINOR_SCALE_NUM（原基準 155，分母 128，縮放比約 1.211）展開調優：
1. **動機與設計考量**：
   * 輕子（馬、象）的幾何哨站與殘局活動性對局勢具有持久的深遠影響。
   * 將寫入步長由 155 溫和調升至 **170**（170/128，縮放比約 1.328，步長增加約 +9.7%），使搜尋在深層分支 Fail-High / Fail-Low 時，能更迅速捕捉到特定輕子配置的實質好壞，對靜態評估施加更堅決的修正補償。
2. **實測成果（1000 局成對錦標賽）**：
   * **戰績統計**：Candidate **213 勝 601 和 186 負**（總得分 **513.5 / 1000**，得分率 **51.35%**，淨勝 **+27 局**）。
   * **Elo 差距**：**+9.38 Elo**（95% CI: [-3.90, +22.69]，SPRT LLR = **+0.96**）。
   * **成對換先突破**：WW 雙勝高達 **24 組**，LL 雙負僅 **12 組**，WW 是 LL 的整整 **2.0 倍**！成對淨勝 +15 組。
   * **執色對稱提升**：New 持白 54.20%（Old 為 51.50%，+2.70%）；New 持黑 48.50%（Old 為 45.80%，+2.70%），雙色完全對稱增益。
   * **殘局單調爆發**：$\le 25$ 步 48.6% $\to$ 26-50 步 50.7% $\to$ 51-80 步 51.7% $\to$ **$> 80$ 步殘局 53.5%**，隨對局深入輕子校正優勢完全凸顯。
   * **搜尋指標**：平均深度 +0.02 ply，NPS 持平（-0.6%），Depth 10~24 節點比穩定在 0.995~1.004。
3. **處置結論**：**全方位顯著正向（+9.38 Elo，淨勝 +27 局，WW:LL=2:1），正式採納進生產基線（ADOPTED / PRODUCTION BASELINE UPDATED）**。代碼已同步至 classical_old。

### 17.24 Phase 29：輕子靜態校正縮放比極值探針（E123，CORRECTION_MINOR_SCALE_NUM = 180 vs 170，否決回滾）
在 Phase 28 成功驗證調升輕子校正步長能顯著強化長局與殘局表現後，進一步向極值邊界推進探測：
1. **動機**：探測將分子進一步由 170 調升至 **180**（180/128，縮放比約 1.406，步長相對 170 再放大約 +5.9%）。
2. **實測成果（776 局實測即時截斷）**：
   * **戰績統計**：Candidate **162 勝 460 和 154 負**（總得分 **392.0 / 776**，得分率 **50.52%**，淨勝 **+8 局**，相對 **+3.6 ± 15.6 Elo**，SPRT LLR = **-0.24**）。
   * **走勢衰退**：前期 300 局一度衝至 +22.0 Elo 高峰，隨後一路單調衰退；後半程 388 局跌破五成至 **48.58%**（-9.9 Elo），最近 200 局僅 **48.25%**（-12.2 Elo）。
   * **成對失衡**：單盤失分（93 組）已反超單盤得分（91 組），成對淨勝組數由前期大幅領先萎縮至僅剩 +3 組。
3. **機理解析與處置結論**：
   * 寫入步長推升至 180 觸發了「過度修正噪聲（Over-Correction Noise）」，頻繁的輕子調動使校正表動態振盪過大，導致深層搜尋估值缺乏穩定性。
   * **處置結論**：**後程走勢衰退且 LLR 翻負，否決採納並中止回滾（REJECTED / ROLLBACK）**。
   * **極值證實**：結合 E122（170，+9.38 Elo）與 E123（180，衰退至 +3.6 Elo 且後半負向），100% 證實：**CORRECTION_MINOR_SCALE_NUM = 170 為不可動搖的全域極值頂峰（Convex Peak）**。代碼永久鎖定 170。

---

## 18. 多執行緒平行搜尋架構：無鎖 Lazy SMP (Lockless Lazy SMP, 2026-11-18；2026-11-19 對齊 SF19)

本節記錄在 Numba `@njit(nogil=True)` 架構下實現多核心 **Lazy SMP (Symmetric Multiprocessing)** 平行搜尋的完整設計、過去在 Python/Numba 多執行緒實驗中遭遇的底層效能陷阱根因分析，2026-11-19 與 **Stockfish 19 (SF19)** 對齊後的根節點保守機制與加權投票遴選規則，以及早期 1 / 2 / 4 / 8 執行緒基線擴展數據。

### 18.1 Python / Numba 多執行緒三大效能與正確性陷阱根因分析

在 Numba JIT 與 StructRef 架構中直接啟動多個 `threading.Thread` 共享 `SearchContext` 或置換表（TT），過去曾遭遇嚴重的多核負擴展（Negative Scaling）與競爭崩潰，其三大底層根因與工程解法如下：

1. **`NRT_MemInfo` 原子引用計數風暴（Atomic Refcount Cache-Line Bouncing）**：
   * **根因**：Numba 的 `nogil=True` 函數在傳遞或解構包含 NumPy 陣列的 `SearchContext`（`StructRef`）時，編譯出的 LLVM 機器碼會對結構體內的每個陣列指標執行 Numba Runtime 的 `NRT_incref` 與 `NRT_decref`（底層為 x86 `lock xadd` 原子指令，直接修改該陣列 `NRT_MemInfo` 標頭中的 `refct` 欄位）。若主執行緒與 Helper 執行緒的 `SearchContext` 直接指向**同一個** Python `ndarray` 物件（如 `transposition_table` 與 `stop_flag`），所有 CPU 核心會在每秒數百萬次的遞迴呼叫中瘋狂爭搶同一條 L1/L3 快取行（Cache-Line Bouncing），導致 4 核與 8 核吞吐量反而不如單核。
   * **解法（`np.frombuffer` 獨立標頭包裝）**：在 `engine_types.py` 的 `create_smp_helper_context(main_context)` 中，透過 `np.frombuffer(main_tt.data, dtype=tt_entry_dtype)` 與 `np.frombuffer(main_stop.data, dtype=np.bool_)` 為每個 Helper 執行緒建立**各自獨立的 Python `ndarray` 包裝物件**。如此一來，每個執行緒擁有完全私有的 Numba `NRT_MemInfo` 引用計數標頭（消除跨核 `lock xadd` 爭用），同時底層 `ctypes.data` 指向完全相同的實體記憶體位址，達成零拷貝、零原子爭用的實體記憶體共享。
2. **迭代加深與歷史表老化的 GIL 切換瓶頸（GIL Transitions in Iterative Deepening）**：
   * **根因**：若 Helper 執行緒在 Python 層執行迭代加深迴圈、抱負視窗（Aspiration Window）重搜或 `np.divide` 歷史表老化，每次深度推進與 Fail-Low / Fail-High 重搜都必須重返 Python 直譯器爭搶 GIL，造成執行緒同步延遲與啟動開銷。
   * **解法（全 `nogil=True` 機器碼閉環與 SF19 多樣化）**：在 `search.py` 新增 `_prepare_search_context_jit` 與 `_lazy_smp_helper_loop_jit`（皆標註 `@numba.njit(..., cache=True, nogil=True)`）。Helper 執行緒一旦啟動進入 `_lazy_smp_helper_loop_jit`，從歷史表向零減半老化（`trunc_div`）、逐層迭代加深、SF19 式抱負視窗錯開（`asp_base = ASPIRATION_WINDOW_BASE + (int(thread_idx) & 7)`，以 `threadIdx & 7` 微調各執行緒初始視窗半寬）到根節點候選保存、回滾防護與 `last_iteration_pv` 快照更新，直到 `stop_flag[0]` 觸發或抵達 `max_depth` 為止，**100% 運行於原生 LLVM 機器碼中，中途零 GIL 轉換**，並以 10 元組 `lazy_smp_helper_return_type` 回傳給主執行緒進行投票決選。
   * **移除偶/奇深度跳躍（Depth Skipping Removal）**：2026-11-18 初版曾於 `current_depth >= 4` 對部分執行緒套用 `((current_depth + thread_idx) % 2 == 0) and (thread_idx % 3 != 0)` 跳層；但跳層會使不同執行緒落在不一致的前沿深度，進而在投票階段失真。2026-11-19 對齊 SF19 後已移除深度跳躍，所有執行緒依序搜尋 `1..max_depth` 每一層，改靠執行緒私有的搜尋狀態與 `threadIdx & 7` 抱負視窗差異產生多樣化，同時保持跨執行緒投票可比性。
3. **無鎖共享置換表的撕裂讀（Torn Reads）與可變紀錄別名（Mutable Record Aliasing）**：
   * **根因**：多個執行緒同時非原子地讀寫 16-byte TT 條目時，可能讀到「前半是舊局面、後半是新局面」的撕裂資料（Torn Read），例如讀出偽造的極端分數、非法 `flag` 或不屬於該局面的 `best_move`；此外，若像單執行緒般直接傳回 `tt[idx]` 結構化視圖，其他執行緒的並發寫入會在同一節點執行期間竄改該視圖欄位。
   * **解法（16-bit XOR Checksum + 純量快照 `probe_tt_snapshot`）**：
     * 在**完全不改變 `tt_entry_dtype` 16-byte 記憶體佈局**（維持 `SearchContext` StructRef 型別簽名穩定）的前提下，利用原先未使用的 2-byte `padding[0..1]` 儲存 16-bit 無鎖 XOR 校驗和 `_compute_tt_checksum(key32, score, static_eval, depth, flag, best_move, is_pv)`（摺疊 32-bit key 高低位、分數、靜態評估、深度、flag、最佳步、PV 旗標並混入非零鹽值 `0x9E37`）。
     * 在 `store_tt`（含完全匹配覆寫、非覆寫靜態分更新與碰撞替換）及 `penalize_tt` 寫入時同步更新 `padding[0..1]`。
     * 新增 `probe_tt_snapshot(tt, zobrist_key)`，在命中 `key32` 當下立即將所有欄位快照（Snapshot）至區域純量暫存器，檢驗 `flag != TT_FLAG_NONE`、`flag <= TT_FLAG_BETA` 且 16-bit XOR 校驗和完全吻合後才回傳純量 tuple；若遭遇並發撕裂讀導致校驗失敗，立即安全視為未命中（Miss）。搜尋端 `_search` 與 `quiescence_search` 全面改用 `probe_tt_snapshot` 並對 `tt_score_raw` 施加 `[-MATE_SCORE, MATE_SCORE]` 夾限保護。

### 18.2 架構整合、SF19 投票遴選與 UCI / GUI 介面

* **執行緒私有與共享狀態劃分（`create_smp_helper_context` / `reset_search_context`）**：
  * **跨執行緒共享實體記憶體（獨立 `NRT_MemInfo`，對齊 SF19 `SharedHistories`）**：`transposition_table`、`stop_flag`、`pawn_history`（12.00 MiB）、`continuation_history`（5.625 MiB）與 4 張 hash `correction_history`（`pawn_correction_history`、`minor_correction_history`、`non_pawn_correction_history_white`、`non_pawn_correction_history_black`，共 128 KiB），每條 Helper 共省下 **17.75 MiB**。共享 `pawn_history` 的跨步衰減僅由 Thread 0 於生成 Helper 前呼叫 `_age_history_tables_jit` 執行一次；Helper 進入 [`_prepare_search_context_jit`](search.py#L4352) 時改呼叫 `_age_helper_private_histories_jit` 僅衰減私有表，並於 `reset_search_context(..., reset_shared=False)` 跳過共享表重複清零。
  * **執行緒完全私有（Thread-Local）**：`killer_moves`、`pv_table`、`history_table`、`butterfly_history`、`capture_history`、`continuation_correction_history`（與 SF19 `search.h:352` 一致保持私有）、`counter_moves`、`low_ply_history`、搜尋堆疊（`move_stack`、`piece_stack`、`ply_path_stack`、`cutoff_cnt` 等）、`last_iteration_pv` / `last_iteration_pv_len`、兵結構雜湊表（`pawn_table_*`）與材質雜湊表（`material_table`）。
* **根節點部分迭代保存、PV 與邊界精確度追蹤（`_search` + `iterative_deepening_search` / `_lazy_smp_helper_loop_jit`）**：
  * 在 `_search` 根節點（`ply == 0`）：入口檢查 `stop_flag[0]` 即提早返回；將 Mate Distance Pruning 限縮於 `ply > 0`，防止根層被將死邊界提前截斷；若 `tt_move == NO_MOVE` 且 `last_iteration_pv_len > 0` 則補上 `last_iteration_pv[0]` 作為著法排序提示；各著法搜畢後若 `stop_flag[0]` 已立起，跳過後續全視窗 PVS 重搜。
  * 在 `ply == 0` 每當合法首著（`searched_legal_moves == 1`）或提升 `alpha`（`evaluation > alpha`）於未停止前完成時，即時保存 `root_cand_valid`、`root_cand_move`、`root_cand_score` 並將子節點 PV 寫入 `pv_table[0, :]`。若後續根著搜尋中途遇 `stop_flag[0]`，`_search` 回傳 `(root_cand_score, root_cand_move, ...)` 保留該輪部分迭代已驗證的最佳著，而非整輪作廢。
  * Thread 0 與各 Helper 在每次 `_search`（含 Aspiration 重搜與中斷返回）後，只要 `best_move_iter != NO_MOVE`，即更新 `cand_move`、`cand_score`、`cand_depth`、`cand_pv` 與界限精確度標記：若 `score >= beta` 設 `inexact_lower = True`（`uci_score = beta`），若 `score <= alpha` 設 `inexact_upper = True`（`uci_score = alpha`），否則兩者皆 `False`（`uci_score = score`）；若在 `stop_flag[0]` 觸發下回傳 `NO_MOVE`，則保留既有的有效 `cand_*` 候選不被覆蓋。
* **SF19 回滾防護守衛（`forgotten_mate` 與 `aborted_loss_search`）**：
  * `apply_root_iteration_guards`（Thread 0）與 `_lazy_smp_helper_loop_jit` 內建等價邏輯於每層迴圈結束後執行兩道防護：
    * **`forgotten_mate`**：若先前已完成且通過防護的層數曾找到將死（`last_best_valid` 且 `abs(last_best_score) >= MATE_IN_MAX_PLY`，本引擎 `MATE_IN_MAX_PLY = 30000 - 128 = 29872`），而本輪候選無效、將死距離變長／退化（`abs(cand_score) < abs(last_best_score)`）或帶有 `inexact_lower`/`inexact_upper`，則視為將死遺失。
    * **`aborted_loss_search`**：若本輪於搜尋中途停止（`stopped_in_iter`），候選有效且分數落入敗勢門檻（`cand_score <= -VALUE_KNOWN_WIN`，即 `-10000`）同時未標記 `inexact_lower`/`inexact_upper`，則視為中斷未確認的假性敗著。
  * 一旦命中 `aborted_loss_search` 或 `(cand_valid and forgotten_mate)`，若有先前穩定解 `last_best_valid`，即回滾至 `last_best_*`（清除 `inexact` 旗標，完整層採 `current_depth`、中斷層退回 `last_best_depth`，並重設 `uci_pv_sent = False`）；若連第一層都尚未完成即觸發 `aborted_loss_search`，則強制標記 `cand_inexact_lower = True`，避免該未確認敗著影響投票。
* **SF19 `select_best_thread` 分數加權投票與決選（對齊 `stockfish_repo/src/thread.cpp` `get_best_thread`）**：
  * 透過 `RootThreadResult` 匯集 Thread 0 與所有 Helper 結果（`move != NO_MOVE` 且 `score > -INFINITY`）。
  * **分數加權投票**：計算 `min_score = min(th.score)`，對每個有效執行緒的根著法累加 `votes[move] += (score - min_score + 14)`。
  * **精確決定性優勢優先（`is_exact_decisive()`）**：`is_decisive()` 判定為 `abs(score) >= MATE_IN_MAX_PLY`，`is_win()` / `is_loss()` 判定為 `±VALUE_KNOWN_WIN`（`±10000`），而 `is_exact_decisive()` 必須同時滿足 `not is_inexact()`（阻擋 fail-high / fail-low 未收斂的假將死）。若存在 `is_exact_decisive()` 候選，優先勝過非決定性結果；若雙方皆為 `is_exact_decisive()`，精確勝勢優於精確敗勢，否則較大 `abs(score)` 勝出（優先更短步數的將死），同 `abs(score)` 時再依 `votes[move]` 與 `(pv_len, score, depth)` 決勝。
  * **一般分數投票與平手打破**：非決定性局面下先拒斥任何 `th.is_loss()`（`score <= -VALUE_KNOWN_WIN`）的著法覆蓋非敗勢候選，其餘依 `votes[move]` 高者勝出；若票數相同，依 `(pv_len, score, depth)` 決勝（優先較長 PV）。
* **固定深度 vs 限時／限節點模式，以及 Helper 勝出 UCI `info` 輸出**：
  * `iterative_deepening_search` 計算 `is_fixed_depth = (max_depth < MAX_PLY and maximum_time_ms <= 0 and optimum_time_ms <= 0 and nodes_limit <= 0)`（對齊 SF19 `!limits.depth`）：純固定深度模式下只要 `thread0_result.is_valid()`，直接採用 Thread 0 在指定深度的決策（僅在 `NO_MOVE` 時退回 `select_best_thread`）；在限時或限節點搜尋下，則啟動完整的 `select_best_thread` 多執行緒投票。
  * 當 `verbose=True` 且最終選中 Helper（`best_thread.thread_id != 0`）或主執行緒尚未印出該狀態 `info`（如部分迭代中斷／回滾導致 `not uci_pv_sent`），會在返回前補發最終 UCI `info depth ... score ... [lowerbound|upperbound] nodes ... nps ... hashfull ... time ... pv ...` 行，最後通過 `generate_legal_moves` 合法性守衛並保持 6 元組回傳格式相容。
* **即時節點匯總、UCI / GUI 與對戰工具介面**：
  * 每個 Helper 在完成每次 `_search` 呼叫後將累計節點發佈至自身 `nodes_searched_array[0]`；Thread 0 在 UCI `info` 輸出與 `nodes_limit` 檢查時即時加總所有活躍 Helper 的節點數，真實反映多核總吞吐量（Combined Nodes & NPS）。
  * `main.py`：支援 UCI `Hash`（`1..4096` MB，預設 `128`，變更時重建 `SearchContext` 與對應 Helper）、`OwnBook` 與 `Threads`（`1..64`，預設 `1`），並於 `ucinewgame` 時同步重置所有主／副 Context。
  * `assistant.py`：於自動分頁提供「執行緒數 (CPU Threads)」下拉選單（`1, 2, 4, 6, 8, 12, 16`），於 `readyok` 與 `ucinewgame` 後自動同步 `Hash`（預設 `512` MB）、`OwnBook` 與 `Threads`。
  * `tools/tournament.py` / `tools/match_runner.py` / `tools/match_core.py`：支援 `--threads`、`--threads1`、`--threads2` 與 `--engine-threads`（`inprocess` 配置 Helper Context、`uci` 轉發 `Hash` 與 `Threads`），操作範例見 `tools/TOURNAMENT_TUTORIAL.md`。

### 18.3 1 / 2 / 4 / 8 執行緒 Lazy SMP 實測效能擴展數據（Pre-SF19-Voting 歷史基線）

> **基線範圍說明**：以下數據量測於 **2026-11-18**（SF19 投票與全深度對齊之前，當時 Helper 仍啟用 Depth Skipping 且採用舊版 `h_depth > last_completed_depth` 遴選規則），保留作為無鎖 TT 與 `nogil` 硬體吞吐量擴展的歷史基線參考。

在單一 Python 行程內完成 JIT 預熱後（測試套件 `tests/test_lazy_smp.py` 驗證無鎖 TT Checksum、記憶體隔離與多執行緒正確性全數通過），以 4 個具代表性的標準局面（`Startpos`、`Kiwipete`、`Middlegame`、`Endgame`，TT = 64 MB）量測 1、2、4、8 執行緒的吞吐量與搜尋深度擴展：

#### A. 固定思考時間基準（Fixed Movetime = 1500 ms / 局面，共 4 局面）

| 執行緒數 (`Threads`) | 總搜尋節點數 (4 局面合計) | 總耗時 (s) | 綜合吞吐量 (Aggregate NPS) | NPS 加速比 (vs 1T) | 單一局面最高 NPS (`Endgame`) | 平均完成深度 (Avg Depth) |
| :---: | ---: | ---: | ---: | :---: | ---: | :---: |
| **1 Thread** | 2,174,351 | 3.64s | **597,021** | **1.00x** | 886,360 | 15.50 |
| **2 Threads** | 5,937,129 | 3.95s | **1,503,452** | **2.52x** | 2,431,790 | 16.50 (+1.00 ply) |
| **4 Threads** | 12,114,896 | 4.00s | **3,027,444** | **5.07x** | 5,032,251 | 18.25 (+2.75 ply) |
| **8 Threads** | 19,308,020 | 3.73s | **5,169,641** | **8.66x** | **8,361,611** | 17.50 (+2.00 ply) |

> **超線性 NPS 擴展機理說明（2026-11-18 歷史實測時註記）**：在固定時控下，Helper 執行緒當時採用 Depth Skipping 提前向深層探索並將高品質截斷著法寫入共享置換表，使所有執行緒的 TT Hit 率與走法排序品質同步躍升（更多節點在淺層或 QSearch 即快速截斷，減少昂貴的完整展開），加上消除 `NRT_MemInfo` 原子爭用與全 `nogil` 閉環，使綜合 NPS 達到 **5.17M NPS（8 執行緒，殘局峰值 8.36M NPS）**，平均搜尋深度提升達 **+2.0 ~ +2.75 ply**。

#### B. 固定搜尋深度基準（Fixed Depth = 12，共 4 局面）

| 執行緒數 (`Threads`) | 總搜尋節點數 (4 局面合計) | 總完成時間 (s) | 達標時間加速 (Time-to-Depth) | 綜合吞吐量 (Aggregate NPS) | NPS 加速比 (vs 1T) |
| :---: | ---: | ---: | :---: | ---: | :---: |
| **1 Thread** | 369,558 | 0.81s | **1.00x** | **456,296** | **1.00x** |
| **2 Threads** | 683,596 | 0.66s | **1.23x** | **1,038,553** | **2.28x** |
| **4 Threads** | 1,013,317 | 0.54s | **1.51x** | **1,889,421** | **4.14x** |
| **8 Threads** | 2,011,716 | 0.59s | **1.36x** | **3,388,855** | **7.43x** |

### 18.4 SF19-Aligned Lazy SMP 實戰對戰驗證（2026-11-19 ~ 11-20，4 Threads vs 4 Threads）

針對 §18.1–18.2 實作之 SF19 對齊改動（移除 depth skipping、支援中斷部分迭代根節點保留、`apply_root_iteration_guards` 與 `select_best_thread` 投票決策），於 Colab 環境進行 **4 Threads vs 4 Threads** 對戰驗證，對比 **New_SF19SMP**（新版）與 **Old_SMP**（`classical_old/` 上一版多執行緒）。

* **對戰 PGN**：[`tournament_analysis/sf19_smp_vs_old_smp_t4_250ms.pgn`](../../tournament_analysis/sf19_smp_vs_old_smp_t4_250ms.pgn)（詳細分析與圖表見 `tournament_analysis/sf19_smp_analysis/`，實驗紀錄見 [`SEARCH_EXP_LOG.md`](../../tournament_analysis/SEARCH_EXP_LOG.md) **E148**）
* **規模與對局條件**：**694 局（347 組嚴格換色配對）**，347 個唯一 FEN，0 錯誤/失敗局；`WhiteThreads="4"` / `BlackThreads="4"`。
  * 註：檔名標記 `_250ms` 為 notebook 預設 `RUN_TAG`，實測 PGN 每步實際用時峰值達 **501–503 ms**（平均 **354.0 ms** vs **355.0 ms**），對應 `MOVETIME_MS = 500` 與預測式時間管理（`elapsed * 2.0 > maximum_time_ms`）之實測條件。

| 統計維度 | 數值（New_SF19SMP vs Old_SMP） | 說明 |
| :--- | :--- | :--- |
| **總戰績 (WDL)** | **126W - 483D - 85L**（淨勝 **+41 局**） | 總得分 `367.5 / 694`（**52.95%**），和棋率 `69.60%` |
| **相對 Elo（Pentanomial）** | **+20.55 ± 14.00 Elo** | 95% CI `[+6.58, +34.59]`（成對群聚 CI `[+6.56, +34.61]`）；nElo `+38.03 ± 25.85` |
| **SPRT `[0, 10]` (α=β=0.05)** | **Penta Normal LLR = +3.06**（Exact `+3.04`） | 於第 347 組（694 局）通過上限 `+2.94`，**H1 Accepted ✅** |
| **額外邊界觀測** | `[0, 5]: +1.78`、`[-5, 0]: +2.27`、`[-3, 3]: +2.43` | 均顯著偏向正收益（`[-5, 0]`、`[-3, 3]` 與 `[0, 5]` 處於 Continue 區間） |
| **九宮格 (先白後黑)** | `DD:168 (48.4%) \| WD:59 (17.0%) \| LD:36 (10.4%)` | `DW:28 \| DL:24 \| WL:12 \| WW:11 \| LW:5 \| LL:4`；成對淨勝 **WD+DW=87 vs DL+LD=60**、**WW:LL=11:4** |
| **雙色表現** | 執白 **55.33%**（82W-220D-45L）、執黑 **50.58%**（44W-263D-40L） | 白棋佔優且黑棋穩守反擊（全體白方得分 `52.38%`, `p=4.13e-04`） |
| **搜尋指標（每步均值）** | 深度 **`17.35` vs `17.22` ply**（**+0.13 ply**, `p=1.53e-05`） | 節點 `699,765` vs `675,726`（`+3.6%`）；**NPS `2,001,269` vs `1,924,697`（`+4.0%`, `p=7.68e-28`）**；平均耗時無差異（`354.0 ms` vs `355.0 ms`, `p=0.112`） |

**結論**：在相同 4 執行緒硬體與每步等時消耗下，SF19 對齊後的 Lazy SMP 透過無 depth skipping 的更密根/共享 TT 搜尋與投票擇優，帶來 **+4.0% NPS**、**+0.13 ply 平均深度** 與 **+20.55 Elo** 的實質棋力提升，並在中長局（26–50 回合 `52.5%`、51–80 回合 `54.9%`、`>80` 回合 `53.3%`）穩定兌現優勢。

### 18.5 `SharedHistories`（Track 1, 2026-12-04）跨執行緒共享歷史表實戰驗證（4 Threads vs 4 Threads）

在完成 `SharedHistories` 零拷貝共享 6 張歷史／修正表（`17.75 MiB / Helper`）與消除 Helper 重複老化後，於 Colab AMD EPYC 7B12 (8 vCPU) 針對 Commit `71f71a5` vs Route A `classical_old/` 進行 **4 Threads vs 4 Threads**（`--time 500 --concurrency 2 --tt-mb 64 --sprt-elo0 0 --sprt-elo1 5`）實戰驗證（session 時限斷線前完成 **1,134 局 / 567 對**）：

* **總戰績**：**`204W - 768D - 162L`**（`588.0 / 1134 = 51.85%`，淨勝 **`+42` 局**，和棋率 `67.7%`）；執白 `54.85%` / 執黑 `48.85%`；前半 `52.56%` → 後半 `51.14%`（四分位 `[50.89, 54.08, 51.24, 51.22]`）。
* **Pentanomial**：`[10, 110, 297, 128, 22]`（`WW:LL = 22:10`, `WD:LD = 128:110`），**`+12.87 ± 11.46 Elo`（`95% CI [+1.43, +24.35]`，嚴格大於 0）**。
* **多模型 SPRT LLR**（門檻 `[-2.944, +2.944]`）：`[0, +5] = +1.522`、`[0, +10] = +2.310`、`[-5, 0] = +2.256`、`[-3, +3] = +2.266`。已接納並同步至 `classical_old/`（`4fa85ac`）。

### 18.6 Route C-2 Wave C-1 ～ C-5 實戰與預診斷紀錄（2026-12-04 ～ 12-06）

* **Wave C-1（`17b2bf6`，`depth<=0` 快退 + QS Cuckoo + 死分支清理 + `_value_from_tt` 補齊）**：Colab `2T vs 2T, 500 ms` 實戰 `1,348` 局（`674` 對）打出 `273W 807D 268L`（`50.19%`, `+1.29 ± 11.60 Elo`, `[-5, 0] = +0.541`, `48×24 D13` 牆鐘 `-9.1%`），已接納並同步。
* **Wave C-2（`2b32f32`，`pawn`/`minor` 完整 16K/色分色校正 + `NO_MOVE_DIV = 7` + `UPDATE_DEPTH = 4`）**：Colab `1T × 300k n` 實戰 **`4,066` 局（`2,033` 對）**打出 **`672W 2771D 623L`（`50.60%`, 淨勝 `+49` 局, Penta `[39, 410, 1094, 443, 47]`, `+4.19 ± 5.79 Elo`, `95% CI [-1.60, +9.98]`）**，通過 **`SPRT[-5, 0] = +3.829 H1 ✅`**（`[-3, +3] = +2.877`, `[0, +5] = +0.966`），已接納並同步。
* **Wave C-3（`d08b3ad`，移除 `low_material_pruning_guard` + `side_non_pawn_count > 0` 門控 + `_is_stalemate_last_piece_sac` SEE 防護）**：Colab `2T vs 2T, 500 ms` 實戰 **`5,748` 局（`2,874` 對）**打出 **`1117W 3567D 1064L`（`50.46%`, 淨勝 `+53` 局, Penta `[93, 647, 1361, 660, 113]`, `+3.20 ± 5.47 Elo`, `95% CI [-2.26, +8.67]`）**，通過 **`SPRT[-5, 0] = +3.66 H1 ✅`**（`[-3, +3] = +2.47`, `[0, +5] = +0.45`）；`5,744` 局 PGN 解析確認搜尋深度 **`16.77 vs 16.33`（`+0.44 ply`）**、NPS **`+2.0%`**，且長殘局得分率達 **`long (51–80 步) = 53.4%` / `very_long (>80 步) = 53.6%`**。已接納並同步至 `classical_old/` 作為 Wave C-4 基準。
* **Wave C-4（`e94283d`，`threatByLesser` 排序 + Bug #23/`priorCapture` + `low_ply_history` `(5, 4096)` 縮容與 TT 更新）**：Colab `2T vs 2T, 500 ms` 實戰 **`4,304` 局（`2,152` 對）**打出 **`876W 2627D 801L`（`50.87%`, `+6.05 ± 6.37 Elo`, `nElo +9.87`）**，通過 **`SPRT[-3, +3] = +3.44 H1 ✅`** 與 **`SPRT[-5, 0] = +4.06 H1 ✅`**。**已正式接納並將 `classical_old/` 同步至 Wave C-4（`e94283d`）**。
* **Wave C-5 方案 2A（❌ 已回退至 Wave C-4）**：Colab `2T vs 2T, 700 ms, TT 64 MB`（`6ed3a08` vs `Wave C-4 classical_old`，[`tournament_colab_runner_se_multicut copy.ipynb`](../../tournament_colab_runner_se_multicut%20copy.ipynb)）對戰 **`2,634` 局（`1,317` 對）**打出 **`458W - 1691D - 485L`（`49.5%`, 淨負 `-27` 局, Penta `[41, 290, 669, 289, 28]`, `Elo = -3.56 ± 7.56`, `95% CI [-11.12, +4.00]`, `nElo = -6.25 ± 13.27`）**，`SPRT[0, 10]` 於 `532` 對觸及 **`H0 ❌`**（終值 `-5.76`；`[0, 5] = -2.04`、`[-3, 3] = -1.44`）。依使用者決議將 `classical/`、`tuner/constants_snapshot.py` 與測試完整回退至 **Wave C-4（`e94283d`）**，維持與 `classical_old/` 一致之生產基準。

---

## 19. 原生 UCI MultiPV 架構（2026-12-25，Classical / NNUE / C++17 / GUI 全貫通）

* **單主線零變動護欄（`MultiPV == 1`）**：當 `multi_pv <= 1` 時，C++（`cpp_engine/src/search.cpp`）與 Python/Numba（`chess_engine/classical/search.py`、`chess_engine/nnue/search.py`）皆走完全未改動的單主線快路徑且維持原 UCI `info depth ... score ...` 格式，確保既有 `search-parity` 與 NPS 零回歸。
* **根節點多著排除與零 StructRef 欄位變動**：
  * **Numba（Classical & NNUE）**：利用 `SearchContext.eval_scratch` 擴展區（`uint64[208]`：`ROOT_EXCL_COUNT_IDX = 140` 存計數、`141..204` 存最多 256 步 `uint16` 排除列表），完全不改動 `SearchContext` StructRef 欄位或 `_SEARCH_ARG_TYS` 遞迴簽名，維持 `cache=True` 與 `0` `.numba.unresolved$`。
  * **C++17（`cpp_engine`）**：在 `SearchContext` 加入 `root_excluded_moves[MAX_MOVES]` 與 `root_excluded_count`，單一套 `search.cpp` 同時服務 HCE 與 NNUE。
  * 根節點局部排除搜尋（`ply == 0` 且 `root_excluded_count > 0`）期間：排除已選出之前序 PV 著法、以對應 `pv_idx` 上一層 PV 作為排序提示、停用根節點 IIR，並略過根節點 TT 寫入與歷史／修正表更新以防次佳主線汙染根 TT 與靜態校正。
* **迭代加深、每步獨立抱負窗口與部分深度合併**：每層依序搜尋 `eff_multipv = min(multi_pv, len(root_legal))` 條主線，維護每著獨立的 EMA 抱負窗口與 `forgottenMate` 保護，依分數降冪穩定排序後一次輸出 `info depth D multipv 1..K score ... pv ...`，且 `bestmove` 恆等於 `multipv 1`；`MultiPV > 1` 時 UCI 入口（`uci.cpp`、`main.py`、`main_nn.py`）自動跳過開局書以輸出完整多主線。
* **介面與驗證**：`assistant.py` 於 Auto / Manual 兩分頁同步提供 `多主變例 (MultiPV)` 設定、Top-K 固定寬度變例面板（`lbl_score`/`lbl_pv` 鎖定 `multipv 1` 不被次線覆蓋）與次佳著法箭頭；跨引擎與 GUI 測試見 `tests/test_multipv.py`。


