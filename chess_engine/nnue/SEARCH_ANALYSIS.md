# NNUE 搜尋演算法分析：理念、意義、細節與方法論

> **2026-12 更新**：[`chess_engine/nnue/search.py`](search.py) 已全面同步並獨立快照自 `chess_engine/classical/search.py`（Wave 1–6 PVS / QS / 無鎖 Lazy SMP / zero-NRT raw pointer / 原生 UCI `MultiPV` 1..256，`nnue_*` LLVM 符號隔離），並於 5 處遞迴走步／空著點接入 **SCReLU 懶更新累加器**（詳見 [ARCHITECTURE.md](ARCHITECTURE.md) 與 [古典搜尋算法分析](../classical/SEARCH_ANALYSIS.md) §19）。

本文件保留 NNUE 搜尋框架核心概念導覽：

**核心檔案：**
*   [search.py](search.py)：核心搜尋邏輯（迭代加深、PVS、靜態搜尋、Lazy SMP、懶更新累加器掛勾）。
*   [nnue_net.py](nnue_net.py) / [nnue_simd.py](nnue_simd.py)：SCReLU 量化前向與 `llvmlite.ir` SIMD 核心。
*   [constants.py](constants.py)：調優參數、剪枝邊界與權重。
*   [transposition_table.py](transposition_table.py)：置換表（哈希表）的實現。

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
    *   引入**增益剪枝 (Delta Pruning)**：如果當前評估極差，即使吃掉對手最大的子（如后）也無法挽回，則直接剪枝。
    *   引入**SEE 剪枝 (SEE Pruning)**：在靜態搜尋中直接剪除不划算的吃子移動 (SEE < 0) 以節省時間。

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
5.  **歷史啟發 (History Heuristic)**：按歷史成功率（引起截斷的頻率相對於深度）排序的安靜移動。
    *   使用「重力公式」衰減舊歷史並限制最大範圍：`history += bonus - history * abs(bonus) / MAX_HISTORY`。

---

## 4. 剪枝與歸約 (Pruning and Reductions)

引擎實現了一套激進的剪枝技術來減少搜尋空間。

### 4.1 空著剪枝 (Null Move Pruning, NMP)
*   **理念**：如果我們跳過自己的一步棋（下空著），而對手**仍然**無法將局面評分提升到 Beta 以上，說明我們佔據了巨大的優勢，可以直接進行截斷。
*   **邏輯**：
    *   條件：`static_eval >= beta` 且 `depth >= 3`。
    *   操作：以降低的深度進行搜尋。
    *   驗證：如果返回分數 `>= beta`，則直接返回 Beta（截斷）。
    *   **安全性**：被將軍時或殘局中不套用（以防雙向無子限制 zugzwang 危害）。

### 4.2 反向徒勞剪枝 (Reverse Futility Pruning, RFP) / 靜態空著剪枝
*   **理念**：如果靜態評估值非常高，以至於減去一個很大的安全邊界後依然高於 Beta，我們可以直接進行截斷。
*   **邏輯**：
    *   適用於 `depth <= 2`。
    *   條件：`static_eval - margin >= beta`。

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
*   **邏輯**：
    *   條件：已嘗試的安靜移動數超過特定深度的閾值。
    *   操作：直接忽略該節點剩餘的所有安靜移動。

### 4.6 概率剪枝 (ProbCut)
*   **理念**：空著剪枝的概率版。使用一個更寬的窗口和較淺的深度進行搜尋，以預測當前移動是否極有可能引發強烈的截斷。

### 4.7 晚期移動歸約 (Late Move Reduction, LMR)
*   **理念**：對於排序靠後（可能較差）的移動，以降低的深度進行搜尋。
*   **邏輯**：
    *   條件：`depth >= 3`，移動是安靜移動，且移動索引較大。
    *   歸約：基於 precomputed LMR 表格查表。
    *   調整：受歷史分數調節（歷史表現好的移動減少歸約，表現差的增加歸約）。
    *   例外：給予將軍、升變等強迫性移動通常不進行歸約。

### 4.8 單一擴展 (Singular Extensions, SE)
*   **理念**：如果 TT 移動顯著好於其他所有候選移動（單一優勢），則將該節點的搜尋深度擴展 1 層，以確保計算精準度。

### 4.9 內部迭代加深 (Internal Iterative Deepening, IID)
*   **理念**：如果當前節點沒有 TT 移動（例如是新節點），則先以較淺的深度搜尋該節點，以獲得一個合適的移動進行排序，再進行完整搜尋。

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

## 8. 動態搜尋開關與 UCI 整合 (Dynamic Search Context & UCI Integration)

為了支援搜尋演算法的動態調參及自動化測試，NNUE 版本的搜尋模組（`chess_engine/nnue/search.py`）引入了動態布林開關整合。

*   **理念**：傳統 JIT 編譯中，採用全域常數（如 `constants.py` 中的 `ENABLE_*`）作為剪枝開關會導致修改時需重新編譯 JIT 核心。藉由將這些剪枝開關（如 NMP, RFP, LMR, ProbCut 等）作為屬性整合進 `@jitclass` 的 `SearchContext`，可在不重新編譯的情況下由外部動態控制。
*   **運作機制**：當透過 UCI `setoption` 指令設定搜尋選項時，`main_nn.py` 會將其記錄於配置中，並在啟動搜尋（`go` 指令）時寫入到 `SearchContext` 實例的對應欄位，從而在維持極限 JIT 效能的同時支援執行期即時調參。

---

## 9. 分析與結論

Antares 引擎的搜尋算法架構現代且完備，包含了當今最先進的剪枝和歸約啟發式方法。通過 Numba (JIT) 進行底層編譯後，搜尋邏輯在 Python 環境中能展現出極佳的每秒搜尋節點數 (NPS)。
