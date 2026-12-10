# HCE 西洋棋引擎診斷系統實作規格書（AI Agent 開發藍圖）

> **適用對象**：採用手工評估函數（Handcrafted Evaluation, HCE）與 Alpha-Beta / PVS 搜尋架構的西洋棋引擎。
> **理論依據**：借鑑 [Sandmann et al. (2026)](https://openreview.net/pdf/3d7bd99da8b19e9f8cb6bf428e7d3fb11e27b39a.pdf) 提出的「政策概念偏好（Policy Concept Preferences）」與「被遺忘的謎題（Forgotten Puzzles）」診斷方法論，將原本用於剖析神經網路的「X 光片」移植為 HCE 引擎的**搜尋－評估一致性與風格偏移診斷系統**。

## 1. 系統核心目標

對局勝率（`cutechess-cli` Elo）只給出總分，無法定位敗因究竟來自**評估函數失衡**，還是**搜尋剪枝誤傷（例如 LMR / NMP / Futility / LMP 過度修剪關鍵戰術或通路兵推進）**。

本系統透過五個模組，完成以下自動化診斷：
1. **概念偏好雷達（Concept Preferences）**：量測引擎在搜尋後選擇的走法，相較於純靜態評估（Depth 1）及基準引擎（如 Stockfish），在各 HCE 棋理維度上的期望變化量 $\Delta c$。
2. **深度軌跡與「被遺忘解法」偵測（Depth Lens & Forgotten Solutions）**：掃描各搜尋深度 $D \in \{1, 2, 4, 6, 8, \dots\}$ 的排名變化，抓出「淺層已找到正解、深層卻被剪枝或降深覆蓋」的局面，並精確記錄觸發覆蓋的搜尋條件。
3. **跨引擎對齊分析（Reference Oracle Alignment）**：對比自研引擎與基準引擎在相同盤面下的概念偏好差異，直接指出權重過高或過低的評估分項。

## 2. 系統架構與實作模組

建議在專案下建立獨立目錄 `diagnostics/`（確保診斷程式碼與實戰搜尋熱路徑完全隔離，關閉時零效能損耗，且不影響常規 `bench` 節點簽名）：

```text
diagnostics/
├── eval_breakdown.py      # 模組一：HCE 分項拆解與視角正規化
├── policy_extractor.py    # 模組二：MultiPV 分數轉機率分佈 (Softmax / Argmax)
├── concept_analyzer.py    # 模組三：概念期望變化量 Δc 與深度軌跡計算
├── forgotten_detector.py  # 模組四：淺層算對但深層遺忘的剪枝審計器
└── run_diagnostics.py     # 模組五：基準測試管線與報告產生器 (JSON + Markdown)
```

---

## 3. 各模組詳細規格與數學定義

### 模組一：`eval_breakdown`（HCE 概念分項拆解器）

將引擎現有的 `evaluate(pos)` 封裝或新增一個只讀模式 `evaluate_breakdown(pos) -> dict[str, float]`，回傳各評估分項的**厘兵（centipawns, cp）數值**。

#### 必要輸出概念欄位（標準化鍵名）
建議拆分為以下可解釋維度（依引擎現有 HCE 實作對應映射，包含 `mg` 中局、`eg` 殘局與 `ph` 階段插值後總分）：

| 概念鍵名 (`concept`) | 定義與涵蓋特徵 | 備註 |
| :--- | :--- | :--- |
| `material` | 基礎子力總和差異 | 判斷是否過度貪吃或過度輕視子力 |
| `imbalance` | 子力不平衡（如雙象、異色象、象馬比） | 區分結構性子力偏好 |
| `pst` | 位置價值表（Piece-Square Tables）差異 | 檢視中心控制與位置先驗 |
| `pawns` | 兵型結構（孤兵、疊兵、落後兵、兵鏈） | 檢查結構性弱點敏感度 |
| `passed_pawns` | 通路兵獎勵與國王距離係數 | 診斷殘局「通路兵退縮症」關鍵指標 |
| `mobility` | 安全機動性（Safe Mobility）分數 | 檢驗引擎是否過度偏好空間與活躍度 |
| `king_safety_mine` | 己方國王安全度（兵盾、威脅扣分） | **核心安全指標**：負值代表己王危險 |
| `king_safety_opp` | 敵方國王安全度（從己方視角，正值代表敵王更脆弱） | **核心進攻指標**：正值代表積極攻王 |
| `threats_mine` | 我方製造的懸子、兵攻重子與叉擊威脅 | 主動製造戰術張力 |
| `threats_opp` | 消除敵方威脅的程度（正值代表敵方威脅降低） | **核心保守指標** |
| `space` | 中心與前場空間控制 | 中局空間壓迫評估 |
| `total` | 上述所有分項加總後的最終靜態評估 | 須嚴格等於標準 `evaluate(pos)` |

#### 強制規格：視角正規化（Perspective Normalization）
計算 $\Delta c_m$ 時最常見的致命 Bug 是正負號反轉。當局面 $s$ 輪到玩家 $p$ 走棋，執行走法 $m$ 進入局面 $s'$（此時輪到對手 $\neg p$ 走棋）：
* 所有概念函數 $c_p(\cdot)$ **必須永遠以原行棋方 $p$ 的視角輸出**（正值永遠代表對 $p$ 有利）。
* 實作轉換規則：
  * **差值型概念**（`material`, `pawns`, `total` 等）：若原 `evaluate` 回傳「輪到走棋方視角」，則 $s'$ 評估後必須乘以 `-1` 轉回 $p$ 視角；若回傳「白方視角」，當 $p = \text{Black}$ 時對 $s$ 與 $s'$ 同時乘以 `-1`。
  * **陣營獨立型概念**（`king_safety_mine/opp`, `threats_mine/opp`）：執行走法 $m$ 後，$s'$ 中的 `Mine` 與 `Opponent` 標籤必須對調，才能與 $s$ 對齊！
* 單步概念變化量公式：
  $$\Delta c_m = c_p(s') - c_p(s)$$

---

### 模組二：`policy_extractor`（Alpha-Beta 搜尋政策提取器）

神網路天然輸出走法機率 $\pi(m)$，而 Alpha-Beta 引擎輸出的是厘兵分數 $v_D(m)$。為對齊診斷數學框架，須透過 **MultiPV** 提取根節點分數並轉換為機率分佈：

1. **提取候選走法分數**：在目標深度 $D$ 下執行 `MultiPV = K`（建議測試集掃描用 $K = 5$ 或 $K = 8$；小規模深層診斷可設為所有合法走法數）。
2. **Softmax 機率轉換（連續偏好分佈）**：
   設定溫度超參數 $T$（預設建議 $T = 50\text{ cp}$，對應約 0.5 個兵的敏感度；同時提供 $T \to 0$ 的 **Hard Argmax** 模式只取最佳步）：
   $$\pi_D(m_i) = \frac{\exp\big((v_D(m_i) - v_{\max}) / T\big)}{\sum_{j=1}^{K} \exp\big((v_D(m_j) - v_{\max}) / T\big)}$$
   （減去 $v_{\max}$ 防止數值溢位；若遇將死分數 `MATE_SCORE`，夾斷至合理極值如 $\pm 2000\text{ cp}$ 以避免單一殺棋完全壓垮統計平均）。
3. **Depth 1 基準線（純 HCE 直覺）**：
   設定 $D = 1$（或關閉所有剪枝僅跑 1-ply + Q-Search）作為「無深層搜尋下的純評估偏好」基準線 $\pi_1(m)$。

---

### 模組三：`concept_analyzer`（概念期望變化量與深度偏移分析）

在測試盤面集合 $\mathcal{D}$ 上，對每個深度 $D \in \{1, 2, 4, 6, 8, 10\}$ 計算每項概念的期望變化量：

$$\Delta c_D(s) = \sum_{m \in \text{Top-}K(s)} \pi_D(m) \cdot \Delta c_m$$

彙總全資料集平均值 $\overline{\Delta c}_D$ 與 95% 信賴區間（$t$-distribution 或 Bootstrap），重點計算兩個診斷指標：

1. **搜尋－評估偏移量（Search-Eval Shift）**：
   $$\text{Shift}_D(c) = \overline{\Delta c}_D - \overline{\Delta c}_1$$
   * **解讀範例**：若 `passed_pawns` 在 $D=1$ 為 `+12 cp`，但在 $D=8$ 跌至 `+3 cp`（$\text{Shift} = -9\text{ cp}$），代表深層搜尋（極可能是 LMR 或 Futility 對非吃子安靜兵步過度削減）壓抑了評估函數原本看好的通路兵推進！
   * 若 `king_safety_mine` 與 `threats_opp` 在深層急遽升高，而 `threats_mine` 下降，代表搜尋樹出現類似 Lc0 論文中的**過度保守傾向**。
2. **與基準引擎（Oracle）的對齊差距**：
   在相同盤面集上用 Stockfish（開啟 `MultiPV=5`）產出參考走法分佈 $\pi_{\text{SF}}(m)$，帶入**你自己的 HCE 量尺**計算 $\overline{\Delta c}_{\text{SF}}$，得出偏差值：
   $$\text{Bias}(c) = \overline{\Delta c}_{\text{Engine}} - \overline{\Delta c}_{\text{SF}}$$
   * 若你的引擎 `king_safety_mine` 顯著高於 Stockfish 走法所對應的數值，同時總勝率較低，即可確診「己王安全權重過高或過度避險」。

---

### 模組四：`forgotten_detector`（被遺忘解法與搜尋剪枝審計器）

直接將 Sandmann et al. (2026) 的 **Forgotten Puzzles** 移植為 Alpha-Beta 搜尋除錯利器：

1. **資料集條件**：載入帶有標準正解 $m^*$ 的 EPD / Lichess 戰術與殘局題庫（建議依類型分組：棄子殺棋、戰術吃子、安靜過渡步、殘局通路兵）。
2. **「被遺忘解法」判定標準**：
   對每一題依序跑 $D \in \{1, 2, 4, 6, 8, 10\}$：
   * 若 $m^*$ 在某個較淺深度 $d < D_{\max}$ 曾排在第一名（或與第一名差距 $< 15\text{ cp}$），但在最終深度 $D_{\max}$ 卻**掉出第一名**，即標記為 `Forgotten Solution`。
3. **搜尋樹事件掛鉤（Pruning Trace Hook）**：
   僅在診斷模式下啟用一個輕量級的 `RootMoveTrace` 記錄器，當偵測到 `Forgotten Solution` 時，回溯在 $D_{\max}$ 根節點及其子節點搜尋 $m^*$ 的過程，自動記錄以下關鍵事件：
   * `lmr_reduction`：$m^*$ 在根節點或 PV 第 2 層被 LMR 削減了幾層？
   * `move_picker_rank`：$m^*$ 在走法排序中的初始順位（是否因 History 分數過低被排在末端？）。
   * `pruned_reason`：是否在子節點觸發了 NMP 截斷、RFP（逆向無用剪枝）、Futility Pruning、LMP 或 SEE 負交換過濾？
   * `move_category`：自動標記 $m^*$ 屬於 `Sacrifice`（走完後子力下降）、`Check`、`Capture`、`PassedPawnPush` 或 `Quiet`。

---

### 模組五：`run_diagnostics`（盤面分層與報告輸出管線）

#### 建議測試資料集分層（約 1,000 – 2,000 盤面即可快速收斂）
* `tactical_sacrifices`（300–500 題）：含棄子、將軍或強制連殺的 EPD 謎題（檢測「安全保守過度剪枝」）。
* `endgame_passed_pawns`（300 盤）：包含第 5–7 橫線通路兵的殘局（檢測 LMR 對安靜推兵的壓抑）。
* `general_balanced`（1,000 盤）：從 CCRL 或自對弈抽取的開局／中局常規盤面（計算一般局面下的概念偏移基準）。

#### 輸出產物格式
每次執行 `python -m diagnostics.run_diagnostics --depth 8 --multipv 5` 後，自動輸出：
1. `report_<version>_<timestamp>.json`：保存各深度 $\overline{\Delta c}_D$、95% CI、Oracle 偏差與每題 `Forgotten Solution` 明細。
2. `report_<version>_<timestamp>.md`：人類與 AI Agent 可讀的診斷摘要，包含：
   * **版本前後 Diff 表**（`Dev` vs `Base` 在各概念上的 $\Delta c$ 變化，一眼看出改動把引擎推向激進還是保守）。
   * **Top 5 異常概念警示**（搜尋－評估分裂度最高的概念）。
   * **被遺忘解法分類統計表**（有多少比率發生在 `Sacrifice` 或 `PassedPawnPush`，以及對應觸發最多的剪枝機制如 LMR / LMP）。

---

## 4. 給 AI Agent 的實作驗收標準（Acceptance Criteria）

請要求 AI Agent 在完成架設後，必須通過以下 4 項單元測試才算完工：

1. **視角對稱性測試（Symmetry & Perspective Test）**：
   隨機抽取 50 個盤面並翻轉黑白顏色與上下座標（Mirror Board），`evaluate_breakdown(mirrored_pos)` 的每個概念分數必須與原盤面**完全一致**；且計算 $\Delta c_m$ 時不出現白方/黑方正負號顛倒。
2. **總分守恆測試（Breakdown Sum Check）**：
   對所有測試盤面，驗證 `sum(breakdown_terms) == engine.evaluate(pos)`（誤差容許範圍 0 cp）。
3. **零干擾不變性測試（`bench` Invariance）**：
   在關閉診斷開關下執行引擎標準 `bench`，總搜尋節點數（Nodes）與修改前必須**一字不差完全相等**，且常規對弈 NPS 損耗為 0%。
4. **合成回歸測試（Sanity Check）**：
   人為將引擎的 `king_safety` 權重調高 3 倍，或將 LMR 對安靜步的削減量刻意調大，執行診斷系統必須能如實偵測出 `king_safety_mine` 偏好異常上升，或 `Forgotten Solutions`（特別是 `PassedPawnPush` 與 `Sacrifice` 類別）比例顯著攀升。
