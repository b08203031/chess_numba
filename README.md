# Chess Numba Engine

使用 **Python 3.10 + NumPy + Numba `@njit`** 編寫的高效能西洋棋引擎，具備 **Classical HCE（對齊 SF11）** 與 **NNUE（LayerStack，PyTorch 訓練）** 雙評估系統、Alpha-Beta / PVS 搜尋、UCI 協定、螢幕輔助工具與自動化 SPSA / 對戰調參管線。

---

## 快速開始

### 環境需求
```bash
pip install numpy numba      # NNUE 訓練另需 PyTorch
```

### 啟動引擎與輔助工具
| 用途 | 統一入口（HCE + NNUE） | 原生 C++17（HCE + NNUE） | Classical Old（凍結 HCE 基準） |
| :--- | :--- | :--- | :--- |
| **UCI 引擎** | `python main.py`（`UseNNUE` / `EvalFile` 切換） | `cpp_engine/chess_cpp.exe`（`UseNNUE` / `EvalFile` 切換） | `python main_old.py` |
| **螢幕輔助 GUI** | `python assistant.py`（內建 4 種後端下拉切換） | — | — |

### 常用測試與檢查
```bash
python -m tests.test_search
python -m unittest tests.test_texel_parameterization tests.test_endgame_conformance tests.test_nnue_validation
python -m tests.perft perft --depth 5
python -m tests.test_puzzle      # NNUE 版：python -m tests.test_puzzle_nn
python -m tests.benchmark        # NNUE 版：python -m tests.benchmark_nn_real
python tools/run_sts.py --suite v6 --limit n50000 -c 4   # Strategic Test Suite (Classical)
```

---

## 倉庫結構總覽

| 目錄 | 職責說明 |
| :--- | :--- |
| `chess_engine/` | 核心引擎套件：`classical/`（現行統一搜尋 + HCE + 棋盤核心，透過 `RP_NNUE_ACTIVE` 支援熱切換 NNUE）、`nnue/`（精簡單層 SCReLU NNUE 評估 + `llvmlite.ir` SIMD + 懶累加器 + `net.nnue` 載入器 + `ml_eval/`）、`classical_old/`（凍結 HCE 對戰快照，僅用 `tools/sync_classical_old.py` 同步 `.py`）、`polyglot.bin`。模組詳情見 [chess_engine/README.md](chess_engine/README.md) |
| `cpp_engine/` | **自包含原生 C++17 移植包**（HCE + 選配原生 AVX2 SCReLU NNUE 共用 `net.nnue`、Lazy SMP、PGO、Polyglot 開局庫、`match-worker` SPSA/SPRT 加速端）；整包集中並維持可隨時獨立拆出成獨立倉庫之邊界，見 [cpp_engine/README.md](cpp_engine/README.md) 與 [.agents/rules/cpp-engine.md](.agents/rules/cpp-engine.md) |
| `nnue_trainer/` | 現代 SCReLU NNUE 訓練與封裝工具（Colab Pro Rust Bullet 工作台 `bullet_colab_runner.ipynb`、`chess_numba_trainer.rs`、`pack_bullet_to_nnue.py`） |
| `tuner/` | Classical HCE 靜態 Texel / SPSA 調參工作台（`texel_tuner_runner.ipynb`、`data_pipeline/`、`nnue_pipeline/`） |
| `tune_search/` | 搜尋常數 SPSA 調優器（44 軸 runtime `SearchContext.tune[]` 單次 JIT + UCI compile-time 路徑） |
| `tune_eval_match/` | 對局式 HCE 評估權重 SPSA（單進程共享 JIT、`SearchContext.eval_weights`） |
| `tools/` | `tournament.py`（New vs Old 成對換先 + SPRT）、`match_runner.py`（對外部 Stockfish）、`match_core.py`、`run_sts.py`（Strategic Test Suite 測試）、螢幕棋盤辨識 CNN |
| `diagnostics/` | HCE 概念偏好與搜尋漂移審計（`eval_breakdown`、`policy_extractor`、`concept_analyzer`）、遺忘解法與剪枝追蹤（`forgotten_detector`）、TT 保留長暖序列基準（`long_warm_bench`） |
| `tournament_analysis/` | 對戰棋譜 `tournament_results.pgn`、局級/著法級統計分析腳本與實驗日誌 |
| `tests/`、`data/`、`external/` | 單元/謎題/效能測試、開局庫與 CNN 模型、外部 Stockfish 執行檔 |

---

## 📂 專案文件導覽 (Documentation Map)

**本節為全專案技術 Markdown 的唯一主索引**（不於倉庫根目錄堆積一次性筆記；歷史檔案歸入 `archive/`）。

### 1. 核心手冊與 AI 規範（日常優先閱讀）
* **[AI 助手入口 (`AGENTS.md`)](AGENTS.md)** 與 **`.agents/rules/`**（工作流、Numba JIT、棋盤完整性、搜尋約束、HCE、NNUE、Texel 調參規範）
* **[引擎核心架構說明書](chess_engine/README.md)**：UCI、分層架構與 `classical` / `classical_old` / `nnue` 模組清單
* **[原生 C++17 引擎包說明書](cpp_engine/README.md)**：自包含 `cpp_engine/` 架構、選配原生 AVX2 SCReLU NNUE（共用 `net.nnue`）、MinGW/Colab LTO/PGO 建置、`--backend cpp` SPSA/SPRT 加速與獨立拆分指南
* **[Classical HCE 調參手冊](tuner/README.md)**：20M EPD / `val_pgn` / `SF19` 混合標籤、per-dataset `K*` 分離、SPSA `scales^2` 與子桶守衛
* **[搜尋參數 SPSA 手冊](tune_search/README.md)**：96/44 軸清冊、Fishtest `inprocess` SPSA、L0→L2 SPRT 流程與非對稱峭壁經驗
* **[對局式 HCE 權重 SPSA](tune_eval_match/README.md)**：單進程共享 JIT 的 `eval_weights`（99 軸含威脅/王安全/空間）對局 SPSA 與 `L1→L2→400k` 驗證
* **[引擎對戰指南](tools/TOURNAMENT_TUTORIAL.md)**、**[對戰分析框架](tournament_analysis/README.md)**、**[SPRT 統計原理](tournament_analysis/sprt_tutorial.md)**
* **[NNUE 架構設計說明](chess_engine/nnue/ARCHITECTURE.md)** 與 **[NNUE 訓練及封裝說明書](chess_engine/nnue/ml_eval/ml_eval_documentation_and_architecture.md)**

### 2. 現行系統分析、審計與專題報告
* **[HCE 與 SF11 對齊審核](chess_engine/classical/HCE_SF11_GAP_AUDIT.md)**（HCE 對齊主文件）與 **[殘局 vs Stockfish 驗證](chess_engine/classical/ENDGAME_SF_VERIFICATION.md)**
* **[2026-10-31 經典評估審計與修復計畫](chess_engine/classical/EVAL_AUDIT_AND_FIX_PLAN_20261031.md)**：`evaluation.py` Bug／死碼清理、Phase 11 殘局/防禦對齊、Phase 12 `SF_LAMBDA=0.15` 調參（+8.48 Elo `H1✅`）、Phase 13 非靜態對戰驗證與 `Block 7a` Imbalance（+13.01 Elo `H1✅`）、Phase 14 Match-SPSA `material`（+5.91 Elo，剔除 `H0❌` 之 `king_weights` 僅留 `material`）及 TT 修復
* **[古典搜尋算法分析](chess_engine/classical/SEARCH_ANALYSIS.md)** 與 **[NNUE 搜尋分析](chess_engine/nnue/SEARCH_ANALYSIS.md)**：PVS、QS、剪枝、無鎖 Lazy SMP 多執行緒平行搜尋架構及 Phase 18–29 調參結論
* **[Numba JIT 編譯與快取報告](chess_engine/classical/JIT_COMPILE_CACHE_REPORT.md)**：1 MB 表上限、packed rook、StructRef 靜態存取、遞迴搜尋/QS/Lazy SMP 全鏈 disk cache 與冷/暖量測
* **[搜尋 ↔ 評估介面](chess_engine/classical/SEARCH_EVAL_INTERFACE.md)**（KNOWN_WIN 護欄）、**[SEE 專題](chess_engine/classical/SEE_ANALYSIS.md)**、**[歷史啟發](chess_engine/classical/HISTORY_HEURISTICS_CN.md)**
* **[Classical 搜尋單項實驗日誌](tournament_analysis/SEARCH_EXP_LOG.md)**（E1+ 連續 A/B 實驗流水紀錄）
* **[2026-11-22 Classical 引擎深度審計報告](chess_engine/classical/CLASSICAL_ENGINE_AUDIT_20261122.md)**（31 項 BUG、11 項純 NPS 加速、死碼清單與 19 項 SF19/SF11 強化提案）與 **[Classical 除錯與優化實驗日誌](chess_engine/classical/CLASSICAL_OPTIMIZATION_EXP_LOG.md)**（Wave 2+ 修復與 NPS／SPRT 實測紀錄）
* **[2026-12-13 Classical 搜尋反空洞化計畫](chess_engine/classical/SEARCH_ANTI_HOLLOWING_PLAN_20261213.md)**（外部 HCE 實戰暴露之虛深／時間早停診斷、7 大根因對標與 Wave 5-0+ 修復路線圖）
* **[2027-01-02 C++ 搜尋引擎深度審計報告](cpp_engine/docs/SEARCH_AUDIT_20270102.md)**（23 項已驗證 Bug、`bk01` 4T SMP 漏殺根因、NNUE 2.1× 跨尺度錯配、ASan/UBSan/TSan 與 `-DPROFILE_HOTSPOTS` 實測、HCE/NNUE/共用核心改進與原創潔淨室 Wave 0–3 路線圖）

### 3. 已結案報告（歸檔，不進日常維護）
* **[結案報告總覽](archive/closed_reports_2026/README.md)**：10 份已結案的搜尋／歷史啟發／NMP 階段計畫與戰役報告，每份附最終結論與現行取代文件（Phase 7/8、E47–E50、歷史啟發重構、搜尋審計與 07 月戰役等）。

### 4. 隔離區（不進日常維護）
* `archive/`、`tuner/archive/`：歷史分析稿、已結案報告與早期 tuned dumps。
* `stockfish_repo/`（SF 19）、`stockfish_11/`（SF 11）、`external/`：上游參考原始碼與執行檔。

---

## 開發規範摘要

* **Numba JIT**：熱路徑保持 `@numba.njit` 相容（固定全域表 `<= 1 MB`、`SearchContext` 使用 `StructRef`）；見 [numba-jit.md](.agents/rules/numba-jit.md)。
* **棋盤與搜尋不變量**：維護 `piece_bbs` / `occupancy_bbs` / Zobrist 增量同步與根節點剪枝邊界；見 [board-integrity.md](.agents/rules/board-integrity.md)、[search-constraints.md](.agents/rules/search-constraints.md)。
* **文件與基準同步**：任何新增/刪除/更名技術 `.md` 須同步更新本頁導覽；未經對戰驗證與明確同意勿同步 `classical_old/`。

## 授權
[MIT License](LICENSE)
