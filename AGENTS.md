# Chess Numba Engine — AI Agent Instructions

專案入口：Python / Numba 西洋棋引擎，雙評估架構 **Classical HCE** 與 **NNUE**。

| 項目 | 內容 |
| :--- | :--- |
| 語言 | Python **3.10** |
| 加速 | Numba `@njit` |
| 資料 | NumPy（含 `np.uint64` 位元棋盤） |
| NNUE 訓練 | PyTorch |
| 協定 | UCI |

---

## 必讀索引

1. **文件地圖**：根目錄 [`README.md`](README.md) →「📂 專案文件導覽」
2. **模組規則**：下方 `.agents/rules/`（有 frontmatter 的工具會自動載入；否則**手動開啟**與當前檔案對應的規則）

### Always-on

| 規則 | 內容 |
| :--- | :--- |
| [`.agents/rules/workflow.md`](.agents/rules/workflow.md) | 改前讀文件、改後同步導覽、輕/重測試、JIT 耐心、換行衛生(防CRCRLF)、未經對戰驗證禁同步基準(classical_old)、Stockfish 參考路徑 |
| [`.agents/rules/numba-jit.md`](.agents/rules/numba-jit.md) | nopython 禁令、棋盤陣列型別、1 MB 表/`cache` 預設、StructRef、遞迴與 NNUE 例外 |
| [`chess_engine/classical/JIT_COMPILE_CACHE_REPORT.md`](chess_engine/classical/JIT_COMPILE_CACHE_REPORT.md) | **JIT 編譯與 disk cache 實驗主文件**（量測、根因、checklist；後續擴寫） |

### Glob（依編輯路徑）

| 規則 | 觸發（摘要） | 內容 |
| :--- | :--- | :--- |
| [board-integrity.md](.agents/rules/board-integrity.md) | `board_operations` / `move_generator` / `zobrist` / `bitboard_utils` / `move` / `fen_parser` | 佔用同步、make/unmake、Zobrist |
| [search-constraints.md](.agents/rules/search-constraints.md) | `search` / `search_heuristics` / `time_manager` / `transposition_table` | Negamax、將死距離、重複/50 步、剪枝安全 |
| [hce-evaluation.md](.agents/rules/hce-evaluation.md) | `evaluation` / `pawns` / `material` / `endgame` / `constants` | HCE↔SF11、殘局尺度 |
| [nnue-specification.md](.agents/rules/nnue-specification.md) | `chess_engine/nnue/**/*.py` | SCReLU 單層拓撲、Bullet 特徵、懶惰累加器、net.nnue 與整數/SIMD 推理 |
| [nnue-training.md](.agents/rules/nnue-training.md) | `chess_engine/nnue/ml_eval/**/*.py` | Colab Pro Rust Bullet / PyTorch 訓練、量化導出與 bit-exact 驗證 |
| [texel-tuner.md](.agents/rules/texel-tuner.md) | `tuner/**/*.{py,ipynb}` | 無 `K=1.000`、混合/純 WDL `K*` 分離、子桶守衛、Notebook 同步與跨平台路徑 |
| [cpp-engine.md](.agents/rules/cpp-engine.md) | `cpp_engine/**` | 自包含獨立打包邊界、MinGW/Colab 建置與 LTO/PGO、與 Numba 一致性驗證 |

### 參考原始碼（倉庫相對路徑）

* 搜尋：`stockfish_repo/`（SF 19）
* HCE：`stockfish_11/`（SF 11）

---

## 文件與目錄政策

* 技術 Markdown **唯一索引** = `README.md` 文件導覽；增刪更名必須同步。
* **禁止**在根目錄堆積 session / 一次性計畫；考古放 `archive/`。
* `classical_old/` 僅 `tools/sync_classical_old.py` 同步 **`.py`**，不維護 md。
* `cpp_engine/` 為**整包自包含子目錄**，禁止將 C++ 檔案散落外部並須保留隨時獨立拆出成獨立倉庫之能力（見 `.agents/rules/cpp-engine.md`）。
* 詳細約束以 `.agents/rules/*.md` 為準；本檔只做導覽，不重複貼全文。
