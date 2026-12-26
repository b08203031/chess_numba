# NNUE 架構說明文件 (Unified SCReLU NNUE)

本文件說明 `chess_engine/nnue/` 的現代單隱藏層 **SCReLU NNUE** 架構、自描述 `net.nnue` 權重格式、懶更新累加器、可攜式 `llvmlite.ir` SIMD 核，以及與統一 `chess_engine/classical/` 搜尋核心（`main.py`）的無縫整合設計。

---

## 1. 架構總覽與兩階段參數化設計

`chess_engine/nnue/` 精簡為純評估／SIMD 模組（`nnue_net.py`、`nnue_simd.py`、`evaluation.py`），直接掛載於統一的 `chess_engine/classical/search.py`（Wave 1–6 PVS、QS、Lazy SMP、MultiPV、zero-NRT raw pointer）與 `main.py`（透過 UCI `UseNNUE` / `EvalFile` 與 `SearchContext.raw_ptrs[RP_NNUE_ACTIVE]` 零重編譯熱切換 HCE ↔ NNUE），與原生 C++17 引擎（`cpp_engine/`）維持對稱的單搜尋雙評估架構。所有 NNUE 專屬 LLVM 函式符號保留 `nnue_fn_*` 前綴。

**統一拓撲（無 FC2/FC3 矩陣乘法）：**

```text
Input (KB × 768 sparse)
  → Shared Feature Transformer (int16 accumulator, H) × 2 perspectives
  → Clipped Squared ReLU: clamp(acc, 0, QA)^2
  → Output Buckets (OB = 8, MaterialCount) → scalar int16/int32 dot → cp
```

| 階段 | Input Buckets (`KB`) | 水平鏡像 (`HM`) | Hidden (`H`) | Output Buckets (`OB`) | 權重大小 |
| :--- | ---: | :---: | ---: | ---: | ---: |
| **Stage 1（預設）** | `1`（`Chess768`） | 否 (`flags=0`) | `256` | `8` | ~0.4 MB |
| **Stage 2（主力）** | `10`（`ChessBucketsMirrored`） | 是 (`flags=1`) | `512` | `8` | ~8.0 MB |

---

## 2. 特徵編碼與 Output Bucket（嚴格對齊 `jw1912/bullet`）

棋子索引沿用本引擎約定：`0..5` 為白方 `P/N/B/R/Q/K`，`6..11` 為黑方 `P/N/B/R/Q/K`；方格編號 `a1=0, h1=7, a8=56, h8=63`。

對視角 `persp`（`0=White`、`1=Black`）：
- White：`is_opp = 0`（己方 `0..5`）或 `1`（敵方 `6..11`），`sq_o = sq`，`ksq_o = king_w_sq`。
- Black：`is_opp = 1`（`0..5`）或 `0`（`6..11`），`sq_o = sq ^ 56`，`ksq_o = king_b_sq ^ 56`。
- 若啟用水平鏡像（`flags & 1`）且 `(ksq_o & 7) > 3`：`flip_h = 7`，否則 `0`。
- `kb = kb_map64[ksq_o]`，其中 `kb_map64` 由 32 格半盤面 `layout32` 鏡像展開：
  `kb_map64[sq] = layout32[(sq >> 3) * 4 + [0, 1, 2, 3, 3, 2, 1, 0][sq & 7]]`。
- 特徵索引：`kb * 768 + is_opp * 384 + pt * 64 + (sq_o ^ flip_h)`。

Output Bucket（對齊 Bullet `MaterialCount::<OB>`）：
- `divisor = (32 + OB - 1) // OB`（`OB=8` 時為 `4`）
- `bucket = clamp((piece_count - 2) // divisor, 0, OB - 1)`

---

## 3. 量化前向算術與防溢位保證

量化常數（對齊 Bullet 標準）：`QA = 255`、`QB = 64`、`SCALE = 400`。

1. 每個視角神經元執行 SCReLU：`c = clamp(acc[i], 0, QA)`。
2. `STM` 與 `NTM` 分別於 `<8 x i32>` 向量暫存器內累加 `int32(c) * int32(w) * int32(c)`，再將 16 條 lane 全數 sign-extend 為 `int64` 加總。
   - 在 `H <= 1024`、`QA = 255`、`|w| <= 127` 下，單 lane 最大累加值約 `1.06e9 < INT32_MAX`，零溢位風險。
3. 雙段向零截斷整數除法（維持 Negamax 嚴格對稱）：
   - `raw = trunc_div(dot64, QA) + l1b[bucket]`
   - `cp = trunc_div(raw * SCALE, QA * QB)`
4. `chess_engine/nnue/evaluation.py` 外層保留 `endgame.py` 專用殘局短路（`±VALUE_KNOWN_WIN`），並套用 SF19 線性 50 步衰減 `v -= trunc_div(v * rule50, 199)`，最後夾於 `(-VALUE_KNOWN_WIN + 1, VALUE_KNOWN_WIN - 1)`。

---

## 4. 自描述二進位權重格式（`net.nnue`）

固定 **128-byte Little-Endian Header**（`<8s8I32s32s24s`）緊接零填充連續 `int16` 原始張量（與 Bullet `SavedFormat` 順序完全一致）：

| 欄位 | 型別 / 大小 | 說明 |
| :--- | :--- | :--- |
| `magic` | `8s` | `b"CNNNUE01"` |
| `version` | `u32` | `1` |
| `input_buckets` | `u32` | Stage 1 = `1`，Stage 2 = `10` |
| `hidden_size` | `u32` | `16` 的倍數，上限 `MAX_NNUE_HL = 1024` |
| `output_buckets` | `u32` | 預設 `8` |
| `qa`, `qb`, `scale` | `3 × u32` | 預設 `255, 64, 400` |
| `flags` | `u32` | `bit 0`: 水平鏡像 (`HM`) |
| `layout32` | `32s` | `uint8[32]` 半盤面王桶映射 |
| `payload_sha256` | `32s` | Payload 原始 SHA-256 摘要（載入時強制校驗） |
| `reserved` | `24s` | 補零對齊 128 bytes |

Payload 順序：`l0w[KB*768, H]`、`l0b[H]`、`l1w[OB, 2*H]`、`l1b[OB]`（全數 `<i2`）。

> 若本機尚未放置 `chess_engine/nnue/weights/net.nnue`，引擎會自動啟用內建的線性子力對稱 `create_fallback_network()`（無崩潰、無隨機亂走），透過 `CHESS_NNUE_EVAL_FILE` 或 UCI `setoption name EvalFile value <path>` 可在不重編譯 JIT 的情況下熱切換權重。

---

## 5. 懶更新累加器與純 Numba SIMD

- **Zero-NRT Raw Pointer & `cache=True`**：`SearchContext` 配置 `nnue_acc`（flat `int16[(MAX_PLY+4)*2*1024]`）、`nnue_acc_valid`（`uint8`）、`nnue_dirty`（`int16[(MAX_PLY+4, 8)]`），並以 `raw_ptrs[RP_NNUE_*]` 傳遞權重與緩衝位址；無任何大型模組級全域陣列，全鏈維持 `cache=True`。
- **懶更新（Lazy Accumulator）**：`make_move` / `make_null_move` 不觸碰累加器向量，只在遞迴搜尋通過合法性後寫入精簡 `nnue_dirty[ply + 1]` 並清零 `nnue_acc_valid[ply + 1]`；真正進入評估時才從最近乾淨祖先 `clean_ply` 補齊至 `ply`（遇王桶/鏡像變化則自動觸發該視角全刷新）。
- **雙核 SIMD（`nnue_simd.py`）**：
  - 向量核採用 `llvmlite.ir` 可攜式 `<16 x i16>` / `<8 x i32>` 指令（x86-64 自動降為 AVX2、ARM 自動降為 NEON，零 C/C++ 編譯依賴）。
  - 純量核 `_scalar_*_i16` 供單元測試進行 **0 cp 位元等價對拍**。
- **Lazy SMP 支援**：每個執行緒持有獨立 `nnue_acc / nnue_acc_valid / nnue_dirty`，共享唯讀權重指標與 TT / SharedHistories。

---

## 6. Stage 1 → Stage 2 升級路徑

1. 在 `nnue_trainer/bullet_colab_runner.ipynb` 將 `STAGE = 2`（開啟 `ChessBucketsMirrored` 10 桶 + `l0f` factoriser + `HL=512`）。
2. 用 `nnue_trainer/pack_bullet_to_nnue.py --stage 2 --verify-parity ...` 封裝為 `net_s2.nnue`。
3. 直接以 `EvalFile` / `CHESS_NNUE_EVAL_FILE` 載入，**無須修改推論程式碼或重編譯 JIT**。
4. （後續效能優化選項）於 `nnue_net.py` 加入每執行緒 Finny Table 快取以加速 Stage 2 國王切桶刷新。

---

## 7. 雙執行期等價性（`chess_engine/nnue/` Numba + `cpp_engine/` C++17 AVX2）

本專案提供兩套**完全共用同一份 `CNNNUE01` `net.nnue` 權重檔**且達 **`0 cp` 位元等價（bit-exact）**的推論執行期：

| 執行期 | 位置 | 向量化與累加器 | 啟動 / 介面 |
| :--- | :--- | :--- | :--- |
| **Python / Numba** | `chess_engine/nnue/` | Zero-NRT raw-pointer 懶累加器 + `llvmlite.ir` `<16 x i16>/<8 x i32>` SIMD | `python main_nn.py`、UCI `EvalFile`、`assistant.py`（`Python/Numba NNUE (main_nn.py)`） |
| **原生 C++17** | `cpp_engine/src/nnue.{h,cpp}` | 64B 對齊懶累加器 `NnueState` + AVX2（`_mm256_mullo_epi16`/`_mm256_madd_epi16`）與純量回退 | `cpp_engine/chess_cpp` UCI `UseNNUE`（預設 `false`）/ `EvalFile`、CLI `nnue-eval`/`nnue-parity`/`nnue-bench`、`match-worker` `set-nnue`、`tools/tournament.py --cpp --nnue1/--nnue2`、`assistant.py`（`C++ NNUE (cpp_engine)`） |

- **完全等價保證**：兩端均實作相同特徵索引、輸出桶、雙段向零截斷量化算術（`QA=255, QB=64, SCALE=400`）、專用殘局短路、`rule50` 衰減、內建 `fallback` 網路與 SHA-256 校驗；透過 `python cpp_engine/tools/gen_nnue_reference.py --run-parity` 與 `python -m unittest tests.test_cpp_nnue_parity -v` 驗證 Stage 1、Stage 2 及 `fallback` 在靜態與多步懶更新（含王切桶／鏡像、易位、吃過路兵、升變、空步）下均為 `max_diff = 0`。
- **維持 `cpp_engine/` 獨立可拆分邊界**：所有 C++ NNUE 實作（含自包含 FIPS 180-4 SHA-256）集中於 `cpp_engine/src/nnue.{h,cpp}`，零外部依賴、零硬編碼父目錄路徑，不影響 `cpp_engine/` 預設 HCE 等價性與隨時獨立拆出成獨立倉庫的能力（詳見 [`cpp_engine/README.md`](../../cpp_engine/README.md) 與 [`.agents/rules/cpp-engine.md`](../../.agents/rules/cpp-engine.md)）。
