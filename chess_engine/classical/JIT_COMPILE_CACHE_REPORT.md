# Classical 引擎 Numba JIT 編譯與快取實驗報告

| 項目 | 內容 |
| :--- | :--- |
| 範圍 | `chess_engine/classical` only |
| 狀態 | **進行中的技術主文件**；後續 JIT / cache 工作請**參考並擴寫本檔** |
| 最後更新 | 2026-11-19 |
| 相關規則 | [`.agents/rules/numba-jit.md`](../../.agents/rules/numba-jit.md)、[`.agents/rules/workflow.md`](../../.agents/rules/workflow.md) |
| 量測腳本 | `scratch/jit_cache_experiment.py`、`scratch/_jit_warm_cold_once.py`、`scratch/_ctx_structref_smoke.py` |

---

## 1. 問題陳述

### 1.1 症狀

啟動 classical 引擎（`main.py` / 任何會 import `search` 並觸發搜尋的路徑）時：

* **首次**（或 cache 失效後）等待約 **數分鐘～近 10 分鐘**，才進入可下達 UCI `go` 的狀態。
* 使用者觀感：每次重開 Python process 都像「重新編譯整個引擎」。
* 同 process 內第二次搜尋通常很快（已在記憶體中）。

### 1.2 目標

1. 找出 **disk cache 失效 / 無法寫入** 的根因並修復可修部分。
2. 降低 **cold compile**（清 cache 後）與 **warm start**（新 process、有 cache）時間。
3. 留下可重跑的量測方法與可擴寫的結論，供後續工作延續。

### 1.3 名詞

| 名詞 | 定義 |
| :--- | :--- |
| **Cold** | 刪除 `chess_engine/classical/__pycache__` 內 `.nbi` / `.nbc` 後，新 process 第一次編譯 |
| **Warm** | 不刪 cache，**新 process** 再跑一次（測 disk cache 是否命中） |
| **In-process 2nd** | 同一 process 內第二次搜尋（測記憶體內是否已就緒） |
| **Eager compile** | `@njit(signature, ...)` 在 **import / 裝飾時** 立即編譯 |
| **Lazy compile** | 無完整 signature 時，於**第一次呼叫**才編譯 |

---

## 2. Numba 快取機制（與本專案相關）

### 2.1 寫入條件

* `@numba.njit(cache=True)`（或 `jit(nopython=True, cache=True)`）。
* 產物位於模組旁 `__pycache__/`：
  * `*.nbi`：overload 索引（signature → data file）。
  * `*.nbc`：序列化後的編譯結果（可達數 MB / 函式）。

### 2.2 無法 cache：dynamic globals（含「過大全域陣列」）

Numba 源碼（`numba/core/base.py` → `make_constant_array`）規則摘要：

```text
size_limit = 10**6   # 1_000_000 bytes
若陣列非 C/F 連續 或  nbytes > size_limit:
    → 改以 runtime 指標嵌入 (numba.dynamic.globals.*)
    → library.has_dynamic_globals = True
    → cache 拒絕寫入，並警告:
      Cannot cache compiled function "..." as it uses dynamic globals
      (such as ctypes pointers and large global arrays)
```

**後果：** 不只該函式不能 cache；任何 **transitive 依賴** 它、且同樣 `cache=True` 的函式，在 finalize 時也可能帶上 dynamic globals，導致 **整條 movegen / eval / search 鏈** 無法落盤。

### 2.3 可以寫入但跨 process 打不中

Cache key 含 **參數型別字串**。若型別名稱含 **process 專屬 ID**（見 §4.2 jitclass），則：

* Process A 寫入 `.nbc`；
* Process B 的型別字串不同 → **lookup miss** → 視為未編譯 → 再編一次。

磁碟上會累積多份幾乎相同的 `.nbc`（不同 key）。

### 2.4 Eager signature 與啟動時間的關係

```python
@njit(ret_type(arg_types...), cache=True)
def f(...):
    ...
```

有完整 signature 時，Numba 在 **裝飾時（通常即 import）** 就編譯。  
因此本專案中 **`import chess_engine.classical.search` 可佔用整段 cold/warm 的絕大部分時間**，而不是第一次 `iterative_deepening_search` 呼叫。

---

## 3. 根因總覽（按影響）

| # | 根因 | 影響 | 狀態（2026-11-19） |
| :--- | :--- | :--- | :--- |
| R1 | Rook magic 表固定 `(64, 4096)` → **2 097 152 B > 1e6** | 全鏈 `Cannot cache` | **已修**（packed） |
| R2 | `SearchContext` 為 **jitclass**，type 名含 `#id(class)` | 跨 process search cache 必 miss | **已改 StructRef**（2026-11-19 補齊靜態 `cache=True` 存取子與建構子） |
| R3 | `_search` 對 `Literal[bool]` / `int64` 等 **特化爆炸**（每份 ~5.5 MB IR） | Cold 時間 ×N | **已壓到 1 overload** |
| R4 | `get_rook_attacks` 等對 `Literal[int](sq)` 特化 | 多餘 `.nbc`、編譯量增加 | **已修**（顯式 signature） |
| R5 | 遞迴函式 + 大 StructRef signature：**disk cache 載入 LLVM unresolved** | `_search` / `quiescence` 曾被迫 `cache=False` | **已修**（2026-11-19；嚴格簽名收斂後零 `.numba.unresolved$`，全鏈 `cache=True`，見 §6.9） |
| R6 | 單一 `_search` IR 仍巨大（~5–7 MB 級） | 首次 cold compile 仍需數分鐘；warm import 已降至 ~8.9 s | **結構性**（warm 已由 disk cache 吸收） |

---

## 4. 詳細根因與修復

### 4.1 R1：Rook attack 表過大（2 MB）

#### 現象

```text
ROOK_ATTACKS_FLAT.shape = (64 * 4096,)   # 或 (64, 4096)
nbytes = 64 * 4096 * 8 = 2_097_152 > 10**6
```

編譯日誌（歷史）出現大量：

```text
Cannot cache compiled function "get_rook_attacks" as it uses dynamic globals ...
Cannot cache compiled function "is_square_attacked" ...
Cannot cache compiled function "_search" ...
```

`__pycache__` 中往往只有小工具函式的 `.nbc`，沒有完整 search/eval 鏈。

#### 修復：Packed magic table

檔案：`chess_engine/classical/move_generator.py`

* 每格只配置 `2 ** ROOK_RELEVANT_BITS[sq]` 個 slot。
* 全盤 `sum(2^bits) = 102400` entries → **819 200 B < 1e6**。
* 查表：

```text
index = ROOK_ATTACK_OFFSETS[sq] + magic_index
attacks = ROOK_ATTACKS[index]
```

| 項目 | 舊 | 新 |
| :--- | ---: | ---: |
| 佈局 | 固定 64×4096 | packed + offsets |
| 大小 | 2 097 152 B | **819 200 B** |
| 對 on-the-fly 正確性 | — | 隨機 occupancy **0 mismatch** |
| `get_rook_attacks` cannot_cache | 是 | **否** |

**注意：** 不要再 flatten 回 2 MB 的 dense 表；任何「為了微優化 NPS」而恢復 dense 表都會再次摧毀 cache。

#### 順帶：顯式攻擊函式簽名

```python
@njit(uint64(int64, uint64), cache=True, ...)
def get_rook_attacks(sq, occ): ...
```

避免呼叫點傳入常數格（王車易位等）時產生 `Literal[int](4)`、`Literal[int](60)` 等 **十餘個** 同義 overload。

---

### 4.2 R2：jitclass `SearchContext` 跨 process 不可 cache

#### 現象

Cache index 中的 signature 片段：

```text
instance.jitclass._SearchContextJIT#19cc94acc70<transposition_table:...>
instance.jitclass._SearchContextJIT#1e06f4c94e0<...>   # 另一 process
```

`#` 後為 **該 process 的 class 物件 id**。  
故 **disk cache 對所有「參數含 SearchContext」的函式在跨 process 時幾乎永遠 miss**。

量測（修復 rook 後、仍用 jitclass 時）：

| 階段 | 時間 | 說明 |
| :--- | ---: | :--- |
| Cold profile | ~463 s | 其中 `search_depth1` ~419 s |
| Warm profile | ~369 s | **幾乎不降** → 非「沒寫 cache」，是 **key 打不中** |
| In-process 2nd search | ~0.01–0.3 s | 同 process 正常 |

Import 拆解（有舊 cache 時）曾出現：

```text
evaluation      ~2.5 s
search import ~350–460 s   ← 幾乎全是 eager 重編 search 圖
```

#### 修復：StructRef

檔案：`chess_engine/classical/engine_types.py`

* `SearchContext` 改為 `numba.experimental.structref`。
* `typeof(ctx)` 跨 process 字串 **穩定**（以欄位名 + 型別表達，**不含** process id）。
* 實驗（`scratch/_structref_cache_probe.py`）：兩 process 的 `typeof` 字串一致。
* 純 Python 端屬性（UCI `stop_flag`、history aging 的 `np.divide(ctx.history_table, ...)`）需 **手動 getter/setter**（StructRef 不會自動 mirror 到 Python）；2026-07 初版曾以 `exec` 產生 `@njit(cache=False)` 小 helper 掛在 proxy 上，**2026-11-19 已全面改為靜態型別分組的 `@numba.njit(cache=True, nogil=True)` 存取子與 `_construct_search_context_proxy`（見 §6.9）**。

欄位 array 一律用 **C-contiguous** 型別（`[:, ::1]` 等），使 `typeof(實例) == search_context_type`（簽名用固定 type），避免 layout `A` vs `C` 再特化。

#### 副作用與決策

2026-07 初次將 `SearchContext` 改 StructRef 時，對 **遞迴** `_search` / `quiescence_search` 啟用 `cache=True`，warm load 曾出現：

```text
LLVM ERROR: Symbol not found: .numba.unresolved$...quiescence_search...SearchContextType(...)
```

當時尚未完全收斂遞迴簽名與 `preprocess_fields(unliteral)`，因此暫以 `cache=False` 止血：

* **歷史緩解（2026-07～2026-11-18）**：`_search`、`quiescence_search`（以及後來新增的 `_lazy_smp_helper_loop_jit`）暫設 `cache=False`。
* **現行方案（2026-11-19 起，見 §6.9）**：經審計確認遞迴呼叫已全數收斂至 `call_internal`（`0` 個 `.numba.unresolved$` 符號），`quiescence_search`、`_search` 與 `_lazy_smp_helper_loop_jit` 均已改回顯式簽名 + `cache=True` 並通過 §7.4 全數閘門。`classical_old/` 維持凍結對戰基準未動。

---

### 4.3 R3 / R4：特化爆炸

#### `_search` 的 Literal / 寬整數

即使裝飾器寫了：

```python
@njit(search_return_type(..., int32, int32, int32, search_context_type, int32, uint16, boolean, boolean), ...)
```

遞迴呼叫若直接傳 `True` / `False` / `depth - 1`（推成 int64），Numba 仍可能為 **Literal[bool]** 與 **int64** 再生出多份完整 IR（曾見 **6～18** 個 overload，單份 ~5.5 MB）。

#### 修復模式（必須 `inline='never'`）

```python
@njit(boolean(), cache=True, inline='never')
def _b_false():
    return False

@njit(boolean(), cache=True, inline='never')
def _b_true():
    return True

@njit(int32(int64), cache=True, inline='never')
def _i32(x):
    return np.int32(x)

@njit(uint16(int64), cache=True, inline='never')
def _u16(x):
    return np.uint16(x)
```

**關鍵教訓：** `inline='always'` 會把 `return False` 再內聯回呼叫點 → **Literal 復現** → 特化爆炸回來。

所有遞迴 `_search(...)` 與 root entry 改為：

```text
_search(..., _i32(depth-…), _i32(-beta), …, _i32(ply+1), _u16(NO_MOVE), _b_false(), not cut_node)
```

並去掉依賴 default 參數的呼叫 arity 差異。

#### 回傳型別

`search_return_type` 第一元為 `int32`。`max_eval = -INFINITY`（Python int）會讓整條路徑變成 int64，與 signature 衝突（StructRef 切換後更容易在 lowering 爆出）。  
統一：

* `max_eval` 以 `np.int32(-INFINITY)` 初始化；
* 出口 `return (np.int32(max_eval), ...)` / `np.int32(tt_score)` 等。

#### 結果

```text
search._search-*.nbi  n_overloads = 1
  [0] … int32 … uint16 bool bool …   # 無 Literal[bool]
```

---

### 4.4 R5：遞迴 + disk cache + 大 StructRef

| 嘗試 | 結果 |
| :--- | :--- |
| 2026-07：StructRef + 遞迴呼叫尚未全面收斂時 `cache=True` | Cold 可寫入；**Warm load 進程直接 LLVM ERROR 崩潰**（`.numba.unresolved$`） |
| 2026-07～2026-11-18：`_search`/`quiescence` 設 `cache=False` | Cold/Warm 皆穩定；Warm 每次重編（~86 s） |
| **2026-11-19：全鏈簽名收斂（`call_internal`）+ `cache=True`** | **`0` `.numba.unresolved$`；Warm 零錯誤載入，import ~8.9 s（見 §6.9）** |

**現行策略（同步寫入 `.agents/rules/numba-jit.md`）：**

```text
_search, quiescence_search, _lazy_smp_helper_loop_jit → 顯式簽名 + cache=True（嚴格收斂至 1 overload）
其餘 classical 熱路徑 + engine_types 靜態存取子    → cache=True（預設）
```

**機理與防護：** 若未來修改遞迴呼叫導致參數型別與函式本身簽名分歧，Numba 會退回 `call_unresolved` 並產生 `.numba.unresolved$`，在 `'object'` 快取載入時再次崩潰（詳見 §6.9）。因此每次改動遞迴簽名或新增跨呼叫點後，必須重新驗證 §7.4 閘門。

---

## 5. 實驗方法論

### 5.1 環境

* Python **3.10**，Numba **0.61.2**（量測時）。
* OS：Windows；CPU feature string 會寫進 cache key（換機器 / 換 CPU flags 會整包失效）。
* 工作目錄：倉庫根；`PYTHONPATH=.`。

### 5.2 腳本

| 腳本 | 用途 |
| :--- | :--- |
| `scratch/jit_cache_experiment.py` | light / profile / suite：cold-warm 子行程、cannot_cache 收集、large globals |
| `scratch/_jit_warm_cold_once.py` | 單次 cold 或 warm：import / ctx / search1 / search2、overload 數 |
| `scratch/_ctx_structref_smoke.py` | StructRef 建構、`typeof == search_context_type`、njit 突變 |
| `scratch/_structref_cache_probe.py` | 迷你 StructRef 跨 process `typeof` 穩定性 |

清除 classical numba cache（勿整庫亂刪除非有意）：

```text
刪除 chess_engine/classical/__pycache__ 下 *.nbi / *.nbc
# 或使用 jit_cache_experiment.clear_classical_numba_cache()
```

### 5.3 建議標準量測

```bash
# Cold
python scratch/_jit_warm_cold_once.py --clear --label cold

# Warm（緊接上一指令，新 process）
python scratch/_jit_warm_cold_once.py --label warm
```

紀錄欄位至少包含：

* `import_s`、`ctx_s`、`search1_s`、`search2_s`、`total1_s`
* `cannot_cache_count` / `uncacheable_funcs`（若開 warnings）
* `n_overloads`（`search._search-*.nbi`）
* `ROOK_ATTACKS.nbytes`、是否 `< 10**6`
* Numba / CPU 版本

### 5.4 判讀注意

1. **Eager compile：** 時間多半在 `import search`，不要只看 `search()` 計時。
2. **Warm ≠ 同 process 第二次：** 必須 **新 process**。
3. **Source stamp：** 改 `search.py` / `engine_types.py` 任一處會使該檔相關 cache 失效。
4. **CPU features：** cache key 含 feature 字串；CI 與本機可能不共用。

---

## 6. 量測結果時間線（摘要）

量測：startpos，`iterative_deepening_search(..., depth=1, no time limit)`，以「import + 第一次 depth1」為主。

### 6.1 基線（修復前，歷史）

| 狀態 | 量級 | 備註 |
| :--- | :--- | :--- |
| 使用者體感 | ~5–10 min | 含 cannot_cache 全鏈重編 |
| 日誌特徵 | 大量 Cannot cache + rook 2 MB | `coord_descent_*.log` 等 |

### 6.2 僅 packed rook 後（jitclass 仍在）

| 階段 | 時間 | cannot_cache | 備註 |
| :--- | ---: | ---: | :--- |
| Cold light（eval） | ~37 s | 0 | movegen+eval cache 恢復 |
| Warm light | ~4 s | 0 | **跨 process eval 命中** |
| Cold full profile | ~463 s | 0 | search 仍巨 |
| Warm full profile | ~369 s | 0 | **search 幾乎無收益**（jitclass id） |

### 6.3 + Literal bool 收斂（`_b_*` + `inline='never'`）

| 階段 | 時間 | `_search` overloads |
| :--- | ---: | ---: |
| Cold | ~245 s | 3（無 Literal，仍有 int 寬度差） |

### 6.4 + StructRef + `_i32` 統一 + 遞迴 `cache=False`（2026-07-17 午後）

| 階段 | import | search1 | total1 | search2 | overloads |
| :--- | ---: | ---: | ---: | ---: | ---: |
| **Cold** | ~158 s | ~0.8 s | **~161 s** | ~0.01 s | **1** |
| **Warm** | ~86 s | ~0.8 s | **~89 s** | ~0.01 s | （遞迴不落盤） |

功能 smoke：depth 3 startpos → 可正常出招（例：`e2e3` score 22）。

### 6.5 續優化實驗（同日晚間）

| 嘗試 | 結果 | 結論 |
| :--- | :--- | :--- |
| `NUMBA_OPT=1/2/3` 對 cold import_compile | 164–170 s，幾乎無差；d7 NPS 同量級 | **OPT 降級無益** |
| 遞迴 `cache=True`（含僅 QS self-rec） | Warm load **LLVM unresolved abort** | StructRef + **任何遞迴** 目前不可 cache |
| Lazy（無 decorate signature）+ 遞迴 `cache=False` | import ~4–12 s；first go ~115–180 s；warm total **更差** (~120 s) | 多 overload / 較慢特化；**總時間劣於 explicit sig** |
| Lazy helper（`get_next_move` 等去 signature，`cache=True`）+ 遞迴 **explicit sig + cache=False** | Cold import 仍被 QS/_search eager 主導 | helper lazy  alone 不夠；遞迴仍 dominate |

### 6.6 2026-07 舊配置與數字（2026-07-17 晚，歷史基準；2026-11-19 已由 §6.9 取代）

| 項目 | 設定 |
| :--- | :--- |
| Rook | packed &lt; 1 MB |
| SearchContext | StructRef |
| `_search` / `quiescence_search` | **explicit signature + `cache=False`** |
| `get_next_move` / `compute_full_corrected_*` / `apply_correction_*` | **lazy + `cache=True`**（首次搜尋時與遞迴一併編譯／命中） |
| UCI | `isready` 呼叫 `warmup_search_jit()` 一次（若 import 已 eager 編過則幾乎 no-op） |

| 階段 | import | search1 | total1 | search2 |
| :--- | ---: | ---: | ---: | ---: |
| **Cold** | ~156 s | ~0.8 s | **~158 s** | ~0.01 s |
| **Warm** | ~84 s | ~0.9 s | **~86 s** | ~0.01 s |

### 6.7 解讀

```text
原始 ~6–10 min
  → packed rook：eval/movegen warm 恢復；search 仍 ~6 min（jitclass）
  → 特化收斂：cold ~4 min
  → StructRef + 單 overload：cold ~2.5 min；warm ~1.5 min
  → 同 process 第二次：毫秒～數百毫秒
  → OPT / 遞迴 cache / 純 lazy 遞迴：未再壓低 total（部分反而變差）
```

Warm 剩餘 **~85 s** 當時幾乎全是 **每 process 重編 `_search` + `quiescence_search`**。  
此瓶頸已於 **2026-11-19** 透過遞迴簽名收斂（零 `.numba.unresolved$`）與 `engine_types.py` 靜態存取子徹底打通（見 §6.9，warm import 降至 **8.91 s**、含 warmup **~9.34 s**）。

---

## 7. 現行程式約束（寫 code 時的 checklist）

### 7.1 全域表

- [ ] 任何 `@njit` 會關閉的 **全域 ndarray** 必須 **`nbytes ≤ 1_000_000`** 且 C/F contiguous。
- [ ] Rook magic 維持 **packed**；禁止無打包的 64×4096 dense 表。
- [ ] 新增大表前先算 `shape.numel() * itemsize`，必要時拆表 / packed / 改參數傳入。

### 7.2 SearchContext

- [ ] 使用 **StructRef**（`engine_types.SearchContext` / `search_context_type`），**不要** 回復 jitclass；維持 `SearchContextType.preprocess_fields` 使用 `types.unliteral`。
- [ ] 新增欄位：同步 `search_context_spec`、factory 參數順序、`_construct_search_context_proxy`（80 欄位置參數建構子）與 proxy 欄位名列表；保持 C-contiguous。
- [ ] 純 Python 若需讀寫欄位：將純量加入 `_SCALAR_FIELDS` / `_SCALAR_ACCESSOR_GROUPS`（搭配 `_coerce_*` + 靜態 `@numba.njit(cache=True, nogil=True)` getter/setter），陣列加入 `_ARRAY_ACCESSOR_GROUPS`（禁止改回 `exec()`）。

### 7.3 遞迴與 cache

- [ ] `quiescence_search`、`_search`、`_lazy_smp_helper_loop_jit` 均維持 **顯式簽名 + `cache=True`**；其他熱路徑預設 **`cache=True`**。
- [ ] 遞迴呼叫禁止直接傳 Python `True`/`False` 字面量進會特化的參數；用 `_b_true`/`_b_false` 或已是 `bool` 的變數（且 **不要** 把 false 常量 helper `inline='always'`）。
- [ ] 深度 / αβ / ply 進 `_search` 前經 **`_i32`**；走子編碼經 **`_u16`**；`_lazy_smp_helper_loop_jit` 呼叫點維持 9 參數顯式簽名 `(..., int32, search_context_type, int32, uint64[::1], int32, uint8)`，並回傳 10 純量元組 `lazy_smp_helper_return_type`（`uint16, int32, uint64, uint64, uint64, int32, int32, boolean, boolean, int32`）。
- [ ] **不可回退防護**：每次更動遞迴函式簽名或呼叫點後，必須確認 LLVM IR 中 **0** `.numba.unresolved$` 且 §7.4 warm load 通過。

### 7.4 `_search` / QS / SMP disk cache 驗證閘門（2026-11-19 已全部通過；改動遞迴簽名後必重驗）

必須全部通過：

1. [x] `cache=True` 寫入 cold（`cannot_cache_count == 0`、`0` `.numba.unresolved`）。
2. [x] **新 process** warm load：**無** LLVM ERROR、無 abort（`cache_misses == 0`）。
3. [x] `n_overloads` 仍為 `1`（`quiescence_search`、`_search`、`_lazy_smp_helper_loop_jit` 與全部 `engine_types` 存取子）。
4. [x] depth≥3 smoke 與基線分數/走法合理（2026-11-19 驗證含 startpos depth-6 確定性一致 + Lazy SMP `num_threads=2` + `main.py` UCI 端到端）。
5. [x] 在本檔 §6 追加量測（見 §6.9）。

### 7.5 量測與文件

- [ ] 改動 JIT/cache 相關後，跑 §5.3 cold+warm，把數字 **追加** 到 §6。
- [ ] 重大結論同步本檔；索引見根目錄 `README.md`「專案文件導覽」。

---

## 8. 後續工作路線圖（優先序）

| 優先 | 項目 | 預期收益 | 風險 / 難度 |
| :---: | :--- | :--- | :--- |
| P0 | 維持本檔 checklist；禁止 rook dense / jitclass / `exec()` 存取子 / 遞迴 `.numba.unresolved$` 回歸 | 守住 ~9 s warm 啟動與 0-miss 快取 | 低 |
| P1 | ~~修復遞迴 + StructRef 的 disk cache~~ | **已完成（2026-11-19）**：Warm 從 ~86 s → **~9.3 s**（見 §6.9） | — |
| P1b | 非遞迴 search（顯式 stack）以便進一步壓縮單體 IR | 本方案對 cache 已非必要；若僅為縮減 cold 時間仍屬大改動 | 高（見 §6.8 NPS 教訓） |
| P2 | 拆 `_search` 為較小 njit 單元 | 縮短單次 cold LLVM、利於增量編譯 | 高 |
| P2 | 減少 eager 大簽名 import 成本（延遲到 first go / lazy import） | UCI `uci` 回應可再由 ~11 s 降至毫秒級；總量不變 | 中（產品體驗） |
| P3 | 常駐 prewarm daemon / CI 預熱 cache artifact | 開發與對戰啟動體驗（`UciEngine` 已共享 repo `__pycache__`） | 運維 |
| P3 | AOT（`pycc` 等）可行性調研 | 部署形態 | 高（生態限制多） |

---

## 9. 關鍵檔案索引

| 檔案 | JIT 相關職責 |
| :--- | :--- |
| `move_generator.py` | Packed rook/bishop magic、`get_*_attacks` 簽名 |
| `engine_types.py` | StructRef `SearchContext`、`search_context_type`、`cache=True` 靜態存取子與 `_construct_search_context_proxy` |
| `search.py` | `_search` / `quiescence_search` / `_lazy_smp_helper_loop_jit`（顯式簽名 + `cache=True`）、`_i32`/`_u16`/`_b_*` |
| `evaluation.py` 等 | 依賴 attack tables / 部分 context；維持 `cache=True` |
| `tools/match_core.py`、`tests/*.py` | `--backend uci` 共享 repo `__pycache__`（`UciEngine` 首次序列化協調）與 `--clear-cache` 顯式門控 |
| `scratch/jit_cache_experiment.py` | 系統性 cold/warm / cannot_cache |
| `scratch/_jit_warm_cold_once.py` | 快速 cold/warm 一鍵量測 |

---

## 10. 經驗法則（給後續 Agent / 開發者）

1. **先問「能不能 cache」再問「NPS」**——不能 cache 時每次重開都付滿額編譯稅。
2. **1 MB 全域表是硬上限**（Numba `10**6`），不是建議值。
3. **jitclass 不適合當跨 process 快取邊界上的參數型別**；長期狀態袋優先 StructRef / 純陣列參數，且 Python proxy 存取子與建構子不可用 `exec()` 或 `cache=False`。
4. **Literal 特化會複製整份巨型 IR**；遞迴 + 布林旗標尤其致命。
5. **`inline='always'` 與「去 Literal helper」互斥**（會把常量再內聯回去）。
6. **Eager `@njit(sig)` 把成本綁在 import**；看啟動時間請 profile import 圖。
7. **Warm 必須用新 process 驗證**；同 process 第二次搜尋永遠偏樂觀。
8. **遞迴 + cache 的生死線是 `call_internal` vs `call_unresolved`**——若遞迴呼叫簽名分歧產生 `.numba.unresolved$`，Numba `'object'` 快取重載會略過 `RuntimeLinker` 掃描而崩潰；一旦收斂到 `0` 個 `.numba.unresolved$` 並通過 §7.4 閘門，即可安全 `cache=True`。
9. **改動後用 cold/warm 數字說話**，並把列追加進 §6。

---

## 11. 修訂紀錄

| 日期 | 作者 / 情境 | 變更 |
| :--- | :--- | :--- |
| 2026-07-17 | JIT 啟動時間專案（本報告初版） | R1–R5 診斷；packed rook；StructRef；特化收斂；遞迴 cache=False；cold≈161s / warm≈89s |
| 2026-07-17 | 續優化輪 | OPT 實驗無效；遞迴 cache 全面確認崩潰；lazy 遞迴總時間變差；UCI `isready` warmup；現行 cold≈158s / warm≈86s |
| 2026-07-18 | 大工程：iterative QS | 備份 `archive/jit_backup_20260718_001523/`；QS 改非遞迴 + `cache=True` + stack 在 SearchContext；d15 NPS 基線 794k → 792k（≈中性）；warm JIT ~78s（`_search` 仍遞迴 `cache=False`） |
| 2026-07-18 | **回退 iterative QS** | 對戰持平但 **NPS 偏低**；`classical` / `classical_old` / `main` / `main_old` **統一還原**為 `archive/jit_backup_20260718_001523/`（遞迴 QS + `cache=False`） |
| 2026-07-30 | 搜尋診斷 opt-in | `SearchContext` 尾端新增 `diag_enabled`；正式搜尋不再寫診斷 counters，工具明確啟用。StructRef schema 變更會使既有相關 cache 失效一次；遞迴 `_search` / QS 仍為 `cache=False`。 |
| 2026-11-19 | **全鏈 disk cache 啟用（`classical/`）** | `search.py`（QS / `_search` / `_lazy_smp_helper_loop_jit` 顯式簽名 + `cache=True`，`0` `.numba.unresolved$`）、`engine_types.py`（26 靜態 `cache=True` 存取子 + `_construct_search_context_proxy`）、`tools/match_core.py` 與 `tests/` 快取衛生；高負載 warm import **8.91 s**、含 warmup **9.34 s**；閒置複測 warm import **5.77 s**（warmup **0.25 s**）、`main.py` UCI `readyok` **5.93 s**、`bench_nps_perft.py` **548,276 NPS**；同步 `classical_old/` 並通過 `test_sync_classical_old`。 |
| 2026-11-19 | **SF19 Lazy SMP 對齊（`classical/search.py`）** | `lazy_smp_helper_return_type` 擴充為 10 純量元組（`_lazy_smp_helper_loop_jit` 裝飾器移至第 `4259` 行、維持 9 參數顯式簽名與 `cache=True`）；冷編譯驗證 `n_overloads=1`、`0` `.numba.unresolved`（未另測冷編譯耗時）；跨進程 Warm 複測 `warm_import_s=6.038–6.188 s`、`warm_warmup_s=0.256–0.327 s`、`n_overloads=1`、`cache_hits=1`、`warnings=0`；`classical_old/` 未動。 |
| 2026-11-22 | **Wave 2 架構優化與 `.nbi` 特化收斂（`classical/`）** | `SearchContext` 將 14 條 `pawn_table_*` 合併為單一 64B Cache-Line AoS 結構陣列 `pawn_table`（Python 端保留 14 個相容 `@property` 視圖）並移除死緩衝 `aggressor_cache`/`victim_cache`（欄位 `80 → 65`）；`tt_entry_dtype` 對調 `is_pv` 與 `best_move` 修復 offset-11 未對齊；收斂多重特化（`evaluate_shelter_aligned` 24→2、`is_square_attacked` 13→1、`get_pinned_pieces` 4→1、`update_continuation_history` 5→1、`store_tt` 6→3、`_see_ge_jit` 12→7）；`_search`、`quiescence_search`、`_lazy_smp_helper_loop_jit` 維持 `n_overloads=1` 與 `0` `.numba.unresolved$`；跨進程 Warm 載入 `warm_import=8.08s`、`warmup=1.50s`（基準腳本 warmup `0.38s`），96 項單元測試熱跑 `21.39s` 全過，20 盤面 Depth 10 × 5 次節點數 `1,056,156` 100% 恆等，中位數均值 NPS `458,684 → 601,128`（**+31.05%**）。 |
| 2026-12-07 | **M1 重構（Hooks 剪枝、Eval/Movegen 去重、`DEFAULT_EVAL_WEIGHTS` 單簽名收斂）** | 基於 Wave C-4 基準（`9d3b3e3`）清除 `DIAG_*` / `ctx.tune[]` / 9 動態開關 / `follow_pv` / `ALPHA_RAISE_*` 與 `use_ew` 雙重特化，統一黑白 `pawns`/`endgame`/`evaluation`/`move_generator`；`classical/*.py` 行數 `17,008 → 13,539`（`-20.4%`）；冷編譯 `393.66s`（`253` `.nb[ic]`，`106.65 MiB`）、Warm 複測（修正後）`5.98s + 0.21s = 6.19s`（`0` misses / `0` `.numba.unresolved$`）；20 FEN D10 與 50 FEN D13 均 `0` 誤差（50 FEN D13 1T NPS `259,257` vs `261,044`，`0.993x`）；保留核心 `pytest` 313 項全過。 |
| 2026-12-07 | **M2 重構（BMI2 PEXT + Mailbox + 64B `UndoStack` + 64B `SearchStack` AoS）** | 新增硬體 `cttz`、`HAS_FAST_BMI2` / `pext_u64` 與打包 Bishop/Rook 滑子表（`41,984 B` + `819,200 B` + Magic fallback）；將 `board[64]` Mailbox 嵌入 `game_state[10:18]` 並以零 NRT `mb_get`/`mb_set` 實作 `make_move_undo`/`unmake_move_undo` + 64B `UndoStack`；以 64B `SearchStack` AoS 取代 17 條每層 1D 陣列（`SearchContext` `54 → 39` 欄）。`classical/*.py` `13,557` 行（較基準 `-20.3%`）；冷編譯 `374.63s`（`262` `.nb[ic]`，**`92.60 MiB`**，較 M1 `-13.2%`）、Warm `10.77s`（`hits=1, misses=0`、`0` `.numba.unresolved$`）；50 FEN D13 `50/50` `0` 誤差（`3,994,366` nodes，整體 `0.986x`）；微基準全線大幅領先（`is_square_attacked 1.614x`、`score_captures_lazy 1.444x`、`is_move_pseudo_legal 1.347x`、`Make/Unmake 1.326x`、`score_quiets 1.324x`、`PEXT 1.312x`、`SearchStack AoS 1.243x`、`Endgame D13 1.156x`）；核心 `pytest` `313 passed`、`main.py` UCI 通過。 |
| 2026-12-08 | **M3 重構（Eval 迴圈融合、NRT 消除、KPK JIT、MovePicker Fast-Path、8 波平行冷編譯）** | 融合 `evaluation.py` 側邊迴圈為單次 `inline='always'` helper；`move_generator`/`see`/`search_heuristics`/`endgame` 顯式單簽名收斂並以 `@njit` `_build_kpk_bitbase_jit` 消除 ~4s 暖啟動；`search.py` 與 `search_heuristics.py` 消除節點級 `[ply]` slice 與迴圈內 StructRef NRT 參考計數、內聯 MovePicker `STAGE_GOOD_QUIETS`/`STAGE_BAD_CAPTURES`/`STAGE_BAD_QUIETS` 與 QSearch 無促升 fast-SEE 短路、去重 O(1) Pre-make legality；新增 8 波無競爭拓撲平行編譯器 `parallel_warmup.py`。`classical/*.py` `14,317` 行（含 `parallel_warmup.py` `+529` 行，較基準淨減 `-15.8%`）；平行冷編譯 **`268.82s`**（較 M1 `-31.7%`、較 M2 `-28.2%`；`292` `.nb[ic]`、**`82.08 MiB`**、`0` warnings）；Warm 重載 **`4.28s`**（較 M2 `-60.3%`）；50 FEN D13 **`50/50` `0` 誤差**，1T NPS **`546,732` vs `465,699`（`1.174x`）**；核心 `pytest` `313 passed`、`main.py` UCI `3.49–3.63s` 通過。 |

### 6.8 Iterative QSearch（2026-07-18）— 已回退

| 項目 | 內容 |
| :--- | :--- |
| 備份 | `archive/jit_backup_20260718_001523/`（search / engine_types / move_generator / main 等） |
| 作法 | `quiescence_search` 改 **stack 狀態機**（phase 0/1/2/3），**無自遞迴** |
| stack 儲存 | `SearchContext.qs_i32/u64/u16/bool/i8/u8`（勿用 module global：Numba 會 readonly） |
| decorator | `@njit(..., cache=True)` — 可落盤 |
| d15 NPS | baseline **794 086** → after **792 219**（差 **&lt;0.3%**） |
| d15 best | 皆 `e2e4`；d1–d12 info nodes **與基線一致** |
| JIT cold/warm | cold total≈158s；warm≈78s（仍由 **`_search` 遞迴重編** 主導） |

#### 對戰與回退決策

| 對戰 | 結果 | NPS（主統計 mean） |
| :--- | :--- | :--- |
| New_IterQS vs Old_classical · 300@150k · c8 | New **154.5–145.5**（+10 Elo, CI 跨 0） | New **435k** vs Old **456k**（**−4.6%**，顯著） |
| New_IterQS vs Mid_RecQS · 300@150k · c6 | New **150.5–149.5**（+1 Elo, 實質持平） | New **526k** vs Mid **539k**（**−2.4%**） |

**結論：** 強度無顯著提升，實戰 NPS 穩定偏低 → **放棄 iterative QS**，工作樹還原為備份（遞迴 `quiescence_search`，`cache=False`）。  
`classical` 與 `classical_old` 已邏輯一致（後者僅 import 路徑為 `classical_old`）。

**未完成（仍有效）：** `_search` 非遞迴化（或修好遞迴 disk cache）。完成前 warm 難以再壓到數秒。

量測腳本：`scratch/nps_d15_bench.py`、結果 JSON：`scratch/nps_d15_baseline.json`、`scratch/nps_d15_after_qs_ctx_stack.json`。  
對戰 PGN：`tournament_analysis/match_iterqs_vs_old_300_150k.pgn`、`match_iterqs_vs_mid_300_150k.pgn`。

### 6.9 全鏈 disk cache 啟用與 §7.4 閘門通過（2026-11-19，**採用**）

> [!NOTE]
> 以下所有耗時量測皆於 **使用者主機處於高負載** 狀態下執行（Python 3.10.6 + Numba 0.61.2）；`classical_old/`（及 `nnue/`、`.ipynb`）維持凍結對戰基準未做任何修改，僅調整 `chess_engine/classical/`、`tools/` 與 `tests/`。

#### 1. `.numba.unresolved$` 根因與機理解析（Numba 源碼實證）

* **Lowering 階（`numba/core/lowering.py` `_lower_call_RecursiveCall`）**：遞迴呼叫 lowering 時，Numba 以 `mangler(rec_ov.qualname, signature.args, abi_tags=abi_tags, uid=rec_ov.uid)` 組出 `mangled_name`。僅當 `self.builder.function.name.startswith(mangled_name)`（即呼叫簽名與當前編譯的 overload 完全一致）時，才呼叫 `self.context.call_internal(...)`（直接 LLVM 內部呼叫，**零**未解析全域符號）；一旦分歧（例如 `Literal[bool]`、`int64` 或 StructRef 欄位型別未 `unliteral`），則走 `self.context.call_unresolved(...)`（`codegen.py` `insert_unresolved_ref`），插入外部全域變數 `.numba.unresolved$<mangled_name>`。
* **Codegen / Disk Cache 重載階（`numba/core/codegen.py` `CPUCodeLibrary._unserialize` & `RuntimeLinker`）**：
  * 冷編譯結束時，`JITCodeLibrary._finalize_specific()` 會對當時保存完整 IR 的 `self._final_module` 執行 `_scan_and_fix_unresolved_refs(self._final_module)`，由 `RuntimeLinker`（`scan_unresolved_symbols` / `scan_defined_symbols` / `resolve`）補齊 `.numba.unresolved$*`。
  * 反之在暖重載（`CPUCodeLibrary._unserialize`，`kind == 'object'`）時，Numba 將 `object_code` 放入 object cache、把 `shared_bitcode` 解析至 `self._shared_module` 後呼叫 `_finalize_final_module()`，但此時的 `self._final_module` 仍是 `CPUCodeLibrary.__init__` 建立的**空模組**！因此 `RuntimeLinker` 掃不到已快取目標碼裡的 `.numba.unresolved$*` 外部符號，導致 MCJIT `finalize_object()` 直接 `LLVM ERROR: Symbol not found: .numba.unresolved$...`。
* **為什麼本次可安全開啟**：所有遞迴呼叫（`quiescence_search`、`_search`）皆已透過 `_i32`/`_u16`/`_b_true`/`_b_false`（`inline='never'`）與 `SearchContextType.preprocess_fields(unliteral)` 收斂為單一簽名，`_lower_call_RecursiveCall` 100% 走 `call_internal`，LLVM IR 產出 **`0`** 條 `.numba.unresolved$`。

#### 2. 本輪修復內容（`classical/` + `tools/` + `tests/`）

| 模組 | 變更摘要 |
| :--- | :--- |
| `chess_engine/classical/search.py` | `quiescence_search`、`_search`、`_lazy_smp_helper_loop_jit` 全面啟用 `cache=True`；新增 `lazy_smp_helper_return_type` 與 `_lazy_smp_helper_loop_jit` 9 參數顯式簽名（對齊 `warmup_search_jit` 與 `_helper_worker`；後於同日 SF19 Lazy SMP 對齊將 `lazy_smp_helper_return_type` 由 6 元組擴充為 10 純量元組，9 輸入參數簽名不變）；20 個 `@numba.njit` 裝飾器 `cache=False` 計數降為 `0`；`warmup_search_jit` fallback TT 改為 `1` MB。 |
| `chess_engine/classical/engine_types.py` | 維持 80 欄 `search_context_spec` 順序/型別/C-連續不變；以 26 個靜態型別分組 `@numba.njit(cache=True, nogil=True)` 存取子（5 組純量 getter/setter + `_coerce_*` 強制 1 overload，與 16 個回傳 live ndarray 的陣列 getter）取代 `exec()` `cache=False` 屬性；新增 `@numba.njit(cache=True)` `_construct_search_context_proxy` 消除每進程 ~5.8–6.7 s `StructRefProxy.__new__` 未快取重編。 |
| `tools/match_core.py`、`tools/run_dual_lmr_match.py`、`tests/{perft,test_puzzle,test_search,test_search_old,test_search_param_sweep}.py` | 移除 `UciEngine` 強制建立/刪除空 `tempfile.mkdtemp()` `NUMBA_CACHE_DIR` 的行為，改為共享持久 `__pycache__` 並對 `.py` 首次冷啟動做 per-`(script_path, cache_dir)` 序列化協調（`init_timeout_s = max(30.0, self.search_timeout_s)`）；清除無條件/預設清快取呼叫，統一收斂至 `--clear-cache` 顯式參數並延遲重型 JIT import。 |

#### 3. 實測數據與 §7.4 閘門驗證結果

**A. `engine_types.py` 獨立驗證（不 import `search.py`）：**

| 階段 | import | ctx | checks | total | dispatchers | max_overloads | warnings |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Cold**（清 `engine_types.*.nb*`） | 1.250 s | 13.393 s | 3.605 s | **19.680 s** | 27 | 1 | 0 |
| **Warm**（新 process） | 1.247 s | 1.603 s | 0.300 s | **3.281 s** | 27（`hits=1, misses=0`） | 1 | 0 |

* 磁碟 `.nbi`：`nbi_count=27`，`bad_nbi_overloads=[]`。

**B. 全鏈 `search.py` Cold → Warm 跨進程驗證（清 `chess_engine/classical/__pycache__/*.nb[ic]` 後）：**

| 階段 / 項目 | 實測結果 |
| :--- | :--- |
| **Cold**（`task-90`） | 成功產出 `quiescence_search`（3.80 MB `.nbc`）、`_search`（6.86 MB `.nbc`）、`_lazy_smp_helper_loop_jit`（5.11 MB `.nbc`）及 25/27 `engine_types` dispatchers；上述 3 函式 LLVM IR **`.numba.unresolved` = 0**；`ROOK_ATTACKS.nbytes=819200`（`<= 1_000_000`）、`BISHOP_ATTACKS.nbytes=262144`。（注：`task-90` 因驗證腳本在讀取最後 2 個未觸發陣列前斷言 25 vs 27 `.nbi` 而結束；剩餘 2 個 getter 於 Warm-1 補齊。） |
| **Warm-1**（`task-138`） | `import_s=10.9941s`、`warmup_s=1.1974s`（補齊剩餘 2 個 `engine_types` getter）。 |
| **Pure Warm-2**（`task-147`，新 process，`0` misses） | `import_s=8.9087s`、`ctx_s=0.0571s`、`warmup_s=0.4323s`、`search1_s=0.0457s`、`search2_s=0.0503s`；`cannot_cache_count=0`、`numba_warning_count=0`、`all_warning_count=0`、`typeof(ctx) == search_context_type` OK。 |
| **On-disk `.nbi` & Hit/Miss** | `search.quiescence_search-500.py310.nbi`、`search._search-1199.py310.nbi`、`search._lazy_smp_helper_loop_jit-4216.py310.nbi`（SF19 Lazy SMP 對齊後行號更新為 `-4259`：`search._lazy_smp_helper_loop_jit-4259.py310.nbi` / `.nbc`）及全部 27 個 `engine_types.*.nbi` 皆為 **`n_overloads == 1`**；`et_total_hits=27, et_total_misses=0`；`quiescence_search` / `_search` / `_lazy_smp_helper_loop_jit` / `_construct_search_context_proxy` 皆 `hits=1, misses=0`。 |
| **搜尋語義與 Lazy SMP 一致性** | `startpos` depth-6（`task-138 == task-147`）：`e2e3`、`score=46`、`s_nodes=4153`、`q_nodes=2428`、`tt_hits=440`、`comp_depth=6`（`0.0523s`）；Lazy SMP `num_threads=2`：`startpos` 合法走步（`e2e4`/`g1f3`, `comp_depth=6`），`mate_in_2` 解出 `d5f6`（`score=29997`, `comp_depth=6`）。 |
| **`main.py` UCI 端到端 Warm**（`task-151`） | `OwnBook=true`：`uciok=10.8047s`、`readyok=11.2306s`（`0.4259s`）、`bestmove e2e4` @ `11.4362s`（`rc=0`）；`OwnBook=false` `go depth 5`：`uciok=11.2022s`、`readyok=11.659s`（`0.4568s`）、`bestmove g1f3`（`2096` nodes, `cp 31`）@ `12.1499s`（`rc=0`）。 |
| **並發 `UciEngine` Warm**（`tools/match_core.py`, `task-171`） | 2 worker 並發啟動耗時 `19.237s`，雙雙回傳 `g1f3`（`2096` nodes），`.nbi` 數量不變（`131 -> 131`）。 |
| **批次單元測試**（`pytest` 19 檔） | `task-153`（排除 `test_vision_and_assistant.py` 與 `test_search_param_sweep.py`）：`182 passed, 1 failed`（`348.93s`），唯一失敗為既有的 `test_lazy_smp.py` `kiwipete` d9 多執行緒共享 TT 節點波動（`48613 not > 52683`）；緊接單跑 `pytest -v tests/test_lazy_smp.py`（`task-167`）：**`4 passed in 10.46s`**。 |

**結論：** Warm 啟動時間由 2026-07 基線的 **~86 s** 降至 **~9.34 s**（高負載，`import_s=8.91s + warmup_s=0.43s`，約 **9×** 加速），全數 §7.4 閘門通過且搜尋結果確定性一致。

#### 4. 閒置主機複測與 `classical_old/` 同步（2026-11-19）

在主機回復閒置後對同一份 `classical/` 快取進行獨立順序複測，並完成 `classical_old/` 基準同步：

| 項目 | 閒置實測結果 |
| :--- | :--- |
| **Warm 啟動**（新 process + 64 MB TT + `warmup_search_jit` + 2× `startpos` d6） | `import_s=5.7658s`（**~5.77 s**）、`ctx_s=0.0576s`、`warmup_s=0.2547s`（**~0.25 s**）、`search1_s=0.0386s`、`search2_s=0.0327s`；`e2e3`（`score=46`, `sn=4153`, `qn=2428`, `tt=440`, `d=6`）；`dispatchers_checked=95`、`cache_hits=43`、`cache_misses=0`、`numba_warnings=0`、`all_warnings=0`。 |
| **`main.py` UCI Warm** | `OwnBook=true`：`uciok=6.3316s`、`readyok=6.5548s`（delta `0.2232s`）、`bestmove e2e4` @ `6.6093s`；`OwnBook=false` `go depth 5`：`uciok=5.7035s`、`readyok=5.9271s`（**~5.93 s**，delta `0.2236s`）、`bestmove g1f3`（`2096` nodes, `cp 31`）@ `5.9915s`（`rc=0`）。 |
| **批次 `pytest`（19 檔）** | `182 passed, 1 failed in 53.85s`（唯一失敗為 `test_lazy_smp.py` `kiwipete` 4-thread `51995` vs 1-thread `52683` TT 波動）；單跑 `tests/test_lazy_smp.py`：**`4 passed in 6.91s`**。 |
| **Perft d1–5 與快取保留** | `python -m tests.perft perft --depth 5`：`rc=0`、Depth 1–5 全數 `OK`（`5,072,212` nodes、`0.086864s`、`58,392,410 NPS`）；`classical/__pycache__` 保留並新增 perft 快取（`nbi: 131->132`, `nbc: 242->245`）。 |
| **閒置 NPS 基準**（`tools/bench_nps_perft.py` d15, 5 runs/pos） | `Total Time: 3.8321s | Total Nodes: 2101072 | Overall NPS: 548,276`（`startpos` `568,145`, `kiwipete` `503,414`, Pos3 `868,996`, Pos4 `489,751`, Pos5 `506,536`, Pos6 `578,728`）。 |
| **同步前對戰驗證**（`tools/tournament.py --games 20 --nodes 30000 --concurrency 6`） | Kiwipete d14 暖身節點完全一致：**`340,166 == 340,166`**（`New: 2.0s / 215,803 nps` vs `Old: 21.4s / 76,237 nps`）；10/10 對稱局 **`10.0 - 10.0`**（`6W 8D 6L`, `Elo difference: -0.00 ±117.95`, `LLR=0.00`）。 |
| **`classical_old/` 同步** | 已執行 `python tools/sync_classical_old.py --sync`（更新 `engine_types.py`、`search.py`）、`--diff` 確認邏輯一致，且 `python -m unittest tests.test_sync_classical_old` 通過。（依使用者指示跳過額外冗長測試與 `classical_old` 完整暖啟動複測，直接完成文件更新與提交。） |
| **SF19 Lazy SMP 對齊複測**（同日稍晚，僅更新 `classical/search.py`） | `lazy_smp_helper_return_type` 擴充為 10 純量元組（`_lazy_smp_helper_loop_jit` 裝飾器行號 `4259`，維持 9 參數顯式簽名與 `cache=True`）；冷編譯驗證 `_search` / `quiescence_search` / `_lazy_smp_helper_loop_jit` 皆 **`n_overloads=1`**、LLVM IR **`.numba.unresolved` = 0**、`warnings=0`（該輪未另測冷編譯總耗時）；兩次獨立新進程 Warm 複測：`warm_import_s = 6.038–6.188 s`、`warm_warmup_s = 0.256–0.327 s`、`n_overloads=1`、`cache_hits=1`、`cache_misses=0`、`warnings=0`、`ROOK_ATTACKS.nbytes=819200`；磁碟 `.nbc`（`search.quiescence_search-500.py310.nbc`、`search._search-1199.py310.nbc`、`search._lazy_smp_helper_loop_jit-4259.py310.nbc`）均 `0` `.numba.unresolved`；`classical_old/` 維持凍結未同步。 |

### 6.10 M1 重構階段量測（2026-12-07）

> [!NOTE]
> 以 Wave C-4 回退基準（`9d3b3e3`）起算，完成 **M1-A**（搜尋診斷／動態開關／`ctx.tune[]`／`follow_pv`／`ALPHA_RAISE_*` 剪枝）、**M1-B**（`DEFAULT_EVAL_WEIGHTS` 單簽名收斂 + 移除 `use_ew` 分支與 `pawns`/`endgame`/`evaluation` 黑白重複）、**M1-C**（`move_generator` 黑白重複統一，保留 `ROOK_ATTACKS = 819,200 B`）。`chess_engine/classical_old/` 維持凍結未改動。

| 項目 | 實測結果 |
| :--- | :--- |
| **行數變化（`chess_engine/classical/*.py`）** | `17,008 → 13,539` 行（**`-3,469` 行 / `-20.4%`**；`search.py -1,450`、`move_generator.py -631`、`evaluation.py -501`、`constants.py -275`、`endgame.py -249`、`engine_types.py -187`、`pawns.py -112`、`search_heuristics.py -56`、`material.py -8`）。 |
| **Cold 編譯**（清 `653` `.nb[ic]` 後，`verify_m1_parity.py --mode cold`） | `import=377.27s`、`warmup_search_jit=16.38s`、總計 **`393.66s`**；產出 **`253`** 個 `.nb[ic]`（**`106.65 MiB`**）；`_search` / `quiescence_search` / `_lazy_smp_helper_loop_jit` / `_evaluate_position_jit` 全數 `n_overloads=1`、`.numba.unresolved$=0`、`warnings=0`。 |
| **Warm 跨進程重載**（含最終 `evaluation.py` 單欄無狀態保護修復後，`verify_m1_parity.py --mode warm`） | `import=5.98s`、`warmup_search_jit=0.21s`、總計 **`6.19s`**（先前 `evaluation.py` 修正前為 `9.67s + 1.58s = 11.25s`）；4 主 dispatcher 皆 `n_overloads=1`、`cache_misses=0`、`asm_unresolved=0`、`warnings=0`。（跑完完整 `pytest` 後 `classical/__pycache__` 共 `364` 個 `.nb[ic]` / `178.45 MiB`。） |
| **Eval / Movegen / Perft 等價性** | `106` FEN 評估比對 `0` 誤差（`1` overload）；`140` 盤面有序走法生成比對 `0` 誤差；Startpos Perft d5 = **`4,865,609`**（`0.67s`）；Kiwipete Perft d5 = **`193,690,690`**（`1.77s`）。 |
| **搜尋樹等價與 1T NPS**（對照凍結 `classical_old/`，雙端皆已 `warmup_search_jit()`） | `20` FEN Depth 10：**`20/20`（`0` 誤差）**，3-pass 交錯 Depth 11（`2,022,543` nodes）：New `210,324` vs Old `211,592`（`0.994x`）；**擴展基準 `50` FEN Depth 13（`3,994,366` nodes）**：**`50/50`（`0` 誤差）**，1T NPS New **`259,257`**（`15.41s`）vs Old **`261,044`**（`15.30s`），比值 **`0.993x`**。 |
| **保留核心 `pytest` 單進程批次** | **`313 passed in 40.48s`**（排除 8 檔：舊診斷／調參／Tkinter 套件 `test_diagnostics.py`、`test_search_param_registry.py`、`test_search_param_sweep.py`、`test_tunable_eval_parity.py`、`test_vision_and_assistant.py`、`test_tune_stats.py`，以及無關 M1 且受 `nnue/core.py` 既有 `perft` 快取簽名 bug 影響的 `test_puzzle_nn.py` 與 NNUE 專屬 `test_nnue_validation.py`）。 |
| **`main.py` UCI 端到端煙霧測試** | `OwnBook=true`：`rc=0`、`elapsed=7.68s`、`uciok`、`readyok`、`bestmove d2d4`；`OwnBook=false` (`go depth 5`)：`rc=0`、`elapsed=7.20s`、`uciok`、`readyok`、`bestmove e2e3`（`1085` nodes、`cp 57`）。 |

### 6.11 M2 重構階段量測（2026-12-07）

> [!NOTE]
> 在 M1（`a5ce3c1`）之上完成 **M2-A**（硬體 `cttz`、`HAS_FAST_BMI2` 自動偵測 BMI2 `PEXT` + 打包 Bishop/Rook 與 Magic fallback）、**M2-B**（`game_state[10:18]` Mailbox + 零 NRT `mb_get`/`mb_set` + 64B `UndoStack`）、**M2-C**（64B `SearchStack` AoS + `SearchContext` `54 → 39` 欄）。`chess_engine/classical_old/` 維持凍結未改動。

| 項目 | 實測結果 |
| :--- | :--- |
| **行數變化（`chess_engine/classical/*.py`）** | `13,539 → 13,557` 行（較 M1 `+18` 行，較 Wave C-4 基準 `17,008` **淨減 `-3,451` 行 / `-20.3%`**；`engine_types.py -38`、`board_operations.py -9`、`bitboard_utils.py +28`、`move_generator.py +14`、`search_heuristics.py +8`、`search.py +7`、`core.py +4`、`constants.py +2`、`fen_parser.py +2`）。 |
| **Cold 編譯**（清 `classical/__pycache__/*.nb[ic]` 後，`verify_parity_50_d13.py --mode cold`） | `import=361.80s`、`warmup_search_jit=12.83s`、總計 **`374.63s`**；產出 **`262`** 個 `.nb[ic]`（**`92.60 MiB`**，較 M1 `106.65 MiB` `-13.2%`）；`ROOK_ATTACKS=819,200 B`、`BISHOP_ATTACKS=41,984 B`（皆 ≤ `1 MB`）；4 主 dispatcher 全數 `n_overloads=1`、`.numba.unresolved$=0`、`warnings=0`。 |
| **Warm 跨進程重載**（`verify_parity_50_d13.py --mode warm`） | `import=9.46s`、`warmup_search_jit=1.31s`、總計 **`10.77s`**；4 主 dispatcher 全數 `n_overloads=1`、`cache_hits=1`、`cache_misses=0`、`asm_unresolved=0`、`warnings=0`。 |
| **搜尋樹等價與 50 FEN Depth-13**（對照凍結 `classical_old/`，`verify_parity_50_d13.py --mode parity --depth 13`） | **`50/50`（`0` 誤差）**，總節點數 `3,994,366`；1T 實測 New **`461,394` NPS**（`8.66s`）vs Old **`468,109` NPS**（`8.53s`），比值 **`0.986x`**；分盤面中 `Endgame` **`1.156x`**、`RookEnd` **`1.025x`**、`PawnEnd` `0.989x`、`Middle` `0.924x`、`Kiwipete` `0.809x`。 |
| **Perft d5 與 M2 元件微基準** | Startpos Perft d5 = **`4,865,609`**；Kiwipete Perft d5 = **`193,690,690`**（New `2.071s` vs Old `2.221s`，**`1.072x`**）；`is_square_attacked` **`1.614x`**、`score_captures_lazy` **`1.444x`**、`is_move_pseudo_legal` **`1.347x`**、`Make+Unmake 5M` **`1.326x`**（`0.250s` vs `0.331s`）、`score_quiets` **`1.324x`**、PEXT Sliders 20M **`1.312x`**、`SearchStack` AoS vs SoA 20M **`1.243x`**、`gen_captures` **`1.213x`**、`_see_ge_jit` **`1.047x`**。 |
| **核心 `pytest` 單進程批次** | **`313 passed in 40.24s`**（已更新 3 處 M2-C `SearchStack` 契約測試；排除同樣 8 檔：舊診斷／調參／Tkinter `test_diagnostics.py`、`test_search_param_registry.py`、`test_search_param_sweep.py`、`test_tunable_eval_parity.py`、`test_vision_and_assistant.py`、`test_tune_stats.py`，以及 `nnue/core.py` 既有 `perft` 快取 bug 相關 `test_puzzle_nn.py` 與 `test_nnue_validation.py`）。 |
| **`main.py` UCI 端到端煙霧測試** | `OwnBook=true`：`rc=0`、`elapsed=6.94s`、`uciok`、`readyok`、`bestmove e2e4`；`OwnBook=false` (`go depth 5`)：`rc=0`、`elapsed=6.89s`、`uciok`、`readyok`、`bestmove e2e3`（`1085` nodes、`cp 57`、`18 ms`）。 |

**M2 關鍵 JIT 發現與 M3 瓶頸定位：**
1. **Numba NRT `.view(np.int8)` 陷阱（已於 M2 修復）**：在非內聯 `@njit` 函式內使用 `game_state[10:18].view(np.int8)` 會破壞 Numba `refprune` pass，導致所有陣列參數被插入 `NRT_incref`/`NRT_decref` 原子計數（每對 make+unmake +28 次 NRT 呼叫、D13 曾跌至 `0.855x`）；改以 `@njit(inline='always')` 位元位移輔助函式 `mb_get`/`mb_set` 存取打包於 `game_state[10:18]` 之 8 個 `uint64` 後，NRT 降為 `0`，`Make+Unmake` 提升至 **`1.326x`**、D13 回升至 `0.986x`。
2. **M3 頭號效能瓶頸**：48 子盤面混合實戰評估微基準（`Eval+Make/Unmake`）New 僅 **`0.722x`**（純 Eval 部分 **`0.675x`**），源自 M1-B `evaluation.py` 將 `_eval_side_pieces`（29 參數、14 元組回傳）、`_eval_side_threats`、`evaluate_king_safety` 等拆成 11 個未內聯函式，造成 Win64 堆疊溢位傳參與每輪 **37 次 NRT 原子操作**；另 `quiescence_search` 函式開頭預先提升 `ss_qs`/`undo_stack_qs` 在 TT/stand-pat 提早返回路徑新增 18 次 `NRT_decref`（`101` vs `83`）。上述項目留待 **M3** 與 StructRef 陣列欄位攤平及 `1/3` 編譯時間最佳化一併消除。

### 6.12 M3 重構階段量測（2026-12-08）

> [!NOTE]
> 在 M2（`8592240`）之上完成 **M3-A1**（`evaluation.py` 側邊評估融合為 `inline='always'` helper）、**M3-A2**（`move_generator` / `see` / `search_heuristics` 單簽名收斂）、**M3-B1..B3**（`@njit` `_build_kpk_bitbase_jit`、`_score_quiets_core` `inline='never'`、`_search` 與 `search_heuristics` StructRef NRT 消除、MovePicker fast-path、QSearch `pinned_us/them` 延遲 + 無促升 fast-SEE 短路、Pre-make legality 去重），以及 **M3-C**（新增 `parallel_warmup.py` 8 波無競爭拓撲平行冷編譯器）；同時更新 `tests/test_search_core_contracts.py` 與 `tests/test_wave1b_fixes.py` 共 3 處源碼契約斷言。`chess_engine/classical_old/` 維持凍結未改動。

| 項目 | 實測結果 |
| :--- | :--- |
| **變更檔案與行數（`chess_engine/classical/*.py`）** | `evaluation.py`、`move_generator.py`、`see.py`、`search_heuristics.py`、`endgame.py`、`search.py`、新增 `parallel_warmup.py`（`529` 行），共 22 檔 **`14,317` 行**（較 M2 `13,557` `+760` 行；較 Wave C-4 基準 `17,008` 仍淨減 **`-2,691` 行 / `-15.8%`**）。 |
| **8 波拓撲平行 Cold 編譯**（`python -m chess_engine.classical.parallel_warmup --clear-cache --workers 4`） | 總計 **`268.82s`**（較 M1 `393.66s` **`-31.7%`**、較 M2 `374.63s` **`-28.2%`**）：Waves 1–7 合計 `86.75s`（`Wave 1=4.65s`, `Wave 2=2.02s`, `Wave 3=4.75s`, `Wave 4=19.93s`, `Wave 5=4.41s`, `Wave 6=14.68s`, `Wave 7 evaluation=36.31s`），Wave 8 主進程 `search_import=180.06s` / `search_main=1.42s` / `search_smp=0.01s`；產出 **`292`** 個 `.nb[ic]`（**`82.08 MiB`**，較 M1 `106.65 MiB` **`-23.0%`**）；`warnings=0`、`.numba.unresolved$=0`。 |
| **Warm 跨進程重載**（`verify_parity_50_d13.py --mode warm`） | `import=3.41s`、`warmup_search_jit=0.88s`、總計 **`4.28s`**（較 M2 `10.77s` **`-60.3%`**，受惠於 `_build_kpk_bitbase_jit` 快取化消除 ~4s import 開銷）；4 主 dispatcher 全數 `n_overloads=1`、`cache_hits=1`、`cache_misses=0`、`asm_unresolved=0`、`warnings=0`。 |
| **搜尋樹等價與 50 FEN Depth-13**（對照凍結 `classical_old/`，`verify_parity_50_d13.py --mode parity --depth 13`） | **`50/50`（`0` 誤差）**，總節點數 `3,994,366`；1T 實測 New **`546,732` NPS**（`7.31s`）vs Old **`465,699` NPS**（`8.58s`），比值 **`1.174x`**（較 M2 `0.986x` 實質突破，另 M3-A1 `Eval+Make/Unmake` 48 子盤面微基準由 `0.722x` 升至 **`1.197x`**）。 |
| **核心 `pytest` 單進程批次** | **`313 passed in 33.96s`**（排除同樣 8 檔：`test_diagnostics.py`、`test_search_param_registry.py`、`test_search_param_sweep.py`、`test_tunable_eval_parity.py`、`test_vision_and_assistant.py`、`test_tune_stats.py`、`test_puzzle_nn.py`、`test_nnue_validation.py`）。 |
| **`main.py` UCI 端到端煙霧測試** | `OwnBook=true`：`rc=0`、`elapsed=3.63s`、`uciok`、`readyok`、`bestmove d2d4`；`OwnBook=false` (`go depth 5`)：`rc=0`、`elapsed=3.49s`、`uciok`、`readyok`、`bestmove e2e3`（`1085` nodes、`cp 57`、`154 ms`）。 |

**M3 關鍵發現與 M4 後續目標：**
1. **Eager Explicit-Signature Import 效應**：`@njit(explicit_sig, cache=True)` 會在 `import` 當下同步完成編譯；`search.py` 內含 6 個顯式簽名函式（`quiescence_search`、`_compute_in_check_evasion_info`、`_update_tt_fail_high_history`、`_update_post_search_heuristics`、`_search`、`_lazy_smp_helper_loop_jit`），因此若在冷快取下於多進程同時 `import chess_engine.classical.search` 會互相競爭寫入同一批 `.nbc` 並重複編譯，必須於 Wave 1–7 完成所有依賴快取後由 Wave 8 單次 `import` 完成（Wave 8a 單獨佔 **`180.06s`**，為目前主要冷編譯瓶頸，加上打包表於多個 `.nbc` 重複內嵌之 IR 體積）。
2. **M4 後續目標**：程式碼總量壓縮至 **`<= 8,500` 行**（目標減半）、進一步拆解／精簡 `_search` 並結合平行子模組編譯將冷編譯壓縮至 **`<= 130s`**（目標 1/3），以及持續推進單核 NPS 至 **`>= 2.0x`**。

### 6.13 M4 重構階段量測（2026-12-08）

> [!NOTE]
> 在 M3（`24831dd`）之上完成 **M4-A/B/C1/C2a**（精簡全 20 個既有 `classical/*.py` 並維持全部語義、契約與 `inline='always'` 關鍵熱路徑）與 **M4-C2b**（去內聯與拆解：`evaluation.py` 將 `evaluate_passed_pawns` / `_evaluate_attacks_mobility_threats_ew` / `_finish_tapered_eval` 改為 `inline='never'`；`search.py` 抽出 7 個非遞迴 `@njit_sig(..., inline='never')` 輔助函式、拆出 `_get_next_move_jit` + `get_next_move` 相容包裝、`endgame.py` 拆出 `_get_endgame_scale_factor_core` + `inline='always'` 外殼以相容 `tuner/tunable_eval.py`；`parallel_warmup.py` 改寫為拓撲 DAG 排程器、`313` 行）。`chess_engine/classical_old/` 與 `tuner/` 維持凍結未改動。

| 項目 | 實測結果 |
| :--- | :--- |
| **行數變化（`chess_engine/classical/*.py`）** | `14,317 → 8,485` 行（共 22 檔，達成 **`<= 8,500` 行 / `-50.1%` vs Wave C-4 基準 `17,008`**；其中 `search.py` 壓縮至 `2,209` 行、`move_generator.py` `943`、`evaluation.py` `845`、`endgame.py` `672`、`search_heuristics.py` `555`、`constants.py` `541`、`parallel_warmup.py` `313`），全檔 `ast.parse` 通過、`CRCRLF=0`、`@njit` 內 `0` comprehension。 |
| **拓撲 DAG 平行 Cold 編譯**（`python -m chess_engine.classical.parallel_warmup --clear-cache --workers 4`） | 清 `393` 檔後總計 **`141.92s`**（較 M1 `393.66s` **`-63.9%`**、較 M2 `374.63s` **`-62.1%`**、較 M3 `268.82s` **`-47.2%`**）：`DAG [endgame]=9.72s`、`DAG [evaluation]=9.06s`（自未去內聯前 `27.48s` 下降）、`DAG [eval_amt]=7.21s`、`DAG [quiescence_search]=13.95s`、`Main (_search)=87.44s`、`SMP (_lazy_smp)=6.35s`、`Verify (warmup_jit)=0.89s`；產出 **`310`** 個 `.nb[ic]`（**`99.45 MiB`**）、**`warnings=0`**。 |
| **Warm 跨進程重載與 `.nbc` 稽核** | `import=3.07s`、`warmup_search_jit=0.67s`、總計 **`3.75s`**；`ROOK_ATTACKS.nbytes=819,200`；`search._search-1128.py310.1.nbc`（`6376.0 KiB`）、`search.quiescence_search-324.py310.1.nbc`（`3538.5 KiB`）、`search._lazy_smp_helper_loop_jit-1757.py310.1.nbc`（`5303.5 KiB`）全數 `b".numba.unresolved$" = 0`。 |
| **搜尋樹等價與 50 FEN Depth-13**（對照凍結 `classical_old/`，`verify_parity_50_d13.py --mode parity --depth 13`） | **`50/50`（`0` 誤差）**，總節點數 `3,994,366`；1T 實測 New **`587,098` NPS**（`6.80s`）vs Old **`527,841` NPS**（`7.57s`），比值 **`1.112x`**。 |
| **核心 `pytest` 單進程批次** | **`313 passed in 52.36s`**（排除同樣 8 檔：`test_diagnostics.py`、`test_search_param_registry.py`、`test_search_param_sweep.py`、`test_tunable_eval_parity.py`、`test_vision_and_assistant.py`、`test_tune_stats.py`、`test_puzzle_nn.py`、`test_nnue_validation.py`）。 |
| **`main.py` UCI 端到端煙霧測試** | `OwnBook=true` (`go depth 8`)：`rc=0`、`uciok`、`readyok`、`bestmove e2e4`；`OwnBook=false` (`go depth 5`)：`rc=0`、`uciok`、`readyok`、`bestmove e2e3`（`1085` nodes、`cp 57`、`369 ms`）。 |

**M4 關鍵 JIT 發現：**
1. **高扇出評估 Helper 去內聯效益**：將 `evaluation.py` 的 `evaluate_passed_pawns`、`_evaluate_attacks_mobility_threats_ew` 與 `_finish_tapered_eval` 改為 `inline='never'` 後，`DAG [evaluation]` 冷編譯由 `27.48s` 降至 `9.06s`（並將 `_search` 主編譯降到 `87.44s`）。
2. **Python→Native `uint64` 位元遮罩與 `@njit_sig` 相容邊界**：從 Python 呼叫具 `numba.uint64` 參數之 `@njit` 函式時須顯式轉型 `np.uint64(...)`（避免 MSB 設位整數在 Numba unboxing 階段被推導為 `float64`）；對 `tuner/tunable_eval.py` 呼叫之 `get_endgame_scale_factor_with_counts` 則以 `inline='always'` 外殼將動態參數與 `game_state` 讀值轉型後轉入單一快取核心 `_get_endgame_scale_factor_core`。

---

### 6.14 M5 零 NRT / 2x 1T NPS 與編譯優化階段量測（2026-12-08）

> [!NOTE]
> 在 M4（`c9e5bd5`）之上完成 **M5 零 NRT raw pointer 管線化與熱路徑最佳化**：全 4 大熱核心（`_search_raw`、`_quiescence_search_raw`、`_evaluate_position_raw`、`_evaluate_amt_ks_ptr`）徹底移除 `NRT_inc`/`NRT_dec` 與 `carray_from_addr` 開銷，並完成：
> - **評估與著法生成去瓶頸**：`endgame.py` `evaluate_special_endgame_with_material_ptr` 去內聯（`inline='never'`）、`evaluation.py` 暫存器與位元遮罩重整、`move_generator.py` `_emit_piece_evasions(..., filter_rays=False)` 編譯期常數特化、`see.py` 移除熱迴圈查表 `BB_SQUARES`。
> - **搜尋與 TT 最佳化**：`search_heuristics.py` 消除剩餘 `carray_from_addr` 並於 `_score_quiets_raw` 提升 `lph_div`；`search.py` 內聯 `STAGE_GOOD_QUIETS` / `STAGE_BAD_CAPTURES` / `STAGE_BAD_QUIETS` 快取取子與 `_apply_correction_history_raw`、`depth < LMR_MIN_DEPTH` 虛無裁剪快路徑、SIMD 化 `_age_history_tables_jit`、`iterative_deepening_search` 提升緩衝區參考並免除 7 次 Python→Numba 轉型包裝；`transposition_table.py` `store_tt_raw` 合併為單趟 4-way 掃描；同步修正 `tuner/sync_constants_snapshot.py` `_is_jit_decorator` 辨識 `@njit_sig`。`chess_engine/classical_old/` 全程凍結未改動。

| 項目 | 實測結果 |
| :--- | :--- |
| **行數變化（`chess_engine/classical/*.py`）** | `8,485 → 8,496` 行（共 22 檔，達成 **`<= 8,500` 行 / `-50.0%` vs Wave C-4 基準 `17,008`**；其中 `search.py` `2,088`、`move_generator.py` `943`、`evaluation.py` `831`、`search_heuristics.py` `583`、`endgame.py` `560`、`engine_types.py` `556`、`constants.py` `541`、`transposition_table.py` `337`、`parallel_warmup.py` `314`、`board_operations.py` `312`、`pawns.py` `309`），全檔 `ast.parse` 通過、`CRCRLF=0`、`@njit`/`@njit_sig` 內 `0` comprehension。 |
| **拓撲 DAG 平行 Cold 編譯**（`python -m chess_engine.classical.parallel_warmup --clear-cache --workers 4`） | 清 `431` 檔後總計 **`101.10s`**（達成 `<= 131s`，較 M1 `393.66s` **`-74.3%`**、較 M4 `141.92s` **`-28.8%`**）：`DAG [endgame]=11.81s`、`DAG [eval_amt]=14.42s`、`DAG [evaluation]=7.59s`、`DAG [_quiescence_search_raw]=16.57s`、`DAG [_search_raw]=58.52s`、`DAG [_lazy_smp_helper_loop_jit]=1.79s`、`Verify (load_and_warmup)=5.58s`；產出 **`302`** 個 `.nb[ic]`（**`84.35 MiB`**）、**`warnings=0`**。 |
| **Warm 跨進程重載與 `.nbc` 稽核** | `import=3.19s`、`warmup_search_jit=0.15s`、總計 **`3.35s`**、`warnings=0`、`ROOK_ATTACKS.nbytes=819,200`；5 個熱核心皆 `overloads=1, hits=1, misses=0`。4 大 raw 熱核心 `.nbc`（`search._search_raw-1210.py310.1.nbc` `3101.4 KiB`、`search._quiescence_search_raw-302.py310.1.nbc` `2889.4 KiB`、`evaluation._evaluate_position_raw-744.py310.1.nbc` `2280.9 KiB`、`evaluation._evaluate_amt_ks_ptr-514.py310.1.nbc` `2053.0 KiB`）全數 **`unresolved=0, NRT_inc=0, NRT_dec=0`**；`search._lazy_smp_helper_loop_jit-1715.py310.1.nbc`（`560.6 KiB`）為 `unresolved=0`（外層暫存配置 `NRT_inc=2, NRT_dec=2`）。 |
| **搜尋樹等價與 50 FEN Depth-13**（對照凍結 `classical_old/`，`verify_parity_50_d13.py --mode parity --depth 13`） | **`50/50`（`0` 誤差）**，總節點數 `3,994,366`；1T 實測 New **`1,096,925` NPS**（`3.64s`）vs Old **`518,440` NPS**（`7.70s`），比值 **`2.116x`**（達成 `>= 2.00x`）。 |
| **Perft depth 5（5/5 標準盤面）** | `startpos=4,865,609`、`kiwipete=193,690,690`、`Position 3=674,624`、`Position 4=15,833,292`、`Position 5=89,941,194`（5/5 通過）。 |
| **核心 `pytest` 單進程批次** | **`313 passed in 71.93s`**（排除同樣 8 檔：`test_vision_and_assistant.py`、`test_search_param_sweep.py`、`test_diagnostics.py`、`test_search_param_registry.py`、`test_tunable_eval_parity.py`、`test_tune_stats.py`、`test_puzzle_nn.py`、`test_nnue_validation.py`）。 |
| **`main.py` UCI 端到端煙霧測試** | `OwnBook=true` (`go depth 8`)：`RC_BOOK=0`、`uciok`、`readyok`、`bestmove d2d4`；`OwnBook=false` (`go depth 5`)：`RC_NOBOOK=0`、`uciok`、`readyok`、`bestmove e2e3`（`1085` nodes、`cp 57`、`29 ms`）。 |

**M5 關鍵 JIT 發現：**
1. **零 NRT raw pointer 與傳遞性內聯快取陷阱**：`_see_ge_core_raw` / `store_tt_raw` 等無 `inline='never'` 的函式會被直接內聯進 `search.*.nbc`；修改此類被內聯被呼叫者後若未帶 `--clear-cache`（或清除 caller `.nb[ic]`），Numba 會沿用舊的 `search.*.nbc`。`parallel_warmup --clear-cache` 與修正 `tuner/sync_constants_snapshot.py` 支援 `@njit_sig` 後即可確保傳遞性失效一致。
2. **L0 級微小延遲累加突破 2.00x**：在已消去 NRT 之後，單一 `store_tt_raw` 雙迴圈、`depth < LMR_MIN_DEPTH` 虛無裁剪多餘歷史讀取、`iterative_deepening_search` 的 Python→`@njit` 包裝切換與 3 層迴圈 `trunc_div` 合計節省約 `200+ ms`（約 `+12%` 相對加速），將 1T NPS 自 `1.990x` 推升至 **`2.116x`** 同時完全保持 `50/50` 搜尋樹等價。

---

### 6.15 M6 冷編譯減半、零例外 LLVM 分派與可讀性修復量測（2026-12-09）

> [!NOTE]
> 在 M5（`a789983`）之上完成 **M6**：
> - **零例外直呼與唯讀查表整合**：`engine_types.py` `make_direct_sym_caller` / `make_indirect_caller` 改 emit 零例外 `nounwind` LLVM 呼叫（配置 `1B` `ret_ptr` 相容 `types.void`、`excinfoptr=NULL` 移除每呼叫邊 `excinfo` `alloca` 與例外分支），並將 7 個 SWAR 評估表（`KNIGHT_MOB_P`..`PASSED_P`）並入 `_RO_BLOB`（`ROOK_ATTACKS.nbytes` 維持 `819,200 B`）。
> - **搜尋／評估／走法產生熱路徑重構**：`search.py` 導入 `RP_NODE_STATE`（`256 B/ply`）與 `RP_EVAL_SCRATCH`（`140 × uint64` L1 連續 `ply_hashes` 快速重複過濾 `_fast_is_repetition_raw`）、抽離 `_search_preloop_prune_raw` / `_qs_in_check_raw` / `_search_lmr_research_raw` / `_search_finalize_node_raw`、QSearch 將 `_is_in_check_raw` 延後至 TT cutoff 後執行、SWAR `4× int16` `_age_history_tables_jit`；`evaluation.py` 重新融合單一 `_evaluate_amt_ks_ptr`（`eval_full_miss` 由 `332.0 ns` 降至 `227.8 ns`）並經 A/B 實測移除多餘 `eval_cache` 探測；`board_operations.py` 抽離冷路徑 `_make_special_move_raw` / `_unmake_special_move_raw`；`search_heuristics.py` 拆出 `_score_quiet_check_bonus_ptr` 並收斂 `_score_quiets_raw` 迴圈；`transposition_table.py` 4-way TT 以 `literal_unroll` 展開；`parallel_warmup.py` 精簡 DAG 依賴並在等待期預先匯入主行程模組。
> - **程式碼可讀性與 PEP 8 恢復**：清零 15 個修改檔的 `;` 串聯多語句（`semis=0`），補齊公開函式 docstring 與關鍵段註解、`CRCRLF=0`、`ast.parse` 22 檔全過；`chess_engine/classical_old/` 全程凍結未改動。

| 項目 | 實測結果 |
| :--- | :--- |
| **行數統計（`chess_engine/classical/*.py`）** | 共 22 檔 **`10,061` 行**（`search.py` `2,623`、`move_generator.py` `1,041`、`evaluation.py` `958`、`engine_types.py` `883`、`search_heuristics.py` `680`、`endgame.py` `603`、`constants.py` `541`、`board_operations.py` `444`、`pawns.py` `355`、`parallel_warmup.py` `348`、`transposition_table.py` `348`），`semis=0`、`ast.parse` `22/22` 通過、`CRCRLF=0`。 |
| **拓撲 DAG 平行 Cold 編譯**（`python -u -m chess_engine.classical.parallel_warmup --clear-cache --workers 4`） | 清 `253` 檔後總計 **`50.49s`**（先前實測 `49.89s`，達成 **`<= 50.5s`**，較 M5 `101.10s` **`-50.1%`**、較 M1 `393.66s` **`-87.2%`**）：`DAG [_search_raw]=23.92s`、`DAG [eval_amt]=18.01s`、`DAG [_quiescence_search_raw]=16.21s`、`DAG [preloop_prune]=13.05s`、`DAG [endgame]=9.62s`、`DAG [evaluation]=5.23s`、`DAG [search_heuristics]=3.23s`、`DAG [search_tail]=0.91s`、`Verify (load_and_warmup)=5.52s`；產出 **`253`** 個 `.nb[ic]`（**`11.10 MiB`**）、**`warnings=0`**。 |
| **Warm 跨進程重載與 `.nbc` 稽核** | `import=2.47s`、`warmup_search_jit=0.12s`、總計 **`2.59s`**、`warnings=0`、`ROOK_ATTACKS.nbytes=819,200`；8 大熱核心（`_search_raw`、`_quiescence_search_raw`、`_search_preloop_prune_raw`、`_search_lmr_research_raw`、`_search_finalize_node_raw`、`_lazy_smp_helper_loop_jit`、`_evaluate_position_raw`、`_evaluate_amt_ks_ptr`）皆 **`sigs=1, hits=1, misses=0`**；`129` 個 `.nbc` 檔案 **`b".numba.unresolved$" = 0`**。 |
| **搜尋樹等價與 50 FEN Depth-13**（對照凍結 `classical_old/`，`verify_parity_50_d13.py --mode parity --depth 13`） | **`50/50`（`0` 誤差）**，總節點數 `3,994,366`；1T 實測 New **`1,234,318` NPS**（`3.24s`）vs Old **`553,877` NPS**（`7.21s`），比值 **`2.229x`**（較 M5 `2.116x` 再增 `+5.3%`）。 |
| **Kiwipete 元件微基準（Batch 4 量測）** | `eval_amt_ks=207.6ns`、`eval_full_miss=227.8ns`（較 Batch 3 `332.0ns` `-31.4%`）、`gen_caps+quiets=60.8ns`、`score_quiets_ply0=185.4ns`、`make+unmake_quiet=19.7ns`、`probe_tt_snapshot=1.0ns`。 |
| **Perft depth 5（`tests/perft.py run-tests`）** | **5/5 PASSED**：`startpos=4,865,609`、`kiwipete=193,690,690`（`1.518s`, `127.6M NPS`）、`Position 3=674,624`、`Position 4=15,833,292`、`Position 5=89,941,194`。 |
| **核心 5 套件 `pytest` 單進程批次** | **`73 passed in 29.92s`**（`test_search_core_contracts.py`、`test_endgame_conformance.py`、`test_phase4_sf11_alignment.py`、`test_pinned_eval_geometry.py`、`test_tunable_eval_parity.py`）。 |

**M6 關鍵觀察與數值上限說明：**
* **100% 位元等價下的 Numba JIT 單核上限**：平行冷編譯已透過圖拆解與多進程調度順利減半（`101.10s → 49.89–50.49s`）；而在保留 `50/50` 位元級搜尋樹等價（含全部 HCE 計算項、TT 邏輯、LMR/SEE/history 規則）下，Batch 4 的 2-process RIP 取樣顯示時間分散於 Eval（`~22.5%`）、Search/QS 控制流（`~30.2%`）、SEE/Repetition/Scorer/MoveGen/MakeUnmake（各 `3–6%`）與外層準備迴圈，單核 NPS 達 **`1.23M`（`2.229x` Old）**，距離 `2.19M` 雙倍目標受限於無損失搜尋演算法總指令數與 Python/Numba 框架常態開銷。

（後續請在表格**追加**列，勿覆寫歷史數字；若方法變更請在 §5 註明。）

---

### 6.16 M7 位元等價純結構優化探索與上限確認（2026-12-09）

> [!NOTE]
> 目標：在 **100% 不改變搜尋樹**（50 FEN D13 `50/50`、總節點 `3,994,366`）前提下，對 M6（`718e885`）再擠 NPS。每個 batch 單一變更、須重複量測有實質增益才保留，持平或退步即回退。結論：**純結構位元等價優化已達實務上限**，僅保留 Batch 1（IR 衛生改善，NPS 持平）。

#### 量測方法修正（重要）

`verify_parity_50_d13.py --mode parity` 每個 FEN 固定「先跑 New、後跑 Old」，受 Alder Lake turbo／溫度漂移與 P/E-core 排程影響，會系統性偏向某一方（本輪觀察到 New/Old 比值在 `0.985x–1.082x` 間跳動）。**後續判定 `< 5%` 差異時，必須改用「綁定非 0 號 P-core（`SetThreadAffinityMask(..., 16)`）＋逐 FEN 交替先後順序」的 A/B**；CPU 0 承受大量 OS 中斷，不宜綁定。

#### 實驗總表

| # | 實驗 | 搜尋樹 | 實測 | 處置 |
| :--- | :--- | :--- | :--- | :--- |
| B1 | `engine_types.py` `make_direct_sym_caller` / `make_indirect_caller` 的 `ret_ptr` 改用未初始化 entry-block `alloca` ＋ `llvm.lifetime.start/end`（取代 `cgutils.alloca_once` 的零初始化） | `50/50` | IR：`_evaluate_position_raw` `memset 4→0`、frame `640→616 B`；`make_move_undo_raw` `memset 1→0`、frame `384→360 B`；`_search_preloop_prune_raw` `memset 13→9`、zero-store `31→15`。冷編譯 `48.06–50.84s`、warm `3.23s`、`unresolved=0`。交替 A/B：`0.999x / 1.004x / 0.989x`（持平） | **保留**（無害 IR 改善） |
| B2 | 接上既有 16K 項 `RP_EVAL_CACHE`（512 KiB） | `50/50` | `0.996x / 0.963x` | 回退：TT 已存 `static_eval`，對唯一節點多寫 32 B 反而增加快取流量 |
| B3 | 熱路徑摩擦合集（`sdiv` 常數化、稀疏 threat 守衛、刪除死碼 `lph_div`、QS 和棋檢查內聯、刪 56 B `ns[4..10]=0`、`_FINALIZE_RECIP` 乘移位） | `50/50` | `1.004x / 1.057x / 1.033x`、pinned `1.029x`，與 B1 持平 | 回退 |
| B4 | 預設權重時以編譯期常數＋SWAR 走 `_evaluate_amt_ks_default_ptr`、常數 `ew_sig` 材質探測、空間項免 `idiv`（`RP_EW_IS_DEFAULT` 每次搜尋以 `np.array_equal` 判定） | `50/50` | 單獨 eval 微基準約 `-15~18 ns`（`1.10–1.14x`）；冷編譯 `53.58s`、`warnings=0`。交替 A/B：`1.025x / 1.006x`（與 B1 持平；推測雙份核心函式的 I-cache 佔用抵消收益，未另行驗證） | 回退 |
| E-A | `_search_raw` 深度內聯融合 | — | `1.014x`，冷編譯 `+40s`（`90.5s`） | 中止 |
| E-B | `in_check_hint` ＋延後 `their_check` | — | `0.963x` | 中止 |
| E-C | 兩段式視窗感知 lazy eval | 改變（節點 `+13.2%`） | `0.916x` | 中止 |
| M1 | `pawn_table` 縮至 16K / 32K 項 | — | D13 FEN 5 有 `14,573` 個唯一 pawn key，碰撞率 `33.2%` / `18.1%` | 不採用 |
| M2 | `@numba.cfunc` C-ABI 包裝取代直呼 | — | 2 次呼叫 `3.05 ns` vs 直呼 `1.46 ns` | 不採用 |
| M3 | `_eval_side_mob_att_core` 改 out-of-line | — | 中局 `1.08–1.46x`，殘局 `0.60x`（28 參數搬運） | 不採用 |
| M4 | `_side_mob_lean` 合併累加器內聯 | — | `0.99–1.04x`（與 LLVM `-O3` 結果相同） | 不採用 |
| M5 | `_score_quiets_raw` 合併 `in_lph`／內聯 `_see_ge_ptr` | — | `ply >= 5` `175→181 ns` | 不採用 |

#### 核心微基準（P-core 0，B1 狀態）

`eval_pos` `170.7 ns`（其中 `amt_ks` `107.5 ns`）、`pawn_struct_miss` `163.6 ns`、`score_quiets` `175.0 ns`（`ply==4` `471.1 ns`）、`movegen caps+quiets` `81.7 ns`、`make+unmake` `33.5 ns`、`store_tt`（隨機 miss）`28.9 ns`、`see_ge` `18.3 ns`、直呼開銷 `1.46 ns`。D12 節點組成：QSearch `58.5%`、主搜尋 `41.5%`。

**M7 結論：** 熱路徑已無 Python/NRT/boxing，BMI2 PEXT／POPCNT／CTTZ／prefetch 均已 emit，剩餘時間花在實際計算（QS、HCE、走法排序、5 層 `cont_hist`）。要再取得明顯 NPS 提升須改變搜尋樹（剪枝、減少評估次數），並依規則以 `tools/tournament.py --time 250` 對戰衛冕者驗證。

---

### 6.17 `--workers 8` 冷編譯預設與 `tournament.py` 預編譯／並行暖機升級（2026-12-10）

> [!NOTE]
> 在 Wave 4-9（Track 2B #6 ＋ M7 B1）之上將 [`parallel_warmup.py`](parallel_warmup.py) 預設工作進程數由 `4` 調升為 **`8`**（`DEFAULT_COMPILE_WORKERS = 8`），並同步整合至對戰管線：
> - [`tools/tournament.py`](../../tools/tournament.py)：新增 `--compile-workers`（預設 `8`），於建立 `InProcessEngineFactory` / `UciEngineFactory` 前透過子進程執行 `<ns>.parallel_warmup --workers 8` 完成雙邊（`classical` 與 `classical_old`）DAG 預編譯與 `.nbi/.nbc` 磁碟快取預熱。
> - [`tools/match_core.py`](../../tools/match_core.py)：`create_engine_pairs(..., warmup_workers=8)` 在 `inprocess` worker 0 並行跑雙方 `Kiwipete d=14` 暖機（`nogil=True`），並於 `uci` 模式下使用最多 `warmup_workers`（`8`）執行緒並行初始化及暖機。

* **全清冷編譯實測（`python -u -m chess_engine.classical.parallel_warmup --clear-cache`，預設 `--workers 8`）**：
  * 清除 `345` 個舊檔後總計 **`46.26s`**（同碼 `--workers 4` 為 `57.52s`，縮短 **`-19.6%`**）：`DAG [eval_amt]=27.21s`、`DAG [_search_raw]=31.01s`、`DAG [_quiescence_search_raw]=21.66s`、`Verify (load_and_warmup)=6.90s`，產出 **`254`** 個 `.nb[ic]`（**`11.11 MiB`**）、**`warnings=0`**。
* **`tournament.py` 端對端驗證**：2 局煙霧實測於暖快取載入 `classical` 費時 `6.48s`、重建同步後的 `classical_old` 費時 `34.44s`（`warnings=0`），並行 `Kiwipete d=14` 暖機總計 `2.6s`。

---

### 6.18 Stage 2 NNUE 分級 SIMD 與共用搜尋核心加速（Phase 1 + Phase 2 Waves A/B/C，2026-12-27）

> [!NOTE]
> 對齊 C++17 `b73a746` / `65e7011` 優化路線，在不更動 `SearchContext` StructRef schema 與 `constants.py` 的前提下完成：
> - **Phase 1（`bf4027e`，嚴格 0-diff）**：`nnue_simd.py` 分級 CPUID LLVM 22 原生 intrinsics（`AVX-512VNNI` / `AVX-512` / `AVX-VNNI` / `AVX2` / `scalar`）、`nnue_net.py` Finny 快取與 8B `nnue_dirty`、零拷貝空步別名、精確魔數快速除法；保留 `nnue_forward_raw` 去內聯（避免 `nnue_eval` 冷編譯由 `0.36s` 暴增至 `176.18s`）。
> - **Phase 2 Wave A（`10e8a4b`）**：`transposition_table.py` 升級 64B 6-way SOA + SSE2 `pmovmskb` SIMD `key16` 探測（容量 `+50%/MB`）。
> - **Phase 2 Wave B（`d19807a`，嚴格 0-diff）**：`see.py` 展開式快路徑 `see_ge`（獨立 `_see_ge_promo_slow_raw` 避免外部符號依賴，直接同模組呼叫）、`search_heuristics.py` 16 KiB `LMR_TABLE_FLAT` L1d LUT、`search.py` `_get_next_move_jit` 加 `defer=True` 後移至 `compile_explicit`（修正 `chess_fn_opp_check_info` 匯入順序）、O(1) 吃子 SEE 邊界與真正的延遲計算 `their_pin`/`their_check`。（註：試作 staged killer/countermove 重排導致 `FD d=11` 節點膨脹 `+9.7%`，已回退。）
> - **Phase 2 Wave C（`8c7055f`）**：緊湊 L2-resident 歷史表（`continuation_history` `5→1` 槽共用 `{1,2,4,6}`、`pawn_history` `8192→512` 桶預填 `-1238`，總體積 `17.6 MiB → 1.88 MiB`）。

| 項目 | 實測結果（Linux Xeon Platinum 8581C, Python 3.10.22, Numba 0.68.1, LLVM 22.1.0） |
| :--- | :--- |
| **平行 Warmup / Verify** | Phase 1 `--workers 4`：`Verify 0.68s`、`340` 檔（`18.98 MiB`）、`warnings=0`；Wave A `--workers 2 --clear-cache`：`242.14s`、`310` 檔（`15.43 MiB`）、`Verify 2.25s`、`warnings=0`；Wave C 增量 `--workers 2`：`37.18s`、`523` 檔（`32.91 MiB`）、`Verify 1.23s`、`warnings=0`。 |
| **`.nbc` 與記憶體稽核** | `ROOK_ATTACKS = 819,200 B`（`<= 1 MB`）；`289` 個 `.nbc` 檔 **`b".numba.unresolved$" = 0`**；`CRCRLF = 0`。 |
| **Perft depth 5** | `5/5 PASSED`（`kiwipete=193,690,690`，`1.44s`，`134.7M NPS`）。 |
| **Stage 2 `net.nnue` 搜尋速度** | `forward: 148.4 → 47.1 ns`（`3.15×`）；`FD d=11: 1,154,643 → 1,661,492 NPS`（**`1.439×`**）；`FT 500ms: 1,055,572 → 1,317,808 NPS`（**`1.248×`**）、`avgD: 19.62 → 20.25`（**`+0.63 ply`**）；`HCE d=11: 1,420,326 → 1,811,209 NPS`（**`1.275×`**）。 |
| **200 局 `100ms` 對戰驗收** | Wave A vs P1：`102.0/200`（`+33 =138 -29`, `Elo +6.9 ± 26.8`, `Depth +0.11`, `NPS +3.0%`）；Wave B vs W-A：嚴格 0-diff（`d=15` `923,356/923,356` 節點一致、ABBA `+8.2%` NPS）；Wave C vs W-B：`99.5/200`（`+34 =131 -35`, `Elo -1.7 ± 28.3`, `Depth +0.15`, `NPS +4.1%`）。 |
| **HCE 反回歸（60 局 `50ms` vs P0）** | `27.5/60`（`+11 =33 -16`, `Elo -29.0 ± 58.9`）、**Depth `15.58 vs 15.39`（`+0.19 ply`）**、**NPS `1,461,063 vs 1,390,160`（`1.051×` / `+5.1%`）**。 |
| **單元測試批次** | `test_nnue_validation`、`test_history`、`test_search_core_contracts`、`test_tunable_eval_parity`：**`48/48 OK`**；`see_ge` 精確一致：**`2256/2256 OK`**。（`test_lazy_smp` 除既有 `test_root_partial_iteration_preservation_live` 在 Phase 1 基準亦失敗外其餘全過。） |

---

### 6.19 C++ vs Numba 差異稽核、`pawn_history` 修正與 QS 保留項目（`a9ecffa` + `#4a/#4b`，2026-12-27）

> [!NOTE]
> 完成 Wave C 後以固定 `100,000` 節點對戰 `C++_NNUE`（`65e7011`）與 `Numba_NNUE`（`8c7055f`），發現 `C++_NNUE` 顯著領先 `+29.0 ± 21.3 Elo (z=+2.68, p=0.0073)`。逐行比對 `cpp_engine/src/{search,heuristics,tt,search_context}.{h,cpp}` 與 `chess_engine/classical/` 後定位出主因：`main.py` `ucinewgame` 與 `tools/match_core.py` 仍以 `PAWN_HIST_UNINIT (-32768)` 重置 Wave C 無哨兵的 `pawn_history`，已在 **`a9ecffa`** 修正為 `-1238`（`classical_old` 維持舊規格 `-32768`）。

**固定 `100,000` 節點 300 局對戰（`C++_NNUE` vs `Numba_NNUE`，`Hash=16MB`，`1T`，`net.nnue`）：**

| 階段 | 戰績（C++ 視角） | Elo（95% CI） | z / p-value | 平均深度（C++ / Numba） | 平均 NPS（倍率） |
| :--- | :--- | :--- | :--- | :--- | :--- |
| 修復前（`ph=-32768` bug） | `162.5/300 (54.17%)` `+57 =211 -32` | `+29.0 ± 21.3` | `z=+2.68, p=0.0073` | `17.57 / 17.62 (-0.05)` | `1,813,083 / 1,380,244 (1.314x)` |
| `a9ecffa`（修復 `ph=-1238`） | `155.5/300 (51.83%)` `+45 =221 -34` | `+12.7 ± 20.2` | `z=+1.24, p=0.2147` | `17.78 / 17.85 (-0.07)` | `1,820,785 / 1,399,634 (1.301x)` |
| `a9ecffa` + `#4a` + `#4b` | `155.5/300 (51.83%)` `+54 =203 -43` | `+12.7 ± 22.4` | `z=+1.12, p=0.2631` | `17.59 / 17.64 (-0.05)` | `1,765,763 / 1,345,836 (1.312x)` |

**7 項 C++ Phase 9 差異單獨消融（`Hash=16MB`，`1T`，`net.nnue`，`0` 判負）：**

| 項目 | 條件 | 戰績（變體視角） | Elo（95% CI） | z / p-value | 深度差 / NPS 倍率 | 決策 |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `#1 searched_legal+1` | 50k nodes, 200g | `100.0/200` `+31 =138 -31` | `-0.0 ± 26.9` | `z=+0.00, p=1.0000` | `-0.02 / 0.999x` | 捨棄 |
| `#2 sort_limit` | 50k nodes, 200g | `101.0/200` `+35 =132 -33` | `+3.5 ± 28.1` | `z=+0.24, p=0.8083` | `+0.01 / 0.983x` | 捨棄 |
| `#3 no_back46` | 50k nodes, 200g | `89.0/200` `+28 =122 -50` | `-38.4 ± 30.0` | `z=-2.53, p=0.0114` | `-0.04 / 1.004x` | 拒絕 |
| `#4a qs_no_uprep` | 50k nodes, 400g | `210.5/400` `+87 =247 -66` | `+18.3 ± 21.1` | `z=+1.70, p=0.0884` | `-0.02 / 0.988x` | **保留**（兩半皆正） |
| `#4b qs_passed_see` | 嚴格 0-diff | `683,695 == 683,695` | `0` | — | `0.00 / ABBA +0.76%` | **保留** |
| `#4c staged_mp` | 50k nodes, 200g | `105.0/200` `+40 =130 -30` | `+17.4 ± 28.5` | `z=+1.20, p=0.2303` | `-0.04 / 0.980x` | — |
| `#4c staged_mp` | `100ms`, 400g | `190.5/400` `+49 =283 -68` | `-16.5 ± 18.4` | `z=-1.76, p=0.0778` | `-0.10 / 1.000x` | 捨棄 |
| `#4d main_history[2][4096]` | 50k nodes, 200g | `89.0/200` `+27 =124 -49` | `-38.4 ± 29.6` | `z=-2.56, p=0.0103` | `-0.02 / 1.022x` | 拒絕 |

* **保留變更**：[`search.py`](search.py) 移除 `_quiescence_search_raw` 的 `_call_has_up_rep_sym`（`#4a`）並新增 `passed_qs_see` 跳過重複 SEE（`#4b`）；同步放寬 [`tests/test_search_core_contracts.py`](../../tests/test_search_core_contracts.py) SEE 閘門斷言。快取檢查 `nbc_files=358 unresolved=0`、`CRCRLF=0`。
* **C++ 反向移植 A/B 驗證（`100ms/步 × 400 局`）**：將 `back=4,6` 與分離式 `history_table[12][64] + butterfly_history[64][64]` 移植回 `cpp_engine/` 對照 `65e7011`，戰績 `196.5/400 (49.12%)`（`+51 =291 -58`，`Elo -6.1 ± 17.8`，`z=-0.67, p=0.5023`），深度 `19.45 vs 19.53 (-0.08 ply)`、NPS `1,714,845 vs 1,732,505 (0.990x)`（四批一致偏慢且偏淺），故 `cpp_engine/` 已還原維持 `65e7011`。
