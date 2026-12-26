# 搜尋參數調優器 (`tune_search/`) 使用指南

本目錄負責 **Classical 搜尋常數（剪枝邊界、LMR、History、SEE、Correction）的對局式 SPSA 與驗證**。搜尋參數會改變搜尋樹形狀，無法靠靜態 MSE 衡量，必須透過實戰 fixed-node 對弈驗證。

---

## 1. 核心架構與設計（In-Process vs UCI）

* **單一參數清冊**：定義集中在 [`search_param_registry.py`](search_param_registry.py)（共 **96 個搜尋標量**，其中 **50 個（槽位 `0..49`）**已映射到 `SearchContext.tune[]`，其餘為需重新 JIT 的 compile-time 軸）。`param_config.py` 僅作舊腳本相容 facade。
* **Backend 自動分流 (`--backend auto`)**：
  * **C++ 加速路徑 (`cpp`，預設優先)**：當 `cpp_engine/chess_cpp(.exe)` 已建置且全為 runtime 軸時，`auto` 自動走長駐 `match-worker`（無 GIL 競爭，支援 `--nodes` 與 `--movetime-ms`，並以 `cpp_match_worker` 記錄於 JSONL）。
  * **Numba Runtime 路徑 (`inprocess`)**：未建置 C++ 執行檔或顯式指定 `--backend inprocess` 時，配置長駐 `SearchContext` worker pool，僅編譯一次機器碼並就地寫入 `SearchContext.tune[]`。
  * **Compile-time 路徑 (`uci`)**：選到未進 `tune[]` 的常數時回退多進程 UCI adapter（冷/暖 JIT 成本高，不適合高迭代 SPSA）。
* **Windows 防死鎖**：adapter 與啟動指令預設使用 `-u` unbuffered I/O。

---

## 2. 硬體併發、Fishtest SPSA 與選參數原則

* **併發執行緒正確認知**：`play_match_pair` 在同一個 pair 內**依序**下完互換先後手的兩局，因此 `--concurrency N` 代表**同時進行 N 個搜尋**（而非 `2N`）。在 12 核 / 16 執行緒工作站（如 i5-12500H）上，可直接使用 `--concurrency 6..12` 量測實際 games/min，並依散熱與核心穩定度調整。
* **參數尺度與更新公式**：預設 `--scale-mode integer` 在 `SearchContext.tune[]` 邊界做 1 單位整數量化，內部 `theta` 維持浮點累積（避免小梯度證據被截斷）。依各參數自身 `c_end`、`canonical_r_end` 與 Fishtest decay schedule（`A = spsa_a_ratio * paired_games`）進行更新並寫入 JSONL / `search_spsa_state.json`。
* **常數覆蓋審查（395 個搜尋相關常數不可全塞進 SPSA）**：
  1. **結構/索引常數（約 136 個，禁止調參）**：`DIAG_*`、`STAGE_*`、`MOVE_ORDER_SOURCE_*`、棋子/分數邊界。
  2. **無序離散模式（約 5 個，禁止 SPSA）**：如 `PROBCUT_STYLE_MODE`（`0=flat, 1=SF-style, 2=off`），必須單獨以 `run_search_param_match.py` 做 A/B 對測（SPSA 可加 `--profile runtime_continuous` 自動排除）。
  3. **核心即時軸（50 個，含 `fishtest_slim14` 精簡高信噪 14 軸與 `fishtest_core` 22 軸）**：主要 L1 runtime SPSA 對象，包含 Phase 7 槽位 39–41、SEE 槽位 42–43 與 Wave 5 新增槽位 44–49（`RFP_MAX_DEPTH`、`RFP_NO_TT_PENALTY`、`PRUNING_HISTORY_THRESHOLD`、`LMR_TTPV_DECREASE_BASE`、`LMR_TTPV_PV_BONUS`、`STEP15_TTPV_REDUCTION`）。建議優先採用 **`--profile fishtest_slim14`**（14 個高信噪連續軸：LMR 7 + `STEP15_TTPV_REDUCTION` + RFP/FP/LMP 5 + `NMP_BASE`），搭配校正超參數 **`SCHEDULE_ITERS=25000`、`R_SCALE=0.45`（`RW1σ/c_end ≈ 0.81×`）、`NODES=60000`、`A_ratio=0.1`**，避免舊版 `50k × 1.5`（`RW1σ/c_end ≈ 3.82×`）推落非對稱峭壁；亦可使用完整版 `--profile fishtest_core`（22 軸）或小範圍群組（`runtime`、`see`、`pruning`、`nmp`、`lmr`、`lmr_runtime`、`lmr_compile`、`qsearch`、`history`、`ordering`、`safeguards`、`aspiration`）。
  4. **Compile-time 候補軸（約 90 個）與非對稱峭壁經驗**：根據長期實驗紀錄（`SEARCH_ANALYSIS.md` Phase 22–29），多數剪枝/歷史除數門檻位於**極陡的非對稱凸優化峰頂**（例如 `HISTORY_MALUS_CAP=1500`、`PRUNING_CONTINUATION_THRESHOLD=-1400`、`LMR_DIVISOR_DEPTH_STEP=128`、`LMR_STAT_SCORE_DIV=3900`、`CORRECTION_MINOR_SCALE_NUM=170`、`LMR_CAPTURE_VICTIM_SCALE=796`），再往緊側跨出一小步常造成 -20 至 -40 Elo 斷崖。這類軸**應先用單軸/雙向邊界 A/B 掃描**（`run_search_param_match.py` 於 `200k–400k` nodes），確定值得高頻調優後再安全映射到 `SearchContext.tune[]`。

---

## 3. 標準四階段流程與指令

1. **L0 基線**：跑 `--list-params` 或固定預設做一次 warmup 確認 NPS 與深度穩定（不把 warmup 計入 NPS）。
2. **L1 SPSA 方向搜尋**（支援 **Fishtest Async SPSA** `--async-spsa`，或傳統批次 SPSA）：

```bash
# 查看可用 profile 與參數
python -m tune_search.search_tuner --list-params --profile fishtest_slim14

# (推薦) C++ 加速 Fishtest Async SPSA（14 維高信噪 + 校正後 RW1σ/c_end≈0.81×）
python -u -m tune_search.search_tuner \
  --async-spsa --backend auto --profile fishtest_slim14 --scale-mode integer \
  --iter 25000 --schedule-iterations 25000 --nodes 60000 --concurrency 8 --tt-mb 16 \
  --r-scale 0.45 --spsa-a-ratio 0.1 --adjudicate \
  --checkpoint-every 25 --log-every 20 \
  --state tune_search/states/fishtest_slim14.json --log tune_search/logs/fishtest_slim14.jsonl

# 固定每步毫秒模式（僅 --backend cpp；設 --nodes 0）
python -u -m tune_search.search_tuner \
  --async-spsa --backend cpp --profile fishtest_slim14 --nodes 0 --movetime-ms 20 \
  --iter 5000 --schedule-iterations 5000 --concurrency 8 --tt-mb 16 --r-scale 0.45 --adjudicate
```

* `--async-spsa` 預設強制每次更新為 `1` 對（`2` 局），可搭配 `--r-scale` 微調學習率倍率與 `--checkpoint-every` 控制狀態存檔頻率。
* 8 核心 Colab 一鍵執行檔見 [`fishtest_spsa_colab_runner.ipynb`](fishtest_spsa_colab_runner.ipynb)（支援 Google Drive 存檔與 `--resume` 續跑）。
* 中斷後保留相同配置加上 `--resume` 即可接續（`--iter` 表示「再增加幾次」；切換 `--scale-mode`、`--spsa-a-ratio`、`--r-scale` 或 `--async-spsa` 須更換 `--state`）。

3. **日誌信號檢驗與候選匯出**（勿直接取最後一個隨機游走點，改取後半段平均）：

```bash
python tune_search/summarize_run.py tune_search/logs/lmr_l1.jsonl --tail 0.5 --out tune_search/candidate_l1.json
```
* **判讀門檻**：`observed_sd / expected_sd < 1.3` 代表結果仍在純隨機游走噪聲內（需加局數或 iter）；關注 `|drift_z| >= 2.0` 的參數。

4. **L2 獨立高節點 SPRT 驗證與回寫**：

```bash
python -u cpp_engine/tools/sprt_match_cpp.py \
  --mode search --cand-json tune_search/candidate_l1.json \
  --nodes 200000 --games 2000 --concurrency 8 --tt-mb 32 --sprt 0,5

# Numba 對照路徑（若未編譯 C++ 執行檔）
python tools/run_search_param_match.py \
  --params-json tune_search/candidate_l1.json \
  --nodes 200000 --games 300 --concurrency 10 \
  --sprt 0,3 --batch-games 50 --adjudicate \
  --out tournament_analysis/l2_verify_cand.json
```
* L2 與使用者核准之長局對戰確認淨勝後，再更新 `chess_engine/classical/constants.py`（並執行 `python -m tuner.sync_constants_snapshot` 與合約測試）。

---

## 4. 重要選項速查與常見問題

* **開局庫**：預設讀取 `tune_search/polyglot.bin` 或 `tuner/data/pgn/twic1613.pgn`；長 campaign 請傳 `--openings-limit >= iter * games / 2` 並在 `--resume` 時維持不變，防止開局序號重複或重洗牌。
* **`--nodes` vs `--tc`**：`inprocess` 用 `--nodes`（L1 建議 `30000`，L2 `200000`）；`uci` compile-time 僅適合少量 `--iter 3 --games 18 --tc "0.1"` 短對比。
* **為何啟動要等 1–2 分鐘？** Numba 初次 JIT warmup 時間；`inprocess` 整個 campaign 只編譯一次，勿在 iteration 之間清空 cache。按 `Ctrl+C` 會優雅關閉 worker pool。

---

## 5. 實戰教訓：`fishtest_slim14` 25k 過剪偏誤紀錄（E155，2026-12-26）

`fishtest_slim14`（14 軸、`24,915/25,000 pairs @ 120k nodes, r_scale=0.30`）在訓練端出現強訊號（`χ²/dof=2.17, p=0.0067, H1/H2 r=+0.548, 11/14 同向`），但經 0-Bug 稽核與 C++ 實戰驗證後**全面退步並否決棄用**：

* `Colab 200k`（2,040g）：`48.41%`，**`-11.07 ± 9.41 Elo`**，`LLR[0,5] = -2.95`（**H0 ❌**）
* `Local 120k`（600g，同訓練設定）：`48.92%`，**`-7.53 ± 17.83 Elo`**，`penta=[16, 74, 125, 77, 8]`（`LL=16` vs `WW=8`）
* `Pooled`（2,640g）：`48.52%`，**`-10.27 ± 8.32 Elo`**，`LLR[0,5] = -3.55`（**H0 ❌**）、`LLR[-3,3] = -3.42`（**H0 ❌**）

**未來搜尋 SPSA（特別是 Bullet NNUE 上線後重調）的 3 條強制規範**（完整分析見 [`tournament_analysis/SEARCH_EXP_LOG.md`](../tournament_analysis/SEARCH_EXP_LOG.md) **E155**）：

1. **縮小剪枝類 `c_end`（基準值的 `2%–4%`）**：避免固定節點寬鬆端掉深度引發 $O(c_k^2 f'''(\theta))$ 非對稱有限差分偏誤（本次 `FP_MULTIPLIER` `2c_k/def=28.8%`、`RFP_NO_TT_PENALTY` `69.2%` 過寬，把 8 條剪枝軸一起推過戰術懸崖）。
2. **嚴禁將高度耦合的 `LMR` 與 `FP/RFP/NMP` 混進同一個 SPSA 向量**：拆成 4–6 軸小群組分開調，消除跨軸曲率偏誤與乘數雪崩（`lmr_d × FP_MULTIPLIER`）。
3. **訓練深度直接對齊驗證時控**：建議使用 `300k–400k nodes` 或 `movetime`，並優先等待 NNUE 就緒後再執行搜尋常數重調。
