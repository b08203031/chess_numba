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
* **參數尺度與更新公式**：預設 `--scale-mode integer --rounding stochastic`（對齊 Fishtest：內部 `theta` 維持浮點累積，送進引擎的探測點 $\theta \pm c_k$ 採無偏**隨機捨入**，避免小 `c_end` 卡在整數格點）。依各參數自身 `c_end`、`canonical_r_end`（建議搭配 `--r-scale 0.25` 對齊 SF 預設 `r_end ≈ 0.0020`）與 Fishtest decay schedule（`A = spsa_a_ratio * paired_games`）更新並寫入 JSONL / `search_spsa_state.json`。
* **常數覆蓋審查（395 個搜尋相關常數不可全塞進 SPSA）**：
  1. **結構/索引常數（約 136 個，禁止調參）**：`DIAG_*`、`STAGE_*`、`MOVE_ORDER_SOURCE_*`、棋子/分數邊界。
  2. **無序離散模式（約 5 個，禁止 SPSA）**：如 `PROBCUT_STYLE_MODE`（`0=flat, 1=SF-style, 2=off`），必須單獨以 `run_search_param_match.py` 做 A/B 對測（SPSA 可加 `--profile runtime_continuous` 自動排除）。
  3. **核心即時軸（50 個，含拆組後的 `fishtest_slim_lmr` 8 軸與 `fishtest_slim_pruning` 6 軸）**：主要 L1 runtime SPSA 對象。依據 E155 教訓，**優先將 LMR 與剪枝拆開調優**——使用 **`--profile fishtest_slim_lmr`**（8 軸）或 **`--profile fishtest_slim_pruning`**（6 軸），搭配收斂後的 `c_end`（基準值 `2%–4.5%`）、`--rounding stochastic`、`--r-scale 0.25`（有效 `r_end ≈ 0.0020`）、`A_ratio=0.1`，以及真實時控（8 核 Colab 約 `800k–900k NPS/worker`，建議 `--nodes 0 --movetime-ms 250` ≈ `200k–230k` 節點，或 `--movetime-ms 350` ≈ `300k` 節點）或高節點（`--nodes 300000`）；保留 `fishtest_slim14`（14 軸聯集）與 `fishtest_core`（22 軸）作對照與相容。
  4. **Compile-time 候補軸（約 90 個）與非對稱峭壁經驗**：根據長期實驗紀錄（`SEARCH_ANALYSIS.md` Phase 22–29），多數剪枝/歷史除數門檻位於**極陡的非對稱凸優化峰頂**（例如 `HISTORY_MALUS_CAP=1500`、`PRUNING_CONTINUATION_THRESHOLD=-1400`、`LMR_DIVISOR_DEPTH_STEP=128`、`LMR_STAT_SCORE_DIV=3900`、`CORRECTION_MINOR_SCALE_NUM=170`、`LMR_CAPTURE_VICTIM_SCALE=796`），再往緊側跨出一小步常造成 -20 至 -40 Elo 斷崖。這類軸**應先用單軸/雙向邊界 A/B 掃描**（`run_search_param_match.py` 於 `200k–400k` nodes），確定值得高頻調優後再安全映射到 `SearchContext.tune[]`。

---

## 3. 標準四階段流程與指令

1. **L0 基線**：跑 `--list-params` 或固定預設做一次 warmup 確認 NPS 與深度穩定（不把 warmup 計入 NPS）。
2. **L1 SPSA 方向搜尋**（支援 **Fishtest Async SPSA** `--async-spsa`，或傳統批次 SPSA）：

```bash
# 查看拆組後的 profile 與收斂後參數
python -m tune_search.search_tuner --list-params --profile fishtest_slim_pruning
python -m tune_search.search_tuner --list-params --profile fishtest_slim_lmr

# (推薦) C++ 加速 Fishtest Async SPSA（拆組 6 軸 + 隨機捨入 + 真實時控 250ms ≈ 210k 節點，r_end≈0.0020）
python -u -m tune_search.search_tuner \
  --async-spsa --backend cpp --profile fishtest_slim_pruning \
  --scale-mode integer --rounding stochastic \
  --iter 15000 --schedule-iterations 15000 --nodes 0 --movetime-ms 250 \
  --concurrency 8 --tt-mb 16 --r-scale 0.25 --spsa-a-ratio 0.1 --adjudicate \
  --checkpoint-every 25 --log-every 20 \
  --state tune_search/states/fishtest_slim_pruning_mt250.json \
  --log tune_search/logs/fishtest_slim_pruning_mt250.jsonl

# 固定高節點模式（對齊 300k 驗證；LMR 組範例）
python -u -m tune_search.search_tuner \
  --async-spsa --backend auto --profile fishtest_slim_lmr \
  --scale-mode integer --rounding stochastic \
  --iter 25000 --schedule-iterations 25000 --nodes 300000 \
  --concurrency 8 --tt-mb 16 --r-scale 0.25 --spsa-a-ratio 0.1 --adjudicate \
  --checkpoint-every 25 --log-every 20 \
  --state tune_search/states/fishtest_slim_lmr_n300k.json \
  --log tune_search/logs/fishtest_slim_lmr_n300k.jsonl
```

* `--async-spsa` 預設強制每次更新為 `1` 對（`2` 局），可搭配 `--r-scale` 微調學習率倍率與 `--checkpoint-every` 控制狀態存檔頻率。
* 8 核心 Colab 一鍵執行檔見 [`fishtest_spsa_colab_runner.ipynb`](fishtest_spsa_colab_runner.ipynb)（支援 Google Drive 存檔與 `--resume` 續跑）。
* 中斷後保留相同配置加上 `--resume` 即可接續（`--iter` 表示「再增加幾次」；切換 `--scale-mode`、`--spsa-a-ratio`、`--r-scale` 或 `--async-spsa` 須更換 `--state`）。

3. **日誌信號檢驗與候選匯出**（勿直接取最後一個隨機游走點，改取後半段平均）：

```bash
python tune_search/summarize_run.py tune_search/logs/lmr_l1.jsonl --tail 0.5 --out tune_search/candidate_l1.json
```
* **判讀門檻**：`observed_sd / expected_sd < 1.3` 代表結果仍在純隨機游走噪聲內（需加局數或 iter）；關注 `|drift_z| >= 2.0` 的參數。

4. **L2 獨立高節點 SPRT 驗證與回寫**（統一透過 `tools/tournament.py`）：

```bash
python -u tools/tournament.py --cpp \
  --param-mode search --cand-json tune_search/candidate_l1.json \
  --nodes 200000 --games 2000 -c 8 --tt-mb 32 --sprt 0,5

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

---

## 6. HCE 與 NNUE 搜尋常數分離（2026-12-27）

* **單一真實來源（SSOT）**：在 [`chess_engine/classical/constants.py`](../chess_engine/classical/constants.py) 中將 50 個 runtime 搜尋槽位拆為兩套完整、彼此隔離的預設表：
  * **HCE**：模組層常數 + `default_search_tune_hce_array()`（如 `RFP_BASE_MULT=147`、`NMP_BASE=226`）。
  * **NNUE**：`NNUE_SEARCH_TUNE_DEFAULTS`（完整 50 鍵字典，由 `validate_registry()` 強制檢查 50/50 覆蓋率與邊界）+ `default_search_tune_nnue_array()`（目前保留 `RFP_BASE_MULT=150`、`NMP_BASE=230`）。
  * **C++ 同步**：`python cpp_engine/tools/export_tables.py --repo .` 會將兩表分別導出為 `DEFAULT_SEARCH_TUNE_HCE[50]` 與 `DEFAULT_SEARCH_TUNE_NNUE[50]`（`cpp_engine/src/tables_generated.h`）。
* **自動切換與客製覆寫保護**：Numba（`SearchContext`）與 C++（`SearchPool`）在啟用/關閉 NNUE 時都會自動切換至對應的預設搜尋表；若已透過 `SearchTune` / `apply_runtime_params` 手動覆寫參數，則保留客製值直到呼叫 `reset_search_tune` / `reset_context_search_tune`。
* **SPSA `--nnue` 整合與續跑防呆**：
  * `search_tuner.py` 依 `--nnue` 是否啟用自動載入對應預設起點（`--list-params` 亦會印出 `eval_mode=hce|nnue`）。
  * Checkpoint 與 JSONL 皆記錄 `eval_mode`（舊版缺省視為 `hce`）；`--resume` 會拒絕混跑 HCE 與 NNUE checkpoint。
  * 新增 Wave 3 靜態評估邊界組 **`fishtest_nnue_margins`**（6 軸：`RAZORING_COEFF`, `DELTA_PRUNING_MARGIN`, `PROBCUT_MARGIN`, `NMP_EVAL_MARGIN_DIV`, `SINGULAR_MARGIN_BASE`, `RFP_SCORE_BETA_WEIGHT`），並將 `RFP_BASE_MULT` 下界放寬為 `70`（`[70, 230]`）以因應 NNUE 較乾淨的評估。
  * 專用 NNUE Colab 執行檔見 [`fishtest_nnue_spsa_colab_runner.ipynb`](fishtest_nnue_spsa_colab_runner.ipynb)（3-Wave 路線圖 + `h1h2_consistent_candidate.json` 匯出 + `tools/tournament.py` NNUE vs NNUE 驗證）。

```bash
# 檢視 HCE 與 NNUE 各自的預設起點
python -m tune_search.search_tuner --list-params --profile fishtest_slim_pruning
python -m tune_search.search_tuner --list-params --profile fishtest_slim_pruning --nnue chess_engine/nnue/weights/net.nnue

# NNUE 搜尋參數 SPSA（獨立 --state / --log）
python -u -m tune_search.search_tuner \
  --async-spsa --backend cpp --nnue chess_engine/nnue/weights/net.nnue \
  --profile fishtest_slim_pruning --scale-mode integer --rounding stochastic \
  --iter 15000 --schedule-iterations 15000 --nodes 0 --movetime-ms 250 \
  --concurrency 8 --tt-mb 16 --r-scale 0.25 --spsa-a-ratio 0.1 --adjudicate \
  --state tune_search/states/fishtest_slim_pruning_nnue_mt250.json \
  --log tune_search/logs/fishtest_slim_pruning_nnue_mt250.jsonl
```

---

## 7. Classical HCE (`v12_kb_lam80`) 5-Wave 搜尋調參路線（2027-01-02）

由於 `DEFAULT_SEARCH_TUNE_HCE[50]` 是在 `v12_kb_lam80`（4-Bucket KPST + NNUE D8 蒸餾，靜態評估 `+21+ Elo`）之前調優的，為避免 E155 耦合過剪並對齊 Stockfish Fishtest 方法論，已以 **`val_pgn.npz` 1,000 盤 × `200k nodes`**（基準 `mean_depth = 16.596`）實測校準全 30 個候選軸，並淨化為 **27 個全高響應軸**（命中率 `89.1%–100.0%`、`|ΔScore| = 6.93–8.25 cp`、最大/最小比 `1.19×`、`c_end / |default| ≤ 10%`）：

* **新增與淨化 Profile**：
  * `hce_v12_eval_margins`（**5 軸**：`RAZORING_COEFF`, `DELTA_PRUNING_MARGIN`, `PROBCUT_MARGIN`, `SINGULAR_MARGIN_BASE`, `RFP_SCORE_BETA_WEIGHT`；剔除 200k 下僅 173/1000 命中、`1.18 cp` 之弱軸 `NMP_EVAL_MARGIN_DIV`）。
  * `history_runtime`（**4 軸**：`HISTORY_BONUS_SCALE`, `HISTORY_MALUS_CAP`, `HISTORY_QUIET_MALUS_DECAY_NUM`, `HISTORY_QUIET_MALUS_SCALE_NUM`；剔除 compile-time 軸與需 `depth ≥ 15` 僅 279/1000 命中、`1.47 cp` 之弱軸 `HISTORY_BONUS_CAP`）。
  * `see_runtime`（**4 軸**：`PRUNING_CAPTURE_SEE_MARGIN`, `PRUNING_QUIET_SEE_MARGIN`, `QS_SEE_THRESHOLD`, `CAP_SEE_CAPTHIST_NUM`；同步收緊 `c_end` 並剔除 0/1000 命中之完全死軸 `CHECK_SEE_THRESHOLD`，舊 `see` 5 軸仍保留相容）。
* **5-Wave 互不相交淨化路線（共 27 個高響應 Runtime 軸）**：
  1. **Wave 1** `fishtest_slim_pruning`（**6 軸**，`15,000` 對 = `30k` 盤）
  2. **Wave 2** `hce_v12_eval_margins`（**5 軸**，`15,000` 對 = `30k` 盤）
  3. **Wave 3** `fishtest_slim_lmr`（**8 軸**，`18,000` 對 = `36k` 盤）
  4. **Wave 4** `history_runtime`（**4 軸**，`12,000` 對 = `24k` 盤）
  5. **Wave 5** `see_runtime`（**4 軸**，`12,000` 對 = `24k` 盤）
* **標準超參數**：`--spsa-algo classic`、`--scale-mode integer --rounding stochastic`、`--r-scale 0.25`（有效 `r_end ≈ 0.0020`）、`--spsa-a-ratio 0.10`、真實時控 `--nodes 0 --movetime-ms 250`（Colab 8 核約 `210k–260k nodes/步`，亦可切 `--nodes 250000`）。
* **Colab + 本機雙棲執行檔**：[`hce_v12_search_spsa_colab_runner.ipynb`](hce_v12_search_spsa_colab_runner.ipynb)（本機 SSD 主寫入 + 每 `60s` 原子鏡像至 Google Drive / OneDrive、`make pgo-hce`、`tools/analyze_spsa_log.py` 9 圖表 + `h1h2_consistent_candidate.json` 匯出、`tools/tournament.py --param-mode search` `350ms`/`300k` 獨立驗收）。

