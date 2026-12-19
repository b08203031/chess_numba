# 對局式 HCE 評估權重 SPSA (`tune_eval_match/`)

本目錄負責 **Classical HCE 非靜態／搜尋耦合評估權重的單進程共享 JIT 對局式 SPSA**。
靜態 Texel 調參難以避免 qsearch 視界偏差與殘局交互影響的項目（威脅 `THREAT_*`、王安全 `KING_DANGER_*`/`SAFE_CHECK_*`/`KING_ATTACK_WEIGHTS`、空間 `SPACE_*`、子力協調 `Pieces`、不平衡 `IMBALANCE_*`、通路兵動態項與 `Initiative` 等）統一透過 `SearchContext.eval_weights` 進行實戰對局調優。

---

## 1. 為什麼使用單進程共享 JIT？

* Numba `@njit` 會凍結模組層級的全域常數，若每回合重開 UCI 子進程將重新編譯或產生跨進程負擔。
* `SearchContext.eval_weights`（長度 **`128`** 的 `np.int32[::1]` StructRef 欄位，`0..127` 全滿掛載）在 `nopython` 下為**即時可變陣列**；整個 SPSA 僅編譯一次機器碼，透過 `ThreadPoolExecutor` 平行進行換先對局（Numba 釋放 GIL），更新權重時同步使 `material_table` 與 `pawn_table` 失效（無過期快取殘留）。

---

## 2. Fishtest Async HCE SPSA（`--async-spsa`，預設推薦） vs 批次 L1/L2

| 模式 | 每次更新局數 | 學習率尺度 (`r_end`) | 適用場景 |
| :--- | :---: | :---: | :--- |
| **`--async-spsa`（推薦）** | **2 局（1 對換先）** | **Fishtest `0.002 × r_scale`** | 8 核心長程 `20k–50k` 對優化（無 Winner's Curse、ThreadPool 零等待滿載、可隨時 `--resume`） |
| **傳統批次 L1/L2** | `300–500` 局 | `1.5–2.0` | 小規模快速掃描＋保留開局集 SPRT 門檻驗證 |

---

## 3. 可調參數區塊 (`--block`) 與 `EVAL_PARAM_INDEX`（0..127 全滿）

所有參數預設值一律從現行 `chess_engine/classical/constants.py` **即時讀取**，並支援 `--params P1,P2,...` 自訂任意子集。

### Async HCE 策展組合包（推薦）

| `--block` | 維度 | 內容說明 |
| :--- | ---: | :--- |
| **`ks_danger_v2`** | 12 | **Round 2 首選（無離散炸彈）**：王安全非線性內部係數（`WEAK_SQ`/`ATTACK_ON_KING_SQ`/`UNSAFE_CHECK`/`BLOCKERS`/`KNIGHT_DEF`/`OFFSET`/`NO_QUEEN`/`EG_SAFETY_SCALE`/`BLOCKED_STORM*`/`SPACE_THRESHOLD`）＋ `KING_DANGER_OUT_MG_NUM` 尺度錨點（區塊內校準 `c_end` 與邊界） |
| **`threats_core_v1`** | 15 | **Round 2 次選（無離散炸彈）**：中殘局高覆蓋率威脅項（排除 `<0.5 cp` 冷門項與 `THREAT_RESTRICTED_PIECE_*`） |
| **`endgame_passed_clean`** | 12 | **Round 2 第三輪（無離散炸彈）**：去除 8 顆小整數乘數炸彈後的通路兵 Rank 3–6、File Bonus 與殘局主動權 |
| `hce_core_async` | 26 | Round 1 核心交叉組合包（`KING_ATTACK_WEIGHT_*`、`SAFE_CHECK_*`、`KING_DANGER_OUT_{MG,EG}_NUM`、`SPACE_*`、`MINOR_BEHIND_PAWN`、`TRAPPED_ROOK`、`KING_PROTECTOR`、`BISHOP_PAIR_BONUS`、`WEAK_QUEEN_MG`、通路兵與 `IMBALANCE_SCALE_MG`、`THREAT_SAFE_PAWN_MG`） |
| `hce_ks_space` | 22 | 完整王安全（攻擊權重、安全將軍、danger 係數與二次輸出尺度）＋空間（`SPACE_THRESHOLD/BONUS/SCALE`） |
| `hce_pieces` / `pieces` | 24 | 12 組棋子與協調特徵（`KING_PROTECTOR`、`MINOR_BEHIND_PAWN`、`BISHOP_PAWNS_PENALTY`、`LONG_DIAGONAL_BISHOP`、`TRAPPED_ROOK`、`ROOK_ON_QUEEN_FILE`、`WEAK_QUEEN`、`REACHABLE_OUTPOST`、`BISHOP_PAIR_BONUS/PAWN_SCALE`、`ROOK_ON_SEMI_OPEN/OPEN`） |
| `hce_endgame_passed` | 23 | `passed` (10) ＋ `passed_rank` (8) ＋ `initiative` (5：`KING_PAWN_DIST_PENALTY_EG` 與 `INITIATIVE_*`) |
| `hce_material_imb` | 12 | `MAT_{N,B,R,Q}_{MG,EG}` ＋ `IMBALANCE_{DIVISOR,SCALE_MG,SCALE_EG}` ＋ `TEMPO_BONUS` |

### 單模組細分區塊

| `--block` | 維度 | 內容說明 |
| :--- | ---: | :--- |
| `threats_mg` *(預設)* | 17 | 全中局威脅權重 |
| `threats_eg` | 17 | 全殘局威脅權重 |
| `threats` | 34 | 完整威脅表（`threats_mg` + `threats_eg`） |
| `king_weights` | 11 | 高槓桿王安全權重與輸出尺度 |
| `g4` | 14 | `TEMPO_BONUS`、`SAFE_CHECK_*`、`KING_DANGER_*`（含 `NO_QUEEN_ROOKLESS`） |
| `a` | 14 | 王翼攻防、盾回授、`PAWNLESS_FLANK`、`FLANK_ATTACKS`、`KING_DANGER_OUT_*`、`SHELTER_BASE_*`、`BLOCKED_STORM*` |
| `space` | 3 | `SPACE_THRESHOLD`、`SPACE_BONUS_DIVISOR`、`SPACE_SCALE_DIVISOR` |
| `passed` | 10 | 通路兵路徑安全、動態乘數/偏置、王距與邊線加成 |
| `passed_rank` | 8 | 通路兵第 3–6 線 MG/EG 獎勵 |
| `pieces` / `initiative` | 24 / 5 | 棋子協調（`99..122`）與王兵距離／Initiative（`123..127`） |
| `material` / `imbalance` | 10 / 3 | `MAT_{N,B,R,Q}_{MG,EG}` ＋不平衡多項式尺度與除數 |

執行 `python -m tune_eval_match.spsa_match --list-blocks` 可列出全部區塊與現行即時預設值。

---

## 4. 常用指令

```bash
# 0. 查看區塊與即時預設值（無需等待 JIT）
python -m tune_eval_match.spsa_match --list-blocks

# 1. Fishtest Async HCE SPSA（8 核心對戰，推薦；多開請為每組指定不同 --seed 與 --opening-seed）
python -u -m tune_eval_match.spsa_match --async-spsa --block hce_core_async \
  --iters 40000 --schedule-iterations 40000 --nodes 80000 -c 8 --tt-mb 16 \
  --r-scale 3.0 --spsa-a-ratio 0.1 --seed 42 --opening-seed 20260804 --adjudicate \
  --out-dir tournament_analysis/hce_core_v1

# 中斷無縫續跑
python -u -m tune_eval_match.spsa_match --async-spsa --block hce_core_async \
  --iters 40000 --nodes 80000 -c 8 --r-scale 3.0 --seed 42 --opening-seed 20260804 --adjudicate \
  --out-dir tournament_analysis/hce_core_v1 --resume

# 2. 診斷與顯著門檻過濾候選產出（純 Python、免編譯；預設 --candidate-mode latest 採 SF 風格最新值）
python -m tune_eval_match.summarize_run tournament_analysis/hce_core_v1/spsa_log.jsonl \
  --weight-mode linear --z-threshold 2.0 --candidate-mode latest \
  --out tournament_analysis/hce_core_v1/spsa_summary.json \
  --out-candidate tournament_analysis/hce_core_v1/latest_candidate.json \
  --out-sig tournament_analysis/hce_core_v1/latest_significant_candidate.json

# 2b. 深度統計檢定＋9 張視覺化圖表分析器（相容 HCE / Search SPSA；自動去重、t0 錨定、Omnibus χ²、BH-FDR、H1/H2 一致性）
python tools/analyze_spsa_log.py tournament_analysis/hce_core_v1/spsa_log.jsonl \
  --out-dir tournament_analysis/spsa_report_v1

# 3. 獨立 SPRT 驗證（對戰現行或 classical_old 基準，0 重編譯）
python -u tools/run_eval_param_match.py \
  --params-json tournament_analysis/hce_core_v1/latest_significant_candidate.json \
  --baseline-old --nodes 200000 --games 1000 --sprt 0,5 --batch-games 50 \
  --out tournament_analysis/verify_hce_core_200k.json
```

---

## 5. Colab 8 核心工作台、診斷 (`summarize_run.py`) 與回寫規範

* **Colab 工作台**：[`fishtest_hce_spsa_colab_runner.ipynb`](fishtest_hce_spsa_colab_runner.ipynb) 提供 8 核心一鍵暖機、Async HCE SPSA 啟動／`--resume`、Cell 5 診斷（含 `drift_z`、`RW1s%`、邊界警示、`scale_drift_summary` 與多路 **Stouffer `meta_z`** 共識）、Cell 6 零重編譯 SPRT 驗證與 Cell 7 `constants.py` 補丁匯出。
* **`summarize_run.py` 特色**：
  * 容錯 JSONL 解析器（`json.JSONDecoder().raw_decode`），可從 Google Drive FUSE 黏連行與半殘行自動搶救完整紀錄。
  * 預設採 **SF Fishtest 風格最新 `theta`**（`latest_params` 與僅套用 `|drift_z| >= z_threshold` 的 `latest_significant_params`，多跑共識則為 `meta_latest_params` / `meta_latest_significant_params`），避免爬坡期間 `tail_avg` 將有效進度往原點拉回；同時保留 `averaged_params` / `significant_params`（Polyak-Ruppert 線性尾部平均）供尾端收斂期對照。
* **匯出 / 套用 CLI**：`python -m tune_eval_match.export_constants --params-json <significant_candidate.json> --out-constants <path>`（支持直接讀入 `spsa_summary.json`、`best_params.json`、`latest_params.json` 或平坦 JSON；加 `--apply` 才會直接寫入 `chess_engine/classical/constants.py`）。

400k SPRT 通過後方可將變動寫入 `chess_engine/classical/constants.py`，依序執行 `python -m tuner.sync_constants_snapshot`、`python -m tuner.codegen.generate_tunable_eval`，並在明確確認後執行 `python tools/sync_classical_old.py --sync`。

---

## 6. 實驗紀錄與核心實戰經驗

* **`king_weights`（11 維，2026-11-19 ~ 20）❌ 已捨棄**：
  * 設定：L1 `games=300`、`nodes=80k`、`101` iters；L2 `games=500`、`nodes=200k`、`l2_min_score=0.510`、`l2_sprt=null`。
  * 結果：L1 `avg |score_plus - 0.5| = 0.0159`（低於 300 局隨機誤差）、最終 `drift_z` 全部 `|z| <= 1.41`；L2 在 `iter 49`（`0.517, +11.8±20.1 Elo`）與 `iter 99`（`0.516, +11.1±19.1 Elo`）靠 500 局抽樣波動擦邊過關，但 400k 驗證至 `g=500` 僅得 **`0.4790`（`-14.6 ± 18.3 Elo`, `LLR[0,10]=-2.26`）**。
* **`hce_core_async` Async SPSA（26 維，`v3 @ 200k, r_scale=3.0`，2026-12-15 ~ 16）✅ 階段驗證有效**：
  * **錯誤示範（僅抽 4 維拼裝 `b861772`）**：從 8,328 pairs 單抽 4 個高移動維度（`SAFE_CHECK_QUEEN=431`, `KING_DANGER_OUT_MG_NUM=136`, `SPACE_BONUS_DIVISOR=11`, `THREAT_SAFE_PAWN_MG=73`），遺漏 `SAFE_CHECK_KNIGHT=414` 等降權補償軸並觸發 `king_danger² × KING_DANGER_OUT_MG_NUM` 平方共振（中局戰術盤面 `p95` 偏移達 `57.1 cp`），於 `500ms × 2T` 實戰 1,074 局退步 **`-11.7 ± 11.0 Elo`（`LLR=-2.64`）**。
  * **正確做法（完整 26 維 `latest` 整包套用 `cf2579b` @ 10,342 pairs）**：於 **`200k` 固定節點（1,000 局）** 取得 **`+14.6 ± 13.1 Elo`**（`215W-612D-173L, 52.10%`, `LLR[0,+10]=+2.17`），並於 **`500ms × 2T`（進行中 266 局）** 維持 **`+13.1 ± 22.0 Elo`**（`42W-192D-32L, 51.9%`），較 4 維組翻轉 `+25 Elo` 且跨時控零衰減。
  * **同組 0-ply 反例**：同一包完整 26 維在 0-ply `eval_only_match`（2,000 局，和棋率僅 11%）反呈 **`-10.8 ± 9.4 Elo`**，確認搜尋耦合型 HCE 權重不可用 0-ply 對戰當作門檻。
* **`hce_core_v3_n200k` 40k 收官教訓（`39,751` unique pairs, `80.56h`, 2026-12-18）**：
  * 最終 `Omnibus χ²=19.97 (dof=26, ratio=0.77, p=0.793)`、`0/26` 維 `|z|>=2.0`、`H1/H2 r=-0.342`：實質收益集中在早期 `~10k–15k` pairs，`r_scale=3.0 × 40k` 使零訊號軸 `RW1σ` 達 `1.71 × c_end` 造成前半超調回吐；此外 `PASSED_DYNAMICS_MULT`（`±1 = 14.15 cp`）獨佔全組 `±c_end` 變異數 55.6%，且末段 `KING_PROTECTOR_{MG,EG}` 亦因 `round()` 量化跳變失真。
  * **Round 2 設計準則**：(1) 排除所有 `std(±1) >= 1.5 cp` 小整數炸彈與 `<0.5 cp` 死軸，改採 12–15 維策展區塊（`ks_danger_v2` → `threats_core_v1` → `endgame_passed_clean`）；(2) 收斂超參數為 `SCHEDULE_ITERS=25000`、`R_SCALE=1.8`（`RW1σ ≈ 0.8 × c_end`、0% 開局重複）；(3) `fishtest_hce_spsa_colab_runner.ipynb` 改為自動計算剩餘局數續跑並內嵌 `tools/analyze_spsa_log.py` 深度診斷與 9 張圖表。
* **實務規範**：
  1. **完整維度整包送測**：切忌從 SPSA 結果手動抽取 3–4 個耦合項；採 SF Fishtest 風格整包 `latest_params` 一起驗證。
  2. **跳過 0-ply 直接做搜尋實戰驗證**：HCE SPSA 候選應以 `200k` 固定節點與 `500ms` 錦標賽實戰為準；訓練深度建議 `>= 200k` 搭配 `r_scale=3.0`（或高局數批次 `--l2-sprt 0,10`）。
  3. **多開與續跑紀律**：多開務必使用不同 `--seed` 與 `--opening-seed`；`--resume` 須維持原 `nodes`/`r_scale`/`concurrency` 一致，並將 `--iters` 設為剩餘所需對數（`SCHEDULE_ITERS - done_iters`）。
