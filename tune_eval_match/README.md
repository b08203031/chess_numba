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
| **`hce_core_async`** | 26 | **核心交叉組合包（首選）**：高槓桿 `KING_ATTACK_WEIGHT_*`、`SAFE_CHECK_*`、`KING_DANGER_OUT_{MG,EG}_NUM`、`SPACE_*`、`MINOR_BEHIND_PAWN`、`TRAPPED_ROOK`、`KING_PROTECTOR`、`BISHOP_PAIR_BONUS`、`WEAK_QUEEN_MG`、通路兵與 `IMBALANCE_SCALE_MG`、`THREAT_SAFE_PAWN_MG` |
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

## 6. 實驗紀錄與防假陽性經驗（2026-11-20）

* **`king_weights`（11 維，2026-11-19 ~ 20）❌ 已捨棄**：
  * 設定：L1 `games=300`、`nodes=80k`、`101` iters；L2 `games=500`、`nodes=200k`、`l2_min_score=0.510`、`l2_sprt=null`。
  * 結果：L1 `avg |score_plus - 0.5| = 0.0159`（低於 300 局隨機誤差）、最終 `drift_z` 全部 `|z| <= 1.41`；L2 在 `iter 49`（`0.517, +11.8±20.1 Elo`）與 `iter 99`（`0.516, +11.1±19.1 Elo`）靠 500 局抽樣波動擦邊過關，但 400k 驗證至 `g=500` 僅得 **`0.4790`（`-14.6 ± 18.3 Elo`, `LLR[0,10]=-2.26`）**。
* **實務規範**：
  1. 避免在已飽和的 `king_weights` 上用低局數（`300`）做高維擾動，優先選擇未調優區塊（如 `--block space`、`imbalance`、`threats_mg`）。
  2. L2 建議開啟 **`--l2-sprt 0,10`**（或至少 `--l2-games 1000`），避免 500 局 `±19 Elo` 誤差造成多次檢定假陽性（Winner's Curse）。
