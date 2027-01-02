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
| **`threats_core_v1`** | 15 | **Round 2 目前主跑（無離散炸彈）**：從乾淨基準 `cf2579b` 起跑之中殘局高覆蓋率威脅項（排除 `<0.5 cp` 冷門項與 `THREAT_RESTRICTED_PIECE_*`；建議 `100k nodes`） |
| **`endgame_passed_clean`** | 12 | **Round 2 下一輪候選（無離散炸彈）**：去除 8 顆小整數乘數炸彈後的通路兵 Rank 3–6、File Bonus 與殘局主動權 |
| **`ks_danger_v2`** | 12 | **Round 2 已驗證平頂結案（不採用）**：王安全非線性內部係數＋ `KING_DANGER_OUT_MG_NUM` 錨點（`11,899` 對 `χ²/dof=0.83`，5,238 局合併 `+0.43 ± 5.01 Elo`，詳見 §6） |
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
* **`cf2579b` 基準確認與 `7979d41` 複驗（2026-12-19 ~ 20）**：
  * `cf2579b`（10.3k 完整 26 維 `latest`）為實戰驗證最強基準（見上節）。
  * `7979d41`（40k guarded 26 維 `latest`）對戰 `cf2579b`（`500ms × 2T`）：早期快照 `copy.ipynb` 252 局一度達 `+17.9 ± 21.0 Elo`（`37W-191D-24L, 52.6%, LLR=+0.66`），但長局 `copy 8.ipynb` 1,218 局反轉為 **`-7.7 ± 10.1 Elo`**（`151W-889D-178L, 48.9%, LLR=-2.09`）；兩場合併 **1,470 局**為 **`-3.31 ± 9.15 Elo`**（`188W-1080D-202L, 49.52%`）。故 `classical_old/` 已回退鎖定 `cf2579b`（`6057f90`）。
* **`ks_danger_v2_n200k`（12 維，`200k nodes, r_scale=1.8`, 2026-12-19 ~ 20）❌ 平頂結案不採用**：
  * **SPSA 診斷**：跑至 `11,899 / 25,000` unique pairs（23,798 局，`active=24.03h`, `495 pairs/h`, `speedup=7.97x`, `RW_budget_spent=70.4%`）。`10,099` 對時尚呈微弱同向（`χ²=12.47, ratio=1.04, Half-Split r=+0.380`），至 `11,899` 對全數崩跌為 **`Omnibus χ²=9.98 (dof=12, ratio=0.83, p=0.618)`**、**`Half-Split r=+0.042 (p=0.896)`**、`disp_cos=-0.132`、`sign_agree=6/12`、`0/12` 軸 `|z|>=2.0`（`q_FDR = 0.577~0.995`），`EG_SAFETY_SCALE`（H1 `+1.91` → H2 `-0.52`）等領頭軸全數回吐，證實該 12 軸已處於平坦區。
  * **三場實戰驗證（`c741129` = `7979d41 + ks_danger_v2@10,099` vs `cf2579b`）**：
    * 本地 `200k nodes`（1T, `d=18.95`, 2,000 局 / 1,000 對）：**`+1.56 ± 8.62 Elo`**（`355W-1299D-346L, 50.22%, Draw=65.0%`）
    * 本地 `505ms`（1T, `d=22.13`, `461k` nodes, 2,198 局 / 1,099 對，檔名 `300ms_c741129_vs_cf2579b.pgn`）：**`+4.11 ± 7.39 Elo`**（`326W-1572D-300L, 50.59%, Draw=71.5%`）
    * Colab `500ms × 2T`（1,040 局 / 520 對）：**`-9.69 ± 11.07 Elo`**（`142W-727D-171L, 48.61%, Draw=69.9%`）
    * **逆變異加權合併（5,238 局 / 2,619 對）**：**`+0.43 ± 5.01 Elo`**（`50.06%`, `SPRT[0,+5] LLR=-1.59`, `[-5,0] LLR=+2.20`, `[-3,+3] LLR=+0.36`）；Cochran's $Q=4.23$（`df=2, p=0.1207`）無統計異質性。
  * **關鍵結論**：三場看似分歧，實為真實差距接近 `0 Elo` 下的正常抽樣波動（`n200k` 單場內 500 局分段即從 `-9.0` 擺盪至 `+13.2 Elo`）；同深度 `200k` 沒變強、更深 `505ms` 也沒退步，排除「`200k` 訓練太淺」假設。此外 `c741129` 還疊加了 `7979d41` 的微幅負債，且 11/12 參數在 `cf2579b` 與 `7979d41` 上原本相同，故無需用 `cf2579b` 重跑 `ks_danger_v2`；已將 `classical/constants.py` 回退至乾淨 `cf2579b` 並轉投 `threats_core_v1`。
* **`threats_core_v1_n100k`（15 維，`100k nodes, r_scale=1.8`, 2026-12-20 ~ 22）❌ 平頂結案不採用**：
  * **SPSA 診斷**：完成 `24,914 / 25,000` unique pairs（49,828 局，`active=25.82h`, `965 pairs/h`, `speedup=7.96x`, `RW_budget_spent=99.6%`），**`Omnibus χ²=13.74 (dof=15, ratio=0.92, p=0.546)`**、**`0/15` 軸 `|z|>=2.0`**（最低 `q_FDR = 0.619`）、**`Half-Split r=-0.358 (p=0.190)`**，呈現標準純隨機漫步。
  * **SPRT 驗證（`sprt_validation_latest.json`, `200k nodes`, 14 軸變動）**：2,000 局 / 1,000 pairs 得 `49.95%`、**`-0.35 ± 8.93 Elo`**、`Penta=[30, 230, 477, 238, 25]`、`SPRT[0,+5] LLR=-0.69`（`inconclusive_at_cap`）、`SPRT[0,+10] LLR=-2.57`、`[-3,+3] LLR=-0.10`、`[-5,0] LLR=+0.52`。
  * **本機 `500ms` 複驗最終結果（`exp/threats-v1-vs-cf2579b` / `053a8b2`, 1T, TT 64MB）**：**4,000 局（2,000 pairs）** 得 `630W-2735D-635L`（`49.94%`）、**`-0.43 ± 5.80 Elo`**、`Penta=[40, 421, 1085, 412, 42]`、`LLR[0,+5]=-1.67`、`LLR[0,+10]=-6.20`（H0❌）、`[-3,+3]=-0.30`、`[-5,0]=+1.18`（NPS `939,682` vs `939,671`，深度 `22.05` vs `22.04`）。
  * **跨時控合併（`200k` 2,000 局 + `500ms` 4,000 局 = 6,000 局 / 3,000 pairs）**：Pooled `Penta=[70, 651, 1562, 650, 67]`（`49.94%`），**`IVW Elo = -0.41 ± 4.86 Elo`**（`Cochran Q = 0.000, df=1, p=0.9872`），Pooled `LLR[0,+5]=-2.34`、`LLR[0,+10]=-8.71`（H0❌）→ **正式結案棄用**。與 `ks_danger_v2` 兩輪合計逾 7.3 萬局顯示現有 KS/Threats 權重已達平坦高原；最後一輪特化區塊改推基於 Plan B `f341605` 的 **`material_imb_v2`**（12 維，移除共線 `IMBALANCE_DIVISOR`、納入 `INITIATIVE_OFFSET_EG`）。
* **實務規範（7 大核心經驗）**：
  1. **完整維度整包送測**：切忌從 SPSA 結果手動抽取 3–4 個耦合項；採 SF Fishtest 風格整包 `latest_params` 一起驗證。
  2. **跳過 0-ply，大樣本跨場統計決策**：HCE SPSA 候選不看 0-ply；至少累積 **`>= 1,000` 局**（建議 `2,000+` 局或 SPRT 邊界），多場併看時以逆變異加權合併 CI 與 Cochran's Q 判讀，嚴禁憑 `<500` 局波動決定同步基準。
  3. **診斷早停止損**：當 `RW_budget_spent >= 65%` 且 `Omnibus χ²/dof <= 1.0`、`0` 軸 `|drift_z| >= 2.0`、`Half-Split r <= 0.1` 時，即判定該區塊處於平頂並停損換題，不硬燒剩餘排程。
  4. **節點數與學習率平衡**：HCE SPSA 優先採 **`80k–100k nodes`**（`d≈16–17`、速度約 `200k` 的 `2×`，單位時間信噪比更高）搭配 **`r_scale = 1.5–1.8`** 與 `SCHEDULE_ITERS = 25000`（`RW1σ ≈ 0.8 × c_end`，抑制超調回吐）；訓練完成後再用 `200k` 與 `500ms` 驗證跨深度泛化。
  5. **乾淨最強起點原則**：每輪新 SPSA 開跑前，務必將 `classical/constants.py` 鎖回已驗證最強基準（避免背負未驗證候選的 `-2~-3 Elo` 負債污染訊號）。
  6. **區塊優先順序與禁用清單**：優先投入動態威脅（`threats_core_v1`）與通路兵／殘局（`endgame_passed_clean`）等靜態 Texel 易失真模組；嚴禁納入 `std(±1) >= 1.5 cp` 小整數乘數炸彈或 `<0.5 cp` 死軸。
  7. **多開與續跑紀律**：多開務必使用不同 `--seed` 與 `--opening-seed`；`--resume` 須維持原 `nodes`/`r_scale`/`SCHEDULE_ITERS`/`concurrency` 一致，並將 `--iters` 設為剩餘所需對數（`SCHEDULE_ITERS - done_iters`）。
* **`material_imb_v2_n100k`（12 維，`100k nodes, r_scale=1.5`, 2026-12-22 ~ 23）✅ 接納 `iter=6566` Omnibus 峰值並同步基準**：
  * **SPSA 軌跡**（`spsa_log (5).jsonl`, `14,967 / 15,000` updates）：排除 `iter=10` 早期雜訊後，全局 Omnibus 最高點位於 **`iter=6566`**（`χ²=24.52, dof=12, ratio=2.0435, p=0.01726`）；終點 `15,000` 為 `χ²=16.08 (ratio=1.3402, p=0.1875)`（後半段 `MAT_Q_EG` 單獨拉升至 `1340 (+18)`）。
  * **三場獨立隔離對戰（vs Plan B `classical_old/`）**：
    * `10,360` latest（Colab `500ms × 2T`, `material_imb_v2_10360_vs_old_500ms.pgn`, **6,000 局 / 3,000 pairs**）：`999W-4035D-966L`（`50.28%`）、**`+1.91 ± 4.79 Elo`**、`Penta=[62, 625, 1594, 656, 63]`、`LLR[-5,0]=+3.693`（**H1✅**）、`LLR[-3,+3]=+1.920`、`LLR[0,+5]=-0.493`、`LLR[0,+10]=-5.170`（H0❌）。
    * `15,000` latest（本機 `500ms × 1T`, `500ms_material_imb_v2_15k_vs_old.pgn`, 中途停 480 局）：`67W-341D-72L`（`49.48%`）、`-3.62 ± 16.49 Elo`、`LLR[0,+5]=-0.434`。
    * **`iter=6566` Omnibus 峰值**（本機 `500ms × 1T`, `500ms_material_imb_v2_omnibus6566_vs_old.pgn`, **2,000 局 / 1,000 pairs**）：`328W-1388D-284L`（`51.10%`, `+44`）、**`+7.64 ± 8.05 Elo`**、`Penta=[12, 198, 548, 218, 24]`、`Quartiles=[50.00%, 51.10%, 51.70%, 51.60%]`、`LLR[-5,0]=+3.011`（**H1✅**）、`LLR[-3,+3]=+2.723`、`LLR[0,+5]=+1.527`、`LLR[0,+10]=+1.570`。
  * **同步結論**：兩份獨立實戰（`10,360` 6,000 局 + `iter=6566` 2,000 局）皆通過 `SPRT[-5, 0]` 非退步檢定，顯示真實收益為微幅正向（約 `+2 ~ +7 Elo`）。已於 2026-12-23 **僅將 `iter=6566` 的 11 個常數**（`N+4/B+4/R-4/Q+1` MG、`N-9/B-3/R+2/Q+3` EG、`IMBALANCE_SCALE_MG=65`、`TEMPO_BONUS=21`、`INITIATIVE_OFFSET_EG=-44`，`IMBALANCE_SCALE_EG` 維持 `80`）同步進 `classical_old/constants.py`，未混入主工作區未接納的 M4 與 `pawns.py`。
* **`pawn_advance_v1_n100k`（12 維，`100k nodes, r_scale=1.5`, 2026-12-24 ~ 25）✅ 接納 `h1h2_consistent` 3 軸（`PASSED_RANK5/6`）並同步基準**：
  * **子集診斷**（`19,912 / 20,000` updates）：全域 `χ²/dof=0.85`（`H1/H2 r=-0.411`），拆解發現 `PAWN_PST` 6 軸純屬雜訊（`χ²/dof=0.324, r=-0.734`），訊號集中於 `PASSED_RANK5/6`（`PASSED_RANK5_EG` 4/4 四分位全負、`full_z=-2.31`）。
  * **四組候選 @ `400k nodes`**：`latest` 12 軸 `-3.2 ± 12.3`（982g, ❌）、`omni_peak` 12 軸 `-7.5 ± 13.1`（832g, ❌）、單軸 `PASSED_RANK5_EG=89` `-10.1 ± 16.4`（514g, ❌）、**`h1h2_consistent` 3 軸（`PASSED_PAWN_BONUS[5]=[63, 91], [6]=[126, 91]`）2,080 局 `377W-1400D-303L`（`51.78%` / `+74`）、`+12.37 ± 8.01 Elo`（`[+4.36, +20.38]`）、`SPRT[0,+5]=+2.96` H1✅、`[0,+10]=+4.42` H1✅、`[-5,0]=+4.46` H1✅（`51-80` 步長局 `+58` 局貢獻 78% 淨勝）**。已完整同步 `classical_old/`、`tuner/constants_snapshot.py` 與 `cpp_engine/`。
  * **新紀律**：未來 SPSA 結案檢定必並列測試 **`h1h2_consistent`（過濾後 `tail50`）** 與整包 `tail50`，避免高原雜訊軸稀釋少數真實正向軸。

---

## 7. 現代校準版 C++ 分區塊對局 SPSA 架構（2026-12-30，捨棄 CMA-ES）

針對 `v11` / `v12` 等現代 C++ HCE 標頭檔（`cpp_engine/src/hce_params_redesign.h`）建立零 Numba 匯入負擔的純 C++ `match-worker` 分區塊 SPSA 調參架構（經統計數學與旋轉病態峽谷 Monte Carlo 實測，相同 30,000 盤對戰預算下直接對戰 SPSA 的 Fisher Information 比 `vs_mean` Rank CMA-ES 高 **`6.44×`**，故全面捨棄 CMA-ES 改走分區塊校準 SPSA）：

* **[`header_sync.py`](header_sync.py)**：直接由任意 C++ HCE 標頭檔（`--base-header`）解析精確 `DEFAULT_EVAL_WEIGHTS[128]` 作為初始點，透過 `--export-header` 自動輸出防 CRCRLF 且守衛 `static_assert` 的修補後標頭檔，並預設載入 Stockfish 官方 `UHO_Lichess_4852_v1.epd` 開局庫。
* **[`sota_spsa.py`](sota_spsa.py)**（`--spsa-algo adam` / `adam_ortho`，同時掛載於 [`spsa_match.py`](spsa_match.py) 與 [`../tune_search/search_tuner.py`](../tune_search/search_tuner.py)）：
  1. **正規化座標空間**（$u_i = (\theta_i - \theta_{i,0})/c_i$，尺度不變）
  2. **Rademacher `±1` 預設擾動**（峰度 $\kappa=1$ 最低，高雜訊西洋棋下 SNR 優於 Haar QR；仍保留 `--ortho-probes` 選配）
  3. **無偏隨機捨入 + 邊界精確有效步長補償**（消除 `c=1` 小整數死區）
  4. **Robbins-Monro 校準 Adam-SPSA v2**（`lr=0.014`、`A_ratio=0.15`、平方可和衰減指數 `0.85*alpha≈0.512`、`beta1=0.85`、`beta2=0.997` + 跨軸 `0.5*mean(v_hat)` 下界護欄防貼牆放大）
  5. **零初始偏差 Polyak-Ruppert EMA**（`ema_decay=0.9995`，有效尾窗 ~2,000 對，以 $s_t/(1-\rho^t)$ 精確去偏並持久化 `ema_accum`）與 [`../tools/analyze_spsa_log.py`](../tools/analyze_spsa_log.py) / [`summarize_run.py`](summarize_run.py) 同步套用精確 AR(1) 長期變異數修正（$\frac{1+\beta_1}{1-\beta_1}$）
  6. **Colab Drive FUSE 安全落盤與精簡 JSONL**（`DurableJsonlWriter`：偵測 `/content/drive/` 自動本機 `/tmp` spool + `fsync` 原子同步，精簡重複欄位縮減 ~55% 日誌體積，防尾端截斷與半行壞檔）
* **4 階段乾淨無共線、無炸彈 `HCE_v12` 專用區塊**（搭配本機／Colab 雙儲存工作台 [`hce_v12_spsa_blocks_runner.ipynb`](hce_v12_spsa_blocks_runner.ipynb) 逐階段串接調優）：
  1. `v12_stage1_king_danger_core`（8 維，已於 `200k nodes` × `7,899` 對及 **2,320 局 @ 200k** 實戰驗收結案，維持 `v12_kb_lam80`：`Elo -3.00 ± 8.56`, `SPRT[0,+10] LLR=-4.194` H0❌，確認現有王安全係數位於平頂高原）
  2. `v12_stage2_threats_mg_scales`（**14 維等靈敏度校準**，經 `val_pgn.npz` 10,000 盤剔除 4 顆死軸；100k SPSA 實戰驗收：`iter=7327` 2,000 局 @ 200k **`+5.91 ± 9.60 Elo`** LOS `88.6%`，`iter=11225` 1,520 局 @ 300k **`-1.83 ± 10.53 Elo`** `SPRT[0,+10] LLR=-2.367`，維持 `v12_kb_lam80`）
  3. `v12_stage3_threats_eg`（**11 維等靈敏度校準**，已於 `200k nodes` × `4,725` 對觸發 `WARN_WEAK_SIGNAL` 早停：$\chi^2/\text{dof}=0.85, p=0.588, \text{H1/H2 } r=-0.125$；僅前 2 軸 `THREAT_HANGING_EG`/`THREAT_BY_MINOR_B_EG` 前後半同向納入 Stage 5 複驗）
  4. `v12_stage4_passed_path`（**6 維校準**，經 10,000 盤實測剔除 `5.51 cp/step` 乘數炸彈 `KING_PROX_ENEMY_MULT`，且 200k 單軸 1D 掃描 6/7/9/10 vs 8 各 120 局全敗 `-17 ~ -41 Elo`，確認基準 `8` 已在尖峰；本階段實測偏雜訊暫跳過）
  5. `v12_s123_top7_polish`（**7 維 S1–S3 聯合獨立複驗塊 — 選項 A Stockfish 經典規格**，採「大探針 `c_end ≈ 1.35 cp`（10,000 盤 `val_pgn.npz` 實測 `1.02–1.38 cp`, `1.35×` max/min, 7 維總 RMS `3.45 cp`）＋低雜訊步長 `classic` `r_scale=1.5` (`r_end=0.003`, `A_ratio=0.10`, `RW1σ ≈ 0.41 c_end`)」，對比先前 `c=0.70 cp + Adam lr=0.011` 可將雜訊稅壓低 ~75% 並提升單局 SNR `+70%`；建議 `200k nodes`, `10k` 對, `seed=20270501`）
* **`v12_stage1_king_danger` 60k 首輪實測結案與 200k 1D 尺度探針（2026-12-31，不採用，維持乾淨 `v12_kb_lam80`）**：
  * **SPSA 訓練**（`16,000` 對, `60k nodes`, `A_ratio=0.10`, `ema_decay=0.9997`）：`14,692` 對報告顯示 Omnibus $\chi^2=24.10$（`dof=16, ratio=1.51, p=0.0873`）、`FDR q<0.10 = 0/16`、`H1/H2 r=+0.300`（前 4 軸 `ATTACK_WEIGHT_B`, `OFFSET`, `UNSAFE_CHECK`, `OUT_MG_NUM` 全同向，後 7 軸純雜訊）。
  * **200k nodes 獨立 UHO 驗收（`data/uho_30k.epd`, `seed=20269991`, `TT=64MB`）**：
    * 整包 15 軸 `ema`（**1,000 局 / 500 對**）：`495.5 - 504.5`（`49.55%`）、**`-3.13 ± 12.72 Elo`**、`Penta=[15, 125, 223, 128, 9]`、`SPRT[0,+10] LLR=-1.929`（Q1 `+30.7` → Q2 `-7.0` / Q3 `-8.3` / Q4 `-27.9`）。
    * 子集 7 軸 `h1h2_consistent`（**1,000 局 / 500 對**）：`491.5 - 508.5`（`49.15%`）、**`-5.91 ± 13.15 Elo`**、`Penta=[21, 119, 229, 118, 13]`、`SPRT[0,+10] LLR=-2.425`（抽子集破壞二次王安全 $kd^2$ 內部補償耦合，反較整包更差）。
  * **200k 1D 王安全尺度探針（`KING_DANGER_OUT_MG_NUM` vs `141`, 各 100 局 @ 200k, `seed=20268881`）**：
    * `130` vs `141`（`-7.8%`）：`41.5 - 58.5`（`41.50%`）、**`-59.64 ± 42.78 Elo`**（**`LOS = 0.3%`**, `Penta=[3, 20, 19, 7, 1]`）—— **向下存在陡峭懸崖**。
    * `152` vs `141`（`+7.8%`）：`50.0 - 50.0`（`50.00%`）、**`0.00 ± 41.98 Elo`**（`LOS = 50.0%`, `Penta=[2, 10, 27, 8, 3]`）—— 向上平緩安全。
    * **根因證實**：`60k` 淺搜 SPSA 系統性把 `OUT_MG_NUM` 往下推（`141 → 134`），正中 `200k` 深度下的非對稱向下懸崖；後續王安全改採 8 維 `v12_stage1_king_danger_core` 並拉高訓練節點數。
  * **系統升級**：已收緊 `analyze_spsa_log.py` 的 `CONVERGED_SIGNAL` 多重檢定門檻（需 `FDR q<0.10` 或 `chi2/dof>=1.55 & r>=0.30` 或 `>=2` 軸顯著），升級去偏 EMA（`0.9995`）、`A_ratio=0.15`、FUSE 本機 spool `DurableJsonlWriter`，並修復 `summarize_run.py` 的 AR(1) `3.51×` `drift_z` 虛膨與 `t0` 回退錯位。
* **`v12_stage1_king_danger_core` 8 維 200k 複驗結案（2027-01-01，不採用，正式封存 Stage 1 王安全純權重微調）**：
  * **SPSA 訓練**（`spsa_v12_s1_kd_core8_n100k_adam`, `7,899 / 12,000` 對, `200k nodes`, `A_ratio=0.15`, `ema_decay=0.9995`）：Omnibus $\chi^2=8.20$（`dof=8, ratio=1.03, p=0.414`）、`FDR q<0.10 = 0/8`、`H1/H2 r=-0.299`（`sign_agree=4/8`）、`RW_budget_spent=83.0%`；僅 `KING_DANGER_UNSAFE_CHECK`（`80→88`, `z=+2.03`）與 `SAFE_CHECK_QUEEN`（`446→470`, `z=+1.60`）微幅正向漂移，其餘 6 軸近基準震盪。
  * **200k nodes 獨立 UHO 驗收（`iter=7900` 官方 EMA 6 權重：`1=470, 2=461, 6=88, 11=-1, 54=52, 56=33` vs `v12_kb_lam80`，`data/uho_30k.epd`, `seed=20269991`, `TT=64MB`）**：
    * 1,000 局中繼：`507.5 - 492.5`（`50.75%`）、`+5.21 ± 12.86 Elo`（`LOS=78.65%`）。
    * **2,320 局（1,160 對，不重複開局）終止**：`1150.0 - 1170.0`（`49.57%`）、**`-3.00 ± 8.56 Elo`**（`LOS = 24.63%`）、`Penta=[40, 285, 520, 285, 30]`、`SPRT[0,+10] LLR=-4.194`（**H0❌ 拒絕**）、`SPRT[0,+5] LLR=-1.442`、`SPRT[-3,+3] LLR=-0.943`、`SPRT[-5,0] LLR=-0.130`。
  * **結案結論**：經重新稽核 `match_worker.cpp`、`spsa_match.py` 與 `sota_spsa.py` 確認權重注入、換邊計分與梯度符號皆無 bug；三組 Stage 1 獨立驗收（`-3.13`, `-5.91`, `-3.00 Elo`）搭配 1D 懸崖/平頂探針與 $\chi^2/\text{dof}=1.03$ 一致證明：**NNUE D8 蒸餾出的 `v12_kb_lam80` 王安全權重本身已達平頂飽和**，在平頂上隨機遊走只會付出二階曲率懲罰（`-2~-4 Elo`）。正式封存 Stage 1 王安全權重微調，保留乾淨 `v12_kb_lam80` 並全面轉往 **Stage 2（14 維 Threats/Imbalance/Space/Tempo）** 與評估結構改良。
