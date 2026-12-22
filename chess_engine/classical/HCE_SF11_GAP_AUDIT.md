# Classical HCE 與 Stockfish 11 — 對齊審核報告

**日期：** 2026-07-11（HCE **B5+P2+C2** 定稿；搜尋 **PR-A+B+C KNOWN_WIN 護欄** 定稿；評估 P3 回滾）  
**範圍：** `chess_engine/classical` 手工評估（HCE） vs `stockfish_11`  
**基準分支狀態：**

| 目錄 | 內容 |
| :--- | :--- |
| `chess_engine/classical` | **HCE B5+P2+C2** + **搜尋 PR-A+B+C**（RFP/NMP/ProbCut/Razor + correction clamp） |
| `chess_engine/classical_old` | 搜尋／評估程式與 `classical` 同步；保留調參前 `constants.py` 作純參數 A/B 基準 |

**結論摘要：** 核心結構與 SF11 **高度對齊**。本文為 HCE 對齊**唯一主文件**（舊 `EVALUATION_ANALYSIS` / `PAWN_EVALUATION_DIFFERENCES` / `RESEARCH_REPORT` 已刪除；`classical_old/` 亦不維護 markdown）。

> **檔案現況（2026-11-16 校對）**：本文提及的 `tests/test_phase_a_eval.py`、`tests/test_p3_eval.py`、`tests/test_kpk_golden.py`、`tools/verify_kpk_golden.py`、`tools/verify_endgame_vs_sf.py`、`tools/kpk_sf11_reference.py` 與 `tournament_analysis/PHASE_{A,B,B4}_TOURNAMENT_ANALYSIS.md` 已於 2026-09-26（commit `ae30946`）清理；現行殘局回歸以 `tests/test_endgame_conformance.py` 為準，其餘僅為歷史紀錄，可用 `git show ae30946^:<path>` 取回。

**對戰摘要：**

| 測試 | 結果 | 文件 |
| :--- | :--- | :--- |
| 階段 A 整包 vs 更舊 Old | ~**+61 Elo** / 80 局（顯著） | `PHASE_A_TOURNAMENT_ANALYSIS.md` |
| B（尺度混用）vs A | ~**−9 Elo** / 120 局 | — |
| **B（尺度一致）vs A** | ~**+30 Elo** / **200 局**（CI 含 0） | `PHASE_B_TOURNAMENT_ANALYSIS.md` |
| **B4（去通路兵材質 scale）vs B3** | ~**+9 Elo** / **200 局**（51.25%，CI 含 0，**打平**） | `PHASE_B4_TOURNAMENT_ANALYSIS.md` |
| **B5+P2 vs 改前 Old** | ~**+30 Elo** / **352 局**（54.26%，CI **[3.1, 56.6]**，**顯著**） | 見歷史 PGN / 當期統計 |
| **搜尋 PR-A（RFP/NMP 護欄）** | **50.0%** / **64 局**（Elo 0）→ **定稿** | [SEARCH_EVAL_INTERFACE.md](SEARCH_EVAL_INTERFACE.md) |
| **搜尋 PR-B+C（ProbCut/Razor + clamp）** | **50.0%** / **122 局**（Elo 0，CI 含 0）→ **定稿** | 同上；`tournament_analysis/*_report.txt` |

---

## 1. 一句話總結

Classical HCE 是 **以 Stockfish 11 為藍本、維持 ~100cp 人類可讀尺度的 tapered 評估**。  
階段 A 修正確性與專用殘局；階段 B 補上 **npm phase** 與 **SF11 kingDanger 乘積模型**。  
**不是**與 SF11 內部單位（128/781/…）的數值位元對等移植。

---

## 2. 整體對齊總表（現況）

| 組件 | 狀態 | 說明 |
| :--- | :---: | :--- |
| 材質值 + PSQT | ✅ Texel baseline | MG/EG 材質與 PST 已在本引擎尺度調參；不要求與 SF11 原表數值相同 |
| 材質不平衡多項式 | ✅ 對齊（縮放） | `material.py` QuadraticOurs/Theirs + `//16` |
| 局面階段 (phase) | ✅ 對齊（動態尺度） | npm taper；limits 由 active MG N/B/R/Q 推導，phase∈[0,128] |
| 機動性區域 | ✅ | K/Q、牽制、低位/受阻兵、敵兵攻擊 |
| 機動性表 | ✅ 縮放 | 非線性查表 |
| 棋子特徵 (N/B/R/Q) | ✅ 大多 | 見 §3；CorneredBishop 僅 960 可忽略 |
| 威脅 | ✅ | ThreatByMinor=`defended\|weak` + **B5 表按 SF 類型對齊**；SafePawn/PawnPush/Restricted 等 |
| 國王安全 | ✅ 結構對齊 | SF11 `count×weight` + 安全將軍原係數 + 一次 100cp 縮放 |
| 兵型結構 | ✅ 強 | stopper/lever/phalanx/connected 等 |
| 通路兵 | ✅ 強 | 路徑/王鄰近/候選半價；**已移除**非 SF 的材質 `PASSED_SCALE_*`；**ORD-1 直線懲罰後移已對齊 SF11** |
| 空間 | ✅ 啟用 | SF 公式 + 刻意 `// SPACE_SCALE_DIVISOR(4)` |
| 主動權 (initiative) | ✅ | 雙套 MG/EG 權重（SF 單一 complexity） |
| 殘局縮放因子 | ✅ 強 | `get_endgame_scale_factor` 多種堡壘（含 SF11 KPKP、激活 KPsK 與 50 步衰減） |
| 專用殘局**評估** | ✅ 十種 | **KXK / KPK / KRKP / KQKP / KBNK / KNNK / KRKB / KRKN / KQKR / KNNKP** |
| Tempo / Lazy | ✅ | 門檻已縮放 |

---

## 3. 已對齊 / 已完成項目清單

### 3.1 評估結構（與 SF11 同骨架）

| # | 項目 | 實作位置 |
| :-: | :--- | :--- |
| 1 | Imbalance 二次多項式 | `material.py` |
| 2 | 機動性區域 | `evaluation.py` → `evaluate_attacks_mobility_threats` |
| 3 | 威脅全套（含 SafePawn、PawnPush 安全落地、Restricted、Hanging、Rook/King、N/SliderOnQueen） | `evaluation.py` |
| 4 | ThreatByMinor = `(defended \| weak)` | 階段 A |
| 5 | 兵型 A/B/C 通路判定 + connected/isolated/backward/weak lever | `pawns.py` |
| 6 | 通路兵動態路徑 / 王鄰近 / 候選半價 | `evaluation.py` |
| 7 | 兵盾+兵風暴（含易位虛擬化）快取 | `pawns.py` |
| 8 | npm game phase | 階段 B：`constants.py` + `evaluation.py` |
| 9 | kingDanger 乘積模型 | 階段 B：見 §11 |
| 10 | 空間評估（有呼叫） | `evaluate_space` |
| 11 | Initiative 複雜度修正 | `_compute_initiative` |
| 12 | 殘局 scale + rule50 衰減 | `endgame.py` |
| 13 | 專用殘局十種短路 | `evaluate_special_endgame`（含 P2） |
| 14 | Tempo | `TEMPO_BONUS` |

### 3.2 棋子特徵

| 特徵 | 狀態 |
| :--- | :---: |
| MinorBehindPawn | ✅ |
| KingProtector | ✅（係數略輕） |
| BishopPawns + 中央阻擋 | ✅ |
| LongDiagonalBishop | ✅ |
| RookOnQueenFile | ✅ |
| RookOnFile（按車數） | ✅ 階段 A |
| TrappedRook（非半開放 + 易位縮放） | ✅ 階段 A |
| WeakQueen | ✅ |
| Outpost ranks 4–6 + ReachableOutpost（馬） | ✅ 階段 A |
| Outpost hole 加分 | ✅ 已移除（B5；SF 無獨立 hole） |
| Rook on 7th | ✅ 已移除（B5；SF 無獨立項） |
| King tropism（Manhattan） | ✅ 已移除（B3；原為死代碼） |
| CorneredBishop | ⏭ 僅 Chess960 |

---

## 4. 剩餘落差（更新後）

### 4.1 刻意保留（非 bug）

| 項目 | 說明 |
| :--- | :--- |
| 材質 / PST 尺度 | 維持 ~100cp，不導入 SF 781 馬 |
| 空間 `// 4` | 適配本引擎材質尺度 |
| Initiative 雙套權重 | MG/EG 分別縮放 0.78 / 0.56 |
| 通路兵 path 係數 | SF raw 35/20/9/+5 → 本引擎 21/12/5/+3（約 ×3/5） |
| Tempo / Lazy 門檻數值 | 已按尺度縮放，非逐位元相等 |

### 4.2 可選優化（中低優先）

| # | 項目 | 現況 | 建議 |
| :-: | :--- | :--- | :--- |
| 1 | PSQT 形狀 | 簡化表 | 需大規模調參才值得動 |
| 2 | KPK golden 持續維護 | `tests/test_kpk_golden.py` + `tools/verify_kpk_golden.py` | 改 bitbase 後必跑 |
| 3 | 評估係數抬升（曾稱 P3a/b） | 已對戰並**回滾** | 勿再開；見 §12 |

### 4.3 已關閉的舊「高嚴重度」項

| 原問題 | 狀態 |
| :--- | :---: |
| phase 計數式 | ✅ 階段 B → npm |
| kingDanger 非乘積 / 無兵 seed | ✅ 階段 B |
| ThreatByMinor 漏強保護子 | ✅ 階段 A |
| TrappedRook 無半開放門檻 | ✅ 階段 A |
| Outpost rank 過寬 | ✅ 階段 A |
| RookOnFile 每線一次 | ✅ 階段 A |
| 專用殘局未接入 | ✅ 階段 A（五種） |
| `evaluate_special_endgame` 死碼 | ✅ 已接主路徑 |
| `attacker_count` 未用於 danger | ✅ 已為 `count×weight` |
| ThreatByMinor 表 B/R/Q 錯位 | ✅ B5 |
| Outpost hole / Rook on 7th 非 SF | ✅ B5 移除 |

---

## 5. 實作路線圖狀態

### 階段 A — 正確性 + 五專用殘局（✅ 完成）

| 項目 | 檔案 | 狀態 |
| :--- | :--- | :---: |
| A1 ThreatByMinor | `evaluation.py` | ✅ |
| A2 TrappedRook 半開放門檻 | `evaluation.py` | ✅ |
| A3 Outpost ranks 4–6 | `evaluation.py` | ✅ |
| A4 RookOnFile per-rook | `pawns.py` | ✅ |
| A5 KXK / KPK / KRKP / KQKP / KBNK | `endgame.py`、`evaluation.py` | ✅ |

### 階段 B — 核心公式（✅ 完成）

| 項目 | 檔案 | 狀態 |
| :--- | :--- | :---: |
| B1 npm phase | `constants.py`、`evaluation.py` | ✅ |
| B2 kingDanger SF 結構 + **全式 100/128 尺度一致** | `constants.py`、`evaluation.py` | ✅ |
| B3 移除 eval tropism（原為死代碼） | `evaluation.py`、`constants.py` | ✅ |
| B4 移除通路兵材質 scale（對齊 SF11） | `evaluation.py`、`constants.py` | ✅ |
| B5 ThreatByMinor 表 + 移除非 SF 特徵 | `constants.py`、`evaluation.py`、`pawns.py` | ✅ |

### 階段 C / P2 — 殘局擴充

| 項目 | 說明 | 狀態 |
| :--- | :--- | :---: |
| C1 KNNK | 固定和棋（須先於 KXK） | ✅ |
| C1 KRKB / KRKN | PushToEdges / +PushAway | ✅ |
| C1 KQKR | EG 后−車 + edges + close | ✅ |
| C1 KNNKP | 2N−P + edges | ✅ |
| C2 KPK golden 對照 | 獨立 SF11 參考表全表對位（111282 wins）+ 理論 FEN；可選 SF 搜尋抽樣 | ✅ |
| C3 王兵殘局健全化 | 移植 SF11 KPKP 縮放、修正方形法則自阻擋、打通王兵殘局至 scale factor（激活 KPsK 與 50 步衰減） | ✅ |
| B5+P2 Elo 定稿 | 352 局 nodes=200k，~+30 Elo 顯著 | ✅ |

**尺度：** 幾何表同 SF11；材質用 `EG_MATERIAL_VALUES`（~100cp），非 SF 213/1380…

### 階段 D — 整潔 / 驗證

| 項目 | 狀態 |
| :--- | :---: |
| 本審核報告為 HCE 唯一主文件 | ✅ |
| 刪除過時評估文檔 | ✅ `EVALUATION_ANALYSIS.md`、`PAWN_EVALUATION_DIFFERENCES.md`、`RESEARCH_REPORT.md` |
| 單元測試 | ✅ `tests/test_phase_a_eval.py`、`tests/test_endgame_conformance.py`（含 P2） |
| SF 殘局 oracle | ✅ `ENDGAME_SF_VERIFICATION.md` |
| 階段 A 對戰 | ✅ `PHASE_A_TOURNAMENT_ANALYSIS.md` |
| 階段 B 對戰（200 局，~+30 Elo） | ✅ `PHASE_B_TOURNAMENT_ANALYSIS.md` |
| 階段 B4 對戰（200 局，~+9 Elo 打平） | ✅ `PHASE_B4_TOURNAMENT_ANALYSIS.md` |
| 再跑至 95% 顯著（可選） | 待定（B4 已視為棋力中性） |

---

## 6. 關鍵檔案

| 路徑 | 角色 |
| :--- | :--- |
| `chess_engine/classical/evaluation.py` | 主評估、王安全、威脅、機動性、通路兵、initiative、空間 |
| `chess_engine/classical/pawns.py` | 兵型、兵盾、RookOnFile/7th |
| `chess_engine/classical/material.py` | Imbalance |
| `chess_engine/classical/endgame.py` | 專用殘局 + scale + KPK bitbase |
| `chess_engine/classical/constants.py` | 權重、phase 上下限、kingDanger 係數 |
| `chess_engine/classical/bitboard_utils.py` | 王區域預計算 |
| `tools/sync_classical_old.py` | New→Old 同步 |
| `stockfish_11/src/evaluate.cpp` | 公式參考 |
| `stockfish_11/src/material.cpp` | phase + imbalance |
| `stockfish_11/src/endgame.cpp` / `bitbase.cpp` | 專用殘局 / KPK |

---

## 7. 驗證方式（已具備 / 建議）

### 已具備

```bash
python -m unittest tests.test_endgame_conformance tests.test_phase4_sf11_alignment tests.test_runtime_eval_weights -v
python tools/sync_classical_old.py --diff       # 確認 old 基準
python tournament_analysis/統計數據.py          # 對戰 PGN 分析
```

### 建議（階段 B 效果）

```bash
# Old = 階段 A（classical_old），New = 階段 A+B（classical）
# 依專案 tournament 入口跑 SPRT / 固定局數後再統計
python tools/tournament.py ...
python tournament_analysis/統計數據.py
```

**預期觀察點：** 中盤攻王、多子換后後的 phase 過渡、殺王攻勢是否更果斷；搜尋 depth/nodes 應與 Old 接近（評估改動非 NPS 改動）。

---

## 8. 決策指引（更新）

| 目標 | 建議 |
| :--- | :--- |
| 量測階段 B 淨增益 | 見 `PHASE_B_TOURNAMENT_ANALYSIS.md`（A vs A+B，~+30 Elo） |
| 量測 B4 通路兵 scale 移除 | ✅ **200 局** ≈ **+9 Elo / 51.25%**（CI 含 0，視為打平） |
| 再挖 Elo | 優先更多 EG；其次 KingProtector / SafePawn 微調 |
| 維持 100cp | 繼續禁止 raw SF 材質；新係數一律「SF 結構 + 一次縮放」 |
| 文件 | 以本報告為 HCE 對齊唯一真相來源 |

---

## 9. 不在範圍

- 搜尋（以 SF18 / `stockfish_repo` 為準）
- NNUE 與 classical 分數對齊
- SF11 完整 PSQT 數值複製

---

## 10. SF11 原始碼錨點

| 主題 | 位置 |
| :--- | :--- |
| KingAttackWeights / SafeCheck / Mobility / Threats | `evaluate.cpp` ~L80–150 |
| mobilityArea / kingRing / 雙兵 mask | `evaluate.cpp` ~L211–248 |
| pieces() 前哨、困車、弱后 | `evaluate.cpp` ~L252–367 |
| king() danger | `evaluate.cpp` ~L370–474 |
| threats() | `evaluate.cpp` ~L477–560 |
| initiative / scale_factor / value() | `evaluate.cpp` ~L699–834 |
| phase + imbalance | `material.cpp` |
| 專用殘局 / KPK bitbase | `endgame.cpp`、`bitbase.cpp` |

---

## 11. 階段 A 變更紀錄（2026-07-10）

### 正確性

1. **ThreatByMinor** → `(defended | weak)`  
2. **TrappedRook** → 僅非半開放線  
3. **Outpost** → 相對 rank 4–6  
4. **RookOnFile** → 按車 `popcount`

### 專用殘局（主路徑短路，白方視角分數）

| 殘局 | 概要 |
| :--- | :--- |
| KBNK | `mate_kbnk` + VALUE_KNOWN_WIN（含象馬協同、目標同色角吸引、異色角排斥、逃逸格限制、異色格控制與逼和防護） |
| KPK | 自建 bitbase（已修 rank 編碼 `6 - rank`） |
| KRKP | SF 相對座標幾何 |
| KQKP | A/C/F/H 7 橫排例外 |
| KXK | 弱方孤王且強方 npm ≥ 車 |

多兵純王兵 → `_evaluate_king_pawn_endgame`。

### 測試

- `tests/test_endgame_conformance.py`  
- `tests/test_phase_a_eval.py`（A1–A4 + 擴充 KPK 含黑方/鏡射）  
- `ENDGAME_SF_VERIFICATION.md`（SF 搜尋 oracle）

### 對戰（階段 A 整包 vs 更舊 Old）

- 約 **+61 Elo**，95% CI 不含 0；優勢集中在 **>80 步長局**（見 `PHASE_A_TOURNAMENT_ANALYSIS.md`）。

---

## 12. 階段 B 變更紀錄（2026-07-10）

### B1 — npm game phase

```text
npm = sum of MG non-pawn material (both sides)
MIDGAME_LIMIT = 2 * (2*N_mg + 2*B_mg + 2*R_mg + Q_mg)
ENDGAME_LIMIT = round(MIDGAME_LIMIT * 3915 / 15258)
npm' = clamp(npm, ENDGAME_LIMIT, MIDGAME_LIMIT)
phase = ((npm' - ENDGAME_LIMIT) * 128) / (MIDGAME_LIMIT - ENDGAME_LIMIT)
final = (mg * phase + eg * (128 - phase) * sf/64) / 128   # sf 在 scale≠NORMAL 時作用於 eg
```

- 檔案：`constants.py`（`PHASE_MIDGAME`、`MIDGAME_LIMIT`、`ENDGAME_LIMIT`）、`evaluation.py` 主路徑。
- 2026-07-29：limits 改由 active MG material 動態推導；目前 Texel 值（N/B/R/Q = 345/364/573/1170）對應 `MIDGAME_LIMIT=7468`、`ENDGAME_LIMIT=1916`。Texel 候選與 runtime match weights 亦用候選本身的 limits，保持 start position phase=128。

### B2 — kingDanger（SF11 結構 + **本引擎尺度一致**）

**尺度原則（2026-07-10 修訂）：**  
SF 係數在「pawn MG=128」空間與 SF mobility/shelter 共調。我們材質/機動性/兵盾在 **~100cp**。  
因此：

1. **所有純 SF danger 係數**先 `×100/128` 再累加（含 attack weights、safe check、weak/unsafe/blockers、no-queen、offset、knight-def、flank popcount 項）。  
2. **進 `kd` 的機動性**只用 `mg_mobility_pure`（僅 MobilityBonus 表，W−B），**不含** tropism / KingProtector / TrappedRook 等。  
3. **兵盾**用本引擎已縮放的 `mg_shield`，與上列同一空間：`−6*shield/8`。  
4. 輸出（`kd` 已在 our-scaled 空間，等價於 `kd_us ≈ (100/128)·kd_sf`）：  
   - `pen_mg = kd² · 128 / (4096 · 100)`  
   - `pen_eg = kd · 128 · 120 / (100 · 16 · 213)`  
   - `threshold ≈ 78`（`100×100/128`）

| 要素 | 實作 |
| :--- | :--- |
| 攻擊者 | `count × weight`；權重已縮放（約 63/40/34/7） |
| 兵 | 攻擊 ring 只 **+count** |
| kingRing | zone **去掉己方雙兵防守格** |
| 安全將軍 | SF 原值 ×100/128 |
| 線性項 | weak/unsafe/blockers/adj 等同縮放 |
| 機動性差 | **純** MobilityBonus（Them−Us） |
| 兵盾反饋 | 本引擎 shield 分 |
| 移除 | 材質二次縮放、牽制雙算、混用未縮放 SF 係數 + 100cp mobility |

- 檔案：`evaluation.py`、`constants.py`（見 `_sf_danger_to_ours` 與 `KING_DANGER_OUT_*`）。

### B3 — 移除 King tropism（2026-07-10）

- 發現 `white/black_piece_tropism` **只累加、從未 `+=` 進 mg/eg 總分**（死代碼）。
- 已刪除：機動性迴圈中的 Manhattan tropism 計算、回傳欄位、`KING_TROPISM_*` 常數。
- 同步：先 `sync_classical_old`（Old = A+B 含 tropism 死代碼）→ 再只改 `classical` 刪 tropism。
- **預期 Elo ≈ 0**（評估分數不變）；可略提升 NPS（少 8 次/子距離查表）。
- outpost hole 仍保留。

### B4 — 通路兵材質 scale 對齊 SF11（2026-07-10）

- SF11 `Evaluation::passed()` **沒有**依非兵子力落後把 passer bonus 打折。
- 本引擎原有 `PASSED_SCALE_FULL/HALF/MIN`（4/2/1，再 `//4`）在「非兵數落後 / 無輕子」時把通路兵與王距離 bonus 打到 50% 或 25%。
- **已移除**該縮放；候選通路兵 `//2`、路徑安全、王鄰近公式保留。
- **尺度差異保留**：path 係數仍用 21/12/5/+3（SF 35/20/9/+5 的 ~3/5，適配 100cp 材質），**不**改回 raw SF 係數。
- 同步：先 `sync_classical_old`（Old = B3）→ New 只改通路兵 scale。
- **對戰（200 局，nodes≈200k）**：New **51.25%**（56–93–51，~**+8.7 Elo**，CI **[−26.7, +44.2]** 含 0）— 見 `tournament_analysis/PHASE_B4_TOURNAMENT_ANALYSIS.md`。  
  - 中途 76 局曾見 44.7%（~−37）→ **小樣本噪音**；滿 200 局收斂至 ~51%。  
  - 影響面窄（僅「非兵落後 + 通路兵」）；棋力**中性**（略正、未顯著）；非 nodes 設定錯誤。

### B5 — ThreatByMinor 表 + 結構純化（2026-07-11）

**驗證（改前）：**

1. SF11 `ThreatByMinor[PAWN..QUEEN]` = `(6,32),(59,41),(79,56),(90,119),(79,161)`（`evaluate.cpp`）。
2. 本引擎索引 `0..4` = P/N/B/R/Q；用法 `THREAT_BY_MINOR[pt]` × popcount 正確。
3. 舊表 Bishop 誤用 Knight 值，Rook/Queen 整列下移（註解亦錯）。
4. 縮放沿用既有 `THREAT_BY_ROOK` 慣例 MG×0.78 / EG×0.56 → 修正後 `(5,18),(46,23),(62,31),(70,67),(62,90)`。
5. SF11 **無** `Outpost hole`（Outpost 已含 `~pawn_attacks_span`）與 **無** 獨立 Rook-on-7th。

**變更：**

| 項 | 檔案 |
| :--- | :--- |
| 修正 `THREAT_BY_MINOR` | `constants.py` |
| 移除 `OUTPOST_HOLE_BONUS` 累加 | `evaluation.py`、`constants.py` |
| 移除 `ROOK_ON_SEVENTH_BONUS` | `pawns.py` `evaluate_piece_coordination`、`constants.py` |
| tuner 參數註冊同步 | `tuner/parameters.py`、`tuner/tuner.py` |

**未改：** Outpost rank 表形狀（非 flat SF `Outpost*2`）；`THREAT_SAFE_PAWN` 既有縮放。

### P2 / C2 — 專用殘局擴充 + KPK golden（2026-07-11）

| 項 | 內容 |
| :--- | :--- |
| P2 Value 短路 | **KNNK**（和）、**KRKB**、**KRKN**、**KQKR**、**KNNKP**（+既有五種 → 共十種） |
| 尺度 | 幾何表同 SF11；材質用 `EG_MATERIAL_VALUES`（~100cp） |
| C2 KPK golden | 獨立 SF11 pure-Python 參考全表對位（111282 wins）；`tests/test_kpk_golden.py`、`tools/verify_kpk_golden.py` |
| 檔案 | `endgame.py`、`evaluation.py` 註解、測試與 audit |

### B5+P2 對戰定稿（**352 局**，2026-07-11）

- 設定：`tournament.py --nodes 200000`（成對換先）；New = B5+P2，Old = 改前（仍含 hole/rook-7th/舊 ThreatByMinor、無 P2）。  
- 結果：New **110–162–80**，得分率 **54.26%**，Elo **+29.7**，95% CI **[3.1, 56.6]**（**下界 > 0，顯著**）。  
- 長局 `very_long(>80)` score **0.564**（優勢集中收官/簡化）；搜尋深度/NPS 與 Old 無實質差（nodes +1.7% 可忽略）。  
- 報告：`tournament_analysis/game_stats_report.txt`、`search_stats_report.txt`。

### 同步與對戰

1. A 結束：`sync` → Old = A。  
2. B 在 `classical` → 200 局：**+29.6 Elo** vs A（見 `PHASE_B_TOURNAMENT_ANALYSIS.md`）。  
3. B3 tropism 死代碼清理（分數不變）。  
4. B4 前 `sync` → Old = A+B+B3；New 移除通路兵材質 scale（可對打）。  
5. **B5+P2 定稿後 `sync`** → Old = classical（2026-07-11）。  
6. P3 嘗試後**全部回滾**，`sync` 凍結 B5+P2+C2。

### P3a / P3b — 嘗試與回滾（2026-07-11）

| 項 | 結果 |
| :--- | :--- |
| P3b 無兵 MG scale + 王兵賽跑勝者 | 32 局 very_long **0.31**、~**−100 Elo** → **回滾** |
| P3a SafePawn (135,53) + KingProtector (5,4) | 110 局 **48.2%**、~**−13 Elo**（CI 含 0）→ **回滾** |
| 定稿係數 | SafePawn **(70,45)**；KingProtector **(4,3)**；drawish scale 舊門檻 |
| 教訓 | 結構 bug 修正（B5/P2）有 Elo；純抬 SF 比例係數需單獨長測，且可為負 |
| 測試 | `tests/test_p3_eval.py` 鎖定定稿常數 |

### 2026-10-03 BishopPawns 遮罩顏色反轉修復

* **問題**：在 `evaluation.py` 中，BishopPawns 計算同色兵懲罰時，原三元條件 `if bishop_color == 1`（1 為淺色格）選擇了 `0xAA55AA55AA55AA55`（深色格），導致深/淺色主教統計的兵格顏色完全顛倒（深色主教統計淺色兵，淺色主教統計深色兵）。
* **修復**：統一改為 `DARK_SQUARES if bishop_color == 0 else LIGHT_SQUARES`，使主教與同色兵在全 64 格上 100% 精確對齊，還原好壞主教戰略價值。同步重構並重新生成 `tuner/tunable_eval.py`。

### 2026-10-03 _compute_initiative 純王兵殘局死邏輯清除

* **問題**：在 `_evaluate_position_jit:L1633`，若盤面無非兵非王棋子，已先行調用專用王兵殘局並直接 return。因此能執行到最後 `_compute_initiative` 時非兵棋子必然存在，`pure_pawn_endgame` 恆為 False（`0`）。原程式碼在熱路徑中每次皆做 8 次陣列存取與 7 次位元 OR 來判斷不可達條件，純屬浪費 CPU 指令與快取帶寬。
* **修復**：移除 `_compute_initiative` 中的 `non_pawns` 檢驗與 `pure_pawn_endgame_val` 計算，消除無效開銷。同步重新生成 `tuner/tunable_eval.py`。

### 2026-10-16 殘局縮放因子 (Scale Factor) 評估洩漏與 KBPsK 阻截修復

* **問題 1（Lazy 評估洩漏導致 TT 污染）**：`_evaluate_position_jit` 在 `if lazy:` 及動態門檻提早退出時，直接以未縮放的 material/PSQT 分數計算 final_score 並返回，完全跳過了 `get_endgame_scale_factor`。當搜尋調用 `lazy=True` 取得靜態評估並存入 TT 後，QSearch（`stand_pat`）提取該被污染的 +648 cp 高分；若無合法吃子，QSearch 直接以 `TT_FLAG_EXACT` 返回該高分，使整棵搜尋樹深信殘局堡壘和棋為大優必勝。
* **問題 2（純王兵殘局 scale factor 死碼）**：`_evaluate_position_jit` 在 `all_pieces_except_pawns_and_kings == 0` 時，計算 `_evaluate_king_pawn_endgame` 後直接 return，跳過了 `get_endgame_scale_factor`，導致原本在 `endgame.py` 實作的 `KPsK`（如多重邊兵理論和棋）完全失效。
* **問題 3（KBPsK 錯色主教邊兵幾何阻截過晚）**：原 `KBPsK` 僅在弱方王到達升變格相鄰 1 格（Chebyshev 距離 $\le 1$）時才判定為和棋。在弱方王已抵達 $c7$（距離 2 步），且步數計算絕對先於或等於強方王到達保護格時，引擎仍給出 +277 cp 的勝勢評估。
* **修復**：
  1. 在 `evaluation.py` 的 `if lazy:`、動態 lazy 提早退出中補齊 `get_endgame_scale_factor` 呼叫。在純王兵殘局分支中，僅當 `sf == SCALE_FACTOR_DRAW`（如 `KPsK` 多重邊兵和棋）時將分數歸零，避免一般非和棋純王兵殘局被通用少兵公式（36 + 7 * pawn_count_strong）打折。
  2. 在 `endgame.py` 為白方與黑方 `KBPsK` 建立嚴謹幾何阻截判定公式：計算弱方王距升變格步數（`dist_weak`）與強方王阻擋/保護步數（`dist_strong`），考量到「兵推至第 6 線（`a6`/`h6`）會與錯色象形成雙色封鎖網」及強方王肩位（Shouldering）反例，嚴格要求弱方王未在側面/後方落後於兵（`weak_not_behind`），且必須在強方兵抵達第 6 線前進角（`dist_weak <= steps_to_a6`，考慮雙步推進，a2/a7 步數為 3），且強方王步數嚴格落後（`dist_weak < dist_strong - 1`），方才判定為 `SCALE_FACTOR_DRAW`。
  3. 實測實戰第 72 步由原 +648 cp 降為 0 cp（100% 識別和棋），第 63 步 scale factor 由 43 降為 0；同時保證 Troitzky / Averbakh 殺形封鎖局面與必勝純王兵局面的高分不被誤判。單元測試覆蓋於 `tests/test_endgame_conformance.py`。



### 2026-10-31 通路兵計算順序對齊 (ORD-1 ~ ORD-3) 與候選兵反超 BUG 修復

* **問題背景**：`evaluation.py:evaluate_passed_pawns`（白黑雙迴圈）存在三項嚴重的順序與語義偏差：
  1. **ORD-1（直線懲罰提前）**：在迴圈開頭即扣除 `PassedFile * edge_dist`，導致中局 `d3` 真通路兵實得 `-48 cp`，而候選兵折半後反而得到 `-24 cp`（倒貼 `+24 cp` 反超真通路兵）。
  2. **ORD-2（國王距離門檻錯位與未折半）**：門檻使用 `rank > 3` 漏計第 4 橫排（`d4` 兵），且在候選兵折半後才獨立累加，使受阻無根兵享受 100% 國王支持。
  3. **ORD-3（向下取整不對稱）**：Python `//` 對負數向下取整（`-3 // 2 == -2` 而 C++ 為 `-1`），導致負分折半產生黑白不對稱偏差。
* **修復（完全對齊 Stockfish 11 `evaluate.cpp:596-644` 標準流水線）**：
  1. **ORD-1**：白黑雙迴圈移除頂部提前扣除，改為在候選／受阻兵折半完成後、累加至全盤分數前，才扣除 `edge_dist` 與 `p_bonus -= file * edge_dist`。
  2. **ORD-2**：統一國王距離門檻為 `rank > 2`（`relative_rank > 2`），並將 `proximity_bonus` 提前累加至 `p_bonus_eg`，使其受後續候選兵／受阻兵折半約束。
  3. **ORD-3**：引入 `_trunc_div(n, d)` 取代 `p_bonus //= cand_div`，完全實現向零截斷語義 `bonus = bonus / 2`。
  4. **驗證結果**：
     * `d4` 真通路兵 `(-32, +21)` 嚴格高於候選兵 `(-40, +4)`，倒貼反超徹底消除。
     * 第 4 橫排（`d4`）己方王接近正確獲得 `+6 EG` 支持。
     * 專屬單元測試 [`tests/test_passed_pawn_order.py`](../../tests/test_passed_pawn_order.py) 7/7 項通過。
     * `tuner/tunable_eval.py` 同步生成，通過全量 51 項評估單元測試與 7 項 Tunable Parity 測試。

### 2026-12-14 方向 A 十項 HCE 拆檢、`kingRing` 兵攻統計順序修復與 128 槽位運行期擴充

* **十項 HCE 實戰拆解**（抽樣 328 個安靜局面比對 SF11 `eval`）：
  * `KingSafety`：`r_MG=0.978`, `sdR_MG=0.85`, **`RMSE_MG=47.8 cp`**（非 PST 第一大落差；`SAFE_CHECK_*` 約為 SF11 × 0.58、`KING_ATTACK_WEIGHTS[B]=19` 不及 SF11 `41` 之半）。
  * `Pieces`（獨立拆離純機動性與 `evaluate_piece_coordination_ptr`）：`r_MG=0.852 / r_EG=0.811`, **`RMSE=19.1 / 20.9 cp`**（第二大落差；`MINOR_BEHIND_PAWN [5,18]` EG 顯著高於 SF11 `[8,1]`、`TRAPPED_ROOK [13,1]` 僅約半價，且原 `eval_weights` 0/12 項接入）。
  * `Passed`（`r=0.950`, `sdR=0.81–0.86`, `RMSE=17.8 / 19.8 cp`）與 `Space`（`r_MG=0.904`, `sdR_MG=0.34`, 除數 `15×6=90`）。
* **結構性 Bug 修復（對齊 `stockfish_11/src/evaluate.cpp:241-247`）**：
  * 原 `evaluation.py:_eval_mob_att_core_ptr`（及 `tuner/tunable_eval.py`）先用 `~white_double_pawn` / `~black_double_pawn` 裁切 `king_zone` 後再計算敵兵攻入數，漏計敵兵攻擊己方雙兵防護王環格的攻擊者數。
  * 已改為在未裁切之 `w_raw_kz` / `b_raw_kz` 上計算兵攻擊數，再執行 `king_zone = raw_kz & ~double_pawn`，並於 `tuner/tunable_eval.py` 鏡像修復與通過 Parity 測試。
* **運行期 `eval_weights` 128 槽位補滿（Wave 6-0）**：將剩餘 `99..127` 槽位（12 組 Pieces/Coordination MG+EG、`KING_PAWN_DIST_PENALTY_EG` 與 4 個 `INITIATIVE_*` 權重）全部接入並升級 [`tune_eval_match/`](../../tune_eval_match/README.md) 為 **Fishtest Async HCE SPSA**。

### 2026-10-31 黑白鏡像對稱化 (BUG-3) 與 SF11 細節對齊 (BUG-5 ~ BUG-8)

* **問題背景**：
  1. **BUG-3（向負無窮向下取整偏差）**：Python `//` 在材質不平衡（`// 16`）、Tapered 混合（`// 128`）、Scale Factor 縮放（`// 64`）與 Lazy 門檻（`// 2`）中非向零截斷，導致正負對稱時出現 1~2 cp 系統性偏差，破壞黑白翻轉鏡像不變性。
  2. **BUG-5（ThreatByKing 乘上 popcount）**：SF11 `evaluate.cpp:514-515` 為布林單次判定，而舊代碼誤乘 `popcount(king_threats)`。
  3. **BUG-6（MinorBehindPawn 僅限己兵）**：SF11 `evaluate.cpp:302` 檢查所有兵（包含敵兵），漏計騎士／主教躲在敵兵正後方的天然掩體（Nimzowitsch 封鎖格）。
  4. **BUG-7（WeakQueen 未排除同線狙擊子）**：SF11 `position.cpp:458` `slider_blockers` 排除同線狙擊子（`occupied ^ snipers`），否則敵方雙車／雙象疊線會被誤算為單一阻擋子而誤扣 `WEAK_QUEEN`。
  5. **BUG-8（kingAttacksCount 條件外累加）**：SF11 `evaluate.cpp:280-285` 僅在進犯敵王警戒區（`att & king_zone`）時累加 `kingAttacksCount`，舊代碼置於條件外多做無謂計算並誤計雙兵保護剔除格。
* **修復與驗證**：
  1. **BUG-3**：在 `material.py` 與 `evaluation.py` 全面引入 `_trunc_div`。500 盤真實對局開局 FEN（`hist_diag_openings_500.epd`）黑白翻轉對稱評估達到 **100% Bit-Exact 零誤差（500/500 通過）**。
  2. **BUG-5**：改為 `if (KING_ATTACKS[king_sq] & enemy_weak) != np.uint64(0): mg_threats += THREAT_BY_KING[0]` 布林單次累加。
  3. **BUG-6**：以 `all_pawns = wp_bb | bp_bb` 檢查白黑輕子後方兵掩體。
  4. **BUG-7**：預先排除同線 `snipers = (ROOK_RAYS & rooks) | (BISHOP_RAYS & bishops)` 遮罩。
  5. **BUG-8**：白黑雙方共 8 個棋子迴圈將 `king_attacks_count` 嚴格移入 `if att & king_zone:` 內。
  6. **驗證結果**：新增專屬單元測試 [`tests/test_phase4_sf11_alignment.py`](../../tests/test_phase4_sf11_alignment.py) 5/5 項通過；`tuner/tunable_eval.py` 同步生成並通過 Parity 測試。

---

## 13. 版本對照速查

| 版本標籤 | 內容 |
| :--- | :--- |
| `classical` vs `classical_old`（現行 Phase 11 同步基線） | 經 `--sync` 完整對齊：兩目錄搜尋、HCE 程式碼、殘局修復、`probe_tt_best_move` 與去 `DE_BRUIJN_*` 之常數表**邏輯完全一致**，維持 Clean R2（`d59ebcd`）有效評估權重；詳見 [EVAL_AUDIT_AND_FIX_PLAN_20261031.md](EVAL_AUDIT_AND_FIX_PLAN_20261031.md) §十一 |
| **Phase 11（`PAWN_ATTACKS` 反轉／殘局／Pawn Hash）vs Clean R2 (`400k`, 3,868 局)** | **1969.0 - 1899.0**（**686W 2566D 616L**，50.9%，淨勝 +70 局），**`+6.3 ± 6.4 Elo`**；`SPRT[-5, 0] = +4.324` 與 `SPRT[-3, +3] = +3.712` 均達 **`H1 Accepted`**（`SPRT[0, +5] = +1.864`、`SPRT[0, +10] = +1.268`）→ 已 `--sync` 接納為新基準（並疊加 `/boost` 雙邊國王格哨兵與純 Python TT 查找補強） |
| **Phase 9 `SF19` 混合標籤首輪 vs R2 (`1edb352`/`23b640e`, `copy.ipynb`, 548 局)** | 267.5 - 280.5（83W 369D 96L，48.8%，淨勝 -13），**`-8.2 ± 16.6 Elo`**（`LLR = -2.05`）→ 回退至清潔 R2 基線並修復 `K_sf` 校準、`train_idx` 保留、柵格約束與 `broad-EG` 閘門；見 [EVAL_AUDIT_AND_FIX_PLAN_20261031.md](EVAL_AUDIT_AND_FIX_PLAN_20261031.md) Phase 9 |
| **Phase 8 R3 vs R2 (`USE_PGN_VAL`, `copy.ipynb`, 3,630 局)** | **1851.0 - 1779.0**（**686W 2330D 614L**，51.0%，淨勝 +72），**`+6.89 ± 6.76 Elo`**（95% CI 下界 > 0；`LLR = +1.75`，1,497 對曾達 `+2.56`）；見 [EVAL_AUDIT_AND_FIX_PLAN_20261031.md](EVAL_AUDIT_AND_FIX_PLAN_20261031.md) Phase 8 |
| **Phase 8 R3 剔除 Block 7b vs R2 (`copy 8.ipynb`, 750 局)** | 363.5 - 386.5（119W 489D 142L，48.5%，淨勝 -23），**`-10.66 ± 14.66 Elo`**（**H0 Accepted** `LLR = -2.99`）→ 跨測試差 `+17.55 Elo (z = 2.13)` 證實 Block 7b 應保留 |
| **Phase 7 R2 vs R1 (`USE_PGN_VAL`, 2,094 局)** | 1077.5 - 1016.5（389W 1377D 328L，51.46%，淨勝 +61），**+10.12 Elo**（CI **[+1.96, +18.30] 顯著**）→ 已於 `d59ebcd` 同步為 R2 基線 |
| **Phase 7 R2 (`USE_PGN_VAL`) vs Holdout-Only (3,674 局)** | 1881.5 - 1792.5（717W 2329D 628L，51.21%，淨勝 +89），**+8.42 Elo**（CI **[+1.75, +15.09] 顯著**） |
| **Phase 6 第二輪微調 (1,000 局)** | 515.0 - 485.0（227W 576D 197L，51.50%，淨勝 +30），**+10.43 ± 14.02 Elo** → 已於當時同步基準 |
| **Phase 5 乾淨 EPD 調參 A/B (542 / 1,000 局)** | 整體對舊引擎 **+35.38 Elo**（SPRT H1 Accepted `LLR=2.99`）；純參數消融 **+18.08 ± 15.10 Elo** |
| **Phase 1+BUG-1 對戰（`copy 8.ipynb`, 1,000 局）** | 513.5 - 486.5（217W 593D 190L，51.35%），**+9.38 ± 13.74 Elo**（+27 淨勝） |
| **Phase 2 累積對戰（`copy.ipynb`, 686 局）** | 369.0 - 317.0（165W 408D 113L，53.79%），**+26.39 ± 16.53 Elo**（+52 淨勝），**SPRT H1 Accepted（顯著）** |
| B4 對戰（**200 局**） | ~**+9 Elo**（CI 含 0） |
| **B5+P2 對戰（**352 局**）** | ~**+30 Elo**（**顯著**）← HCE 結構定稿 |
| **搜尋 PR-A（64 局）** | **50% / Elo 0** |
| **搜尋 PR-B+C（122 局）** | **50% / Elo 0** ← 搜尋護欄全套定稿 |
| 評估 P3 整包 / 純 P3a | 負向或中性偏負 → 已回滾 |
| 建議下一動 | Phase 11 修復與 `/boost` 加固已完成對戰驗收並 `--sync` 至 `classical_old/`；後續可在此同步基準上於 Colab 執行 `texel_tuner_runner.ipynb`（`USE_SF_LABELS = True`）新一輪靜態調參並直接與已同步之 `classical_old` 進行 400k 對戰驗收 |

---

## 14. 相關文件索引（現行）

| 文件 | 用途 |
| :--- | :--- |
| **本文** `HCE_SF11_GAP_AUDIT.md` | HCE ↔ SF11 對齊主文件 |
| [EVAL_AUDIT_AND_FIX_PLAN_20261031.md](EVAL_AUDIT_AND_FIX_PLAN_20261031.md) | 2026-10-31 `evaluation.py` 全檔審計暨 Phase 1–7 修復、乾淨 EPD 雙輪 `USE_PGN_VAL` 調參與實戰驗收主報告 |
| `ENDGAME_SF_VERIFICATION.md` | 專用殘局 vs SF 搜尋 oracle；KPK golden 入口 |
| `tests/test_kpk_golden.py` / `tools/verify_kpk_golden.py` | KPK bitbase 全表 + 理論 FEN |
| `tournament_analysis/game_stats_report.txt` | 當期對戰局級統計（`tournament_results_USE_PGN_VAL_NEWvsOLD.pgn` 2,094 局） |
| `tournament_analysis/search_stats_report.txt` | 當期 depth/nodes/NPS（對應同批 2,094 局對戰） |
| [SEARCH_EVAL_INTERFACE.md](SEARCH_EVAL_INTERFACE.md) | 搜尋 KNOWN_WIN 護欄 PR-A/B/C 定稿 |
| `tournament_analysis/PHASE_A_TOURNAMENT_ANALYSIS.md` | 階段 A 對戰（歷史，+61 Elo） |
| `tournament_analysis/PHASE_B_TOURNAMENT_ANALYSIS.md` | 階段 B 對戰（200 局，+30 Elo） |
| `tournament_analysis/PHASE_B4_TOURNAMENT_ANALYSIS.md` | 階段 B4 通路兵 scale 移除（200 局，~+9 Elo，打平） |
| `tests/test_phase_a_eval.py` | A1–A4、KPK、Phase B smoke |
| `tests/test_endgame_conformance.py` | 五專用殘局 |

**已刪除（過時）：** `EVALUATION_ANALYSIS.md`、`PAWN_EVALUATION_DIFFERENCES.md`、`RESEARCH_REPORT.md`。

### 2026-12-22 實戰驗證與基準同步更新（Plan B `ec1212f`）

* **已合併並同步至 `classical_old/`**：
  * **純王兵 SF11 對齊（`5271c5f`）**：移除方格捷徑，新增 `INITIATIVE_NO_NPM_WEIGHT_EG = 29`。
  * **A4 通路兵王距（`382035e`）**：`KING_PROXIMITY_MAX_DIST = 5`、`KING_PROX_MIN_BONUS = -500`、`KING_PROX_MAX_BONUS = 500`。
  * **A5 閃將阻擋（`382035e`）**：`_king_blockers_inline` 改採 SF11 `slider_blockers`（`all_occ ^ snipers`，納入敵方閃將阻擋子，供 `kingDanger` 與 `mobilityArea` 使用，外部 `pinned` 維持 `blockers & own_occ`）。
  * 以上連同零搜尋樹改變 NPS 微優化（`9285f04`）組成 **Plan B (`ec1212f`)**，於 Colab `500ms × 2T`（TT 64MB）對戰 `cf2579b` **3,524 局 / 1,762 pairs** 取得 `594W-2398D-532L (50.88%, +6.11 ± 6.15 Elo)`、`SPRT[-5,0] LLR=+4.37`（H1✅）、`SPRT[-3,+3] LLR=+3.72`（H1✅）、`SPRT[0,+5] LLR=+1.83`。
* **未合併項目**：`9ae6251` Fix-2（`lmr_d >= 0` clamp，滿子力中局淨輸）與 `A1–A3`（含移除重複 `rule50 > 12` 衰減之 `A2`）均未合併入 `main`；詳見 [`CLASSICAL_OPTIMIZATION_EXP_LOG.md`](CLASSICAL_OPTIMIZATION_EXP_LOG.md)。

---

*本報告為 HCE 與 SF11 對齊之主要技術文件。實作與數值細節以 `stockfish_11` 原始碼與本倉庫 `classical/` 現況為準。*
