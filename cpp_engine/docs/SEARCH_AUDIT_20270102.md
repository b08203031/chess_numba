# C++ 搜尋引擎深度審計報告（HCE ↔ SF11 & NNUE ↔ SF19）

> [!CAUTION]
> **原創性、潔淨室設計與開源合規原則（實作前必讀）**
> 1. **以原創為主，嚴禁抄襲**：本引擎目標為能夠**正當參加線上引擎評分機制（CCRL / CEGT / SPCC / TCEC 等）的原創引擎**。報告中提及 Stockfish 11 / Stockfish 19 僅作**業界演算法概念與診斷對照基準**，**嚴禁照抄 Stockfish 原始碼、公式細節或 SPSA 魔術常數**！
> 2. **僅約束未來新改動（Forward-Only Clean-Room）**：保留倉庫中既有已通過 SPRT 的程式碼不動，但自本報告起所有新實作與改進（特別是 Wave 1–3）必須從第一性原理出發、採用原創實作與整潔初始值，並以自家 `tune_search/` SPSA 與對戰 SPRT 獨立調校。
> 3. **開源授權對齊**：依開源授權規範，若歷史實作曾參考或衍生自 Stockfish（GPLv3），專案對外發布授權應與 Stockfish 對齊採用 **GPLv3** 並保留上游版權聲明（同時合規授權並不等同於評分列表的原創資格，實作層仍須堅持原創潔淨室原則）。

**審計對象**：`b08203031/chess_numba`（`main` @ `65f45ca`，唯讀審查）  
**核心審查範圍**：[search.cpp](../src/search.cpp)、[search_context.h](../src/search_context.h)、[search_tune.h](../src/search_tune.h)、[heuristics.h](../src/heuristics.h)、[heuristics.cpp](../src/heuristics.cpp)（另唯讀核對 [tt.h](../src/tt.h)、[tt.cpp](../src/tt.cpp)、[tables_generated.h](../src/tables_generated.h)、[search_param_registry.py](../../tune_search/search_param_registry.py)；排除時間管理 `time_manager.h`）  
**對照基準**：官方 Stockfish 11（tag `sf_11`）與官方 Stockfish 19（tag `sf_19`）真實原始碼  
**審查流程**：兩階段 6-Worker `/swarm`——第一階段 5 名 Worker 純白箱盲審與動態剖析（不讀歷史實驗日誌以防先入為主），第二階段 `verifier-historian` 逐行核實、剔除誤報，並交叉核對 `SEARCH_EXP_LOG.md`、`CLASSICAL_OPTIMIZATION_EXP_LOG.md`、`SEARCH_ANTI_HOLLOWING_PLAN_20261213.md`、`external_loss_forensics_20261220.md` 等完整歷史 SPRT 紀錄。

---

## 執行摘要與四大關鍵發現

### 驗證統計總覽

| 審查類別 | 第一階段原始主張 | 去重後正式條目 | `CONFIRMED`（確認） | 降權 / 歷史定案受限 | 明確誤報（已剔除） |
|---|---:|---:|---:|---:|---:|
| **正確性 / 併發 / 邏輯 Bug** | 25 | **23**（+1 範圍外附註） | **22**（含交叉發現 `V-BUG-11`） | **1**（`V-BUG-09`） | **0** *(SF19 既有設計移至下方)* |
| **HCE ↔ SF11 演算法提案** | 20 | **13** | **5**（`V-HCE-01..05`） | **6**（`[KNOWN / INTENTIONAL]`） | **2**（`HCE-05`、`HCE-06#4`） |
| **NNUE ↔ SF19 演算法提案** | 20 | **14** | **11**（`V-NNUE-01..11`） | **3**（尺度校正 / `E82` / `S-8`） | **2**（`NNUE-19#5`、盲目 `÷2.08`） |
| **共用核心 / 排序 / TT / NPS** | 19 | **13** | **11**（`V-CORE-01..11`） | **2**（HCE `GOOD_QUIET` / `TT FH cap`） | **0** |
| **總計** | **73 + 5 動態發現** | **~58 項** | **49 項確認** | **12 項降權/受限** | **4 項誤報已剔除** |

> [!IMPORTANT]
> **四大最具價值的核心發現：**
> 1. **實測推翻盲目減半 NNUE 閾值的假設，並揭露全新高嚴重度「跨尺度單位錯配 Bug」（`V-BUG-11`）**：動態實測證實 `net.nnue`（`SCALE = 400`）輸出約為 HCE 的 **2.0×–2.7×**（已近似 SF19 內部 `PawnValue = 208` 尺度），因此 `RAZOR=506`、`FP_BASE=165`、`DELTA=365`、`SINGULAR=58+65`、`PROBCUT=170`、`NMP_BASE=230` 本身已在 SF19 尺度上（切勿減半）。但同時暴露了致命錯配：**NNUE ProbCut、Capture FP、QS Delta 把 2.1× 的 NNUE 靜態評估與 1.0× 的 `MG_MATERIAL_VALUES` / `SEE_PIECE_VALUES` 直接相加減**，導致 NNUE 模式低估吃子價值約 2 倍！
> 2. **實機重現 4 執行緒 HCE 在 `bk01` 漏看強制 3 步將殺（`1...Qd1+!!`）至 depth 15**：單執行緒固定於 d6（4.6k nodes）找到，4 執行緒卻在 Release d12/d15、ASan d10 及熱池 UCI（1/16 徹底漏殺、6/16 節點暴漲 12×–51×）反覆失守，已定位至「共用 `pawn_history` 懲罰 + 根節點重度堆疊 LMR + d1 Razoring + TT 撕裂 / fail-low TT 汙染」的多因子根因鏈。
> 3. **Commit `65e7011`（2026-12-26 Phase 9 非 0-diff 加速）與初始 C++ 移植引入四個隱性回歸**：
>    - `V-BUG-04`：C++ 遺漏了 Python Wave 3-3 已 SPRT 通過的雙邊非兵校正（`np_corr_w` + `np_corr_b`），對敵方非兵結構完全失明；
>    - `V-BUG-08`：`sort_limit = max(-14000, -300*depth)` 在 `depth = 1..3` 反而大於 `GOOD_QUIET_THRESHOLD (-1200)`，將正常靜著錯丟到 `MP_BAD_QUIETS`（排在虧損吃子後面）；
>    - `V-BUG-10`：6-way SOA `TTCluster` 引入全引擎唯一的 TSan 資料競爭（`tt_detail::match_keys` 非原子 `_mm_load_si128`）與無 XOR 保護的 `data`/`key16` 撕裂窗；
>    - `V-CORE-01`：`pawn_history` 被縮至 512 桶且把 `cont_corr` 搬入共用 `SharedSearchState`（加重 SMP 競爭並喪失執行緒多樣性）。
> 4. **歷史 SPRT 交叉比對避開重大回退陷阱**：阻止了多項看似合理但在 HCE 上已被證實大幅倒退的改動（如 QS 校正歷史 `E82` 曾暴跌 **`-204.75 Elo`**、HCE 回退 SF11 RFP/NMP `Wave 5-1` **`-30.5 Elo`**、LMR `Wave 5-2` **`-31.7 Elo`**、QS 靜著將軍 `Wave 5-4` **`-21 Elo`**、移除將軍延伸 `E50` 反而 **`+22.62 Elo`**），並精準篩出在 **`NNUE=true`** 新條件下值得重測的 `[REVISIT]` 項目。

**動態驗證健檢總結（4-core Intel Xeon 8581C, AVX-512-VNNI, `g++ 13.3.0`）：**
- **編譯警告**：`-Wall -Wextra -Wshadow` **0 警告**；`-Wconversion -Wsign-conversion` 無實質溢位或截斷缺陷。
- **ASan + UBSan + LSan**（無 `-DNDEBUG`，開啟所有 `assert`）：涵蓋 `suite 4`、HCE/NNUE 單與 4 執行緒 `bench`、35+ UCI 極端邊界（含 1,080 步歷史截斷、`Threads=8`、`MultiPV=10`、中途切換 `UseNNUE`、Saavedra 升變、水平牽制過路兵等），**0 錯誤、0 洩漏、0 UB、0 斷言失敗**。
- **TSan**：11,153 筆原始警告 **100% 來自單一鎖免費 TT 位點**（`tt_detail::match_keys`）；僅抑制該位點後重跑全套 HCE/NNUE 4 執行緒與 UCI 多執行緒壓力測試為 **0 警告**，證實 `SharedSearchState`、`heuristics.cpp`、`SearchPool`、`search.cpp` 與 `uci.cpp` 無其他非預期資料競爭。

---

## 第一章：已驗證 Bug 清單（Critical → High → Medium → Low）

> 歷史標籤定義：**`[NEW]`** = 全新發現；**`[REVISIT - CONDITIONS CHANGED]`** = 過去曾記錄或混合測試，現有條件已變且值得獨立驗證。

### 1.1 完整 Bug 總表（23 項確認 + 1 項範圍外附註）

| ID | 嚴重度 | 影響模式 | 精確位置 | 根本原因與觸發路徑 | 修復方案 | 歷史標籤 |
|---|---|---|---|---|---|---|
| **V-BUG-01** | **Critical** | HCE（評估+TT 毒化）、All（QS `prev_sq`、歷史汙染） | [search.cpp:1623-1641](../src/search.cpp#L1623-L1641), [L449-466](../src/search.cpp#L449-L466), [L635-636](../src/search.cpp#L635-L636), [L1461](../src/search.cpp#L1461) | `try_probcut` 在呼叫 `quiescence_search(..., ply+1, q_ply=0)` **之前未呼叫 `set_stack_move`**。若 `search_stack[ply].move == 0`（由 `try_nmp:1461` 或 `clear_stack_moves()` 殘留），吃子/升變 `pc_m` 後進入 QS 會誤觸 `can_reuse_null_raw_eval() == true`，把吃子前的 `raw_static_stack[ply]` 直接翻轉當成新盤面靜態評估並**寫入全域 TT 毒化後續節點**！同時破壞 QS 回吃豁免（`prev_sq` 過期），且未更新/還原 `move_is_capture`、`captured_piece`、`move_count`，導致子節點 `search_node` 把 ProbCut 吃子寫入靜著歷史表。 | 在 `make_move` 後、呼叫 QS（L1629）**之前**立即保存並設定 `ss.move`、`ss.piece`、`ss.move_is_capture`、`ss.captured_piece`、`ss.move_count`、`cont_hist_ptrs[ply]`、`cont_corr_ptrs[ply]`，並在 `unmake_move` 後統一還原。 | `[NEW]` |
| **V-BUG-02** | **Critical** | All（HCE、NNUE、SMP） | [search.cpp:2400-2414](../src/search.cpp#L2400-L2414), [L2459](../src/search.cpp#L2459); [tt.cpp:67](../src/tt.cpp#L67) | `search_node` 在 `evaluation > alpha` **之外**就設定 `best_move = move`，導致**每個 fail-low（`TT_FLAG_ALPHA`）都把非零 `best_move` 傳入 `tt->store`**。這直接破壞 [tt.cpp:67](../src/tt.cpp#L67) 的舊著法保留邏輯、覆寫先前的 PV/beta TT 著法，並連帶破壞 RFP（`tt_move == 0 \|\| tt_capture`）、IIR（`tt_move == 0`）、LMR `TUNE_LMR_NO_TTMOVE`、讓隨機 fail-low 著法插隊排在好吃子前，且於 PV fail-low 誤呼叫 `copy_pv_row`（L2406）。對照 SF19 `search.cpp:1518-1521`（嚴格在 `value > alpha` 內更新）。 | L2459 傳入 `(final_flag == TT_FLAG_ALPHA ? Move(0) : best_move)`（或對 `ply > 0` 將 `best_move = move` 與 `copy_pv_row` 移入 `if (evaluation > alpha)` 內）。*(註：需單獨跑獨立 SPRT 驗證！)* | `[REVISIT - CONDITIONS CHANGED]` *(曾列於 `AUDIT_20261122:38`；`E105` 僅修 Python `moves[0]` fallback `+9.04 Elo`，`E73/E80` 混測 IIR，C++ 未曾乾淨獨立驗證)* |
| **V-BUG-03** | **Critical** | All（HCE、NNUE、SMP、MultiPV） | [search.cpp:2792-2812](../src/search.cpp#L2792-L2812), [L3225-3241](../src/search.cpp#L3225-L3241), [L3422-3432](../src/search.cpp#L3422-L3432), [L3679-3701](../src/search.cpp#L3679-L3701) | `forgotten_mate` 使用 `std::abs(last_best_score) >= MATE_IN_MAX_PLY && std::abs(cand_score) < std::abs(last_best_score)`。當深度 $d$ 看到**被將殺**（如 `-29994`），深度 $d+1$ 找到救命防守（`0` / `+500`）、更長抵抗（`-29990`）甚至反殺（`+29992`）時，`forgotten_mate` 會誤判並**永久回滾到原本的自殺著法**！同時也會在完整搜完深層並反駁幽靈正將殺時強制回滾。 | 僅對正將殺守護：`last_best_score >= gen::MATE_IN_MAX_PLY && (!cand_valid \|\| cand_score < last_best_score \|\| cand_il \|\| cand_iu)`，且僅在迭代遭中斷或不精確（`stopped_in_iter \|\| cand_il \|\| cand_iu`）時回滾。 | `[NEW]` |
| **V-BUG-04** | **Critical** | All（HCE & NNUE） | [search_context.h:152-162](../src/search_context.h#L152-L162); [search.cpp:161-162](../src/search.cpp#L161-L162), [L187-188](../src/search.cpp#L187-L188), [L1206-1208](../src/search.cpp#L1206-L1208) | `np_corr_w` / `np_corr_b` 僅配置 `16384` 項（缺少行棋方維度）且只讀寫 `pos.np_key[pos.side]`，**100% 丟棄敵方非兵子力雜湊 `pos.np_key[pos.side ^ 1]`**（儘管 `Position` 在 [position.h:53](../src/position.h#L53) 完整維護了雙方 `np_key`）。屬於 C++ 移植時遺漏 Python Wave 3-3 修復的直接回歸！ | 將 `np_corr_w` / `np_corr_b` 擴展為 `CORRECTION_COLOR_SIZE`（`32768 = [2][16384]`，共僅 +64 KiB），同時預取、加總（`wnp_corr + bnp_corr`）並更新雙方（對齊 SF19 `search.cpp:91-100`）。 | `[NEW]` *(C++ 移植回歸；Python 已於 Wave 3-3 SPRT 通過)* |
| **V-BUG-05** | **High** | All（HCE、NNUE、SMP） | [search.cpp:2416-2418](../src/search.cpp#L2416-L2418), [L2437-2438](../src/search.cpp#L2437-L2438) | Fail-high 平滑公式筆誤：檢查 `std::abs(alpha) < MATE_IN_MAX_PLY` 而非 `std::abs(beta) < MATE_IN_MAX_PLY`（L2417 已把 `alpha` 改為 `max_eval`，使 `beta` 完全沒防範）。在將殺防守視窗（如 `beta = -29990`、`max_eval = +100`）會算出 `(100 - 29990)/2 = -14945`（落入 `is_loss`）甚至把 KXK/KBNK 殘局分數合成假將殺分數寫進 TT。對照 [search.cpp:659](../src/search.cpp#L659)、[L841](../src/search.cpp#L841) 皆正確檢查 `beta`。 | 將 L2437 的 `std::abs(alpha)` 改為 `std::abs(beta)`。 | `[NEW]` |
| **V-BUG-06** | **High** | All（HCE、NNUE、SMP） | [search.cpp:596-600](../src/search.cpp#L596-L600), [L1757-1761](../src/search.cpp#L1757-L1761); [position.cpp:522](../src/position.cpp#L522) | 在 `hm >= 100` 時 `if (!chk) return 0;` 直接略過被將軍時的 50 步和棋檢查。一旦被將軍方的合法應將是吃子或挺兵擋將，`position.cpp:522` 會把 `halfmove` 歸零，直接抹除本應成立的 FIDE 50 步和棋（對照 SF19 `position.cpp:1498`：`rule50 > 99 && (!checkers() \|\| MoveList<LEGAL>(*this).size())`）。 | `!has_sufficient_material(pos)` 直接回傳 `0`；於 `hm >= 100 && chk` 檢查是否有任一合法應將（`has_any_legal_evasion(pos)`），有則回傳 `0`，無則回傳 `-MATE_SCORE + ply`。 | `[NEW]` |
| **V-BUG-07** | **High** | All（HCE、NNUE、SMP） | [search.cpp:138-155](../src/search.cpp#L138-L155), [L26](../src/search.cpp#L26); [tables_generated.h:313-314](../src/tables_generated.h#L313-L314) | (a) `score_to_tt`/`value_from_tt` 用嚴格 `>`/`<` 與 `is_decisive`/`tt.cpp:90` 的 `>=` 不一致；且僅預留 `1×MAX_PLY` 區間（`MATE_IN_MAX_PLY = 29872`），若將殺分數 `29980` 在 `ply = 110` 讀出變 `29870 < 29872`，再次存入 TT 時會被當作普通 centipawn 而失去 ply 校正！(b) 50 步將殺降級成 `±VALUE_KNOWN_WIN (10000)` 未驗證 TT bound 方向（如 `TT_FLAG_BETA` 的負將殺在 `hm=95` 被抬升成 `-10000`，對 `beta = -15000` 產生假截斷）。 | (a) 改用 `2 * MAX_PLY` 保留帶（`MATE_SCORE - 2 * MAX_PLY`）並統一 `>=`/`<=`；(b) 僅在 `TT_FLAG_BETA` 降級 `+mate → VALUE_KNOWN_WIN`、`TT_FLAG_ALPHA` 降級 `-mate → -VALUE_KNOWN_WIN`，其餘超 50 步將殺略過 TT 截斷。 | `[NEW]` *(Wave 3-9 / S-12c 新增降級時漏查 bound 方向)* |
| **V-BUG-08** | **High** | All（HCE、NNUE、SMP） | [heuristics.cpp:285-286](../src/heuristics.cpp#L285-L286), [L338-354](../src/heuristics.cpp#L338-L354); [tables_generated.h:830](../src/tables_generated.h#L830) | Commit `65e7011` 寫入 `sort_limit = (depth <= 0) ? GOOD_QUIET_THRESHOLD : std::max(-14000, -300 * depth)`。在 **`depth = 1..3`** 時 `sort_limit`（`-300, -600, -900`）反而**高於** `GOOD_QUIET_THRESHOLD (-1200)`，導致評分落在 `[-1200, -300*depth)` 的正常好靜著未通過 `score >= sort_limit`（L338），被靜默打入 `MP_BAD_QUIETS` 排在虧損吃子（`MP_BAD_CAPTURES`）之後！ | 強制不變式 `sort_limit = std::min(gen::GOOD_QUIET_THRESHOLD, int32_t(-300) * depth)`（或 HCE 維持 `sort_limit = gen::GOOD_QUIET_THRESHOLD`）。*(見第六章：HCE 不可隨意放寬 `-1200` 本身)* | `[NEW]` *(`65e7011` 引入之回歸)* |
| **V-BUG-09** | **High** *(自 Critical 降級)* | SMP（限時/限節點、`multi_pv==1`） | [search.cpp:2891-2903](../src/search.cpp#L2891-L2903), [L3766](../src/search.cpp#L3766); [search.h:52-55](../src/search.h#L52-L55) | `is_exact_decisive()` 同時涵蓋贏殺與輸殺。L2898 允許單一看到被將殺（`-29990`）的 helper 覆寫所有領先（`+500`）的執行緒；L2895 用 `std::abs()` 比較，在雙方皆輸殺時會挑**死得更快**（`-29996` 勝過 `-29980`）。*(註：源自 SF19 `thread.cpp:388-404` 原版邏輯，且固定深度搜尋在 L3766 會跳過此函式，故降為 High。)* | 拆分 `is_exact_win = is_exact_decisive() && is_win()`，優先序改為：精確贏殺 > 非輸殺 > 拖延更久的輸殺（以帶號 `th.score > bt.score` 比較）。 | `[NEW]` *(移植自 `E148` SF19 原文)* |
| **V-BUG-10** | **High** | SMP（HCE & NNUE） | [tt.h:35-42](../src/tt.h#L35-L42), [L78-82](../src/tt.h#L78-L82), [L127-154](../src/tt.h#L127-L154); [tt.cpp:128-129](../src/tt.cpp#L128-L129) | `65e7011` 引入之 6-way SOA `TTCluster`：(1) `tt_detail::match_keys` 以非原子 `_mm_load_si128` 讀取 `c.key16` 對撞原子 `store_u16<true>`，屬正式 C++17 UB 且為**全引擎唯一 TSan 競爭源**（11k+ 警告）；(2) 淘汰時分開寫入 `data[dst]` 與 `key16[dst]` 且無 XOR 驗證，並行讀取命中舊 `key16` 時可能讀到新盤面的 `data`（直接取用其 `score/depth/flag` 截斷）；(3) 6-way 16-bit tag 使滿桶偽命中率達 `1/10,922`（SF19 3-way 的 2 倍）。 | **立即可做（TSan 清零）**：`SMP=true` 時改用兩次 relaxed 64-bit 原子讀取 + `_mm_set_epi64x`。**結構優化（Wave 3）**：基準測試 3-way 32B 叢集或 5-way 64B + 32-bit tag / XOR 完整性驗證。 | `[NEW]` *(`65e7011` 引入)* |
| **V-BUG-11** | **High** | **NNUE (`NNUE=true`)** | [search.cpp:750](../src/search.cpp#L750), [L761-766](../src/search.cpp#L761-L766), [L1258-1259](../src/search.cpp#L1258-L1259), [L1524-1540](../src/search.cpp#L1524-L1540); [nnue.h:24](../src/nnue.h#L24) | **跨尺度單位錯配（Phase 2 實測交叉發現）**：`net.nnue`（`SCALE=400`）輸出約 **2.0×–2.7× HCE 尺度**（~SF19 `Pawn=208`），但 `MG_MATERIAL_VALUES` 與 `SEE_PIECE_VALUES`（`{100, 376, 403, 596, 1194}`）仍為 **1.0× HCE 尺度**。導致 NNUE 模式下：(a) ProbCut `see_thr = probcut_beta - static_score` 拿 2.1× 差值去比 1.0× SEE（扼殺合法吃兵/吃輕子 ProbCut）；(b) Capture FP（L1259）與 QS Delta（L761, L766）把 1.0× 子力加在 2.1× NNUE 分數上，**低估被吃子價值約 2 倍而過度剪枝吃子**！ | 在 `if constexpr (NNUE)` 路徑保留 `net.nnue` 輸出不動（維持 `nnue-parity` `max_diff=0`），以自家 `MG_MATERIAL_VALUES` / `SEE_PIECE_VALUES` × 2（原創衍生，不抄 SF19 常數）對齊 ProbCut、Capture FP、QS Delta，並單獨跑 NNUE SPRT 驗證。 | `[NEW]` *(交叉比對 Phase 1 實測數據首次揭露)* |
| **V-BUG-12** | **Medium** | All（HCE & NNUE） | [search.cpp:1776-1796](../src/search.cpp#L1776-L1796), [L1839-1845](../src/search.cpp#L1839-L1845), [L1937](../src/search.cpp#L1937) | Singular 排除搜尋（`excluded_move != 0`）仍呼叫 `ctx.tt->probe`，導致 `tt_hit = true`、`tt_move = excluded_move`、`tt_capture` 與 `dissonance` 被汙染，LMR 反而對替代著法額外加罰 `+TUNE_LMR_TTCAP` 且跳過 `TUNE_LMR_NO_TTMOVE`；若 TT 無靜態評估還重算 eval（對照 SF19 `search.cpp:810, 831` 直接跳過 probe 並重用 `ss->staticEval`）。 | 以 `if (!is_exclusion)` 包住 `ctx.tt->probe`，並於 `is_exclusion` 直接重用 `ss.static_eval` 與 `raw_static`。 | `[NEW]` |
| **V-BUG-13** | **Medium** | NNUE (a,b)、All (c) | [search.cpp:606](../src/search.cpp#L606), [L666](../src/search.cpp#L666), [L848](../src/search.cpp#L848), [L1436-1452](../src/search.cpp#L1436-L1452), [L1970](../src/search.cpp#L1970) | (a) L1970 的 `!NNUE &&` 丟棄 NNUE ProbCut 的 `raw_static` TT 快取；(b) 僅 NNUE 使用的 `tt_deep_verify`（L1436, L1451）呼叫 `make_move<true>` 白算 HCE PSQT，且 L1448 拒絕深層 TT 截斷時未檢查子節點 bound 方向 `cf` 與深度 `cd`；(c) `quiescence_search` 寫入 TT 僅傳 `tt_is_pv` 而非 `is_pv \|\| tt_is_pv`，抹掉 PV 葉節點的 `TT_PV_BIT`。 | (a) 移除 L1970 的 `!NNUE &&`；(b) `tt_deep_verify` 改用 `<false>` 並補齊 `cf`/深度矛盾檢查（或在修完 `V-BUG-02`/`V-BUG-10` 後 A/B 測試移除）；(c) QS TT 寫入與 `qs_in_check` 傳 `is_pv \|\| tt_is_pv`。 | `[NEW]` |
| **V-BUG-14** | **Medium** | All（HCE & NNUE） | [search.cpp:1868-1872](../src/search.cpp#L1868-L1872) | TT 靜態評估精煉要求 `TT_FLAG_EXACT` 必須 `tt_depth >= depth`，竟比 `ALPHA`/`BETA` 的 `tt_depth >= max(1, depth - 2)` 更嚴格，白白丟棄上一輪迭代的精確 TT 分數。 | 對 `TT_FLAG_EXACT` 放寬為 `tt_depth >= max(1, depth - 2)`（或接受任何 `tt_depth >= 0`）。 | `[NEW]` |
| **V-BUG-15** | **Medium** | All（HCE & NNUE） | [search.cpp:908](../src/search.cpp#L908) | `MP_GOOD_CAPTURES` 快速路徑將 `c_to >= 8 && c_to < 56` 漏在 `v_see >= a_see` 之外，使底線吃子（如 `Rxa1` 被兵 `b2xa1=Q` 反吃升后）被誤判為好吃子。 | 將 `c_to >= 8 && c_to < 56` 移到 `(v_see >= a_see \|\| v_see - a_see >= see_thr)` 外層。 | `[NEW]` |
| **V-BUG-16** | **Medium** | All（HCE & NNUE） | [search.cpp:614](../src/search.cpp#L614), [L1952-1962](../src/search.cpp#L1952-L1962) | `PROBCUT_TT_SHORTCUT`（L1952）與 QS TT 截斷（L614）皆缺少 `hm < gen::TT_CUTOFF_HALFMOVE_MAX (96)` 守衛，使 `hm=94` 同桶 TT 條目可在 `hm=96..99` 截斷而錯失 50 步和棋。 | 在 L614 與 L1952 補上 `&& hm < gen::TT_CUTOFF_HALFMOVE_MAX`。 | `[NEW]` |
| **V-BUG-17** | **Medium** | All（HCE & NNUE） | [search.cpp:1697-1701](../src/search.cpp#L1697-L1701), [L2297](../src/search.cpp#L2297); [search_context.h:100](../src/search_context.h#L100) | 雙重奇異延伸（`search_depth = depth + 1`）沒有路徑累計上限，理論上可無限延伸至 `MAX_PLY - 1`。 | 重用 `SearchStackEntry::pad`（維持 `sizeof == 32`）作為 `uint8_t double_extensions`，沿路徑遞增並於 L1698 限縮 `<= 8`。 | `[NEW]` |
| **V-BUG-18** | **Medium** | SMP / 非同步 UCI | [search.cpp:3185](../src/search.cpp#L3185), [L3531](../src/search.cpp#L3531); [uci.cpp:408-414](../src/uci.cpp#L408-L414) | `run_main_search` / `run_main_search_multipv` 在背景執行緒內無條件執行 `stop_flag->store(false)`，若 UCI 在背景執行緒啟動前極短時間內收到 `stop`（`go infinite` + `stop`），`stop` 訊號可能被覆寫遺失。 | 在啟動 `search_thread` **前**由主執行緒同步重設 `stop_flag`（或改用原子狀態機 `IDLE/RUNNING/STOPPING`）。 | `[NEW]` |
| **V-BUG-19** | **Medium** | All（`multi_pv==1`） | [search.cpp:3664-3677](../src/search.cpp#L3664-L3677), [L3781-3797](../src/search.cpp#L3781-L3797) | `run_main_search` 缺少 `run_main_search_multipv` 的入口 `n_legal == 0` 守衛（L3196-3201），在無合法步時仍啟動 helper 跑滿 `max_depth`，且 L3668 未驗合法性即採用 TT `probe_best_move`（若遇 16-bit TT 碰撞會在將死/逼和局回傳非法步，且 L3791 因 `n==0` 跳過驗證）；另 L3781 先印 `final_pv` 後才在 L3795 修正非法步。 | 複製 `run_main_search_multipv:3196-3201` 至入口；L3668 驗證 `tbm` 合法性；將合法性檢查與 `final_pv` 同步移至 `print_uci_info`（L3781）之前。 | `[NEW]` |
| **V-BUG-20** | **Medium** | NNUE (`NNUE=true`) | [search.cpp:482-483](../src/search.cpp#L482-L483), [L589](../src/search.cpp#L589), [L1730](../src/search.cpp#L1730) | `qs_in_check`（`q_ply >= 64`）與 `MAX_PLY` 葉節點在**被將軍狀態**下直接呼叫 `evaluate_nnue_score`（超出 NNUE 訓練分佈；被將軍達上限時應回傳 `0` / 和棋分）。 | 被將軍達 `q_ply >= 64` / `MAX_PLY` 時回傳 `0`（或 `value_draw`）而非靜態評估。 | `[NEW]` |
| **V-BUG-21** | **Low** | All（HCE & NNUE） | [search.cpp:683-688](../src/search.cpp#L683-L688), [L840-848](../src/search.cpp#L840-L848) | `quiescence_search` 逼和（`best_eval = 0`）在 `beta < 0` 時會落入 L841 的 fail-high 平滑公式（回傳如 `-212` 而非 `0`），且 L685 硬寫 `TT_FLAG_ALPHA`（即使 `0 >= beta`）。 | 若 `is_qs_stalemate` 為真，兩條路徑皆直接寫入 `(0, TT_FLAG_EXACT, Move(0))` 並 `return 0;`。 | `[NEW]` |
| **V-BUG-22** | **Low** | 自訂 `SearchTune` | [search.cpp:73-75](../src/search.cpp#L73-L75), [L1469](../src/search.cpp#L1469), [L1474](../src/search.cpp#L1474); [search_context.h:324-359](../src/search_context.h#L324-L359) | 外部 UCI `SearchTune` 若傳入 `TUNE_NMP_R_DIV <= 0`、`TUNE_NMP_EVAL_DIV == 0` 或負 `TUNE_LMR_DIV_STEP`，會觸發 SIGFPE 除零或 `nmp_r <= 0` 無限遞迴。 | 於 `fast_lmr_dyn_div`、`try_nmp`、`rebuild_fast_divs` 將所有除數與 `nmp_r` 夾在 `>= 1`。 | `[NEW]` |
| **V-BUG-23** | **Low** | 獨立 `SearchContext` API | [search_context.h:263-274](../src/search_context.h#L263-L274), [L311-318](../src/search_context.h#L311-L318) | 繞過 `SearchPool` 直接呼叫 `ctx.set_nnue(net, true)` 時，`ctx.tune` 會停留在 HCE 預設表而非切換至 `DEFAULT_SEARCH_TUNE_NNUE`。 | 在 `!custom_tune` 時由 `set_nnue` 自動同步對應預設表。 | `[NEW]` |
| *(附註)* | *範圍外* | UCI `nodes`+`time` 併用 | [search.cpp:110-131](../src/search.cpp#L110-L131) | `check_stop` 將 `use_time_limit` 寫在 `node_limit > 0` 的 `else if` 內，同時指定 `nodes` 與時間限制時會忽略硬時間上限。*(依本次排除時間管理原則僅附註)* | `else if` 改為獨立 `if`。 | `[NEW]` |

---

### 1.2 專題剖析：`bk01` 4 執行緒 HCE 漏看強制 3 步將殺之實測與根因鏈

在 `bk01`（`1k1r4/pp1b1R2/3q2pp/4p3/2B5/4Q3/PPP2B2/2K5 b - - 0 1`，黑方強制 3 步將殺 `1...Qd1+!! 2. Kxd1 Bg4++ 3. Kc1/Ke1 Rd1#`）中：
- **1T HCE** 每次都在 **depth 6（4,617 nodes）** 穩定找到 `d6d1`（d15 總計僅 5,929 nodes）。
- **4T HCE** 卻反覆失守：ASan `bench 10 4`（`b7b6 -570`）、Release `bench 12 4`（`d6d4 -509`, 92k nodes）、Release `bench 15 4`（`d6d4 -578`, **305,988 nodes = 1T 的 51 倍**）；連續 16 次獨立熱池 UCI d15 實測出現 **1/16 完全漏殺**（200,674 nodes 輸出 `bestmove d6d4`）及 **6/16 節點暴漲 12×–51×**！

**已驗證多因子根因鏈：**
1. *(已排除)* `V-BUG-09`（`select_best_thread_index`）**不是**主因，因固定深度搜尋於 [search.cpp:3766](../src/search.cpp#L3766) 略過投票選執行緒。
2. **核心搜尋樹 + 共用歷史負回饋機制**：
   - `1...Qd1+` 是棄后將軍（`SEE = -1194 < TUNE_CHECK_SEE_THR (-84)`），在 `score_quiets` 中拿不到 `CHECK_BONUS`；
   - 根節點 `improving` 恆為 `false`（[search.cpp:1876](../src/search.cpp#L1876)），未見靜著起始分數 `2 * (-1238) = -2476 < -1200`，把 `1...Qd1+` 排進 `MP_BAD_QUIETS` 的第 ~25–35 順位；
   - 在 4T Lazy SMP 下，3 個 helper 與主執行緒共享 `SharedSearchState::pawn_history` 與 `continuation_history`（`65e7011`）。當 helper 在淺層 `d=2..5` 搜 `1...Qd1+` 時，`ply=2`（`2...Bg4++` 少一后 `-1300`）在 `d=1` 觸發 **Razoring**（`-1300 < -550 - 506`，落入無靜著將軍的 QS）而 fail-low——導致 3 個 helper **集體把 `1...Qd1+` 在共用 `pawn_history` 壓到極負、推高 `cutoff_cnt`，並在 `ply=1`（`2. Kxd1`）寫入 `TT_FLAG_BETA = +1300`**；
   - 根節點重度堆疊的 LMR（`REDUCTIONS×113% + 1027 + 40% !improving + 432` + 極負共用 `pawn_history`，將軍僅減 1 層且無將軍延伸）將 `1...Qd1+` 縮減達 **8–11 層**，即使根部到達 d10–d15 仍反覆被壓回 `d<=1` Razoring 或撞上 helper 的 `ply=1` `TT_FLAG_BETA` 截斷！
3. **併發放大器**：`V-BUG-10`（6-way SOA TT 撕裂）與 `V-BUG-02`（fail-low 寫入垃圾 `best_move` 汙染 TT）進一步加劇 `1...Qd1+ 2. Kxd1` 路徑的 TT 不穩定。
4. **回歸閘門建議**：修完 `V-BUG-02`、`V-BUG-08`、`V-BUG-10` 並補上 `V-HCE-04` / `V-CORE-01` 後，以 `bk01` 4T d12–15 連跑 32 次 **32/32 零漏殺、無節點暴漲**作為必過驗收閘門。

---

## 第二章：HCE (`NNUE=false`) 專屬改善方案（對標官方 Stockfish 11）

> [!WARNING]
> **歷史護欄（極關鍵，避免重踩已知負收益雷區）：**  
> 本引擎的 HCE 在 0-ply 靜態評估已領先 SF11 `+33.2 ± 10.2 Elo`，且目前的 SF19 式搜尋骨架與積極剪枝參數歷經大量 HCE SPRT 驗證（`Wave 3-4`、`Wave 4-9/10/14`、`E88–E147`）；相反地，直接退回 SF11 較保守設定的實驗**全數大幅掉分**：
> - `E50`：移除將軍延伸反而 **`+22.62 Elo`**；
> - `Wave 5-1`：退回 SF11 `NMP R=4+d/4` + `RFP<=8` 暴跌 **`-30.5 Elo`**（對 SF11）/ **`-14.6 Elo`**（自戰）；
> - `Wave 5-2`：退回 SF11 LMR `scale=105` 暴跌 **`-31.7 Elo`**；
> - `Wave 5-4`：恢復 SF11 QS 靜著將軍 + `evasionPrunable` 暴跌 **`-21.0 Elo`**；
> - `Wave 4-13`：收緊 Quiet SEE 到 `-23` 掉 **`-3.9 Elo`**；`E44`：IIR 改 `d>=6 & !allNode` 掉 **`-20.46 Elo`**。
>
> 因此本章**嚴格排除已證實對 HCE 有害的 SF11 放寬項**，僅保留全新發現（`[NEW]`）與條件已變之高勝率項目。實作以下項目時須堅持**原創潔淨室原則**，不照抄 Stockfish 原始碼與魔術常數。

| 編號 | 改善項目與精確對照（引擎 vs SF11） | 歷史標籤與脈絡 | 預估 HCE Elo / 風險 | SPSA / `tables_generated.h` 影響 |
|---|---|---|---|---|
| **V-HCE-01** | **Wave 0 修補後執行解耦 5-Wave HCE v12 SPSA 重調**：目前 `DEFAULT_SEARCH_TUNE_HCE[50]` 與 NNUE 有 48/50 槽位完全相同（僅 `RFP_MULT` 147 vs 150、`NMP_BASE` 226 vs 230 不同）。在 Wave 0 修完 `V-BUG-01..08` 後，執行 [search_param_registry.py](../../tune_search/search_param_registry.py#L311-L369) 已整理好的 5 組解耦波次（共 27 軸：`fishtest_slim_lmr` → `fishtest_slim_pruning` → `hce_v12_eval_margins` → `history_runtime` → `see_runtime`），徹底避開 `E155` 14 軸強耦合懸崖。 | `[REVISIT - CONDITIONS CHANGED]` *(`E155` `-10.27 Elo` 後已完成解耦；Wave 0 修補會改變最佳邊界)* | **+10 ~ +25 Elo** / 低 | 更新 `DEFAULT_SEARCH_TUNE_HCE[50]`，維持 `TUNE_SIZE = 50` |
| **V-HCE-02** | **HCE TT 截斷與 Fail-High/Fail-Low 精修**（[search.cpp:1801-1814](../src/search.cpp#L1801-L1814) vs SF11 `search.cpp:705-728`）：(1) L1814 的 `update_tt_fail_high_history` 補納入 `TT_FLAG_EXACT && tt_sc >= beta`；(2) 測試 `tt_sc < beta` 靜著 `tt_move` malus；(3) 在修完 `V-BUG-02` 後針對 `!NNUE` A/B 測試放寬 `tt_depth >= depth + (tt_sc > beta)` 與 `TT_CONSISTENCY_MIN_DEPTH = 4`（`cut_node == tt_ge_beta`）。 | `[NEW]` *(未曾獨立測試過；`V-BUG-02` 修復後 TT 品質將顯著提升)* | **+4 ~ +10 Elo** / 低 | 若 A/B 通過，將 `TT_CONSISTENCY_MIN_DEPTH` 限縮在 `if constexpr (NNUE)` |
| **V-HCE-03** | **HCE Hindsight 深度調整防範 Tempo（+42 cp）與吃子棄子**（[search.cpp:1886-1895](../src/search.cpp#L1886-L1895)、[hce_params_redesign.h:303](../src/hce_params_redesign.h#L303) `EW_TEMPO_BONUS = 21`）：HCE 雙方各有 `+21 cp` 先手加分，使中性著法 `static_score + parent_eval ≈ +42 cp`，讓 `++depth` 門檻在 HCE 系統性偏嚴；同時 `--depth`（`sum > 200`）未守衛 `!prev.move_is_capture`，容易雙重縮減戰術吃子棄子。於 `!NNUE` 對 `++depth` 補償 `2 * tempo`，並對 `--depth` 加上 `!ctx.search_stack[ply - 1].move_is_capture`。 | `[NEW]` | **+3 ~ +8 Elo** / 低 | 不影響 `TUNE_*` |
| **V-HCE-04** | **Lazy SMP 執行緒多樣性（淺層佔據表 + 執行緒數 LMR 調整）**（[search.cpp:2569, 2716](../src/search.cpp#L2569) vs SF11 `search.cpp:106-147, 960, 1133`）：目前多執行緒僅靠 `asp_base = 14 + (tid & 7)` 區隔且共享所有歷史表，導致 4T HCE 固定深度節點膨脹達 **2.46×–2.72×**（僅 1.12×–1.36× 時間加速）。保留 `E148`（`+20.55 Elo`）的無跳層與投票架構，新增原創輕量淺層佔據偵測（`ply < 8` 他緒搜尋中則略加 LMR）與隨執行緒數微調 LMR。 | `[NEW]` *(`E148` 移除跳層 `+20.55 Elo`，尚未加入淺層執行緒分流)* | **4–8T +10 ~ +25 Elo**（1T 中性） / 低 | `SharedSearchState` 新增 16 KiB 輕量表；0 `TUNE_*` 變動 |
| **V-HCE-05** | **精準古典戰術與殘局收尾（逐項獨立 SPRT）**：(a) 殘局轉換最後吃子延伸（`non_pawn_material <= 2 * Rook`）與 7 排通路兵延伸（呼應 `external_loss_forensics`：**26.3% HCE 敗局來自少子殘局**）；(b) Capture FP（L1259）與 QS Delta（L750）改用 `EG_MATERIAL_VALUES`（車 +145 cp、后 +204 cp）；(c) `ref_eval == -INFINITY` 時 `improving` 預設為 `true`（[search.cpp:1876-1880](../src/search.cpp#L1876-L1880)）；(d) Aspiration `depth >= 4` + fail-low 時設 `beta = (alpha + beta) / 2` 取代 `beta = alpha`（避免窄窗來回彈跳）；(e) `value_draw(nodes)` `±1` 雜訊破除對稱；(f) 針對 HCE 獨立測試 `MIN_SINGULAR_DEPTH = 6..7`（`S-8` 只測暖節點未跑 SPRT）。 | `[NEW]` *(a–e)* / `[REVISIT - CONDITIONS CHANGED]` *(f)* | **合計 +8 ~ +18 Elo** / 低–中 | 微調 `tables_generated.h` 常數（`MIN_SINGULAR_DEPTH`、`ASPIRATION_MIN_DEPTH`） |

---

## 第三章：NNUE (`NNUE=true`) 專屬改善方案（對標官方 Stockfish 19）

> [!IMPORTANT]
> **NNUE 評估尺度校正與重測契機：**  
> 第四章 8-FEN 實測證實 `net.nnue`（`SCALE=400`）輸出為 HCE 的 **2.0×–2.7×**（與 SF19 `PawnValue=208` 內部尺度相近），且單次推理僅 **35.1 ns**（比暖 HCE 快 **16.8×**）。因此：
> 1. 所有純評估門檻應維持現有 2× 尺度（切勿盲目減半），而與 `MG_MATERIAL_VALUES` / `SEE_PIECE_VALUES` 混用處則須先修復 **`V-BUG-11`**。
> 2. 過去在「高雜訊、慢速、1.0× 尺度」的 HCE 上被否決的現代搜尋概念（如評估差值更新歷史、負 LMR、高 `cutNode`、Singular 升級、移除 killer stage），在 **平滑、快 16×、2.1× 尺度** 的 `NNUE=true` 上值得以**原創實作與自家 SPSA 調優**重新驗證（不可照抄 SF19 魔術常數）。

| 編號 | 改善項目與精確對照（引擎 vs SF19 概念） | 歷史標籤與脈絡 | 預估 NNUE Elo / 風險 | SPSA / `tables_generated.h` 影響 |
|---|---|---|---|---|
| **V-NNUE-01** | **NNUE 專屬 SPSA 獨立重調**：`DEFAULT_SEARCH_TUNE_NNUE[50]` 至今從未獨立做過完整 SPSA（48/50 與 HCE 相同）。在 Wave 0 與 `V-BUG-11` 落地後，以 `--nnue` 依序跑 5 組解耦波次（`fishtest_slim_lmr`、`fishtest_slim_pruning`、`fishtest_nnue_margins`、`see_runtime`、`history_runtime`），並先放寬 `search_param_registry.py` 邊界（`RFP_BASE_MULT min 70→30`、`LMR_CUTNODE_BONUS max 3000→4500`、`HISTORY_MALUS_CAP max 2000→2600`）。 | `[NEW]` *(獨立表建於 `266b961`，尚未完整調參)* | **+15 ~ +35 Elo** / 低 | 填寫 `DEFAULT_SEARCH_TUNE_NNUE[50]`；重用 4 個死槽位 `[19, 23, 37, 38]` |
| **V-NNUE-02** | **NNUE Reverse Futility Pruning (RFP) 現代化**（[search.cpp:1905-1913](../src/search.cpp#L1905-L1913) vs SF19 `search.cpp:996-1008`）：即使在 2.1× 尺度下，`TUNE_RFP_MULT = 150` 仍比 SF19 的 `min(45 + 4*d, 85)` 寬 **1.8×–3.3×**！於 `if constexpr (NNUE)` 導入原創深度斜坡 `mult`、`improving` 與 `opponentWorsening` 修正、校正歷史絕對值不確定性修正（採整潔初值＋自家 SPSA 調優），並重測 `TUNE_RFP_BLEND_BETA`。 | `[REVISIT - CONDITIONS CHANGED]` *(HCE `Wave 4-11` 選 `412`、`S-12b` 拒 `oppWorsening`；未在平滑 NNUE 上測過)* | **+12 ~ +25 Elo** / 中 | 重調 NNUE 槽位 `[0, 29, 44, 45]`；可重用死槽位 `38` |
| **V-NNUE-03** | **靜態評估差值（`evalDiff`）靜著歷史更新（限 NNUE）**（[search.cpp:1885](../src/search.cpp#L1885) vs SF19 `search.cpp:979-986`）：在每個非將軍內部節點，利用 `-(prev.static_eval + static_score)` 的有界差值（原創整潔夾幅＋自家調參）更新前一步靜著的 `main_history` 與 `pawn_history`，嚴格置於 `if constexpr (NNUE)` 內。 | `[REVISIT - CONDITIONS CHANGED]` *(`Wave 3-3a / S-4` 在高雜訊 HCE 節點膨脹 `+14–22%` 而擱置；NNUE 極適合)* | **+10 ~ +18 Elo** / 低 | 無（可選 2 個常數於 `tables_generated.h`） |
| **V-NNUE-04** | **NNUE LMR 現代化套組（拆 2–3 次獨立 SPRT）**（[search.cpp:1345-1430, 2321-2365](../src/search.cpp#L1345-L1430) vs SF19 `search.cpp:1313-1405, 1535`）：**(a)** 於 `NNUE` 移除 L2336 `std::max(0, ...)` 解鎖負 LMR 延伸（`-1..-2`，啟用本已死亡的 `LMR_D_MAX_EXTRA=2`）+ PV 深度加成；**(b)** LMR 重搜超 `alpha` 後的 `contHist` 加成；**(c)** `alpha - eval` 靜著縮減與 `delta / rootDelta`；**(d)** `depth >= 2 && searched_legal > 1` + 高縮減保護（啟用死槽位 `19`）；**(e)** `alpha-raise` 深度縮減；**(f)** 透過自家 SPSA 調高 NNUE `cutNode`、導入校正歷史絕對值修正，並將 HCE 遺留的 LMR 補償項（`BAD_CAP_BONUS`、`GOOD_CAP_RELIEF`、`KILLER_RELIEF`、`ADVANCED_PAWN_RELIEF`）於 NNUE 歸零。 | `[REVISIT - CONDITIONS CHANGED]` *(HCE 時期 `S-8`、`E45/E55`、`E26/E34`、`E49`、`E83` 曾逐項在 HCE 擱置或拒絕；NNUE 需重新獨立驗證)* | **+20 ~ +40 Elo** / 中 | 啟用死槽位 `19`；重調 NNUE `[6, 7, 15, 18, 24, 47, 48]`；歸零 `[10, 11, 13]` |
| **V-NNUE-05** | **NNUE/TT 靜態評估快取生命週期 + 啟用既有 L0 預取**（[search.cpp:664, 1842](../src/search.cpp#L664); [nnue.h:200-228](../src/nnue.h#L200-L228) vs SF19 `search.cpp:853, 1750`）：(1) 於 `tt.h`/`tt.cpp` 加入 `DEPTH_UNSEARCHED`（`depth8 = depth + 2`），於 TT miss 快取 `raw_static` 並修正 QS stand-pat 寫入 `VALUE_NONE, DEPTH_UNSEARCHED`（取代 `depth=0 BETA`）；(2) 在 TT probe 發現無快取評估後立即呼叫已寫好但未接線的 `ctx.nnue_state->prefetch_1ply_l0w(pos, ply)`！ | `[REVISIT - CONDITIONS CHANGED]` *(`TT_FLAG_EVAL_ONLY` 曾於 HCE `Wave 3-10` 移除)* / `[NEW]` *(`prefetch_1ply_l0w` 為現成死碼)* | **+4 ~ +10 Elo**（NPS + 更乾淨 QS TT） / 低 | `tt.h`/`tt.cpp` 微調 `depth8` 偏移；0 `TUNE_*` 變動 |
| **V-NNUE-06** | **NNUE 奇異延伸（Singular Extensions）全面升級**（[search.cpp:1659-1706, 2249-2260, 2421](../src/search.cpp#L1659-L1706) vs SF19 `search.cpp:1246-1303, 1417, 1529`）：新增 `tt_move_history`、將 `MIN_SINGULAR_DEPTH` 降至 `6 + tt_pv`、允許被將軍時做 singular、singular 觸發 `depth++`、動態雙重/三重延伸邊界、Multi-Cut 更新校正歷史、`cutoffCnt += (ext < 2 \|\| PV)`、`is_shuffling`，並針對 NNUE 重測 `-2`/`-3` 負延伸與 PV `tt_move` `d>=1` 延伸（所有係數採自家調參）。 | `[REVISIT - CONDITIONS CHANGED]` *(HCE `E39/40/52/151`、`S-8`、`Wave C-5` 曾否決；NNUE 值得重測)* | **+10 ~ +22 Elo** / 中 | 重調 NNUE `[21, 22]`；`MIN_SINGULAR_DEPTH` 依 NNUE 分流 |
| **V-NNUE-07** | **NNUE Step 15 啟用 PV、`lmrDivisor[16]` 與收緊 SEE 門檻**（[search.cpp:1237-1342, 2187-2237](../src/search.cpp#L1237-L1342) vs SF19 `search.cpp:1164-1232`）：(1) 補齊 `follow_pv` 並於非 `follow_pv` 的 PV 節點開啟 Step 15；(2) 將 `ph_val` 與 `lmrDivisor[16]` 納入 Step 15 `lmr_d`，補 `static_score > alpha` 加成並於 NNUE 移除 HCE `dissonance`；(3) 收緊 `TUNE_SEE_QUIET_MARGIN`（`-36 → ~-14..-20`，因 SEE 為 1.0× HCE 尺度！）與 `TUNE_QS_SEE`（`-86 → ~-36..-45`）；(4) LMP 改計總 `moveCount`，並在修完 `V-BUG-11` 後將 `CAP_FP_MAX_LMR_DEPTH` 從 `6 → 8`。*(暫勿改 FP `bestValue` fail-soft，`E41` 曾掉 `-18.17 Elo`)* | `[REVISIT - CONDITIONS CHANGED]` *(HCE `E27`/`Wave 4-13` 否決；SEE 收緊 + `V-BUG-11` 對 NNUE 收益高)* | **+12 ~ +22 Elo** / 中 | 重調 NNUE `[2, 3, 5, 12, 14, 33, 42, 43]`；`CAP_FP_MAX_LMR_DEPTH 6→8` |
| **V-NNUE-08** | **NNUE 校正歷史更新深度（`4 → 1`）與桶數擴容（`16384 → 65536`）**（[search.cpp:1171](../src/search.cpp#L1171)、[tables_generated.h:888-910](../src/tables_generated.h#L888-L910) vs SF19 `search.cpp:1631-1638`）：擴大 4× 桶數降低雜湊碰撞，並在 NNUE 以深度縮放 bonus 將 `UPDATE_DEPTH` 降至 `1` 加速收斂。 | `[REVISIT - CONDITIONS CHANGED]` *(`Wave C-2` 在 HCE 僅 8K 桶時掉 `-2.09 Elo`；64K 桶 + NNUE 未測)* | **+5 ~ +12 Elo** / 低 | 調整 `CORRECTION_HISTORY_SIZE`（65536）與 NNUE `UPDATE_DEPTH=1` |
| **V-NNUE-09** | **NNUE ProbCut 升級（於 `V-BUG-01` & `V-BUG-11` 後）**（[search.cpp:1521-1657, 1947-1979](../src/search.cpp#L1521-L1657) vs SF19 `search.cpp:1054-1105`）：L1650 寫入 TT 時存原始 `pc_sc`（觸發 Step 13 shortcut）、先測 `tt_move` 再 `generate_captures`、加入 `improving` 加成（重用死槽位 `23`），並於 NNUE 重測 PV 與 `d>=3` QS-only ProbCut。*(維持 `TUNE_PROBCUT_MARGIN ~180–240` 配合 2.1× NNUE 尺度)* | `[REVISIT - CONDITIONS CHANGED]` *(`Wave C-5` 在 HCE 回退 `d>=3` `-3.56 Elo`；`tt_move` 優先與 `pc_sc` 寫入為 `[NEW]`)* | **+5 ~ +12 Elo** / 低–中 | 重用死槽位 `23`（`TUNE_PROBCUT_IMP_BONUS`）；重調 NNUE 槽位 `9` |
| **V-NNUE-10** | **NNUE 次要精修（逐項低風險 SPRT）**：(a) `quiescence_search` 補 PV 傳播（`copy_pv_row`）並重估 `has_upcoming_repetition` 的 NPS/Elo 權衡；(b) 解除 `NMP_EVAL_MARGIN_MAX` 上限並直接傳 `depth - nmp_r` 給驗證搜；(c) 針對 NNUE 重測 IIR `!allNode && !followPV && d>=6`、動態 `optimism` + 子力評估縮放、`value_draw(nodes) ±1`、被將軍 `ss.static_eval = ss[-2].static_eval` 及歷史波動度緊縮 aspiration 視窗。 | `[REVISIT - CONDITIONS CHANGED]` *(HCE `E44`/`Wave 3-12`/`E152` 否決；QS PV 與被將軍 `ss[-2]` 為 `[NEW]`)* | **合計 +8 ~ +18 Elo** / 低–中 | 微調 `tables_generated.h`（`ASPIRATION_*`、`IIR_MIN_DEPTH`） |
| **V-NNUE-11** | **NNUE QSearch 校正歷史（高風險警示，嚴格限 `NNUE=true`）**（[search.cpp:629-656](../src/search.cpp#L629-L656) vs SF19 `search.cpp:1719-1742`）：務必先僅測 `pawn/minor/np`（**不含 `cont_corr`**）且 TT 存原始 `stand_pat`。 | `[REVISIT - CONDITIONS CHANGED]` *(NNUE)* / **`[KNOWN / INTENTIONAL]`（HCE 永久禁用：`E82` 曾暴跌 `-204.75 Elo`！）** | **+5 ~ +15 Elo（若汙染則大負）** / **高** | 無 |

---

## 第四章：共用搜尋骨幹、Move Ordering / History 與微架構效能熱點

### 4.1 實測基準與熱點剖面（`-DPROFILE_HOTSPOTS` + `gprof` d18 + 8-FEN）

**評估微基準（`chess_release`, Xeon 8581C, AVX-512-VNNI）：**
- 暖 HCE：`591.4 ns/eval`（1.69M/s）；冷 HCE：`1,025.3 ns/eval`（0.98M/s）
- NNUE 前向推理：**`35.1 ns/eval`**（28.5M/s，比暖 HCE 快 **16.8×**）；全累加器刷新+前向：**`67.5 ns/eval`**（快 **8.8×**）

**單執行緒 vs 4 執行緒 SMP 擴展（10 局 `BENCH_POSITIONS`, 16 MB TT）：**

| 模式 | 測試項目 | 1T Nodes / NPS | 4T Nodes / NPS | 1T→4T NPS 倍率 | 1T→4T 節點膨脹 | 時間加速 |
|---|---|---:|---:|---:|---:|---:|
| HCE | `bench 12` | 342k / 1.60M | 911k / 5.26M | **3.29×** | 2.66× *(扣 `bk01` 2.41×)* | 1.23× |
| HCE | `bench 15` | 1,252k / 1.67M | 3,409k / 5.10M | **3.04×** | 2.72× *(扣 `bk01` 2.49×)* | 1.12× |
| HCE | `bench-time 500ms` | 6.89M / 1.52M | 25.73M / 5.69M | **3.74×** | 均深 **+2.11 plies** *(扣 `bk01`)* | — |
| NNUE | `nnue-bench-search 12` | 223k / 2.03M | 639k / 6.91M | **3.40×** | 2.87× | 1.18× |
| NNUE | `nnue-bench-search 15` | 1,058k / 1.70M | 2,227k / 6.80M | **4.01×** | **2.11×** | **1.90×** |

**8-FEN 多樣局面 d14 對比（1T, Hash 64 MB）：**
- **總節點 / 時間**：HCE `830,650 nodes / 564 ms`（幾何平均 EBF `1.585`）vs NNUE **`517,737 nodes / 319 ms`**（**-37.7% 節點、1.77× 快、EBF `1.455`**）。
- **分數尺度實測**：`startpos` (+52 vs +20)、`sicilian` (+153 vs +75)、`qgd` (+1193 vs +508)、`kiwipete` (-370 vs -136)、`kaufman03` (-193 vs -80)、`pos5` (+1424 vs +709)、`wac002` (+482 vs +215) → **穩定落於 2.0×–2.7× HCE 尺度**。

**熱點占比對比（`-DPROFILE_HOTSPOTS` RDTSC d15 + `gprof` d18 補盲）：**

| 子系統 | HCE d15 RDTSC | HCE d18 `gprof` | NNUE d15 RDTSC | NNUE d18 `gprof` | 核心診斷 |
|---|---:|---:|---:|---:|---|
| **評估總計 (`eval_total` / NNUE)** | **34.11%** | ~32–34% | *(0% 未插樁)* | **~16.1%** | HCE 屬評估瓶頸（且 **`eval_cache` 命中率僅 7.3–8.5%**）；NNUE **84% 耗在搜尋開銷**！ |
| **`search_node` + `qsearch` 控制流** | *(未插樁區)* | ~31% | *(未插樁區)* | **~39%** | NNUE 最大成本來源（含 `pv_table`、`TriedMoves`、重複檢查） |
| **`score_quiets`** | **5.24%** (960 cyc) | 6.35% | **6.95%** (1,085 cyc) | **8.33%** | **NNUE #1 可調用函式熱點**（cache miss + 失敗預取） |
| **`tt_probe`** | **4.98%** | 8.33% | **6.31%** | **9.44%** | TT 叢集佈局與預取 |
| **`see_ge`** | **3.23%** | 3.57% | **4.81%** | **5.00%** | 大量重複 SEE 呼叫（可刪減 ~90% 好吃子重複 SEE） |
| **`make_move` + `unmake_move`** | **4.84%** | ~4.5% | **6.17%** | ~3.3% | *(RDTSC 僅計 `search_node`，不含 QS)* |
| **`gen_caps` + `gen_quiets`** | **2.39%** | 2.38% | **3.37%** | 3.89% | 著法生成 |
| **`tt_store` / `update_hist` / `ensure_pin_chk`** | 1.56 / 1.24 / 1.01% | — | 2.23 / 1.62 / 1.64% | — | NNUE 急需解耦 `ensure_our_pin` |

---

### 4.2 共用搜尋骨幹、History 與微架構改進總表（11 項確認）

| 編號 | 改善項目與精確位置 | 對應實測熱點 | 歷史標籤 | 預估收益 / 風險 | SPSA / `tables_generated.h` 影響 |
|---|---|---|---|---|---|
| **V-CORE-01** | **恢復 `pawn_history` 容量（`512 → 4096/8192` + 依 `next_pow2(T)` 縮放）並把 `cont_corr` 搬回執行緒私有**（[search_context.h:18-24, 148-186](../src/search_context.h#L18-L24)）：`65e7011` 把 `pawn_history` 壓至 512 桶造成嚴重碰撞與 SMP RFO 乒乓，把 `cont_corr` 放進共用區並移除 `pawn_dirty` 懶惰老化（現每步硬掃 768 KiB）。恢復 4096–8192 桶（HCE 恢復 `pawn_dirty` 懶惰減半以保 `S-9b` 戰術率，NNUE 測試取消減半）並將 `cont_corr` 改回 `SearchContext` 私有。 | `score_quiets` SMP 爭用 + 4T 節點膨脹 | `[REVISIT - CONDITIONS CHANGED]` *(`65e7011` 為 L3 縮容引入)* | **+8 ~ +18 Elo**（4–8T 更大） / 低–中 | 對齊 `gen::PAWN_HISTORY_SIZE (8192)` |
| **V-CORE-02** | **解耦淺層靜著 Malus 斜率 + 加入 `tt_move`/`statScore` 加成**（[search.cpp:1068-1147](../src/search.cpp#L1068-L1147)）：目前淺層 malus `min(137*d, 1500)` 在 `d=1..3` 僅 `127–383`，相較現代重力曲線明顯過弱。重用死槽位 `37` 獨立出 `TUNE_HIST_MALUS_SLOPE`（自家 SPSA 調校），拉高 NNUE malus 上限，並對 NNUE 測試 `tt_move` / `prev_stat_score` 加成。*(切勿對 HCE 降低 TT fail-high 上限至 695：`Wave 4-12` 4,676 局測試已回退)* | `update_hist` + 截斷率 | `[NEW]` *(獨立斜率未測過；`ttMoveBoost` 與 `TT FH cap 695` 僅限 NNUE)* | **+8 ~ +20 Elo** / 中 | 重用死槽位 `37`（`TUNE_HIST_MALUS_SLOPE`） |
| **V-CORE-03** | **Continuation History 體系升級**（[search_context.h:20, 281-289](../src/search_context.h#L20); [heuristics.cpp:82-95, 148-161](../src/heuristics.cpp#L82-L95); [search.cpp:1313](../src/search.cpp#L1313)）：(1) 把 L1313 已載入的 `ph_val` 直接加入 `lmr_stat`（零額外記憶體讀取！）；(2) `continuation_history` 拆分 `[is_capture]`（2.25 MiB）或 `[in_check][is_capture]`（4.5 MiB）；(3) NNUE 測試恢復 3-ply（`{1,2,3,4,6}`）+ ply 衰減權重與拉高 `HISTORY_MAX_CONTINUATION`；(4) `cont_hist_ptrs` 以靜態全零哨兵列取代 `nullptr`，消除熱迴圈空指標分支。 | `score_quiets`（**6.95–8.33%**） | `[NEW]` *(1,2,4)* / `[REVISIT]` *(3 限 NNUE；HCE `S-7b`/`E16` 已拒)* | **+10 ~ +22 Elo** / 中 | 啟用現已閒置的 `ORDERING_WEIGHT_CONT_3` |
| **V-CORE-04** | **清除過期 `killer_moves` + NNUE 測試移除 Killer/CounterMove 階段 + 統一快速應將階段**（[search.cpp:868-977, 1984-1986](../src/search.cpp#L868-L977); [search_context.h:422-429](../src/search_context.h#L422-L429)）：(1) `age_private_histories()` 從未清空 `killer_moves`，`search_node` 也未清 `killer_moves[ply+1]`，應立即補齊；(2) `if constexpr (NNUE)` 測試移除 `MP_KILLER_1/2` 與 `MP_COUNTER_MOVE` 階段（省下每節點 3 次 `is_pseudo_legal_quiet` 與 `score_quiets` 內迴圈 3 次比對）；(3) 被將軍應將改採統一快速 `EVASION` 階段（免去重型 `threatByLesser`+SEE 評分）。 | `score_quiets`（**6.95–8.33%**）+ `get_next_move`（**2.8–3.3%**） | `[NEW]` | **+4 ~ +12 Elo、+1–2% NPS** / 低–中 | 若 NNUE 移除 killer，可釋放槽位 `13` |
| **V-CORE-05** | **前步兵著 Fail-Low `pawn_history` 修復與低升變排序/LMR 修復**（[search.cpp:1157-1159, 2189, 2323](../src/search.cpp#L1157-L1159); [heuristics.cpp:28-30, 322](../src/heuristics.cpp#L28-L30)）：(1) L1157 改讀 `ctx.undo_stack[ply-1].pawn_key & ACTIVE_PAWN_HISTORY_MASK` 不再跳過兵著；(2) `mvv_lva_base` 不讓吃子低升變（`=R/=B/=N`）壓過 `BxR`/`QxB`；靜著低升變納入 LMR 與 SEE 剪枝；`score_quiets:322` 用 `cs_for_pt[move_promo(m)+1]` 正確識別 `=N+`。 | 排序精度 | `[NEW]` *(`Wave 3-5` 移靜著低升變時遺留)* | **+3 ~ +8 Elo** / 低 | 無 |
| **V-CORE-06** | **消除重複 `see_ge`、解耦 `ensure_our_pin`、刪死碼與補閃擊將軍加分**（[search.cpp:295, 334, 914, 1276, 2211, 2240](../src/search.cpp#L914); [heuristics.cpp:322](../src/heuristics.cpp#L322)）：(1) 快取 `ns.mp_last_see_thr`，在 `prune_shallow_capture` 中若 `thr <= ns.mp_last_see_thr` 直接跳過 `see_ge`（消滅 `d>=2` ~90% 好吃子重複 SEE！）；(2) L2210 補 `a_see + thr <= 0` 快速跳出；(3) 解耦 `ensure_our_pin` 與 `ensure_their_check`（NNUE 無預設 pin，省大量計算）；(4) 刪除 L2240-2244 不可達的 `if (move == tt_move)`；(5) `score_quiets` 利用已算好的 `blockers_for_their_king` 給閃擊將軍 `CHECK_BONUS`。 | `see_ge`（**3.2–5.0%**）+ `ensure_pin_chk`（**1.64% NNUE**） | `[NEW]` | **+2–5% NPS（NNUE 顯著）、+1–3 Elo** / 極低 | 無 |
| **V-CORE-07** | **`fast_is_repetition` 內聯 128-bit 奇偶 Bloom Filter**（[heuristics.h:92-98](../src/heuristics.h#L92-L98)、[heuristics.cpp:387-411](../src/heuristics.cpp#L387-L411)）：在實戰中殘局幾乎每節點皆滿足 `halfmove > ply && game_history_count >= 2`，導致 `fast_is_repetition` 退回 `noinline is_repetition` 重掃 `search_stack` 並線性掃描 `+100 KiB` 外的 `game_history[]`！（`bench` 盤面 `hm=0` 掩蓋了此實戰殺手！）在根節點預建兩個 64-bit 奇偶 Bloom 遮罩（32B 放 CL0–1），2–3 週期內聯攔截 >99% 非重複局面。 | 實戰中殘局 `search_node`/`qsearch` 控制流 | `[NEW]` | **實戰 +4–12% NPS**（0 行為改變） / 零風險 | 無 |
| **V-CORE-08** | **`if constexpr (PV)` 護住 `pv_table`、`TriedMoves` 512B→128B、共用 `lmr_table` 與 `SearchContext` 熱區重排**（[search.cpp:429-437, 1743, 2302-2314](../src/search.cpp#L1743); [search_context.h:225-244](../src/search_context.h#L225-L244)）：>99% 非 PV 節點仍在汙染 32 KiB `pv_table` 約 30 條快取線；`TriedMoves` 每 ply 浪費 512B 與 4 次冗餘寫入（`cap_tosq`/`quiet_pieces`/`cap_agg`/`cap_vic` 皆可在截斷時由 `pos.mailbox` 還原）；唯讀 16 KiB `lmr_table` 不該每個執行緒複製並隔開熱堆疊。 | `search_node` 本體（**14.3% HCE / 21.1% NNUE**） | `[NEW]` | **+3–6% NPS** / 極低 | 無 |
| **V-CORE-09** | **修復 `score_quiets` 失效預取 & 評估移除/縮減 92.7% Miss 的 HCE `eval_cache`**（[heuristics.cpp:250-254](../src/heuristics.cpp#L250-L254); [search.cpp:1839-1853](../src/search.cpp#L1839-L1853)）：(1) `score_quiets` 僅預取 768B 列開頭（白兵 1 排非法格，漏掉 11/12 條快取線），改為超前 2–4 步軟體管線預取 `rel_to`；(2) TT 評估命中時也執行 `prefetch_correction_history`；(3) 實測 HCE `eval_cache` 命中率僅 **7.3–8.5%**（`57k/781k`），建議實測移除或改小並把 `eval_ctx.prefetch` 局部性從 `3 → 1`（QS 跳過）。 | `score_quiets`（**#1 NNUE 熱點**）+ HCE `eval_total`（**34.1%**） | `[NEW]` *(呼應 `nps_hotspot_profile_20261220.md` 冷預取延遲翻倍)* | **+2–5% NPS** / 低 | 無 |
| **V-CORE-10** | **微架構程式碼生成潔淨化**（[search.cpp:38-55, 460, 853, 903, 1179-1185](../src/search.cpp#L38-L55); [heuristics.cpp:163-172, 357-385](../src/heuristics.cpp#L163-L172)）：將 `SearchFastDivTables` 改為 `constexpr` 消除熱路徑 `__cxa_guard_acquire`；`/50`（L903）與 `/199`（L460）改常數乘法除；內聯 `MP_GOOD_CAPTURES` 選步；刪除不可達的 `L1179-1185` 與 4 個死亡輔助函式。 | `get_next_move`（**2.8–3.3%**）+ `search_node` | `[NEW]` | **+1.5–3.5% NPS** / 極低 | 無 |
| **V-CORE-11** | **補齊觀測工具**：於 `nnue.cpp` 加入 `PROF_SCOPE`（消除 65% NNUE RDTSC 盲區），並於 UCI `info`（[search.cpp:2498-2505](../src/search.cpp#L2498-L2505)）追蹤輸出 `seldepth`。 | 剖析與除錯觀測性 | `[NEW]` | 純診斷價值 / 零風險 | 無 |

---

## 第五章：50-Slot `TUNE_*` SPSA 與 `tables_generated.h` 審計總表

經逐項核對 [search_tune.h](../src/search_tune.h)、[tables_generated.h:795-815](../src/tables_generated.h#L795-L815) 與 [search_param_registry.py](../../tune_search/search_param_registry.py)：

1. **4 個已確認完全閒置之死槽位（C++ 中 0 讀取，且皆已在 `FROZEN_RUNTIME_PARAMS` 中凍結）——可零 ABI 破壞重用（維持 `TUNE_SIZE == 50`）：**

| Slot | 現有名稱與數值 | 死亡原因 | 建議重用用途 |
|---:|---|---|---|
| **19** | `TUNE_LMR_TTMOVE_RED = 1024` | `compute_lmr_reduction` 僅在 `searched_legal >= 2` 呼叫，不可能為 `tt_move` | 接線至 NNUE Step 18/19 `tt_move` 縮減保護（`V-NNUE-04`） |
| **23** | `TUNE_PROBCUT_STYLE = 0` | 已廢棄之類別開關 | 改為 `TUNE_PROBCUT_IMP_BONUS`（`V-NNUE-09`） |
| **37** | `TUNE_ORDER_KILLER_1 = 400000` | `65e7011` 改採獨立 `MP_KILLER_1/2` 階段後不再讀取 | 改為 `TUNE_HIST_MALUS_SLOPE` 解耦淺層 malus（`V-CORE-02`） |
| **38** | `TUNE_ORDER_COUNTER = 300000` | `65e7011` 改採獨立 `MP_COUNTER_MOVE` 階段後不再讀取 | 改為 `TUNE_RFP_DEPTH_RAMP` 或 `TUNE_RFP_IMP_MULT`（`V-NNUE-02`） |

2. **HCE / NNUE 預設表高度耦合**：目前 48/50 槽位 bit-identical，僅 Slot `0`（`RFP_MULT`：HCE `147` / NNUE `150`）與 Slot `26`（`NMP_BASE`：HCE `226` / NNUE `230`）不同。
3. **SPSA 邊界預先調整**：啟動 NNUE SPSA 前，需於 `search_param_registry.py` 放寬 `RFP_BASE_MULT`（`min 70 → 30`）、`LMR_CUTNODE_BONUS`（`max 3000 → 4500`）與 `HISTORY_MALUS_CAP`（`max 2000 → 2600`）。
4. **其餘閒置常數**：`tables_generated.h` 中的 `STAGE_*`（L819–826）、`HISTORY_MAX_BUTTERFLY`（L837）、`ORDERING_WEIGHT_CONT_3` / `HISTORY_WEIGHT_CONT_3`（L849, L855）目前均未讀取，可清理或於 `V-CORE-03` 重新啟用 `CONT_3`。

---

## 第六章：已剔除誤報與歷史降權項目（防回退清單）

| 原始編號 | 第一階段主張 | 複核裁決 | 程式碼 / SF19 / 歷史 SPRT 實證 |
|---|---|---|---|
| **HCE-05** | `TUNE_STEP15_TTPV_RED = +929`（L1255, L1325）符號寫反 | **剔除（誤報）** | 既有實作對照 SF19 `search.cpp:1161-1162` 符號正確，且 **Wave 4-14** 已驗證 **`+4.5 ± 9.1 Elo`**（1,934 局通過）。 |
| **HCE-06 #4** | Multi-Cut `ex_score >= beta` 未檢查 `ex_beta >= beta` 不安全 | **剔除（誤報）** | 對照 SF19 `search.cpp:1278` 一致，且 **`E31`** 已驗證 **`+23.2 ± 27.2 Elo`**。 |
| **NNUE-19 #5** | `select_best_thread_index` 移植乾淨無誤 | **剔除（誤報）** | 由 `V-BUG-09` 證偽：`is_exact_decisive()` 與 `abs()` 存在輸殺蓋過贏局與挑快死之缺陷。 |
| **NNUE §1.1** | 假設 NNUE 輸出為 100-cp（0.48× SF19），主張全面將評估門檻 `÷2.08` | **剔除前提** *(改列 `V-BUG-11`)* | 動態實測 8-FEN 證實 `net.nnue` 輸出為 **2.0×–2.7× HCE**（已等同 SF19 尺度），盲目減半將嚴重過度剪枝；真正問題是子力/SEE 維持 1.0× 造成的跨尺度錯配（`V-BUG-11`）。 |
| **BUG-04 / HCE-01 / HCE-02** | `qs_in_check` 跳過靜著應將 & `QS_MOVE_COUNT_LIMIT=2` 為嚴重 Bug | **降權（`[KNOWN / INTENTIONAL]`）** | **Wave 3-4 (`S-5`)** 實測 **`+19.32 ± 13.63 Elo`（SPRT H1 通過）**，而 **Wave 5-4** 退回 SF11 損失 **`-21 Elo`**。 |
| **HCE-03 / HCE-12a / HCE-07#4-5 / HCE-16#2** | 未夾負 `lmr_d`、corrhist `(max_eval>static)==has_bm`、NMP `!is_win`、無 `*depth` 投票 | **降權（`[KNOWN / INTENTIONAL]`）** | 其中未夾負 `lmr_d`（`Wave 4-14 +4.5 Elo`）、去跳層投票（`E148 +20.55 Elo`）均已在 HCE 通過 SPRT。 |
| **NNUE-07（HCE 側）** | L2336 `std::max(0, ...)` 為意外 Bug | **降權（HCE 刻意保留 / NNUE `[REVISIT]`）** | HCE 於 **Wave 3-6a (`S-8`)** 測出負 LMR 使暖節點暴漲 `+29%..+133%` 後刻意鎖定；僅建議於 `NNUE=true` 重開。 |
| **HCE-04 / CORE-02b** | 應放寬 `GOOD_QUIET_THRESHOLD (-1200)` 並停用 `pawn_history` 減半 | **拆分降權** | `65e7011` 在 `d=1..3` 的 `sort_limit > -1200` 確為真 Bug（`V-BUG-08`）；但放寬 `-1200` 本身在 HCE `S-9a/S-9d` 節點暴漲 `+17–25%` 已被拒，且 `S-9b` 刻意保留 HCE `pawn_history` 減半（`+12` 戰術題）。僅 NNUE 可重測。 |
| **NNUE-02 / CORE-12a** | QS 校正歷史為低風險 `+12–22 Elo` 收益 | **降權（HCE 禁用 / NNUE 高風險）** | **`E82`** 在 HCE 實測暴跌 **`-204.75 Elo`（2W 28D 38L）**！HCE 永久禁止，NNUE 須先排除 `cont_corr` 小心實測（`V-NNUE-11`）。 |

---

## 第七章：優先級實作與 SPRT 驗證路線圖

> 所有 SPRT 皆採對稱開局（`tools/tournament.py`）**分開驗證 HCE 與 NNUE**，並搭配 4 大必過回歸閘門：**ASan/UBSan**、**TSan（0 警告）**、**`bk01` 4T d12–15 32/32 必解**、以及 **`blindspot_sf11.epd`**。所有新實作嚴格遵守**原創潔淨室原則**，禁止照抄 Stockfish 程式碼與魔術常數。

### Wave 0 — 零風險正確性與併發修復（最優先落地，分 2 階段提交）
*目標：100% 純正確性與併發修復、TSan 歸零、不動 NNUE 剪枝尺度；預估 **HCE & NNUE 各 +25 ~ +50 Elo***
- **Stage 1（單一純修復 Commit + 必過回歸閘門）**：
  1. **`V-BUG-01`**：`try_probcut` 於 QS 前完成 `set_stack_move` 與吃子/計數狀態保存還原（止血 HCE 評估與 TT 毒化）。
  2. **`V-BUG-04`**：補齊雙邊 `np_corr_w` + `np_corr_b`（`CORRECTION_COLOR_SIZE`，同時讀寫 `np_key[WHITE]` 與 `np_key[BLACK]`）。
  3. **`V-BUG-03` + `V-BUG-09`**：修正 `forgotten_mate`（僅正將殺 + 帶號 + 中斷限定）與 `select_best_thread_index`（拆分贏殺與帶號比較）。
  4. **`V-BUG-05` + `V-BUG-06` + `V-BUG-07` + `V-BUG-16`**：修正 fail-high 平滑 `abs(beta)`、被將軍 50 步合法應將檢查、`2*MAX_PLY` 與 bound 相容將殺降級、`PROBCUT_TT_SHORTCUT`/QS TT 的 `hm < 96` 守衛。
  5. **`V-BUG-08` + `V-BUG-12..15` + `V-BUG-17..23`**：修正 `d=1..3` `sort_limit` 反轉、Singular 跳過 TT probe、補 NNUE ProbCut `raw_static` 與 `tt_deep_verify<false>`、QS `is_pv || tt_is_pv`、`TT_FLAG_EXACT` 精煉、底線吃子 fast-path、`double_extensions <= 8`、`stop_flag` 同步、`run_main_search` `n_legal==0` 守衛、被將軍 `MAX_PLY` 回 `0`、QS 逼和、`SearchTune` 防除零、`set_nnue` 同步預設表。
  6. **`V-BUG-10`（第一步 — TSan 清零）**：`tt_detail::match_keys`（`SMP=true`）改為兩次 relaxed 64-bit 原子讀取 + `_mm_set_epi64x`。
- **Stage 2（獨立 Commit + 獨立 SPRT）**：
  7. **`V-BUG-02`**：`TT_FLAG_ALPHA` 改傳 `Move(0)` 且 `copy_pv_row` 限於 `evaluation > alpha`（獨立驗收，預期 **+10 ~ +25 Elo**）。

### Wave 1 — 高 ROI 結構性修復（HCE / NNUE 清晰分流，Wave 0 驗收後啟動）
*目標：獨立處理 NNUE 2.1× 跨尺度錯配（Stage 3）、還原 Phase 9 歷史縮容回歸、打通 4T SMP 擴展與 NNUE 核心支柱*
1. **`V-BUG-11`（Stage 3 — NNUE 獨立 Commit + NNUE SPRT）**：保留 `net.nnue` 輸出不動（維持 `nnue-parity` `max_diff=0`），以自家 `MG_MATERIAL_VALUES` / `SEE_PIECE_VALUES` × 2（原創衍生，不抄 SF19 數值）對齊 NNUE ProbCut、Capture FP、QS Delta。
2. **`V-CORE-01`**：恢復 `ACTIVE_PAWN_HISTORY_SIZE` `512 → 4096/8192`（HCE 補 `pawn_dirty` 懶惰老化、NNUE 測去減半）並將 `cont_corr` 改回執行緒私有。
3. **`V-NNUE-03` + `V-NNUE-05`**：NNUE 導入原創 `evalDiff` 靜著歷史更新、TT `DEPTH_UNSEARCHED` 評估快取，並接上現成的 `prefetch_1ply_l0w`。
4. **`V-HCE-02` + `V-HCE-03` + `V-HCE-04`**：HCE TT 精確 fail-high / fail-low 歷史、Hindsight `2*tempo` 與非吃子守衛、Lazy SMP 淺層佔據分流 + `log(T)/2` LMR（同步驗證 **`bk01` 4T 32/32 通過**）。

### Wave 2 — 高 Elo 演算法升級與雙模式獨立 SPSA
*目標：每組皆以原創實作 + 獨立 SPRT 驗證，最後分開對 HCE 與 NNUE 執行解耦 5-Wave SPSA*
1. **`V-NNUE-02` + `V-NNUE-04`**（拆 2–3 次 SPRT）：NNUE 深度斜坡 RFP；NNUE 負 LMR、post-LMR `contHist`、`alpha-eval`、`d>=2 && mc>1` + Step 19（接死槽位 `19`）、高 `cutNode`、歸零 HCE LMR 遺留項。
2. **`V-CORE-02` + `V-CORE-03` + `V-CORE-04` + `V-CORE-05`**：解耦淺層 malus 斜率（重用死槽位 `37`）、`ph_val` 納入 `lmr_stat`、`cont_hist` `[capture]` 拆分與零哨兵列、清空過期 `killer_moves` & NNUE 測試去 killer 階段 + 統一快速應將階段、修復兵著 fail-low `pawn_key` 與低升變。
3. **`V-NNUE-06` + `V-NNUE-07` + `V-NNUE-08` + `V-NNUE-09`**：NNUE Singular 升級、Step 15 PV + 收緊 SEE 門檻、64K 校正表 + `UPDATE_DEPTH=1`、ProbCut `tt_move` 優先與 `improving` 加成（重用死槽位 `23`）。
4. **`V-HCE-05` + `V-NNUE-10` + `V-NNUE-11`**：逐項獨立測試 HCE 殘局/通路兵延伸與 `EG_MATERIAL_VALUES`；NNUE `optimism`/QS PV 與高謹慎無 `cont_corr` QS 校正歷史。
5. **`V-HCE-01` + `V-NNUE-01`**：依序對 `DEFAULT_SEARCH_TUNE_HCE[50]` 與 `DEFAULT_SEARCH_TUNE_NNUE[50]` 各自執行 5 組解耦 SPSA 波次。

### Wave 3 — 零行為改變之微架構、TT 佈局與實戰 NPS 加速
*目標：實戰 **+12% ~ +22% NPS**（NNUE 受益最大），採成對 ABBA 基準與 0-diff 節點檢驗*
1. **`V-CORE-07`**：`fast_is_repetition` 128-bit 奇偶 Bloom Filter（實戰 **+4–12% NPS**）。
2. **`V-CORE-08`**：`if constexpr (PV)` 護住 `pv_table`、`TriedMoves` 512B→128B、共用 `lmr_table` 與 `SearchContext` 排布（**+3–6% NPS**）。
3. **`V-CORE-06`**：快取 `mp_last_see_thr` 砍除 ~90% 重複好吃子 SEE、解耦 `ensure_our_pin`、刪死分支（**+2–5% NPS**）。
4. **`V-CORE-09` + `V-CORE-10` + `V-CORE-11`**：`score_quiets` 軟體管線預取、評估移除 92.7%-miss HCE `eval_cache`、`constexpr SearchFastDivTables`、去 `idiv`、內聯 `MP_GOOD_CAPTURES`、補 `nnue.cpp` `PROF_SCOPE` 與 UCI `seldepth`（**+3–8% NPS**）。
5. **`V-BUG-10`（第二步 — TT 結構優化）**：以 1T 與 4T–8T 實測對比 3-way 32B 或 5-way 64B 32-bit-tag + XOR/原子驗證叢集與現行 6-way SOA 佈局。
