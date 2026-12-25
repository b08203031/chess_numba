# 現代 SCReLU NNUE 訓練、封裝與推理說明書

本文件說明 **`nnue_trainer/`（Colab Pro Rust Bullet 主力訓練管線）** 與 **`chess_engine/nnue/ml_eval/train_screlu_torch.py`（輕量 PyTorch 備援）** 的操作流程。網路拓撲與 `net.nnue` 128-byte 二進位格式見 **[`chess_engine/nnue/ARCHITECTURE.md`](../ARCHITECTURE.md)**。

---

## 一、目錄分工

| 位置 | 角色 |
| :--- | :--- |
| `nnue_trainer/bullet_colab_runner.ipynb` | Colab Pro GPU 一鍵訓練工作台（Rust + Bullet CUDA + `.binpack` 下載 + 封裝 + 對拍） |
| `nnue_trainer/chess_numba_trainer.rs` | `jw1912/bullet` 範例訓練程式（`STAGE=1` / `STAGE=2` 環境變數切換，`PARITY_FENS` 輸出） |
| `nnue_trainer/pack_bullet_to_nnue.py` | Bullet `quantised.bin` → 自描述 `net.nnue` 封裝與 `numpy==simd==scalar` 對拍 CLI |
| `chess_engine/nnue/ml_eval/train_screlu_torch.py` | 輕量 PyTorch 備援（直讀 32-byte Bullet `.bin`，直接匯出 `net.nnue`） |
| `chess_engine/nnue/nnue_net.py` | 格式 I/O、Bullet 打包器、預設 fallback 網路與 zero-NRT 懶更新 JIT 核心 |
| `chess_engine/nnue/nnue_simd.py` | 可攜式 `llvmlite.ir` `<16 x i16>/<8 x i32>` SIMD 核與純量參考核 |

---

## 二、主力流程：Colab Pro + Rust Bullet（無須本機安裝 VS C++ Build Tools）

1. 將 `nnue_trainer/bullet_colab_runner.ipynb` 上傳至 **Google Colab Pro**（建議選用 L4 / A100 / T4 GPU）。
2. 依序執行 Cell 1–5：
   - 自動安裝 Rust toolchain、拉取 `jw1912/bullet` 並註冊 `chess_numba_trainer.rs`。
   - 直接自 Hugging Face `official-stockfish/master-binpacks` 下載官方 `.binpack` 至 Colab 本機 SSD（原生 `SfBinpackLoader` 串流過濾，**不再需要 `primer.exe` 或 `.npz` 轉檔**）。
   - `STAGE=1` 訓練 `(768 -> 256) x 2 -> 8 OB`；`STAGE=2` 訓練 `(10 x 768 HM -> 512) x 2 -> 8 OB` + `l0f` factoriser（儲存時精確融進 `l0w`）。
   - 自動執行 `PARITY_FENS` 檢查並透過 `pack_bullet_to_nnue.py` 打包成 `net_s1.nnue` / `net_s2.nnue` 存回 Google Drive。
3. 將產出的 `net_s1.nnue` 放到 `chess_engine/nnue/weights/net.nnue`，或透過環境變數 `CHESS_NNUE_EVAL_FILE=/path/to/net.nnue`、UCI `setoption name EvalFile value /path/to/net.nnue` 載入。

### 手動封裝與核對命令

```bash
python nnue_trainer/pack_bullet_to_nnue.py quantised.bin net_s1.nnue --stage 1 --verify-parity parity_bullet_out.txt
python nnue_trainer/pack_bullet_to_nnue.py quantised.bin net_s2.nnue --stage 2 --verify-parity parity_bullet_out.txt
```

---

## 三、輕量備援流程：PyTorch 串流訓練

在無 Rust/CUDA 編譯環境時，可使用 `train_screlu_torch.py` 直接以 `np.memmap` 串流讀取既有的 32-byte Bullet `.bin` 檔案（免爆 RAM），訓練並匯出 `net.nnue`：

```bash
python chess_engine/nnue/ml_eval/train_screlu_torch.py path/to/data.bin chess_engine/nnue/weights/net.nnue --hidden-size 256 --epochs 10 --batch-size 4096
```

---

## 四、預熱、驗證與同進程對戰

```bash
python -m chess_engine.nnue.parallel_warmup --workers 4 --clear-cache
python -m unittest tests.test_nnue_validation tests.test_search_core_contracts -v
python -m tests.benchmark_nn_real
python tools/tournament.py --engine1-module chess_engine.nnue --name1 NNUE_S1 --engine2-module chess_engine.classical --name2 Classical_HCE --nodes 100000 --games 100 --threads 2
```
