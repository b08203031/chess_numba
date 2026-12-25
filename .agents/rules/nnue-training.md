---
description: "NNUE Bullet CUDA training, net.nnue packing, parity verification, and PyTorch fallback constraints."
trigger: glob
glob: "{**/nnue_trainer/**/*,**/chess_engine/nnue/ml_eval/**/*.py}"
---

# NNUE Training Pipeline — Hard Constraints

Ops manual: **`chess_engine/nnue/ml_eval/ml_eval_documentation_and_architecture.md`**  
Architecture & binary format: **`chess_engine/nnue/ARCHITECTURE.md`**

---

## 1. Primary Trainer: Rust Bullet (`nnue_trainer/`)

* Run CUDA training on Colab Pro via `nnue_trainer/bullet_colab_runner.ipynb` (no local Visual Studio C++ Build Tools needed).
* `nnue_trainer/chess_numba_trainer.rs` streams Stockfish `.binpack` natively via `SfBinpackLoader` (no `primer.exe` or `.npz` conversion needed).
* **Stage 1**: `Chess768`, `HL=256`, `OB=8` (`MaterialCount::<8>`), `QA=255`, `QB=64`, `SCALE=400`.
* **Stage 2**: `ChessBucketsMirrored` (10-bucket `STAGE2_BUCKET_LAYOUT`), `l0f` factoriser fused into `l0w` on save, `AdamWParams { min_weight: -0.99, max_weight: 0.99 }`, `HL=512`, `OB=8`.
* Always export `l1w` transposed (`SavedFormat::id("l1w").round().quantise::<i16>(64).transpose()`) so memory layout matches `(OB, 2 * HL)`.

---

## 2. Packing & Cross-Language Parity (MUST)

* Wrap Bullet's raw `quantised.bin` via `nnue_trainer/pack_bullet_to_nnue.py` into a 128-byte SHA-256 verified `net.nnue`.
* Always verify `PARITY_FENS` output from Bullet against `pack_bullet_to_nnue.py --verify-parity` confirming **`numpy == simd == scalar` (0 cp diff)** and bounded float-vs-quantized error.

---

## 3. PyTorch Fallback (`chess_engine/nnue/ml_eval/train_screlu_torch.py`)

* Streams 32-byte Bullet `.bin` files via `np.memmap` (avoid giant `.npz` RAM blowups).
* Weight-clamp `l0` and `l1` to `[-1.98, 1.98]` after each step (matches Bullet default AdamW clipping so `l1w * 64` fits `[-127, 127]` without `int32` lane overflow).
* Zero out padding row `768` of `l0` after every step; export directly via `save_nnue_network`.

---

## 4. Verification

```bash
python -m unittest tests.test_nnue_validation -v
# Full GPU training & Elo tournaments only with user OK
```
