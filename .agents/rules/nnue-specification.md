---
description: "NNUE topology, Bullet SCReLU features, lazy accumulator, net.nnue format, and quantized forward MUST invariants."
trigger: glob
glob: "**/chess_engine/nnue/**/*.py"
---

# NNUE Inference — Hard Constraints

Full math & binary format: **`chess_engine/nnue/ARCHITECTURE.md`**.  
Training/export: **`.agents/rules/nnue-training.md`** + `nnue_trainer/`.

When editing `chess_engine/nnue/**`, **MUST** preserve:

---

## 1. Topology & Parameterization (MUST NOT silently break)

```text
Input (KB × 768 sparse)
  → Shared Feature Transformer (int16 accumulator, H) × 2 perspectives
  → Clipped Squared ReLU: clamp(acc, 0, QA)^2
  → OB output buckets (MaterialCount) → scalar int16/int32 dot → cp
```

* Stage 1 default: `KB=1` (no HM), `H=256`, `OB=8`
* Stage 2 preset: `KB=10` (horizontal mirror HM), `H=512`, `OB=8`
* `hidden_size` must be a multiple of `16` and `<= MAX_NNUE_HL (1024)`
* Output bucket: `divisor = (32 + OB - 1) // OB`, `bucket = clamp((piece_count - 2) // divisor, 0, OB - 1)`
* `chess_engine/nnue/` is a **slim evaluation/SIMD package** (`nnue_net.py`, `nnue_simd.py`, `evaluation.py`, `ml_eval/`) plugged directly into the unified `chess_engine/classical/` search & board core (`main.py` UCI options `UseNNUE` / `EvalFile`, controlled by `SearchContext.raw_ptrs[RP_NNUE_ACTIVE]`). All NNUE LLVM symbols keep the `nnue_fn_*` prefix. Do NOT duplicate search/board/movegen modules into `chess_engine/nnue/`.

---

## 2. Features (Bullet-Exact, MUST)

* Piece channels: `0..5` own `P,N,B,R,Q,K`, `6..11` opp `P,N,B,R,Q,K`
* White perspective (`0`): `is_opp = 0 if p_idx < 6 else 1`, `sq_o = sq`, `ksq_o = king_w_sq`
* Black perspective (`1`): `is_opp = 1 if p_idx < 6 else 0`, `sq_o = sq ^ 56`, `ksq_o = king_b_sq ^ 56`
* Horizontal mirror (`flags & 1`): `flip_h = 7 if (ksq_o & 7) > 3 else 0`
* King bucket: `kb = kb_map64[ksq_o]` from expanded `layout32`
* Index: `kb * 768 + is_opp * 384 + pt * 64 + (sq_o ^ flip_h)`

---

## 3. Lazy Accumulator & Search Integration (MUST)

* `nnue_acc` is flat `int16[(MAX_PLY + 4) * 2 * MAX_NNUE_HL]`, `nnue_acc_valid` `uint8`, `nnue_dirty` `int16[(MAX_PLY + 4, 8)]`
* Do NOT update accumulators during `make_move` legality tests; record dirty diffs only after legality passes and before recursing (`nnue_record_move_dirty_raw` / `nnue_record_null_dirty_raw`)
* Castling updates king + rook (`n_rem=2, n_add=2`); EP removes captured pawn on capture square (`to_sq ± 8`)
* King moves trigger full perspective refresh whenever `KB > 1` or `HM != 0`
* Root searches (`iterative_deepening_search` & `_lazy_smp_helper_loop_jit`) MUST call `nnue_init_root_raw` / `_call_init_root_sym` before searching

---

## 4. Quantized Forward & `net.nnue` Format (MUST)

| Symbol | Default Value |
| :--- | ---: |
| `QA` | `255` |
| `QB` | `64` |
| `SCALE` | `400` |
| Header | 128 bytes `<8s8I32s32s24s`, magic `b"CNNNUE01"`, SHA-256 verified |

* Separate `<8 x i32>` lane accumulators widened to `int64` before final sum; sign-aware trunc-toward-zero division for `QA` and `QA * QB`
* Preserve `endgame.py` specialized endgame short-circuit and SF19 `rule50` damping (`v -= trunc_div(v * r50, 199)`)
* Keep all NNUE hot kernels `cache=True` using `SearchContext.raw_ptrs[RP_NNUE_*]` (no large module-level global weight arrays)
* `llvmlite.ir` SIMD kernels (`nnue_simd.py`) MUST stay bit-exact (`0 cp` diff) against `_scalar_*_i16` and `evaluate_numpy_reference`

---

## 5. After changes

```bash
python -m chess_engine.classical.parallel_warmup --workers 4 --clear-cache
python -m unittest tests.test_nnue_validation tests.test_cpp_nnue_parity tests.test_multipv tests.test_search_core_contracts -v
```
