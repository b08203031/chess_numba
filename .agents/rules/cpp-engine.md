---
description: "Self-contained C++ engine package (cpp_engine/) isolation, extractability, MinGW/Colab build/LTO/PGO rules, and Python parity protocol."
trigger: glob
glob: "**/cpp_engine/**"
---

# C++ Engine Package Constraints (`cpp_engine/`)

Manual: [`cpp_engine/README.md`](../../cpp_engine/README.md).

---

## 1. Self-Contained Package & Extractability Invariant (MUST)

* **Keep everything bundled inside `cpp_engine/`**: **All** C++ sources (`src/`, including optional native NNUE `src/nnue.{h,cpp}` with zero external library dependencies), build scripts (`Makefile`, `build.bat`), C++ parity test references (`tests/`), C++-specific helper tools (`tools/`), and C++ documentation (`README.md`) **MUST** reside strictly inside `cpp_engine/`.
* **No scattered files**: **MUST NOT** place `.cpp`, `.h`, C++ Makefiles, or C++ helper scripts under `chess_engine/`, `tools/`, `tune_eval_match/`, or the repository root.
* **Zero hard-coded parent dependencies in C++**: `cpp_engine/src/*` and `cpp_engine/Makefile` **MUST** compile and run 100% standalone if `cpp_engine/` is copied out into its own independent repository.
* **Thin adapter boundary only**: Any Python caller in `chess_numba` (e.g., `tune_eval_match/spsa_match.py`, `assistant.py`, `tools/tournament.py`) **MUST** interact with `cpp_engine/` solely through UCI, `match-worker`, or `cpp_engine/tools/cpp_match_backend.py`, with a clean fallback or actionable error message when `cpp_engine/` is absent or unbuilt.
* **Dual-layout auto-detection**: Python tools under `cpp_engine/tools/` and `src/book.cpp` / `src/nnue.cpp` **MUST** auto-resolve both embedded (`chess_numba/cpp_engine/`) and standalone (`../chess_numba/...` or `--repo`) layouts — never hardcode machine-specific absolute paths.
* **No duplicate large assets**: When embedded in `chess_numba`, do **NOT** duplicate `assistant.py`, `tools/screen_recognizer.py`, `polyglot.bin`, `data/models/`, or `data/templates/` inside `cpp_engine/`.

---

## 2. Toolchain, LTO/PGO & Build Rules (MUST)

* **Windows toolchain**: WinLibs GCC 12.2.0 at `C:/mingw_portable/mingw64/bin` (auto-detected by `Makefile`/`build.bat`). Avoid Strawberry Perl's `D:\Perl\c\bin\g++.exe` (omits `cc1plus.exe`).
* **LTO caveat**: ALWAYS use `-flto -flto-partition=one`. **NEVER** use `-flto=auto` on MinGW because spaces in Windows `%TEMP%` paths break parallel `make[1]` LTRANS jobs.
* **Linux / Colab**: Use non-static `-pthread` (`Makefile` handles Windows vs POSIX automatically). Use `make -C cpp_engine ARCH=x86-64-v3` for portable AVX2/BMI2 builds.
* **Cleanliness**: Compile with `-Wall -Wextra -Wshadow` and **0 warnings**. Delete generated `*.gcda` files after `pgo` (handled automatically in `Makefile`). Keep LF (`\n`) line endings — zero `\r\r\n` (CRCRLF).
* **Profiling on Windows MinGW**: Use opt-in RDTSC cycle timer (`-DPROFILE_HOTSPOTS`, `cpp_engine/src/profiler.h`), not `gprof` (MinGW `gprof` produces empty timer samples).

---

## 3. Parity & Constants Sync Protocol (MUST)

* Whenever `chess_engine/classical/constants.py` changes, run:
  ```bash
  python cpp_engine/tools/export_tables.py
  ```
  and rebuild `cpp_engine`.
* After any edit to `cpp_engine/src/*`, run and pass:
  * `parity` (`10/10` bit-identical)
  * `eval-parity` (`718/718` exact, `max_diff=0`)
  * `see-parity` (`352/352` exact)
  * `suite 5` (`25/25` OK)
  * *(Optional / advisory)* `search-parity`: C++17 search and Python/Numba search are allowed to evolve independently, while board/movegen, HCE eval, SEE, and NNUE eval MUST stay 0-cp bit-identical across both runtimes.
* Whenever `cpp_engine/src/nnue.{h,cpp}` or NNUE search/eval/UCI hooks change, ALSO run and pass `nnue-parity` (`max_diff=0` across Stage 1, Stage 2, and `fallback` for both static and multi-ply lazy incremental sequences):
  ```bash
  python cpp_engine/tools/gen_nnue_reference.py --run-parity
  python -m unittest tests.test_cpp_nnue_parity -v
  ```
