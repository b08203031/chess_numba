# Build with WinLibs portable MinGW-w64 (auto-detected at C:/mingw_portable/mingw64/bin)
# or any g++ on PATH (note: Strawberry Perl's D:\Perl\c\bin\g++.exe omits cc1plus.exe).
#   mingw32-make            official optimized C++ HCE (v5b) + NNUE build
#   mingw32-make pgo        official profile-guided build (suite 4 + bench + NNUE)
#   mingw32-make pgo-cand   candidate build (-DUSE_HCE_CANDIDATE -> chess_cpp_cand.exe)
#   mingw32-make legacy     legacy Numba-parity build (-DUSE_LEGACY_HCE -> chess_cpp_legacy.exe)
#   mingw32-make debug      -O1 -g with sanitizer-free asserts
#   mingw32-make ARCH=x86-64-v3   portable AVX2 build for other machines / Colab
ARCH ?= native
SRCS := src/main.cpp src/bitboard.cpp src/position.cpp src/movegen.cpp \
        src/see.cpp src/pawns.cpp src/material.cpp src/endgame.cpp src/eval.cpp src/nnue.cpp \
        src/tt.cpp src/heuristics.cpp src/search.cpp src/book.cpp src/match_worker.cpp src/uci.cpp
HDRS := $(wildcard src/*.h)

ifeq ($(OS),Windows_NT)
EXE := chess_cpp.exe
CAND_EXE := chess_cpp_cand.exe
LEGACY_EXE := chess_cpp_legacy.exe
REDESIGN_EXE := chess_cpp_redesign.exe
MINGW_PORTABLE := C:/mingw_portable/mingw64/bin
ifneq ($(wildcard $(MINGW_PORTABLE)/g++.exe),)
export PATH := $(MINGW_PORTABLE);$(PATH)
CXX := $(MINGW_PORTABLE)/g++.exe
else
CXX ?= g++
endif
# Win64 ABI only guarantees 16B stack alignment while MinGW GCC 12.2 may emit aligned
# 32B vmovdqa (%rsp) vector spills (GCC PR54412/PR98153) under -fprofile-generate / -O1 / AVX2.
COMMON_PLAT := -Wa,-muse-unaligned-vector-move
PLAT_FLAGS :=
LDFLAGS := -static -pthread
else
EXE := chess_cpp
CAND_EXE := chess_cpp_cand
LEGACY_EXE := chess_cpp_legacy
REDESIGN_EXE := chess_cpp_redesign
CXX ?= g++
COMMON_PLAT :=
PLAT_FLAGS := -fno-plt
LDFLAGS := -pthread
endif

COMMON := -std=c++17 -march=$(ARCH) -pthread -Wall -Wextra -Wshadow $(COMMON_PLAT)
RELEASE := $(COMMON) -O3 -DNDEBUG -flto -flto-partition=one $(PLAT_FLAGS)
PGO_NNUE ?= $(firstword $(wildcard net.nnue ../chess_engine/nnue/weights/net.nnue))
PGO_NNUE_EFF := $(if $(PGO_NNUE),$(PGO_NNUE),fallback)
PGO_NNUE_S1 ?= $(firstword $(wildcard net_s1_200.nnue ../chess_engine/nnue/weights/net_s1_200.nnue))
PGO_NNUE_S1_EFF := $(if $(PGO_NNUE_S1),$(PGO_NNUE_S1),fallback)

.PHONY: all debug pgo pgo-hce cand pgo-cand pgo-hce-cand legacy pgo-legacy redesign pgo-redesign pgo-hce-redesign profile clean

all: $(EXE)

$(EXE): $(SRCS) $(HDRS)
	$(CXX) $(RELEASE) $(SRCS) -o $(EXE) $(LDFLAGS)

debug: $(SRCS) $(HDRS)
	$(CXX) $(COMMON) -O1 -g $(SRCS) -o $(EXE) $(LDFLAGS)

pgo: $(SRCS) $(HDRS)
	$(CXX) $(RELEASE) -fprofile-generate -fprofile-update=prefer-atomic $(SRCS) -o $(EXE) $(LDFLAGS)
	./$(EXE) suite 4
	./$(EXE) bench 13 1
	./$(EXE) bench 9 2
	./$(EXE) nnue-bench-pgo $(PGO_NNUE_EFF) 11 1
	./$(EXE) nnue-bench-search $(PGO_NNUE_EFF) 10 2
ifneq ($(PGO_NNUE_S1_EFF),$(PGO_NNUE_EFF))
	./$(EXE) nnue-bench-pgo $(PGO_NNUE_S1_EFF) 11 1
endif
	$(CXX) $(RELEASE) -fprofile-use -fprofile-correction $(SRCS) -o $(EXE) $(LDFLAGS)
ifeq ($(OS),Windows_NT)
	-cmd /c "del /Q *.gcda src\*.gcda 2>nul"
else
	-rm -f *.gcda src/*.gcda
endif

pgo-hce: $(SRCS) $(HDRS)
	$(CXX) $(RELEASE) -fprofile-generate -fprofile-update=prefer-atomic $(SRCS) -o $(EXE) $(LDFLAGS)
	./$(EXE) suite 4
	./$(EXE) bench 14 1
	./$(EXE) bench 12 2
	./$(EXE) eval-bench tests/eval_reference.txt 50
	$(CXX) $(RELEASE) -fprofile-use -fprofile-correction $(SRCS) -o $(EXE) $(LDFLAGS)
ifeq ($(OS),Windows_NT)
	-cmd /c "del /Q *.gcda src\*.gcda 2>nul"
else
	-rm -f *.gcda src/*.gcda
endif

cand: $(SRCS) $(HDRS)
	$(CXX) $(RELEASE) -DUSE_HCE_CANDIDATE $(SRCS) -o $(CAND_EXE) $(LDFLAGS)

pgo-cand: $(SRCS) $(HDRS)
	$(CXX) $(RELEASE) -DUSE_HCE_CANDIDATE -fprofile-generate -fprofile-update=prefer-atomic $(SRCS) -o $(CAND_EXE) $(LDFLAGS)
	./$(CAND_EXE) suite 4
	./$(CAND_EXE) bench 13 1
	./$(CAND_EXE) bench 9 2
	./$(CAND_EXE) nnue-bench-pgo $(PGO_NNUE_EFF) 11 1
	./$(CAND_EXE) nnue-bench-search $(PGO_NNUE_EFF) 10 2
ifneq ($(PGO_NNUE_S1_EFF),$(PGO_NNUE_EFF))
	./$(CAND_EXE) nnue-bench-pgo $(PGO_NNUE_S1_EFF) 11 1
endif
	$(CXX) $(RELEASE) -DUSE_HCE_CANDIDATE -fprofile-use -fprofile-correction $(SRCS) -o $(CAND_EXE) $(LDFLAGS)
ifeq ($(OS),Windows_NT)
	-cmd /c "del /Q *.gcda src\*.gcda 2>nul"
else
	-rm -f *.gcda src/*.gcda
endif

pgo-hce-cand: $(SRCS) $(HDRS)
	$(CXX) $(RELEASE) -DUSE_HCE_CANDIDATE -fprofile-generate -fprofile-update=prefer-atomic $(SRCS) -o $(CAND_EXE) $(LDFLAGS)
	./$(CAND_EXE) suite 4
	./$(CAND_EXE) bench 14 1
	./$(CAND_EXE) bench 12 2
	./$(CAND_EXE) eval-bench tests/eval_reference.txt 50
	$(CXX) $(RELEASE) -DUSE_HCE_CANDIDATE -fprofile-use -fprofile-correction $(SRCS) -o $(CAND_EXE) $(LDFLAGS)
ifeq ($(OS),Windows_NT)
	-cmd /c "del /Q *.gcda src\*.gcda 2>nul"
else
	-rm -f *.gcda src/*.gcda
endif

legacy: $(SRCS) $(HDRS)
	$(CXX) $(RELEASE) -DUSE_LEGACY_HCE $(SRCS) -o $(LEGACY_EXE) $(LDFLAGS)

pgo-legacy: $(SRCS) $(HDRS)
	$(CXX) $(RELEASE) -DUSE_LEGACY_HCE -fprofile-generate -fprofile-update=prefer-atomic $(SRCS) -o $(LEGACY_EXE) $(LDFLAGS)
	./$(LEGACY_EXE) suite 4
	./$(LEGACY_EXE) bench 13 1
	./$(LEGACY_EXE) bench 9 2
	$(CXX) $(RELEASE) -DUSE_LEGACY_HCE -fprofile-use -fprofile-correction $(SRCS) -o $(LEGACY_EXE) $(LDFLAGS)
ifeq ($(OS),Windows_NT)
	-cmd /c "del /Q *.gcda src\*.gcda 2>nul"
else
	-rm -f *.gcda src/*.gcda
endif

redesign: $(SRCS) $(HDRS)
	$(CXX) $(RELEASE) -DUSE_HCE_REDESIGN $(SRCS) -o $(REDESIGN_EXE) $(LDFLAGS)

pgo-redesign: $(SRCS) $(HDRS)
	$(CXX) $(RELEASE) -DUSE_HCE_REDESIGN -fprofile-generate -fprofile-update=prefer-atomic $(SRCS) -o $(REDESIGN_EXE) $(LDFLAGS)
	./$(REDESIGN_EXE) suite 4
	./$(REDESIGN_EXE) bench 13 1
	./$(REDESIGN_EXE) bench 9 2
	./$(REDESIGN_EXE) nnue-bench-pgo $(PGO_NNUE_EFF) 11 1
	./$(REDESIGN_EXE) nnue-bench-search $(PGO_NNUE_EFF) 10 2
ifneq ($(PGO_NNUE_S1_EFF),$(PGO_NNUE_EFF))
	./$(REDESIGN_EXE) nnue-bench-pgo $(PGO_NNUE_S1_EFF) 11 1
endif
	$(CXX) $(RELEASE) -DUSE_HCE_REDESIGN -fprofile-use -fprofile-correction $(SRCS) -o $(REDESIGN_EXE) $(LDFLAGS)
ifeq ($(OS),Windows_NT)
	-cmd /c "del /Q *.gcda src\*.gcda 2>nul"
else
	-rm -f *.gcda src/*.gcda
endif

pgo-hce-redesign: $(SRCS) $(HDRS)
	$(CXX) $(RELEASE) -DUSE_HCE_REDESIGN -fprofile-generate -fprofile-update=prefer-atomic $(SRCS) -o $(REDESIGN_EXE) $(LDFLAGS)
	./$(REDESIGN_EXE) suite 4
	./$(REDESIGN_EXE) bench 14 1
	./$(REDESIGN_EXE) bench 12 2
	./$(REDESIGN_EXE) eval-bench tests/eval_reference.txt 50
	$(CXX) $(RELEASE) -DUSE_HCE_REDESIGN -fprofile-use -fprofile-correction $(SRCS) -o $(REDESIGN_EXE) $(LDFLAGS)
ifeq ($(OS),Windows_NT)
	-cmd /c "del /Q *.gcda src\*.gcda 2>nul"
else
	-rm -f *.gcda src/*.gcda
endif

profile: $(SRCS) $(HDRS)
	$(CXX) $(COMMON) -O2 -g -pg -fno-omit-frame-pointer $(SRCS) -o chess_cpp_prof.exe $(LDFLAGS)

clean:
ifeq ($(OS),Windows_NT)
	-cmd /c "del /Q $(EXE) $(CAND_EXE) $(LEGACY_EXE) $(REDESIGN_EXE) chess_cpp_prof.exe gmon.out *.gcda src\*.gcda 2>nul"
else
	-rm -f $(EXE) $(CAND_EXE) $(LEGACY_EXE) $(REDESIGN_EXE) chess_cpp_prof.exe gmon.out *.gcda src/*.gcda
endif
