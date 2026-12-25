# Build with WinLibs portable MinGW-w64 (auto-detected at C:/mingw_portable/mingw64/bin)
# or any g++ on PATH (note: Strawberry Perl's D:\Perl\c\bin\g++.exe omits cc1plus.exe).
#   mingw32-make            optimized build (-O3 -march=native, PEXT if BMI2)
#   mingw32-make debug      -O1 -g with sanitizer-free asserts
#   mingw32-make pgo        profile-guided build (perft + search workload), typically +5-15%
#   mingw32-make ARCH=x86-64-v3   portable AVX2 build for other machines / Colab
ARCH ?= native
SRCS := src/main.cpp src/bitboard.cpp src/position.cpp src/movegen.cpp \
        src/see.cpp src/pawns.cpp src/material.cpp src/endgame.cpp src/eval.cpp src/nnue.cpp \
        src/tt.cpp src/heuristics.cpp src/search.cpp src/book.cpp src/match_worker.cpp src/uci.cpp
HDRS := $(wildcard src/*.h)

ifeq ($(OS),Windows_NT)
EXE := chess_cpp.exe
MINGW_PORTABLE := C:/mingw_portable/mingw64/bin
ifneq ($(wildcard $(MINGW_PORTABLE)/g++.exe),)
export PATH := $(MINGW_PORTABLE);$(PATH)
CXX := $(MINGW_PORTABLE)/g++.exe
else
CXX ?= g++
endif
PLAT_FLAGS :=
LDFLAGS := -static -pthread
else
EXE := chess_cpp
CXX ?= g++
PLAT_FLAGS := -fno-plt
LDFLAGS := -pthread
endif

COMMON := -std=c++17 -march=$(ARCH) -pthread -Wall -Wextra -Wshadow
RELEASE := $(COMMON) -O3 -DNDEBUG -flto -flto-partition=one $(PLAT_FLAGS)

.PHONY: all debug pgo profile clean

all: $(EXE)

$(EXE): $(SRCS) $(HDRS)
	$(CXX) $(RELEASE) $(SRCS) -o $(EXE) $(LDFLAGS)

debug: $(SRCS) $(HDRS)
	$(CXX) $(COMMON) -O1 -g $(SRCS) -o $(EXE) $(LDFLAGS)

pgo: $(SRCS) $(HDRS)
	$(CXX) $(RELEASE) -fprofile-generate $(SRCS) -o $(EXE) $(LDFLAGS)
	./$(EXE) suite 4
	./$(EXE) bench 11 1
	$(CXX) $(RELEASE) -fprofile-use -fprofile-correction $(SRCS) -o $(EXE) $(LDFLAGS)
ifeq ($(OS),Windows_NT)
	-cmd /c "del /Q *.gcda src\*.gcda 2>nul"
else
	-rm -f *.gcda src/*.gcda
endif

profile: $(SRCS) $(HDRS)
	$(CXX) $(COMMON) -O2 -g -pg -fno-omit-frame-pointer $(SRCS) -o chess_cpp_prof.exe $(LDFLAGS)

clean:
ifeq ($(OS),Windows_NT)
	-cmd /c "del /Q $(EXE) chess_cpp_prof.exe gmon.out *.gcda src\*.gcda 2>nul"
else
	-rm -f $(EXE) chess_cpp_prof.exe gmon.out *.gcda src/*.gcda
endif
