@echo off
rem Fallback build without make. Auto-detects C:\mingw_portable\mingw64\bin.
cd /d "%~dp0"
if exist "C:\mingw_portable\mingw64\bin\g++.exe" set "PATH=C:\mingw_portable\mingw64\bin;%PATH%"
g++ -std=c++17 -O3 -march=native -pthread -DNDEBUG -flto -flto-partition=one -Wa,-muse-unaligned-vector-move -Wall -Wextra -Wshadow src\main.cpp src\bitboard.cpp src\position.cpp src\movegen.cpp src\see.cpp src\pawns.cpp src\material.cpp src\endgame.cpp src\eval.cpp src\nnue.cpp src\tt.cpp src\heuristics.cpp src\search.cpp src\book.cpp src\match_worker.cpp src\uci.cpp -o chess_cpp.exe -static -pthread
if errorlevel 1 exit /b 1
echo Built chess_cpp.exe
