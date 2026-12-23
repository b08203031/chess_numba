// Polyglot binary opening book reader (port of chess_engine/classical/opening_book.py).
#pragma once
#include <cstdint>
#include <random>
#include <string>
#include <vector>

#include "move.h"
#include "position.h"

struct BookEntry {
    uint64_t key = 0;
    uint16_t move = 0;
    uint16_t weight = 0;
    uint32_t learn = 0;
};

class OpeningBook {
public:
    OpeningBook();

    bool load(const std::string& path);
    bool load_default(const std::string& exe_dir = "");
    void clear();
    bool loaded() const { return !entries_.empty(); }
    size_t size() const { return entries_.size(); }
    const std::string& loaded_path() const { return loaded_path_; }

    Move probe(Position& pos);

private:
    std::vector<BookEntry> entries_;
    std::string loaded_path_;
    std::mt19937_64 rng_;
};
