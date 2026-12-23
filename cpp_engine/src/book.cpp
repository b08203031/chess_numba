#include "book.h"

#include <algorithm>
#include <fstream>

#include "movegen.h"

namespace {

inline uint64_t read_be64(const uint8_t* p) {
    return (uint64_t(p[0]) << 56) | (uint64_t(p[1]) << 48) | (uint64_t(p[2]) << 40) |
           (uint64_t(p[3]) << 32) | (uint64_t(p[4]) << 24) | (uint64_t(p[5]) << 16) |
           (uint64_t(p[6]) << 8) | uint64_t(p[7]);
}

inline uint16_t read_be16(const uint8_t* p) {
    return uint16_t((uint16_t(p[0]) << 8) | uint16_t(p[1]));
}

inline uint32_t read_be32(const uint8_t* p) {
    return (uint32_t(p[0]) << 24) | (uint32_t(p[1]) << 16) | (uint32_t(p[2]) << 8) | uint32_t(p[3]);
}

Move decode_polyglot_move(uint16_t poly_move, const Position& pos) {
    const int to_file = poly_move & 7;
    const int to_rank = (poly_move >> 3) & 7;
    const int from_file = (poly_move >> 6) & 7;
    const int from_rank = (poly_move >> 9) & 7;
    const int promo_poly = (poly_move >> 12) & 7;

    const int from_sq = from_rank * 8 + from_file;
    int to_sq = to_rank * 8 + to_file;
    int promo = 0;
    int flag = FLAG_NORMAL;

    if (promo_poly > 0 && promo_poly <= 4) {
        flag = FLAG_PROMOTION;
        promo = promo_poly - 1;  // Polyglot 1..4 -> PROMO_KNIGHT..PROMO_QUEEN
    } else {
        const int pc = pos.mailbox[from_sq];
        if (pc == 5 || pc == 11) {
            if (from_sq == 4 && to_sq == 7) { to_sq = 6; flag = FLAG_CASTLING; }
            else if (from_sq == 4 && to_sq == 0) { to_sq = 2; flag = FLAG_CASTLING; }
            else if (from_sq == 60 && to_sq == 63) { to_sq = 62; flag = FLAG_CASTLING; }
            else if (from_sq == 60 && to_sq == 56) { to_sq = 58; flag = FLAG_CASTLING; }
        } else if ((pc == 0 || pc == 6) && from_file != to_file && pos.mailbox[to_sq] == -1) {
            flag = FLAG_EN_PASSANT;
        }
    }
    return encode_move(from_sq, to_sq, promo, flag);
}

}  // namespace

OpeningBook::OpeningBook() {
    std::random_device rd;
    rng_.seed((uint64_t(rd()) << 32) ^ uint64_t(rd()));
}

void OpeningBook::clear() {
    entries_.clear();
    loaded_path_.clear();
}

bool OpeningBook::load(const std::string& path) {
    if (path.empty()) return false;
    std::ifstream in(path, std::ios::binary | std::ios::ate);
    if (!in) return false;
    const std::streamoff sz = in.tellg();
    if (sz < 16) return false;
    in.seekg(0, std::ios::beg);

    const size_t count = size_t(sz) / 16;
    std::vector<uint8_t> raw(count * 16);
    if (!in.read(reinterpret_cast<char*>(raw.data()), std::streamsize(raw.size()))) return false;

    std::vector<BookEntry> loaded;
    loaded.reserve(count);
    bool sorted = true;
    uint64_t prev_key = 0;
    for (size_t i = 0; i < count; ++i) {
        const uint8_t* p = raw.data() + i * 16;
        BookEntry e;
        e.key = read_be64(p);
        e.move = read_be16(p + 8);
        e.weight = read_be16(p + 10);
        e.learn = read_be32(p + 12);
        if (i > 0 && e.key < prev_key) sorted = false;
        prev_key = e.key;
        loaded.push_back(e);
    }
    if (!sorted) {
        std::stable_sort(loaded.begin(), loaded.end(),
                         [](const BookEntry& a, const BookEntry& b) { return a.key < b.key; });
    }
    entries_ = std::move(loaded);
    loaded_path_ = path;
    return !entries_.empty();
}

bool OpeningBook::load_default(const std::string& exe_dir) {
    std::vector<std::string> candidates;
    if (!exe_dir.empty()) {
        candidates.push_back(exe_dir + "/polyglot.bin");
        candidates.push_back(exe_dir + "/data/polyglot.bin");
        candidates.push_back(exe_dir + "/../chess_engine/polyglot.bin");
    }
    candidates.push_back("polyglot.bin");
    candidates.push_back("data/polyglot.bin");
    candidates.push_back("../chess_engine/polyglot.bin");
    candidates.push_back("../chess_numba/chess_numba/chess_engine/polyglot.bin");
    for (const auto& c : candidates) {
        if (load(c)) return true;
    }
    return false;
}

Move OpeningBook::probe(Position& pos) {
    if (entries_.empty()) return 0;
    const uint64_t key = pos.key;
    auto it = std::lower_bound(entries_.begin(), entries_.end(), key,
                               [](const BookEntry& e, uint64_t k) { return e.key < k; });
    if (it == entries_.end() || it->key != key) return 0;

    Move legal[MAX_MOVES];
    const int n_legal = generate_legal(pos, legal);
    if (n_legal <= 0) return 0;

    std::vector<Move> cands;
    std::vector<uint64_t> weights;
    uint64_t total_w = 0;
    for (; it != entries_.end() && it->key == key; ++it) {
        const Move mv = decode_polyglot_move(it->move, pos);
        bool ok = false;
        for (int i = 0; i < n_legal; ++i) {
            if (legal[i] == mv) { ok = true; break; }
        }
        if (!ok) continue;
        const uint64_t w = std::max<uint64_t>(1, uint64_t(it->weight));
        cands.push_back(mv);
        weights.push_back(w);
        total_w += w;
    }
    if (cands.empty()) return 0;
    if (cands.size() == 1) return cands[0];

    std::uniform_int_distribution<uint64_t> dist(0, total_w - 1);
    uint64_t r = dist(rng_);
    for (size_t i = 0; i < cands.size(); ++i) {
        if (r < weights[i]) return cands[i];
        r -= weights[i];
    }
    return cands.back();
}
