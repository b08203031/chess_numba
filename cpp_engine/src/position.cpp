#include "position.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <sstream>
#include <vector>

#include "bitboard.h"
#include "tables_generated.h"

uint64_t CUCKOO_KEYS[CUCKOO_TABLE_SIZE];
Move CUCKOO_MOVES[CUCKOO_TABLE_SIZE];

namespace {

using gen::CASTLING_RIGHTS_KEYS;
using gen::EN_PASSANT_FILE_KEYS;
using gen::PIECE_SQUARE_KEYS;
using gen::PST_PACKED;
using gen::SIDE_TO_MOVE_KEY;

alignas(64) uint8_t CASTLING_UPDATE[64];
Bitboard ADJACENT_SQ[64];

#ifdef HAS_HCE_V8_STRUCTURAL
alignas(64) uint8_t KPST_KSTATE[2][64];
alignas(64) uint64_t KPST_WK[8][12][64];
alignas(64) uint64_t KPST_BK[8][12][64];

void kpst_init() {
    std::memset(KPST_WK, 0, sizeof(KPST_WK));
    std::memset(KPST_BK, 0, sizeof(KPST_BK));
    for (int ksq = 0; ksq < 64; ++ksq) {
        const int kf = ksq & 7;
        const int flip = (kf >= 4) ? 0 : 7;
        const int flip_bit = flip ? 1 : 0;
#ifdef HAS_HCE_V11_KING_BUCKETS
        const int w_kr = ksq >> 3;
        const int w_kfm = kf ^ flip;
        const int w_kb = (w_kr <= 1) ? ((w_kfm >= 6) ? 0 : 1) : ((w_kr <= 3) ? 2 : 3);
        const int b_rel = ksq ^ 56;
        const int b_kr = b_rel >> 3;
        const int b_kfm = (b_rel & 7) ^ flip;
        const int b_kb = (b_kr <= 1) ? ((b_kfm >= 6) ? 0 : 1) : ((b_kr <= 3) ? 2 : 3);
        KPST_KSTATE[WHITE][ksq] = uint8_t((w_kb << 1) | flip_bit);
        KPST_KSTATE[BLACK][ksq] = uint8_t((b_kb << 1) | flip_bit);
#else
        const int kb = ((kf ^ flip) >= 5) ? 1 : 0;
        KPST_KSTATE[WHITE][ksq] = uint8_t((kb << 1) | flip_bit);
        KPST_KSTATE[BLACK][ksq] = uint8_t((kb << 1) | flip_bit);
#endif
    }
#ifdef HAS_HCE_V11_KING_BUCKETS
    constexpr int NUM_KB = 4;
#else
    constexpr int NUM_KB = 2;
#endif
    for (int kb = 0; kb < NUM_KB; ++kb) {
        for (int fb = 0; fb < 2; ++fb) {
            const int st = (kb << 1) | fb;
            const int flip = fb ? 7 : 0;
            for (int sq = 8; sq < 56; ++sq) {
#ifdef HAS_HCE_V11_KING_BUCKETS
                KPST_WK[st][0][sq] = gen::V11_OWN_KPST_P_SWAR[kb][(sq ^ flip) - 8];
                KPST_BK[st][0][sq] = gen::V11_ENE_KPST_P_SWAR[kb][(sq ^ flip) - 8];
#else
                KPST_WK[st][0][sq] = gen::V8_OWN_KPST_P_SWAR[kb][(sq ^ flip) - 8];
                KPST_BK[st][0][sq] = gen::V8_ENE_KPST_P_SWAR[kb][(sq ^ flip) - 8];
#endif
            }
            for (int pt = 0; pt < 4; ++pt) {
                for (int sq = 0; sq < 64; ++sq) {
#ifdef HAS_HCE_V11_KING_BUCKETS
                    KPST_WK[st][1 + pt][sq] = gen::V11_OWN_KPST_NP_SWAR[kb][pt][sq ^ flip];
                    KPST_BK[st][1 + pt][sq] = gen::V11_ENE_KPST_NP_SWAR[kb][pt][sq ^ flip];
#else
                    KPST_WK[st][1 + pt][sq] = gen::V8_OWN_KPST_NP_SWAR[pt][sq ^ flip];
                    KPST_BK[st][1 + pt][sq] = gen::V8_ENE_KPST_NP_SWAR[pt][sq ^ flip];
#endif
                }
            }
            for (int sq = 0; sq < 64; ++sq) {
#ifdef HAS_HCE_V11_KING_BUCKETS
                KPST_BK[st][5][sq] = gen::V11_KING_REL_K_SWAR[kb][sq ^ flip];
#else
                KPST_BK[st][5][sq] = gen::V8_KING_REL_K_SWAR[sq ^ flip];
#endif
            }
            for (int sq = 8; sq < 56; ++sq) {
                const int rsq = sq ^ 56;
#ifdef HAS_HCE_V11_KING_BUCKETS
                KPST_BK[st][6][sq] = uint64_t(0) - gen::V11_OWN_KPST_P_SWAR[kb][(rsq ^ flip) - 8];
                KPST_WK[st][6][sq] = uint64_t(0) - gen::V11_ENE_KPST_P_SWAR[kb][(rsq ^ flip) - 8];
#else
                KPST_BK[st][6][sq] = uint64_t(0) - gen::V8_OWN_KPST_P_SWAR[kb][(rsq ^ flip) - 8];
                KPST_WK[st][6][sq] = uint64_t(0) - gen::V8_ENE_KPST_P_SWAR[kb][(rsq ^ flip) - 8];
#endif
            }
            for (int pt = 0; pt < 4; ++pt) {
                for (int sq = 0; sq < 64; ++sq) {
                    const int rsq = sq ^ 56;
#ifdef HAS_HCE_V11_KING_BUCKETS
                    KPST_BK[st][7 + pt][sq] = uint64_t(0) - gen::V11_OWN_KPST_NP_SWAR[kb][pt][rsq ^ flip];
                    KPST_WK[st][7 + pt][sq] = uint64_t(0) - gen::V11_ENE_KPST_NP_SWAR[kb][pt][rsq ^ flip];
#else
                    KPST_BK[st][7 + pt][sq] = uint64_t(0) - gen::V8_OWN_KPST_NP_SWAR[pt][rsq ^ flip];
                    KPST_WK[st][7 + pt][sq] = uint64_t(0) - gen::V8_ENE_KPST_NP_SWAR[pt][rsq ^ flip];
#endif
                }
            }
            for (int sq = 0; sq < 64; ++sq) {
                const int rsq = sq ^ 56;
#ifdef HAS_HCE_V11_KING_BUCKETS
                KPST_WK[st][11][sq] = uint64_t(0) - gen::V11_KING_REL_K_SWAR[kb][rsq ^ flip];
#else
                KPST_WK[st][11][sq] = uint64_t(0) - gen::V8_KING_REL_K_SWAR[rsq ^ flip];
#endif
            }
        }
    }
}
#endif

inline void xor_hash_keys(int side, int pt, uint64_t diff, uint64_t& pawn_key, uint64_t& minor_key,
                          uint64_t* np_key) {
    const uint64_t is_p = uint64_t(pt == PAWN);
    const uint64_t is_m = uint64_t(uint32_t(pt - 1) <= 1u);
    pawn_key ^= diff & (uint64_t(0) - is_p);
    minor_key ^= diff & (uint64_t(0) - is_m);
    np_key[side] ^= diff & (is_p - 1ULL);
}

inline void castle_rook_squares(int side, bool kingside, int& r_from, int& r_to) {
    if (side == WHITE) {
        r_from = kingside ? 7 : 0;
        r_to = kingside ? 5 : 3;
    } else {
        r_from = kingside ? 63 : 56;
        r_to = kingside ? 61 : 59;
    }
}

}  // namespace

void zobrist_init() {
    static bool done = false;
    if (done) return;
    done = true;

    for (int sq = 0; sq < 64; ++sq) {
        CASTLING_UPDATE[sq] = 15;
        ADJACENT_SQ[sq] = 0;
        if ((sq & 7) > 0) ADJACENT_SQ[sq] |= sq_bb(sq - 1);
        if ((sq & 7) < 7) ADJACENT_SQ[sq] |= sq_bb(sq + 1);
    }
    CASTLING_UPDATE[0] -= WQ_CASTLE;
    CASTLING_UPDATE[4] -= WK_CASTLE | WQ_CASTLE;
    CASTLING_UPDATE[7] -= WK_CASTLE;
    CASTLING_UPDATE[56] -= BQ_CASTLE;
    CASTLING_UPDATE[60] -= BK_CASTLE | BQ_CASTLE;
    CASTLING_UPDATE[63] -= BK_CASTLE;

    // SF19 Cuckoo repetition tables (exact port of zobrist.py::_init_cuckoo_tables).
    std::memset(CUCKOO_KEYS, 0, sizeof(CUCKOO_KEYS));
    std::memset(CUCKOO_MOVES, 0, sizeof(CUCKOO_MOVES));
    int count = 0;
    for (int pc = 0; pc < 12; ++pc) {
        const int pt = pc % 6;
        if (pt == 0) continue;
        for (int s1 = 0; s1 < 64; ++s1) {
            const int r1 = s1 >> 3, f1 = s1 & 7;
            for (int s2 = s1 + 1; s2 < 64; ++s2) {
                const int r2 = s2 >> 3, f2 = s2 & 7;
                const int dr = std::abs(r1 - r2), df = std::abs(f1 - f2);
                bool ok = false;
                if (pt == 1) ok = (dr == 2 && df == 1) || (dr == 1 && df == 2);
                else if (pt == 2) ok = (dr == df);
                else if (pt == 3) ok = (dr == 0 || df == 0);
                else if (pt == 4) ok = (dr == df || dr == 0 || df == 0);
                else ok = (dr <= 1 && df <= 1);
                if (!ok) continue;

                Move move = Move(s1 | (s2 << 6));
                uint64_t key = PIECE_SQUARE_KEYS[pc][s1] ^ PIECE_SQUARE_KEYS[pc][s2] ^ SIDE_TO_MOVE_KEY;
                size_t idx = size_t(key & CUCKOO_TABLE_MASK);
                while (true) {
                    std::swap(CUCKOO_KEYS[idx], key);
                    std::swap(CUCKOO_MOVES[idx], move);
                    if (move == 0) break;
                    const size_t h1 = size_t(key & CUCKOO_TABLE_MASK);
                    idx = (idx == h1) ? size_t((key >> 16) & CUCKOO_TABLE_MASK) : h1;
                }
                ++count;
            }
        }
    }
    if (count != 3668) {
        std::fprintf(stderr, "Expected 3668 cuckoo entries, got %d\n", count);
        std::abort();
    }
#ifdef HAS_HCE_V8_STRUCTURAL
    kpst_init();
#endif
}

// ---------------------------------------------------------------------------
// FEN (fen_parser.py semantics, including castling/EP sanitisation)
// ---------------------------------------------------------------------------
bool Position::set_fen(const std::string& fen_str) {
    std::memset(this, 0, sizeof(*this));
    std::istringstream ss(fen_str);
    std::vector<std::string> parts;
    for (std::string tok; ss >> tok;) parts.push_back(tok);
    if (parts.size() < 2) return false;

    const std::string pieces_chars = "PNBRQKpnbrqk";
    int rank = 7, file = 0;
    for (char ch : parts[0]) {
        if (ch == '/') {
            --rank;
            file = 0;
        } else if (ch >= '1' && ch <= '8') {
            file += ch - '0';
        } else {
            size_t idx = pieces_chars.find(ch);
            if (idx == std::string::npos || rank < 0 || file > 7) return false;
            pieces[idx] |= sq_bb(rank * 8 + file);
            ++file;
        }
    }
    side = parts[1] == "w" ? WHITE : BLACK;

    auto has_piece = [&](int p, int sq) { return (pieces[p] >> sq) & 1ULL; };

    int raw_castle = 0;
    if (parts.size() > 2 && parts[2] != "-") {
        for (char ch : parts[2]) {
            if (ch == 'K') raw_castle |= WK_CASTLE;
            if (ch == 'Q') raw_castle |= WQ_CASTLE;
            if (ch == 'k') raw_castle |= BK_CASTLE;
            if (ch == 'q') raw_castle |= BQ_CASTLE;
        }
    }
    static const int REQ[4][5] = {{1, 5, 4, 3, 7}, {2, 5, 4, 3, 0}, {4, 11, 60, 9, 63}, {8, 11, 60, 9, 56}};
    castling = 0;
    for (const auto& r : REQ)
        if ((raw_castle & r[0]) && has_piece(r[1], r[2]) && has_piece(r[3], r[4])) castling |= r[0];

    Bitboard all = 0;
    for (int p = 0; p < 12; ++p) all |= pieces[p];

    ep = NO_SQ;
    if (parts.size() > 3 && parts[3] != "-" && parts[3].size() == 2) {
        int f = parts[3][0] - 'a', r = parts[3][1] - '1';
        if (f >= 0 && f < 8 && r >= 0 && r < 8) {
            int ep_idx = r * 8 + f;
            int exp_rank = side == WHITE ? 5 : 2;
            int step = side == WHITE ? -8 : 8;
            int pushed_p = side == WHITE ? 6 : 0;
            int cap_p = side == WHITE ? 0 : 6;
            int pawn_sq = ep_idx + step;
            bool has_cap = (f > 0 && has_piece(cap_p, pawn_sq - 1)) || (f < 7 && has_piece(cap_p, pawn_sq + 1));
            if (r == exp_rank && has_piece(pushed_p, pawn_sq) && !((all >> ep_idx) & 1) &&
                !((all >> (ep_idx - step)) & 1) && has_cap)
                ep = ep_idx;
        }
    }

    halfmove = 0;
    if (parts.size() > 4) {
        try {
            int hm = std::stoi(parts[4]);
            halfmove = hm < 0 ? 0 : (hm > 255 ? 255 : hm);
        } catch (...) {
        }
    }

    occ[WHITE] = pieces[0] | pieces[1] | pieces[2] | pieces[3] | pieces[4] | pieces[5];
    occ[BLACK] = pieces[6] | pieces[7] | pieces[8] | pieces[9] | pieces[10] | pieces[11];
    occ[2] = occ[WHITE] | occ[BLACK];
    if (occ[WHITE] & occ[BLACK]) return false;

    key = compute_hash();
    pawn_key = minor_key = np_key[0] = np_key[1] = psqt = 0;
    std::memset(mailbox, -1, sizeof(mailbox));
    for (int p = 0; p < 12; ++p) {
        int pt = p % 6, color = p < 6 ? WHITE : BLACK;
        for (Bitboard b = pieces[p]; b; b &= b - 1) {
            int sq = lsb(b);
            mailbox[sq] = int8_t(p);
            psqt += PST_PACKED[p][sq];
            xor_hash_keys(color, pt, PIECE_SQUARE_KEYS[p][sq], pawn_key, minor_key, np_key);
        }
    }
#ifdef HAS_HCE_V8_STRUCTURAL
    kpst = compute_kpst();
#endif
    return true;
}

#ifdef HAS_HCE_V8_STRUCTURAL
uint64_t Position::compute_kpst() const {
    if (!pieces[5] || !pieces[11]) return 0;
    const auto& wk = KPST_WK[KPST_KSTATE[WHITE][lsb(pieces[5])]];
    const auto& bk = KPST_BK[KPST_KSTATE[BLACK][lsb(pieces[11])]];
    uint64_t acc = 0;
    for (int p = 0; p < 12; ++p) {
        const uint64_t* wtp = wk[p];
        const uint64_t* btp = bk[p];
        for (Bitboard b = pieces[p]; b; b &= b - 1) {
            const int sq = lsb(b);
            acc += wtp[sq] + btp[sq];
        }
    }
    return acc;
}
#endif

std::string Position::fen() const {
    const char* pc = "PNBRQKpnbrqk";
    std::string s;
    for (int r = 7; r >= 0; --r) {
        int empty = 0;
        for (int f = 0; f < 8; ++f) {
            int p = mailbox[r * 8 + f];
            if (p < 0) {
                ++empty;
                continue;
            }
            if (empty) s += char('0' + empty), empty = 0;
            s += pc[p];
        }
        if (empty) s += char('0' + empty);
        if (r) s += '/';
    }
    s += side == WHITE ? " w " : " b ";
    std::string c;
    if (castling & WK_CASTLE) c += 'K';
    if (castling & WQ_CASTLE) c += 'Q';
    if (castling & BK_CASTLE) c += 'k';
    if (castling & BQ_CASTLE) c += 'q';
    s += c.empty() ? "-" : c;
    s += ' ';
    s += ep == NO_SQ ? "-" : square_name(ep);
    s += ' ' + std::to_string(halfmove) + " 1";
    return s;
}

// compute_initial_hash (Polyglot-compatible; EP key only if capturable, STM key when WHITE).
uint64_t Position::compute_hash() const {
    uint64_t k = 0;
    for (int p = 0; p < 12; ++p)
        for (Bitboard b = pieces[p]; b; b &= b - 1) k ^= PIECE_SQUARE_KEYS[p][lsb(b)];
    k ^= CASTLING_RIGHTS_KEYS[castling];
    if (ep != NO_SQ) {
        int ep_file = ep & 7, ep_rank = ep >> 3;
        if ((side == WHITE && ep_rank == 5) || (side == BLACK && ep_rank == 2)) {
            int pawn_sq = side == WHITE ? ep - 8 : ep + 8;
            Bitboard our_pawns = side == WHITE ? pieces[0] : pieces[6];
            Bitboard adj = 0;
            if (ep_file > 0) adj |= sq_bb(pawn_sq - 1);
            if (ep_file < 7) adj |= sq_bb(pawn_sq + 1);
            if (our_pawns & adj) k ^= EN_PASSANT_FILE_KEYS[ep_file];
        }
    }
    if (side == WHITE) k ^= SIDE_TO_MOVE_KEY;
    return k;
}

// ---------------------------------------------------------------------------
// make / unmake (board_operations.make_move_undo_raw / unmake_move_undo_raw)
// ---------------------------------------------------------------------------
template <bool UPDATE_PSQT>
MoveResult Position::make_move(Move m, UndoEntry& u) {
    const int us = side, them = us ^ 1;
    u.key = key;
    u.pawn_key = pawn_key;
    u.minor_key = minor_key;
    u.np_key_w = np_key[WHITE];
    u.np_key_b = np_key[BLACK];
    if constexpr (UPDATE_PSQT) u.psqt = psqt;
#ifdef HAS_HCE_V8_STRUCTURAL
    const uint64_t (*kp_w)[64] = nullptr;
    const uint64_t (*kp_b)[64] = nullptr;
    if constexpr (UPDATE_PSQT) {
        u.kpst = kpst;
        kp_w = KPST_WK[KPST_KSTATE[WHITE][lsb(pieces[5])]];
        kp_b = KPST_BK[KPST_KSTATE[BLACK][lsb(pieces[11])]];
    }
#endif
    u.halfmove = halfmove;
    u.castling = uint8_t(castling);
    u.ep = uint8_t(ep);

    const int from = move_from(m), to = move_to(m), flag = move_flag(m);
    const int moving_idx = mailbox[from];
    const int moving_pt = moving_idx - 6 * us;
    const int cap_idx = mailbox[to];
    int captured_pt = -1;

    const Bitboard from_bit = sq_bb(from), to_bit = sq_bb(to), mask = from_bit | to_bit;
    const uint64_t zdiff = PIECE_SQUARE_KEYS[moving_idx][from] ^ PIECE_SQUARE_KEYS[moving_idx][to];
    key ^= zdiff;
    pieces[moving_idx] ^= mask;
    occ[us] ^= mask;
    occ[2] ^= from_bit;
    mailbox[from] = -1;
    mailbox[to] = int8_t(moving_idx);
    if constexpr (UPDATE_PSQT) {
        psqt = psqt - PST_PACKED[moving_idx][from] + PST_PACKED[moving_idx][to];
#ifdef HAS_HCE_V8_STRUCTURAL
        kpst += (kp_w[moving_idx][to] - kp_w[moving_idx][from]) +
                (kp_b[moving_idx][to] - kp_b[moving_idx][from]);
#endif
    }
    xor_hash_keys(us, moving_pt, zdiff, pawn_key, minor_key, np_key);

    bool is_capture = false;
    if (cap_idx >= 0) {
        is_capture = true;
        captured_pt = cap_idx - 6 * them;
        const uint64_t ck = PIECE_SQUARE_KEYS[cap_idx][to];
        pieces[cap_idx] &= ~to_bit;
        occ[them] &= ~to_bit;
        key ^= ck;
        if constexpr (UPDATE_PSQT) {
            psqt -= PST_PACKED[cap_idx][to];
#ifdef HAS_HCE_V8_STRUCTURAL
            kpst -= kp_w[cap_idx][to] + kp_b[cap_idx][to];
#endif
        }
        xor_hash_keys(them, captured_pt, ck, pawn_key, minor_key, np_key);
    } else {
        occ[2] ^= to_bit;
    }

    if (__builtin_expect(flag != FLAG_NORMAL, 0)) {
        if (flag == FLAG_PROMOTION) {
            const int promo_pt = move_promo(m) + 1;
            const int promo_idx = us * 6 + promo_pt;
            pieces[moving_idx] ^= to_bit;
            pieces[promo_idx] |= to_bit;
            mailbox[to] = int8_t(promo_idx);
            const uint64_t from_k = PIECE_SQUARE_KEYS[moving_idx][to];
            const uint64_t promo_k = PIECE_SQUARE_KEYS[promo_idx][to];
            key ^= from_k ^ promo_k;
            if constexpr (UPDATE_PSQT) {
                psqt = psqt - PST_PACKED[moving_idx][to] + PST_PACKED[promo_idx][to];
#ifdef HAS_HCE_V8_STRUCTURAL
                kpst += (kp_w[promo_idx][to] - kp_w[moving_idx][to]) +
                        (kp_b[promo_idx][to] - kp_b[moving_idx][to]);
#endif
            }
            pawn_key ^= from_k;
            xor_hash_keys(us, promo_pt, promo_k, pawn_key, minor_key, np_key);
        } else if (flag == FLAG_EN_PASSANT) {
            is_capture = true;
            captured_pt = PAWN;
            const int cap_pawn_idx = them * 6 + PAWN;
            const int cap_sq = to + (us == BLACK ? 8 : -8);
            const Bitboard cap_mask = sq_bb(cap_sq);
            pieces[cap_pawn_idx] &= ~cap_mask;
            occ[them] &= ~cap_mask;
            occ[2] ^= cap_mask;
            mailbox[cap_sq] = -1;
            const uint64_t ep_k = PIECE_SQUARE_KEYS[cap_pawn_idx][cap_sq];
            key ^= ep_k;
            pawn_key ^= ep_k;
            if constexpr (UPDATE_PSQT) {
                psqt -= PST_PACKED[cap_pawn_idx][cap_sq];
#ifdef HAS_HCE_V8_STRUCTURAL
                kpst -= kp_w[cap_pawn_idx][cap_sq] + kp_b[cap_pawn_idx][cap_sq];
#endif
            }
        } else {  // FLAG_CASTLING
            int r_from, r_to;
            castle_rook_squares(us, to > from, r_from, r_to);
            const int r_idx = us * 6 + ROOK;
            const Bitboard r_mask = sq_bb(r_from) | sq_bb(r_to);
            const uint64_t r_zdiff = PIECE_SQUARE_KEYS[r_idx][r_from] ^ PIECE_SQUARE_KEYS[r_idx][r_to];
            pieces[r_idx] ^= r_mask;
            occ[us] ^= r_mask;
            occ[2] ^= r_mask;
            mailbox[r_from] = -1;
            mailbox[r_to] = int8_t(r_idx);
            key ^= r_zdiff;
            if constexpr (UPDATE_PSQT) psqt = psqt - PST_PACKED[r_idx][r_from] + PST_PACKED[r_idx][r_to];
            xor_hash_keys(us, ROOK, r_zdiff, pawn_key, minor_key, np_key);
        }
    }

#ifdef HAS_HCE_V8_STRUCTURAL
    if constexpr (UPDATE_PSQT) {
        if (__builtin_expect(moving_pt == KING && (KPST_KSTATE[us][from] != KPST_KSTATE[us][to] || flag == FLAG_CASTLING), 0)) {
            kpst = compute_kpst();
        }
    }
#endif

    if (castling) {
        const int new_castle = castling & CASTLING_UPDATE[from] & CASTLING_UPDATE[to];
        if (new_castle != castling) {
            key ^= CASTLING_RIGHTS_KEYS[castling] ^ CASTLING_RIGHTS_KEYS[new_castle];
            castling = new_castle;
        }
    }

    if (__builtin_expect(ep != NO_SQ, 0)) {
        key ^= EN_PASSANT_FILE_KEYS[ep & 7];
        ep = NO_SQ;
    }
    if (__builtin_expect(moving_pt == PAWN && ((from ^ to) == 16), 0)) {
        if (pieces[them * 6] & ADJACENT_SQ[to]) {
            ep = (from + to) >> 1;
            key ^= EN_PASSANT_FILE_KEYS[ep & 7];
        }
    }

    key ^= SIDE_TO_MOVE_KEY;
    side = int8_t(them);
    halfmove = int16_t((moving_pt == PAWN || is_capture) ? 0 : halfmove + 1);

    u.moving_pt = int8_t(moving_pt);
    u.captured_pt = int8_t(captured_pt);
    return {int8_t(moving_pt), int8_t(captured_pt)};
}

template <bool UPDATE_PSQT>
void Position::unmake_move(Move m, const UndoEntry& u) {
    const int us = side ^ 1, opp = side;
    const int from = move_from(m), to = move_to(m), flag = move_flag(m);
    const Bitboard from_bit = sq_bb(from), to_bit = sq_bb(to), mask = from_bit | to_bit;
    const int captured_pt = u.captured_pt;

    if (__builtin_expect(flag == FLAG_NORMAL, 1)) {
        const int moving_idx = us * 6 + u.moving_pt;
        pieces[moving_idx] ^= mask;
        occ[us] ^= mask;
        occ[2] ^= mask;
        mailbox[from] = int8_t(moving_idx);
        mailbox[to] = -1;
        if (captured_pt != -1) {
            const int cap_idx = opp * 6 + captured_pt;
            pieces[cap_idx] |= to_bit;
            occ[opp] |= to_bit;
            occ[2] ^= to_bit;
            mailbox[to] = int8_t(cap_idx);
        }
    } else if (flag == FLAG_PROMOTION) {
        const int pawn_idx = us * 6 + PAWN;
        const int promo_idx = us * 6 + move_promo(m) + 1;
        pieces[promo_idx] &= ~to_bit;
        pieces[pawn_idx] |= from_bit;
        occ[us] ^= mask;
        occ[2] ^= captured_pt != -1 ? from_bit : mask;
        mailbox[from] = int8_t(pawn_idx);
        mailbox[to] = -1;
        if (captured_pt != -1) {
            const int cap_idx = opp * 6 + captured_pt;
            pieces[cap_idx] |= to_bit;
            occ[opp] |= to_bit;
            mailbox[to] = int8_t(cap_idx);
        }
    } else {
        const int moving_idx = us * 6 + u.moving_pt;
        pieces[moving_idx] ^= mask;
        occ[us] ^= mask;
        occ[2] ^= mask;
        mailbox[from] = int8_t(moving_idx);
        mailbox[to] = -1;
        if (flag == FLAG_EN_PASSANT) {
            const int cap_pawn_idx = opp * 6 + PAWN;
            const int cap_sq = to + (us == BLACK ? 8 : -8);
            const Bitboard cap_mask = sq_bb(cap_sq);
            pieces[cap_pawn_idx] |= cap_mask;
            occ[opp] |= cap_mask;
            occ[2] ^= cap_mask;
            mailbox[cap_sq] = int8_t(cap_pawn_idx);
        } else {  // FLAG_CASTLING
            int r_from, r_to;
            castle_rook_squares(us, to > from, r_from, r_to);
            const int r_idx = us * 6 + ROOK;
            const Bitboard r_mask = sq_bb(r_from) | sq_bb(r_to);
            pieces[r_idx] ^= r_mask;
            occ[us] ^= r_mask;
            occ[2] ^= r_mask;
            mailbox[r_to] = -1;
            mailbox[r_from] = int8_t(r_idx);
        }
    }

    side = int8_t(us);
    castling = u.castling;
    ep = u.ep;
    halfmove = int16_t(u.halfmove);
    key = u.key;
    pawn_key = u.pawn_key;
    minor_key = u.minor_key;
    np_key[WHITE] = u.np_key_w;
    np_key[BLACK] = u.np_key_b;
    if constexpr (UPDATE_PSQT) {
        psqt = u.psqt;
#ifdef HAS_HCE_V8_STRUCTURAL
        kpst = u.kpst;
#endif
    }
}

template MoveResult Position::make_move<true>(Move, UndoEntry&);
template MoveResult Position::make_move<false>(Move, UndoEntry&);
template void Position::unmake_move<true>(Move, const UndoEntry&);
template void Position::unmake_move<false>(Move, const UndoEntry&);

// make_null_move: toggle side, clear EP, keep halfmove clock (Python semantics).
void Position::make_null(UndoEntry& u) {
    u.key = key;
    u.ep = uint8_t(ep);
    if (ep != NO_SQ) key ^= EN_PASSANT_FILE_KEYS[ep & 7];
    key ^= SIDE_TO_MOVE_KEY;
    side ^= 1;
    ep = NO_SQ;
}

void Position::unmake_null(const UndoEntry& u) {
    side ^= 1;
    ep = u.ep;
    key = u.key;
}

void Position::pack_game_state(uint64_t out[18]) const {
    out[0] = uint64_t(side);
    out[1] = uint64_t(castling);
    out[2] = uint64_t(ep);
    out[3] = uint64_t(halfmove);
    out[4] = key;
    out[5] = pawn_key;
    out[6] = minor_key;
    out[7] = np_key[WHITE];
    out[8] = np_key[BLACK];
    out[9] = psqt;
    for (int i = 10; i < 18; ++i) out[i] = 0;
    for (int sq = 0; sq < 64; ++sq) out[10 + sq / 8] |= uint64_t(uint8_t(mailbox[sq])) << (8 * (sq % 8));
}

std::string Position::verify_incremental() const {
    Bitboard w = 0, b = 0;
    for (int p = 0; p < 6; ++p) w |= pieces[p];
    for (int p = 6; p < 12; ++p) b |= pieces[p];
    if (w != occ[WHITE] || b != occ[BLACK] || (w | b) != occ[2] || (w & b)) return "occupancy";
    uint64_t pk = 0, mk = 0, npk[2] = {0, 0}, ps = 0;
    for (int sq = 0; sq < 64; ++sq) {
        int p = -1;
        for (int i = 0; i < 12; ++i)
            if (pieces[i] & sq_bb(sq)) p = i;
        if (p != mailbox[sq]) return "mailbox";
        if (p >= 0) {
            ps += PST_PACKED[p][sq];
            xor_hash_keys(p < 6 ? WHITE : BLACK, p % 6, PIECE_SQUARE_KEYS[p][sq], pk, mk, npk);
        }
    }
    if (compute_hash() != key) return "zobrist";
    if (pk != pawn_key) return "pawn_key";
    if (mk != minor_key) return "minor_key";
    if (npk[0] != np_key[0] || npk[1] != np_key[1]) return "non_pawn_key";
    if (ps != psqt) return "psqt";
#ifdef HAS_HCE_V8_STRUCTURAL
    if (compute_kpst() != kpst) return "kpst";
#endif
    return "";
}
