// Native C++17 AVX2/Scalar SCReLU NNUE loader, lazy accumulator, and forward pass
// (0-cp bit-exact port of chess_engine/nnue/nnue_net.py & evaluation.py).
#pragma once
#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <new>
#include <string>

#include "eval.h"
#include "move.h"
#include "position.h"
#include "types.h"

constexpr uint32_t NNUE_FORMAT_VERSION = 1;
constexpr size_t NNUE_HEADER_SIZE = 128;
constexpr uint32_t NNUE_FLAG_HORIZONTAL_MIRROR = 1;
constexpr int MAX_NNUE_HL = 1024;
constexpr int DEFAULT_NNUE_HL = 256;
constexpr int DEFAULT_NNUE_OB = 8;
constexpr int DEFAULT_NNUE_QA = 255;
constexpr int DEFAULT_NNUE_QB = 64;
constexpr int DEFAULT_NNUE_SCALE = 400;

constexpr int16_t NNUE_DIRTY_NULL_FLAG = 4;

template <typename T>
struct NnueAlignedDeleter {
    void operator()(T* p) const noexcept {
        if (p) ::operator delete(p, std::align_val_t{64});
    }
};

template <typename T>
inline std::unique_ptr<T[], NnueAlignedDeleter<T>> make_nnue_aligned_array(size_t count) {
    void* mem = ::operator new(count * sizeof(T), std::align_val_t{64});
    return std::unique_ptr<T[], NnueAlignedDeleter<T>>(static_cast<T*>(mem));
}

struct NnueNetwork {
    uint32_t version = NNUE_FORMAT_VERSION;
    int input_buckets = 1;
    int hidden_size = DEFAULT_NNUE_HL;
    int output_buckets = DEFAULT_NNUE_OB;
    int qa = DEFAULT_NNUE_QA;
    int qb = DEFAULT_NNUE_QB;
    int scale = DEFAULT_NNUE_SCALE;
    uint32_t flags = 0;
    std::array<uint8_t, 32> layout32{};
    std::array<uint8_t, 64> kb_map64{};
    std::array<uint8_t, 32> sha256{};
    std::unique_ptr<int16_t[], NnueAlignedDeleter<int16_t>> l0w;
    std::unique_ptr<int16_t[], NnueAlignedDeleter<int16_t>> l0b;
    std::unique_ptr<int16_t[], NnueAlignedDeleter<int16_t>> l1w;
    std::unique_ptr<int16_t[], NnueAlignedDeleter<int16_t>> l1b;
    bool l1w_fits_madd16 = false;
    bool is_fallback = false;
    std::string source_path;

    std::string summary() const;
    std::string sha256_hex() const;
};

struct NnueDirtyEntry {
    int16_t n_rem = 0;
    int16_t n_add = 0;
    int16_t rem0 = 0;
    int16_t rem1 = 0;
    int16_t add0 = 0;
    int16_t add1 = 0;
    int16_t kflags = 0;
    int16_t pad = 0;
};
static_assert(sizeof(NnueDirtyEntry) == 16, "NnueDirtyEntry must be 16 bytes");

struct alignas(64) NnueState {
    std::shared_ptr<const NnueNetwork> net;
    std::unique_ptr<int16_t[], NnueAlignedDeleter<int16_t>> acc;  // [(MAX_PLY + 4) * 2 * MAX_NNUE_HL]
    uint8_t valid[MAX_PLY + 4] = {};
    NnueDirtyEntry dirty[MAX_PLY + 4] = {};

    explicit NnueState(std::shared_ptr<const NnueNetwork> network = nullptr);

    void set_network(std::shared_ptr<const NnueNetwork> network);
    void invalidate_all();

    void init_root(const Position& pos);
    void refresh_perspective(const Position& pos, int ply, int persp);
    void ensure_accumulators(const Position& pos, int ply);

    [[gnu::noinline]] void record_move_dirty(const Position& pos, Move m, MoveResult mr, int ply);

    inline void record_null_dirty(int ply) {
        NnueDirtyEntry& d = dirty[ply + 1];
        d.n_rem = 0;
        d.n_add = 0;
        d.kflags = NNUE_DIRTY_NULL_FLAG;
        valid[ply + 1] = 0;
    }
};

// Built-in self-contained FIPS 180-4 SHA-256.
void sha256_bytes(const uint8_t* data, size_t len, uint8_t out[32]);

// Load & validate CNNNUE01 binary file, create built-in fallback, or resolve default path.
std::shared_ptr<NnueNetwork> load_nnue_network(const std::string& path, std::string& err_out);
std::shared_ptr<NnueNetwork> create_fallback_network(int hidden_size = DEFAULT_NNUE_HL,
                                                     int output_buckets = DEFAULT_NNUE_OB);
std::string resolve_default_nnue_path();

// Compile-time SIMD backend name ("AVX2" or "Scalar").
const char* nnue_simd_mode();

// Raw quantized SCReLU forward (before specialized endgame & rule50 damping), stm-relative cp.
int32_t nnue_forward(const Position& pos, int ply, NnueState& state);

// Full NNUE evaluation: specialized endgame short-circuit + nnue_forward + rule50 damping + clamp.
[[gnu::noinline]] EvalResult evaluate_nnue(const Position& pos, int ply,
                                           const EvalContext& eval_ctx, NnueState& state);
