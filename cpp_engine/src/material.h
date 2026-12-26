// Material hash table (64-byte aligned) & SF11 polynomial material imbalance (port of material.py).
#pragma once
#include <cstddef>
#include <cstdint>
#include <memory>
#include <new>

constexpr size_t MATERIAL_TABLE_SIZE = 8192;
constexpr uint64_t MATERIAL_TABLE_MASK = MATERIAL_TABLE_SIZE - 1;

struct MaterialEntry {
    uint64_t key = ~0ULL;
    uint64_t ew_sig = 0;
    int32_t mg_val = 0, eg_val = 0;
    int32_t npm = 0, phase = 0;
};
static_assert(sizeof(MaterialEntry) == 32, "MaterialEntry should be 32 bytes");

struct MaterialTable {
    struct AlignedDeleter {
        void operator()(MaterialEntry* p) const noexcept {
            if (p) ::operator delete(p, std::align_val_t{64});
        }
    };
    std::unique_ptr<MaterialEntry[], AlignedDeleter> entries;
    MaterialTable() = default;
    void ensure_allocated() {
        if (entries) return;
        void* mem = ::operator new(MATERIAL_TABLE_SIZE * sizeof(MaterialEntry), std::align_val_t{64});
        MaterialEntry* raw = static_cast<MaterialEntry*>(mem);
        for (size_t i = 0; i < MATERIAL_TABLE_SIZE; ++i) new (&raw[i]) MaterialEntry();
        entries.reset(raw);
    }
    void clear() {
        if (!entries) return;
        for (size_t i = 0; i < MATERIAL_TABLE_SIZE; ++i) entries[i].key = ~0ULL;
    }
};

struct MaterialResult {
    int32_t mg_val, eg_val, npm, phase;
};

uint64_t compute_ew_sig(const int32_t* ew);

void compute_imbalance(int32_t c0, int32_t c1, int32_t c2, int32_t c3, int32_t c4,
                       int32_t c6, int32_t c7, int32_t c8, int32_t c9, int32_t c10,
                       const int32_t* ew, int32_t& mg_out, int32_t& eg_out);

MaterialResult probe_material_table_sig(int32_t c0, int32_t c1, int32_t c2, int32_t c3, int32_t c4,
                                        int32_t c6, int32_t c7, int32_t c8, int32_t c9, int32_t c10,
                                        const int32_t* ew, uint64_t ew_sig, MaterialTable& mt);

MaterialResult probe_material_table(int32_t c0, int32_t c1, int32_t c2, int32_t c3, int32_t c4,
                                    int32_t c6, int32_t c7, int32_t c8, int32_t c9, int32_t c10,
                                    const int32_t* ew, MaterialTable& mt);
