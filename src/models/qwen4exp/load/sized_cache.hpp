// src/models/qwen4exp/load/sized_cache.hpp - the profile-sized expert cache the start opens (cache_size's second
// pass): the uniform sizing's budget re-spent on the ranked profile's real blob sizes, and the slots that still
// hold experts at the whole context once the elastic KV's tail has taken its share back. Free of CUDA, so the dry
// run (memory_plan) and a CPU test size the same cache the start does.
#pragma once

#include "basalt/core/exact_slots.hpp"

#include <cstdint>
#include <vector>

namespace basalt::models::qwen4exp {

/// The cache the start opens from the ranked profile's blobs: `slots` allocated, `full` of them holding experts
/// at the whole context, `bytes` of VRAM all told (each blob padded to its 256-byte stride).
struct SizedCache {
    int64_t slots = 0;
    int64_t full = 0;
    uint64_t bytes = 0;
};

/// `budget`: what the uniform sizing granted (its slots times the largest blob's stride); `free_room`: the card's
/// spendable room beside the reserve; `tail_bytes`: the elastic KV's unbacked bytes the cache lends back at the
/// whole context. The sized count is never more than the ranked list holds: the profile ranks every pair.
inline SizedCache sized_cache(const std::vector<int64_t>& ranked_blobs, uint64_t budget, uint64_t free_room,
                              uint64_t tail_bytes) {
    SizedCache r;
    const uint64_t cap = budget < free_room ? budget : free_room;
    r.slots = core::blobs_within(ranked_blobs, cap);
    for (int64_t i = 0; i < r.slots; ++i)
        r.bytes += ((uint64_t) ranked_blobs[(size_t) i] + 255) / 256 * 256;
    // the tail takes the cache's last slots back at the whole context (cache_size's kv_tail_slots): the slots
    // that fit beside it are the ones still holding experts
    const uint64_t keep = r.bytes > tail_bytes ? r.bytes - tail_bytes : 0;
    uint64_t used = 0;
    for (int64_t i = 0; i < r.slots; ++i) {
        const uint64_t padded = ((uint64_t) ranked_blobs[(size_t) i] + 255) / 256 * 256;
        if (used + padded > keep) break;
        used += padded;
        ++r.full;
    }
    return r;
}

}  // namespace basalt::models::qwen4exp
