// Copyright 2026 MTPLX Contributors
// SPDX-License-Identifier: Apache-2.0
//
// Native C++ Dual-Tier NVMe Expert Streamer (ExpertSsdStore).
// Streams 16 KiB-aligned single-extent routed MoE expert records directly from
// NVMe via pooled F_NOCACHE pread workers into fixed per-layer RAM slabs,
// bypassing macOS unified page-cache double-buffering so RSS stays strictly
// bounded inside a 36-40 GiB budget (e.g., Qwen3.8-Flash-Next 125B on 64 GB Mac).
//
// Supports:
//   - Mode B (Lossless Exact 4-bit): ensure_experts(..., hobbit_min_weight=0.0)
//     and bulk_prefetch_async(layer_to_experts) driven by RAM-shadow drafting.
//   - Mode A (HOBBIT Opt-In S-Mode): ensure_experts(..., hobbit_min_weight>0.0)
//     fetches only cold misses with router weight >= threshold; low-weight cold
//     misses return slot = -1 so the GPU evaluates them from the in-RAM shadow.
#pragma once

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace mtplx_engine {

struct ExpertBlobHeader {
  char magic[8];               // "MTPLXEX1"
  uint32_t version;            // 1
  uint32_t num_layers;
  uint32_t num_experts;
  uint32_t record_bytes;       // exact payload bytes per expert
  uint32_t record_stride;      // 16 KiB-aligned stride on disk (>= record_bytes)
  uint32_t header_bytes;       // 16 KiB-aligned offset of record 0
  uint64_t reserved[4];
};

static_assert(sizeof(ExpertBlobHeader) == 64, "ExpertBlobHeader must stay 64 bytes");

struct ExpertEnsureResult {
  std::vector<int32_t> slots;       // slot >= 0 (hot 4-bit slab) or -1 (use RAM shadow)
  uint32_t hits = 0;
  uint32_t misses_fetched = 0;
  uint32_t misses_shadowed = 0;     // HOBBIT low-weight cold misses kept on RAM shadow
  uint64_t io_bytes = 0;
  uint64_t io_ns = 0;
};

struct ExpertSsdStats {
  uint32_t num_layers = 0;
  uint32_t num_experts = 0;
  uint32_t hot_slots_per_layer = 0;
  uint32_t record_bytes = 0;
  uint32_t record_stride = 0;
  uint64_t slab_bytes_total = 0;
  uint64_t total_hits = 0;
  uint64_t total_misses_fetched = 0;
  uint64_t total_misses_shadowed = 0;
  uint64_t total_prefetch_fetches = 0;
  uint64_t total_io_bytes = 0;
  uint64_t total_io_ns = 0;
};

class ExpertSsdStore {
 public:
  static constexpr uint32_t kAlignBytes = 16384u;

  ExpertSsdStore(
      const std::string& blob_path,
      uint32_t hot_slots_per_layer,
      uint32_t num_io_workers = 16,
      bool nocache = true,
      bool allocate_aos_slabs = true);
  ~ExpertSsdStore();

  struct SoaSliceTarget {
    uint32_t record_offset = 0;  // byte offset inside MTPLXEX1 record
    uint32_t slice_nbytes = 0;   // byte size of one expert's sub-tensor
    uint8_t* dst_base = nullptr; // GPU-visible unified-memory base ptr [hot_slots, slice_nbytes]
  };

  // Bind zero-copy GPU-visible SoA MLX buffers for `layer` (frees any AoS heap slab).
  // `owner_handle` keeps the underlying MLX buffers alive for the lifetime of the store.
  void attach_gpu_soa_slab(
      uint32_t layer,
      std::vector<SoaSliceTarget> slices,
      std::shared_ptr<void> owner_handle);

  bool has_gpu_soa_slab(uint32_t layer) const;

  ExpertSsdStore(const ExpertSsdStore&) = delete;
  ExpertSsdStore& operator=(const ExpertSsdStore&) = delete;

  uint32_t num_layers() const noexcept { return header_.num_layers; }
  uint32_t num_experts() const noexcept { return header_.num_experts; }
  uint32_t hot_slots_per_layer() const noexcept { return hot_slots_per_layer_; }
  uint32_t record_bytes() const noexcept { return header_.record_bytes; }
  uint32_t record_stride() const noexcept { return header_.record_stride; }

  // Direct pointer to layer's contiguous hot slab [hot_slots_per_layer, record_bytes].
  uint8_t* layer_slab_ptr(uint32_t layer);
  size_t layer_slab_bytes() const noexcept {
    return static_cast<size_t>(hot_slots_per_layer_) * static_cast<size_t>(header_.record_bytes);
  }

  // Current slot_map for `layer` (size == num_experts; >=0 hot slot, -1 cold/shadow).
  std::vector<int32_t> slot_map(uint32_t layer) const;

  // Seed initial hot slots sequentially (e.g. top-frequency coding experts at startup).
  uint32_t warm_hot_experts(uint32_t layer, const std::vector<uint32_t>& expert_ids);

  // Ensure routed experts for `layer` are resident (synchronously fetching any
  // missing cold experts that pass `hobbit_min_weight`).
  ExpertEnsureResult ensure_experts(
      uint32_t layer,
      const std::vector<uint32_t>& expert_ids,
      const std::vector<float>& router_weights = {},
      float hobbit_min_weight = 0.0f);

  // Non-blocking background prefetch of known-cold experts for `layer`
  // (used by Mode B self-speculative known-route bulk NVMe gather and L+2 oracle).
  uint32_t prefetch_async(uint32_t layer, const std::vector<uint32_t>& expert_ids);

  // Wait for all pending async prefetches on `layer` (or all layers if layer == UINT32_MAX).
  void wait_prefetch(uint32_t layer = UINT32_MAX);

  ExpertSsdStats stats() const;

 private:
  struct LayerState {
    mutable std::mutex mu;
    std::condition_variable cv;
    uint8_t* slab = nullptr;                  // page-aligned [hot_slots, record_bytes] (AoS mode)
    std::vector<SoaSliceTarget> soa_slices;   // GPU-visible SoA slice targets (zero-copy mode)
    std::shared_ptr<void> soa_owner;          // retains underlying MLX buffer ownership
    std::vector<int32_t> expert_to_slot;      // [num_experts] -> slot or -1
    std::vector<int32_t> slot_to_expert;      // [hot_slots] -> eid or -1
    std::vector<uint64_t> slot_last_tick;     // LRU recency
    std::vector<float> slot_freq;             // decayed LFU score
    std::vector<uint8_t> slot_inflight;       // 1 while async pread is writing slot
    uint64_t tick = 0;
    uint32_t pending_prefetches = 0;
  };

  struct IoJob {
    uint32_t layer;
    uint32_t eid;
    int32_t slot;
    bool is_prefetch;
    std::atomic<int>* batch_err;
    std::atomic<uint32_t>* batch_remaining;
    std::mutex* batch_mu;
    std::condition_variable* batch_cv;
  };

  void worker_loop();
  bool pread_expert_into_slot(uint32_t layer, uint32_t eid, int32_t slot) noexcept;
  int32_t pick_victim_slot_locked(LayerState& st) const noexcept;
  void enqueue_job(IoJob job);

  ExpertBlobHeader header_{};
  int fd_ = -1;
  uint32_t hot_slots_per_layer_ = 0;
  uint32_t num_workers_ = 0;
  std::vector<std::unique_ptr<LayerState>> layers_;

  std::mutex queue_mu_;
  std::condition_variable queue_cv_;
  std::deque<IoJob> queue_;
  bool stop_workers_ = false;
  std::vector<std::thread> workers_;

  std::atomic<uint64_t> total_hits_{0};
  std::atomic<uint64_t> total_misses_fetched_{0};
  std::atomic<uint64_t> total_misses_shadowed_{0};
  std::atomic<uint64_t> total_prefetch_fetches_{0};
  std::atomic<uint64_t> total_io_bytes_{0};
  std::atomic<uint64_t> total_io_ns_{0};
};

}  // namespace mtplx_engine
