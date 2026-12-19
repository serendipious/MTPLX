// Copyright 2026 MTPLX Contributors
// SPDX-License-Identifier: Apache-2.0

#include "expert_ssd.h"

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <stdexcept>
#include <sys/stat.h>
#include <unistd.h>

namespace mtplx_engine {
namespace {

inline uint64_t now_ns() noexcept {
  return static_cast<uint64_t>(
      std::chrono::duration_cast<std::chrono::nanoseconds>(
          std::chrono::steady_clock::now().time_since_epoch())
          .count());
}

}  // namespace

ExpertSsdStore::ExpertSsdStore(
    const std::string& blob_path,
    uint32_t hot_slots_per_layer,
    uint32_t num_io_workers,
    bool nocache,
    bool allocate_aos_slabs)
    : num_workers_(std::clamp<uint32_t>(num_io_workers, 1u, 32u)) {
  fd_ = ::open(blob_path.c_str(), O_RDONLY);
  if (fd_ < 0) {
    throw std::runtime_error(
        "ExpertSsdStore: failed to open '" + blob_path + "': " + std::strerror(errno));
  }
#if defined(F_NOCACHE)
  if (nocache) {
    ::fcntl(fd_, F_NOCACHE, 1);
  }
#else
  (void)nocache;
#endif

  ssize_t got = ::pread(fd_, &header_, sizeof(header_), 0);
  if (got != static_cast<ssize_t>(sizeof(header_))) {
    ::close(fd_);
    fd_ = -1;
    throw std::runtime_error("ExpertSsdStore: truncated header in '" + blob_path + "'");
  }
  if (std::memcmp(header_.magic, "MTPLXEX1", 8) != 0 || header_.version != 1u) {
    ::close(fd_);
    fd_ = -1;
    throw std::runtime_error("ExpertSsdStore: invalid magic/version in '" + blob_path + "'");
  }
  if (header_.num_layers == 0 || header_.num_experts == 0 || header_.record_bytes == 0 ||
      header_.record_stride < header_.record_bytes) {
    ::close(fd_);
    fd_ = -1;
    throw std::runtime_error("ExpertSsdStore: invalid header geometry in '" + blob_path + "'");
  }

  struct stat st_buf{};
  if (::fstat(fd_, &st_buf) != 0) {
    ::close(fd_);
    fd_ = -1;
    throw std::runtime_error("ExpertSsdStore: fstat failed");
  }
  const uint64_t expected_bytes =
      uint64_t(header_.header_bytes) +
      uint64_t(header_.num_layers) * uint64_t(header_.num_experts) * uint64_t(header_.record_stride);
  if (static_cast<uint64_t>(st_buf.st_size) < expected_bytes) {
    ::close(fd_);
    fd_ = -1;
    throw std::runtime_error("ExpertSsdStore: file shorter than declared expert table");
  }

  hot_slots_per_layer_ = std::clamp<uint32_t>(hot_slots_per_layer, 1u, header_.num_experts);
  const size_t slab_bytes = layer_slab_bytes();
  const size_t alloc_bytes = ((slab_bytes + kAlignBytes - 1) / kAlignBytes) * kAlignBytes;

  layers_.reserve(header_.num_layers);
  for (uint32_t l = 0; l < header_.num_layers; ++l) {
    auto ls = std::make_unique<LayerState>();
    if (allocate_aos_slabs) {
      void* mem = nullptr;
      if (::posix_memalign(&mem, kAlignBytes, alloc_bytes) != 0 || mem == nullptr) {
        throw std::bad_alloc();
      }
      std::memset(mem, 0, alloc_bytes);
      ls->slab = static_cast<uint8_t*>(mem);
    }
    ls->expert_to_slot.assign(header_.num_experts, -1);
    ls->slot_to_expert.assign(hot_slots_per_layer_, -1);
    ls->slot_last_tick.assign(hot_slots_per_layer_, 0);
    ls->slot_freq.assign(hot_slots_per_layer_, 0.0f);
    ls->slot_inflight.assign(hot_slots_per_layer_, 0);
    layers_.push_back(std::move(ls));
  }

  workers_.reserve(num_workers_);
  for (uint32_t w = 0; w < num_workers_; ++w) {
    workers_.emplace_back(&ExpertSsdStore::worker_loop, this);
  }
}

ExpertSsdStore::~ExpertSsdStore() {
  {
    std::lock_guard<std::mutex> lk(queue_mu_);
    stop_workers_ = true;
  }
  queue_cv_.notify_all();
  for (auto& t : workers_) {
    if (t.joinable()) t.join();
  }
  for (auto& ls : layers_) {
    if (ls && ls->slab) {
      std::free(ls->slab);
      ls->slab = nullptr;
    }
  }
  if (fd_ >= 0) {
    ::close(fd_);
    fd_ = -1;
  }
}

void ExpertSsdStore::attach_gpu_soa_slab(
    uint32_t layer,
    std::vector<SoaSliceTarget> slices,
    std::shared_ptr<void> owner_handle) {
  if (layer >= header_.num_layers) {
    throw std::out_of_range("ExpertSsdStore: layer out of range");
  }
  for (const auto& sl : slices) {
    if (sl.dst_base == nullptr ||
        uint64_t(sl.record_offset) + uint64_t(sl.slice_nbytes) > uint64_t(header_.record_bytes)) {
      throw std::invalid_argument("ExpertSsdStore::attach_gpu_soa_slab: invalid slice bounds or null ptr");
    }
  }
  auto& ls = *layers_[layer];
  std::unique_lock<std::mutex> lk(ls.mu);
  ls.cv.wait(lk, [&ls] { return ls.pending_prefetches == 0; });
  // Migrate any already-warmed AoS slots into the new GPU SoA buffers if present
  if (ls.slab != nullptr) {
    for (uint32_t s = 0; s < hot_slots_per_layer_; ++s) {
      if (ls.slot_to_expert[s] >= 0) {
        const uint8_t* src = ls.slab + size_t(s) * size_t(header_.record_bytes);
        for (const auto& sl : slices) {
          std::memcpy(sl.dst_base + size_t(s) * size_t(sl.slice_nbytes),
                      src + sl.record_offset, sl.slice_nbytes);
        }
      }
    }
    std::free(ls.slab);
    ls.slab = nullptr;
  }
  ls.soa_slices = std::move(slices);
  ls.soa_owner = std::move(owner_handle);
}

bool ExpertSsdStore::has_gpu_soa_slab(uint32_t layer) const {
  if (layer >= header_.num_layers) return false;
  const auto& ls = *layers_[layer];
  std::lock_guard<std::mutex> lk(ls.mu);
  return !ls.soa_slices.empty();
}

uint8_t* ExpertSsdStore::layer_slab_ptr(uint32_t layer) {
  if (layer >= header_.num_layers) {
    throw std::out_of_range("ExpertSsdStore: layer out of range");
  }
  if (layers_[layer]->slab == nullptr) {
    throw std::runtime_error("ExpertSsdStore: AoS slab not allocated (GPU SoA slab active)");
  }
  return layers_[layer]->slab;
}

std::vector<int32_t> ExpertSsdStore::slot_map(uint32_t layer) const {
  if (layer >= header_.num_layers) {
    throw std::out_of_range("ExpertSsdStore: layer out of range");
  }
  const auto& ls = *layers_[layer];
  std::lock_guard<std::mutex> lk(ls.mu);
  return ls.expert_to_slot;
}

bool ExpertSsdStore::pread_expert_into_slot(
    uint32_t layer, uint32_t eid, int32_t slot) noexcept {
  const uint64_t rec_idx = uint64_t(layer) * uint64_t(header_.num_experts) + uint64_t(eid);
  const off_t file_off =
      static_cast<off_t>(uint64_t(header_.header_bytes) + rec_idx * uint64_t(header_.record_stride));
  auto& ls = *layers_[layer];

  auto pread_all = [&](uint8_t* dst, size_t nbytes) noexcept -> bool {
    size_t remaining = nbytes;
    size_t done = 0;
    while (remaining > 0) {
      ssize_t n = ::pread(fd_, dst + done, remaining, file_off + static_cast<off_t>(done));
      if (n < 0) {
        if (errno == EINTR) continue;
        return false;
      }
      if (n == 0) return false;
      done += static_cast<size_t>(n);
      remaining -= static_cast<size_t>(n);
    }
    return true;
  };

  if (!ls.soa_slices.empty()) {
    // Thread-local 16 KiB-aligned staging buffer avoids per-read heap allocations.
    thread_local std::vector<uint8_t> scratch;
    if (scratch.size() < header_.record_bytes) {
      scratch.resize(header_.record_bytes);
    }
    if (!pread_all(scratch.data(), header_.record_bytes)) {
      return false;
    }
    for (const auto& sl : ls.soa_slices) {
      std::memcpy(
          sl.dst_base + static_cast<size_t>(slot) * static_cast<size_t>(sl.slice_nbytes),
          scratch.data() + sl.record_offset,
          sl.slice_nbytes);
    }
    return true;
  }

  if (ls.slab == nullptr) return false;
  uint8_t* dst = ls.slab + static_cast<size_t>(slot) * static_cast<size_t>(header_.record_bytes);
  return pread_all(dst, header_.record_bytes);
}

int32_t ExpertSsdStore::pick_victim_slot_locked(LayerState& st) const noexcept {
  // First take any empty slot.
  for (uint32_t s = 0; s < hot_slots_per_layer_; ++s) {
    if (st.slot_to_expert[s] < 0 && st.slot_inflight[s] == 0) {
      return static_cast<int32_t>(s);
    }
  }
  // Routing-history LFU/LRU eviction: score = freq / (1 + 0.05 * age).
  // Lowest score gets evicted, protecting hot coding experts while keeping LRU adaptivity.
  int32_t best_slot = -1;
  double best_score = 1e30;
  for (uint32_t s = 0; s < hot_slots_per_layer_; ++s) {
    if (st.slot_inflight[s] != 0) continue;
    const uint64_t age = (st.tick > st.slot_last_tick[s]) ? (st.tick - st.slot_last_tick[s]) : 0;
    const double score = static_cast<double>(st.slot_freq[s]) / (1.0 + 0.05 * static_cast<double>(age));
    if (score < best_score) {
      best_score = score;
      best_slot = static_cast<int32_t>(s);
    }
  }
  return best_slot;
}

void ExpertSsdStore::enqueue_job(IoJob job) {
  {
    std::lock_guard<std::mutex> lk(queue_mu_);
    queue_.push_back(job);
  }
  queue_cv_.notify_one();
}

void ExpertSsdStore::worker_loop() {
  while (true) {
    IoJob job{};
    {
      std::unique_lock<std::mutex> lk(queue_mu_);
      queue_cv_.wait(lk, [this] { return stop_workers_ || !queue_.empty(); });
      if (stop_workers_ && queue_.empty()) return;
      job = queue_.front();
      queue_.pop_front();
    }

    const uint64_t t0 = now_ns();
    const bool ok = pread_expert_into_slot(job.layer, job.eid, job.slot);
    const uint64_t dt = now_ns() - t0;
    if (ok) {
      total_io_bytes_.fetch_add(header_.record_bytes, std::memory_order_relaxed);
      total_io_ns_.fetch_add(dt, std::memory_order_relaxed);
    } else if (job.batch_err != nullptr) {
      job.batch_err->store(1, std::memory_order_relaxed);
    }

    auto& ls = *layers_[job.layer];
    {
      std::lock_guard<std::mutex> lk(ls.mu);
      ls.slot_inflight[job.slot] = 0;
      if (!ok) {
        if (ls.slot_to_expert[job.slot] == static_cast<int32_t>(job.eid)) {
          ls.expert_to_slot[job.eid] = -1;
          ls.slot_to_expert[job.slot] = -1;
        }
      }
      if (job.is_prefetch && ls.pending_prefetches > 0) {
        --ls.pending_prefetches;
      }
    }
    ls.cv.notify_all();

    if (job.batch_remaining != nullptr) {
      if (job.batch_remaining->fetch_sub(1, std::memory_order_acq_rel) == 1) {
        std::lock_guard<std::mutex> blk(*job.batch_mu);
        job.batch_cv->notify_all();
      }
    }
  }
}

uint32_t ExpertSsdStore::warm_hot_experts(
    uint32_t layer, const std::vector<uint32_t>& expert_ids) {
  if (layer >= header_.num_layers) {
    throw std::out_of_range("ExpertSsdStore: layer out of range");
  }
  std::vector<uint32_t> capped;
  capped.reserve(std::min<size_t>(expert_ids.size(), hot_slots_per_layer_));
  for (uint32_t eid : expert_ids) {
    if (eid < header_.num_experts && capped.size() < hot_slots_per_layer_) {
      capped.push_back(eid);
    }
  }
  auto res = ensure_experts(layer, capped, {}, 0.0f);
  return res.misses_fetched + res.hits;
}

ExpertEnsureResult ExpertSsdStore::ensure_experts(
    uint32_t layer,
    const std::vector<uint32_t>& expert_ids,
    const std::vector<float>& router_weights,
    float hobbit_min_weight) {
  if (layer >= header_.num_layers) {
    throw std::out_of_range("ExpertSsdStore: layer out of range");
  }
  const bool use_weights =
      (hobbit_min_weight > 0.0f) && (router_weights.size() == expert_ids.size());

  ExpertEnsureResult res;
  res.slots.assign(expert_ids.size(), -1);
  if (expert_ids.empty()) return res;

  // Deduplicate requested experts, keeping the maximum router weight per expert
  // across the verify batch (critical for HOBBIT + multi-token amortization!).
  std::vector<std::pair<uint32_t, float>> unique_reqs;
  unique_reqs.reserve(expert_ids.size());
  for (size_t i = 0; i < expert_ids.size(); ++i) {
    uint32_t eid = expert_ids[i];
    if (eid >= header_.num_experts) {
      throw std::out_of_range("ExpertSsdStore: expert_id out of range");
    }
    float w = use_weights ? router_weights[i] : 1.0f;
    bool found = false;
    for (auto& kv : unique_reqs) {
      if (kv.first == eid) {
        if (w > kv.second) kv.second = w;
        found = true;
        break;
      }
    }
    if (!found) unique_reqs.emplace_back(eid, w);
  }

  auto& ls = *layers_[layer];
  std::vector<std::pair<uint32_t, int32_t>> to_fetch;
  std::vector<int32_t> wait_inflight_slots;

  const uint64_t t_start = now_ns();
  {
    std::unique_lock<std::mutex> lk(ls.mu);
    ++ls.tick;
    // Periodically decay LFU counts to track coding-session phase shifts.
    if ((ls.tick & 63ull) == 0ull) {
      for (float& f : ls.slot_freq) f *= 0.9f;
    }

    // Mark already-resident experts first so we NEVER evict an expert needed in THIS batch!
    std::vector<uint8_t> protected_slot(hot_slots_per_layer_, 0);
    for (const auto& kv : unique_reqs) {
      int32_t s = ls.expert_to_slot[kv.first];
      if (s >= 0) {
        protected_slot[s] = 1;
        ls.slot_last_tick[s] = ls.tick;
        ls.slot_freq[s] += 1.0f;
        ++res.hits;
        if (ls.slot_inflight[s]) {
          wait_inflight_slots.push_back(s);
        }
      }
    }

    // Allocate slots for cold misses that meet HOBBIT threshold.
    for (const auto& kv : unique_reqs) {
      const uint32_t eid = kv.first;
      const float max_w = kv.second;
      if (ls.expert_to_slot[eid] >= 0) continue;
      if (use_weights && max_w < hobbit_min_weight) {
        ++res.misses_shadowed;
        continue;
      }

      // Wait if every non-protected slot is currently inflight.
      // If EVERY slot in the slab is already protected by this batch, there is no
      // possible victim — degrade overflow experts cleanly to shadow (-1) instead of deadlocking!
      int32_t victim = -1;
      bool slab_full_protected = false;
      while (true) {
        double best_score = 1e30;
        bool any_unprotected = false;
        for (uint32_t s = 0; s < hot_slots_per_layer_; ++s) {
          if (protected_slot[s]) continue;
          any_unprotected = true;
          if (ls.slot_inflight[s]) continue;
          if (ls.slot_to_expert[s] < 0) {
            victim = static_cast<int32_t>(s);
            break;
          }
          const uint64_t age = (ls.tick > ls.slot_last_tick[s]) ? (ls.tick - ls.slot_last_tick[s]) : 0;
          const double score =
              static_cast<double>(ls.slot_freq[s]) / (1.0 + 0.05 * static_cast<double>(age));
          if (score < best_score) {
            best_score = score;
            victim = static_cast<int32_t>(s);
          }
        }
        if (victim >= 0) break;
        if (!any_unprotected) {
          slab_full_protected = true;
          break;
        }
        ls.cv.wait(lk);
      }
      if (slab_full_protected) {
        ++res.misses_shadowed;
        continue;
      }

      const int32_t old_eid = ls.slot_to_expert[victim];
      if (old_eid >= 0) {
        ls.expert_to_slot[old_eid] = -1;
      }
      ls.slot_to_expert[victim] = static_cast<int32_t>(eid);
      ls.expert_to_slot[eid] = victim;
      ls.slot_last_tick[victim] = ls.tick;
      ls.slot_freq[victim] = 1.0f;
      ls.slot_inflight[victim] = 1;
      protected_slot[victim] = 1;
      to_fetch.emplace_back(eid, victim);
      ++res.misses_fetched;
    }
  }

  // Dispatch all cold fetches concurrently across the QD16 I/O pool!
  if (!to_fetch.empty()) {
    std::atomic<int> batch_err{0};
    std::atomic<uint32_t> batch_rem{static_cast<uint32_t>(to_fetch.size())};
    std::mutex batch_mu;
    std::condition_variable batch_cv;
    for (const auto& kv : to_fetch) {
      enqueue_job(IoJob{
          layer,
          kv.first,
          kv.second,
          /*is_prefetch=*/false,
          &batch_err,
          &batch_rem,
          &batch_mu,
          &batch_cv,
      });
    }
    std::unique_lock<std::mutex> blk(batch_mu);
    batch_cv.wait(blk, [&batch_rem] { return batch_rem.load(std::memory_order_acquire) == 0; });
    if (batch_err.load(std::memory_order_relaxed) != 0) {
      throw std::runtime_error("ExpertSsdStore: pread failed during ensure_experts");
    }
    res.io_bytes = static_cast<uint64_t>(to_fetch.size()) * static_cast<uint64_t>(header_.record_bytes);
  }

  // Wait for any previously-prefetched slots that were hit in-flight.
  if (!wait_inflight_slots.empty()) {
    std::unique_lock<std::mutex> lk(ls.mu);
    ls.cv.wait(lk, [&ls, &wait_inflight_slots] {
      for (int32_t s : wait_inflight_slots) {
        if (ls.slot_inflight[s] != 0) return false;
      }
      return true;
    });
  }

  // Populate output slot map for every requested index.
  {
    std::lock_guard<std::mutex> lk(ls.mu);
    for (size_t i = 0; i < expert_ids.size(); ++i) {
      res.slots[i] = ls.expert_to_slot[expert_ids[i]];
    }
  }

  res.io_ns = now_ns() - t_start;
  total_hits_.fetch_add(res.hits, std::memory_order_relaxed);
  total_misses_fetched_.fetch_add(res.misses_fetched, std::memory_order_relaxed);
  total_misses_shadowed_.fetch_add(res.misses_shadowed, std::memory_order_relaxed);
  return res;
}

uint32_t ExpertSsdStore::prefetch_async(
    uint32_t layer, const std::vector<uint32_t>& expert_ids) {
  if (layer >= header_.num_layers) {
    throw std::out_of_range("ExpertSsdStore: layer out of range");
  }
  auto& ls = *layers_[layer];
  std::vector<std::pair<uint32_t, int32_t>> to_fetch;
  {
    std::lock_guard<std::mutex> lk(ls.mu);
    ++ls.tick;
    for (uint32_t eid : expert_ids) {
      if (eid >= header_.num_experts) continue;
      if (ls.expert_to_slot[eid] >= 0) continue;
      int32_t victim = pick_victim_slot_locked(ls);
      if (victim < 0) break;  // all slots busy; skip opportunistic prefetch
      const int32_t old_eid = ls.slot_to_expert[victim];
      if (old_eid >= 0) ls.expert_to_slot[old_eid] = -1;
      ls.slot_to_expert[victim] = static_cast<int32_t>(eid);
      ls.expert_to_slot[eid] = victim;
      ls.slot_last_tick[victim] = ls.tick;
      ls.slot_freq[victim] = 0.75f;
      ls.slot_inflight[victim] = 1;
      ++ls.pending_prefetches;
      to_fetch.emplace_back(eid, victim);
    }
  }
  for (const auto& kv : to_fetch) {
    enqueue_job(IoJob{
        layer,
        kv.first,
        kv.second,
        /*is_prefetch=*/true,
        nullptr,
        nullptr,
        nullptr,
        nullptr,
    });
  }
  total_prefetch_fetches_.fetch_add(to_fetch.size(), std::memory_order_relaxed);
  return static_cast<uint32_t>(to_fetch.size());
}

void ExpertSsdStore::wait_prefetch(uint32_t layer) {
  if (layer == UINT32_MAX) {
    for (uint32_t l = 0; l < header_.num_layers; ++l) {
      wait_prefetch(l);
    }
    return;
  }
  if (layer >= header_.num_layers) return;
  auto& ls = *layers_[layer];
  std::unique_lock<std::mutex> lk(ls.mu);
  ls.cv.wait(lk, [&ls] { return ls.pending_prefetches == 0; });
}

ExpertSsdStats ExpertSsdStore::stats() const {
  ExpertSsdStats s;
  s.num_layers = header_.num_layers;
  s.num_experts = header_.num_experts;
  s.hot_slots_per_layer = hot_slots_per_layer_;
  s.record_bytes = header_.record_bytes;
  s.record_stride = header_.record_stride;
  s.slab_bytes_total = static_cast<uint64_t>(header_.num_layers) * layer_slab_bytes();
  s.total_hits = total_hits_.load(std::memory_order_relaxed);
  s.total_misses_fetched = total_misses_fetched_.load(std::memory_order_relaxed);
  s.total_misses_shadowed = total_misses_shadowed_.load(std::memory_order_relaxed);
  s.total_prefetch_fetches = total_prefetch_fetches_.load(std::memory_order_relaxed);
  s.total_io_bytes = total_io_bytes_.load(std::memory_order_relaxed);
  s.total_io_ns = total_io_ns_.load(std::memory_order_relaxed);
  return s;
}

}  // namespace mtplx_engine
