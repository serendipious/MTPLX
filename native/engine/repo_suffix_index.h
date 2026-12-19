// Copyright 2026 MTPLX Contributors
// SPDX-License-Identifier: Apache-2.0
//
// Lock-free-read C++ Workspace/Repo Suffix Index for exact speculative drafting.
// Indexes tokenized source files (separated by -1 sentinels so matches never
// cross file boundaries) into dual 10-token (high-precision) and 6-token
// (high-recall) rolling-hash chains. Produces the exact same
// (drafts, input_ids, cand_ids, q_probs) tuple as BatchMtpPromptIndex::block
// for widths {4, 6, 8, 12} so every proposal reuses the sealed V3 verifier.
#pragma once

#include "batch_mtp.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <cstdint>
#include <shared_mutex>
#include <vector>

namespace mtplx_engine::repo_suffix {

namespace nb = nanobind;
namespace mx = mlx::core;

class RepoSuffixIndex {
 public:
  static constexpr int kSpanLong = 10;
  static constexpr int kSpanShort = 6;
  static constexpr uint64_t kBase = 1000003ULL;
  static constexpr int kMaxProbeSteps = 24;
  static constexpr int32_t kFileSep = -1;

  explicit RepoSuffixIndex(size_t max_tokens = 4'000'000, size_t table_bits = 19)
      : max_tokens_(std::max<size_t>(1024, max_tokens)),
        table_mask_((size_t(1) << std::clamp<size_t>(table_bits, 12, 22)) - 1),
        head_long_(table_mask_ + 1, -1),
        head_short_(table_mask_ + 1, -1) {
    corpus_.reserve(std::min<size_t>(max_tokens_, 262'144));
    next_long_.reserve(std::min<size_t>(max_tokens_, 262'144));
    next_short_.reserve(std::min<size_t>(max_tokens_, 262'144));
    pow_long_ = 1;
    for (int i = 0; i < kSpanLong; ++i) pow_long_ *= kBase;
    pow_short_ = 1;
    for (int i = 0; i < kSpanShort; ++i) pow_short_ *= kBase;
  }

  // Append one tokenized file to the corpus (separated by kFileSep).
  // Thread-safe against concurrent readers via unique_lock.
  size_t add_file_tokens(const std::vector<int32_t>& toks) {
    if (toks.size() < size_t(kSpanShort + 4)) return 0;
    std::unique_lock<std::shared_mutex> lock(mu_);
    if (corpus_.size() + toks.size() + 1 > max_tokens_) {
      return 0;
    }
    const size_t start = corpus_.size();
    corpus_.reserve(start + toks.size() + 1);
    next_long_.resize(start + toks.size() + 1, -1);
    next_short_.resize(start + toks.size() + 1, -1);

    uint64_t h_long = 0, h_short = 0;
    int run = 0;
    for (size_t i = 0; i < toks.size(); ++i) {
      const int32_t t = toks[i];
      const int pos = static_cast<int>(corpus_.size());
      corpus_.push_back(t);
      if (t < 0) {
        h_long = 0;
        h_short = 0;
        run = 0;
        continue;
      }
      const uint64_t ut = static_cast<uint64_t>(t);
      h_long = h_long * kBase + ut;
      if (run >= kSpanLong) {
        h_long -= static_cast<uint64_t>(corpus_[pos - kSpanLong]) * pow_long_;
      }
      h_short = h_short * kBase + ut;
      if (run >= kSpanShort) {
        h_short -= static_cast<uint64_t>(corpus_[pos - kSpanShort]) * pow_short_;
      }
      ++run;
      if (run >= kSpanLong) {
        const size_t b = bucket(h_long);
        next_long_[pos] = head_long_[b];
        head_long_[b] = pos;
      }
      if (run >= kSpanShort) {
        const size_t b = bucket(h_short);
        next_short_[pos] = head_short_[b];
        head_short_[b] = pos;
      }
    }
    corpus_.push_back(kFileSep);
    ++files_indexed_;
    return toks.size();
  }

  void clear() {
    std::unique_lock<std::shared_mutex> lock(mu_);
    corpus_.clear();
    next_long_.clear();
    next_short_.clear();
    std::fill(head_long_.begin(), head_long_.end(), -1);
    std::fill(head_short_.begin(), head_short_.end(), -1);
    files_indexed_ = 0;
  }

  // Exact drop-in match for BatchMtpPromptIndex::block(tokens, width, limit, support).
  // Supports widths {4, 6, 8, 12, 16}; tries 10-token match first, then 6-token fallback.
  nb::object block(nb::list tokens, int width, int limit, int support,
                   bool allow_short_span = true) {
    if ((width != 4 && width != 6 && width != 8 && width != 12 && width != 16) ||
        support < 0 || support > 64 || limit < support) {
      throw nb::value_error("Invalid RepoSuffixIndex block copy shape");
    }
    const size_t n_toks = nb::len(tokens);
    if (n_toks < size_t(kSpanShort)) return nb::none();

    const int tail_len = static_cast<int>(std::min<size_t>(n_toks, size_t(kSpanLong)));
    std::array<int32_t, kSpanLong> tail{};
    for (int i = 0; i < tail_len; ++i) {
      const int32_t t = nb::cast<int32_t>(tokens[n_toks - tail_len + i]);
      if (t < 0 || t >= limit) return nb::none();
      tail[i] = t;
    }

    int32_t ids[16];
    const int depth = width - 1;
    bool matched = false;
    bool matched_long = false;
    {
      std::shared_lock<std::shared_mutex> lock(mu_);
      if (corpus_.size() < size_t(kSpanShort + depth)) return nb::none();
      probes_.fetch_add(1, std::memory_order_relaxed);
      if (tail_len >= kSpanLong) {
        matched = find_span(tail.data(), kSpanLong, head_long_, next_long_, depth, limit, ids);
        matched_long = matched;
      }
      if (!matched && allow_short_span) {
        const int32_t* short_tail = tail.data() + (tail_len - kSpanShort);
        matched = find_span(short_tail, kSpanShort, head_short_, next_short_, depth, limit, ids);
      }
    }
    if (!matched) return nb::none();
    if (matched_long) {
      hits_long_.fetch_add(1, std::memory_order_relaxed);
    } else {
      hits_short_.fetch_add(1, std::memory_order_relaxed);
    }

    nb::list drafts;
    for (int i = 1; i <= depth; ++i) drafts.append(ids[i]);
    mx::array input(ids, {1, width}, mx::int32);
    if (!support) return nb::make_tuple(drafts, input, nb::none(), nb::none());
    int32_t cand[15 * 64];
    float mass[15 * 64] = {};
    for (int i = 0; i < depth; ++i) {
      mass[i * support] = 1.0f;
      for (int j = 0; j < support; ++j) {
        cand[i * support + j] = (ids[i + 1] + j) % limit;
      }
    }
    return nb::make_tuple(drafts, input, mx::array(cand, {depth, support}, mx::int32),
                          mx::array(mass, {depth, support}, mx::float32));
  }

  nb::dict stats() const {
    std::shared_lock<std::shared_mutex> lock(mu_);
    nb::dict out;
    out["corpus_tokens"] = corpus_.size();
    out["files_indexed"] = files_indexed_;
    out["probes"] = probes_.load(std::memory_order_relaxed);
    out["hits_span10"] = hits_long_.load(std::memory_order_relaxed);
    out["hits_span6"] = hits_short_.load(std::memory_order_relaxed);
    return out;
  }

 private:
  size_t bucket(uint64_t h) const noexcept {
    return static_cast<size_t>((h ^ (h >> 32)) & table_mask_);
  }

  bool find_span(const int32_t* suffix, int span, const std::vector<int32_t>& heads,
                 const std::vector<int32_t>& nexts, int depth, int limit,
                 int32_t* row) const noexcept {
    uint64_t h = 0;
    for (int i = 0; i < span; ++i) {
      h = h * kBase + static_cast<uint64_t>(suffix[i]);
    }
    const int n = static_cast<int>(corpus_.size());
    int steps = kMaxProbeSteps;
    for (int pos = heads[bucket(h)]; pos >= 0 && steps-- > 0; pos = nexts[pos]) {
      if (pos < span - 1 || pos + depth >= n) continue;
      bool eq = true;
      for (int j = 0; j < span; ++j) {
        if (corpus_[pos - span + 1 + j] != suffix[j]) {
          eq = false;
          break;
        }
      }
      if (!eq) continue;
      row[0] = suffix[span - 1];
      int j = 1;
      for (; j <= depth; ++j) {
        const int32_t t = corpus_[pos + j];
        if (t < 0 || t >= limit) break;
        row[j] = t;
      }
      if (j > depth) return true;
    }
    return false;
  }

  size_t max_tokens_;
  size_t table_mask_;
  uint64_t pow_long_ = 1;
  uint64_t pow_short_ = 1;
  mutable std::shared_mutex mu_;
  std::vector<int32_t> corpus_;
  std::vector<int32_t> head_long_;
  std::vector<int32_t> head_short_;
  std::vector<int32_t> next_long_;
  std::vector<int32_t> next_short_;
  size_t files_indexed_ = 0;
  std::atomic<uint64_t> probes_{0};
  std::atomic<uint64_t> hits_long_{0};
  std::atomic<uint64_t> hits_short_{0};
};

}  // namespace mtplx_engine::repo_suffix
