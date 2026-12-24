// Parallel least-significant-digit radix sort of (key, id) pairs, 8 bits per pass.
//
// Each pass cuts the input into one block per thread:
//   1. every block counts its own digits (in parallel);
//   2. a prefix sum over (digit, block) gives each block a private write
//      position for every digit (serial, 256 * blocks entries);
//   3. every block scatters its items in input order (in parallel).
// Because blocks are ordered inside each digit and each block keeps its input
// order, a pass is stable, so the whole sort is stable and its result does not
// depend on the thread count. The same three steps map onto GPU kernels.
#pragma once
#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <vector>

#include "thread_pool.hpp"

namespace splat {

template <class K> struct SortItem {
  K key;
  uint32_t id;
};

// Maps an IEEE float to an unsigned integer with the same ordering: set the sign
// bit of non-negative values, and flip every bit of negative ones (their
// magnitude grows as the value falls). -0 and +0 get the same key. NaN is not
// supported.
inline uint32_t float_key(float v) {
  if (v == 0.0f) v = 0.0f;
  uint32_t u;
  std::memcpy(&u, &v, sizeof u);
  return (u >> 31) ? ~u : (u | 0x80000000u);
}
inline uint64_t float_key(double v) {
  if (v == 0.0) v = 0.0;
  uint64_t u;
  std::memcpy(&u, &v, sizeof u);
  return (u >> 63) ? ~u : (u | 0x8000000000000000ull);
}

// Stable sort of `items` by key, ascending. `scratch` is working memory; its
// contents are unspecified afterwards, and the two vectors may trade storage.
// A block has at least `min_block` items, because below that waking the workers
// costs more than it saves (`make bench` times the sort). Tests lower it.
template <class K>
void radix_sort(std::vector<SortItem<K>>& items, std::vector<SortItem<K>>& scratch, ThreadPool& pool,
                std::size_t min_block = std::size_t(1) << 16) {
  const std::size_t n = items.size();
  if (n < 2) return;
  scratch.resize(n);
  const std::size_t blocks =
      std::max<std::size_t>(1, std::min<std::size_t>(pool.size(), n / std::max<std::size_t>(1, min_block)));
  const auto first = [&](std::size_t b) { return n * b / blocks; };
  std::vector<std::array<std::size_t, 256>> hist(blocks);

  for (int shift = 0; shift < int(8 * sizeof(K)); shift += 8) {
    pool.parallel_for(blocks, [&](std::size_t b, unsigned) {
      // Count into a local array so neighbouring blocks do not share cache lines.
      std::array<std::size_t, 256> h{};
      for (std::size_t i = first(b); i < first(b + 1); ++i) ++h[(items[i].key >> shift) & 0xff];
      hist[b] = h;
    });

    std::size_t sum = 0;
    bool one_digit = false;  // every key has the same byte: nothing would move
    for (int d = 0; d < 256; ++d) {
      const std::size_t before = sum;
      for (std::size_t b = 0; b < blocks; ++b) {
        const std::size_t c = hist[b][d];
        hist[b][d] = sum;
        sum += c;
      }
      one_digit |= sum - before == n;
    }
    if (one_digit) continue;

    pool.parallel_for(blocks, [&](std::size_t b, unsigned) {
      std::array<std::size_t, 256> at = hist[b];
      for (std::size_t i = first(b); i < first(b + 1); ++i)
        scratch[at[(items[i].key >> shift) & 0xff]++] = items[i];
    });
    items.swap(scratch);
  }
}

}  // namespace splat
