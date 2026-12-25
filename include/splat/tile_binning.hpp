// Parallel binning of depth-sorted Gaussians into screen tiles, in compressed
// (CSR) form: tile t's ids are tile_list[tile_offset[t] .. tile_offset[t + 1]).
//
// The same three steps as the radix sort, with tiles in place of digits:
//   1. the sorted input is cut into contiguous blocks, and every block counts
//      how many entries it adds to each tile (in parallel);
//   2. a prefix sum over (tile, block) gives each block a private write position
//      in every tile (serial, tiles * blocks entries);
//   3. every block writes its ids in input order (in parallel).
// Inside a tile, earlier blocks write first and each block keeps its own order,
// so every list comes out in depth order whatever the block count.
#pragma once
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <vector>

#include "radix_sort.hpp"
#include "thread_pool.hpp"

namespace splat {

// `proj[id]` gives the tile bounding box [tx0, tx1) x [ty0, ty1) of each item,
// already clipped to the screen. `cursor` is working memory. A block has at
// least `min_block` items, so small scenes do not pay for waking the workers
// (`make bench` times the binning). Tests lower it.
template <class P, class K>
void bin_tiles(const std::vector<P>& proj, const std::vector<SortItem<K>>& sorted, int tiles_x, int tiles_y,
               ThreadPool& pool, std::vector<uint32_t>& tile_offset, std::vector<uint32_t>& tile_list,
               std::vector<uint32_t>& cursor, std::size_t min_block = std::size_t(1) << 14) {
  const std::size_t n = sorted.size();
  const std::size_t num_tiles = std::size_t(tiles_x) * std::size_t(tiles_y);
  const std::size_t blocks =
      std::max<std::size_t>(1, std::min<std::size_t>(pool.size(), n / std::max<std::size_t>(1, min_block)));
  const auto first = [&](std::size_t b) { return n * b / blocks; };
  // Calls visit(tile, id) for every tile covered by every item of block b.
  const auto for_block = [&](std::size_t b, auto&& visit) {
    for (std::size_t i = first(b); i < first(b + 1); ++i) {
      const uint32_t id = sorted[i].id;
      const P& p = proj[id];
      for (int ty = p.ty0; ty < p.ty1; ++ty)
        for (int tx = p.tx0; tx < p.tx1; ++tx) visit(std::size_t(ty) * tiles_x + tx, id);
    }
  };

  // cursor[b * num_tiles + t]: first a count, then the next write position.
  cursor.assign(blocks * num_tiles, 0);
  pool.parallel_for(blocks, [&](std::size_t b, unsigned) {
    uint32_t* count = cursor.data() + b * num_tiles;
    for_block(b, [&](std::size_t t, uint32_t) { ++count[t]; });
  });

  tile_offset.resize(num_tiles + 1);
  uint32_t sum = 0;
  for (std::size_t t = 0; t < num_tiles; ++t) {
    tile_offset[t] = sum;
    for (std::size_t b = 0; b < blocks; ++b) {
      const uint32_t c = cursor[b * num_tiles + t];
      cursor[b * num_tiles + t] = sum;
      sum += c;
    }
  }
  tile_offset[num_tiles] = sum;
  tile_list.resize(sum);

  pool.parallel_for(blocks, [&](std::size_t b, unsigned) {
    uint32_t* at = cursor.data() + b * num_tiles;
    uint32_t* out = tile_list.data();
    for_block(b, [&](std::size_t t, uint32_t id) { out[at[t]++] = id; });
  });
}

}  // namespace splat
