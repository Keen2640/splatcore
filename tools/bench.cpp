// Rasterizer latency benchmark: forward and backward time at 640x480 across
// scene sizes and thread counts. Reports the median of several runs after a
// warm-up, and prints a markdown table. Two more tables time the depth sort (against
// std::sort) and the tile binning on their own.
//
//   ./build/bench [--runs 9] [--width 640] [--height 480]
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <numeric>
#include <random>
#include <string>
#include <thread>
#include <vector>

#include "splat/rasterizer.hpp"
#include "splat/synthetic.hpp"

using namespace splat;
using Clock = std::chrono::steady_clock;

static double median(std::vector<double> v) {
  std::sort(v.begin(), v.end());
  return v[v.size() / 2];
}

// Random Gaussians, keeping screen coverage roughly constant as n grows.
static Gaussians<float> bench_scene(std::size_t n) {
  const float scale = 0.03f * std::cbrt(10000.0f / float(n));
  return random_gaussians<float>(n, 1.2f, scale, 123);
}

// Depth sort alone, on random depths. The copy of the input is not timed.
static void bench_sort(const std::vector<std::size_t>& sizes, const std::vector<unsigned>& threads, int runs) {
  std::printf("\n| items | sort | threads | ms |\n|---:|---|---:|---:|\n");
  for (std::size_t n : sizes) {
    std::mt19937 rng(7);
    std::uniform_real_distribution<float> depth(2.0f, 6.0f);
    std::vector<float> d(n);
    std::vector<SortItem<uint32_t>> input(n), items, scratch;
    for (std::size_t i = 0; i < n; ++i) {
      d[i] = depth(rng);
      input[i] = {float_key(d[i]), uint32_t(i)};
    }
    // What the rasterizer did before: sort ids, looking depths up through them.
    std::vector<double> ms;
    for (int r = 0; r < runs; ++r) {
      std::vector<uint32_t> order(n);
      std::iota(order.begin(), order.end(), 0u);
      auto t0 = Clock::now();
      std::sort(order.begin(), order.end(), [&](uint32_t a, uint32_t b) { return d[a] < d[b]; });
      ms.push_back(std::chrono::duration<double, std::milli>(Clock::now() - t0).count());
    }
    std::printf("| %zu | std::sort | 1 | %.2f |\n", n, median(ms));
    for (unsigned t : threads) {
      ThreadPool pool(t);
      ms.clear();
      for (int r = 0; r < runs; ++r) {
        items = input;
        auto t0 = Clock::now();
        radix_sort(items, scratch, pool);
        ms.push_back(std::chrono::duration<double, std::milli>(Clock::now() - t0).count());
      }
      std::printf("| %zu | radix | %u | %.2f |\n", n, t, median(ms));
    }
  }
}

// Tile binning alone, on the scenes of the first table. Sorting is not timed.
// With one thread bin_tiles is the serial count, prefix sum and scatter.
static void bench_binning(const std::vector<std::size_t>& sizes, const std::vector<unsigned>& threads, int runs,
                          const Camera<float>& cam) {
  std::printf("\n| Gaussians | tile entries | threads | binning ms |\n|---:|---:|---:|---:|\n");
  for (std::size_t n : sizes) {
    ThreadPool setup;
    Image<float> img;
    ForwardState<float> st;
    render_forward(bench_scene(n), cam, RasterSettings<float>{}, setup, img, st);
    for (unsigned t : threads) {
      ThreadPool pool(t);
      std::vector<double> ms;
      for (int r = 0; r < runs; ++r) {
        auto t0 = Clock::now();
        bin_tiles(st.proj, st.sort_items, st.tiles_x, st.tiles_y, pool, st.tile_offset, st.tile_list, st.bin_cursor);
        ms.push_back(std::chrono::duration<double, std::milli>(Clock::now() - t0).count());
      }
      std::printf("| %zu | %zu | %u | %.2f |\n", n, st.tile_list.size(), t, median(ms));
    }
  }
}

int main(int argc, char** argv) {
  int runs = 9, W = 640, H = 480;
  for (int i = 1; i + 1 < argc; i += 2) {
    std::string k = argv[i];
    if (k == "--runs") runs = std::atoi(argv[i + 1]);
    else if (k == "--width") W = std::atoi(argv[i + 1]);
    else if (k == "--height") H = std::atoi(argv[i + 1]);
  }
  const unsigned hw = std::thread::hardware_concurrency();
  const std::vector<std::size_t> sizes = {10000, 100000, 500000};
  std::vector<unsigned> threads = {1, 2, 4};
  if (hw > 4) threads.push_back(hw);

  auto cam = Camera<float>::look_at({0, -1.2f, -4.0f}, {0, 0, 0}, {0, -1, 0}, 0.9f, W, H);
  RasterSettings<float> rs;
  std::printf("%dx%d, median of %d runs, %u hardware threads\n\n", W, H, runs, hw);
  std::printf("| Gaussians | threads | forward ms | backward ms | fwd+bwd ms | speedup vs 1 thread |\n");
  std::printf("|---:|---:|---:|---:|---:|---:|\n");
  for (std::size_t n : sizes) {
    Gaussians<float> g = bench_scene(n);
    Image<float> dimg(W, H);
    for (std::size_t i = 0; i < dimg.data.size(); ++i) dimg.data[i] = (i % 7) * 1e-3f - 3e-3f;
    double base = 0;
    for (unsigned t : threads) {
      ThreadPool pool(t);
      Image<float> img;
      ForwardState<float> st;
      Gaussians<float> grad;
      render_forward(g, cam, rs, pool, img, st);  // warm-up
      render_backward(g, cam, rs, pool, st, dimg, grad);
      std::vector<double> f, b;
      for (int r = 0; r < runs; ++r) {
        auto t0 = Clock::now();
        render_forward(g, cam, rs, pool, img, st);
        auto t1 = Clock::now();
        render_backward(g, cam, rs, pool, st, dimg, grad);
        auto t2 = Clock::now();
        f.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
        b.push_back(std::chrono::duration<double, std::milli>(t2 - t1).count());
      }
      const double fm = median(f), bm = median(b);
      if (t == 1) base = fm + bm;
      std::printf("| %zu | %u | %.2f | %.2f | %.2f | %.2fx |\n", n, t, fm, bm, fm + bm, base / (fm + bm));
      std::fflush(stdout);
    }
  }
  bench_sort(sizes, threads, runs);
  bench_binning(sizes, threads, runs, cam);
  return 0;
}
