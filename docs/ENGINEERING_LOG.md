# Engineering log

## 2026-12-24: parallel radix sort for the depth sort

**Done.** `radix_sort.hpp`: a stable LSD radix sort of (depth key, id) pairs, 8 bits per pass,
with one histogram per block and a prefix sum over (digit, block). It replaces the serial
`std::sort` in the forward pass. Float depths become integer keys with the same order. Tests
compare it with `std::stable_sort` at 1, 2 and 8 threads. `make bench` now also times the sort.

**What broke or surprised.**

- Splitting at 4,096 items per block made 10k items slower with 4 threads (about 0.4 to 0.5 ms)
  than with 1 (0.06 ms): waking the workers cost more than the work. A block now has at least
  65,536 items.
- Trained output differed from the old code. Two causes. First, `std::sort` is not stable, so
  Gaussians at exactly equal float depth could composite in another order; they now go by id.
  Second, and older than this change: training with 4 threads is not bit-reproducible, because
  the backward pass adds floats in per-thread buffers in scheduling order. Two runs of the old
  binary already differ.
- To separate these, three trainers were built with `-ffp-contract=off` and run for 300 steps
  with `--threads 1`: the radix build is byte-identical (splat file, timeline, test view) to the
  old code with `std::stable_sort`, and differs from the old code with `std::sort`.

**Measured** on a cloud Linux VM (4 threads, Intel Xeon at 2.30 GHz, GCC 13.3.0), not the Apple
M3 used in the README. `./build/bench`, median of three runs of the benchmark (each itself a
median of 9), old and new binaries alternating.

Depth sort alone, ms:

| items | `std::sort` | radix, 1 thread | radix, 4 threads |
|---:|---:|---:|---:|
| 10,000 | 0.51 | 0.06 | 0.06 |
| 100,000 | 6.75 | 0.72 | 0.69 |
| 500,000 | 40.77 | 4.04 | 2.62 |

Forward pass at 640 x 480, 4 threads, ms:

| Gaussians | before | after |
|---:|---:|---:|
| 10,000 | 59.2 | 56.1 |
| 100,000 | 196.9 | 194.1 |
| 500,000 | 596.9 | 499.0 |

- At 10k and 100k the change is within the run-to-run noise. At 500k all three new runs
  (448 to 503 ms) were faster than all three old ones (560 to 609 ms).
- Most of the gain comes from the algorithm, not the threads: at 500k, 4 threads sort only 1.5
  times faster than 1.
- Tile binning is still serial, so the 500k scaling problem is not solved. It is next.
- Full training (`./build/train`, 3,000 steps, one run each): held-out PSNR 30.464 before and
  30.461 dB after, depth AbsRel 0.0097 both. `web/data` was not regenerated.
- `make all test smoke` passes with GCC and Clang, `make sanitize` with GCC, and the tests pass
  under ThreadSanitizer. Clang's sanitizer runtime is not installed on this VM; CI covers it.

## 2026-12-23: CI, sanitizers and a roadmap

**Done.** A CI workflow that builds everything and runs the tests with GCC and Clang, plus an
ASan and UBSan job for each. `make smoke` (20 training steps on a tiny scene) so the trainer and
file export are exercised, not just the rasterizer. `make sanitize` to run the CI check locally.
`ROADMAP.md`.

**What broke.**

- `CXX ?= clang++` in the Makefile never took effect: make predefines `CXX` as `g++`, so `?=`
  leaves it alone. On macOS `g++` is Apple clang, which hid it. The line is removed, so the
  default compiler is the same as before.
- Targets ran `./$(BIN)/...`, which fails when `BIN` is an absolute path. They now run
  `$(BIN)/...`.

**Measured** on a cloud Linux VM (4 threads, Intel Xeon at 2.30 GHz, GCC 13.3.0, Clang 18.1.3),
not the Apple M3 used in the README:

- `make all test smoke` and `make sanitize` pass with `CXX=g++` and `CXX=clang++`, with no
  ASan or UBSan reports.
- The tests also pass in one ThreadSanitizer run with no reports (GCC, `-fsanitize=thread`).
  This is not part of CI.
- No performance work, so no benchmark numbers.
