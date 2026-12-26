# Engineering log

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

## 2026-12-26: pruning

**Done.** `prune.hpp` selects Gaussians to drop (opacity below a threshold, or longest axis above
one) and compacts the parameter arrays in place. `Adam::compact` does the same to both moment
arrays, so each survivor keeps its own. The trainer only uses it when asked: `--prune-alpha` or
`--prune-scale` prunes the finished model and reports the effect. Pruning during training, and a
timeline format for a changing count, are a later roadmap step.

**Why the default threshold is 1/255.** It is the renderer's `min_alpha`. A pixel's alpha is
opacity times a falloff that is at most 1, so a Gaussian below the cutoff is skipped everywhere
and removing it cannot change an image. This relies on the others keeping their draw order: the
depth sort here is `std::sort`, which may reorder Gaussians at exactly equal depth.

**Measured** on a cloud Linux VM (4 threads, Intel Xeon at 2.30 GHz, GCC 13.3.0), not the Apple
M3. `./build/train --prune-alpha A`, one training run per row (3,000 steps, 8,000 Gaussians,
procedural ground truth). Forward time is at 256 x 192, median of 9 passes over the 8 held-out
views.

| min opacity | Gaussians left | held-out PSNR, dB | depth AbsRel | forward ms |
|---:|---:|---:|---:|---:|
| 1/255 | 5,933 | 30.464 to 30.464 | 0.00975 to 0.00975 | 18.89 to 16.20 |
| 0.02 | 2,248 | 30.462 to 30.462 | 0.00976 to 0.00967 | 16.80 to 7.58 |
| 0.05 | 1,912 | 30.460 to 30.409 | 0.00975 to 0.00948 | 16.70 to 6.78 |
| 0.1 | 1,700 | 30.464 to 30.340 | 0.00975 to 0.00933 | 19.26 to 6.40 |

- At 1/255 all held-out images are bit-identical; at the other thresholds all 8 change.
- PSNR gets worse from 0.05 up. Depth error falls as the threshold rises.
- Each run trains its own model (training on 4 threads is not bit-reproducible), so compare
  before and after within a row. The unpruned forward time alone ranges from 16.7 to 19.3 ms.
- The trained `.splat` export already skips opacity below 0.02.
- `make all test smoke` passes with GCC and Clang, `make sanitize` with GCC. `web/data` was not
  regenerated.
