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

## 2026-12-27: cloning

**Done.** `densify.hpp` keeps a per-Gaussian mean of the screen-space position gradient length,
selects small Gaussians above a threshold and appends copies of them. `render_backward` can now
return `dL/du, dL/dv`, and `Adam::extend` gives clones zero moments. The trainer does not call any
of this yet: a changing Gaussian count needs the schedule and timeline format from a later step.

**Choices.** The gradient is rescaled to normalized device coordinates, as in 3D Gaussian
Splatting, so a threshold does not depend on resolution. The default 2e-4 is the paper's value and
is not tuned here. Cloning is not image-preserving: two copies with alpha `a` composite to
`1 - (1 - a)^2`, and a test pins that down.

**Broke.** A new test first required identical parameter gradients from two backward passes on 4
threads, and failed. 194 of 200 repeated pairs differed, by at most 6e-14 in double, because
per-thread buffers are summed in scheduling order; on 1 thread none differed. The test now uses 1
thread.

**Measured** on a cloud Linux VM (4 threads, Intel Xeon at 2.80 GHz, GCC 13.3.0), not the Apple
M3:

- `make test`: screen-space gradient against central finite differences in double, 48 values,
  relative L2 error 3.09e-08.
- `make all test smoke` passes with GCC and Clang, `make sanitize` with GCC (Clang's ASan runtime
  is not installed on this VM; CI runs that job). The densify and pruning tests pass under
  ThreadSanitizer.
- No training or speed numbers, since training does not use cloning yet. `web/data` was not
  regenerated.

## 2026-12-28: splitting

**Done.** `split_select` picks large Gaussians above the gradient threshold, and `append_children`
replaces each with two whose means are sampled from the parent and whose axes are 1.6 times
smaller. It reuses `append_copies`, `Adam::extend` and `compact`, so children start with zero
moments and survivors keep theirs. The trainer does not call it yet.

**Choices.** A child mean is `mu + R (scale * z)`, with `z` standard normal, so it has the
parent's covariance `R S S^T R^T` without a matrix factorization. The split and clone size limits
are both 0.02, so no Gaussian gets both. The 1.6 factor is from the 3D Gaussian Splatting paper
and is not tuned here. Splitting changes the image. `std::normal_distribution` differs between
standard libraries, so one seed need not give the same children on macOS and Linux.

**Measured** on a cloud Linux VM (4 threads, Intel Xeon at 2.30 GHz, GCC 13.3.0), not the Apple
M3:

- `make test`: 40,000 children of an anisotropic, rotated parent have a mean offset of 0.0039
  (as a fraction of the longest axis) and a largest covariance error of 0.0055 (as a fraction of
  its square). The bounds, 0.02 and 0.03, were set from the sampling error before running.
- `make all test smoke` passes with GCC and Clang, `make sanitize` with GCC. The densify tests
  pass under ThreadSanitizer.
- No training or speed numbers. `web/data` was not regenerated.

## 2026-12-29: density control in the trainer

**Done.** `density_control.hpp` runs one clone, split and prune step over the parameters and both
Adam moments, and resets opacity. The trainer calls it behind `--densify-every` and
`--reset-opacity-every`, both off by default. When the count changes, each timeline snapshot
after the first carries one source index per Gaussian, and the viewer grows new Gaussians out of
their parent. With the flags off, a single-threaded 300-step run writes the same timeline, splat
file and test view, byte for byte, as before this change.

**Broke.** The viewer's replay could start at a slightly negative time, when the first frame's
timestamp was earlier than the `performance.now()` taken in `play()`, and the frame loop then
threw and stopped. `main` does the same in headless Chromium. The time is now clamped.

**Measured** on a cloud Linux VM (4 threads, Intel Xeon at 2.10 GHz, GCC 13.3.0), not the Apple
M3. Ground truth is the procedural scene rendered by this engine. `./build/train` with the flags
shown, 3,000 steps, one seed, one run each; 8 held-out views.

| flags | Gaussians | PSNR, dB | depth AbsRel | depth d<1.05 | ms per step |
|---|---:|---:|---:|---:|---:|
| (none) | 8,000 | 30.47 | 0.0097 | 0.983 | 46.9 |
| `--densify-every 100` | 27,067 | 32.46 | 0.0083 | 0.991 | 101.9 |
| `--densify-every 100 --reset-opacity-every 500` | 25,957 | 32.20 | 0.0087 | 0.988 | 101.0 |
| `--n 27067` (fixed count) | 27,067 | 32.05 | 0.0077 | 0.992 | 150.7 |

- Most of the 2 dB over the baseline comes from having more Gaussians. At equal final count,
  densifying is 0.4 dB better in color and worse in depth.
- The opacity reset made every score slightly worse in this run.
- Every initial Gaussian (scale 0.05) is above the 0.02 split limit, so splits far outnumber
  clones. No threshold was tuned.
- The fixed 27,067 run spent 16 ms per step in Adam, against 1.4 ms in the densified run. I have
  not found out why; subnormal Adam moments are one guess.
