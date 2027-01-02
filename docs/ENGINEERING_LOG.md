# Engineering log

## 2027-01-02: D-SSIM in the training loss

**Done.** `--ssim W` trains on `(1 - W) L1 + W (1 - SSIM)`; it is off by default, so published
data and numbers do not change. As in the reference 3D Gaussian Splatting code, "D-SSIM" is
`1 - SSIM`, not half of it. The trainer now also prints held-out SSIM.

**Measured** on a cloud Linux VM (4 threads, Intel Xeon at 2.10 GHz, GCC 13.3.0), not the Apple
M3. Ground truth is the procedural scene rendered by this engine. `./build/train --seed S --ssim W`,
3,000 steps, 8,000 Gaussians, one run per row:

| seed | W | held-out PSNR, dB | held-out SSIM | depth AbsRel | depth d<1.05 | ms per step |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 0 | 30.46 | 0.97258 | 0.0097 | 0.983 | 37.9 |
| 1 | 0.2 | 30.78 | 0.97545 | 0.0094 | 0.987 | 46.2 |
| 2 | 0 | 30.51 | 0.97278 | 0.0092 | 0.990 | 38.7 |
| 2 | 0.2 | 30.70 | 0.97486 | 0.0086 | 0.992 | 48.2 |
| 3 | 0 | 30.38 | 0.97244 | 0.0093 | 0.987 | 42.0 |
| 3 | 0.2 | 30.66 | 0.97499 | 0.0090 | 0.986 | 48.7 |

- PSNR, SSIM and depth AbsRel improved on all three seeds, by a small amount. The SSIM gain is
  the least surprising, since it is what the loss optimizes.
- Worse: each step takes 16 to 25% longer, and depth d<1.05 dropped slightly on seed 3.
- Only W = 0.2 was tried.

**Checked.** Finite differences in double of the combined loss through the rasterizer: relative
L2 error at most 1.4e-07 over the five parameter groups. With the flag off, 1 thread, 300 steps
and `-ffp-contract=off`, the timeline, splat file, a test view, the log and the manifest (timing
aside) are identical to the previous commit.

## 2027-01-01: a faster SSIM blur

**Done.** Both blur passes now add one weighted tap to a whole output row at a time, not all 11
taps to one pixel. The inner loop walks contiguous memory and the compiler can vectorize it. The
column pass no longer jumps a full image row between reads. Added reference-test sizes narrower
than, equal to and just above the 11-pixel window.

**What changed in the output.** With `-ffp-contract=off`, value and gradient are bit-identical to
the previous code (GCC, float and double, ten sizes from 1 x 1 to 640 x 480). With the default
flags GCC's results differ in rounding: at most 2.2e-08 in the value and 2.3e-07 relative L2 in
the gradient for float. Clang's are bit-identical. My reading is that GCC fuses multiply-add
differently in the two loop shapes.

**Measured** on a cloud Linux VM (4 threads, Intel Xeon at 2.10 GHz, GCC 13.3.0), not the Apple
M3, and not the same VM as the entry below. `./build/test_ssim --time`, random images, float,
each run a median of 21, three alternating before and after runs:

| size | threads | value ms, before to after | value and gradient ms, before to after |
|---|---:|---:|---:|
| 256 x 192 | 1 | 10.6-10.8 to 2.5-3.1 | 17.2-17.4 to 4.0-4.2 |
| 256 x 192 | 4 | 4.8-4.9 to 2.5-2.6 | 8.1-8.3 to 4.3-4.7 |
| 640 x 480 | 1 | 68.1-68.9 to 16.1-17.1 | 110.6-111.1 to 27.0-27.9 |
| 640 x 480 | 4 | 24.3-25.0 to 11.3-11.7 | 41.6-43.4 to 20.2-20.9 |

- At 256 x 192, 4 threads are now no faster than 1. Thread wake-up cost and the serial per-pixel
  loops are my guess; I did not profile it.

## 2026-12-30: SSIM and its gradient

**Done.** `ssim.hpp`: mean SSIM with an 11 x 11 Gaussian window (sigma 1.5) and a hand-derived
gradient with respect to the first image. The trainer does not use it yet; the loss term is the
next step. Taken before spherical harmonics, which needs the parameter arrays that the open
density-control pull request changes.

**Choice.** The image is zero outside its borders, as in the reference 3D Gaussian Splatting
loss. That makes the blur its own transpose, so the backward pass reuses it. The cost is that
statistics near a border include zeros.

**Measured** on a cloud Linux VM (4 threads, Intel Xeon at 2.30 GHz, GCC 13.3.0), not the Apple
M3:

- `make test`: gradient against central finite differences in double, relative L2 error 5.0e-08
  on 17 x 13 and 8.4e-09 on 7 x 5 (smaller than the window). Value against a brute-force 2D
  window sum, difference at most 2e-15. Float against double on 96 x 64: gradient relative
  difference 3.4e-07.
- `./build/test_ssim --time`, random images, float, median of 21, two runs:

| size | threads | value ms | value and gradient ms |
|---|---:|---:|---:|
| 256 x 192 | 1 | 8.3 | 13.4 to 13.5 |
| 256 x 192 | 4 | 4.0 to 4.7 | 6.8 to 8.3 |
| 640 x 480 | 1 | 55.1 to 55.9 | 88.8 to 89.9 |
| 640 x 480 | 4 | 20.9 to 22.3 | 38.7 to 39.0 |

- This is not cheap. At 256 x 192 on 4 threads it would be a noticeable part of a training step,
  and the blur has not been optimized.
- `make all test smoke` passes with GCC and Clang, `make sanitize` with GCC, and the SSIM tests
  pass under ThreadSanitizer. No training results, and `web/data` is unchanged.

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
