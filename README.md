# splatcore

A differentiable 3D Gaussian Splatting renderer and trainer, written from scratch in C++20.
It has no autograd framework, no CUDA libraries and no third-party splatting code: the
forward rasterizer, the backward pass, the optimizer and the WebGL2 viewer are all in this repo.

**Live demo: [keen2640.github.io/splatcore](https://keen2640.github.io/splatcore/)**. It replays a
training run in your browser and compares predictions with ground truth on held-out cameras.

![Training replay: 8,000 random Gaussians partway through fitting the scene](docs/training-replay.jpg)

## What it does today

The trainer starts from 8,000 randomly placed gray Gaussians and fits them to 48 rendered
views of a procedural scene: a rainbow torus knot over a checkered disc. Eight more camera
angles are held back and never used for training. On those held-out cameras it scores two
predictions:

| Held-out metric (8 cameras, 256 x 192) | Random init | After 3,000 steps |
|---|---:|---:|
| Image PSNR | 11.61 dB | **30.26 dB** |
| Depth AbsRel (mean absolute relative error) | 14.0% | **0.99%** |
| Pixels with depth within 5% of the truth | 17.4% | **98.2%** |

Depth is never supervised. It comes out of the geometry the optimizer recovers from color
images alone. One training step (forward, backward, Adam) takes 14.0 ms on 8 CPU threads
of an Apple M3, so the full run takes about 42 seconds.

Every number above comes from `make train` and is written to `web/data/manifest.json`.

| Held-out view, color: ground truth left, prediction right | Same view, depth |
|---|---|
| ![](docs/heldout-compare.jpg) | ![](docs/heldout-depth.jpg) |

> The ground truth is a procedural scene rendered by the same engine, so these results test
> the renderer and optimizer, not a camera pipeline. Real photos need the structure-from-motion
> front end in the roadmap.

## Design

```
include/splat/
  math.hpp          small fixed-size linear algebra, quaternion -> rotation and its VJP
  scene.hpp         Gaussians (structure of arrays), pinhole camera, image
  rasterizer.hpp    forward, expected depth, backward (templated: float or double)
  thread_pool.hpp   persistent pool, dynamic-chunk parallel_for
  optim.hpp         Adam with per-group learning rates, L1 loss, PSNR
  prune.hpp         drop faint or oversized Gaussians, compact parameters and moments
  densify.hpp       screen-space gradient statistics, cloning, splitting
  density_control.hpp  one clone, split and prune step, and the opacity reset
  synthetic.hpp     procedural scenes and camera rigs
  io.hpp            PPM, the common 32-byte .splat format, timeline snapshots
tests/test_rasterizer.cpp   closed-form, occlusion, determinism and gradient checks
tests/test_pruning.cpp      pruning selection, unchanged images, Adam state
tests/test_densify.cpp      screen-gradient check, cloning and splitting
tools/train.cpp             trainer + held-out evaluation + viewer export
tools/bench.cpp             latency and thread-scaling benchmark
web/                        WebGL2 viewer (index.html, viewer.js, data/)
```

**Forward pass.** Each Gaussian has a mean, log-scales, a quaternion, an opacity logit and
color logits. Projection builds the 3D covariance `R S Sᵀ Rᵀ`, maps it through the
perspective Jacobian to a 2D covariance (EWA splatting), adds a 0.3 px low-pass, and inverts
it to a conic. Gaussians are depth-sorted once, then binned into 16 x 16 pixel tiles in CSR
form, so every tile's list comes out sorted front to back. Each tile composites its pixels
front to back and stops when transmittance drops below 1e-4. Projection and rasterization run
as parallel tasks, one per Gaussian and one per tile, so each maps directly onto a GPU kernel.

**Backward pass.** Hand-derived vector-Jacobian products, in reverse order:

1. compositing, walked back to front, recovering each transmittance from the final one;
2. alpha to opacity and to the 2D Gaussian falloff;
3. the falloff to the pixel-space mean and the conic;
4. the conic to the 2D covariance (`dΣ = -K G K`);
5. the 2D covariance to the 3D covariance and the projection Jacobian;
6. the Jacobian and pixel mean to the camera-space mean, then to the world mean;
7. the 3D covariance to scales and rotation, then through quaternion normalization.

Per-pixel gradients go into per-thread buffers (the CPU analogue of `atomicAdd`) and are
reduced per Gaussian.

**Correctness.** The rasterizer is templated on its scalar type, so the test suite runs it in
double precision and compares every analytic gradient of a 24-Gaussian, multi-tile scene with
central finite differences:

```
[backward] analytic gradients vs central finite differences (double)
  mean       params= 72  relative L2 error=2.73e-09
  log_scale  params= 72  relative L2 error=2.22e-08
  quat       params= 96  relative L2 error=3.17e-08
  opacity    params= 24  relative L2 error=2.50e-08
  color      params= 72  relative L2 error=2.97e-08
```

It also checks a single Gaussian against its closed form (max error 1.1e-16), that nearer
Gaussians occlude farther ones regardless of input order, that Gaussians behind the camera are
culled, and that 1 and 8 threads produce bit-identical images.

**Viewer.** `web/` renders the trained model in the browser with the same projection math
(the vertex shader reproduces the C++ conic and cutoffs). It replays 24 training snapshots with
interpolation, flies to any held-out camera, compares ground truth and prediction with a split
divider, and colors the scene by depth. Snapshots use a 20-byte quantized record, so the whole
run is 3.8 MB.

## Run it

Needs a C++20 compiler (developed with Apple clang 17; CI builds with GCC and Clang on Linux)
and Python 3 only to serve the viewer.

```bash
make test
```

```bash
make sanitize
```

```bash
make train
```

```bash
make bench
```

```bash
python3 -m http.server 5190 --directory web
```

Then open http://localhost:5190. `./build/train --out web/data` regenerates the viewer data;
see the top of `tools/train.cpp` for flags (`--iters`, `--n`, `--width`, `--height`, `--views`,
`--threads`, `--seed`). Density control is off by default; `--densify-every 100` turns it on.

## Benchmark

`make bench` on an Apple M3 (4 performance and 4 efficiency cores, 16 GB), 640 x 480, median of
7 runs. Random Gaussians, with scale shrinking as their count grows to keep screen coverage
similar.

| Gaussians | threads | forward ms | backward ms | total ms | speedup |
|---:|---:|---:|---:|---:|---:|
| 10,000 | 1 | 130.8 | 138.9 | 269.8 | 1.00x |
| 10,000 | 8 | 33.5 | 31.8 | 65.3 | 4.13x |
| 100,000 | 1 | 338.8 | 348.1 | 686.9 | 1.00x |
| 100,000 | 8 | 88.7 | 87.6 | 176.3 | 3.90x |
| 500,000 | 1 | 617.3 | 556.9 | 1174.3 | 1.00x |
| 500,000 | 8 | 218.4 | 164.9 | 383.2 | 3.06x |

Scaling flattens past 4 threads because the efficiency cores are slower, and at 500k Gaussians
the single-threaded global sort and tile binning become the bottleneck. Both are the first
targets below.

## Roadmap

The repo is the CPU reference for everything that follows: every GPU kernel gets checked
against it. [ROADMAP.md](ROADMAP.md) breaks these into small, testable steps.

- [x] Differentiable tile rasterizer, gradient-checked
- [x] Trainer with held-out color and depth evaluation
- [x] Benchmark and browser viewer with training replay
- [ ] Parallel radix sort and binning on the CPU (fixes the 500k scaling)
- [ ] Adaptive density control (clone, split, prune) and spherical-harmonic color
- [ ] D-SSIM loss term, as in the original 3D Gaussian Splatting method
- [ ] Metal compute port of forward and backward, validated against this reference
- [ ] Structure from motion from scratch: features, 5-point RANSAC, bundle adjustment with
      Levenberg-Marquardt, so a phone video becomes camera poses and starting points
- [ ] Real captures, evaluated against a reference implementation on a public dataset
- [ ] WebGPU trainer, so the viewer can train in the visitor's browser
