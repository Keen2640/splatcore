# Roadmap

Each unchecked box is one pull request: small enough to review, with a test that fails if it is
wrong. Work goes top to bottom. Items marked **needs Mac** or **needs owner** are skipped until
that is available.

Rules for every step:

- `make test` and `make sanitize` pass.
- A new differentiable path gets a finite-difference check in double precision.
- Speedups are measured before and after on the same machine, and the machine is named.
- Ground truth is still a procedural scene rendered by this engine. Results say so until
  structure from motion works on real photos.
- Features that change training results are off by default, so the published demo data and
  numbers only change when they are deliberately regenerated.

## 0. Foundation

- [x] Differentiable tile rasterizer, trainer with held-out evaluation, benchmark, viewer
- [x] CI: GCC and Clang builds, tests, a training smoke run, ASan and UBSan

## 1. CPU scaling

- [x] **Parallel radix sort.** LSD radix sort of (depth, id) pairs with per-block histograms,
      replacing the serial `std::sort`. *Test:* same output as `std::stable_sort` with duplicate
      keys, at 1, 2 and 8 threads. *Measure:* sort time and forward time, before and after.
- [ ] **Parallel tile binning.** Per-block tile counts, a prefix sum, then a scatter that keeps
      depth order. *Test:* `tile_offset` and `tile_list` equal the serial version's at every
      thread count. *Measure:* `make bench`, before and after.

## 2. Adaptive density control

- [ ] **Pruning.** Drop nearly transparent and oversized Gaussians, compacting parameters and
      Adam moments together. *Test:* removing Gaussians with opacity below `min_alpha` leaves the
      image bit-identical; each survivor keeps its own moments.
- [ ] **Clone.** Accumulate screen-space position gradients per Gaussian and duplicate small ones
      above a threshold. *Test:* the statistic matches finite differences; clones copy parameters
      and start with zero moments.
- [ ] **Split.** Replace large high-gradient Gaussians with two smaller ones sampled from the
      parent. *Test:* over many samples the children's means follow the parent's covariance.
- [ ] **Changing counts in the trainer and viewer.** Opacity reset, a densification schedule, and
      a timeline format that allows the count to change (snapshots now assume it is fixed).
      *Measure:* held-out PSNR and depth with and without densification.

## 3. View-dependent color

- [ ] **Degree-1 spherical harmonics.** Color depends on view direction, including the gradient
      with respect to the mean through that direction. Add a test scene with view-dependent color,
      since the current one has none. *Test:* finite differences; zero higher bands reproduce
      today's image.
- [ ] **Degrees 2 and 3.** With bands enabled progressively during training. *Test:* basis
      orthonormality by numerical integration, plus finite differences.
- [ ] **SH in the export and viewer.** *Test:* viewer matches the C++ render of the same camera;
      `?embed` still works.

## 4. D-SSIM

- [ ] **SSIM and its gradient.** 11 x 11 Gaussian window. *Test:* SSIM of an image with itself is
      1; finite differences on small images, including borders.
- [ ] **Loss term in the trainer.** `0.8 L1 + 0.2 D-SSIM` behind a flag. *Measure:* held-out PSNR
      and SSIM against L1 alone, including anything that gets worse.

## 5. Structure from motion, from scratch

Every step is tested on synthetic data with known answers.

- [ ] **Small linear algebra.** Jacobi eigen-solver and SVD, Cholesky solve. *Test:*
      reconstruction and orthogonality on random and rank-deficient matrices.
- [ ] **Feature detection.** Multi-scale corners with orientation. *Test:* detections repeat
      under a known rotation and scale.
- [ ] **Descriptors and matching.** Binary descriptors, ratio and cross checks. *Test:* precision
      of matches under a known homography.
- [ ] **Five-point essential matrix.** The minimal solver, with the polynomial and eigen routines
      it needs. *Test:* exact correspondences recover the true matrix among the candidates.
- [ ] **RANSAC.** Sampson error and adaptive iteration count. *Test:* recovers pose with a known
      fraction of outliers.
- [ ] **Pose and triangulation.** Decompose E, pick the solution with points in front of both
      cameras, triangulate. *Test:* rotation, translation direction and points match the truth.
- [ ] **Bundle adjustment.** Levenberg-Marquardt with the Schur complement. *Test:* Jacobians by
      finite differences; converges from perturbed cameras and points.
- [ ] **Incremental reconstruction.** Feature tracks, camera registration (PnP), then bundle
      adjustment over many views. *Test:* trajectory error on a rendered sequence.
- [ ] **Train from estimated cameras.** Initialize Gaussians from the sparse points. *Measure:*
      held-out scores against training with the true cameras.
- [ ] **Real captures.** (**needs owner**: photos or a chosen public dataset.)

## 6. WebGPU

- [ ] **WGSL forward rasterizer** in the viewer, with the WebGL2 path as fallback. *Test:* pixel
      difference against C++ reference renders.
- [ ] **WGSL radix sort.** *Test:* matches a CPU sort.
- [ ] **WGSL backward pass.** *Test:* gradients match the C++ reference.
- [ ] **Training in the browser.** Adam in WGSL and a training view.

## 7. Metal

- [ ] **Metal forward pass**, validated against the CPU reference. (**needs Mac**)
- [ ] **Metal backward pass and optimizer.** (**needs Mac**)
