# Changelog

All notable changes to jax-healpy will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/2.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Changed

- **Breaking:** the `gpu` extra is replaced by `cuda12` and `cuda13`, which install s2fft with its CUDA plugin, which `method='jax_cuda'` requires, and JAX for CUDA 12 or 13: `pip install "jax-healpy[gpu]" "jax[cuda13]"` becomes `pip install "jax-healpy[cuda13]"`. Like the `gpu` extra, they require an s2fft more recent than 1.5.0, which is not released yet (#122)
- **Breaking:** in 32-bit precision, the transforms of s2fft, `method='jax'` and `'jax_cuda'`, raise a `RuntimeError`, as s2fft no longer computes its Wigner-d recursions without 64-bit precision. They lost accuracy as the resolution grew, with relative differences to healpy of $10^{-4}$ at nside 64. The transforms of ducc0 still run in 32-bit precision (#122)
- The default method of the transforms depends on the CUDA plugin of s2fft. It is `'jax_cuda'` when the computations run on a GPU and the plugin is installed, as the extras `cuda12` and `cuda13` install it. Otherwise it is `'ducc0'` if ducc0 is installed, including on a GPU, from which the data are transferred to the CPU. Before, the default on a GPU was `'jax'`, and without s2fft an `ImportError` was raised (#123)
- With a version of s2fft that has the options `S2FFT_EXP_PM_PSHT_ENABLE`, `S2FFT_EXP_PM_PSHT_LEGENDRE` and `S2FFT_EXP_PM_PSHT_LEGENDRE_PRICE_MCEWEN`, jax-healpy sets them to `True`, `True` and `False` when it is imported, unless their environment variables are set: `'jax_cuda'` then computes the Fourier transforms along the rings and the Legendre step on the CUDA kernels of s2fft (#123)

## [0.10.0] - 2026-12-02

### Changed

- `pix2loc`, `pix2ang` and `pix2vec` in the RING ordering compute on 32-bit pixel indices when `nside` allows it, as in the NESTED ordering: under x64, on a CPU without AVX-512, `pix2loc` runs up to three times faster (#108)

### Fixed

- The error that `find_kmeans_clusters` raises when `n_regions` exceeds `max_centroids` names the function and gives both values, instead of a `get_clusters` function and a `comp_sep` module that are not in jax-healpy (#102)
- `normalize_by_first_occurrence` numbers the labels from 0 in the order of their first occurrence, whatever their number: with fewer distinct labels than `n_regions`, the first one was numbered `n_regions` minus their number, and with more, the first ones were merged into 0. The labels met after the first `n_regions` ones become `UNSEEN` (#105)
- `pix2loc`, `pix2ang` and `pix2vec` raise a `TypeError` for pixel indices that are not integers, instead of truncating them in the NESTED ordering (#108)

## [0.9.0] - 2026-11-17

### Added

- `method='ducc0'`: the spherical harmonic transforms are computed by the C++ library ducc0, on all the physical cores of the CPU (or as many threads as `DUCC0_NUM_THREADS` or `OMP_NUM_THREADS` sets). On CPU, they are two to three orders of magnitude faster than the transforms of s2fft, and they can be compiled, batched and differentiated like them. This backend is the default one on CPU, including within `jax.default_device` on a machine with a GPU, when ducc0 is installed, which the new `cpu` extra does: `pip install "jax-healpy[cpu]"` (#66)
- `method` argument of `smoothing` (#66)

### Changed

- **Breaking:** the `recommended` extra is replaced by one extra per library of spherical harmonic transforms: `cpu` installs ducc0 and `gpu` installs s2fft. `pip install "jax-healpy[recommended]"` becomes `pip install "jax-healpy[cpu]"` on CPU and `pip install "jax-healpy[gpu]"` on GPU (#66)
- The `gpu` extra requires an s2fft more recent than 1.5.0, its latest release, whose transforms of polarization are wrong by a few percent on HEALPix maps ([s2fft#387](https://github.com/astro-informatics/s2fft/pull/387)). Until this version is released, `pip install "jax-healpy[gpu]"` fails unless s2fft is installed from GitHub in the same command: see the installation page (#66)
- The transforms of ducc0 accept any `lmax`, like those of healpy. Those of s2fft require `lmax >= 2 * nside - 1`, which `alm2map`, `alm2map_spin` and `synfast` now check as `map2alm` does: they raise a `NotImplementedError` naming the backend, instead of an `AssertionError` of s2fft, or, for `synfast`, a `ValueError` (#66)
- s2fft is no longer required on CPU: the transforms of ducc0 run without it, and `alm2cl`, `almxfl`, `smoothalm` and `synalm` do not need any optional library (#66)
- Without ducc0, the transforms still run on CPU with s2fft, and a `UserWarning` recommends installing the `cpu` extra. It is emitted once, and not when `method='jax'` is requested (#66)
- The polarized `synalm` and `synfast` correlate the T, E and B alms with a Cholesky factorization, as healpy, instead of a matrix square root: they run on GPU and are differentiable (#58)
- `synalm` draws only the alms of m ≥ 0 and ℓ ≥ m, instead of four times as many random numbers: it runs about three times faster for a single spectrum and twice as fast for polarization. With the Cholesky factorization, the realizations differ from the previous ones for a given PRNG key (#58)
- The warning about 32-bit precision is a `UserWarning`, emitted once when a pixel function or a spherical harmonic transform is first called, instead of a log message at import: enabling 64-bit precision after importing jax-healpy no longer triggers it, nor the similar warning of s2fft (#54)
- On polarized maps, `map2alm`, `map2alm_spin`, `anafast` and `smoothing` take about 40 % less time to run and to compile: the spin −s coefficients are deduced from the spin +s ones instead of being transformed (#65)
- `precompute_polarization_harmonic_transforms` returns only the coefficients of the spin 2 transforms, instead of a tuple with those of spin −2, which no transform uses (#65)

### Fixed

- Importing jax-healpy no longer ignores all the Python warnings of the process, a side effect of importing s2fft (#54)
- The transforms of complex maps raise a `TypeError`: the imaginary part of a scalar map was ignored, and the E and B coefficients of complex Q and U maps were wrong (#65)
- `method='jax_healpy'` raises a `ValueError` instead of failing during the compilation: this backend of s2fft cannot be compiled, and it transforms polarization as two scalar fields (#65)
- `alm2map` infers `lmax` from the size of the alms when it is not given, as documented and as in healpy, instead of assuming `3 * nside - 1`; `smoothalm` infers it correctly for a batch of alms (#57)
- `synalm` and `synfast` draw float64 alms from weakly typed or integer spectra when 64-bit precision is enabled, instead of complex64 alms that the spherical harmonic transforms rejected (#51)
- The polarized `synfast` no longer swaps the E and B modes for an even `lmax`: all the alms of negative m drawn by `synalm` had the wrong sign (#51)
- The gradient of `synalm` and `synfast` with respect to the spectra is finite where they vanish, as the monopole and dipole of the CMB, instead of NaN (#58)
- `synalm` and `synfast` raise a `ValueError` for a negative spectrum or a covariance matrix of the spectra that is not positive semi-definite, instead of returning NaN or, for a negative scalar spectrum, zero alms. Spectra traced by a JAX transformation give NaN alms (#58)

## [0.8.2] - 2026-09-28

### Changed

- Faster `get_interp_weights` (#34)

## [0.8.1] - 2026-09-25

### Changed

- `nside2npix` raises `ValueError` on an invalid nside (#25)
- `isnsideok` and `isnpixok` return a Python `bool` for scalar inputs; booleans, zero, infinite and NaN values are invalid (#25)
- `equinox` and `optax` are no longer dependencies; `numpy>=2.0` is (#28)
- Faster pixel functions (#25)

## [0.8] - 2026-09-24

### Added

- `pix2loc` and `loc2pix`: pixel ↔ (cos θ, sin θ, φ) conversions, without trigonometric round trips (#22)
- NEST ordering for `ang2pix`, `pix2ang`, `vec2pix`, `pix2vec`, `loc2pix` and `pix2loc` (#23)

### Fixed

- `ang2pix` and `vec2pix` use sin θ near the poles (|z| > 0.99), as Healpix C++ does, so near-pole directions at high nside no longer land in the wrong pixel (#22)

## [0.7.1] - 2026-08-12

### Added

- `bad_pixel_mask`, exported at top level (#20)
- `get_interp_weights(..., with_centers=True)` also returns the neighbours' centers as an `InterpCenters` pytree (#21)

### Changed

- **Breaking:** `map2alm` and `map2alm_spin` take a `bad_mask` argument instead of inspecting pixel values, which keeps them linear; maps with `UNSEEN` or non-finite pixels must be masked explicitly (#20)
- `mask_bad` uses healpy's tolerant comparison and is exported at top level (#14)
- `smoothing` restores masked pixels to `UNSEEN` in its output (#14)

## [0.7] - 2026-06-15

### Added

- Spherical harmonic transforms, including polarisation: `alm2map_spin`, `map2alm_spin`, `alm2cl`, `anafast`, `synalm`, `synfast`, `almxfl`, `smoothalm`, `smoothing`, `gauss_beam`, `pixwin` (#4)
- `precompute_temperature_harmonic_transforms` and `precompute_polarization_harmonic_transforms` (#4)
- Clustering examples in the documentation (#1)

### Changed

- **Breaking:** importing jax-healpy no longer enables 64-bit precision; a warning is emitted instead (#5)
- **Breaking:** drop Python 3.10, require JAX 0.10+ (#6)
- `ang2vec`, `vec2ang`, `pix2vec` and `get_all_neighbours` preserve batch dimensions (#2)
- Pixel indices are `int32` for nside ≤ 8192 (#5)
- Build with hatchling and hatch-vcs (#8)
- Unsupported arguments raise `NotImplementedError` (#10)

### Removed

- No-op `verbose` and `inplace` arguments of the spherical harmonic functions (#4)

### Fixed

- Importing jax-healpy no longer initialises the JAX backend (#7)

## [0.6] - 2025-10-10

### Fixed

- `CITATION.cff` metadata

## [0.5] - 2025-09-24

### Added

- `get_all_neighbours`
- `ud_grade`
- `get_nside`
- `estimate_disc_pixel_count` and `estimate_disc_radius`
- `UNSEEN` exported at top level

### Changed

- **Breaking:** clustering functions move to the `jax_healpy.clustering` subpackage; `get_clusters` is renamed `find_kmeans_clusters` and `from_cutout_to_fullmap` is renamed `get_fullmap_from_cutout`
- `query_disc` uses less memory

## [0.4] - 2025-07-25

### Fixed

- Documentation links and version

## [0.3] - 2025-07-25

### Added

- `get_interp_weights` and `get_interp_val`: bilinear interpolation for RING ordering
- `query_disc`
- K-means clustering and mask utilities: `KMeans`, `kmeans_sample`, `get_clusters`, `get_cutout_from_mask`, `from_cutout_to_fullmap`, `combine_masks`, `normalize_by_first_occurrence`, `shuffle_labels`
- Documentation on ReadTheDocs
- Citation file and license

## [0.2.1] - 2025-02-03

### Fixed

- Setuptools version for the release build

## [0.2] - 2025-02-03

### Added

- `map2alm` and `alm2map` (spin 0) through s2fft, with batched maps
- `ring2nest`, `nest2ring` and `reorder`
- Benchmarks against healpy
- Release workflow

### Changed

- s2fft is an optional dependency

## [0.1] - 2023-10-04

Initial tagged release.

### Added

- `pix2ang`, `ang2pix`, `pix2vec`, `vec2pix`, `ang2vec` and `vec2ang`
- `nside2npix`, `npix2nside`, `nside2order`, `order2nside`, `order2npix`, `npix2order`, `nside2resol` and `nside2pixarea`
- `isnsideok`, `isnpixok` and `maptype`

[unreleased]: https://github.com/CMBSciPol/jax-healpy/compare/v0.10.0...HEAD
[0.10.0]: https://github.com/CMBSciPol/jax-healpy/compare/v0.9.0...v0.10.0
[0.9.0]: https://github.com/CMBSciPol/jax-healpy/compare/v0.8.2...v0.9.0
[0.8.2]: https://github.com/CMBSciPol/jax-healpy/compare/v0.8.1...v0.8.2
[0.8.1]: https://github.com/CMBSciPol/jax-healpy/compare/v0.8...v0.8.1
[0.8]: https://github.com/CMBSciPol/jax-healpy/compare/v0.7.1...v0.8
[0.7.1]: https://github.com/CMBSciPol/jax-healpy/compare/v0.7...v0.7.1
[0.7]: https://github.com/CMBSciPol/jax-healpy/compare/v0.6...v0.7
[0.6]: https://github.com/CMBSciPol/jax-healpy/compare/v0.5...v0.6
[0.5]: https://github.com/CMBSciPol/jax-healpy/compare/v0.4...v0.5
[0.4]: https://github.com/CMBSciPol/jax-healpy/compare/v0.3...v0.4
[0.3]: https://github.com/CMBSciPol/jax-healpy/compare/v0.2.1...v0.3
[0.2.1]: https://github.com/CMBSciPol/jax-healpy/compare/v0.2...v0.2.1
[0.2]: https://github.com/CMBSciPol/jax-healpy/compare/v0.1...v0.2
[0.1]: https://github.com/CMBSciPol/jax-healpy/releases/tag/v0.1
