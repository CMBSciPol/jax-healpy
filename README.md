# jax-healpy

**jax-healpy**: A JAX-based implementation of HEALPix functions for high-performance scientific computing.

This project provides a comprehensive JAX-native implementation of HEALPix (Hierarchical Equal Area isoLatitude Pixelization) functions, designed for modern scientific computing with GPU acceleration, automatic differentiation, and seamless integration with machine learning workflows.

[![PyPI version](https://img.shields.io/pypi/v/jax-healpy)](https://pypi.org/project/jax-healpy/)
[![Python versions](https://img.shields.io/pypi/pyversions/jax-healpy)](https://pypi.org/project/jax-healpy/)
[![License](https://img.shields.io/github/license/CMBSciPol/jax-healpy)](https://github.com/CMBSciPol/jax-healpy/blob/main/LICENSE)
[![CI](https://github.com/CMBSciPol/jax-healpy/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/CMBSciPol/jax-healpy/actions/workflows/ci.yml?query=branch%3Amain)
[![Documentation](https://img.shields.io/readthedocs/jax-healpy/latest)](https://jax-healpy.readthedocs.io/en/latest/)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24751501.svg)](https://doi.org/10.5281/zenodo.24751501)

## Key Features

- **🚀 GPU Acceleration**: Leverage JAX's XLA compilation on CPUs and GPUs, with pixel functions up to 1000 times faster than healpy on GPU
- **🔄 Automatic Differentiation**: Full support for forward and reverse-mode automatic differentiation
- **📊 Vectorized Operations**: Efficient batch processing of HEALPix operations
- **🔧 HEALPix Compatibility**: Drop-in replacement for many healpy functions
- **🌐 Spherical Harmonics**: Differentiable spherical harmonic transforms computed by ducc0 on CPU and by s2fft on GPU, which agree with healpy to 1e-12
- **🎯 Clustering Tools**: Advanced clustering algorithms for astronomical data analysis

## Installation

### Prerequisites

First, install JAX following the [official documentation](https://jax.readthedocs.io/en/latest/installation.html) for your target architecture (CPU/GPU).

### Install jax-healpy

Install via PyPI:

```bash
pip install jax-healpy
```

If JAX is not already installed, this command installs its CPU version.

The spherical harmonic transforms are computed by an additional library, which depends on the device and is installed by an extra:

```bash
# On CPU: ducc0
pip install "jax-healpy[cpu]"

# On an NVIDIA GPU: s2fft with its CUDA plugin, and JAX, here with CUDA 13 (or cuda12)
pip install "jax-healpy[cuda13]"
```

The extras `cuda12` and `cuda13` require an s2fft more recent than 1.5.0, its latest release, whose transforms of polarization are wrong by a few percent on HEALPix maps, and which has no CUDA plugin. Until this version is released ([#121](https://github.com/CMBSciPol/jax-healpy/issues/121)), install s2fft and its plugin from GitHub, which requires git, a C++ compiler and the CUDA toolkit:

```bash
pip install jax-healpy "jax[cuda13]" "s2fft @ git+https://github.com/astro-informatics/s2fft" \
    "s2fft-cuda13-plugin @ git+https://github.com/astro-informatics/s2fft#subdirectory=plugins/s2fft-cuda/cuda13"
```

## Quick Start

```python
import jax.numpy as jnp
import jax_healpy as hp
import jax

# Create a HEALPix map
nside = 64
npix = hp.nside2npix(nside)

# Convert pixel indices to sky coordinates
pixels = jnp.arange(npix)
theta, phi = hp.pix2ang(nside, pixels)

# Convert sky coordinates back to pixels
recovered_pixels = hp.ang2pix(nside, theta, phi, nest=False)

# Spherical harmonics transform (requires the cpu or the gpu extra)
skymap = jax.random.normal(jax.random.PRNGKey(0), (npix,))
alm = hp.map2alm(skymap, lmax=128)
reconstructed_map = hp.alm2map(alm, nside=nside, lmax=128)
```

## Numerical Precision

jax-healpy follows JAX's precision setting and **does not enable 64-bit precision on import** (since v0.7). By default JAX uses 32-bit.

**We recommend enabling 64-bit precision** for almost all uses, and the spherical harmonic transforms of s2fft, on GPU, require it. Do it before the first array operation:

```python
import jax

jax.config.update('jax_enable_x64', True)  # process-wide
# or scope it locally:
with jax.enable_x64(True):
    ...
```

32-bit precision matches healpy only at very small `nside`. Even at moderate resolution (e.g. `nside = 256`), float32 rounding shifts points across pixel boundaries, so angle<->pixel conversions and neighbour/interpolation results start to diverge from healpy. Use 32-bit only for small maps or when memory/throughput is the priority and exact healpy agreement is not required.

64-bit is **required** when `nside > 8192`: pixel indices exceed the int32 range, so 32-bit computations overflow and may raise errors, or silently return wrong results. jax-healpy will try to emit a warning in this case.

Pixel-index dtypes track `nside` regardless of the x64 flag: int32 for `nside <= 8192`, int64 above.

## Performance Benchmarks

Execution time of the pixel functions on 10 million points, relative to jax-healpy on GPU in 32-bit precision:

**Test System:**
- CPU: Intel(R) Xeon(R) Gold 2648 @ 2.50GHz
- GPU: NVIDIA Tesla V100-SXM2-16GB

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/CMBSciPol/jax-healpy/main/docs/benchmarks/chart-darkbackground-n10000000.png">
  <img alt="Performance Benchmark" src="https://raw.githubusercontent.com/CMBSciPol/jax-healpy/main/docs/benchmarks/chart-default-n10000000.png">
</picture>

The pixel functions run about 10 times faster than healpy on CPU and up to 1000 times faster on GPU. The spherical harmonic transforms, computed by ducc0 on CPU and by s2fft on GPU, are not part of this benchmark.

## Documentation

Complete documentation is available at [jax-healpy.readthedocs.io](https://jax-healpy.readthedocs.io/)

- [Getting Started Guide](https://jax-healpy.readthedocs.io/en/latest/user-guide/getting-started/)
- [Differences from healpy](https://jax-healpy.readthedocs.io/en/latest/user-guide/differences-from-healpy/)
- [API Reference](https://jax-healpy.readthedocs.io/en/latest/api/pixelfunc/)

## Contributing

We welcome contributions! Please see our [Contributing Guide](CONTRIBUTING.md) for details on:

- Setting up the development environment
- Code style and testing requirements
- Submitting pull requests
- Reporting issues

## Citation

<!-- --8<-- [start:citation] -->
If you use jax-healpy in your research, please cite:

```bibtex
@software{jax_healpy,
    author = {Chanial, Pierre and Kabalan, Wassim and Biquard, Simon and Morshed, Magdy and Basyrov, Artem},
    doi = {10.5281/zenodo.24751501},
    license = {GPL-3.0-or-later},
    title = {{jax-healpy: Differentiable implementation of HEALPix functions and extensions in JAX}},
    url = {https://github.com/CMBSciPol/jax-healpy},
    year = {2026}
}
```
<!-- --8<-- [end:citation] -->

## License

This project is licensed under the GNU General Public License v3.0 - see the [LICENSE](LICENSE) file for details.

## Acknowledgments

jax-healpy is developed within the [SciPol](https://scipol.in2p3.fr/) project, funded by the
[European Research Council](https://erc.europa.eu/) (ERC) of the [European Union](https://european-union.europa.eu/),
with the support of the [CNRS](https://www.cnrs.fr/).

- Built on [JAX](https://github.com/google/jax) for high-performance computing
- Compatible with [HEALPix](https://healpix.jpl.nasa.gov/) pixelization scheme
- Integrates with [ducc0](https://pypi.org/project/ducc0/) and [s2fft](https://github.com/astro-informatics/s2fft) for spherical harmonics
- Inspired by the original [healpy](https://github.com/healpy/healpy) package
