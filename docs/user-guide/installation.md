# Installation

This page provides detailed installation instructions for jax-healpy.

## Prerequisites

jax-healpy requires Python 3.11 or later, and JAX. If JAX is not already installed,
`pip install jax-healpy` installs its CPU version. To run on a GPU or a TPU, install JAX as
described in its [installation guide](https://docs.jax.dev/en/latest/installation.html).

## Installation

Wheels are available on PyPI:

```bash
pip install jax-healpy
```

### Spherical Harmonic Transforms

The spherical harmonic transforms are computed by an additional library, which depends on the device
on which the computations run. Each one is installed by an extra dependency:

| Extra | Library | Transforms |
|---|---|---|
| `cpu` | [ducc0](https://pypi.org/project/ducc0/), in C++ | on CPU, on all the physical cores |
| `cuda12`, `cuda13` | [s2fft](https://github.com/astro-informatics/s2fft), in JAX, with its CUDA plugin | on NVIDIA GPU, with CUDA 12 or 13 |

```bash
# On CPU
pip install "jax-healpy[cpu]"

# On an NVIDIA GPU, with CUDA 13
pip install "jax-healpy[cuda13]"
```

The extras `cuda12` and `cuda13` also install the GPU version of JAX for this version of CUDA,
`jax[cuda12]` or `jax[cuda13]`, as described in its
[installation guide](https://docs.jax.dev/en/latest/installation.html), and the CUDA plugin of s2fft,
which `method='jax_cuda'` requires. An environment holds only one of them. With them, the transforms
that run on the GPU use `method='jax_cuda'` by default, and the others ducc0, if it is installed (see
the [transform backends](../api/sphtfunc.md#transform-backends)).

!!! warning "The extras `cuda12` and `cuda13` currently require s2fft from GitHub"
    s2fft 1.5.0, its latest release, computes the transforms of polarization on HEALPix maps with errors
    of a few percent, which [s2fft#387](https://github.com/astro-informatics/s2fft/pull/387) fixes, and
    it has no CUDA plugin. The extras require a more recent version, which is not released yet
    ([#121](https://github.com/CMBSciPol/jax-healpy/issues/121)). Meanwhile, the commands that request them fail with
    `No matching distribution found for s2fft>1.5.0`. s2fft and its plugin can be installed from GitHub
    instead:

    ```bash
    pip install jax-healpy "jax[cuda13]" "s2fft @ git+https://github.com/astro-informatics/s2fft" \
        "s2fft-cuda13-plugin @ git+https://github.com/astro-informatics/s2fft#subdirectory=plugins/s2fft-cuda/cuda13"
    ```

    They are then built from their sources, which requires git, a C++ compiler and, for the plugin, the
    CUDA toolkit.

The transforms of s2fft also run on CPU, but they are two to three orders of magnitude slower there than
those of ducc0: without ducc0, jax-healpy uses them and emits a warning. See the
[transform backends](../api/sphtfunc.md#transform-backends).

## Developer Installation

Contributions are welcome. To set up a development environment in which the tests can be run and the
documentation can be built, clone the repository and use [uv](https://docs.astral.sh/uv/):

```bash
git clone https://github.com/CMBSciPol/jax-healpy.git
cd jax-healpy
uv sync --extra cpu

# With NVIDIA CUDA 13 support
uv sync --extra cpu --extra cuda13
```

See the [contributing guide](../contributing.md) for more details.

## Verifying Installation

Test your installation:

```python
import jax
import jax.numpy as jnp
import jax_healpy as hp

print(f'JAX version: {jax.__version__}')
print(f'JAX backend: {jax.default_backend()}')
print(f'Available devices: {jax.devices()}')

# Test basic functionality
nside = 32
pixels = jnp.arange(100)
theta, phi = hp.pix2ang(nside, pixels)
print(f'Successfully converted {len(pixels)} pixels to coordinates')
```

## Troubleshooting

### JAX Not Found

```
ModuleNotFoundError: No module named 'jax'
```

**Solution**: Install JAX according to your hardware configuration (see the [prerequisites](#prerequisites)).

### GPU Not Detected

```python
print(jax.devices())  # Should show GPU devices
```

**Solution**: Ensure that the NVIDIA driver is properly installed and that JAX was installed with GPU support,
as described in its [installation guide](https://docs.jax.dev/en/latest/installation.html).

### Out of Memory Errors

See the memory management section of the [performance tips](performance-tips.md).

### Import Errors with ducc0 or s2fft

If the spherical harmonic transforms raise an `ImportError`, install the extra dependency of the device
on which they run:

```bash
# On CPU
pip install "jax-healpy[cpu]"

# On an NVIDIA GPU, with CUDA 13
pip install "jax-healpy[cuda13]"
```

The extras `recommended` and `gpu` of the previous versions no longer exist: `recommended` is
replaced by `cpu`, and `gpu` by `cuda12` and `cuda13`.

### No Matching Distribution Found for s2fft

```
ERROR: No matching distribution found for s2fft>1.5.0
```

**Solution**: the extras `cuda12` and `cuda13` require a version of s2fft that is not released yet.
Install s2fft and its CUDA plugin from GitHub, as described in the section on the
[spherical harmonic transforms](#spherical-harmonic-transforms).

### Getting Help

If you encounter issues:

1. Search the existing [GitHub issues](https://github.com/CMBSciPol/jax-healpy/issues)
2. Create a new issue with:
   - Your system configuration
   - Python and JAX versions
   - Complete error message
   - Minimal reproduction example
