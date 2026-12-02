# Spherical Harmonic Functions

Spherical harmonic transforms between HEALPix maps and spherical harmonic coefficients
\(a_{\ell m}\), power spectra and beam smoothing.

!!! note
    The transforms require a library that is installed by an extra dependency: ducc0 on CPU
    (`pip install "jax-healpy[cpu]"`) or s2fft on NVIDIA GPU (`pip install "jax-healpy[cuda13]"`, or
    `cuda12` for CUDA 12). See the
    [installation](../user-guide/installation.md#spherical-harmonic-transforms).

## Transform backends

The transforms are computed by one of two libraries, selected by the `method` argument of the
functions:

| `method` | Library | Extra | Runs on |
|---|---|---|---|
| `'ducc0'` | [ducc0](https://pypi.org/project/ducc0/), in C++ | `cpu` | CPU, on all the physical cores |
| `'jax'` | [s2fft](https://github.com/astro-informatics/s2fft), in JAX | `cuda12` or `cuda13` | CPU and GPU |
| `'jax_cuda'` | s2fft, with the CUDA kernels of its plugin | `cuda12` or `cuda13` | NVIDIA GPU |

With any of them, the functions can be compiled by `jax.jit`, batched by `jax.vmap` and
differentiated, and they return the same results to rounding errors. The transforms of s2fft
require `lmax >= 2 * nside - 1` and raise a `NotImplementedError` below, whereas those of ducc0,
like those of healpy, accept any `lmax`. The transforms of s2fft also require 64-bit precision, and
raise a `RuntimeError` without it, whereas those of ducc0 run in the precision of JAX.

By default:

1. `'jax_cuda'` is used when the computations run on a GPU and the CUDA plugin of s2fft is
   installed, as the extras `cuda12` and `cuda13` install it;
2. otherwise, `'ducc0'` is used if ducc0 is installed. Its transforms run on the CPU, also when
   the computations run on a GPU, to and from which the data are then transferred;
3. otherwise, `'jax'` is used.

The device is the default one of JAX, which `jax.default_device` can change: on a machine with
a GPU, the transforms computed within `with jax.default_device(jax.devices('cpu')[0])` use ducc0.
If ducc0 is installed but cannot be imported, the transforms raise its `ImportError` instead of
falling back to s2fft: the installation has to be fixed, or another method passed. On CPU, the
transforms of ducc0 are two to three orders of magnitude faster than the JAX ones, which run on a
single core, and they are compiled in a fraction of a second: when the transforms of s2fft are
used on CPU because ducc0 is missing, a warning recommends to install it. It is not emitted when
`method='jax'` is requested.

The functions that do not transform anything, such as `alm2cl`, `almxfl`, `synalm` or `gauss_beam`,
need none of these libraries.

ducc0 uses one thread per physical core available to the process: the hardware threads of a core
(simultaneous multithreading, or hyper-threading) compete for its resources and make the transforms
up to twice slower. On Linux, the physical cores are read from the CPU topology; elsewhere, ducc0
uses all the logical CPUs. The environment variable `DUCC0_NUM_THREADS` or, if it is not set,
`OMP_NUM_THREADS` sets the number of threads instead.

`'jax_cuda'` shortens the compilation of the transforms on GPU. It requires the CUDA plugin of
s2fft, which the extras `cuda12` and `cuda13` install. With a version of s2fft that has these
options, jax-healpy sets them when it is imported, so that the kernels of the plugin compute both
the Fourier transforms along the rings and the Legendre step, with the classical recursion in
$\ell$:

| Option of s2fft | Value |
|---|---|
| `S2FFT_EXP_PM_PSHT_ENABLE` | `True` |
| `S2FFT_EXP_PM_PSHT_LEGENDRE` | `True` |
| `S2FFT_EXP_PM_PSHT_LEGENDRE_PRICE_MCEWEN` | `False` |

An option whose environment variable is set keeps the value that s2fft read from it when it was
imported: `S2FFT_EXP_PM_PSHT_LEGENDRE=0`, for instance, computes the Legendre step in JAX. The
options are global to s2fft and are read when a transform is traced: a transform already
compiled keeps the options with which it was traced.

The maps to transform must be real: complex maps raise a `TypeError`.

## Layout of the coefficients

By default, the spherical harmonic coefficients $a_{\ell m}$ are stored in the layout of s2fft: a
two-dimensional array of shape `(lmax + 1, 2 * lmax + 1)`, whose element `[ell, m + lmax]` is
$a_{\ell m}$, for $-\ell \le m \le \ell$, the elements of $|m| > \ell$ being zero. The functions that
take or return coefficients have a `healpy_ordering` argument: with `healpy_ordering=True`, they
use the layout of healpy instead, a one-dimensional array of `(lmax + 1) * (lmax + 2) // 2`
elements that stores the coefficients of $m \ge 0$, ordered by $m$, then by $\ell$. The
coefficients of $m < 0$ follow from those of $m > 0$, since the maps are real:
$a_{\ell, -m} = (-1)^m a_{\ell m}^*$.

## Transforms

::: jax_healpy.sphtfunc.map2alm
::: jax_healpy.sphtfunc.alm2map
::: jax_healpy.sphtfunc.map2alm_spin
::: jax_healpy.sphtfunc.alm2map_spin

## Precomputations

::: jax_healpy.sphtfunc.precompute_temperature_harmonic_transforms
::: jax_healpy.sphtfunc.precompute_polarization_harmonic_transforms

## Power Spectra

::: jax_healpy.sphtfunc.anafast
::: jax_healpy.sphtfunc.alm2cl
::: jax_healpy.sphtfunc.synalm
::: jax_healpy.sphtfunc.synfast

## Smoothing and Beams

::: jax_healpy.sphtfunc.smoothing
::: jax_healpy.sphtfunc.smoothalm
::: jax_healpy.sphtfunc.almxfl
::: jax_healpy.sphtfunc.gauss_beam
::: jax_healpy.sphtfunc.pixwin

## Masks

::: jax_healpy.sphtfunc.bad_pixel_mask
