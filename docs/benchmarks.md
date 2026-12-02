# Benchmarks

The directory `benchmarks/` of the repository holds two benchmarks, which compare jax-healpy
with healpy: one of the pixel functions and one of the spherical harmonic transforms.
[Running the benchmarks](#running-the-benchmarks) explains how to run them.

## Pixel functions

The pixel functions, benchmarked on 10 million points against healpy, run about 10 times faster
on CPU and up to 1000 times faster on GPU. The times are relative to those of jax-healpy on GPU in
32-bit precision, on an Intel Xeon Gold 2648 and an NVIDIA Tesla V100:

![Benchmark of the pixel functions](benchmarks/chart-default-n10000000.png#only-light){ width="600" .centered }
![Benchmark of the pixel functions](benchmarks/chart-darkbackground-n10000000.png#only-dark){ width="600" .centered }

## Spherical harmonic transforms

The transforms are timed on a GPU node of the Jean Zay supercomputer (IDRIS), with one NVIDIA
H100 80 GB and the 24 cores of an Intel Xeon Platinum 8468 that come with it. healpy and ducc0
compute on the 24 cores (`OMP_NUM_THREADS=24`), and the transforms of s2fft on the GPU.

Each transform is called through jax-healpy, with `healpy_ordering=True`, on a map or on
coefficients of a random map of unit variance, in 64-bit precision, with
`lmax = 3 * nside - 1` and, for `map2alm`, `iter=3`. The data are on the GPU, so that the times of
ducc0 include the transfers between the GPU and the CPU. healpy, timed in the same process before
JAX is imported, is the reference. The libraries are a development version of jax-healpy 0.10.0,
JAX 0.12.0.1, s2fft 1.5.1.dev16, from its repository and built with its CUDA extension, ducc0
0.42.0 and healpy 1.20.1.

The time per call is the minimum over calls repeated for at least one second, up to 50 calls:

![Time per call of the spherical harmonic transforms](benchmarks/sphtfunc-calls-default-nvidia-h100-80gb-hbm3-gpu-precision64.png#only-light){ .centered }
![Time per call of the spherical harmonic transforms](benchmarks/sphtfunc-calls-darkbackground-nvidia-h100-80gb-hbm3-gpu-precision64.png#only-dark){ .centered }

The first call includes the tracing and the compilation of the transform, without a persistent
compilation cache:

![Time of the first call of the spherical harmonic transforms](benchmarks/sphtfunc-first-call-default-nvidia-h100-80gb-hbm3-gpu-precision64.png#only-light){ .centered }
![Time of the first call of the spherical harmonic transforms](benchmarks/sphtfunc-first-call-darkbackground-nvidia-h100-80gb-hbm3-gpu-precision64.png#only-dark){ .centered }

On this node:

- **ducc0 is the fastest method.** Its calls are 6.6 to 44 times shorter than those of s2fft on
  the GPU, transfers included, and its first call typically takes 0.1 s more than the next ones,
  except the first transform of ducc0 in the process, which takes 8.4 s: on a GPU node,
  `method='ducc0'` computes the transforms faster than the default method, `'jax'`. ducc0 is up to
  4 times slower than healpy at nside 64, and up to 2.3 times faster at nside 2048.
- **`'jax'` and `'jax_cuda'` take the same time per call**, within 12%. The CUDA kernel of s2fft
  shortens the compilation instead: the first call of `'jax_cuda'` is 5.9 to 41 times shorter
  than that of `'jax'`. At nside 1024, the first `map2alm` of a polarized map takes 68 s with
  `'jax_cuda'` and 25 minutes with `'jax'`.
- **Batches and gradients.** Under `jax.vmap`, a batch of 64 maps divides the time per map of
  `'jax_cuda'` by 4.5 to 8.9 at nside 64, and by 1.4 to 2.1 at nside 256. The gradient of a
  transform, under `jax.grad`, takes 1.6 to 2 times as long as the transform.
- **Memory.** At nside 4096, `'jax_cuda'` computes `alm2map` of a temperature map in 232 s, with
  a peak of 42 GiB on the GPU, and fails on the other transforms: it runs out of memory for
  the polarized maps, and the creation of the cuFFT plans of `map2alm` fails.
- **Precision.** The benchmark runs in 64-bit precision, where the maps of s2fft differ from those
  of healpy by $3 \times 10^{-8}$ at most, at nside 2048, and those of ducc0 by
  $5 \times 10^{-10}$. In 32-bit precision, the error of the transforms of s2fft grows with the
  resolution: the maps of `alm2map`, of unit variance, differ from those of healpy by 0.005 at
  nside 64, 0.1 at nside 256 and 6 to 9 at nside 1024, and the coefficients of `map2alm`, of
  typical size 0.001 at nside 1024, by 100 there.

The charts are drawn from the results of the Slurm jobs 647990 (healpy, ducc0 and `'jax'`) and
718696 (healpy and `'jax_cuda'`), in
[`docs/benchmarks/`](https://github.com/CMBSciPol/jax-healpy/tree/main/docs/benchmarks). The
figures on batches, gradients, memory and precision come from the same jobs and from the job
718697.

## Running the benchmarks

The benchmarks are the two groups of commands of `python -m benchmarks`, run from the root of the
repository: `pixelfunc` and `sphtfunc`. In each group, `run` times the functions and writes the
results to a YAML file in `benchmarks/results/`, which git ignores, and `chart` draws the results
of this directory, in a light and a dark style. `--help` lists the options of each command.

The pixel functions of healpy and those of jax-healpy are timed in separate processes, so that
the threads of JAX do not compete with those of healpy:

```bash
uv run python -m benchmarks pixelfunc run healpy
uv run python -m benchmarks pixelfunc run jax-healpy --precision 32
uv run python -m benchmarks pixelfunc chart
```

The transforms are timed for each method of jax-healpy, on the default device of JAX, and for
healpy, before JAX is imported. The `cpu` extra installs ducc0 and the `gpu` extra s2fft:

```bash
export OMP_NUM_THREADS=8  # the threads of healpy and ducc0
uv run --extra cpu --extra gpu python -m benchmarks sphtfunc run --nside 64 128 256 --methods healpy ducc0 jax
uv run --extra cpu --extra gpu python -m benchmarks sphtfunc run --nside 64 256 --methods ducc0 jax --batch 4 16 --grad
uv run --extra cpu --extra gpu python -m benchmarks sphtfunc chart
```

A method that the environment or the device does not support, such as `'jax_cuda'` without a GPU,
is reported as failed, and `--fail-on-error` then makes the command fail. The peak memory of the
GPU is that of the process since its start: to measure that of a single transform, run it alone,
with `--nside` and `--cases`.

`benchmarks/slurm/` holds the Slurm jobs of the charts above, made for a node of Jean Zay with
four H100: a short check, `sphtfunc-smoke.slurm`, which fails if a transform fails, the single
transforms, `sphtfunc-gpu.slurm`, their batches and gradients, `sphtfunc-gpu-batch.slurm`, and the
transforms of healpy and ducc0 on a CPU node, `sphtfunc-cpu.slurm`. Their comments say what to
adapt to another cluster. They are submitted from the root of the repository, with the account
of the project:

```bash
mkdir -p benchmarks/results
sbatch -A <account> benchmarks/slurm/sphtfunc-smoke.slurm
sbatch -A <account> --dependency=afterok:<id of the smoke job> benchmarks/slurm/sphtfunc-gpu.slurm
```

The charts of this page are drawn from the results that it cites:

```bash
uv run python -m benchmarks sphtfunc chart docs/benchmarks/sphtfunc-h100-*.yaml --output-dir docs/benchmarks
uv run python -m benchmarks pixelfunc chart --output-dir docs/benchmarks
```
