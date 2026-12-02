#!/bin/bash
# The benchmark of the single spherical harmonic transforms on a GPU, in 64 and 32 bits, from
# nside 64 to 2048, then at nside 4096.
#
# Submit it from the root of the repository, with the account of the project:
#
#     mkdir -p benchmarks/results
#     sbatch -A <account> benchmarks/slurm/sphtfunc-gpu.slurm
#
# The directives fit a node of four H100 GPUs of Jean Zay: adapt the constraint, the QoS and the
# number of cores per GPU to the cluster. PYTHON is the interpreter of an environment of the
# repository with ducc0, s2fft and JAX for CUDA, as made by
# `uv sync --extra cpu --extra gpu --group cuda`. The method jax_cuda needs s2fft built with its
# CUDA extension.
#
#SBATCH --job-name=sphtfunc-gpu
#SBATCH --constraint=h100
#SBATCH --qos=qos_gpu_h100-t3
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=24           # the cores of the node shared by its GPUs
#SBATCH --hint=nomultithread
#SBATCH --time=12:00:00
#SBATCH --output=benchmarks/results/%x-%j.out

set -x
git log -1 --format='%H %s'   # git may not be available once the modules are purged
command -v module > /dev/null && module purge
nvidia-smi

PYTHON=${PYTHON:-.venv/bin/python}
OUT=benchmarks/results/${SLURM_JOB_NAME}-${SLURM_JOB_ID}
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK}   # the threads of healpy and ducc0
unset JAX_COMPILATION_CACHE_DIR                 # the time of the first call includes the compilation

$PYTHON -c "import jax, sys; device = jax.devices()[0]; print(device); sys.exit(device.platform != 'gpu')" || exit 1

BENCH="$PYTHON -u -m benchmarks sphtfunc run"
$BENCH --nside 64 128 256 512 1024 2048 --methods healpy ducc0 jax jax_cuda --output $OUT-x64.yaml
$BENCH --nside 64 128 256 512 1024 --methods jax jax_cuda --precision 32 --output $OUT-x32.yaml
# Last, as it may not fit in the memory of the GPU or in the time limit
$BENCH --nside 4096 --methods healpy ducc0 jax_cuda --max-repeat 3 --output $OUT-x64-4096.yaml
