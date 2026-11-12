#!/bin/bash
# A short run of the benchmark of the spherical harmonic transforms on a GPU, which fails if a
# transform fails: submit the long jobs after it, with --dependency=afterok:<id of this job>.
#
# Submit it from the root of the repository, with the account of the project:
#
#     mkdir -p benchmarks/results
#     sbatch -A <account> benchmarks/slurm/sphtfunc-smoke.slurm
#
# The directives fit a node of four H100 GPUs of Jean Zay: adapt the constraint, the QoS and the
# number of cores per GPU to the cluster. PYTHON is the interpreter of an environment of the
# repository with ducc0, s2fft and JAX for CUDA, as made by
# `uv sync --extra cpu --extra gpu --group cuda`. The method jax_cuda needs s2fft built with its
# CUDA extension.
#
#SBATCH --job-name=sphtfunc-smoke
#SBATCH --constraint=h100
#SBATCH --qos=qos_gpu_h100-dev
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=24           # the cores of the node shared by its GPUs
#SBATCH --hint=nomultithread
#SBATCH --time=00:30:00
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

set -e
BENCH="$PYTHON -u -m benchmarks sphtfunc run --nside 16 64 --batch 4 --grad --min-time 0.2 --fail-on-error"
$BENCH --methods healpy ducc0 jax jax_cuda --output $OUT-x64.yaml
$BENCH --methods jax jax_cuda --precision 32 --output $OUT-x32.yaml
