#!/bin/bash
# The benchmark of the spherical harmonic transforms on a GPU, vmapped over batches of maps, and of
# their gradients. The method jax is not timed: its calls are those of jax_cuda, which compiles
# them faster.
#
# Submit it from the root of the repository, with the account of the project:
#
#     mkdir -p benchmarks/results
#     sbatch -A <account> benchmarks/slurm/sphtfunc-gpu-batch.slurm
#
# The directives fit a node of four H100 GPUs of Jean Zay: adapt the constraint, the QoS and the
# number of cores per GPU to the cluster. PYTHON is the interpreter of an environment of the
# repository with ducc0, s2fft and JAX for CUDA, as made by
# `uv sync --extra cpu --extra gpu --group cuda`. The method jax_cuda needs s2fft built with its
# CUDA extension.
#
#SBATCH --job-name=sphtfunc-gpu-batch
#SBATCH --constraint=h100
#SBATCH --qos=qos_gpu_h100-t3
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=24           # the cores of the node shared by its GPUs
#SBATCH --hint=nomultithread
#SBATCH --time=06:00:00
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

BENCH="$PYTHON -u -m benchmarks sphtfunc run --methods ducc0 jax_cuda"
$BENCH --nside 64 128 256 512 --batch 4 16 64 --output $OUT-batch-x64.yaml
$BENCH --nside 64 256 1024 --grad --output $OUT-grad-x64.yaml
