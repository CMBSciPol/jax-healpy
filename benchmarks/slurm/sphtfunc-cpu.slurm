#!/bin/bash
# The benchmark of the spherical harmonic transforms of healpy and ducc0 on the cores of a CPU node,
# for several numbers of threads, and of the batches and gradients of ducc0.
#
# Submit it from the root of the repository, with the account of the project:
#
#     mkdir -p benchmarks/results
#     sbatch -A <account> benchmarks/slurm/sphtfunc-cpu.slurm
#
# The directives fit a CPU node of 40 cores of Jean Zay: adapt the QoS and the number of cores to
# the cluster. PYTHON is the interpreter of an environment of the repository with ducc0, as made by
# `uv sync --extra cpu`.
#
#SBATCH --job-name=sphtfunc-cpu
#SBATCH --qos=qos_cpu-dev
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=40           # the whole node
#SBATCH --hint=nomultithread
#SBATCH --time=02:00:00
#SBATCH --output=benchmarks/results/%x-%j.out

set -x
git log -1 --format='%H %s'   # git may not be available once the modules are purged
command -v module > /dev/null && module purge
lscpu | grep -E 'Model name|^CPU\(s\)|Socket|NUMA node\(s\)'

PYTHON=${PYTHON:-.venv/bin/python}
OUT=benchmarks/results/${SLURM_JOB_NAME}-${SLURM_JOB_ID}
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK}   # the threads of healpy and ducc0
export JAX_PLATFORMS=cpu                        # even if the environment holds the CUDA plugin of JAX
unset JAX_COMPILATION_CACHE_DIR                 # the time of the first call includes the compilation

BENCH="$PYTHON -u -m benchmarks sphtfunc run"
$BENCH --nside 64 128 256 512 1024 2048 --methods healpy ducc0 --output $OUT-x64.yaml
# 24 threads are the share of the cores of a GPU job on a node of four H100
for threads in 1 4 10 24; do
    OMP_NUM_THREADS=$threads $BENCH --nside 1024 --methods healpy ducc0 --output $OUT-threads-$threads.yaml
done
$BENCH --nside 64 128 256 512 --methods ducc0 --batch 4 16 64 --output $OUT-batch-x64.yaml
$BENCH --nside 64 256 1024 --methods ducc0 --grad --output $OUT-grad-x64.yaml
# Last, as it may not fit in the time limit
$BENCH --nside 4096 --methods healpy ducc0 --max-repeat 3 --output $OUT-x64-4096.yaml
