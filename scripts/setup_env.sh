#!/bin/bash
# Sourced by every Slurm script. Loads gcc, Open MPI and CUDA on Athena and sets ARCH to the
# compute capability of the node's GPU (so CUDA code is compiled for exactly that GPU).
# Module names come from Athena: gcc/10.5.0; mpi/openmpi-4.1.8 on CPU nodes, 4.1.6 on GPU nodes; cuda.

module load gcc/10.5.0 2>/dev/null
if ! command -v mpicxx >/dev/null 2>&1; then
    for m in mpi/openmpi-4.1.8 mpi/openmpi-4.1.6; do
        module load $m 2>/dev/null && command -v mpicxx >/dev/null 2>&1 && break
    done
fi
if [ "${NEED_CUDA:-0}" = "1" ] && ! command -v nvcc >/dev/null 2>&1; then
    for m in cuda cuda/12 nvhpc; do
        module load $m 2>/dev/null && command -v nvcc >/dev/null 2>&1 && break
    done
    if ! command -v nvcc >/dev/null 2>&1; then
        for d in /usr/local/cuda /usr/local/cuda-*; do
            if [ -x "$d/bin/nvcc" ]; then export PATH="$d/bin:$PATH"; export LD_LIBRARY_PATH="$d/lib64:$LD_LIBRARY_PATH"; break; fi
        done
    fi
fi
CAP=$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader 2>/dev/null | head -1 | tr -d '. ')
if [ -n "$CAP" ]; then export ARCH="-arch=sm_$CAP"; else export ARCH="-arch=native"; fi

echo "ENV host=$(hostname) gcc=$(gcc -dumpversion 2>/dev/null) mpicxx=$(command -v mpicxx) nvcc=$(command -v nvcc) arch=$ARCH cpus=$(nproc) gpu=$(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | head -1)"
