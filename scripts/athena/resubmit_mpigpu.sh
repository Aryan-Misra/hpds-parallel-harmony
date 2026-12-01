#!/bin/bash
# Resubmits only the MPI + CUDA experiments (section 4 of submit_all.sh), without dependencies.
#   scancel -u $USER -n hh-mpigpu
#   bash scripts/athena/resubmit_mpigpu.sh
cd "$(dirname "$0")/../.."
mkdir -p logs
[ -f data/batch/weak_96.txt ] || { echo "data/batch is missing: run submit_all.sh first"; exit 1; }
EX="--exclude=athena522"
for run in gpu-a100:1:1 gpu-a100:1:2 gpu-a100:1:4 gpu-v100:1:1 gpu-v100:1:2 gpu-v100:2:2 gpu-v100:3:2; do
    IFS=: read -r part nodes g <<< "$run"
    sbatch -p $part $EX -N $nodes --ntasks-per-node=$g --gres=gpu:$g scripts/athena/mpi_gpu.slurm
done
echo "MPI+CUDA jobs submitted. Check with: squeue -u \$USER"
