#!/bin/bash
# Submits every experiment on athena.hprc.vcu.edu. Run from the project folder (~/HPDS_Harmony):
#   bash scripts/athena/submit_all.sh
# The data-generation job runs first; all other jobs wait for it (afterok dependency).
# When "squeue -u $USER" is empty:   cat logs/hh-*.out > athena_run.log
#
# Node athena522 (gpu-a100) is excluded: CUDA programs fail on all of its GPUs (found in Assignment 2).

cd "$(dirname "$0")/../.."
mkdir -p logs
EX="--exclude=athena522"

GEN=$(sbatch --parsable scripts/athena/gen_data.slurm)
echo "gen_data job $GEN"
# quick build + correctness checks on a CPU node and a GPU node; the experiments only start if both pass
SC=$(sbatch --parsable --dependency=afterok:$GEN scripts/athena/smoke_cpu.slurm)
SG=$(sbatch --parsable --dependency=afterok:$GEN $EX scripts/athena/smoke_gpu.slurm)
echo "smoke test jobs $SC (CPU) and $SG (GPU)"
DEP="--dependency=afterok:$GEN:$SC:$SG"

# 1. 28 cores of one CPU node (nodes have 128 cores and are shared): correctness, serial baselines,
#    OpenMP strong scaling, DTW tile sizes
sbatch $DEP scripts/athena/cpu_scaling.slurm

# 2. MPI + OpenMP
#   hybrid split of one node: ranks x threads = 1x28, 2x14, 4x7, 7x4, 14x2, 28x1
for rc in 1:28 2:14 4:7 7:4 14:2 28:1; do
    IFS=: read -r r c <<< "$rc"
    MEM=$(( r * 800 > 4096 ? r * 800 : 4096 ))M   # about 0.6 GB per rank for a 4-minute take
    sbatch $DEP -N 1 --mem=$MEM --ntasks-per-node=$r --cpus-per-task=$c --export=ALL,EXP=hybrid,MANIFESTS=batch/weak_96.txt,SCHEDS=lpt scripts/athena/mpi_cpu.slurm
done
#   strong scaling over nodes (4 ranks x 7 threads per node), with the three schedules
for n in 2 4 8; do
    sbatch $DEP -N $n --ntasks-per-node=4 --cpus-per-task=7 --export=ALL,EXP=strong,MANIFESTS=batch/weak_96.txt,SCHEDS="lpt block cyclic" scripts/athena/mpi_cpu.slurm
done
sbatch $DEP -N 1 --ntasks-per-node=4 --cpus-per-task=7 --export=ALL,EXP=strong,MANIFESTS=batch/weak_96.txt,SCHEDS="block cyclic" scripts/athena/mpi_cpu.slurm
#   weak scaling: 24 takes per node
sbatch $DEP -N 1 --ntasks-per-node=4 --cpus-per-task=7 --export=ALL,EXP=weak,MANIFESTS=batch/weak_24.txt,SCHEDS=lpt scripts/athena/mpi_cpu.slurm
sbatch $DEP -N 2 --ntasks-per-node=4 --cpus-per-task=7 --export=ALL,EXP=weak,MANIFESTS=batch/weak_48.txt,SCHEDS=lpt scripts/athena/mpi_cpu.slurm

# 3. one GPU of each generation
for part in gpu-v100 gpu-a100 gpu-h100; do
    sbatch $DEP -p $part $EX scripts/athena/gpu_sweep.slurm
done

# 4. MPI + CUDA, as partition:nodes:GPUs per node
for run in gpu-a100:1:1 gpu-a100:1:2 gpu-a100:1:4 gpu-v100:1:1 gpu-v100:1:2 gpu-v100:2:2 gpu-v100:3:2; do
    IFS=: read -r part nodes g <<< "$run"
    sbatch $DEP -p $part $EX -N $nodes --ntasks-per-node=$g --gres=gpu:$g scripts/athena/mpi_gpu.slurm
done

echo "All jobs submitted. Check with: squeue -u \$USER"
echo "When the list is empty: cat logs/hh-*.out > athena_run.log"
