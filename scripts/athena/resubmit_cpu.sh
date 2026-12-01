#!/bin/bash
# Resubmits only the CPU experiments (sections 1 and 2 of submit_all.sh), without dependencies.
# Used when the data and smoke-test jobs have already finished, e.g. after cancelling CPU jobs that
# were waiting for whole free nodes:
#   scancel -u $USER -p cpu
#   bash scripts/athena/resubmit_cpu.sh [--mpi-only]
cd "$(dirname "$0")/../.."
mkdir -p logs
[ -f data/batch/weak_96.txt ] || { echo "data/batch is missing: run submit_all.sh first"; exit 1; }

# --mpi-only: only the MPI batch jobs (e.g. after a change that affects batch runs only)
[ "$1" = "--mpi-only" ] || sbatch scripts/athena/cpu_scaling.slurm
for rc in 1:28 2:14 4:7 7:4 14:2 28:1; do
    IFS=: read -r r c <<< "$rc"
    MEM=$(( r * 800 > 4096 ? r * 800 : 4096 ))M   # about 0.6 GB per rank for a 4-minute take
    sbatch -N 1 --mem=$MEM --ntasks-per-node=$r --cpus-per-task=$c --export=ALL,EXP=hybrid,MANIFESTS=batch/weak_96.txt,SCHEDS=lpt scripts/athena/mpi_cpu.slurm
done
for n in 2 4 8; do
    sbatch -N $n --ntasks-per-node=4 --cpus-per-task=7 --export=ALL,EXP=strong,MANIFESTS=batch/weak_96.txt,SCHEDS="lpt block cyclic" scripts/athena/mpi_cpu.slurm
done
sbatch -N 1 --ntasks-per-node=4 --cpus-per-task=7 --export=ALL,EXP=strong,MANIFESTS=batch/weak_96.txt,SCHEDS="block cyclic" scripts/athena/mpi_cpu.slurm
sbatch -N 1 --ntasks-per-node=4 --cpus-per-task=7 --export=ALL,EXP=weak,MANIFESTS=batch/weak_24.txt,SCHEDS=lpt scripts/athena/mpi_cpu.slurm
sbatch -N 2 --ntasks-per-node=4 --cpus-per-task=7 --export=ALL,EXP=weak,MANIFESTS=batch/weak_48.txt,SCHEDS=lpt scripts/athena/mpi_cpu.slurm
echo "CPU jobs submitted. Check with: squeue -u \$USER"
