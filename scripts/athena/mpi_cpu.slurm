#!/bin/bash
# MPI + OpenMP on Athena CPU nodes: the whole batch of takes distributed over MPI ranks.
# Nodes, ranks per node and threads per rank come from the sbatch command line (submit_all.sh):
#   sbatch -N <nodes> --ntasks-per-node=<R> --cpus-per-task=<C> \
#          --export=ALL,MANIFESTS="batch/weak_96.txt",SCHEDS="lpt",EXP=strong scripts/athena/mpi_cpu.slurm
#SBATCH --job-name=hh-mpi
#SBATCH --partition=cpu
#SBATCH --mem=4G
#SBATCH --hint=nomultithread
#SBATCH --time=01:30:00
#SBATCH --output=logs/%x_%j.out

source $SLURM_SUBMIT_DIR/scripts/athena/common.sh harmony_mpi
P=$SLURM_NTASKS
R=$SLURM_NTASKS_PER_NODE
C=${SLURM_CPUS_PER_TASK:-1}
NODES=$SLURM_JOB_NUM_NODES
export OMP_NUM_THREADS=$C OMP_PROC_BIND=close OMP_PLACES=cores
MANIFESTS=${MANIFESTS:-batch/weak_96.txt}
SCHEDS=${SCHEDS:-lpt}
EXP=${EXP:-mpi}

# Find a launch command that works on this cluster (checked on the small test input)
printf "%s %s %s\n" "$DATA/test/song_01/take_01.wav" "$DATA/test/song_01/lead.wav" "$DATA/test/song_01/take_01.truth" > test_manifest.txt
X="-x OMP_NUM_THREADS -x OMP_PROC_BIND -x OMP_PLACES"
LAUNCHERS=("mpirun -np $P --map-by ppr:$R:node:PE=$C --bind-to core $X"
           "mpirun -np $P --bind-to none $X"
           "srun --mpi=pmix -n $P --cpus-per-task=$C"
           "srun -n $P --cpus-per-task=$C")
LAUNCH=""
for L in "${LAUNCHERS[@]}"; do
    echo "TRY LAUNCHER: $L"
    if timeout 300 $L ./harmony_mpi --manifest test_manifest.txt --backend omp --reps 1 > try.log 2>&1 && grep -q MPITIME try.log; then
        LAUNCH="$L"; echo "LAUNCHER OK: $L"; break
    fi
    grep -m 3 -i -E "error|abort|not found|failed" try.log
done
[ -z "$LAUNCH" ] && { echo "NO WORKING LAUNCHER"; head -30 try.log; exit 1; }

for man in $MANIFESTS; do
    for sch in $SCHEDS; do
        echo "RUN exp=$EXP machine=$MACHINE backend=omp nodes=$NODES ranks=$P ranks_per_node=$R threads=$C schedule=$sch manifest=$man"
        # run from the project folder: the manifests list paths relative to it (data/batch/...)
        (cd $SRC && timeout 1800 $LAUNCH $WORK/harmony_mpi --manifest $DATA/$man --backend omp --schedule $sch --reps $REPS)
    done
done
echo "MPI DONE"
