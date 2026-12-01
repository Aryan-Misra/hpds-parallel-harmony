#!/bin/bash
# MPI + CUDA: the batch of takes distributed over GPUs, one MPI rank per GPU.
#   sbatch -p <partition> -N <nodes> --ntasks-per-node=<G> --gres=gpu:<G> scripts/athena/mpi_gpu.slurm
#SBATCH --job-name=hh-mpigpu
#SBATCH --cpus-per-task=2
#SBATCH --time=01:00:00
#SBATCH --output=logs/%x_%j.out

export NEED_CUDA=1
source $SLURM_SUBMIT_DIR/scripts/athena/common.sh harmony_mpi_cuda
P=$SLURM_NTASKS
G=$SLURM_NTASKS_PER_NODE
NODES=$SLURM_JOB_NUM_NODES
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-1}
# only integers and timings go through MPI, so the MPI library's own GPU support is switched off
export OMPI_MCA_opal_cuda_support=0
export UCX_TLS=^cuda_copy,cuda_ipc,gdr_copy
export HWLOC_COMPONENTS=-cuda,-nvml,-opencl,-rsmi
echo "GPUS $(nvidia-smi -L 2>/dev/null | tr '\n' ';')"

printf "%s %s %s\n" "$DATA/test/song_01/take_01.wav" "$DATA/test/song_01/lead.wav" "$DATA/test/song_01/take_01.truth" > test_manifest.txt
X="-x OMP_NUM_THREADS -x OMPI_MCA_opal_cuda_support -x UCX_TLS -x HWLOC_COMPONENTS"
LAUNCHERS=("mpirun -np $P --map-by ppr:$G:node --bind-to none $X"
           "mpirun -np $P --mca pml ob1 --mca btl self,vader,tcp --bind-to none $X"
           "srun --mpi=pmix -n $P"
           "srun -n $P")
LAUNCH=""
for L in "${LAUNCHERS[@]}"; do
    echo "TRY LAUNCHER: $L"
    if timeout 300 $L ./harmony_mpi_cuda --manifest test_manifest.txt --backend cuda --reps 1 > try.log 2>&1 && grep -q MPITIME try.log; then
        LAUNCH="$L"; echo "LAUNCHER OK: $L"; break
    fi
    grep -m 3 -i -E "error|abort|unavailable|failed|not found" try.log
done
[ -z "$LAUNCH" ] && { echo "NO WORKING LAUNCHER"; head -30 try.log; exit 1; }

for man in batch/weak_96.txt; do
    echo "RUN exp=mpigpu machine=$MACHINE backend=cuda nodes=$NODES ranks=$P ranks_per_node=$G threads=1 schedule=lpt manifest=$man"
    # run from the project folder: the manifests list paths relative to it (data/batch/...)
    (cd $SRC && timeout 1800 $LAUNCH $WORK/harmony_mpi_cuda --manifest $DATA/$man --backend cuda --schedule lpt --reps $REPS)
done
echo "MPIGPU DONE"
