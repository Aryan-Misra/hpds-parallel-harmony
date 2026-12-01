#!/bin/bash
# Quick check on a GPU node: builds the CUDA and MPI+CUDA programs and runs them on the test input.
#SBATCH --job-name=hh-smokegpu
#SBATCH --partition=gpu-v100
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=2
#SBATCH --cpus-per-task=2
#SBATCH --gres=gpu:2
#SBATCH --time=00:20:00
#SBATCH --output=logs/%x_%j.out

export NEED_CUDA=1
source $SLURM_SUBMIT_DIR/scripts/athena/common.sh harmony_cuda harmony_mpi_cuda
export OMPI_MCA_opal_cuda_support=0 UCX_TLS=^cuda_copy,cuda_ipc,gdr_copy HWLOC_COMPONENTS=-cuda,-nvml,-opencl,-rsmi
TT=$DATA/test/song_01
OK=1
./harmony_cuda --take $TT/take_01.wav --lead $TT/lead.wav --impl cuda --yin direct --reps 1 --verify \
    --truth $TT/take_01.truth | tee smoke.log
grep -q "f0_max_cents=0.000000 .*dtw_same_input_exact=1 .*psola_same_input_exact=1" smoke.log || OK=0
printf "%s %s\n%s %s\n" $TT/take_01.wav $TT/lead.wav $TT/take_02.wav $TT/lead.wav > m.txt
X="-x OMPI_MCA_opal_cuda_support -x UCX_TLS -x HWLOC_COMPONENTS"
for L in "mpirun -np 2 --bind-to none $X" "mpirun -np 2 --mca pml ob1 --mca btl self,vader,tcp --bind-to none $X" "srun --mpi=pmix -n 2" "srun -n 2"; do
    echo "TRY: $L"
    if timeout 300 $L ./harmony_mpi_cuda --manifest m.txt --backend cuda --reps 1 > mpi.log 2>&1 && grep -q "MPITIME.*failed=0" mpi.log; then
        cat mpi.log; echo "SMOKE MPIGPU OK with: $L"; MPIOK=1; break
    fi
    head -8 mpi.log
done
[ "${MPIOK:-0}" = "1" ] || OK=0
if [ $OK = 1 ]; then echo "SMOKE GPU PASSED"; else echo "SMOKE GPU FAILED"; exit 1; fi
