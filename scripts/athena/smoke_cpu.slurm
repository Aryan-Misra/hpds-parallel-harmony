#!/bin/bash
# Quick check on a CPU node: builds the CPU and MPI programs and runs them on the small test input.
# Exits with an error if anything fails, so the experiment jobs (which depend on it) do not start.
#SBATCH --job-name=hh-smokecpu
#SBATCH --partition=cpu
#SBATCH --nodes=2
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=4
#SBATCH --time=00:20:00
#SBATCH --output=logs/%x_%j.out

source $SLURM_SUBMIT_DIR/scripts/athena/common.sh harmony_cpu harmony_mpi
export OMP_NUM_THREADS=4
TT=$DATA/test/song_01
OK=1
OMP_NUM_THREADS=4 ./harmony_cpu --take $TT/take_01.wav --lead $TT/lead.wav --impl omp --reps 1 --verify \
    --truth $TT/take_01.truth | tee smoke.log
grep -q "dtw_same_input_exact=1 .*psola_same_input_exact=1" smoke.log || OK=0
printf "%s %s\n%s %s\n" $TT/take_01.wav $TT/lead.wav $TT/take_02.wav $TT/lead.wav > m.txt
for L in "mpirun -np 2 --map-by ppr:1:node --bind-to none -x OMP_NUM_THREADS" "srun --mpi=pmix -n 2" "srun -n 2"; do
    echo "TRY: $L"
    if timeout 300 $L ./harmony_mpi --manifest m.txt --backend omp --reps 1 > mpi.log 2>&1 && grep -q "nodes=2" mpi.log && grep -q "failed=0" mpi.log; then
        cat mpi.log; echo "SMOKE MPI OK with: $L"; MPIOK=1; break
    fi
    head -5 mpi.log
done
[ "${MPIOK:-0}" = "1" ] || OK=0
if [ $OK = 1 ]; then echo "SMOKE CPU PASSED"; else echo "SMOKE CPU FAILED"; exit 1; fi
