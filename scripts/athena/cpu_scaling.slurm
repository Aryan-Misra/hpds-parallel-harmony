#!/bin/bash
# One CPU node, 28 cores: correctness checks, serial baselines and OpenMP strong scaling.
# The nodes have 128 cores and are shared, so the job asks for 28 physical cores (not the whole node).
#SBATCH --job-name=hh-cpu
#SBATCH --partition=cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=28
#SBATCH --mem=8G
#SBATCH --hint=nomultithread
#SBATCH --time=02:00:00
#SBATCH --output=logs/%x_%j.out

source $SLURM_SUBMIT_DIR/scripts/athena/common.sh harmony_cpu
export OMP_PROC_BIND=close OMP_PLACES=cores
H=./harmony_cpu
S=$DATA/sizes

# 1. correctness: every OpenMP variant against the serial code on the small test input
for yin in fft direct; do
    echo "RUN exp=verify machine=$MACHINE impl=omp yin=$yin size=20 threads=28"
    OMP_NUM_THREADS=28 $H --take $DATA/test/song_01/take_01.wav --lead $DATA/test/song_01/lead.wav --impl omp \
        --yin $yin --reps 1 --verify --truth $DATA/test/song_01/take_01.truth
done

for song in 01 02 03 04; do
    T=$S/song_$song/take_01.wav; L=$S/song_$song/lead.wav; TR=$S/song_$song/take_01.truth
    # 2. serial baselines (both YIN variants) and accuracy against the ground truth
    for yin in fft direct; do
        echo "RUN exp=serial machine=$MACHINE impl=serial yin=$yin song=$song threads=1"
        OMP_NUM_THREADS=1 $H --take $T --lead $L --impl serial --yin $yin --reps $REPS --truth $TR
    done
    # 3. OpenMP strong scaling
    for yin in fft direct; do
        for th in 1 2 4 7 14 28; do
            echo "RUN exp=omp machine=$MACHINE impl=omp yin=$yin song=$song threads=$th"
            OMP_NUM_THREADS=$th $H --take $T --lead $L --impl omp --yin $yin --reps $REPS
        done
    done
done

# 4. DTW tile size for the OpenMP wavefront (8-minute song, 28 threads)
T=$S/song_04/take_01.wav; L=$S/song_04/lead.wav
for tile in 16 32 64 128 256 512; do
    echo "RUN exp=omptile machine=$MACHINE impl=omp yin=fft song=04 threads=28 cpu_tile=$tile"
    OMP_NUM_THREADS=28 $H --take $T --lead $L --impl omp --cpu-tile $tile --reps $REPS
done
echo "CPU DONE"
