#!/bin/bash
# One GPU: correctness of every CUDA variant, then all variants on all four song lengths.
# The partition (gpu-v100, gpu-a100, gpu-h100) is chosen on the sbatch command line.
#SBATCH --job-name=hh-gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:1
#SBATCH --time=01:00:00
#SBATCH --output=logs/%x_%j.out

export NEED_CUDA=1
source $SLURM_SUBMIT_DIR/scripts/athena/common.sh harmony_cuda
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
H=./harmony_cuda
S=$DATA/sizes
TT=$DATA/test/song_01

# 1. correctness: each GPU variant against the serial code (and accuracy vs. the ground truth)
for yin in fft direct; do
    for dtw in naive:32 tiled:16 tiled:32 tiled:64; do
        echo "RUN exp=gpuverify machine=$MACHINE impl=cuda yin=$yin dtw=${dtw%%:*} tile=${dtw##*:}"
        $H --take $TT/take_01.wav --lead $TT/lead.wav --impl cuda --yin $yin --dtw ${dtw%%:*} --tile ${dtw##*:} \
           --reps 1 --verify --truth $TT/take_01.truth
    done
done
# 2. all variants x all sizes
for song in 01 02 03 04; do
    T=$S/song_$song/take_01.wav; L=$S/song_$song/lead.wav
    for yin in fft direct; do
        for dtw in naive:32 tiled:16 tiled:32 tiled:64; do
            echo "RUN exp=gpu machine=$MACHINE impl=cuda yin=$yin dtw=${dtw%%:*} tile=${dtw##*:} song=$song"
            timeout 900 $H --take $T --lead $L --impl cuda --yin $yin --dtw ${dtw%%:*} --tile ${dtw##*:} --reps $REPS
        done
    done
done
echo "GPU DONE"
