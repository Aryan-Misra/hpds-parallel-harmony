#!/bin/bash
# Supplementary runs on a desktop (used for the RTX 3060 column in the report). Same RUN/TIME log format
# as the Athena jobs, so scripts/parse_logs.py reads it too. Run from the project folder after
# "make cpu gpu data" (on Windows the programs end in .exe: EXE=.exe bash scripts/local_bench.sh).
#   bash scripts/local_bench.sh > local_run.log
EXE=${EXE:-}
REPS=${REPS:-5}
MACHINE=${MACHINE:-desktop}
NT=${NT:-$(nproc)}
S=data/sizes
TT=data/test/song_01
echo "ENV host=$(hostname) cpus=$(nproc) gpu=$(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | head -1)"
echo "BUILD OK targets=local job=local nodes=1"

for yin in fft direct; do
    echo "RUN exp=verify machine=$MACHINE impl=omp yin=$yin size=20 threads=$NT"
    OMP_NUM_THREADS=$NT ./harmony_cpu$EXE --take $TT/take_01.wav --lead $TT/lead.wav --impl omp --yin $yin \
        --reps 1 --verify --truth $TT/take_01.truth
    for dtw in naive:32 tiled:16 tiled:32 tiled:64; do
        echo "RUN exp=gpuverify machine=$MACHINE impl=cuda yin=$yin dtw=${dtw%%:*} tile=${dtw##*:}"
        ./harmony_cuda$EXE --take $TT/take_01.wav --lead $TT/lead.wav --impl cuda --yin $yin --dtw ${dtw%%:*} \
            --tile ${dtw##*:} --reps 1 --verify --truth $TT/take_01.truth
    done
done
for song in 01 02 03 04; do
    T=$S/song_$song/take_01.wav; L=$S/song_$song/lead.wav; TR=$S/song_$song/take_01.truth
    echo "RUN exp=serial machine=$MACHINE impl=serial yin=fft song=$song threads=1"
    OMP_NUM_THREADS=1 ./harmony_cpu$EXE --take $T --lead $L --impl serial --yin fft --reps $REPS --truth $TR
    for th in 1 2 4 8 16; do
        [ $th -gt $NT ] && continue
        echo "RUN exp=omp machine=$MACHINE impl=omp yin=fft song=$song threads=$th"
        OMP_NUM_THREADS=$th ./harmony_cpu$EXE --take $T --lead $L --impl omp --yin fft --reps $REPS
    done
    for yin in fft direct; do
        for dtw in naive:32 tiled:16 tiled:32 tiled:64; do
            echo "RUN exp=gpu machine=$MACHINE impl=cuda yin=$yin dtw=${dtw%%:*} tile=${dtw##*:} song=$song"
            ./harmony_cuda$EXE --take $T --lead $L --impl cuda --yin $yin --dtw ${dtw%%:*} --tile ${dtw##*:} --reps $REPS
        done
    done
done
echo "LOCAL DONE"
