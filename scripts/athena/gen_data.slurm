#!/bin/bash
# Generates all datasets (about 1.5 GB) into ~/HPDS_Harmony/data. Run once, before the other jobs
# (submit_all.sh makes the other jobs wait for this one).
#SBATCH --job-name=hh-gendata
#SBATCH --partition=cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=28
#SBATCH --time=00:30:00
#SBATCH --output=logs/%x_%j.out

source $SLURM_SUBMIT_DIR/scripts/athena/common.sh gen_data
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
cd $SRC
mkdir -p data
for spec in "test 1 2 20 7" "sizes 4 1 15,60,240,480 3" "batch 12 8 60,120,180,240 11"; do
    set -- $spec
    if [ -f data/$1/manifest.txt ]; then echo "DATA $1 already exists"; continue; fi
    $WORK/gen_data --out data/$1 --songs $2 --takes $3 --lengths $4 --seed $5
done
# weak-scaling subsets of the batch: 24 takes (takes 1,5 of each song), 48 (takes 1,3,5,7), 96 (all).
# Every subset has the same mix of song lengths, so the work per take stays the same.
grep -E "take_0[15]\.wav" data/batch/manifest.txt > data/batch/weak_24.txt
grep -E "take_0[1357]\.wav" data/batch/manifest.txt > data/batch/weak_48.txt
cp data/batch/manifest.txt data/batch/weak_96.txt
wc -l data/batch/*.txt
du -sh data
echo "GENDATA DONE"
