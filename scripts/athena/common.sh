#!/bin/bash
# Shared start of every job: copy the sources into a private build folder for this job (jobs never
# overwrite each other's programs), load the modules and build the requested targets.
#   source scripts/athena/common.sh <make targets...>

SRC=$SLURM_SUBMIT_DIR
DATA=$SRC/data
REPS=${REPS:-3}
MACHINE=${MACHINE:-athena}
WORK=$SRC/build/job_$SLURM_JOB_ID
mkdir -p $WORK
cp -r $SRC/src $SRC/Makefile $WORK/
cd $WORK
source $SRC/scripts/setup_env.sh
make "$@" ARCH="$ARCH" > build.log 2>&1 || { echo "BUILD FAILED"; tail -40 build.log; exit 1; }
echo "BUILD OK targets=$* job=$SLURM_JOB_ID nodes=$SLURM_JOB_NUM_NODES"
lscpu 2>/dev/null | grep -E "^Model name|^Socket|^Core|^Thread|^CPU\(s\)" | tr -s ' ' | sed 's/^/CPUINFO /'
