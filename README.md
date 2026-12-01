# Fast Chordal Vocal Harmonies: Parallel Pitch Tracking, Alignment and Pitch Correction

CMSC HPDS final project, Aryan Misra.

The pipeline takes a sung harmony take and the lead vocal it harmonizes and runs three stages:

1. **Pitch tracking (YIN)** on the take. Two versions of the difference function: direct summation,
   and an FFT cross-correlation.
2. **Alignment (DTW)** of the take to the lead on MFCC-style features (12 cepstra + log energy).
3. **Pitch correction (TD-PSOLA)** of the take to the nearest semitone.

Every stage has a serial version (the baseline), an OpenMP version and a CUDA version. Whole batches
of takes are distributed over MPI ranks (MPI + OpenMP on CPU nodes, MPI + CUDA with one rank per GPU).

## Files

| Path | Contents |
|---|---|
| `src/common.h`, `src/shared.h` | parameters, types, and the arithmetic shared by CPU and GPU code |
| `src/dsp_cpu.cpp` | serial and OpenMP versions of every stage (own radix-2 FFT) |
| `src/dsp_gpu.cu` | CUDA kernels: YIN (direct, cuFFT), features (cuFFT), DTW (naive, tiled), PSOLA |
| `src/pipeline.cpp` | runs the pipeline with any implementation; verification and accuracy checks |
| `src/main.cpp` | `harmony_cpu` / `harmony_cuda`: one take |
| `src/mpi_main.cpp` | `harmony_mpi` / `harmony_mpi_cuda`: a batch of takes over MPI |
| `src/gen_data.cpp` | `gen_data`: synthetic sung takes with exact ground truth |
| `src/wav.cpp` | WAV reader / writer |
| `scripts/athena/*.slurm` | Slurm jobs for Athena; `submit_all.sh` submits everything |
| `scripts/*.py` | log parsing, figures and tables for the report |
| `data/test/` | small test input (20 s song, 2 takes, ground truth) |
| `results/` | raw Athena and desktop logs (`athena_run.log`, `local_run.log`, `accuracy_local.log`) and the parsed CSV files |
| `report/` | the IEEE-format report (LaTeX source, PDF, and the figures in `report/figs`) |

## Build

```bash
make cpu        # harmony_cpu (serial + OpenMP) and gen_data       (g++ >= 9)
make gpu        # harmony_cuda (adds CUDA)                          (CUDA >= 11)
make mpi        # harmony_mpi (MPI + OpenMP)                        (Open MPI)
make mpi_gpu    # harmony_mpi_cuda (MPI + CUDA)
make test       # builds harmony_cpu and runs the correctness test on data/test
```

On Athena, load the modules first (`scripts/setup_env.sh` does this):
`module load gcc/10.5.0 mpi/openmpi-4.1.8 cuda` (GPU nodes have `mpi/openmpi-4.1.6`; on the CPU nodes the jobs ended up using the system g++ 14). The CPU jobs ask for 28 cores of a shared 128-core node and a few GB of memory, not a whole node.
`ARCH` selects the GPU, e.g. `make gpu ARCH=-arch=sm_80` for an A100.

## Run

```bash
# one take, OpenMP, compared against the serial code and the ground truth
OMP_NUM_THREADS=28 ./harmony_cpu --take data/test/song_01/take_01.wav --lead data/test/song_01/lead.wav \
    --impl omp --verify --truth data/test/song_01/take_01.truth --out tuned.wav

# one take on the GPU (variants: --yin fft|direct, --dtw tiled|naive, --tile 16|32|64)
./harmony_cuda --take ... --lead ... --impl cuda --yin fft --dtw tiled --tile 32 --verify

# a batch of takes over MPI
mpirun -np 8 ./harmony_mpi --manifest data/batch/manifest.txt --backend omp --schedule lpt
mpirun -np 4 ./harmony_mpi_cuda --manifest data/batch/manifest.txt --backend cuda
```

Output lines: `TIME` (milliseconds per stage, one line per repetition), `VERIFY` (comparison with the
serial code), `ACCURACY` (comparison with the ground truth), `MPITIME` (batch wall time, load imbalance).

## Data

`gen_data` synthesizes sung vocals (harmonics shaped by vowel formants, vibrato, out-of-tune notes,
glides, timing differences between takes), so the true pitch, the intended notes and the true take-to-lead
time map are known exactly. `make data` (or the first Slurm job) creates:

- `data/test`: 1 song x 2 takes, 20 s (also included in the submission)
- `data/sizes`: 4 songs of 15 s, 60 s, 4 min and 8 min (problem-size scaling)
- `data/batch`: 12 songs x 8 takes, 1 to 4 min (96 takes, 4 hours of audio; MPI experiments)

## Reproducing the experiments on Athena

```bash
cd ~/HPDS_Harmony
bash scripts/athena/submit_all.sh      # data generation, smoke tests, then all experiments
squeue -u $USER                        # wait until the list is empty
cat logs/hh-*.out > athena_run.log
python3 scripts/parse_logs.py athena_run.log results/athena
python3 scripts/make_figures.py results/athena report/figs athena results/local   # needs matplotlib
```
