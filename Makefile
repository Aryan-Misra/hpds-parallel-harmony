# Fast chordal vocal harmonies: parallel pitch tracking, alignment and pitch correction.
#
#   make cpu        harmony_cpu (serial + OpenMP), gen_data
#   make gpu        harmony_cuda (serial + OpenMP + CUDA)
#   make mpi        harmony_mpi (MPI + OpenMP)
#   make mpi_gpu    harmony_mpi_cuda (MPI + CUDA, one rank per GPU)
#   make test       builds cpu and runs the small correctness test (data/test)
#
# ARCH is the GPU compute capability, e.g. ARCH=-arch=sm_80 (A100); the Slurm scripts set it
# automatically from nvidia-smi. -arch=native works with CUDA >= 11.6.

CXX      ?= g++
MPICXX   ?= mpicxx
NVCC     ?= nvcc
ARCH     ?= -arch=native
CUDA_HOME ?= $(patsubst %/bin/nvcc,%,$(shell which $(NVCC) 2>/dev/null))

# -ffp-contract=off / -fmad=false: no fused multiply-add on either side, so the CPU and GPU do the
# same rounding and the DTW and PSOLA results can be compared bit for bit.
CXXFLAGS = -O3 -march=native -std=c++17 -fopenmp -ffp-contract=off -Wall -Wno-unknown-pragmas
NVFLAGS  = -O3 -std=c++17 $(ARCH) -fmad=false -Xcompiler -fopenmp
# rpath: the programs find libcufft / libcudart on every node without LD_LIBRARY_PATH (also for MPI ranks)
CUDA_LIBS = -L$(CUDA_HOME)/lib64 -Wl,-rpath,$(CUDA_HOME)/lib64 -lcufft -lcudart -ldl -lrt -lpthread

SRC  = src/wav.cpp src/dsp_cpu.cpp src/pipeline.cpp
HDRS = src/common.h src/shared.h src/wav.h src/dsp_cpu.h src/pipeline.h src/gpu.h

all: cpu gpu
cpu: harmony_cpu gen_data
gpu: harmony_cuda
mpi: harmony_mpi
mpi_gpu: harmony_mpi_cuda

harmony_cpu: src/main.cpp $(SRC) $(HDRS)
	$(CXX) $(CXXFLAGS) -o $@ src/main.cpp $(SRC)

gen_data: src/gen_data.cpp src/wav.cpp src/wav.h src/common.h
	$(CXX) $(CXXFLAGS) -o $@ src/gen_data.cpp src/wav.cpp

harmony_mpi: src/mpi_main.cpp $(SRC) $(HDRS)
	$(MPICXX) $(CXXFLAGS) -o $@ src/mpi_main.cpp $(SRC)

# ---- CUDA builds: the kernels are compiled by nvcc, everything else by the host compiler
build/dsp_gpu.o: src/dsp_gpu.cu $(HDRS)
	@mkdir -p build
	$(NVCC) $(NVFLAGS) -DUSE_CUDA -c src/dsp_gpu.cu -o $@

build/cuda/%.o: src/%.cpp $(HDRS)
	@mkdir -p build/cuda
	$(CXX) $(CXXFLAGS) -DUSE_CUDA -I$(CUDA_HOME)/include -c $< -o $@

harmony_cuda: build/cuda/main.o build/cuda/wav.o build/cuda/dsp_cpu.o build/cuda/pipeline.o build/dsp_gpu.o
	$(CXX) $(CXXFLAGS) -o $@ $^ $(CUDA_LIBS)

build/mpicuda/%.o: src/%.cpp $(HDRS)
	@mkdir -p build/mpicuda
	$(MPICXX) $(CXXFLAGS) -DUSE_CUDA -I$(CUDA_HOME)/include -c $< -o $@

harmony_mpi_cuda: build/mpicuda/mpi_main.o build/mpicuda/wav.o build/mpicuda/dsp_cpu.o build/mpicuda/pipeline.o build/dsp_gpu.o
	$(MPICXX) $(CXXFLAGS) -o $@ $^ $(CUDA_LIBS)

# generates the datasets used by the Slurm scripts (about 1.5 GB)
data: gen_data
	./gen_data --out data/test --songs 1 --takes 2 --lengths 20 --seed 7
	./gen_data --out data/sizes --songs 4 --takes 1 --lengths 15,60,240,480 --seed 3
	./gen_data --out data/batch --songs 12 --takes 8 --lengths 60,120,180,240 --seed 11

test: cpu
	OMP_NUM_THREADS=4 ./harmony_cpu --take data/test/song_01/take_01.wav --lead data/test/song_01/lead.wav \
		--impl omp --reps 1 --verify --truth data/test/song_01/take_01.truth

clean:
	rm -rf build harmony_cpu harmony_cuda harmony_mpi harmony_mpi_cuda gen_data

.PHONY: all cpu gpu mpi mpi_gpu data test clean
