// Plain C++ interface to the CUDA implementations (so code built by g++ / mpicxx can call them).
#pragma once
#include <string>
#include <vector>
#include "common.h"
#include "dsp_cpu.h"

// Time spent in each part of a GPU call (milliseconds, measured with CUDA events)
struct GpuTimes {
    double h2d = 0, kernel = 0, d2h = 0;
    void add(const GpuTimes& o) { h2d += o.h2d; kernel += o.kernel; d2h += o.d2h; }
};

// Selects a device and creates its context (outside any timed region). Returns 0 on success,
// otherwise the CUDA error code; name receives the device name.
int gpu_init(int device, std::string& name, std::string& err);
int gpu_count();

// YIN on the GPU. use_fft=false: one thread block per frame, difference function by direct
// summation from shared memory. use_fft=true: batched cuFFT cross-correlation.
std::vector<float> yin_gpu(const std::vector<float>& x, const Params& p, bool use_fft, GpuTimes& t);

// Features: batched cuFFT power spectra, mel + DCT kernel; normalized on the host like the CPU code.
Features features_gpu(const std::vector<float>& x, const Params& p, const DspTables& tab, GpuTimes& t);

// DTW on the GPU, followed by the backtrack on the device.
// variant 0 = naive wavefront (one kernel launch per anti-diagonal, one thread per cell)
// variant 1 = tiled wavefront (one launch per diagonal of tiles; each block sweeps its tile in
//             shared memory). tile = tile size (16, 32 or 64).
float dtw_gpu(const Features& a, const Features& b, int variant, int tile, std::vector<PathPoint>& path,
              GpuTimes& t);

// PSOLA overlap-add on the GPU: one thread per output sample (gather, deterministic).
std::vector<float> psola_gpu(const std::vector<float>& x, const PsolaMarks& mk, GpuTimes& t);
