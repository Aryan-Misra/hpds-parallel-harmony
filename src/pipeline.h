// Runs the whole pipeline (YIN -> features -> DTW -> PSOLA) for one harmony take against its lead,
// with any implementation, and the checks used to verify the parallel versions.
#pragma once
#include <string>
#include <vector>
#include "common.h"
#include "dsp_cpu.h"
#ifdef USE_CUDA
#include "gpu.h"
#else
struct GpuTimes {
    double h2d = 0, kernel = 0, d2h = 0;
    void add(const GpuTimes& o) { h2d += o.h2d; kernel += o.kernel; d2h += o.d2h; }
};
#endif

struct Config {
    std::string impl = "serial";   // serial | omp | cuda
    bool yin_fft = true;           // YIN difference function: FFT (true) or direct summation (false)
    int dtw_variant = 1;           // GPU only: 0 = naive wavefront, 1 = tiled wavefront
    int gpu_tile = 32;             // GPU DTW tile size
    int cpu_tile = 64;             // OpenMP DTW tile size
};

struct StageMs {
    double yin = 0, feat = 0, dtw = 0, psola = 0, total = 0;
    GpuTimes gpu;
};

struct PipelineResult {
    std::vector<float> f0;          // take pitch per YIN frame
    Features ft, fl;                // take and lead features
    float dtw_cost = 0;
    std::vector<PathPoint> path;    // take frame -> lead frame
    PsolaMarks marks;
    std::vector<float> y;           // pitch-corrected take
};

PipelineResult run_pipeline(const Audio& take, const Audio& lead, const Params& p, const DspTables& tab,
                            const Config& c, StageMs& ms);

// Single stages with a given implementation (used by the stage-isolated correctness checks)
float run_dtw(const Features& a, const Features& b, const Config& c, std::vector<PathPoint>& path, GpuTimes& g);
std::vector<float> run_psola(const std::vector<float>& x, const PsolaMarks& mk, const Config& c, GpuTimes& g);

// ---- checks against a reference result (normally the serial implementation)
struct VerifyReport {
    int frames = 0, both_voiced = 0, voicing_mismatch = 0, f0_bit_identical = 0;
    double f0_max_cents = 0;        // largest pitch difference where both are voiced
    double feat_max_abs = 0;        // largest feature difference
    bool dtw_same_input_exact = false;   // DTW of this impl on the reference features: same cost and path
    double path_agreement = 0;      // end to end: fraction of take frames mapped to the same lead frame
    bool psola_same_input_exact = false; // PSOLA of this impl on the reference marks: bit-identical output
    double psola_max_abs = 0;       // end-to-end output difference
};
// x = the take audio (needed to rerun PSOLA on the reference marks)
VerifyReport verify(const PipelineResult& ref, const PipelineResult& got, const Config& c, const std::vector<float>& x);

// ---- accuracy against the ground truth written by gen_data (synthetic data only)
struct Truth {
    std::vector<float> f0, target;      // per YIN frame: true f0 and intended note (-1 = don't care)
    std::vector<float> lead_time;       // per take feature frame: true matching time in the lead (s)
};
bool read_truth(const std::string& path, Truth& t, std::string& err);
struct Accuracy {
    double rpa50 = 0;            // raw pitch accuracy: voiced frames within 50 cents
    double voicing_recall = 0, voicing_false_alarm = 0;
    double align_err_ms = 0;     // mean |DTW lead time - true lead time|
    double align_median_ms = 0;  // median of the same error
    double align_within50 = 0;   // fraction of take frames aligned within 50 ms
    double cents_before = 0, cents_after = 0;   // mean |pitch - intended note| before / after PSOLA
};
Accuracy evaluate(const PipelineResult& r, const Truth& t, const Params& p, const DspTables& tab);
