// CPU implementations of the three pipeline stages: YIN pitch tracking, MFCC features + DTW
// alignment, and PSOLA pitch correction. Every stage has a serial version (plain loops, the
// baseline) and an OpenMP version that runs the same per-frame / per-cell code in parallel.
#pragma once
#include <memory>
#include <utility>
#include <vector>
#include "common.h"

// Precomputed tables shared by the CPU and GPU feature code (so both use identical values)
struct DspTables {
    std::vector<float> feat_window;   // Hann window, feat_n
    std::vector<float> mel;           // n_mels x (feat_n/2+1) triangular mel filter weights
    std::vector<int> mel_lo, mel_hi;  // nonzero range [lo, hi) of each filter (only these bins are summed)
    std::vector<float> dct;           // (FEAT_DIM-1) x n_mels DCT-II basis (coefficients 1..12)
};
DspTables make_tables(const Params& p);

// Signal zero padded at the end so every YIN frame has yin_w + tau_max samples
std::vector<float> pad_for_yin(const std::vector<float>& x, const Params& p);

// ---- YIN pitch tracking: returns f0 (Hz) per frame, 0 for unvoiced frames
// "direct": difference function by direct summation, O(W * tau_max) per frame
// "fft":    difference function from an FFT cross-correlation, O(N log N) per frame
std::vector<float> yin_serial(const std::vector<float>& x, const Params& p, bool use_fft);
std::vector<float> yin_omp(const std::vector<float>& x, const Params& p, bool use_fft);

// ---- MFCC-style features (12 cepstra + log energy, z-normalized per file)
Features features_serial(const std::vector<float>& x, const Params& p, const DspTables& t);
Features features_omp(const std::vector<float>& x, const Params& p, const DspTables& t);
// z-normalizes each feature dimension over the frames of one file (also used by the GPU version)
void normalize_features(Features& f);

// ---- DTW of take features a (n frames) against lead features b (m frames)
// The cost matrix is n x m floats (1.7 GB for two 8-minute files). Its allocator skips the usual
// zero fill: every cell is written before it is read, and leaving the pages untouched means each
// page is first touched (and so placed in memory) by the thread that computes it.
template <class T>
struct NoInitAlloc : std::allocator<T> {
    template <class U> struct rebind { using other = NoInitAlloc<U>; };
    NoInitAlloc() = default;
    template <class U> NoInitAlloc(const NoInitAlloc<U>&) {}
    template <class U> void construct(U* q) noexcept { ::new ((void*)q) U; }
    template <class U, class... A> void construct(U* q, A&&... args) { ::new ((void*)q) U(std::forward<A>(args)...); }
};
using CostMatrix = std::vector<float, NoInitAlloc<float>>;

// Fills the full n x m accumulated cost matrix D (row-major) and returns D[n-1][m-1].
float dtw_serial(const Features& a, const Features& b, CostMatrix& D);
// Tiled wavefront: tiles on the same anti-diagonal of the tile grid are computed in parallel.
float dtw_omp(const Features& a, const Features& b, CostMatrix& D, int tile);
// Optimal warping path from (0,0) to (n-1,m-1), read back from D
std::vector<PathPoint> dtw_backtrack(const CostMatrix& D, int n, int m);

// ---- PSOLA pitch correction (to the nearest equal-tempered semitone, A4 = 440 Hz)
struct PsolaMarks {
    std::vector<int> syn;    // synthesis mark positions (samples, increasing)
    std::vector<int> ana;    // analysis mark (grain centre) used for each synthesis mark
    std::vector<int> half;   // grain half width (samples) for each synthesis mark
    int max_half = 0;
};
// Places the analysis and synthesis marks. This is a short sequential scan (each mark depends on
// the previous one), shared by all implementations.
PsolaMarks psola_marks(int n, const std::vector<float>& f0, const Params& p);
float nearest_semitone(float f);
// Overlap-add of the grains. Serial = scatter (natural loop over grains);
// OpenMP = gather (each output sample sums the grains that cover it, in the same order).
std::vector<float> psola_serial(const std::vector<float>& x, const PsolaMarks& mk);
std::vector<float> psola_omp(const std::vector<float>& x, const PsolaMarks& mk);

int omp_threads();
