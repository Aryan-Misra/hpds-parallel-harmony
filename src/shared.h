// Small functions used by both the CPU and the GPU code. Keeping them in one place makes sure
// every implementation does exactly the same arithmetic, in the same order.
// The GPU code is compiled with -fmad=false and the CPU code with -ffp-contract=off, so neither
// side fuses a multiply and an add, and these functions give bit-identical results on both.
#pragma once
#include <math.h>
#include "common.h"

#ifdef __CUDACC__
#define HD __host__ __device__ __forceinline__
#else
#define HD inline
#endif

// "Infinity" for cells outside the DTW matrix (same value on the CPU and the GPU)
#define DTW_INF 3.0e38f

// Euclidean distance between two feature vectors (the local cost of DTW)
HD float feat_dist(const float* a, const float* b) {
    float s = 0.0f;
    for (int d = 0; d < FEAT_DIM; ++d) {
        float t = a[d] - b[d];
        s = s + t * t;
    }
    return sqrtf(s);
}

// DTW predecessor choice. Ties go to the diagonal, then up, then left, in every implementation.
HD float min3(float diag, float up, float left) {
    float m = diag;
    if (up < m) m = up;
    if (left < m) m = left;
    return m;
}

// Triangular (Bartlett) PSOLA window, half width L. It satisfies overlap-add like the Hann window
// but only needs a division and a subtraction, which round identically on the CPU and the GPU.
HD float psola_window(int i, int L) {
    float a = (float)(i < 0 ? -i : i) / (float)L;
    return a < 1.0f ? 1.0f - a : 0.0f;
}

// YIN steps 3-4 for one frame: cumulative mean normalized difference cmnd[] from the difference
// function d[0..tau_max], then the absolute threshold, walking down to the local minimum.
// If no value is under the threshold, the global minimum is used. Returns the chosen period.
HD int yin_choose(const float* d, float* cmnd, int tau_min, int tau_max, float thresh) {
    cmnd[0] = 1.0f;
    float run = 0.0f;
    for (int t = 1; t <= tau_max; ++t) {
        run = run + d[t];
        cmnd[t] = run > 0.0f ? (d[t] * (float)t) / run : 1.0f;
    }
    for (int t = tau_min; t < tau_max; ++t) {
        if (cmnd[t] < thresh) {
            while (t + 1 < tau_max && cmnd[t + 1] < cmnd[t]) ++t;
            return t;
        }
    }
    int best = tau_min;
    for (int t = tau_min + 1; t < tau_max; ++t) if (cmnd[t] < cmnd[best]) best = t;
    return best;
}

// Last step of YIN for one frame: given the cumulative mean normalized difference cmnd[0..tau_max]
// and the chosen period tau, refine it with parabolic interpolation and decide voicing.
// Returns the pitch in Hz, or 0 for an unvoiced frame.
HD float yin_finish(const float* cmnd, int tau, int tau_max, int sr, float voiced_max,
                    float rms, float rms_min) {
    if (tau <= 0) return 0.0f;
    float shift = 0.0f;
    if (tau > 1 && tau < tau_max) {
        float a = cmnd[tau - 1], b = cmnd[tau], c = cmnd[tau + 1];
        float den = a - 2.0f * b + c;
        if (den > 0.0f) {
            shift = 0.5f * (a - c) / den;
            if (shift > 1.0f) shift = 1.0f;
            if (shift < -1.0f) shift = -1.0f;
        }
    }
    if (cmnd[tau] > voiced_max || rms < rms_min) return 0.0f;
    return (float)sr / ((float)tau + shift);
}
