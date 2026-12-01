// Shared types, parameters and small helpers for the chordal-harmony pipeline.
#pragma once
#include <chrono>
#include <string>
#include <vector>

constexpr double PI_D = 3.14159265358979323846;

// All algorithm parameters in one place, so every implementation uses exactly the same settings.
struct Params {
    int sr = 44100;            // sample rate (Hz); every input is resampled-free, so all files must use it

    // YIN pitch tracking
    int yin_w = 1024;          // integration window W (samples, 23 ms)
    int yin_hop = 256;         // hop between frames (5.8 ms)
    int tau_min = 40;          // shortest period searched (1102 Hz)
    int tau_max = 882;         // longest period searched (50 Hz)
    float yin_thresh = 0.15f;  // absolute threshold on the cumulative mean normalized difference
    float voiced_max = 0.25f;  // frames whose best value is above this are unvoiced
    float rms_min = 0.01f;     // frames quieter than this are unvoiced
    int yin_fft = 2048;        // FFT size for the FFT-based YIN (>= yin_w + tau_max)

    // MFCC-style features for DTW
    int feat_n = 2048;         // frame / FFT size
    int feat_hop = 1024;       // hop (23 ms)
    int n_mels = 26;           // mel bands
    float mel_fmin = 60.0f;
    float mel_fmax = 8000.0f;
};

// 12 cepstral coefficients + log energy
constexpr int FEAT_DIM = 13;

struct Audio {
    int sr = 44100;
    std::vector<float> x;      // mono samples
    double seconds() const { return sr > 0 ? double(x.size()) / sr : 0.0; }
};

// Feature matrix: frames x FEAT_DIM, row-major
struct Features {
    int frames = 0;
    std::vector<float> v;
};

struct PathPoint { int i, j; };

// Wall-clock timer in milliseconds
struct Timer {
    std::chrono::high_resolution_clock::time_point t0 = std::chrono::high_resolution_clock::now();
    double ms() const {
        return std::chrono::duration<double, std::milli>(std::chrono::high_resolution_clock::now() - t0).count();
    }
};

// Number of YIN frames for a signal of n samples (the signal is zero padded at the end)
inline int yin_frames(int n, const Params& p) { return (n + p.yin_hop - 1) / p.yin_hop; }
inline int feat_frames(int n, const Params& p) { return (n + p.feat_hop - 1) / p.feat_hop; }
