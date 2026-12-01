#include "dsp_cpu.h"
#include <algorithm>
#include <cmath>
#include <cstring>
#ifdef _OPENMP
#include <omp.h>
#endif
#include "shared.h"

int omp_threads() {
#ifdef _OPENMP
    return omp_get_max_threads();
#else
    return 1;
#endif
}

// ===================================================================== FFT
// Iterative radix-2 FFT on single-precision complex numbers (own struct, so no slow
// std::complex multiplication paths). The plan is built once per size and shared by all threads.
namespace {
struct Cpx { float re, im; };

struct FFTPlan {
    int n = 0;
    std::vector<int> rev;
    std::vector<Cpx> tw;   // e^{-2 pi i k / n}, k < n/2
    explicit FFTPlan(int n_) : n(n_), rev(n_), tw(n_ / 2) {
        int lg = 0;
        while ((1 << lg) < n) ++lg;
        for (int i = 0; i < n; ++i) {
            int r = 0;
            for (int b = 0; b < lg; ++b) if (i & (1 << b)) r |= 1 << (lg - 1 - b);
            rev[i] = r;
        }
        for (int k = 0; k < n / 2; ++k) {
            double a = -2.0 * PI_D * k / n;
            tw[k] = {(float)std::cos(a), (float)std::sin(a)};
        }
    }
    // in-place transform; inverse = conjugated twiddles and 1/n scaling
    void run(Cpx* a, bool inverse) const {
        for (int i = 0; i < n; ++i) if (i < rev[i]) std::swap(a[i], a[rev[i]]);
        for (int len = 2; len <= n; len <<= 1) {
            int half = len >> 1, step = n / len;
            for (int i = 0; i < n; i += len) {
                for (int k = 0; k < half; ++k) {
                    Cpx w = tw[k * step];
                    if (inverse) w.im = -w.im;
                    Cpx u = a[i + k], v = a[i + k + half];
                    Cpx t = {v.re * w.re - v.im * w.im, v.re * w.im + v.im * w.re};
                    a[i + k] = {u.re + t.re, u.im + t.im};
                    a[i + k + half] = {u.re - t.re, u.im - t.im};
                }
            }
        }
        if (inverse) {
            float s = 1.0f / n;
            for (int i = 0; i < n; ++i) { a[i].re *= s; a[i].im *= s; }
        }
    }
};

// ===================================================================== YIN
// Difference function by direct summation. Loop order j-outer / tau-inner so the compiler can
// vectorize across tau; each d[tau] is still summed in increasing j, exactly like the textbook loop.
void yin_diff_direct(const float* s, const Params& p, float* d) {
    for (int t = 0; t <= p.tau_max; ++t) d[t] = 0.0f;
    for (int j = 0; j < p.yin_w; ++j) {
        const float sj = s[j];
        const float* sh = s + j;
        for (int t = 1; t <= p.tau_max; ++t) {
            float v = sj - sh[t];
            d[t] = d[t] + v * v;
        }
    }
}

// Difference function from energies and an FFT cross-correlation:
//   d(tau) = e(0) + e(tau) - 2 r(tau),  r(tau) = sum_j a_j b_{j+tau}
// a = the W-sample window, b = the W+tau_max samples after it. Both real signals are packed into
// one complex FFT (a + i b), so each frame needs one forward and one inverse transform.
void yin_diff_fft(const float* s, const double* prefix, const Params& p, const FFTPlan& plan,
                  Cpx* z, float* d) {
    const int N = plan.n, W = p.yin_w, L = p.yin_w + p.tau_max;
    for (int j = 0; j < N; ++j) z[j] = {j < W ? s[j] : 0.0f, j < L ? s[j] : 0.0f};
    plan.run(z, false);
    // C[k] = conj(A[k]) * B[k] with A, B recovered from the packed transform.
    // Process k and N-k together so the in-place update does not overwrite inputs still needed.
    for (int k = 0; k <= N / 2; ++k) {
        int kk = (N - k) & (N - 1);
        Cpx zk = z[k], zkk = z[kk];
        Cpx A = {0.5f * (zk.re + zkk.re), 0.5f * (zk.im - zkk.im)};
        Cpx B = {0.5f * (zk.im + zkk.im), -0.5f * (zk.re - zkk.re)};
        Cpx Ck = {A.re * B.re + A.im * B.im, A.re * B.im - A.im * B.re};
        // for index kk: A[kk] = conj(A[k]), B[kk] = conj(B[k])  =>  C[kk] = conj(C[k])
        z[k] = Ck;
        if (kk != k) z[kk] = {Ck.re, -Ck.im};
    }
    plan.run(z, true);
    const double e0 = prefix[W] - prefix[0];
    d[0] = 0.0f;
    for (int t = 1; t <= p.tau_max; ++t) {
        double et = prefix[t + W] - prefix[t];
        double v = e0 + et - 2.0 * (double)z[t].re;
        d[t] = v > 0.0 ? (float)v : 0.0f;
    }
}

std::vector<double> prefix_squares(const std::vector<float>& xp) {
    std::vector<double> P(xp.size() + 1, 0.0);
    for (size_t i = 0; i < xp.size(); ++i) P[i + 1] = P[i] + (double)xp[i] * xp[i];
    return P;
}

float frame_rms(const double* prefix, const Params& p) {
    double e = prefix[p.yin_w] - prefix[0];
    return (float)std::sqrt(e / p.yin_w);
}
}  // namespace

std::vector<float> pad_for_yin(const std::vector<float>& x, const Params& p) {
    int F = yin_frames((int)x.size(), p);
    std::vector<float> xp((size_t)F * p.yin_hop + p.yin_w + p.tau_max + 1, 0.0f);
    std::copy(x.begin(), x.end(), xp.begin());
    return xp;
}

// One frame of YIN, either variant. Scratch buffers are passed in so threads do not allocate.
static float yin_one(const std::vector<float>& xp, const std::vector<double>& P, int k, const Params& p,
                     bool use_fft, const FFTPlan* plan, Cpx* z, float* d, float* cmnd) {
    size_t s = (size_t)k * p.yin_hop;
    if (use_fft) yin_diff_fft(&xp[s], &P[s], p, *plan, z, d);
    else yin_diff_direct(&xp[s], p, d);
    int tau = yin_choose(d, cmnd, p.tau_min, p.tau_max, p.yin_thresh);
    return yin_finish(cmnd, tau, p.tau_max, p.sr, p.voiced_max, frame_rms(&P[s], p), p.rms_min);
}

std::vector<float> yin_serial(const std::vector<float>& x, const Params& p, bool use_fft) {
    std::vector<float> xp = pad_for_yin(x, p);
    std::vector<double> P = prefix_squares(xp);
    int F = yin_frames((int)x.size(), p);
    std::vector<float> f0(F);
    FFTPlan plan(p.yin_fft);
    std::vector<Cpx> z(p.yin_fft);
    std::vector<float> d(p.tau_max + 1), cmnd(p.tau_max + 1);
    for (int k = 0; k < F; ++k) f0[k] = yin_one(xp, P, k, p, use_fft, &plan, z.data(), d.data(), cmnd.data());
    return f0;
}

std::vector<float> yin_omp(const std::vector<float>& x, const Params& p, bool use_fft) {
    std::vector<float> xp = pad_for_yin(x, p);
    std::vector<double> P = prefix_squares(xp);
    int F = yin_frames((int)x.size(), p);
    std::vector<float> f0(F);
    FFTPlan plan(p.yin_fft);   // read-only, shared
#pragma omp parallel
    {
        std::vector<Cpx> z(p.yin_fft);
        std::vector<float> d(p.tau_max + 1), cmnd(p.tau_max + 1);
        // frames all cost the same, so a static schedule balances the load
#pragma omp for schedule(static)
        for (int k = 0; k < F; ++k) f0[k] = yin_one(xp, P, k, p, use_fft, &plan, z.data(), d.data(), cmnd.data());
    }
    return f0;
}

// ===================================================================== features
DspTables make_tables(const Params& p) {
    DspTables t;
    const int N = p.feat_n, nb = N / 2 + 1, M = p.n_mels;
    t.feat_window.resize(N);
    for (int i = 0; i < N; ++i) t.feat_window[i] = (float)(0.5 - 0.5 * std::cos(2.0 * PI_D * i / N));
    auto hz2mel = [](double f) { return 2595.0 * std::log10(1.0 + f / 700.0); };
    auto mel2hz = [](double m) { return 700.0 * (std::pow(10.0, m / 2595.0) - 1.0); };
    std::vector<double> edges(M + 2);
    double m0 = hz2mel(p.mel_fmin), m1 = hz2mel(p.mel_fmax);
    for (int i = 0; i < M + 2; ++i) edges[i] = mel2hz(m0 + (m1 - m0) * i / (M + 1));
    t.mel.assign((size_t)M * nb, 0.0f);
    for (int m = 0; m < M; ++m) {
        for (int k = 0; k < nb; ++k) {
            double f = (double)k * p.sr / N;
            double w = std::min((f - edges[m]) / (edges[m + 1] - edges[m]), (edges[m + 2] - f) / (edges[m + 2] - edges[m + 1]));
            t.mel[(size_t)m * nb + k] = (float)std::max(0.0, w);
        }
    }
    t.mel_lo.assign(M, 0);
    t.mel_hi.assign(M, 0);
    for (int m = 0; m < M; ++m) {
        int lo = nb, hi = 0;
        for (int k = 0; k < nb; ++k)
            if (t.mel[(size_t)m * nb + k] > 0.0f) { lo = std::min(lo, k); hi = k + 1; }
        t.mel_lo[m] = lo < hi ? lo : 0;
        t.mel_hi[m] = hi;
    }
    t.dct.resize((size_t)(FEAT_DIM - 1) * M);
    for (int q = 1; q < FEAT_DIM; ++q)
        for (int m = 0; m < M; ++m) t.dct[(size_t)(q - 1) * M + m] = (float)std::cos(PI_D * q * (m + 0.5) / M);
    return t;
}

namespace {
// power spectrum -> 12 cepstra + log energy for one frame
void spectrum_to_feat(const float* pw, const Params& p, const DspTables& t, float* out) {
    const int nb = p.feat_n / 2 + 1, M = p.n_mels;
    float logmel[64];
    float etot = 0.0f;
    for (int k = 0; k < nb; ++k) etot += pw[k];
    for (int m = 0; m < M; ++m) {
        const float* w = &t.mel[(size_t)m * nb];
        float e = 0.0f;
        for (int k = t.mel_lo[m]; k < t.mel_hi[m]; ++k) e = e + w[k] * pw[k];
        logmel[m] = std::log(e + 1e-10f);
    }
    for (int q = 0; q < FEAT_DIM - 1; ++q) {
        const float* c = &t.dct[(size_t)q * M];
        float s = 0.0f;
        for (int m = 0; m < M; ++m) s += c[m] * logmel[m];
        out[q] = s;
    }
    out[FEAT_DIM - 1] = std::log(etot + 1e-10f);
}

// Two frames (k1, k2) per complex FFT: z = frame1 + i frame2, then split the spectra.
void feature_pair(const std::vector<float>& x, int k1, int k2, const Params& p, const DspTables& t,
                  const FFTPlan& plan, Cpx* z, float* pw1, float* pw2, float* f1, float* f2) {
    const int N = p.feat_n, n = (int)x.size();
    const size_t s1 = (size_t)k1 * p.feat_hop, s2 = (size_t)k2 * p.feat_hop;
    for (int i = 0; i < N; ++i) {
        float a = (s1 + i < (size_t)n) ? x[s1 + i] * t.feat_window[i] : 0.0f;
        float b = (k2 >= 0 && s2 + i < (size_t)n) ? x[s2 + i] * t.feat_window[i] : 0.0f;
        z[i] = {a, b};
    }
    plan.run(z, false);
    for (int k = 0; k <= N / 2; ++k) {
        Cpx zk = z[k], zkk = z[(N - k) & (N - 1)];
        float ar = 0.5f * (zk.re + zkk.re), ai = 0.5f * (zk.im - zkk.im);
        float br = 0.5f * (zk.im + zkk.im), bi = -0.5f * (zk.re - zkk.re);
        pw1[k] = ar * ar + ai * ai;
        pw2[k] = br * br + bi * bi;
    }
    spectrum_to_feat(pw1, p, t, f1);
    if (k2 >= 0) spectrum_to_feat(pw2, p, t, f2);
}
}  // namespace

void normalize_features(Features& f) {
    for (int d = 0; d < FEAT_DIM; ++d) {
        double s = 0.0, s2 = 0.0;
        for (int i = 0; i < f.frames; ++i) { double v = f.v[(size_t)i * FEAT_DIM + d]; s += v; s2 += v * v; }
        double mean = s / f.frames, var = s2 / f.frames - mean * mean;
        float m = (float)mean, inv = (float)(1.0 / std::sqrt(std::max(var, 1e-12)));
        for (int i = 0; i < f.frames; ++i) {
            float& v = f.v[(size_t)i * FEAT_DIM + d];
            v = (v - m) * inv;
        }
    }
}

Features features_serial(const std::vector<float>& x, const Params& p, const DspTables& t) {
    Features f;
    f.frames = feat_frames((int)x.size(), p);
    f.v.assign((size_t)f.frames * FEAT_DIM, 0.0f);
    FFTPlan plan(p.feat_n);
    std::vector<Cpx> z(p.feat_n);
    std::vector<float> pw1(p.feat_n / 2 + 1), pw2(p.feat_n / 2 + 1);
    for (int k = 0; k < f.frames; k += 2) {
        int k2 = k + 1 < f.frames ? k + 1 : -1;
        feature_pair(x, k, k2, p, t, plan, z.data(), pw1.data(), pw2.data(), &f.v[(size_t)k * FEAT_DIM],
                     k2 >= 0 ? &f.v[(size_t)k2 * FEAT_DIM] : nullptr);
    }
    normalize_features(f);
    return f;
}

Features features_omp(const std::vector<float>& x, const Params& p, const DspTables& t) {
    Features f;
    f.frames = feat_frames((int)x.size(), p);
    f.v.assign((size_t)f.frames * FEAT_DIM, 0.0f);
    FFTPlan plan(p.feat_n);
    int pairs = (f.frames + 1) / 2;
#pragma omp parallel
    {
        std::vector<Cpx> z(p.feat_n);
        std::vector<float> pw1(p.feat_n / 2 + 1), pw2(p.feat_n / 2 + 1);
#pragma omp for schedule(static)
        for (int q = 0; q < pairs; ++q) {
            int k = 2 * q, k2 = k + 1 < f.frames ? k + 1 : -1;
            feature_pair(x, k, k2, p, t, plan, z.data(), pw1.data(), pw2.data(), &f.v[(size_t)k * FEAT_DIM],
                         k2 >= 0 ? &f.v[(size_t)k2 * FEAT_DIM] : nullptr);
        }
    }
    normalize_features(f);   // 13 short sums; serial
    return f;
}

// ===================================================================== DTW
namespace {

// one cell of the accumulated cost matrix
inline void dtw_cell(const Features& a, const Features& b, float* D, int i, int j, int m) {
    float c = feat_dist(&a.v[(size_t)i * FEAT_DIM], &b.v[(size_t)j * FEAT_DIM]);
    float prev;
    if (i == 0 && j == 0) prev = 0.0f;
    else {
        float diag = (i > 0 && j > 0) ? D[(size_t)(i - 1) * m + j - 1] : DTW_INF;
        float up = (i > 0) ? D[(size_t)(i - 1) * m + j] : DTW_INF;
        float left = (j > 0) ? D[(size_t)i * m + j - 1] : DTW_INF;
        prev = min3(diag, up, left);
    }
    D[(size_t)i * m + j] = c + prev;
}
}  // namespace

float dtw_serial(const Features& a, const Features& b, CostMatrix& D) {
    const int n = a.frames, m = b.frames;
    D.clear();
    D.resize((size_t)n * m);   // not zero-filled (see NoInitAlloc)
    float* d = D.data();
    for (int i = 0; i < n; ++i)
        for (int j = 0; j < m; ++j) dtw_cell(a, b, d, i, j, m);
    return D[(size_t)n * m - 1];
}

float dtw_omp(const Features& a, const Features& b, CostMatrix& D, int tile) {
    const int n = a.frames, m = b.frames;
    D.clear();
    D.resize((size_t)n * m);   // not zero-filled: pages are first touched inside the parallel wavefront
    float* d = D.data();
    const int TR = (n + tile - 1) / tile, TC = (m + tile - 1) / tile;
    // Tile (r,c) depends only on tiles (r-1,c), (r,c-1) and (r-1,c-1), which are on earlier
    // anti-diagonals. All tiles on one anti-diagonal are independent; the implicit barrier at the
    // end of each "omp for" is the only synchronization.
#pragma omp parallel
    for (int diag = 0; diag < TR + TC - 1; ++diag) {
        int r0 = std::max(0, diag - TC + 1), r1 = std::min(diag, TR - 1);
#pragma omp for schedule(dynamic, 1)
        for (int r = r0; r <= r1; ++r) {
            int c = diag - r;
            int i_end = std::min(n, (r + 1) * tile), j_end = std::min(m, (c + 1) * tile);
            for (int i = r * tile; i < i_end; ++i)
                for (int j = c * tile; j < j_end; ++j) dtw_cell(a, b, d, i, j, m);
        }
    }
    return D[(size_t)n * m - 1];
}

std::vector<PathPoint> dtw_backtrack(const CostMatrix& D, int n, int m) {
    std::vector<PathPoint> path;
    int i = n - 1, j = m - 1;
    path.push_back({i, j});
    while (i > 0 || j > 0) {
        if (i == 0) --j;
        else if (j == 0) --i;
        else {
            float diag = D[(size_t)(i - 1) * m + j - 1], up = D[(size_t)(i - 1) * m + j], left = D[(size_t)i * m + j - 1];
            if (diag <= up && diag <= left) { --i; --j; }
            else if (up <= left) --i;
            else --j;
        }
        path.push_back({i, j});
    }
    std::reverse(path.begin(), path.end());
    return path;
}

// ===================================================================== PSOLA
float nearest_semitone(float f) {
    float midi = 69.0f + 12.0f * std::log2(f / 440.0f);
    return 440.0f * std::pow(2.0f, (std::round(midi) - 69.0f) / 12.0f);
}

PsolaMarks psola_marks(int n, const std::vector<float>& f0, const Params& p) {
    const int F = (int)f0.size(), hop = p.yin_hop, unv = p.yin_hop;
    auto frame_of = [&](int s) {
        int k = (int)std::floor((double)(s - p.yin_w / 2) / hop + 0.5);
        return std::min(std::max(k, 0), F - 1);
    };
    // analysis marks: one per period through voiced parts, every 256 samples elsewhere
    std::vector<int> ana, aper;
    for (int s = 0; s < n;) {
        float f = f0[frame_of(s)];
        int per = f > 0.0f ? std::max(1, (int)std::lround(p.sr / f)) : unv;
        ana.push_back(s);
        aper.push_back(per);
        s += per;
    }
    // synthesis marks: spaced by the target period; each takes the nearest analysis grain
    PsolaMarks mk;
    size_t a = 0;
    for (int s = 0; s < n && !ana.empty();) {
        float f = f0[frame_of(s)];
        int per = f > 0.0f ? std::max(1, (int)std::lround(p.sr / nearest_semitone(f))) : unv;
        while (a + 1 < ana.size() && std::abs(ana[a + 1] - s) <= std::abs(ana[a] - s)) ++a;
        mk.syn.push_back(s);
        mk.ana.push_back(ana[a]);
        mk.half.push_back(aper[a]);
        mk.max_half = std::max(mk.max_half, aper[a]);
        s += per;
    }
    return mk;
}

std::vector<float> psola_serial(const std::vector<float>& x, const PsolaMarks& mk) {
    const int n = (int)x.size();
    std::vector<float> acc(n, 0.0f), wsum(n, 0.0f);
    for (size_t g = 0; g < mk.syn.size(); ++g) {
        int L = mk.half[g];
        for (int i = -L + 1; i < L; ++i) {
            int o = mk.syn[g] + i;
            if (o < 0 || o >= n) continue;
            int src = mk.ana[g] + i;
            float w = psola_window(i, L);
            float v = (src >= 0 && src < n) ? x[src] : 0.0f;
            acc[o] = acc[o] + w * v;
            wsum[o] = wsum[o] + w;
        }
    }
    std::vector<float> y(n);
    for (int o = 0; o < n; ++o) y[o] = wsum[o] > 1e-6f ? acc[o] / wsum[o] : 0.0f;
    return y;
}

std::vector<float> psola_omp(const std::vector<float>& x, const PsolaMarks& mk) {
    const int n = (int)x.size();
    const int G = (int)mk.syn.size();
    std::vector<float> y(n);
#pragma omp parallel for schedule(static)
    for (int o = 0; o < n; ++o) {
        // grains that can cover o have syn in (o - max_half, o + max_half)
        int g = (int)(std::upper_bound(mk.syn.begin(), mk.syn.end(), o - mk.max_half) - mk.syn.begin());
        float acc = 0.0f, ws = 0.0f;
        for (; g < G && mk.syn[g] < o + mk.max_half; ++g) {
            int i = o - mk.syn[g], L = mk.half[g];
            if (i <= -L || i >= L) continue;
            int src = mk.ana[g] + i;
            float w = psola_window(i, L);
            float v = (src >= 0 && src < n) ? x[src] : 0.0f;
            acc = acc + w * v;
            ws = ws + w;
        }
        y[o] = ws > 1e-6f ? acc / ws : 0.0f;
    }
    return y;
}
