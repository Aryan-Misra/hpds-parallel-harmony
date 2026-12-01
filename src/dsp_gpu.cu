// CUDA implementations of the pipeline stages. See gpu.h for the interface.
#include <cuda_runtime.h>
#include <cufft.h>
#include <thrust/execution_policy.h>
#include <thrust/functional.h>
#include <thrust/transform_scan.h>

#include <algorithm>
#include <map>
#include <stdexcept>
#include <string>
#include <tuple>

#include "gpu.h"
#include "shared.h"

#define CK(call)                                                                                     \
    do {                                                                                             \
        cudaError_t e_ = (call);                                                                     \
        if (e_ != cudaSuccess)                                                                       \
            throw std::runtime_error(std::string("CUDA error: ") + cudaGetErrorString(e_) + " at " + \
                                     __FILE__ + ":" + std::to_string(__LINE__));                     \
    } while (0)
#define CKFFT(call)                                                                                  \
    do {                                                                                             \
        cufftResult r_ = (call);                                                                     \
        if (r_ != CUFFT_SUCCESS)                                                                     \
            throw std::runtime_error("cuFFT error " + std::to_string((int)r_) + " at line " +       \
                                     std::to_string(__LINE__));                                      \
    } while (0)

namespace {

// Measures the time between two points on the default stream
struct EvTimer {
    cudaEvent_t a, b;
    EvTimer() { cudaEventCreate(&a); cudaEventCreate(&b); }
    ~EvTimer() { cudaEventDestroy(a); cudaEventDestroy(b); }
    void start() { cudaEventRecord(a); }
    double stop() {
        cudaEventRecord(b);
        cudaEventSynchronize(b);
        float ms = 0;
        cudaEventElapsedTime(&ms, a, b);
        return ms;
    }
};

// Caching allocator: freed device blocks are kept and reused for the next request of the same size,
// so repeated calls (the next repetition, or the next take in a batch) do not pay for cudaMalloc /
// cudaFree. If an allocation fails, or the cache grows past 3 GB, the cached blocks are released.
std::multimap<size_t, void*> g_free_blocks;
size_t g_cached_bytes = 0;

void pool_release_all() {
    for (auto& kv : g_free_blocks) cudaFree(kv.second);
    g_free_blocks.clear();
    g_cached_bytes = 0;
}
void* pool_alloc(size_t bytes) {
    auto it = g_free_blocks.find(bytes);
    if (it != g_free_blocks.end()) {
        void* p = it->second;
        g_free_blocks.erase(it);
        g_cached_bytes -= bytes;
        return p;
    }
    void* p = nullptr;
    if (cudaMalloc(&p, bytes) != cudaSuccess) {
        cudaGetLastError();   // clear the error, free the cache and try once more
        pool_release_all();
        CK(cudaMalloc(&p, bytes));
    }
    return p;
}
void pool_free(void* p, size_t bytes) {
    g_free_blocks.emplace(bytes, p);
    g_cached_bytes += bytes;
    if (g_cached_bytes > ((size_t)3 << 30)) pool_release_all();
}

// Device buffer from the caching allocator, returned to it when it goes out of scope
template <class T>
struct DevBuf {
    T* p = nullptr;
    size_t n = 0;
    explicit DevBuf(size_t n_) : n(n_) { if (n) p = (T*)pool_alloc(n * sizeof(T)); }
    ~DevBuf() { if (p) pool_free(p, n * sizeof(T)); }
    DevBuf(const DevBuf&) = delete;
    DevBuf& operator=(const DevBuf&) = delete;
};

// cuFFT plans are expensive to create; they are created once per (size, type, batch) and reused
cufftHandle get_plan(int n, cufftType type, int batch) {
    static std::map<std::tuple<int, int, int>, cufftHandle> plans;
    auto key = std::make_tuple(n, (int)type, batch);
    auto it = plans.find(key);
    if (it != plans.end()) return it->second;
    cufftHandle h;
    CKFFT(cufftPlan1d(&h, n, type, batch));
    plans[key] = h;
    return h;
}

struct Square {
    __host__ __device__ double operator()(float v) const { return (double)v * (double)v; }
};

// prefix[i] = sum of x[k]^2 for k < i  (double precision; used for frame energies)
void device_prefix_squares(const float* d_x, size_t len, double* d_P) {
    CK(cudaMemset(d_P, 0, sizeof(double)));
    thrust::transform_inclusive_scan(thrust::device, d_x, d_x + len, d_P + 1, Square(), thrust::plus<double>());
}

// ===================================================================== YIN (direct)
// One block per frame. The frame's W + tau_max samples are staged in shared memory; each thread
// computes d(tau) for several lags, summing over j in increasing order exactly like the CPU loop,
// so d() is bit-identical to the CPU result. Thread 0 then runs the same yin_choose / yin_finish.
__global__ void yin_direct_kernel(const float* __restrict__ xp, const double* __restrict__ P, int F, int hop,
                                  int W, int tmin, int tmax, float thr, float vmax, float rmsmin, int sr,
                                  float* __restrict__ f0) {
    extern __shared__ float sh[];
    float* seg = sh;
    float* d = seg + W + tmax + 1;
    float* cm = d + tmax + 1;
    const int k = blockIdx.x;
    const size_t s = (size_t)k * hop;
    for (int i = threadIdx.x; i < W + tmax + 1; i += blockDim.x) seg[i] = xp[s + i];
    __syncthreads();
    for (int t = threadIdx.x + 1; t <= tmax; t += blockDim.x) {
        float acc = 0.0f;
        for (int j = 0; j < W; ++j) {
            float v = seg[j] - seg[j + t];   // seg[j] is a broadcast, seg[j+t] is consecutive across threads
            acc = acc + v * v;
        }
        d[t] = acc;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        d[0] = 0.0f;
        int tau = yin_choose(d, cm, tmin, tmax, thr);
        float rms = (float)sqrt((P[s + W] - P[s]) / W);
        f0[k] = yin_finish(cm, tau, tmax, sr, vmax, rms, rmsmin);
    }
}

// ===================================================================== YIN (FFT)
// Builds, for a chunk of frames, a = the W-sample window and b = the next W + tau_max samples,
// each zero padded to N. Frames past the end of the signal are all zeros.
__global__ void yin_fill_kernel(const float* __restrict__ xp, int F, int k0, int chunk, int hop, int W, int L,
                                int N, float* __restrict__ a, float* __restrict__ b) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= (size_t)chunk * N) return;
    int f = (int)(idx / N), i = (int)(idx % N), k = k0 + f;
    float v = 0.0f;
    if (k < F && i < L) v = xp[(size_t)k * hop + i];
    a[idx] = (i < W) ? v : 0.0f;
    b[idx] = v;
}

// C = conj(A) * B (cross-correlation in the frequency domain), written over A
__global__ void conj_mul_kernel(cufftComplex* A, const cufftComplex* __restrict__ B, size_t count) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    cufftComplex x = A[i], y = B[i];
    A[i] = make_cuFloatComplex(x.x * y.x + x.y * y.y, x.x * y.y - x.y * y.x);
}

// d(tau) = e(0) + e(tau) - 2 r(tau), then the same yin_choose / yin_finish as the CPU
__global__ void yin_corr_kernel(const float* __restrict__ r, const double* __restrict__ P, int F, int k0, int hop,
                                int W, int N, int tmin, int tmax, float thr, float vmax, float rmsmin, int sr,
                                float* __restrict__ f0) {
    extern __shared__ float sh[];
    float* d = sh;
    float* cm = d + tmax + 1;
    const int f = blockIdx.x, k = k0 + f;
    if (k >= F) return;
    const size_t s = (size_t)k * hop;
    const double e0 = P[s + W] - P[s];
    const float* rf = r + (size_t)f * N;
    for (int t = threadIdx.x + 1; t <= tmax; t += blockDim.x) {
        double et = P[s + t + W] - P[s + t];
        double v = e0 + et - 2.0 * ((double)rf[t] / N);   // cuFFT's inverse is not scaled by 1/N
        d[t] = v > 0.0 ? (float)v : 0.0f;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        d[0] = 0.0f;
        int tau = yin_choose(d, cm, tmin, tmax, thr);
        f0[k] = yin_finish(cm, tau, tmax, sr, vmax, (float)sqrt(e0 / W), rmsmin);
    }
}

// ===================================================================== features
__global__ void feat_fill_kernel(const float* __restrict__ x, int n, int F, int k0, int chunk, int hop, int N,
                                 const float* __restrict__ win, float* __restrict__ out) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= (size_t)chunk * N) return;
    int f = (int)(idx / N), i = (int)(idx % N), k = k0 + f;
    size_t src = (size_t)k * hop + i;
    out[idx] = (k < F && src < (size_t)n) ? x[src] * win[i] : 0.0f;
}

// One block per frame: power spectrum in shared memory, then mel energies, log, DCT and log energy.
// Each sum runs in the same order as the CPU code.
__global__ void feat_mel_kernel(const cufftComplex* __restrict__ spec, int F, int k0, int nb, int M,
                                const float* __restrict__ mel, const int* __restrict__ mlo, const int* __restrict__ mhi,
                                const float* __restrict__ dct, float* __restrict__ feat) {
    extern __shared__ float sh[];
    float* pw = sh;
    float* logmel = pw + nb;
    const int f = blockIdx.x, k = k0 + f;
    if (k >= F) return;
    const cufftComplex* sp = spec + (size_t)f * nb;
    for (int i = threadIdx.x; i < nb; i += blockDim.x) pw[i] = sp[i].x * sp[i].x + sp[i].y * sp[i].y;
    __syncthreads();
    if (threadIdx.x < M) {
        const float* w = mel + (size_t)threadIdx.x * nb;
        float e = 0.0f;
        for (int i = mlo[threadIdx.x]; i < mhi[threadIdx.x]; ++i) e = e + w[i] * pw[i];
        logmel[threadIdx.x] = logf(e + 1e-10f);
    } else if (threadIdx.x == M) {
        float e = 0.0f;
        for (int i = 0; i < nb; ++i) e = e + pw[i];
        feat[(size_t)k * FEAT_DIM + FEAT_DIM - 1] = logf(e + 1e-10f);
    }
    __syncthreads();
    if (threadIdx.x < FEAT_DIM - 1) {
        const float* c = dct + (size_t)threadIdx.x * M;
        float s = 0.0f;
        for (int m = 0; m < M; ++m) s = s + c[m] * logmel[m];
        feat[(size_t)k * FEAT_DIM + threadIdx.x] = s;
    }
}

// ===================================================================== DTW
// Naive wavefront: one launch per anti-diagonal i + j = dg, one thread per cell, all reads from
// global memory (cells of one diagonal are m-1 floats apart, so accesses are not coalesced).
__global__ void dtw_diag_kernel(const float* __restrict__ A, const float* __restrict__ B, float* D, int n, int m,
                                int dg, int i_lo, int len) {
    int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= len) return;
    int i = i_lo + t, j = dg - i;
    float c = feat_dist(A + (size_t)i * FEAT_DIM, B + (size_t)j * FEAT_DIM);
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

// Tiled wavefront: launch per anti-diagonal of T x T tiles; one block per tile, thread r owns row r.
// Inside the tile the threads sweep the 2T-1 inner anti-diagonals: at step s thread r computes
// column c = s - r. "up" comes from thread r-1 through shared memory (col[]), "left" and "diag"
// stay in registers. The tile is written to global memory row by row at the end (coalesced).
__global__ void dtw_tile_kernel(const float* __restrict__ A, const float* __restrict__ B, float* D, int n, int m,
                                int T, int td, int TC) {
    extern __shared__ float sh[];
    float* Bs = sh;                     // T x FEAT_DIM lead features of this tile's columns
    float* col = Bs + T * FEAT_DIM;     // T: latest value in each column
    float* tile = col + T;              // T x T results
    const int r0 = max(0, td - TC + 1);
    const int tr = r0 + blockIdx.x, tc = td - tr;
    const int i0 = tr * T, j0 = tc * T, r = threadIdx.x, i = i0 + r;

    for (int idx = r; idx < T * FEAT_DIM; idx += T) {
        int c = idx / FEAT_DIM, j = j0 + c;
        Bs[idx] = (j < m) ? B[(size_t)j * FEAT_DIM + idx % FEAT_DIM] : 0.0f;
    }
    float a[FEAT_DIM];
    for (int d = 0; d < FEAT_DIM; ++d) a[d] = (i < n) ? A[(size_t)i * FEAT_DIM + d] : 0.0f;
    // boundary values from neighbouring tiles (DTW_INF outside the matrix, exactly like the CPU code)
    for (int c = r; c < T; c += T) {
        int j = j0 + c;
        col[c] = (i0 > 0 && j < m) ? D[(size_t)(i0 - 1) * m + j] : DTW_INF;
    }
    float left = (j0 > 0 && i < n) ? D[(size_t)i * m + j0 - 1] : DTW_INF;
    float diag = DTW_INF;
    if (j0 > 0 && i - 1 >= 0 && i - 1 < n) diag = D[(size_t)(i - 1) * m + j0 - 1];
    __syncthreads();

    for (int s = 0; s < 2 * T - 1; ++s) {
        int c = s - r, j = j0 + c;
        if (c >= 0 && c < T && i < n && j < m) {
            float up = col[c];   // written by thread r-1 in the previous step (or the top boundary)
            float cost = feat_dist(a, Bs + c * FEAT_DIM);
            float prev = (i == 0 && j == 0) ? 0.0f : min3(diag, up, left);
            float val = cost + prev;
            col[c] = val;
            tile[r * T + c] = val;
            diag = up;           // the diagonal of (i, j+1) is (i-1, j)
            left = val;
        }
        __syncthreads();
    }
    for (int idx = r; idx < T * T; idx += T) {
        int rr = idx / T, cc = idx % T;
        if (i0 + rr < n && j0 + cc < m) D[(size_t)(i0 + rr) * m + j0 + cc] = tile[idx];
    }
}

// Backtrack on the device (a short sequential walk; avoids copying the whole matrix to the host)
__global__ void dtw_backtrack_kernel(const float* __restrict__ D, int n, int m, int2* path, int* len) {
    int i = n - 1, j = m - 1, k = 0;
    path[k++] = make_int2(i, j);
    while (i > 0 || j > 0) {
        if (i == 0) --j;
        else if (j == 0) --i;
        else {
            float dg = D[(size_t)(i - 1) * m + j - 1], up = D[(size_t)(i - 1) * m + j], lf = D[(size_t)i * m + j - 1];
            if (dg <= up && dg <= lf) { --i; --j; }
            else if (up <= lf) --i;
            else --j;
        }
        path[k++] = make_int2(i, j);
    }
    *len = k;
}

// ===================================================================== PSOLA
// One thread per output sample: find the grains whose window covers it (binary search over the
// sorted synthesis marks) and add them in increasing order, like the serial scatter loop.
__global__ void psola_kernel(const float* __restrict__ x, int n, const int* __restrict__ syn,
                             const int* __restrict__ ana, const int* __restrict__ half, int G, int max_half,
                             float* __restrict__ y) {
    int o = blockIdx.x * blockDim.x + threadIdx.x;
    if (o >= n) return;
    int lo = 0, hi = G, key = o - max_half;   // first g with syn[g] > key
    while (lo < hi) {
        int mid = (lo + hi) >> 1;
        if (syn[mid] <= key) lo = mid + 1; else hi = mid;
    }
    float acc = 0.0f, ws = 0.0f;
    for (int g = lo; g < G && syn[g] < o + max_half; ++g) {
        int i = o - syn[g], L = half[g];
        if (i <= -L || i >= L) continue;
        int src = ana[g] + i;
        float w = psola_window(i, L);
        float v = (src >= 0 && src < n) ? x[src] : 0.0f;
        acc = acc + w * v;
        ws = ws + w;
    }
    y[o] = ws > 1e-6f ? acc / ws : 0.0f;
}

unsigned blocks_for(size_t count, int bs) { return (unsigned)((count + bs - 1) / bs); }
}  // namespace

// ===================================================================== host functions
int gpu_count() {
    int c = 0;
    if (cudaGetDeviceCount(&c) != cudaSuccess) return 0;
    return c;
}

int gpu_init(int device, std::string& name, std::string& err) {
    cudaError_t e = cudaSetDevice(device);
    if (e == cudaSuccess) e = cudaFree(0);   // create the context now, not inside a timed region
    if (e != cudaSuccess) { err = cudaGetErrorString(e); return (int)e; }
    cudaDeviceProp prop;
    cudaGetDeviceProperties(&prop, device);
    name = prop.name;
    return 0;
}

std::vector<float> yin_gpu(const std::vector<float>& x, const Params& p, bool use_fft, GpuTimes& t) {
    const int F = yin_frames((int)x.size(), p);
    const size_t len = (size_t)F * p.yin_hop + p.yin_w + p.tau_max + 1;   // same padding as pad_for_yin
    DevBuf<float> d_x(len), d_f0(F);
    DevBuf<double> d_P(len + 1);
    EvTimer ev;
    ev.start();
    // copy the signal and zero the padding on the device (no padded copy on the host)
    CK(cudaMemcpy(d_x.p, x.data(), x.size() * sizeof(float), cudaMemcpyHostToDevice));
    CK(cudaMemset(d_x.p + x.size(), 0, (len - x.size()) * sizeof(float)));
    t.h2d += ev.stop();

    if (!use_fft) {
        ev.start();
        device_prefix_squares(d_x.p, len, d_P.p);
        size_t shm = (size_t)(p.yin_w + p.tau_max + 1 + 2 * (p.tau_max + 1)) * sizeof(float);
        yin_direct_kernel<<<F, 128, shm>>>(d_x.p, d_P.p, F, p.yin_hop, p.yin_w, p.tau_min, p.tau_max, p.yin_thresh,
                                          p.voiced_max, p.rms_min, p.sr, d_f0.p);
        CK(cudaGetLastError());
        t.kernel += ev.stop();
    } else {
        const int N = p.yin_fft, nb = N / 2 + 1, L = p.yin_w + p.tau_max;
        const int chunk = std::min(F, 4096);   // frames per batched FFT (bounds the memory use)
        DevBuf<float> d_a((size_t)chunk * N), d_b((size_t)chunk * N);
        DevBuf<cufftComplex> d_A((size_t)chunk * nb), d_B((size_t)chunk * nb);
        cufftHandle fwd = get_plan(N, CUFFT_R2C, chunk), inv = get_plan(N, CUFFT_C2R, chunk);
        ev.start();
        device_prefix_squares(d_x.p, len, d_P.p);
        size_t shm = (size_t)2 * (p.tau_max + 1) * sizeof(float);
        for (int k0 = 0; k0 < F; k0 += chunk) {
            size_t cnt = (size_t)chunk * N;
            yin_fill_kernel<<<blocks_for(cnt, 256), 256>>>(d_x.p, F, k0, chunk, p.yin_hop, p.yin_w, L, N, d_a.p, d_b.p);
            CKFFT(cufftExecR2C(fwd, d_a.p, d_A.p));
            CKFFT(cufftExecR2C(fwd, d_b.p, d_B.p));
            size_t cc = (size_t)chunk * nb;
            conj_mul_kernel<<<blocks_for(cc, 256), 256>>>(d_A.p, d_B.p, cc);
            CKFFT(cufftExecC2R(inv, d_A.p, d_a.p));   // correlation, reusing d_a
            yin_corr_kernel<<<chunk, 128, shm>>>(d_a.p, d_P.p, F, k0, p.yin_hop, p.yin_w, N, p.tau_min, p.tau_max,
                                                 p.yin_thresh, p.voiced_max, p.rms_min, p.sr, d_f0.p);
        }
        CK(cudaGetLastError());
        t.kernel += ev.stop();
    }
    std::vector<float> f0(F);
    ev.start();
    CK(cudaMemcpy(f0.data(), d_f0.p, F * sizeof(float), cudaMemcpyDeviceToHost));
    t.d2h += ev.stop();
    return f0;
}

Features features_gpu(const std::vector<float>& x, const Params& p, const DspTables& tab, GpuTimes& t) {
    const int n = (int)x.size(), N = p.feat_n, nb = N / 2 + 1, M = p.n_mels;
    Features f;
    f.frames = feat_frames(n, p);
    const int F = f.frames, chunk = std::min(F, 4096);
    DevBuf<float> d_x(n), d_win(N), d_mel(tab.mel.size()), d_dct(tab.dct.size()), d_feat((size_t)F * FEAT_DIM);
    DevBuf<float> d_frames((size_t)chunk * N);
    DevBuf<cufftComplex> d_spec((size_t)chunk * nb);
    DevBuf<int> d_lo(M), d_hi(M);
    cufftHandle plan = get_plan(N, CUFFT_R2C, chunk);
    EvTimer ev;
    ev.start();
    CK(cudaMemcpy(d_x.p, x.data(), n * sizeof(float), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_win.p, tab.feat_window.data(), N * sizeof(float), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_mel.p, tab.mel.data(), tab.mel.size() * sizeof(float), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_dct.p, tab.dct.data(), tab.dct.size() * sizeof(float), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_lo.p, tab.mel_lo.data(), M * sizeof(int), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_hi.p, tab.mel_hi.data(), M * sizeof(int), cudaMemcpyHostToDevice));
    t.h2d += ev.stop();
    ev.start();
    size_t shm = (size_t)(nb + M) * sizeof(float);
    for (int k0 = 0; k0 < F; k0 += chunk) {
        size_t cnt = (size_t)chunk * N;
        feat_fill_kernel<<<blocks_for(cnt, 256), 256>>>(d_x.p, n, F, k0, chunk, p.feat_hop, N, d_win.p, d_frames.p);
        CKFFT(cufftExecR2C(plan, d_frames.p, d_spec.p));
        feat_mel_kernel<<<chunk, 64, shm>>>(d_spec.p, F, k0, nb, M, d_mel.p, d_lo.p, d_hi.p, d_dct.p, d_feat.p);
    }
    CK(cudaGetLastError());
    t.kernel += ev.stop();
    f.v.resize((size_t)F * FEAT_DIM);
    ev.start();
    CK(cudaMemcpy(f.v.data(), d_feat.p, f.v.size() * sizeof(float), cudaMemcpyDeviceToHost));
    t.d2h += ev.stop();
    normalize_features(f);   // 13 short reductions, same host code as the CPU versions
    return f;
}

float dtw_gpu(const Features& a, const Features& b, int variant, int tile, std::vector<PathPoint>& path, GpuTimes& t) {
    const int n = a.frames, m = b.frames;
    size_t freeb = 0, totalb = 0;
    cudaMemGetInfo(&freeb, &totalb);
    if ((size_t)n * m * sizeof(float) > freeb)
        throw std::runtime_error("DTW matrix (" + std::to_string((size_t)n * m * 4 >> 20) + " MB) does not fit in GPU memory");
    DevBuf<float> d_A(a.v.size()), d_B(b.v.size()), d_D((size_t)n * m);
    DevBuf<int2> d_path((size_t)n + m);
    DevBuf<int> d_len(1);
    EvTimer ev;
    ev.start();
    CK(cudaMemcpy(d_A.p, a.v.data(), a.v.size() * sizeof(float), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_B.p, b.v.data(), b.v.size() * sizeof(float), cudaMemcpyHostToDevice));
    t.h2d += ev.stop();
    ev.start();
    if (variant == 0) {
        for (int dg = 0; dg < n + m - 1; ++dg) {
            int i_lo = std::max(0, dg - (m - 1)), i_hi = std::min(dg, n - 1), len = i_hi - i_lo + 1;
            dtw_diag_kernel<<<blocks_for(len, 256), 256>>>(d_A.p, d_B.p, d_D.p, n, m, dg, i_lo, len);
        }
    } else {
        const int T = tile, TR = (n + T - 1) / T, TC = (m + T - 1) / T;
        size_t shm = (size_t)(T * FEAT_DIM + T + T * T) * sizeof(float);
        for (int td = 0; td < TR + TC - 1; ++td) {
            int r0 = std::max(0, td - TC + 1), r1 = std::min(td, TR - 1);
            dtw_tile_kernel<<<r1 - r0 + 1, T, shm>>>(d_A.p, d_B.p, d_D.p, n, m, T, td, TC);
        }
    }
    CK(cudaGetLastError());
    dtw_backtrack_kernel<<<1, 1>>>(d_D.p, n, m, d_path.p, d_len.p);
    CK(cudaGetLastError());
    t.kernel += ev.stop();
    int plen = 0;
    float cost = 0.0f;
    ev.start();
    CK(cudaMemcpy(&plen, d_len.p, sizeof(int), cudaMemcpyDeviceToHost));
    std::vector<int2> tmp(plen);
    CK(cudaMemcpy(tmp.data(), d_path.p, plen * sizeof(int2), cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(&cost, d_D.p + (size_t)n * m - 1, sizeof(float), cudaMemcpyDeviceToHost));
    t.d2h += ev.stop();
    path.resize(plen);
    for (int k = 0; k < plen; ++k) path[k] = {tmp[plen - 1 - k].x, tmp[plen - 1 - k].y};
    return cost;
}

std::vector<float> psola_gpu(const std::vector<float>& x, const PsolaMarks& mk, GpuTimes& t) {
    const int n = (int)x.size(), G = (int)mk.syn.size();
    DevBuf<float> d_x(n), d_y(n);
    DevBuf<int> d_syn(G), d_ana(G), d_half(G);
    EvTimer ev;
    ev.start();
    CK(cudaMemcpy(d_x.p, x.data(), n * sizeof(float), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_syn.p, mk.syn.data(), G * sizeof(int), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_ana.p, mk.ana.data(), G * sizeof(int), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_half.p, mk.half.data(), G * sizeof(int), cudaMemcpyHostToDevice));
    t.h2d += ev.stop();
    ev.start();
    psola_kernel<<<blocks_for(n, 256), 256>>>(d_x.p, n, d_syn.p, d_ana.p, d_half.p, G, mk.max_half, d_y.p);
    CK(cudaGetLastError());
    t.kernel += ev.stop();
    std::vector<float> y(n);
    ev.start();
    CK(cudaMemcpy(y.data(), d_y.p, n * sizeof(float), cudaMemcpyDeviceToHost));
    t.d2h += ev.stop();
    return y;
}
