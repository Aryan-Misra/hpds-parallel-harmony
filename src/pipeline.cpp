#include "pipeline.h"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <fstream>
#include <sstream>
#include <stdexcept>

namespace {
[[maybe_unused]] bool is_cuda(const Config& c) { return c.impl == "cuda"; }

std::vector<float> run_yin(const std::vector<float>& x, const Params& p, const Config& c, GpuTimes& g) {
    if (c.impl == "serial") return yin_serial(x, p, c.yin_fft);
    if (c.impl == "omp") return yin_omp(x, p, c.yin_fft);
#ifdef USE_CUDA
    if (is_cuda(c)) return yin_gpu(x, p, c.yin_fft, g);
#endif
    (void)g;
    throw std::runtime_error("implementation not available in this build: " + c.impl);
}

Features run_feat(const std::vector<float>& x, const Params& p, const DspTables& t, const Config& c, GpuTimes& g) {
    if (c.impl == "serial") return features_serial(x, p, t);
    if (c.impl == "omp") return features_omp(x, p, t);
#ifdef USE_CUDA
    if (is_cuda(c)) return features_gpu(x, p, t, g);
#endif
    (void)g;
    throw std::runtime_error("implementation not available in this build: " + c.impl);
}
}  // namespace

float run_dtw(const Features& a, const Features& b, const Config& c, std::vector<PathPoint>& path, GpuTimes& g) {
    if (c.impl == "serial" || c.impl == "omp") {
        CostMatrix D;
        float cost = c.impl == "serial" ? dtw_serial(a, b, D) : dtw_omp(a, b, D, c.cpu_tile);
        path = dtw_backtrack(D, a.frames, b.frames);
        return cost;
    }
#ifdef USE_CUDA
    if (is_cuda(c)) return dtw_gpu(a, b, c.dtw_variant, c.gpu_tile, path, g);
#endif
    (void)g;
    throw std::runtime_error("implementation not available in this build: " + c.impl);
}

std::vector<float> run_psola(const std::vector<float>& x, const PsolaMarks& mk, const Config& c, GpuTimes& g) {
    if (c.impl == "serial") return psola_serial(x, mk);
    if (c.impl == "omp") return psola_omp(x, mk);
#ifdef USE_CUDA
    if (is_cuda(c)) return psola_gpu(x, mk, g);
#endif
    (void)g;
    throw std::runtime_error("implementation not available in this build: " + c.impl);
}

PipelineResult run_pipeline(const Audio& take, const Audio& lead, const Params& p, const DspTables& tab,
                            const Config& c, StageMs& ms) {
    PipelineResult r;
    Timer all;
    { Timer t; r.f0 = run_yin(take.x, p, c, ms.gpu); ms.yin += t.ms(); }
    { Timer t; r.ft = run_feat(take.x, p, tab, c, ms.gpu); r.fl = run_feat(lead.x, p, tab, c, ms.gpu); ms.feat += t.ms(); }
    { Timer t; r.dtw_cost = run_dtw(r.ft, r.fl, c, r.path, ms.gpu); ms.dtw += t.ms(); }
    {
        Timer t;
        r.marks = psola_marks((int)take.x.size(), r.f0, p);   // short sequential scan, same for all versions
        r.y = run_psola(take.x, r.marks, c, ms.gpu);
        ms.psola += t.ms();
    }
    ms.total += all.ms();
    return r;
}

// For each take frame, the mean lead frame it is matched to on the warping path
static std::vector<double> mean_lead_frame(const std::vector<PathPoint>& path, int n) {
    std::vector<double> s(n, 0.0), c(n, 0.0);
    for (const PathPoint& q : path) { s[q.i] += q.j; c[q.i] += 1.0; }
    for (int i = 0; i < n; ++i) s[i] = c[i] > 0 ? s[i] / c[i] : 0.0;
    return s;
}

VerifyReport verify(const PipelineResult& ref, const PipelineResult& got, const Config& c, const std::vector<float>& x) {
    VerifyReport v;
    v.frames = (int)ref.f0.size();
    for (size_t k = 0; k < ref.f0.size() && k < got.f0.size(); ++k) {
        float a = ref.f0[k], b = got.f0[k];
        if (std::memcmp(&a, &b, sizeof(float)) == 0) ++v.f0_bit_identical;
        if ((a > 0) != (b > 0)) { ++v.voicing_mismatch; continue; }
        if (a > 0 && b > 0) {
            ++v.both_voiced;
            v.f0_max_cents = std::max(v.f0_max_cents, std::fabs(1200.0 * std::log2((double)b / a)));
        }
    }
    for (size_t i = 0; i < ref.ft.v.size() && i < got.ft.v.size(); ++i)
        v.feat_max_abs = std::max(v.feat_max_abs, (double)std::fabs(ref.ft.v[i] - got.ft.v[i]));
    for (size_t i = 0; i < ref.fl.v.size() && i < got.fl.v.size(); ++i)
        v.feat_max_abs = std::max(v.feat_max_abs, (double)std::fabs(ref.fl.v[i] - got.fl.v[i]));

    // Stage-isolated checks: run this implementation's DTW and PSOLA on exactly the reference inputs.
    GpuTimes g;
    std::vector<PathPoint> p2;
    float cost2 = run_dtw(ref.ft, ref.fl, c, p2, g);
    bool same_path = p2.size() == ref.path.size();
    for (size_t k = 0; same_path && k < p2.size(); ++k) same_path = p2[k].i == ref.path[k].i && p2[k].j == ref.path[k].j;
    v.dtw_same_input_exact = same_path && std::memcmp(&cost2, &ref.dtw_cost, sizeof(float)) == 0;
    std::vector<float> y2 = run_psola(x, ref.marks, c, g);
    v.psola_same_input_exact = y2.size() == ref.y.size() &&
                               (y2.empty() || std::memcmp(y2.data(), ref.y.data(), y2.size() * sizeof(float)) == 0);

    // end to end: fraction of take frames whose matched lead frame agrees within half a frame
    std::vector<double> a = mean_lead_frame(ref.path, ref.ft.frames), b = mean_lead_frame(got.path, got.ft.frames);
    int agree = 0, n = (int)std::min(a.size(), b.size());
    for (int i = 0; i < n; ++i) if (std::fabs(a[i] - b[i]) <= 0.5) ++agree;
    v.path_agreement = n ? (double)agree / n : 0.0;
    for (size_t i = 0; i < ref.y.size() && i < got.y.size(); ++i)
        v.psola_max_abs = std::max(v.psola_max_abs, (double)std::fabs(ref.y[i] - got.y[i]));
    return v;
}

bool read_truth(const std::string& path, Truth& t, std::string& err) {
    std::ifstream f(path);
    if (!f) { err = "cannot open " + path; return false; }
    std::string line, tag;
    while (std::getline(f, line)) {
        if (line.empty() || line[0] == '#') continue;
        std::istringstream ss(line);
        ss >> tag;
        if (tag == "f0") { int k; float a, b; ss >> k >> a >> b; if ((int)t.f0.size() <= k) { t.f0.resize(k + 1, -1); t.target.resize(k + 1, -1); } t.f0[k] = a; t.target[k] = b; }
        else if (tag == "map") { int k; float s; ss >> k >> s; if ((int)t.lead_time.size() <= k) t.lead_time.resize(k + 1, -1); t.lead_time[k] = s; }
    }
    return true;
}

Accuracy evaluate(const PipelineResult& r, const Truth& t, const Params& p, const DspTables& tab) {
    (void)tab;
    Accuracy a;
    // pitch tracking
    int voiced = 0, hit = 0, det = 0, unv = 0, fa = 0;
    for (size_t k = 0; k < r.f0.size() && k < t.f0.size(); ++k) {
        float tr = t.f0[k], e = r.f0[k];
        if (tr < 0) continue;                       // near a note boundary: not scored
        if (tr > 0) {
            ++voiced;
            if (e > 0) { ++det; if (std::fabs(1200.0 * std::log2((double)e / tr)) < 50.0) ++hit; }
        } else {
            ++unv;
            if (e > 0) ++fa;
        }
    }
    a.rpa50 = voiced ? (double)hit / voiced : 0;
    a.voicing_recall = voiced ? (double)det / voiced : 0;
    a.voicing_false_alarm = unv ? (double)fa / unv : 0;
    // alignment
    std::vector<double> lf = mean_lead_frame(r.path, r.ft.frames);
    double err = 0;
    int cnt = 0;
    std::vector<double> errs;
    for (int i = 0; i < r.ft.frames && i < (int)t.lead_time.size(); ++i) {
        if (t.lead_time[i] < 0) continue;
        double est = (lf[i] * p.feat_hop + p.feat_n / 2.0) / p.sr;
        err += std::fabs(est - t.lead_time[i]);
        errs.push_back(std::fabs(est - t.lead_time[i]));
        ++cnt;
    }
    a.align_err_ms = cnt ? 1000.0 * err / cnt : 0;
    if (!errs.empty()) {
        std::sort(errs.begin(), errs.end());
        size_t h = errs.size() / 2;
        a.align_median_ms = 1000.0 * (errs.size() % 2 ? errs[h] : 0.5 * (errs[h - 1] + errs[h]));
        a.align_within50 = (double)(std::upper_bound(errs.begin(), errs.end(), 0.050) - errs.begin()) / errs.size();
    }
    // pitch correction: re-track the corrected output and compare both to the intended notes
    std::vector<float> f_after = yin_serial(r.y, p, true);
    double sb = 0, sa = 0;
    int nb = 0, na = 0;
    for (size_t k = 0; k < t.target.size() && k < r.f0.size(); ++k) {
        if (t.target[k] <= 0) continue;
        if (r.f0[k] > 0) { sb += std::fabs(1200.0 * std::log2((double)r.f0[k] / t.target[k])); ++nb; }
        if (k < f_after.size() && f_after[k] > 0) { sa += std::fabs(1200.0 * std::log2((double)f_after[k] / t.target[k])); ++na; }
    }
    a.cents_before = nb ? sb / nb : 0;
    a.cents_after = na ? sa / na : 0;
    return a;
}
