// harmony: runs the pipeline on one harmony take and its lead with a chosen implementation.
//
//   harmony --take take.wav --lead lead.wav --impl serial|omp|cuda [options]
//     --yin fft|direct      YIN difference function (default fft)
//     --dtw tiled|naive     GPU DTW kernel (default tiled)
//     --tile N              GPU DTW tile size: 16, 32 or 64 (default 32)
//     --cpu-tile N          OpenMP DTW tile size (default 64)
//     --reps R              timed repetitions (default 3), after one untimed warm-up run
//     --verify              also run the serial version and compare every stage
//     --truth file.truth    report accuracy against the generator's ground truth
//     --out out.wav         write the pitch-corrected take
//     --device D            GPU to use (default 0)
// The number of OpenMP threads is set with OMP_NUM_THREADS.
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>
#include "pipeline.h"
#include "wav.h"

static void usage() {
    std::fprintf(stderr, "usage: harmony --take T.wav --lead L.wav --impl serial|omp|cuda [--yin fft|direct] "
                         "[--dtw tiled|naive] [--tile N] [--cpu-tile N] [--reps R] [--verify] [--truth F] "
                         "[--out O.wav] [--device D]\n");
}

int main(int argc, char** argv) {
    std::string take_path, lead_path, truth_path, out_path, dump_path, path_dump;
    Config c;
    int reps = 3, device = 0;
    bool do_verify = false;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto next = [&]() -> std::string {
            if (i + 1 >= argc) { usage(); std::exit(2); }
            return argv[++i];
        };
        if (a == "--take") take_path = next();
        else if (a == "--lead") lead_path = next();
        else if (a == "--impl") c.impl = next();
        else if (a == "--yin") c.yin_fft = next() != "direct";
        else if (a == "--dtw") c.dtw_variant = next() == "naive" ? 0 : 1;
        else if (a == "--tile") c.gpu_tile = std::atoi(next().c_str());
        else if (a == "--cpu-tile") c.cpu_tile = std::atoi(next().c_str());
        else if (a == "--reps") reps = std::atoi(next().c_str());
        else if (a == "--verify") do_verify = true;
        else if (a == "--truth") truth_path = next();
        else if (a == "--out") out_path = next();
        else if (a == "--device") device = std::atoi(next().c_str());
        else if (a == "--dump-f0") dump_path = next();
        else if (a == "--dump-path") path_dump = next();
        else { usage(); return 2; }
    }
    (void)device;
    if (take_path.empty() || lead_path.empty()) { usage(); return 2; }
    if (c.gpu_tile != 16 && c.gpu_tile != 32 && c.gpu_tile != 64) { std::fprintf(stderr, "--tile must be 16, 32 or 64\n"); return 2; }

    Params p;
    Audio take, lead;
    std::string err;
    if (!read_wav(take_path, take, err) || !read_wav(lead_path, lead, err)) { std::fprintf(stderr, "%s\n", err.c_str()); return 1; }
    if (take.sr != p.sr || lead.sr != p.sr) { std::fprintf(stderr, "all files must be %d Hz\n", p.sr); return 1; }
    DspTables tab = make_tables(p);

    std::string devname = "-";
#ifdef USE_CUDA
    if (c.impl == "cuda") {
        if (gpu_init(device, devname, err)) { std::fprintf(stderr, "GPU init failed: %s\n", err.c_str()); return 1; }
    }
#else
    if (c.impl == "cuda") { std::fprintf(stderr, "this build has no CUDA support (use harmony_cuda)\n"); return 1; }
#endif
    int threads = c.impl == "omp" ? omp_threads() : 1;
    std::printf("INFO impl=%s yin=%s dtw=%s tile=%d cpu_tile=%d threads=%d gpu=\"%s\" take_s=%.3f lead_s=%.3f "
                "yin_frames=%d feat_take=%d feat_lead=%d take=%s\n",
                c.impl.c_str(), c.yin_fft ? "fft" : "direct", c.impl == "cuda" ? (c.dtw_variant ? "tiled" : "naive") : "-",
                c.gpu_tile, c.cpu_tile, threads, devname.c_str(), take.seconds(), lead.seconds(),
                yin_frames((int)take.x.size(), p), feat_frames((int)take.x.size(), p), feat_frames((int)lead.x.size(), p),
                take_path.c_str());

    try {
        PipelineResult r;
        { StageMs warm; r = run_pipeline(take, lead, p, tab, c, warm); }   // warm-up (allocations, cuFFT plans, caches)
        for (int rep = 1; rep <= reps; ++rep) {
            StageMs ms;
            r = run_pipeline(take, lead, p, tab, c, ms);
            std::printf("TIME rep=%d yin=%.3f feat=%.3f dtw=%.3f psola=%.3f total=%.3f h2d=%.3f kernel=%.3f d2h=%.3f\n", rep,
                        ms.yin, ms.feat, ms.dtw, ms.psola, ms.total, ms.gpu.h2d, ms.gpu.kernel, ms.gpu.d2h);
            std::fflush(stdout);
        }
        int voiced = 0;
        for (float f : r.f0) voiced += f > 0;
        double e = 0;
        for (float v : r.y) e += (double)v * v;
        std::printf("CHECK voiced_frames=%d dtw_cost=%.6f path_len=%zu out_rms=%.6f\n", voiced, r.dtw_cost, r.path.size(),
                    r.y.empty() ? 0.0 : std::sqrt(e / r.y.size()));

        if (do_verify) {
            Config ref_c;
            ref_c.impl = "serial";
            ref_c.yin_fft = c.yin_fft;
            StageMs ms;
            PipelineResult ref = run_pipeline(take, lead, p, tab, ref_c, ms);
            VerifyReport v = verify(ref, r, c, take.x);
            std::printf("VERIFY impl=%s yin=%s frames=%d f0_bit_identical=%d voicing_mismatch=%d f0_max_cents=%.6f "
                        "feat_max_abs=%.3e dtw_same_input_exact=%d path_agreement=%.4f psola_same_input_exact=%d "
                        "psola_max_abs=%.3e serial_ms=%.1f\n",
                        c.impl.c_str(), c.yin_fft ? "fft" : "direct", v.frames, v.f0_bit_identical, v.voicing_mismatch,
                        v.f0_max_cents, v.feat_max_abs, (int)v.dtw_same_input_exact, v.path_agreement,
                        (int)v.psola_same_input_exact, v.psola_max_abs, ms.total);
        }
        if (!truth_path.empty()) {
            Truth t;
            if (!read_truth(truth_path, t, err)) { std::fprintf(stderr, "%s\n", err.c_str()); return 1; }
            Accuracy a = evaluate(r, t, p, tab);
            std::printf("ACCURACY rpa50=%.4f voicing_recall=%.4f voicing_false_alarm=%.4f align_err_ms=%.2f "
                        "cents_before=%.2f cents_after=%.2f align_median_ms=%.2f align_within50=%.4f\n",
                        a.rpa50, a.voicing_recall, a.voicing_false_alarm, a.align_err_ms, a.cents_before, a.cents_after,
                        a.align_median_ms, a.align_within50);
        }
        if (!dump_path.empty()) {   // pitch per frame, for debugging and plots
            FILE* df = std::fopen(dump_path.c_str(), "w");
            if (df) {
                for (size_t k = 0; k < r.f0.size(); ++k) std::fprintf(df, "%zu %.4f\n", k, r.f0[k]);
                std::fclose(df);
            }
        }
        if (!path_dump.empty()) {   // DTW warping path (take frame, lead frame), for plots
            FILE* df = std::fopen(path_dump.c_str(), "w");
            if (df) {
                for (const PathPoint& q : r.path) std::fprintf(df, "%d %d\n", q.i, q.j);
                std::fclose(df);
            }
        }
        if (!out_path.empty()) {
            Audio o;
            o.sr = take.sr;
            o.x = r.y;
            if (!write_wav(out_path, o, err)) { std::fprintf(stderr, "%s\n", err.c_str()); return 1; }
        }
    } catch (const std::exception& ex) {
        std::fprintf(stderr, "error: %s\n", ex.what());
        std::printf("FAILED %s\n", ex.what());
        return 1;
    }
    return 0;
}
