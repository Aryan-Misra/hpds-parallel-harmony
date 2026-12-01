// gen_data: generates synthetic "songs" for testing and benchmarking the pipeline.
//
// Each song has a lead vocal and several harmony takes. The voices are synthesized from harmonics
// shaped by vowel formants, with vibrato, slightly out-of-tune notes and short glides, so they
// behave like sung vocals but every quantity is known exactly:
//   - the true pitch of every take at every YIN frame,
//   - the note each take was supposed to sing (the PSOLA target),
//   - the true time map from each take to the lead (the takes sing the same words with small
//     timing differences, which is what DTW has to recover).
// These are written to take_XX.truth next to the audio, and all takes are listed in manifest.txt.
//
//   gen_data --out DIR [--songs S] [--takes K] [--lengths 15,60,240] [--seed N]
// Song i has length lengths[i % len(lengths)] seconds. Files are 16-bit, 44.1 kHz, mono.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <random>
#include <sstream>
#include <string>
#include <vector>
#include "common.h"
#include "wav.h"
#ifdef _WIN32
#include <direct.h>
#define MKDIR(d) _mkdir(d)
#else
#include <sys/stat.h>
#define MKDIR(d) mkdir(d, 0755)
#endif

namespace {
struct Note {
    double t0, t1;      // start / end (s)
    int midi;           // intended note
    double detune;      // cents off the intended note
    int vowel;
    bool contig;        // starts right where the previous note ends (gets a short glide)
    double gain;
};

struct Formant { double f, bw, g; };
const Formant VOWELS[4][3] = {
    {{800, 80, 1.0}, {1200, 90, 0.6}, {2500, 120, 0.3}},   // "ah"
    {{300, 60, 1.0}, {2300, 100, 0.6}, {3000, 120, 0.3}},  // "ee"
    {{350, 60, 1.0}, {800, 80, 0.6}, {2400, 120, 0.3}},    // "oo"
    {{550, 70, 1.0}, {1800, 100, 0.6}, {2500, 120, 0.3}},  // "eh"
};
const int SCALE[] = {61, 63, 64, 66, 68, 69, 71, 73};   // C# natural minor, C#4..C#5
const int INTERVALS[] = {-3, -4, -5, -7, -8, -9, -12, 3, 4};

double note_hz(double midi) { return 440.0 * std::pow(2.0, (midi - 69.0) / 12.0); }

// Pitch (Hz) of note k at time t: detuned note + vibrato (fading in over 150 ms) + glide from the
// previous note over the first 30 ms when the notes are connected.
double pitch_at(const std::vector<Note>& v, size_t k, double t) {
    const Note& nt = v[k];
    double base = nt.midi + nt.detune / 100.0;
    double dt = t - nt.t0;
    double vib = 0.12 * std::sin(2.0 * PI_D * 5.5 * dt) * std::min(1.0, dt / 0.15);
    double m = base + vib;
    if (nt.contig && k > 0 && dt < 0.03) {
        double prev = v[k - 1].midi + v[k - 1].detune / 100.0;
        m = prev + (base - prev) * (dt / 0.03) + vib;
    }
    return note_hz(m);
}

// Amplitude of harmonic h at frequency f: a glottal-like source falling as 1/h, boosted near the
// vowel's formants (like a real voice, the fundamental stays strong, so the pitch is unambiguous).
double formant_amp(double f, int h, int vowel) {
    double a = 0.35;
    for (const Formant& fm : VOWELS[vowel]) a += fm.g * std::exp(-0.5 * std::pow((f - fm.f) / (2.0 * fm.bw), 2.0));
    return a / h;
}

std::vector<float> synthesize(const std::vector<Note>& v, double seconds, int sr, unsigned seed) {
    const size_t N = (size_t)(seconds * sr);
    std::vector<float> x(N, 0.0f);
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> noise(-0.0025f, 0.0025f);
    double phase = 0.0;
    size_t k = 0;
    std::vector<double> amp(64, 0.0);
    int H = 0;
    for (size_t n = 0; n < N; ++n) {
        double t = (double)n / sr;
        while (k + 1 < v.size() && t >= v[k].t1) ++k;
        float s = 0.0f;
        if (!v.empty() && t >= v[k].t0 && t < v[k].t1) {
            const Note& nt = v[k];
            double f = pitch_at(v, k, t);
            if ((n & 31) == 0 || H == 0) {   // refresh the harmonic amplitudes every 32 samples
                H = std::min(60, (int)(5000.0 / f));
                double norm = 0.0;
                for (int h = 1; h <= H; ++h) { amp[h] = formant_amp(h * f, h, nt.vowel); norm += amp[h] * amp[h]; }
                norm = 1.0 / std::sqrt(norm);
                for (int h = 1; h <= H; ++h) amp[h] *= norm;
            }
            double env = std::min(1.0, (t - nt.t0) / 0.03) * std::min(1.0, (nt.t1 - t) / 0.05) * nt.gain;
            phase += 2.0 * PI_D * f / sr;
            if (phase > 2.0 * PI_D) phase -= 2.0 * PI_D;
            // sin(h*phase) for all harmonics with the Chebyshev recurrence (one sin/cos per sample)
            double s1 = std::sin(phase), c2 = 2.0 * std::cos(phase), sp = 0.0, sc = s1, acc = 0.0;
            for (int h = 1; h <= H; ++h) {
                acc += amp[h] * sc;
                double nx = c2 * sc - sp;
                sp = sc;
                sc = nx;
            }
            s = (float)(0.35 * env * acc);
        } else {
            H = 0;
        }
        x[n] = s + noise(rng);
    }
    return x;
}

// Lead melody: phrases of 4-8 notes on a random walk through the scale, separated by rests
std::vector<Note> make_lead(double seconds, std::mt19937& rng) {
    std::uniform_real_distribution<double> U(0.0, 1.0);
    std::vector<Note> v;
    double t = 0.4;
    int deg = 3;
    while (t < seconds - 1.0) {
        int count = 4 + (int)(U(rng) * 5);
        for (int q = 0; q < count; ++q) {
            double dur = 0.25 + 0.45 * U(rng);
            if (t + dur > seconds - 0.4) break;
            int step = (int)(U(rng) * 5) - 2;
            deg = std::max(0, std::min(7, deg + step));
            v.push_back({t, t + dur, SCALE[deg], -10.0 + 20.0 * U(rng), (int)(U(rng) * 4), q > 0, 0.75 + 0.25 * U(rng)});
            t += dur;
        }
        t += 0.4 + 0.6 * U(rng);
    }
    return v;
}

// Harmony take: same words and rhythm, a fixed interval away, more out of tune, and every note
// boundary moved by up to +-40 ms. Returns the take notes and the (take time, lead time) map points.
std::vector<Note> make_take(const std::vector<Note>& lead, int interval, double seconds, std::mt19937& rng,
                            std::vector<std::pair<double, double>>& map) {
    std::uniform_real_distribution<double> U(0.0, 1.0);
    std::vector<Note> v = lead;
    map.clear();
    map.push_back({0.0, 0.0});
    for (size_t k = 0; k < v.size(); ++k) {
        v[k].midi += interval;
        v[k].detune = -30.0 + 60.0 * U(rng);
    }
    // move the start of each note; a connected note's start is also the previous note's end
    for (size_t k = 0; k < v.size(); ++k) {
        double d = -0.04 + 0.08 * U(rng);
        double lo = (k > 0 ? v[k - 1].t0 : 0.0) + 0.15, hi = v[k].t1 - 0.15;
        double nt0 = std::min(std::max(lead[k].t0 + d, lo), hi);
        if (v[k].contig && k > 0) v[k - 1].t1 = nt0;
        v[k].t0 = nt0;
        if (k + 1 == v.size() || !v[k + 1].contig) {   // last note of a phrase: move its end too
            double e = -0.04 + 0.08 * U(rng);
            v[k].t1 = std::max(v[k].t0 + 0.15, std::min(lead[k].t1 + e, seconds - 0.05));
        }
    }
    for (size_t k = 0; k < v.size(); ++k) {
        map.push_back({v[k].t0, lead[k].t0});
        map.push_back({v[k].t1, lead[k].t1});
    }
    map.push_back({seconds, seconds});
    std::sort(map.begin(), map.end());
    return v;
}

double map_time(const std::vector<std::pair<double, double>>& m, double t) {
    for (size_t i = 0; i + 1 < m.size(); ++i) {
        if (t <= m[i + 1].first) {
            double span = m[i + 1].first - m[i].first;
            double a = span > 1e-9 ? (t - m[i].first) / span : 0.0;
            return m[i].second + a * (m[i + 1].second - m[i].second);
        }
    }
    return m.back().second;
}

void write_truth(const std::string& path, const std::vector<Note>& v, const std::vector<std::pair<double, double>>& map,
                 size_t nsamples, const Params& p) {
    std::ofstream f(path);
    f << "# truth: f0 <yin_frame> <true_f0_Hz> <intended_note_Hz> (0 = silence, -1 = not scored)\n";
    f << "#        map <feature_frame> <matching_lead_time_s>\n";
    const int F = yin_frames((int)nsamples, p);
    size_t k = 0;
    for (int fr = 0; fr < F; ++fr) {
        double t = (fr * (double)p.yin_hop + p.yin_w / 2.0) / p.sr;
        while (k + 1 < v.size() && t >= v[k].t1) ++k;
        double tf0 = 0.0, tgt = 0.0;
        bool near = false;
        for (size_t q = (k > 0 ? k - 1 : 0); q < v.size() && q <= k + 1; ++q)
            if (std::fabs(t - v[q].t0) < 0.04 || std::fabs(t - v[q].t1) < 0.06) near = true;
        if (!v.empty() && t >= v[k].t0 && t < v[k].t1) {
            if (near) tf0 = tgt = -1.0;
            else { tf0 = pitch_at(v, k, t); tgt = note_hz(v[k].midi); }
        } else if (near) tf0 = tgt = -1.0;
        char line[96];
        std::snprintf(line, sizeof line, "f0 %d %.4f %.4f\n", fr, tf0, tgt);
        f << line;
    }
    const int FF = feat_frames((int)nsamples, p);
    const double seconds = (double)nsamples / p.sr;
    for (int fr = 0; fr < FF; ++fr) {
        double t = (fr * (double)p.feat_hop + p.feat_n / 2.0) / p.sr;
        if (t > seconds) break;
        char line[64];
        std::snprintf(line, sizeof line, "map %d %.5f\n", fr, map_time(map, t));
        f << line;
    }
}
}  // namespace

int main(int argc, char** argv) {
    std::string out;
    int songs = 1, takes = 4;
    unsigned seed = 1;
    std::vector<double> lengths = {30.0};
    for (int i = 1; i + 1 < argc; i += 2) {
        std::string a = argv[i], b = argv[i + 1];
        if (a == "--out") out = b;
        else if (a == "--songs") songs = std::atoi(b.c_str());
        else if (a == "--takes") takes = std::atoi(b.c_str());
        else if (a == "--seed") seed = (unsigned)std::atoi(b.c_str());
        else if (a == "--lengths") {
            lengths.clear();
            std::stringstream ss(b);
            std::string tok;
            while (std::getline(ss, tok, ',')) lengths.push_back(std::atof(tok.c_str()));
        } else { std::fprintf(stderr, "unknown option %s\n", a.c_str()); return 2; }
    }
    if (out.empty() || lengths.empty()) {
        std::fprintf(stderr, "usage: gen_data --out DIR [--songs S] [--takes K] [--lengths 15,60,240] [--seed N]\n");
        return 2;
    }
    Params p;
    MKDIR(out.c_str());

    // plan every song first (serial, so the result does not depend on the thread count)
    struct Job { std::string path, truth; std::vector<Note> notes; std::vector<std::pair<double, double>> map; double sec; unsigned seed; bool lead; };
    std::vector<Job> jobs;
    std::vector<std::string> manifest;
    for (int s = 0; s < songs; ++s) {
        double sec = lengths[s % lengths.size()];
        std::mt19937 rng(seed * 1000003u + (unsigned)s);
        char dir[512];
        std::snprintf(dir, sizeof dir, "%s/song_%02d", out.c_str(), s + 1);
        MKDIR(dir);
        std::vector<Note> lead = make_lead(sec, rng);
        jobs.push_back({std::string(dir) + "/lead.wav", "", lead, {}, sec, seed * 7919u + (unsigned)s * 101u, true});
        for (int k = 0; k < takes; ++k) {
            int interval = INTERVALS[(s * 3 + k) % (sizeof INTERVALS / sizeof INTERVALS[0])];
            std::vector<std::pair<double, double>> map;
            std::vector<Note> tk = make_take(lead, interval, sec, rng, map);
            char name[640];
            std::snprintf(name, sizeof name, "%s/take_%02d", dir, k + 1);
            jobs.push_back({std::string(name) + ".wav", std::string(name) + ".truth", tk, map, sec,
                            seed * 7919u + (unsigned)s * 101u + (unsigned)k + 1u, false});
            manifest.push_back(std::string(name) + ".wav " + dir + "/lead.wav " + name + ".truth");
        }
    }
    int failed = 0;
#pragma omp parallel for schedule(dynamic, 1) reduction(+ : failed)
    for (int j = 0; j < (int)jobs.size(); ++j) {
        Audio a;
        a.sr = p.sr;
        a.x = synthesize(jobs[j].notes, jobs[j].sec, p.sr, jobs[j].seed);
        std::string err;
        if (!write_wav16(jobs[j].path, a, err)) { std::fprintf(stderr, "%s\n", err.c_str()); ++failed; }
        if (!jobs[j].lead) write_truth(jobs[j].truth, jobs[j].notes, jobs[j].map, a.x.size(), p);
    }
    std::ofstream m(out + "/manifest.txt");
    for (const std::string& line : manifest) m << line << "\n";
    std::printf("generated %d songs x %d takes in %s (%zu files)\n", songs, takes, out.c_str(), jobs.size());
    return failed ? 1 : 0;
}
