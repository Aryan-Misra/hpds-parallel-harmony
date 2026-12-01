// harmony_mpi: processes a whole set of harmony takes, distributed over MPI ranks.
//
//   mpirun -np P harmony_mpi --manifest DIR/manifest.txt --backend omp|cuda|serial [options]
//     --schedule lpt|block|cyclic   how takes are assigned to ranks (default lpt)
//     --yin fft|direct, --dtw tiled|naive, --tile N, --cpu-tile N   as in harmony
//     --reps R                       repetitions of the whole batch (default 3)
//
// Each line of the manifest is "take.wav lead.wav [truth]". The takes are independent, so the only
// communication is at the start (barrier) and the end (reductions and a gather of per-rank times).
// Every rank computes the same assignment from the file sizes, so no work list has to be sent.
// With --backend cuda each rank uses one GPU: device = local rank % number of GPUs on the node.
#include <mpi.h>
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <numeric>
#include <sstream>
#include <string>
#include <vector>
#include "pipeline.h"
#include "wav.h"

namespace {
struct Job { std::string take, lead; double cost; };

int local_rank_from_env() {
    const char* names[] = {"OMPI_COMM_WORLD_LOCAL_RANK", "MV2_COMM_WORLD_LOCAL_RANK", "SLURM_LOCALID", "MPI_LOCALRANKID", "PMI_LOCAL_RANK"};
    for (const char* n : names) if (const char* v = std::getenv(n)) return std::atoi(v);
    return -1;
}

double file_seconds(const std::string& path) {
    // 16-bit mono 44.1 kHz files: about (size - header) / 88200 seconds. Only used to balance the load.
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) return 0.0;
    return std::max(0.0, ((double)f.tellg() - 44.0) / 88200.0);
}

// The estimated cost of a take: YIN and PSOLA grow with its length, DTW with length x lead length.
double job_cost(double take_s, double lead_s) { return take_s * (1.0 + lead_s / 20.0); }

std::vector<std::vector<int>> assign(const std::vector<Job>& jobs, int P, const std::string& sched) {
    std::vector<std::vector<int>> own(P);
    const int J = (int)jobs.size();
    if (sched == "block") {
        for (int j = 0; j < J; ++j) own[(long long)j * P / J].push_back(j);
    } else if (sched == "cyclic") {
        for (int j = 0; j < J; ++j) own[j % P].push_back(j);
    } else {   // LPT: longest job first, each to the currently least loaded rank
        std::vector<int> order(J);
        std::iota(order.begin(), order.end(), 0);
        std::stable_sort(order.begin(), order.end(), [&](int a, int b) { return jobs[a].cost > jobs[b].cost; });
        std::vector<double> load(P, 0.0);
        for (int j : order) {
            int r = (int)(std::min_element(load.begin(), load.end()) - load.begin());
            own[r].push_back(j);
            load[r] += jobs[j].cost;
        }
    }
    return own;
}
}  // namespace

int main(int argc, char** argv) {
    std::string manifest, sched = "lpt";
    Config c;
    c.impl = "omp";
    int reps = 3;
    for (int i = 1; i + 1 < argc; i += 2) {
        std::string a = argv[i], b = argv[i + 1];
        if (a == "--manifest") manifest = b;
        else if (a == "--backend") c.impl = b;
        else if (a == "--schedule") sched = b;
        else if (a == "--yin") c.yin_fft = b != "direct";
        else if (a == "--dtw") c.dtw_variant = b == "naive" ? 0 : 1;
        else if (a == "--tile") c.gpu_tile = std::atoi(b.c_str());
        else if (a == "--cpu-tile") c.cpu_tile = std::atoi(b.c_str());
        else if (a == "--reps") reps = std::atoi(b.c_str());
    }

    // pick the GPU before MPI_Init so the MPI library never touches another rank's device
    std::string devname = "-", err;
    int gpu_err = 0;
    [[maybe_unused]] int lr = local_rank_from_env();
#ifdef USE_CUDA
    if (c.impl == "cuda") {
        int ng = gpu_count();
        gpu_err = ng > 0 ? gpu_init((lr < 0 ? 0 : lr) % ng, devname, err) : 1;
        if (ng == 0) err = "no GPU visible";
    }
#endif
    MPI_Init(&argc, &argv);
    int rank = 0, P = 1;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &P);
    char host[MPI_MAX_PROCESSOR_NAME];
    int hl = 0;
    MPI_Get_processor_name(host, &hl);

    int bad = (manifest.empty() || gpu_err) ? 1 : 0, anybad = 0;
    MPI_Allreduce(&bad, &anybad, 1, MPI_INT, MPI_MAX, MPI_COMM_WORLD);
    if (anybad) {
        if (gpu_err) std::fprintf(stderr, "rank %d on %s: GPU init failed: %s\n", rank, host, err.c_str());
        if (rank == 0 && manifest.empty()) std::fprintf(stderr, "usage: harmony_mpi --manifest FILE --backend omp|cuda|serial\n");
        MPI_Finalize();
        return 1;
    }

    // every rank reads the manifest (shared file system) and builds the same job list
    std::vector<Job> jobs;
    {
        std::ifstream f(manifest);
        std::string line;
        while (std::getline(f, line)) {
            std::istringstream ss(line);
            Job j;
            if (ss >> j.take >> j.lead) { j.cost = job_cost(file_seconds(j.take), file_seconds(j.lead)); jobs.push_back(j); }
        }
    }
    std::vector<std::vector<int>> own = assign(jobs, P, sched);
    Params p;
    DspTables tab = make_tables(p);

    // count distinct nodes
    std::vector<char> hosts((size_t)P * MPI_MAX_PROCESSOR_NAME, 0);
    MPI_Gather(host, MPI_MAX_PROCESSOR_NAME, MPI_CHAR, hosts.data(), MPI_MAX_PROCESSOR_NAME, MPI_CHAR, 0, MPI_COMM_WORLD);
    int nodes = 1;
    if (rank == 0) {
        std::vector<std::string> names;
        for (int r = 0; r < P; ++r) names.push_back(std::string(&hosts[(size_t)r * MPI_MAX_PROCESSOR_NAME]));
        std::sort(names.begin(), names.end());
        nodes = (int)(std::unique(names.begin(), names.end()) - names.begin());
        double total_s = 0;
        for (const Job& j : jobs) total_s += file_seconds(j.take);
        std::printf("MPIINFO ranks=%d nodes=%d backend=%s threads=%d schedule=%s jobs=%zu audio_s=%.1f yin=%s dtw=%s gpu=\"%s\"\n",
                    P, nodes, c.impl.c_str(), c.impl == "omp" ? omp_threads() : 1, sched.c_str(), jobs.size(), total_s,
                    c.yin_fft ? "fft" : "direct", c.impl == "cuda" ? (c.dtw_variant ? "tiled" : "naive") : "-", devname.c_str());
        std::fflush(stdout);
    }

    // one untimed warm-up job per rank (GPU module load, cuFFT plans, page faults)
    if (!own[rank].empty()) {
        const Job& j = jobs[own[rank][0]];
        Audio t, l;
        if (read_wav(j.take, t, err) && read_wav(j.lead, l, err)) { StageMs w; run_pipeline(t, l, p, tab, c, w); }
    }

    for (int rep = 1; rep <= reps; ++rep) {
        MPI_Barrier(MPI_COMM_WORLD);
        double t0 = MPI_Wtime();
        StageMs ms;
        double io = 0, checksum = 0;
        int failed = 0;
        for (int idx : own[rank]) {
            Audio t, l;
            double ti = MPI_Wtime();
            if (!read_wav(jobs[idx].take, t, err) || !read_wav(jobs[idx].lead, l, err)) {
                if (failed == 0) std::fprintf(stderr, "rank %d: cannot read %s: %s\n", rank, jobs[idx].take.c_str(), err.c_str());
                ++failed;
                continue;
            }
            io += MPI_Wtime() - ti;
            try {
                PipelineResult r = run_pipeline(t, l, p, tab, c, ms);
                checksum += r.dtw_cost;
            } catch (const std::exception& ex) {
                std::fprintf(stderr, "rank %d: %s\n", rank, ex.what());
                ++failed;
            }
        }
        double busy = MPI_Wtime() - t0;
        MPI_Barrier(MPI_COMM_WORLD);
        double wall = MPI_Wtime() - t0;

        double mine[7] = {busy, ms.yin / 1000.0, ms.feat / 1000.0, ms.dtw / 1000.0, ms.psola / 1000.0, io, (double)failed};
        std::vector<double> all((size_t)7 * P);
        MPI_Gather(mine, 7, MPI_DOUBLE, all.data(), 7, MPI_DOUBLE, 0, MPI_COMM_WORLD);
        double wall_max = 0, sum_check = 0;
        MPI_Reduce(&wall, &wall_max, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
        MPI_Reduce(&checksum, &sum_check, 1, MPI_DOUBLE, MPI_SUM, 0, MPI_COMM_WORLD);
        if (rank == 0) {
            double bmax = 0, bsum = 0, st[5] = {0, 0, 0, 0, 0};
            int fails = 0;
            for (int r = 0; r < P; ++r) {
                const double* q = &all[(size_t)7 * r];
                bmax = std::max(bmax, q[0]);
                bsum += q[0];
                for (int s = 0; s < 5; ++s) st[s] += q[1 + s];
                fails += (int)q[6];
            }
            std::printf("MPITIME rep=%d wall_s=%.4f busy_max_s=%.4f busy_mean_s=%.4f imbalance=%.4f yin_s=%.3f feat_s=%.3f "
                        "dtw_s=%.3f psola_s=%.3f io_s=%.3f failed=%d checksum=%.4f\n",
                        rep, wall_max, bmax, bsum / P, bmax / (bsum / P), st[0], st[1], st[2], st[3], st[4], fails, sum_check);
            std::fflush(stdout);
        }
    }
    MPI_Finalize();
    return 0;
}
