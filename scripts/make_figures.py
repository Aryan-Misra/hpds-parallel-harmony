#!/usr/bin/env python3
"""Figures for the report, from the CSV files written by parse_logs.py.

    python3 scripts/make_figures.py results/athena report/figs athena [results/local]

The optional last folder adds the single-GPU runs of another machine (my desktop's RTX 3060) to the
GPU figures.

Needs matplotlib. A figure is skipped (with a message) when its runs are missing from the logs.
"""
import csv
import os
import re
import sys
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# fixed color per entity (categorical slots in order), plus a marker so lines also read in grayscale
C = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300"]
M = ["o", "s", "^", "D", "v", "P"]
STAGES = [("t_yin", "YIN"), ("t_feat", "Features"), ("t_dtw", "DTW"), ("t_psola", "PSOLA")]
COL_W, FULL_W = 3.5, 7.16      # IEEE column and page widths (inches)

plt.rcParams.update({
    "font.family": "serif", "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
    "font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8, "legend.fontsize": 7,
    "xtick.labelsize": 7, "ytick.labelsize": 7, "lines.linewidth": 1.4, "lines.markersize": 4,
    "axes.grid": True, "grid.color": "#dddddd", "grid.linewidth": 0.5, "axes.axisbelow": True,
    "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
    "savefig.bbox": "tight", "savefig.pad_inches": 0.02, "pdf.fonttype": 42,
})


def load(path):
    if not os.path.exists(path):
        return []
    with open(path) as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        for k, v in list(r.items()):
            try:
                r[k] = float(v)
            except (TypeError, ValueError):
                pass
    return rows


def gpu_short(name):
    m = re.search(r"(V100|A100|H100|RTX ?\d{4}|[A-Z]\d{2,3})", str(name))
    return m.group(1) if m else str(name)


def gpu_order(g):
    return {"V100": 0, "A100": 1, "H100": 2}.get(g, 3), g


def pick(rows, **want):
    def same(a, b):
        try:
            return abs(float(a) - float(b)) < 1e-9      # "04" == 4.0 == 4
        except (TypeError, ValueError):
            return str(a) == str(b)
    return [r for r in rows if all(same(r.get(k, ""), v) for k, v in want.items())]


def one(rows, field, **want):
    rs = pick(rows, **want)
    return rs[0][field] if rs else None


def song_minutes(runs):
    """song number -> take length in minutes (from the INFO line)"""
    d = {}
    for r in runs:
        if r.get("song", "") != "" and isinstance(r.get("info_take_s"), float):
            d[int(r["song"])] = r["info_take_s"] / 60.0
    return d


def save(fig, out_dir, name):
    fig.savefig(os.path.join(out_dir, name + ".pdf"))
    fig.savefig(os.path.join(out_dir, name + ".png"), dpi=200)
    plt.close(fig)
    print("  wrote", name)


def fmt_len(m):
    return ("%d s" % round(m * 60)) if m < 1 else ("%g min" % round(m, 1))


# ---------------------------------------------------------------------------------------------------------
def fig_serial(runs, out, machine):
    rs = pick(runs, exp="serial", machine=machine, yin="fft")
    if not rs:
        return print("  skip serial breakdown (no runs)")
    mins = song_minutes(rs)
    songs = sorted(mins)
    fig, ax = plt.subplots(figsize=(COL_W, 2.0))
    x = list(range(len(songs)))
    bottom = [0.0] * len(songs)
    for i, (f, lab) in enumerate(STAGES):
        h = [one(rs, f + "_med", song=s) / 1000.0 for s in songs]
        ax.bar(x, h, 0.6, bottom=bottom, color=C[i], label=lab, edgecolor="white", linewidth=1)
        bottom = [b + y for b, y in zip(bottom, h)]
    for xi, b in zip(x, bottom):
        ax.text(xi, b, "%.2f s" % b, ha="center", va="bottom", fontsize=7)
    ax.set_xticks(x, [fmt_len(mins[s]) for s in songs])
    ax.set_xlabel("Take length")
    ax.set_ylabel("Serial time (s)")
    ax.set_ylim(0, max(bottom) * 1.15)
    ax.legend(ncol=4, loc="upper left")
    save(fig, out, "serial_breakdown")


def fig_omp(runs, out, machine):
    rs = pick(runs, exp="omp", machine=machine, yin="fft")
    ser = pick(runs, exp="serial", machine=machine, yin="fft")
    if not rs or not ser:
        return print("  skip OpenMP scaling (no runs)")
    mins = song_minutes(ser)
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(FULL_W, 2.2))
    maxth = 1
    for i, s in enumerate(sorted(mins)):
        t1 = one(ser, "t_total_med", song=s)
        pts = sorted((r["threads"], r["t_total_med"]) for r in pick(rs, song=s))
        th = [p[0] for p in pts]
        sp = [t1 / p[1] for p in pts]
        maxth = max(maxth, max(th))
        a1.plot(th, sp, marker=M[i], color=C[i], label=fmt_len(mins[s]))
        a2.plot(th, [y / t for y, t in zip(sp, th)], marker=M[i], color=C[i], label=fmt_len(mins[s]))
    a1.plot([1, maxth], [1, maxth], "--", color="#888888", linewidth=0.8, label="ideal")
    a1.set_xlabel("OpenMP threads")
    a1.set_ylabel("Speedup over serial")
    a1.set_title("(a) Strong scaling, whole pipeline")
    a1.legend(title="take length")
    a2.axhline(1.0, ls="--", color="#888888", linewidth=0.8)
    a2.set_xlabel("OpenMP threads")
    a2.set_ylabel("Parallel efficiency")
    a2.set_ylim(0, 1.3)
    a2.set_title("(b) Efficiency = speedup / threads")
    for a in (a1, a2):
        a.set_xticks(sorted({r["threads"] for r in rs}))
    save(fig, out, "omp_scaling")


def fig_omp_stages(runs, out, machine, song="04"):
    rs = pick(runs, exp="omp", machine=machine, yin="fft", song=song)
    ser = one(pick(runs, exp="serial", machine=machine, yin="fft", song=song), "t_total_med")
    if not rs or ser is None:
        return print("  skip stage scaling (no runs)")
    s1 = pick(runs, exp="serial", machine=machine, yin="fft", song=song)[0]
    fig, ax = plt.subplots(figsize=(COL_W, 2.2))
    rs = sorted(rs, key=lambda r: r["threads"])
    th = [r["threads"] for r in rs]
    for i, (f, lab) in enumerate(STAGES + [("t_total", "Total")]):
        col = C[i] if f != "t_total" else "#333333"
        ax.plot(th, [s1[f + "_med"] / r[f + "_med"] for r in rs], marker=M[i], color=col, label=lab)
    ax.plot([1, max(th)], [1, max(th)], "--", color="#888888", linewidth=0.8, label="ideal")
    ax.set_xticks(th)
    ax.set_xlabel("OpenMP threads")
    ax.set_ylabel("Stage speedup over serial")
    ax.legend(ncol=2)
    save(fig, out, "omp_stages")


def fig_omp_tile(runs, out, machine):
    rs = sorted(pick(runs, exp="omptile", machine=machine), key=lambda r: r["cpu_tile"])
    if not rs:
        return print("  skip DTW tile sweep (no runs)")
    fig, ax = plt.subplots(figsize=(COL_W, 1.8))
    tiles = [int(r["cpu_tile"]) for r in rs]
    ax.plot(range(len(tiles)), [r["t_dtw_med"] for r in rs], marker="o", color=C[0])
    ax.errorbar(range(len(tiles)), [r["t_dtw_med"] for r in rs], yerr=[r["t_dtw_std"] for r in rs],
                fmt="none", ecolor=C[0], capsize=2, linewidth=0.8)
    ax.set_xticks(range(len(tiles)), tiles)
    ax.set_xlabel("DTW tile size B (cells per side)")
    ax.set_ylabel("DTW time (ms)")
    save(fig, out, "omp_tile")


def gpu_variants(rs):
    order = [("fft", "tiled", 16), ("fft", "tiled", 32), ("fft", "tiled", 64), ("fft", "naive", 32),
             ("direct", "tiled", 32), ("direct", "naive", 32)]
    return [v for v in order if pick(rs, yin=v[0], dtw=v[1], tile=v[2])]


def fig_gpu_variants(runs, out, song="04"):
    rs = pick(runs, exp="gpu", song=song)
    gpus = sorted({gpu_short(r["info_gpu"]) for r in rs}, key=gpu_order)
    if not rs:
        return print("  skip GPU variants (no runs)")
    fig, axes = plt.subplots(1, len(gpus), figsize=(FULL_W, 2.2), sharey=True, squeeze=False)
    ymax = 0
    for gi, g in enumerate(gpus):
        ax = axes[0][gi]
        gr = [r for r in rs if gpu_short(r["info_gpu"]) == g]
        vs = gpu_variants(gr)
        bottom = [0.0] * len(vs)
        for i, (f, lab) in enumerate(STAGES):
            h = [one(gr, f + "_med", yin=v[0], dtw=v[1], tile=v[2]) for v in vs]
            ax.bar(range(len(vs)), h, 0.65, bottom=bottom, color=C[i], label=lab, edgecolor="white", linewidth=0.8)
            bottom = [b + y for b, y in zip(bottom, h)]
        ymax = max(ymax, max(bottom))
        ax.set_xticks(range(len(vs)), ["%s\n%s" % ("FFT" if v[0] == "fft" else "dir.",
                                       "T=%d" % v[2] if v[1] == "tiled" else "naive") for v in vs], fontsize=6)
        ax.set_title(g + (" (desktop)" if "RTX" in g else ""))
        if gi == 0:
            ax.set_ylabel("Time per take (ms)")
    axes[0][0].legend(ncol=2, loc="upper left")
    for ax in axes[0]:
        ax.set_ylim(0, ymax * 1.1)
    save(fig, out, "gpu_variants")


def fig_sizes(runs, out, machine, threads_cpu):
    ser = pick(runs, exp="serial", machine=machine, yin="fft")
    if not ser:
        return print("  skip size scaling (no runs)")
    mins = song_minutes(ser)
    songs = sorted(mins)
    xs = [mins[s] * 60 for s in songs]
    fig, ax = plt.subplots(figsize=(COL_W, 2.3))
    series = [("Serial (1 core)", ser, {})]
    omp = pick(runs, exp="omp", machine=machine, yin="fft", threads=threads_cpu)
    if omp:
        series.append(("OpenMP (%d threads)" % threads_cpu, omp, {}))
    gpu = pick(runs, exp="gpu", yin="fft", dtw="tiled", tile=32)
    for g in sorted({gpu_short(r["info_gpu"]) for r in gpu}, key=gpu_order):
        series.append(("CUDA, " + g + (" (desktop)" if "RTX" in g else ""), [r for r in gpu if gpu_short(r["info_gpu"]) == g], {}))
    for i, (lab, rs, _) in enumerate(series):
        ys = [one(rs, "t_total_med", song=s) for s in songs]
        pts = [(x, y) for x, y in zip(xs, ys) if y is not None]
        ax.plot([p[0] for p in pts], [p[1] for p in pts], marker=M[i % 6], color=C[i % 6], label=lab)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xticks(xs, [fmt_len(m) for m in (mins[s] for s in songs)])
    ax.minorticks_off()
    ax.set_xlabel("Take length")
    ax.set_ylabel("Time per take (ms)")
    ax.set_ylim(top=ax.get_ylim()[1] * 6)   # room for the legend above the lines
    ax.legend(loc="upper left", fontsize=6.5)
    save(fig, out, "size_scaling")


def fig_mpi_strong(mpi, out, machine):
    rs = pick(mpi, exp="strong", machine=machine, manifest="batch/weak_96.txt")
    base = pick(mpi, exp="hybrid", machine=machine, manifest="batch/weak_96.txt", ranks=4, threads=7)
    if not rs:
        return print("  skip MPI strong scaling (no runs)")
    allr = rs + [dict(b, schedule="lpt") for b in base]
    t1 = one(allr, "wall_s_med", nodes=1, schedule="lpt")
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(FULL_W, 2.2))
    nmax = 1
    for i, sch in enumerate(["lpt", "block", "cyclic"]):
        pts = sorted((r["nodes"], r["wall_s_med"], r["imbalance_med"]) for r in pick(allr, schedule=sch))
        if not pts or t1 is None:
            continue
        nmax = max(nmax, pts[-1][0])
        a1.plot([p[0] for p in pts], [t1 / p[1] for p in pts], marker=M[i], color=C[i], label=sch.upper()
                if sch == "lpt" else sch)
        a2.plot([p[0] for p in pts], [p[2] for p in pts], marker=M[i], color=C[i], label=sch.upper()
                if sch == "lpt" else sch)
    a1.plot([1, nmax], [1, nmax], "--", color="#888888", linewidth=0.8, label="ideal")
    a1.set_xlabel("Nodes (4 ranks x 7 threads each)")
    a1.set_ylabel("Speedup over 1 node (LPT)")
    a1.set_title("(a) Strong scaling, 96 takes (4.0 h of audio)")
    a1.legend()
    a2.axhline(1.0, ls="--", color="#888888", linewidth=0.8)
    a2.set_xlabel("Nodes (4 ranks x 7 threads each)")
    a2.set_ylabel("Load imbalance (max / mean busy time)")
    a2.set_title("(b) Load imbalance by schedule")
    a2.legend()
    for a in (a1, a2):
        a.set_xticks(sorted({p["nodes"] for p in allr}))
    save(fig, out, "mpi_strong")


def fig_mpi_weak(mpi, out, machine):
    pts = []
    for n, man, exp in [(1, "batch/weak_24.txt", "weak"), (2, "batch/weak_48.txt", "weak"),
                        (4, "batch/weak_96.txt", "strong")]:
        v = one(mpi, "wall_s_med", exp=exp, machine=machine, manifest=man, nodes=n, schedule="lpt")
        s = one(mpi, "wall_s_std", exp=exp, machine=machine, manifest=man, nodes=n, schedule="lpt")
        if v is not None:
            pts.append((n, v, s, int(man.split("_")[1].split(".")[0])))
    if len(pts) < 2:
        return print("  skip MPI weak scaling (no runs)")
    fig, ax = plt.subplots(figsize=(COL_W, 2.0))
    ax.errorbar([p[0] for p in pts], [p[1] for p in pts], yerr=[p[2] for p in pts], marker="o", color=C[0],
                capsize=2, label="measured")
    ax.axhline(pts[0][1], ls="--", color="#888888", linewidth=0.8, label="ideal (constant)")
    for p in pts:
        ax.annotate("%d takes\n%.0f%%" % (p[3], 100 * pts[0][1] / p[1]), (p[0], p[1]), textcoords="offset points",
                    xytext=(8, 2), ha="left", va="bottom", fontsize=6.5)
    ax.set_xticks([p[0] for p in pts])
    ax.set_xlim(0.6, 4.9)
    ax.set_xlabel("Nodes (24 takes per node)")
    ax.set_ylabel("Batch wall time (s)")
    ax.set_ylim(0, max(p[1] for p in pts) * 1.45)
    ax.legend(loc="lower right")
    save(fig, out, "mpi_weak")


def fig_hybrid(mpi, out, machine):
    rs = sorted(pick(mpi, exp="hybrid", machine=machine), key=lambda r: r["ranks"])
    if not rs:
        return print("  skip hybrid split (no runs)")
    fig, ax = plt.subplots(figsize=(COL_W, 1.9))
    x = range(len(rs))
    ax.bar(x, [r["wall_s_med"] for r in rs], 0.6, color=C[0], yerr=[r["wall_s_std"] for r in rs],
           error_kw={"linewidth": 0.8, "capsize": 2})
    for xi, r in zip(x, rs):
        ax.text(xi + 0.32, r["wall_s_med"] * 1.02, "%.1f" % r["wall_s_med"], ha="center", va="bottom", fontsize=6.5)
    ax.set_xticks(list(x), ["%dx%d" % (r["ranks"], r["threads"]) for r in rs])
    ax.set_xlabel("MPI ranks x OpenMP threads (one 28-core node)")
    ax.set_ylabel("Batch wall time (s)")
    ax.set_ylim(0, max(r["wall_s_med"] for r in rs) * 1.18)
    save(fig, out, "hybrid_split")


def fig_mpi_gpu(mpi, out):
    rs = pick(mpi, exp="mpigpu")
    if not rs:
        return print("  skip MPI+CUDA (no runs)")
    fig, ax = plt.subplots(figsize=(COL_W, 2.0))
    gmax = 1
    for i, g in enumerate(sorted({gpu_short(r["info_gpu"]) for r in rs})):
        pts = sorted((r["ranks"], r["wall_s_med"], r["nodes"]) for r in rs if gpu_short(r["info_gpu"]) == g)
        t1 = [p[1] for p in pts if p[0] == 1]
        if not t1:
            continue
        gmax = max(gmax, pts[-1][0])
        ax.plot([p[0] for p in pts], [t1[0] / p[1] for p in pts], marker=M[i], color=C[i], label=g)
    ax.plot([1, gmax], [1, gmax], "--", color="#888888", linewidth=0.8, label="ideal")
    ax.set_xticks(sorted({r["ranks"] for r in rs}))
    ax.set_xlabel("GPUs (one MPI rank per GPU)")
    ax.set_ylabel("Speedup over 1 GPU")
    ax.legend()
    save(fig, out, "mpi_gpu")


def main():
    if len(sys.argv) < 3:
        print(__doc__)
        sys.exit(1)
    res, out = sys.argv[1], sys.argv[2]
    machine = sys.argv[3] if len(sys.argv) > 3 else "athena"
    os.makedirs(out, exist_ok=True)
    runs = load(os.path.join(res, "runs_med.csv"))
    mpi = load(os.path.join(res, "mpi_med.csv"))
    if len(sys.argv) > 4:
        runs += [r for r in load(os.path.join(sys.argv[4], "runs_med.csv")) if r.get("exp") == "gpu"]
    threads = max([r["threads"] for r in pick(runs, exp="omp", machine=machine)] or [1])
    fig_serial(runs, out, machine)
    fig_omp(runs, out, machine)
    fig_omp_stages(runs, out, machine)
    fig_omp_tile(runs, out, machine)
    fig_gpu_variants(runs, out)
    fig_sizes(runs, out, machine, int(threads))
    fig_mpi_strong(mpi, out, machine)
    fig_mpi_weak(mpi, out, machine)
    fig_hybrid(mpi, out, machine)
    fig_mpi_gpu(mpi, out)


if __name__ == "__main__":
    main()
