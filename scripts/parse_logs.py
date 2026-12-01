#!/usr/bin/env python3
"""Turns the Slurm logs into CSV files.

    python3 scripts/parse_logs.py athena_run.log results/

Each experiment in the job scripts prints a "RUN key=value ..." line before it runs, and the programs
print INFO / TIME / VERIFY / ACCURACY (harmony_cpu, harmony_cuda) or MPIINFO / MPITIME (harmony_mpi).
Every output line is tagged with the most recent RUN line. A "BUILD OK" line starts a new job, so
output that is not preceded by a RUN line in the same job (the smoke tests) is labeled exp=smoke.

Output files:
    runs.csv      one row per repetition of a single-take run (stage times t_* in ms)
    runs_med.csv  median / mean / std / min over the repetitions of each run
    verify.csv    VERIFY and ACCURACY lines
    mpi.csv       one row per repetition of a batch run
    mpi_med.csv   median / mean / std / min over the repetitions of each batch run
    jobs.csv      one row per job (host, compiler, CPU and GPU names)
"""
import csv
import os
import re
import statistics
import sys

KV = re.compile(r'(\w+)=("[^"]*"|\S*)')


def kv(line):
    out = {}
    for k, v in KV.findall(line):
        out[k] = v.strip('"')
    return out


def num(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return v


def write_csv(path, rows):
    if not rows:
        print("  (no rows for %s)" % os.path.basename(path))
        return
    keys = []
    for r in rows:
        for k in r:
            if k not in keys:
                keys.append(k)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        for r in rows:
            w.writerow(r)
    print("  %-14s %5d rows" % (os.path.basename(path), len(rows)))


def latest_job_only(rows, key_fields):
    """If a configuration was run by more than one job (a job resubmitted after a fix), keep only the
    rows of the most recent job, so results from different code versions are never mixed."""
    newest = {}
    for r in rows:
        key = tuple(r.get(k, "") for k in key_fields)
        newest[key] = max(newest.get(key, 0), int(r.get("job") or 0))
    return [r for r in rows if int(r.get("job") or 0) == newest[tuple(r.get(k, "") for k in key_fields)]]


def aggregate(rows, key_fields, value_fields):
    rows = latest_job_only(rows, key_fields)
    groups = {}
    for r in rows:
        key = tuple(r.get(k, "") for k in key_fields)
        groups.setdefault(key, []).append(r)
    out = []
    for key, rs in groups.items():
        o = dict(zip(key_fields, key))
        o["reps"] = len(rs)
        for v in value_fields:
            xs = [float(r[v]) for r in rs if v in r and r[v] != ""]
            if not xs:
                continue
            o[v + "_med"] = statistics.median(xs)
            o[v + "_mean"] = statistics.mean(xs)
            o[v + "_std"] = statistics.stdev(xs) if len(xs) > 1 else 0.0
            o[v + "_min"] = min(xs)
        out.append(o)
    return out


def main():
    if len(sys.argv) < 3:
        print(__doc__)
        sys.exit(1)
    log_path, out_dir = sys.argv[1], sys.argv[2]
    os.makedirs(out_dir, exist_ok=True)

    runs, verify, mpi, jobs = [], [], [], []
    job = {}
    run = None
    info = {}
    mpiinfo = {}
    pending_verify = None

    with open(log_path, errors="replace") as f:
        for raw in f:
            line = raw.strip()
            if line.startswith("ENV "):
                job = {"job": "", **kv(line[4:])}
            elif line.startswith("BUILD OK"):
                d = kv(line)
                job["job"] = d.get("job", "")
                job["targets"] = d.get("targets", "")
                jobs.append(dict(job))
                run, info, mpiinfo = None, {}, {}
            elif line.startswith("CPUINFO "):
                m = re.match(r"CPUINFO ([^:]+):\s*(.*)", line)
                if m and jobs:
                    jobs[-1]["cpu_" + m.group(1).strip().replace(" ", "_").replace("(s)", "s").lower()] = m.group(2)
            elif line.startswith("RUN "):
                run = kv(line[4:])
                info, mpiinfo = {}, {}
            elif line.startswith("INFO "):
                info = kv(line[5:])
            elif line.startswith("TIME "):
                d = kv(line[5:])
                r = {"job": job.get("job", ""), "host": job.get("host", "")}
                r.update(run or {"exp": "smoke"})
                for k in ("impl", "yin", "dtw", "tile", "cpu_tile", "threads", "gpu", "take_s", "lead_s",
                          "yin_frames", "feat_take", "feat_lead"):
                    if k in info:
                        r["info_" + k] = info[k]
                # stage times get a t_ prefix (the RUN line already uses yin= and dtw= for the variant)
                r.update({(k if k == "rep" else "t_" + k): num(v) for k, v in d.items()})
                runs.append(r)
            elif line.startswith("VERIFY "):
                r = {"job": job.get("job", ""), "host": job.get("host", "")}
                r.update(run or {"exp": "smoke"})
                r["gpu"] = info.get("gpu", "")
                r.update({("v_" + k): num(v) for k, v in kv(line[7:]).items()})
                verify.append(r)
                pending_verify = r
            elif line.startswith("ACCURACY "):
                d = {("a_" + k): num(v) for k, v in kv(line[9:]).items()}
                if pending_verify is not None and pending_verify.get("exp") == (run or {"exp": "smoke"}).get("exp") \
                        and "a_rpa50" not in pending_verify:
                    pending_verify.update(d)
                else:   # accuracy without a verify line (serial runs with --truth)
                    r = {"job": job.get("job", ""), "host": job.get("host", "")}
                    r.update(run or {"exp": "smoke"})
                    r.update(d)
                    verify.append(r)
                pending_verify = None
            elif line.startswith("MPIINFO "):
                mpiinfo = kv(line[8:])
            elif line.startswith("MPITIME "):
                d = kv(line[8:])
                r = {"job": job.get("job", ""), "host": job.get("host", "")}
                r.update(run or {"exp": "smoke"})
                for k in ("ranks", "nodes", "threads", "jobs", "audio_s", "gpu", "schedule"):
                    if k in mpiinfo:
                        r["info_" + k] = mpiinfo[k]
                r.update({k: num(v) for k, v in d.items()})
                mpi.append(r)
            elif line.startswith("FAILED"):
                print("WARNING: failed run in job %s: %s" % (job.get("job", "?"), line))

    print("parsed %s:" % log_path)
    write_csv(os.path.join(out_dir, "runs.csv"), runs)
    write_csv(os.path.join(out_dir, "verify.csv"), verify)
    write_csv(os.path.join(out_dir, "mpi.csv"), mpi)
    write_csv(os.path.join(out_dir, "jobs.csv"), jobs)

    run_keys = ["exp", "machine", "impl", "yin", "dtw", "tile", "cpu_tile", "song", "threads", "info_gpu",
                "info_take_s"]
    write_csv(os.path.join(out_dir, "runs_med.csv"),
              aggregate([r for r in runs if r.get("exp") != "smoke"], run_keys,
                        ["t_yin", "t_feat", "t_dtw", "t_psola", "t_total", "t_h2d", "t_kernel", "t_d2h"]))
    mpi_keys = ["exp", "machine", "backend", "nodes", "ranks", "ranks_per_node", "threads", "schedule", "manifest",
                "info_gpu", "info_jobs", "info_audio_s"]
    write_csv(os.path.join(out_dir, "mpi_med.csv"),
              aggregate([r for r in mpi if r.get("exp") != "smoke" and r.get("failed", 0) in (0, 0.0)], mpi_keys,
                        ["wall_s", "busy_max_s", "busy_mean_s", "imbalance", "yin_s", "feat_s", "dtw_s", "psola_s",
                         "io_s", "failed", "checksum"]))

    # quick sanity report
    bad = [v for v in verify if v.get("v_dtw_same_input_exact") == 0.0 or v.get("v_psola_same_input_exact") == 0.0]
    print("verify lines: %d, with a DTW/PSOLA mismatch: %d" % (sum(1 for v in verify if "v_frames" in v), len(bad)))
    fails = [m for m in mpi if m.get("failed", 0) not in (0, 0.0)]
    print("batch runs: %d, with failed takes (left out of mpi_med.csv): %d" % (len(mpi), len(fails)))
    sums = sorted({round(float(m["checksum"]), 2) for m in mpi
                   if m.get("manifest") == "batch/weak_96.txt" and m.get("exp") != "smoke" and m not in fails})
    if sums:
        print("checksums over the 96-take batch (CPU and GPU differ slightly; each should be one value):", sums)


if __name__ == "__main__":
    main()
