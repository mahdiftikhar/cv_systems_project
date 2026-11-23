"""Tabulate experiment 12: AR, ViSpec and HiViS on LLaVA-1.6, per replicate and benchmark.

Usage: python -I experiment/12_llava_hivis/analyze.py [--out DIR] [--jobs 413310 413222 413223]

Reads the run folders under experiment/12_llava_hivis/runs (git-ignored). A replicate is one Slurm
job and one attempt (slurm_restart_count) in which all three methods finished with exit code 0, so a
requeued job can give more than one replicate. Writes results.json and results.md to --out. Each
speedup divides the same-replicate AR mean latency by the method's mean latency. "Same as AR" counts
questions whose saved output token ids equal AR's, and the input-id fingerprints of the three methods
must agree question by question. The README predictions are scored in every replicate, and each
holds only when it holds in all of them.
"""

import argparse
import json
import statistics
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
METHODS = {"autoregressive": "AR", "vispec_speculative": "ViSpec", "hivis_speculative": "HiViS"}
BENCHMARKS = ("textvqa", "gqa", "mmvet")
RESULT_NAMES = {"autoregressive": "baseline_llava", "vispec_speculative": "draft_llava", "hivis_speculative": "hivis_llava"}
# Prediction 3 of the README: outputs token-identical to AR, per benchmark, for each method.
SAME_AS_AR_CUTOFF = {"textvqa": 75, "gqa": 75, "mmvet": 160}


def metadata(run):
    values = {}
    for line in (run / "metadata.txt").read_text(encoding="utf-8").splitlines():
        if "=" in line:
            key, value = line.split("=", 1)
            values[key] = value
    return values


def answers(run, method, benchmark):
    folder = run / "results" / f"{benchmark}_test" / RESULT_NAMES[method]
    files = sorted(folder.glob("*.jsonl"))
    if len(files) != 1:
        raise ValueError(f"expected one answer file in {folder}, found {len(files)}")
    rows = {}
    for line in files[0].read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        choice = row["choices"][0]
        measurement = choice["measurement"][0]
        rows[str(row["question_id"])] = {
            "wall": choice["wall_time"][0],
            "ttft": choice["ttft"][0],
            "tokens": measurement["output_tokens"],
            "ids": measurement["output_token_ids"],
            "input": measurement["input_ids_sha256"],
            "stop": measurement.get("stop_reason"),
            "accept": choice.get("acceptance_length", []),
        }
    return rows


def report_summary(run):
    reports = sorted((run / "reports").glob("*/summary.json"))
    return json.loads(reports[-1].read_text(encoding="utf-8")) if reports else None


def quality(summary, benchmark):
    entry = (summary or {}).get("benchmarks", {}).get(benchmark, {}).get("quality") or {}
    status = entry.get("status")
    return entry.get("score_percent"), entry.get("scored_questions"), None if status == "complete" else status


def complete_attempts(runs_dir, jobs):
    groups = defaultdict(dict)
    for run in sorted(runs_dir.iterdir()):
        if not (run / "metadata.txt").is_file():
            continue
        meta = metadata(run)
        job, attempt = meta.get("slurm_job_id"), meta.get("slurm_restart_count", "0")
        if jobs and job not in jobs:
            continue
        if meta.get("exit_code") != "0" or meta.get("method") not in METHODS:
            continue
        groups[(job, attempt)][meta["method"]] = (run, meta)
    return {key: methods for key, methods in groups.items() if len(methods) == len(METHODS)}


def analyse(jobs, out):
    chosen = complete_attempts(HERE / "runs", set(jobs))
    missing = [job for job in jobs if not any(key[0] == job for key in chosen)]
    results = {"replicates": {}, "missing_jobs": missing}
    for job, attempt in sorted(chosen, key=lambda key: (jobs.index(key[0]), int(key[1]))):
        methods = chosen[(job, attempt)]
        commits = {meta["commit"] for _, meta in methods.values()}
        hosts = {meta["host"] for _, meta in methods.values()}
        job_entry = {
            "job": job,
            "attempt": attempt,
            "commit": sorted(commits),
            "host": sorted(hosts),
            "method_order": methods["autoregressive"][1].get("method_order"),
            "runs": {METHODS[m]: str(run.relative_to(HERE)) for m, (run, _) in methods.items()},
            "benchmarks": {},
        }
        for benchmark in BENCHMARKS:
            rows = {m: answers(run, m, benchmark) for m, (run, _) in methods.items()}
            keys = set(rows["autoregressive"])
            for method, data in rows.items():
                if set(data) != keys:
                    raise ValueError(f"job {job} {benchmark}: {method} answered other questions")
                for key in keys:
                    if data[key]["input"] != rows["autoregressive"][key]["input"]:
                        raise ValueError(f"job {job} {benchmark} {key}: input fingerprints differ")
            entry: dict = {"questions": len(keys)}
            ar_latency = statistics.mean(r["wall"] for r in rows["autoregressive"].values())
            for method, data in rows.items():
                name = METHODS[method]
                latency = statistics.mean(r["wall"] for r in data.values())
                accepted = [a for r in data.values() for a in r["accept"]]
                summary = report_summary(methods[method][0])
                score, scored, pending = quality(summary, benchmark)
                entry[name] = {
                    "latency_s": latency,
                    "ttft_s": statistics.mean(r["ttft"] for r in data.values()),
                    "output_tokens": statistics.mean(r["tokens"] for r in data.values()),
                    "at_token_limit": sum(r["tokens"] >= 1024 for r in data.values()),
                    "speedup": ar_latency / latency,
                    "accepted_per_step": statistics.mean(accepted) if accepted else None,
                    "same_as_ar": sum(data[k]["ids"] == rows["autoregressive"][k]["ids"] for k in keys),
                    "score": score,
                    "scored": scored,
                    "score_pending": pending,
                }
            entry["HiViS_over_ViSpec"] = entry["ViSpec"]["latency_s"] / entry["HiViS"]["latency_s"]
            entry["HiViS_same_as_ViSpec"] = sum(
                rows["hivis_speculative"][k]["ids"] == rows["vispec_speculative"][k]["ids"] for k in keys
            )
            job_entry["benchmarks"][benchmark] = entry
        results["replicates"][f"{job}/{attempt}"] = job_entry
    results["predictions"] = score_predictions(results["replicates"])
    out.mkdir(parents=True, exist_ok=True)
    (out / "results.json").write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    lines = ["| Job/attempt | Benchmark | AR (s) | ViSpec (s) | HiViS (s) | ViSpec speedup | HiViS speedup | HiViS / ViSpec | Accepted per step, ViSpec / HiViS | Same as AR, ViSpec / HiViS | TTFT AR (s) |",
             "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- | ---: |"]
    for job, job_entry in results["replicates"].items():
        for benchmark, e in job_entry["benchmarks"].items():
            n = e["questions"]
            lines.append(
                f"| {job} | {benchmark} | {e['AR']['latency_s']:.3f} | {e['ViSpec']['latency_s']:.3f} | {e['HiViS']['latency_s']:.3f} "
                f"| {e['ViSpec']['speedup']:.2f} | {e['HiViS']['speedup']:.2f} | {e['HiViS_over_ViSpec']:.2f} "
                f"| {e['ViSpec']['accepted_per_step']:.2f} / {e['HiViS']['accepted_per_step']:.2f} "
                f"| {e['ViSpec']['same_as_ar']}/{n} / {e['HiViS']['same_as_ar']}/{n} | {e['AR']['ttft_s']:.3f} |"
            )
    if missing:
        lines.append(f"\nJobs without a complete attempt: {', '.join(missing)}")
    lines += ["", "| Prediction | Benchmark | Worst replicate | Holds in |", "| --- | --- | --- | --- |"]
    for name, per_benchmark in results["predictions"].items():
        for benchmark, p in per_benchmark.items():
            lines.append(f"| {name} | {benchmark} | {p['worst']} | {p['holds_in']}/{p['replicates']} |")
    (out / "results.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


def score_predictions(replicates):
    """Score the three README predictions per benchmark, as the worst replicate and a count."""
    checks = {
        "1 faster than AR": lambda e: (min(e["ViSpec"]["speedup"], e["HiViS"]["speedup"]),
                                       e["ViSpec"]["speedup"] > 1 and e["HiViS"]["speedup"] > 1),
        "2 HiViS accepts at least ViSpec": lambda e: (
            e["HiViS"]["accepted_per_step"] - e["ViSpec"]["accepted_per_step"],
            e["HiViS"]["accepted_per_step"] >= e["ViSpec"]["accepted_per_step"]),
        "3 same as AR": None,
    }
    scored = {}
    for name, check in checks.items():
        scored[name] = {}
        for benchmark in BENCHMARKS:
            values, holds = [], 0
            for entry in replicates.values():
                e = entry["benchmarks"][benchmark]
                if check is None:
                    value = min(e["ViSpec"]["same_as_ar"], e["HiViS"]["same_as_ar"])
                    ok = value >= SAME_AS_AR_CUTOFF[benchmark]
                else:
                    value, ok = check(e)
                values.append(value)
                holds += ok
            worst = min(values) if values else None
            scored[name][benchmark] = {
                "worst": round(worst, 3) if isinstance(worst, float) else worst,
                "holds_in": holds,
                "replicates": len(values),
            }
    return scored


def main():
    parser = argparse.ArgumentParser(description="Tabulate experiment 12 per job and benchmark.")
    parser.add_argument("--out", type=Path, default=HERE / "analysis")
    parser.add_argument("--jobs", nargs="+", default=["413310", "413222", "413223"])
    args = parser.parse_args()
    analyse(args.jobs, args.out)


if __name__ == "__main__":
    main()
