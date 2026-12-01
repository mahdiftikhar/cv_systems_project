#!/usr/bin/env bash
# One method of experiment 12 on the LLaVA-1.6 suite (TextVQA, GQA, MM-Vet), in its own run folder.
# Usage: [PROMPT_STYLE=long|short] run_method.sh autoregressive|vispec|hivis   (run.sh calls it once per method)
# PROMPT_STYLE=long (the default) asks for explained answers on all three benchmarks. short asks for a
# single word or phrase and covers TextVQA and GQA only, since MM-Vet has no short-answer form.
# Run inside a GPU allocation after activating the cluster Python environment. The evidence
# captured here (commit, status, diff, runner, packages, device report, CUDA check, metadata,
# combined log, exit code and the EXIT-trap report) matches experiments 00 and 01.
# ==========================================
# step 01 -- Enable strict error handling and enter the repository root.
# ==========================================
set -euo pipefail

experiment_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
repo_dir="$(cd -- "$experiment_dir/../.." && pwd)"
cd "$repo_dir"

# ==========================================
# step 02 -- Take the method as the only argument; everything else comes from the environment.
# ==========================================
if [[ $# -ne 1 ]] || [[ "$1" != autoregressive && "$1" != vispec && "$1" != hivis ]]; then
    echo "Usage: [PROMPT_STYLE=long|short] [BENCH_DIR=/absolute/path] [PYTHON_BIN=python] [DEPTH=3] [TOP_K=8] [TOTAL_TOKEN=30] [NUM_Q=2] $0 autoregressive|vispec|hivis" >&2
    exit 2
fi
method="$1"

# ==========================================
# step 03 -- Set model paths, data location, temperature, Python, and benchmark order.
# ==========================================
# Keep runtime downloads/caches inside the checkout, matching prepare.sh.
export HF_HOME="$repo_dir/.cache/huggingface"
export HF_HUB_CACHE="$HF_HOME/hub"
export HUGGINGFACE_HUB_CACHE="$HF_HUB_CACHE"
export HF_DATASETS_CACHE="$HF_HOME/datasets"
export HF_ASSETS_CACHE="$HF_HOME/assets"
export HF_XET_CACHE="$HF_HOME/xet"
base_model="$repo_dir/models/llava-v1.6-vicuna-7b-hf"
vispec_dir="$repo_dir/models/ViSpec-llava-v1.6-vicuna-7b-hf"
hivis_dir="$repo_dir/models/HiViS-llava-v1.6-vicuna-7b-hf"
for path in "$base_model" "$vispec_dir" "$hivis_dir"; do
    [[ -f "$path/config.json" ]] || { echo "Missing prepared model: $path (run bash prepare.sh)" >&2; exit 2; }
done
# The autoregressive evaluator loads the ViSpec draft only because its wrapper needs one; it
# decodes with the target alone, as in experiment 00.
case "$method" in
    autoregressive) spec_dir="$vispec_dir"; module_prefix=gen_baseline_answer; label=autoregressive; result_name=baseline_llava ;;
    vispec) spec_dir="$vispec_dir"; module_prefix=gen_spec_answer; label=vispec_speculative; result_name=draft_llava ;;
    hivis) spec_dir="$hivis_dir"; module_prefix=gen_spec_answer; label=hivis_speculative; result_name=hivis_llava ;;
esac
bench_dir="${BENCH_DIR:-$repo_dir/bench_data}"
export TEXTVQA_EVALUATOR="${TEXTVQA_EVALUATOR:-$repo_dir/tools/downloaded/m4c_evaluator.py}"
export GQA_ANNOTATIONS="${GQA_ANNOTATIONS:-$bench_dir/gqa/testdev_balanced_questions.json}"
# Fixed greedy decoding for baseline/speculative agreement; ignore TEMPERATURE.
temperature="0.0"
max_new_tokens=1024
python_bin="${PYTHON_BIN:-$repo_dir/.venv/bin/python}"
depth="${DEPTH:-3}"
top_k="${TOP_K:-8}"
total_token="${TOTAL_TOKEN:-30}"
num_q="${NUM_Q:-2}"
prompt_style="${PROMPT_STYLE:-long}"
case "$prompt_style" in
    long) benchmarks=(textvqa gqa mmvet) ;;
    short) benchmarks=(textvqa gqa) ;;
    *) echo "PROMPT_STYLE must be long or short, got '$prompt_style'" >&2; exit 2 ;;
esac

# ==========================================
# step 04 -- Check Python and create a unique run folder with Git and script snapshots.
# ==========================================
command -v "$python_bin" >/dev/null
commit="$(git rev-parse HEAD)"
mkdir -p "$experiment_dir/runs"
run_dir="$(mktemp -d "$experiment_dir/runs/$(date -u +%Y%m%dT%H%M%SZ)_${commit:0:12}_${method}_${prompt_style}_XXXXXX")"
printf '%s\n' "$commit" > "$run_dir/commit.txt"
git status --short > "$run_dir/git-status.txt"
git diff HEAD --binary > "$run_dir/tracked-changes.patch"
cp "$experiment_dir/run_method.sh" "$run_dir/runner.sh"
cp "$experiment_dir/run.sh" "$run_dir/sequence.sh"
cp "$repo_dir/experiment/capture_device.sh" "$run_dir/capture_device.sh"
cp "$repo_dir/experiment/check_cuda.sh" "$run_dir/check_cuda.sh"
if [[ -f "$repo_dir/.preparation/assets.json" ]]; then
    cp "$repo_dir/.preparation/assets.json" "$run_dir/prepared-assets.json"
fi

# ==========================================
# step 05 -- Start a logged subshell and register exit and interruption handlers.
# ==========================================
# Use a pipeline so logging also works on systems that restrict /dev/fd.
# Temporarily disable parent-shell errexit so pipeline failures can be recorded below.
set +e
(
set -e
finish() {
    local status=$?
    trap - EXIT
    # Report partial runs too; missing scores remain pending without blocking timing metrics.
    set +e
    report_cmd=("$python_bin" -m vispec.evaluation.report_metrics
        --run-dir "$run_dir" --bench-dir "$bench_dir" --evaluation-exit-code "$status")
    printf '\nReporting:'
    printf ' %q' "${report_cmd[@]}"
    printf '\n'
    "${report_cmd[@]}"
    report_status=$?
    printf 'report_exit_code=%s\n' "$report_status" >> "$run_dir/metadata.txt"
    if [[ "$status" -eq 0 && "$report_status" -ne 0 ]]; then
        status="$report_status"
    fi
    printf '%s\n' "$status" > "$run_dir/exit-code.txt"
    printf 'finished_utc=%s\nexit_code=%s\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "$status" >> "$run_dir/metadata.txt"
    echo "Run finished with exit code $status. Artifacts: $run_dir"
    exit "$status"
}
trap finish EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

# ==========================================
# step 06 -- Record launch settings, host, scheduler job, and working-tree warning.
# ==========================================
{
    printf 'started_utc=%s\ncommit=%s\nhost=%s\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "$commit" "$(hostname)"
    printf 'base_model=%s\nspec_model=%s\nbench_dir=%s\ntemperature=%s\n' "$base_model" "$spec_dir" "$bench_dir" "$temperature"
    printf 'python=%s\nslurm_job_id=%s\nslurm_restart_count=%s\ncuda_visible_devices=%s\n' "$(command -v "$python_bin")" "${SLURM_JOB_ID:-unset}" "${SLURM_RESTART_COUNT:-0}" "${CUDA_VISIBLE_DEVICES:-unset}"
    printf 'method=%s\nprompt_style=%s\n' "$label" "$prompt_style"
    if [[ "$method" != autoregressive ]]; then
        printf 'draft_method=%s\ndepth=%s\ntop_k=%s\ntotal_token=%s\n' "$method" "$depth" "$top_k" "$total_token"
    fi
    if [[ "$method" == vispec ]]; then
        printf 'num_q=%s\n' "$num_q"
    fi
    printf 'max_new_tokens=%s\nmethod_order=%s\n' "$max_new_tokens" "${METHOD_ORDER:-unset}"
    printf 'benchmarks=%s\n' "${benchmarks[*]}"
} > "$run_dir/metadata.txt"
echo "Run artifacts: $run_dir"
cat "$run_dir/metadata.txt"
if [[ -s "$run_dir/git-status.txt" ]]; then
    echo "Working tree has changes; see git-status.txt and tracked-changes.patch."
fi

# ==========================================
# step 07 -- Capture Python packages and device details before evaluation.
# ==========================================
"$python_bin" --version
"$python_bin" "$repo_dir/experiment/capture_packages.py" > "$run_dir/packages.txt"
bash "$run_dir/capture_device.sh" "$python_bin" > "$run_dir/device.txt" 2>&1
echo "Launch device report: $run_dir/device.txt"
bash "$run_dir/check_cuda.sh" "$python_bin"
export PYTHONUNBUFFERED=1

# ==========================================
# step 08 -- Build each evaluation command, running TextVQA, then GQA, then MM-Vet.
# ==========================================
# Stop on the first failure so partial runs cannot appear successful.
for benchmark in "${benchmarks[@]}"; do
    cmd=("$python_bin" -m "vispec.evaluation.${module_prefix}_$benchmark"
        --base-model-path "$base_model"
        --spec-model-path "$spec_dir"
        --model-id test
        --bench-name "$run_dir/results/${benchmark}_test/$result_name"
        --max-new-token "$max_new_tokens"
        --temperature "$temperature")
    if [[ "$method" != autoregressive ]]; then
        # Both drafts use the draft-tree settings of experiment 01.
        cmd+=(--use-ours True
            --draft-method "$method"
            --depth "$depth"
            --top-k "$top_k"
            --total-token "$total_token")
        if [[ "$method" == vispec ]]; then
            cmd+=(--num-q "$num_q")
        fi
    fi

    # ==========================================
    # step 09 -- Add the benchmark-specific data folder for GQA or TextVQA.
    # ==========================================
    case "$benchmark" in
        gqa) cmd+=(--data-folder "$bench_dir/gqa/" --prompt-style "$prompt_style") ;;
        textvqa) cmd+=(--data-folder "$bench_dir/textvqa" --prompt-style "$prompt_style") ;;
    esac

    # ==========================================
    # step 10 -- Print the exact command and run it; stop if evaluation fails.
    # ==========================================
    printf '\nRunning:'
    printf ' %q' "${cmd[@]}"
    printf '\n'
    "${cmd[@]}"
done

# ==========================================
# step 11 -- Stream combined stdout/stderr to the terminal and output.log.
# ==========================================
# This closes the subshell opened in step 05; its entire output passes through tee.
) 2>&1 | tee "$run_dir/output.log"
pipeline_status=("${PIPESTATUS[@]}")

# ==========================================
# step 12 -- Return evaluation failures first, otherwise record and return logging status.
# ==========================================
if [[ "${pipeline_status[0]}" -ne 0 ]]; then
    exit "${pipeline_status[0]}"
fi
# A logging failure also makes the run unsuccessful.
if [[ "${pipeline_status[1]}" -ne 0 ]]; then
    printf 'logging_exit_code=%s\n' "${pipeline_status[1]}" >> "$run_dir/metadata.txt"
fi
printf '%s\n' "${pipeline_status[1]}" > "$run_dir/exit-code.txt"
exit "${pipeline_status[1]}"
