# 12 — LLaVA-1.6 method comparison (autoregressive, ViSpec, HiViS)

## Purpose and hypothesis

Experiments 10 and 11 compare ViSpec and HiViS on `Qwen/Qwen2.5-VL-7B-Instruct`. HiViS released no draft
for the 3B Qwen target, but it did release one for `llava-hf/llava-v1.6-vicuna-7b-hf`, the target of
experiments 00 and 01. This experiment adds that draft and measures autoregressive (AR) decoding, ViSpec
and HiViS on the LLaVA-1.6 suite of experiments 00 and 01 (TextVQA, GQA and MM-Vet), so that the two
draft models are compared on a second target family without training a new draft. All three methods run
in the same GPU allocation, so every speedup divides two means from one job.

Predictions, written before any run:

1. **Both speculative methods are faster than AR on every benchmark.** Cutoff: the mean latency of
   ViSpec and of HiViS is below the same-job AR mean on TextVQA, GQA and MM-Vet.
2. **HiViS accepts at least as many draft tokens per step as ViSpec.** On Qwen2.5-VL-7B it accepted
   2.28 against 2.18 (TextVQA) and 2.72 against 2.29 (COCO). Cutoff: HiViS's mean accepted draft
   tokens per step is at least ViSpec's on each of the three benchmarks.
3. **Most outputs equal AR in bf16 for both methods.** Cutoff: at least 75 of 100 TextVQA, 75 of 100
   GQA and 160 of 218 MM-Vet outputs are token-identical to AR, for each method.

These predictions were written before any run. The [Results](#results) section scores them.

Status: **assets prepared** (job 413210), main jobs pending.

## Changes from the baseline

- `vispec/model/cnets_hivis.py`: the HiViS draft adapter also takes LLaVA and LLaVA-NeXT targets. It
  follows HiViS's own LLaVA path (`hivis/model/utils_hivis.py` lines 366-374 at commit `6db36b2`):
  `prune_image_tokens` without text positions, which removes every image token (id 32000) and nothing
  else, and the copied `topK_genrate` then gives the kept tokens the positions `0 .. P-1`, so the position
  offset `add` stays 0. The Qwen2.5-VL path is unchanged. A CPU check with a small random draft confirmed
  that the adapter's kept ids, hidden states and embeddings equal those of HiViS's `prune_image_tokens`,
  that the positions are `0 .. P-1`, and that a Qwen2.5-VL config still selects the Qwen path.
- `gen_spec_answer_{textvqa,gqa,mmvet}.py`: a `--draft-method {vispec,hivis}` flag (default `vispec`,
  unchanged) selects the draft that `spec_model_ours.SpecModel` loads. It needs `--use-ours True`. The
  baseline evaluators are unchanged.
- `vispec/evaluation/measurement.py`: each `*.runtime.json` records `draft_method` (`vispec`, `hivis`, or
  `null` for the other wrappers).
- `experiment/prepare_assets.py`: the `llava` suite also downloads the HiViS draft, pinned to revision
  `afe269b29b6276f6087d0189c9e0a2985f6d4aa2`.
- `experiment/prepare_assets.py`: the GQA test-dev balanced questions and their 398 images are read
  from the Stanford archives (`images.zip`, 20.3 GiB, and `questions1.2.zip`) through HTTP byte ranges
  instead of downloading both archives. The server serves one connection at about 4 MB/s, and the
  evaluators read no other GQA file. The members are copied byte for byte, zipfile checks each CRC-32,
  and the manifest records each archive's size, ETag and request count.
- New runners. `run_method.sh METHOD` runs one method on the three benchmarks into its own run folder,
  with the evidence capture of experiments 00 and 01 (commit, status, diff, runner, packages, device
  report, CUDA check, metadata, combined log, exit code and the EXIT-trap report). `run.sh` runs the three
  methods in `METHOD_ORDER` inside one allocation.

## Models

| Role | Model | Local copy |
| --- | --- | --- |
| Target | `llava-hf/llava-v1.6-vicuna-7b-hf` @ `c916e6cdcd760b4cecd1dd4907f84ac649f93b23` | `models/llava-v1.6-vicuna-7b-hf` |
| ViSpec draft | `JLKang/ViSpec-llava-v1.6-vicuna-7b-hf` @ `6e85ec0569c5095cee7cbd39c06a144965e085c4` | `models/ViSpec-llava-v1.6-vicuna-7b-hf` |
| HiViS draft | `Irisssme/HiViS-llava-v1.6-vicuna-7b-hf` @ `afe269b29b6276f6087d0189c9e0a2985f6d4aa2` | `models/HiViS-llava-v1.6-vicuna-7b-hf` |

The revisions are those recorded in `.preparation/assets.json` by preparation job 413210 (2026-11-23),
whose offline check passed. All three checkpoints store fp16 weights. The HiViS draft is one Llama layer with hidden size 4,096, a `residual` tensor of four rows and a
2,048-position rotary table. It never receives the image tokens, so its positions stay far below that
limit. Its weights load with `strict=True`.

## Data, splits and subsets

The suite of experiments 00 and 01, unchanged: 100 TextVQA validation questions and 100 GQA test-dev
balanced questions, each drawn with `Dataset.shuffle(seed=42).select(range(100))`, and all 218 MM-Vet
questions. The prompts are those of experiments 00 and 01 (`textvqa_prompt.py`, `gqa_prompt.py`,
`mmvet_prompt.py`), all of which ask for an explained answer, so every benchmark runs in the long-answer
style.

## Settings

Greedy decoding (temperature 0) in the checkpoints' fp16 weights, batch size one, at most 1,024 new
tokens. Both drafts use the tree of experiment 01: depth 3, top-k 8 and 30 draft tokens. ViSpec uses
`num_q` 2. Each evaluator runs three untimed warm-up generations before timing.

## Cluster prerequisites

Prepare the `llava` suite on a node with network access, then validate it offline:

```bash
PYTHON_BIN=/home/aeternum/anaconda3/envs/vipsec/bin/python bash prepare.sh
PYTHON_BIN=/home/aeternum/anaconda3/envs/vipsec/bin/python bash prepare.sh --check-only
```

## Run command

Each job pins one RTX A6000 and runs all three methods. The three jobs rotate the order, and the first
puts HiViS first, so that a failure of the new path shows early:

```bash
for order in "hivis autoregressive vispec" "autoregressive vispec hivis" "vispec hivis autoregressive"; do
  METHOD_ORDER="$order" PROMPT_STYLE=long CLUSTER_PARTITION=gpu \
    SBATCH_EXTRA="--job-name=m12-methods --cpus-per-task=4 --mem=48G --time=06:00:00" \
    bash experiment/submit_ampere.sh experiment/12_llava_hivis
done
```

The jobs were first submitted to the `preempt` partition (413211, 413222, 413223), where another user's
array job preempted each of them before it finished. 413211 was cancelled and resubmitted on `gpu` as
413310, and 413222 and 413223 were moved to `gpu` while requeued. The run folders of the interrupted
attempts stay on disk. Every comparison uses run folders of one job and one attempt
(`slurm_job_id` and `slurm_restart_count` in `metadata.txt`).

`PROMPT_STYLE` is required by `submit_ampere.sh` and has no effect on the LLaVA evaluators.

## Metrics

The definitions are those of `experiment/METRICS.md`. Latency is the wall time of one generation, the
time to the first token (TTFT) runs from the call to the first generated token, and accepted draft tokens
per step is `accepted_draft_tokens_per_iteration` in each report's `summary.json`, the mean of the
per-iteration acceptance lengths that the speculative evaluators record. Speedup
is the same-job AR mean latency over the method's mean latency. An output equals AR when its saved token
ids are identical. TextVQA and GQA are scored with the experiment 00 scorers. They expect short answers,
so their scores on these explained answers are secondary. MM-Vet scores stay pending without external
judge grades.

## Results

Pending.

## Limitations

- The two drafts are separately trained checkpoints released by their authors, so a difference between
  them covers each draft as a whole and not its visual input alone.
- The LLaVA rows of the final report's Table 1 come from teammates' runs on NVIDIA A100 GPUs. This
  experiment runs on RTX A6000 GPUs, so its rows are reported separately.
- No full-precision replay or divergence diagnosis is run here. `diagnose_divergence` covers the Qwen
  evaluator only.
