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

Status: **complete**. Long answers in jobs 413310, 413222 and 413223 (five complete attempts), short answers in jobs
413781, 413782 and 413783. Assets were prepared in job 413210.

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
- `textvqa_prompt.py`, `gqa_prompt.py` and the four TextVQA and GQA evaluators: a
  `--prompt-style {long,short}` flag. `long`, the default, keeps the explained-answer instruction
  unchanged, and `short` uses "Answer the question using a single word or phrase.", the short-answer
  instruction of the Qwen runs (`benchmarks.INSTRUCTIONS`). A CPU check confirmed that the long
  instruction equals the previous text for both benchmarks. The runner passes `PROMPT_STYLE` on, and a
  short run covers TextVQA and GQA only and records `prompt_style` in `metadata.txt` and its folder name.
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

After the move to QOS `group1-1`, attempt 2 of 413222 and of 413223 ran all three methods to exit code
0, and Slurm then requeued each job in the second its batch script exited with code 0 and recorded the
end as `PREEMPTED`. No QOS of the cluster preempts `group1-1`, and the logs show no interrupted method.
Both jobs then ran all three methods again as attempt 3, which ended as `COMPLETED`. The analysis
therefore counts each complete attempt as one replicate, five in all. This rule was fixed after the jobs
ended and before any result was tabulated.

`PROMPT_STYLE=long` gives the long-answer runs above, and `PROMPT_STYLE=short` the short-answer runs of
[Short-answer runs](#short-answer-runs).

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

Five replicates, each one job and one attempt in which all three methods finished with exit code 0.

| Replicate | Node | Method order |
| --- | --- | --- |
| 413310, attempt 0 | c2-2 | HiViS, AR, ViSpec |
| 413222, attempts 2 and 3 | c2-2, then c4-2 | AR, ViSpec, HiViS |
| 413223, attempts 2 and 3 | c4-3, then c4-2 | ViSpec, HiViS, AR |

Every run used the evaluation code of commit `6494ece`. Some run folders record the later commits
`47bb18a` and `2f5969d`, which change only this README and `analyze.py`. The table gives the median over
the five replicates and the range in parentheses. Accepted draft tokens per step, the outputs equal to
AR, the outputs on which HiViS equals ViSpec and the token counts are identical in all five replicates.

| Benchmark | Questions | AR latency (s) | ViSpec speedup | HiViS speedup | HiViS over ViSpec | Accepted per step, ViSpec / HiViS | Same as AR, ViSpec / HiViS | HiViS same as ViSpec | AR output tokens | AR outputs at 1,024 tokens |
| --- | ---: | ---: | --- | --- | --- | --- | --- | ---: | ---: | ---: |
| TextVQA | 100 | 15.04 | 2.86 (2.62 to 3.17) | 2.78 (2.65 to 3.07) | 1.01 (0.90 to 1.08) | 3.01 / 3.11 | 74 / 73 | 81 | 433 | 12 |
| GQA | 100 | 2.26 | 1.87 (1.77 to 2.18) | 1.93 (1.90 to 2.04) | 1.03 (0.93 to 1.07) | 2.87 / 3.11 | 95 / 95 | 99 | 49 | 0 |
| MM-Vet | 218 | 6.49 | 2.34 (2.27 to 2.67) | 2.37 (2.35 to 2.52) | 1.03 (0.88 to 1.08) | 2.82 / 2.96 | 187 / 188 | 186 | 181 | 3 |

The median TTFT is 0.64 s on GQA, 0.68 s on MM-Vet and 0.70 s on TextVQA, equal for the three methods
to within 0.01 s. The TextVQA and GQA scores are 0.0 for all three methods in every replicate, as in the
versioned runs of experiments 00 and 01, because both scorers expect a short answer. MM-Vet scores stay
pending. `python -I experiment/12_llava_hivis/analyze.py` writes the per-replicate table and the
prediction scores to `analysis/` (not versioned).

Scored predictions:

1. **Holds.** ViSpec and HiViS are faster than AR on all three benchmarks in all five replicates. The
   smallest speedup is 1.77, ViSpec on GQA in 413222 attempt 3.
2. **Holds.** HiViS accepts 3.11 against 3.01 draft tokens per step on TextVQA, 3.11 against 2.87 on GQA
   and 2.96 against 2.82 on MM-Vet, in every replicate. The wall-clock gain is smaller and not uniform.
   The median of HiViS over ViSpec is 1.01 to 1.03, and in 413310 attempt 0, the one replicate in which
   HiViS ran first, HiViS was slower than ViSpec on all three benchmarks (0.88 to 0.93).
3. **Does not hold as written.** GQA (95 and 95 of 100) and MM-Vet (187 and 188 of 218) pass. On TextVQA
   74 ViSpec and 73 HiViS outputs equal AR, one and two below the cutoff of 75. The prediction names
   bf16, but the runs use the checkpoints' fp16 weights as stated under Settings, and the cutoffs apply
   unchanged. No divergence diagnosis ran, so these differences are not classified as near-ties.

Comparison with the teammates' earlier LLaVA runs (ViSpec only, NVIDIA A100, one job), which an earlier
version of the final report's Table 1 used.
Accepted draft tokens per step agree to within 0.03 (3.0, 2.86 and 2.85 there against 3.01, 2.87 and
2.82 here). The A6000 speedups are higher than the A100 ones (1.89, 1.54 and 1.70 there). The outputs
equal to AR differ (81, 97 and 186 there against 74, 95 and 187 here), as fp16 kernels differ between
the two GPU types.

## Short-answer runs

These runs measure the same three methods with the short-answer instruction on TextVQA and GQA (MM-Vet
has no short-answer form), on RTX A6000 GPUs, so that every LLaVA number of the report comes from this
repository. Data, settings and runner are those above, with `PROMPT_STYLE=short`.

Predictions, written before any short-answer run:

1. **No speedup on short answers.** An answer of a few tokens leaves almost no decoding to accelerate.
   Cutoff: the speedup of ViSpec and of HiViS is below 1.10 on both benchmarks in every replicate.
2. **The first token dominates the latency.** Cutoff: the mean TTFT is at least 70% of the mean latency
   of ViSpec and of HiViS on both benchmarks in every replicate.
3. **Quality and outputs are unchanged.** Cutoff: the TextVQA accuracy and GQA exact match of each
   speculative method are within 1.0 point of AR's, and at least 95 of 100 outputs equal AR, on both
   benchmarks in every replicate.

Run command, with the method order rotated as in the long-answer jobs:

```bash
for order in "hivis autoregressive vispec" "autoregressive vispec hivis" "vispec hivis autoregressive"; do
  METHOD_ORDER="$order" PROMPT_STYLE=short CLUSTER_PARTITION=gpu \
    SBATCH_EXTRA="--job-name=m12-short --cpus-per-task=4 --mem=30G --time=01:30:00" \
    bash experiment/submit_ampere.sh experiment/12_llava_hivis
done
python -I experiment/12_llava_hivis/analyze.py --style short --jobs JOB1 JOB2 JOB3
```

The memory request is 30G, since the long-answer jobs peaked at 20 to 24 GB resident memory, and a
smaller request fits the partly used A6000 nodes.

### Short-answer results

Jobs 413781 (c1-8, HiViS, AR, ViSpec), 413782 (c4-2, AR, ViSpec, HiViS) and 413783 (c2-1, ViSpec,
HiViS, AR), one attempt each, all at commit `c2cff6e`. The outputs, acceptance and scores are identical
in the three jobs. Speedups are the median with the range in parentheses, and the TTFT share is the
mean over the three jobs of the method's mean TTFT over its mean latency.

| Benchmark | AR latency (s) | ViSpec speedup | HiViS speedup | Accepted per step, ViSpec / HiViS | Same as AR, ViSpec / HiViS | Score, AR / ViSpec / HiViS | TTFT share, ViSpec / HiViS | AR output tokens |
| --- | ---: | --- | --- | --- | --- | --- | --- | ---: |
| TextVQA | 0.82 | 1.05 (1.05 to 1.05) | 1.06 (1.06 to 1.07) | 1.19 / 1.36 | 99 / 99 | 64.10 / 64.10 / 64.10 | 88% / 89% | 4.0 |
| GQA | 0.73 | 1.01 (1.01 to 1.01) | 1.04 (1.03 to 1.04) | 0.79 / 1.39 | 100 / 100 | 60.00 / 60.00 / 60.00 | 90% / 92% | 2.4 |

The score is VQA accuracy for TextVQA and exact match for GQA, in percent. HiViS and ViSpec give the
same output on all 100 questions of each benchmark. The TextVQA and GQA accuracies equal those of the
teammates' A100 runs (64.10 and 60.00).

Scored predictions:

1. **Holds.** The largest speedup is 1.07, HiViS on TextVQA in 413783, below the cutoff of 1.10.
2. **Holds.** The TTFT share is 88% to 92% for both methods on both benchmarks, at least 87.9% in
   every job.
3. **Holds.** Both methods score exactly as AR on both benchmarks, and 99 of 100 TextVQA and 100 of
   100 GQA outputs equal AR, for each method and in every job.

`python -I experiment/12_llava_hivis/analyze.py --style short --jobs 413781 413782 413783` writes the
per-job table and the prediction scores to `analysis/results_short.md`.

## Limitations

- The two drafts are separately trained checkpoints released by their authors, so a difference between
  them covers each draft as a whole and not its visual input alone.
- The LLaVA rows of the final report's Table 1 come from this experiment, long answers from the five
  replicates and short answers from the three short-answer jobs. Its RTX A6000 rows stay separate from
  the versioned runs of experiments 00 and 01.
- No full-precision replay or divergence diagnosis is run here. `diagnose_divergence` covers the Qwen
  evaluator only.
