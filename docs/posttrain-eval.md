# Post-training evaluation (`oellm.posttrain_eval`)

Sampled evaluation of post-trained reasoning models: every model is prompted with its
own chat template, each problem gets several samples (avg@k, never best-of), and a
single generous-budget run also yields accuracy at smaller token budgets, output
lengths and truncation rates. The suite is in
[`posttrain-suite.yaml`](../oellm/resources/posttrain-suite.yaml).

## The suite

| Benchmark | Role | Problems | Samples | Grader |
|---|---|---|---|---|
| AIME 2025, AIME 2026 | dev | 30 each | 16 | `\boxed{}` + PolyMath `math_equal` |
| HMMT Feb 2025 | dev | 30 | 16 | same |
| PolyMath medium + high (de en es fr it pt) | dev | 125 per tier per language | 2 | official PolyMath extraction and judge |
| mAIME 2025 (cs da de fi sk sv), mAIME 2026 (da fi) | dev | 30 per language | 4 | as AIME |
| GPQA Diamond, English (`gpqa_diamond_en`) and Finnish (`gpqa_diamond_fi`) | dev | 198 each | 4 | option letter (`Answer:` / `Vastaus:` line) |
| MMLU-ProX-Lite test (cs de en es fr hu it pt sr uk) | dev | 588 per language | 1 | option letter |
| IFBench, with and without thinking (`ifbench`, `ifbench_nothink`) | dev | 300 | 4 | IFBench strict, prompt level |
| HMMT Feb 2026 | heldout | 30 | 16 | as AIME |
| PolyMath top tier | heldout | 125 per language | 4 | as PolyMath |
| MATH-500 | sanity | 500 | 1 | as AIME |

Defaults: temperature 0.6, top_p 0.95, 65,536 output tokens, budgets 8k/16k/32k/64k,
thinking on. A case can override the sampling settings and the output budget per model.

**Thinking.** Each benchmark sets `thinking` (default `true`), passed to the chat template
as `enable_thinking`. A benchmark run in both modes is two entries; the second ends in
`_nothink`. A no-thinking benchmark is refused if the model's chat template ignores the switch.

**GPQA** uses the prompts and answer order of oellm's lighteval task
(`custom_lighteval_tasks/reasoning/reasoning.py`), sampled here instead. The English set is
gated: accept its terms on the Hub and set `HF_TOKEN` where problems are prepared. The mAIME
instructions for cs, de, sk and sv are ours and should be checked by native speakers.

**Roles.** `dev` scores are what the team iterates against. `heldout` names are
public so training data can be decontaminated against them, but they are only
generated and reported when a case sets `include_heldout: true` and `report` gets
`--include-heldout`, which should happen once, for a frozen model. `sanity` checks the
harness: a reference model must land near its published score.

**Not here yet.** LiveCodeBench and IFEval stay on the existing routes (task group
`reasoning`, `--eval_version v0.02`). A multilingual instruction-following benchmark
is still open.

## Through `oellm-eval schedule`

Each benchmark is a task in a task group with `suite: posttrain`:

| task group | benchmarks |
|---|---|
| `posttrain-dev-quick` | every benchmark of the quick suite (names end in `_quick`) |
| `posttrain-math` | aime_2025, aime_2026, hmmt_feb_2025, polymath, maime_2025, maime_2026 |
| `posttrain-science` | gpqa_diamond_en, gpqa_diamond_fi |
| `posttrain-knowledge` | mmlu_prox_lite |
| `posttrain-if` | ifbench, ifbench_nothink |
| `posttrain-heldout` | hmmt_feb_2026, polymath_top (once, for a frozen model) |
| `posttrain-sanity` | math500 |

The super group `posttrain-v1` runs the policy v1 slots implemented so far: the posttrain
groups above (not held-out or sanity), m-ArenaHard v2 EU (`posttrain-chat`, JudgeArena) and
the retention groups (MultiBLiMP, Belebele, Global-MMLU Lite, Global PIQA, FLORES bpb).

```bash
oellm-eval schedule --models <model> --task_groups posttrain-dev-quick \
  --venv_path <venv with vLLM, lm-eval and the grader dependencies> \
  --model_backend vllm --model_args gpu_memory_utilization=0.8
```

- `schedule` prepares the problems on the login node (pinned revisions, hashes) into
  `<run folder>/posttrain-problems`, then submits one array row per model and benchmark.
- A row runs `python -m oellm.posttrain_eval run`: generate, grade, report. Jobs import
  `posttrain_eval` from the scheduling checkout when it is one.
- Runs go to `$EVAL_OUTPUT_DIR/posttrain-runs/<model>/<benchmark>`, a fixed folder: a job
  cut off by the time limit resumes when resubmitted (`collect --check`, then
  `schedule --eval_csv_path <missing.csv>`). An unfinished generation writes no report, so
  `collect` counts it as missing. Jobs with posttrain rows get a 23:59 time limit.
- `--model_args` takes `gpu_memory_utilization`, `max_num_seqs` and `dtype=bfloat16`;
  `--data_parallel_size` and `--tensor_parallel_size` set the replicas.
- IFBench needs `IFBENCH_PATH` (an IFBench checkout with its NLTK data) in the environment,
  for example in the cluster's entry in `clusters.yaml`.
- `collect` reads each run's `report.json` (avg@k accuracy). The per-question scores for
  paired comparisons stay in the report.

## Outcomes

Each expected completion gets one outcome:

| Outcome | Meaning | Scored |
|---|---|---|
| `correct`, `wrong` | the model stopped on its own and the final answer was graded | yes |
| `truncated` | the model used the whole output budget | yes, as wrong |
| `infra_missing`, `infra_abort`, `infra_grader` | crash, aborted request, grader error | no |

A benchmark is reportable only if at most 10% of its completions are infrastructure
losses. An exact zero is flagged for review of at least ten traces before it is
reported. Only the text after the last `</think>` (`think_end` in the case) is graded.

**Accuracy at budget B** counts a completion as correct only if it is correct and used
at most B tokens. That equals a real run capped at B with the same seeds, because
nothing happens at the cap: no budget forcing, and the budget is not in the prompt.

## Running it

### 1. Prepare (login node, network)

```bash
python -m oellm.posttrain_eval prepare --out /path/runs/2026-12
```

Writes `problems/<benchmark>.jsonl` and `problems/manifest.json`, which pins each
dataset's Hub revision and records the SHA-256 of each file. Later stages refuse
changed files. The IFBench grader needs a checkout of https://github.com/allenai/IFBench
and its requirements in the grading environment. Check it once:

```bash
python scripts/check_ifbench_parity.py /path/to/IFBench   # must report 0 mismatches
```

The check compares against IFBench's own scorer run on the spot. IFBench's shipped
`eval_results_strict.jsonl` predates later checker fixes and differs from its current code
on a few prompts; the script reports that separately.

IFBench needs NLTK data (`punkt`, `punkt_tab`, `stopwords`, `averaged_perceptron_tagger_eng`)
in `<IFBench>/ifbench/.nltk_data`. It tries to download them on import, which fails on
offline compute nodes, so fetch them once on a node with network:

```bash
NLTK_ALLOW_PROXIED_URLOPEN=1 python -c "import nltk; [nltk.download(r, download_dir='/path/to/IFBench/ifbench/.nltk_data') for r in ('punkt', 'punkt_tab', 'stopwords', 'averaged_perceptron_tagger_eng')]"
```

(`NLTK_ALLOW_PROXIED_URLOPEN=1` is only needed behind an HTTP proxy.) Recent NLTK versions refuse to
write or read a data folder that other accounts can write to, so run `chmod -R go-w /path/to/IFBench`
first (a fresh clone is often `rwxrwxr-x`). NLTK also searches `~/nltk_data`; on a machine with
network, a parity check can pass using data from there, so test with it moved aside before relying
on the IFBench folder on offline nodes.

### 2. A case per model

```json
{
  "schema": 1,
  "model": "/path/models/Qwen3.5-9B",
  "model_name": "qwen3.5-9b",
  "problems": "/path/runs/2026-12/problems",
  "output": "/path/runs/2026-12/qwen3.5-9b",
  "context_length": 73728,
  "chat_template_kwargs": {"enable_thinking": true},
  "think_end": "</think>",
  "dp": 4, "tp": 1, "seed": 0,
  "ifbench_path": "/path/to/IFBench"
}
```

Optional keys: `suite` (a suite file or name, e.g. `dev-quick`; default: the full suite),
`benchmarks` (a subset), `limit` (first N problems per benchmark, language and PolyMath tier,
for smoke runs), `sampling` (overrides of temperature/top_p/top_k), `max_new_tokens`,
`include_heldout`, `max_num_seqs`, `gpu_memory_utilization`, `save_token_ids`.

`context_length` must hold the longest prompt plus `max_new_tokens`; generation stops
before starting if it does not. Models with a shorter native context (for example
Qwen3-8B-based models at 32k) need validated RoPE scaling or a smaller
`max_new_tokens`. A smaller budget must then be used for every model in a comparison.

### Quick dev set (`dev-quick`)

A small, fixed slice of every slot that runs today, defined in
`oellm/resources/posttrain-suite-dev-quick.yaml`:

| benchmark | questions | slot |
|---|---|---|
| AIME 2026 | 10 | competition math |
| PolyMath medium, de/en/es/fr/it/pt | 5 per language = 30 | multilingual math |
| mAIME 2026, Finnish | 10 | multilingual math |
| GPQA Diamond, English and Finnish | 10 each, the same questions | science |
| MMLU-ProX-Lite, 10 languages | 10 per language = 100 | knowledge |
| IFBench, with and without thinking | 30 each | instruction following |

Same prompts, sources and graders as the full suite. One sample per question and a
16k-token cap. Subsets are picked by a hash of (seed, question id): the same questions on
every run, and the same questions in every language for parallel datasets. The manifest
records the subset and how many questions were available.

```bash
python -m oellm.posttrain_eval prepare --suite dev-quick --out /path/runs/dev-quick
```

The case file then has `"suite": "dev-quick"` and `"problems": "/path/runs/dev-quick/problems"`.
A 16k cap needs `context_length` of at least 16384 plus the longest prompt (20480 is enough).

Run it after every change to the eval code, and on new checkpoints as a sanity check. It is
never used for selection: at these sizes only large differences show, and it has no held-out
benchmarks.

### 3. Generate (GPU allocation, complete vLLM image)

```bash
python -m oellm.posttrain_eval generate --case qwen3.5-9b.json
```

Runs `dp` vLLM replicas of `tp` GPUs each, one process per replica, splitting the
requests round-robin; it needs only vLLM. If a replica fails, completions from finished
replicas are kept, the receipt says `partial`, and the missing completions become
infrastructure losses. With `dp: 1` the single replica runs in-process.

Each request's samples are saved as soon as the request finishes. If the job is killed
(time limit, preemption), run the same command again: an output folder without
`generation-complete.json` is resumed, keeping finished requests and generating only the
rest. Resuming refuses if the case, problems or tokenizer changed the requests.

### 4. Grade, report, compare (CPU)

```bash
CUDA_VISIBLE_DEVICES= python -m oellm.posttrain_eval grade --case qwen3.5-9b.json
python -m oellm.posttrain_eval report --case qwen3.5-9b.json
python -m oellm.posttrain_eval compare runs/ours/report.json runs/qwen3.5-9b/report.json [--budget 32768]
```

`compare` pairs problems: it averages per-problem differences between two models and
calls a benchmark for one model only when the mean difference exceeds 1.96 paired
standard errors. Problems both models solve or both miss add no noise, so this is
much tighter than combining two independent standard errors; both are printed.

## Test plan

1. **Smoke:** one reference model, `"limit": 10`. Check the rendered prompts in
   `requests.jsonl` (decode a few `prompt_token_ids`), the `finish_reason` mix, and
   that `think_end_seen` is true for most graded rows in `grades.jsonl`.
2. **Parity:** full `math500` plus AIME 2025 on Qwen3.5-9B against its published
   numbers, together with IFEval on the existing route. A large gap is a template,
   parser or budget problem, not a finding.
3. **Full suite:** every reference model and our checkpoints, then `compare`.

CPU tests: `python -m pytest tests/test_posttrain_eval.py`.
