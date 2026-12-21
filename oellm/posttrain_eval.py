"""Post-training evaluation for reasoning models: sampled avg@k with budget curves.

Stages, each run where it belongs:

  prepare   login node (network): export pinned benchmark data to JSONL
  generate  GPU allocation: native vLLM data-parallel sampling, using each
            model's *own* chat template
  grade     CPU only: score every completion and classify it
  report    CPU only: avg@k, standard errors, accuracy at token budgets,
            output tokens, truncation and infrastructure-loss rates
  compare   CPU only: paired per-problem comparison of two reports

Outcome classification (one row per expected completion):

  correct / wrong   the model stopped on its own and the answer was graded
  truncated         the model hit max_new_tokens: a model outcome, scored wrong
  infra_*           missing completion, aborted request or grader failure:
                    dropped from the score, counted against infra_loss_limit

Accuracy at a smaller budget B is computed from the same run: a completion
counts as correct at B only if it is correct and used at most B output tokens.
This equals a real run capped at B (same seed) as long as nothing happens at
the cap, i.e. no budget forcing and no budget given to the model in the prompt.
"""
import argparse
from collections import defaultdict
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import re
import signal
import statistics
import sys

from oellm.humaneval_sampling import read_jsonl, save, sha, write_jsonl

SUITE_PATH = Path(__file__).parent / "resources" / "posttrain-suite.yaml"
POLYMATH_JUDGE = (Path(__file__).parent / "resources" / "custom_lm_eval_tasks"
                  / "polymath" / "polymath_eval.py")
ROLES = ("dev", "heldout", "sanity")
GRADERS = ("math", "multiple_choice", "ifbench")
SOURCES = ("matharena", "math500", "polymath", "mmlu_prox", "ifbench", "maime")
LETTERS = "ABCDEFGHIJ"

MATH_INSTRUCTION = "Please reason step by step, and put your final answer within \\boxed{}."
MC_INSTRUCTION = ("Answer the following multiple choice question. Think step by step, then give "
                  "the letter of the correct option inside \\boxed{}, for example \\boxed{A}.")
# Verbatim from QwenLM/PolyMath instruction.py (query_dic), commit fbf4e41.
POLYMATH_QUERY = {
    "en": r"Note: Please put the final answer in the $\boxed\{\}$.",
    "de": r"Hinweis: Bitte setzen Sie die endgültige Antwort in $\boxed\{\}$.",
    "es": r"Nota: Por favor, coloque la respuesta final en el $\boxed\{\}$.",
    "fr": r"Remarque : Veuillez mettre la réponse finale dans le $\boxed\{\}$.",
    "it": r"Nota: Per favore, metti la risposta finale nel $\boxed\{\}$.",
    "pt": r"Nota: Por favor, coloque a resposta final no $\boxed\{\}$.",
}
# mAIME has no official instruction. Ours, in the question's language so the prompt doesn't
# push the model into English; native speakers should check them.
MAIME_QUERY = {
    "fi": r"Huom: Kirjoita lopullinen vastaus muotoon $\boxed{}$.",
    "da": r"Bemærk: Skriv det endelige svar i $\boxed{}$.",
}


# --------------------------------------------------------------------------
# Suite and case
# --------------------------------------------------------------------------

def suite_file(path=None):
    """A path, or a suite name: 'dev-quick' -> resources/posttrain-suite-dev-quick.yaml."""
    if path is None:
        return SUITE_PATH
    path = Path(path)
    named = SUITE_PATH.with_name(f"posttrain-suite-{path}.yaml")
    return named if not path.exists() and path.parent == Path(".") and named.exists() else path


def load_suite(path=None):
    import yaml
    suite = yaml.safe_load(suite_file(path).read_text())
    if suite.get("version") != 1:
        raise ValueError("Unsupported suite version")
    defaults = suite.get("defaults", {})
    benchmarks = {}
    for name, spec in suite["benchmarks"].items():
        spec = {**defaults, **spec}
        if spec["role"] not in ROLES or spec["grader"] not in GRADERS or spec["source"] not in SOURCES:
            raise ValueError(f"Invalid role, grader or source for {name}")
        if type(spec["samples"]) is not int or spec["samples"] < 1:
            raise ValueError(f"Invalid sample count for {name}")
        if spec["source"] == "polymath" and set(spec["languages"]) - set(POLYMATH_QUERY):
            raise ValueError(f"No PolyMath instruction for some languages of {name}")
        if spec["source"] == "maime" and set(spec["languages"]) - set(MAIME_QUERY):
            raise ValueError(f"No mAIME instruction for some languages of {name}")
        subset = spec.get("subset")
        if subset is not None and (not isinstance(subset, dict) or type(subset.get("n")) is not int
                                   or subset["n"] < 1 or type(subset.get("seed", 0)) is not int):
            raise ValueError(f"subset of {name} must be {{n: <int >= 1>, seed: <int>}}")
        benchmarks[name] = spec
    return dict(defaults=defaults, benchmarks=benchmarks)


def load_case(path):
    case = json.loads(Path(path).read_text())
    if case.get("schema") != 1:
        raise ValueError("Unsupported case schema")
    for key in ("model", "model_name", "problems", "output", "context_length", "dp", "tp"):
        if key not in case:
            raise ValueError("Case is missing " + key)
    if case["dp"] < 1 or case["tp"] < 1:
        raise ValueError("Invalid GPU layout")
    manifest = json.loads((Path(case["problems"]) / "manifest.json").read_text())
    for name, entry in manifest["benchmarks"].items():
        if sha(Path(case["problems"]) / f"{name}.jsonl") != entry["sha256"]:
            raise ValueError("Changed problem file: " + name)
    return case


def selected_benchmarks(case, suite):
    """The case's explicit list, else every prepared benchmark; held-out ones only on request."""
    prepared = json.loads((Path(case["problems"]) / "manifest.json").read_text())["benchmarks"]
    names = case.get("benchmarks") or [n for n in prepared if n in suite["benchmarks"] and (
        suite["benchmarks"][n]["role"] != "heldout" or case.get("include_heldout"))]
    unknown = set(names) - set(suite["benchmarks"])
    if unknown:
        raise ValueError(f"Unknown benchmarks: {sorted(unknown)}")
    return names


def generation_settings(case, spec):
    sampling = {**{k: spec[k] for k in ("temperature", "top_p", "top_k")}, **case.get("sampling", {})}
    max_new = case.get("max_new_tokens", spec["max_new_tokens"])
    if sampling["temperature"] == 0 and spec["samples"] != 1:
        raise ValueError("Greedy decoding gives identical samples; use one sample or a temperature")
    if max_new < 1 or max_new >= case["context_length"]:
        raise ValueError("Invalid output budget for this context length")
    return dict(sampling, max_new_tokens=max_new, samples=spec["samples"])


# --------------------------------------------------------------------------
# prepare: datasets -> normalized problem rows
# --------------------------------------------------------------------------

def problem_row(name, spec, problem_id, language, prompt, reference, **meta):
    return dict(benchmark=name, id=problem_id, key=f"{name}/{problem_id}", language=language,
                prompt=prompt, reference=reference, grader=spec["grader"],
                extract=spec.get("extract"), meta=meta)


def problems_from_source(name, spec, load):
    """`load(config, split)` returns dataset rows; kept injectable for tests."""
    source = spec["source"]
    if source == "matharena":
        for r in load(None, "train"):
            yield problem_row(name, spec, str(r["problem_idx"]), "en",
                              r["problem"] + "\n\n" + MATH_INSTRUCTION, str(r["answer"]))
    elif source == "math500":
        for r in load(None, "test"):
            yield problem_row(name, spec, r["unique_id"], "en",
                              r["problem"] + "\n\n" + MATH_INSTRUCTION, str(r["answer"]))
    elif source == "polymath":
        for language in spec["languages"]:
            for tier in spec["tiers"]:
                for position, r in enumerate(load(language, tier)):
                    yield problem_row(name, spec, r["id"], language,
                                      r["question"] + "\n" + POLYMATH_QUERY[language],
                                      str(r["answer"]), tier=tier, parallel_id=f"{tier}-{position}")
    elif source == "mmlu_prox":
        for language in spec["languages"]:
            for index, r in enumerate(load(language, spec.get("split", "test"))):
                options = [r[f"option_{j}"] for j in range(10)]
                while options and options[-1] == "N/A":  # unused trailing slots only
                    options.pop()
                gold = LETTERS[r["answer_index"]]
                if gold != r["answer"] or r["answer_index"] >= len(options):
                    raise ValueError(f"Inconsistent MMLU-ProX answer in {language} row {index}")
                listing = "\n".join(f"{LETTERS[j]}. {option}" for j, option in enumerate(options))
                prompt = f"{MC_INSTRUCTION}\n\nQuestion: {r['question']}\n\nOptions:\n{listing}"
                yield problem_row(name, spec, f"{language}-{index:04d}", language, prompt, gold,
                                  n_options=len(options), category=r.get("category"),
                                  source_id=r.get("question_id_src"), parallel_id=str(index))
    elif source == "ifbench":
        for r in load(None, "train"):
            yield problem_row(name, spec, str(r["key"]), "en", r["prompt"],
                              dict(instruction_id_list=r["instruction_id_list"], kwargs=r["kwargs"]))
    elif source == "maime":  # LumiOpen/mAIME20xx: <lang>_combined = parts I + II
        for language in spec["languages"]:
            for r in load(f"{language}_combined", spec.get("split", "test")):
                yield problem_row(name, spec, f"{language}-{r['id']}", language,
                                  r["question"] + "\n\n" + MAIME_QUERY[language], str(r["solution"]),
                                  parallel_id=str(r["id"]))


def take_subset(rows, subset):
    """The same n problems per language on every run: problems are ranked by a hash of
    (seed, parallel id), so parallel datasets get the same questions in every language."""
    if not subset:
        return rows
    def rank(row):
        pid = row["meta"].get("parallel_id", row["id"])
        return hashlib.sha256(f"{subset.get('seed', 0)}:{pid}".encode()).hexdigest()
    keep = set()
    for language in {r["language"] for r in rows}:
        group = sorted((r for r in rows if r["language"] == language), key=rank)
        keep.update(r["key"] for r in group[:subset["n"]])
    return [r for r in rows if r["key"] in keep]  # original order


def write_problems(directory, suite, names, loader_for, revisions):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=False)
    manifest = {}
    for name in names:
        spec = suite["benchmarks"][name]
        rows = list(problems_from_source(name, spec, loader_for(spec)))
        if not rows or len({r["key"] for r in rows}) != len(rows):
            raise ValueError(f"Empty benchmark or duplicate problem ids: {name}")
        available = len(rows)
        rows = take_subset(rows, spec.get("subset"))
        path = directory / f"{name}.jsonl"
        write_jsonl(path, rows)
        manifest[name] = dict(dataset=spec["dataset"], revision=revisions.get(spec["dataset"]),
                              rows=len(rows), sha256=sha(path),
                              **({"subset": spec["subset"], "rows_available": available} if spec.get("subset") else {}))
    save(directory / "manifest.json", dict(benchmarks=manifest))


def prepare(out, suite_path=None, names=None):
    from datasets import load_dataset
    from huggingface_hub import HfApi
    suite = load_suite(suite_path)
    names = names or list(suite["benchmarks"])
    revisions = {suite["benchmarks"][n]["dataset"]: HfApi().dataset_info(suite["benchmarks"][n]["dataset"]).sha
                 for n in names}

    def loader_for(spec):
        def load(config, split):
            return load_dataset(spec["dataset"], config, split=split, revision=revisions[spec["dataset"]])
        return load

    write_problems(Path(out) / "problems", suite, names, loader_for, revisions)


# --------------------------------------------------------------------------
# generate
# --------------------------------------------------------------------------

def request_seed(base, key):
    return (base + int.from_bytes(hashlib.sha256(key.encode()).digest()[:4], "little")) % (2**31)


def render_prompt(tokenizer, text, chat_template_kwargs):
    """Every post-trained model is prompted in the format it was trained on."""
    if not getattr(tokenizer, "chat_template", None):
        raise ValueError("The model has no chat template; post-trained models must ship their own")
    return tokenizer.apply_chat_template([dict(role="user", content=text)], tokenize=False,
                                         add_generation_prompt=True, **chat_template_kwargs)


def sampling_parameters(settings, seed):
    return dict(n=settings["samples"], temperature=settings["temperature"], top_p=settings["top_p"],
                top_k=settings["top_k"], min_p=0.0, seed=seed, max_tokens=settings["max_new_tokens"],
                repetition_penalty=1.0, presence_penalty=0.0, frequency_penalty=0.0,
                stop=[], ignore_eos=False)


def build_requests(case, suite, tokenizer):
    requests = []
    for name in selected_benchmarks(case, suite):
        spec = suite["benchmarks"][name]
        settings = generation_settings(case, spec)
        rows = read_jsonl(Path(case["problems"]) / f"{name}.jsonl")
        if case.get("limit"):
            # first N per language and tier, so a smoke run covers every language and PolyMath tier
            kept, limited = defaultdict(int), []
            for row in rows:
                group = (row["language"], row.get("meta", {}).get("tier"))
                kept[group] += 1
                if kept[group] <= case["limit"]:
                    limited.append(row)
            rows = limited
        for row in rows:
            prompt = render_prompt(tokenizer, row["prompt"], case.get("chat_template_kwargs", {}))
            tokens = tokenizer.encode(prompt, add_special_tokens=False)
            if len(tokens) + settings["max_new_tokens"] > case["context_length"]:
                raise ValueError(f"Prompt plus output budget exceeds the context: {row['key']}")
            seed = request_seed(case.get("seed", 0), row["key"])
            requests.append(dict(key=row["key"], benchmark=name, language=row["language"],
                                 prompt_sha256=hashlib.sha256(prompt.encode()).hexdigest(),
                                 prompt_token_ids=tokens, params=sampling_parameters(settings, seed)))
    return requests


def finished_outputs(engine, prompts, params, final_only=None):
    """Yield (index, output) as each request finishes, so a killed job keeps its finished work.

    Uses vLLM's engine step loop; falls back to one blocking generate() if this vLLM does not
    expose it (then results are only saved at the end)."""
    llm_engine = getattr(engine, "llm_engine", None)
    if not all(hasattr(llm_engine, name) for name in ("add_request", "step", "has_unfinished_requests")):
        print("warning: no vLLM step API; results are saved only when all requests finish", flush=True)
        yield from enumerate(engine.generate(prompts, params))
        return
    if final_only is None:
        from vllm.sampling_params import RequestOutputKind
        final_only = RequestOutputKind.FINAL_ONLY
    for index, (prompt, p) in enumerate(zip(prompts, params, strict=True)):
        p.output_kind = final_only  # one output per request, with all n samples, when it is done
        llm_engine.add_request(str(index), prompt, p)
    while llm_engine.has_unfinished_requests():
        for output in llm_engine.step():
            if output.finished:
                yield int(output.request_id), output


def completion_rows(case, request, output, rank):
    if list(output.prompt_token_ids) != request["prompt_token_ids"]:
        raise ValueError("Prompt truncated or reordered by the engine")
    if len(output.outputs) != request["params"]["n"]:
        raise ValueError(f"{request['key']}: expected {request['params']['n']} samples, got {len(output.outputs)}")
    rows = []
    for completion in output.outputs:
        row = dict(key=request["key"], sample=completion.index, text=completion.text,
                   num_tokens=len(completion.token_ids), finish_reason=completion.finish_reason,
                   stop_reason=completion.stop_reason, worker=rank)
        if case.get("save_token_ids"):
            row["token_ids"] = list(completion.token_ids)
        rows.append(row)
    return rows


def sampling_worker(case, unused, requests, unused_lora, queue, dp, rank, devices):
    """One independent vLLM replica. Appends each request's samples to worker-<rank>.jsonl as soon
    as the request finishes, so a job killed by a time limit loses only unfinished requests."""
    import time
    import traceback
    try:
        os.environ["CUDA_VISIBLE_DEVICES"] = ",".join(devices)
        os.environ["VLLM_WORKER_MULTIPROC_METHOD"] = "spawn"
        for key in ("VLLM_DP_RANK", "VLLM_DP_RANK_LOCAL", "VLLM_DP_SIZE",
                    "VLLM_DP_MASTER_IP", "VLLM_DP_MASTER_PORT"):
            os.environ.pop(key, None)
        from vllm import LLM, SamplingParams, TokensPrompt
        engine = LLM(model=case["model"], dtype="bfloat16", tensor_parallel_size=case["tp"],
                     distributed_executor_backend="mp" if case["tp"] > 1 else "uni",
                     max_model_len=case["context_length"], max_num_seqs=case.get("max_num_seqs", 64),
                     gpu_memory_utilization=case.get("gpu_memory_utilization", 0.9),
                     seed=case.get("seed", 0), trust_remote_code=True, enable_prefix_caching=True)
        # Explicit SamplingParams fix every sampling setting; the model's own
        # generation config still contributes its end-of-turn stop tokens.
        params = [SamplingParams(**r["params"]) for r in requests]
        prompts = [TokensPrompt(prompt_token_ids=r["prompt_token_ids"]) for r in requests]
        started, finished, written = time.time(), 0, 0
        with (Path(case["output"]) / f"worker-{rank}.jsonl").open("a") as stream:
            for index, output in finished_outputs(engine, prompts, params):
                rows = completion_rows(case, requests[index], output, rank)
                stream.write("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows))
                stream.flush()
                os.fsync(stream.fileno())
                finished += 1
                written += len(rows)
                if finished % 10 == 0 or finished == len(requests):
                    hours = (time.time() - started) / 3600
                    print(f"[worker {rank}] {finished}/{len(requests)} requests saved, {hours:.2f} h", flush=True)
        if finished != len(requests):
            raise RuntimeError(f"engine finished {finished} of {len(requests)} requests")
        queue.put((rank, dict(rows=written, requests=len(requests))))
    except BaseException:
        queue.put((rank, dict(error=traceback.format_exc())))


def run_single_worker(case, requests, destination):
    """dp == 1 (e.g. one DGX Spark GPU): one replica in this process. Needs only vLLM, not the
    patched lm-eval DP adapter, so it also works with a stock lm-eval install."""
    import queue as queue_module
    results = queue_module.Queue()
    visible = [d for d in os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",") if d]
    devices = (visible or [str(i) for i in range(case["tp"])])[:case["tp"]]
    sampling_worker(case, None, requests, None, results, 1, 0, devices)
    _, result = results.get()
    if "error" in result:
        raise RuntimeError(result["error"])


def run_vllm_workers(case, requests, destination, worker=None, context="spawn"):
    """dp > 1: one vLLM replica per group of tp GPUs, each in its own process, splitting the
    requests round-robin. Needs only vLLM (no lm-eval DP adapter). Each replica saves its
    finished requests itself; a failed replica raises after the others finish."""
    import multiprocessing
    import queue as queue_module
    dp, tp = case["dp"], case["tp"]
    if dp == 1 and worker is None:
        return run_single_worker(case, requests, destination)
    visible = [d for d in os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",") if d]
    devices = visible or [str(i) for i in range(dp * tp)]
    if len(devices) < dp * tp:
        raise ValueError(f"dp={dp} x tp={tp} needs {dp * tp} GPUs, {len(devices)} visible")
    ctx = multiprocessing.get_context(context)
    results = ctx.Queue()
    processes = {}
    for rank in range(dp):
        process = ctx.Process(target=worker or sampling_worker,
                              args=(case, None, requests[rank::dp], None, results, dp, rank,
                                    devices[rank * tp:(rank + 1) * tp]))
        process.start()
        processes[rank] = process
    outcomes = {}
    while len(outcomes) < dp:
        try:
            rank, result = results.get(timeout=5)
            outcomes[rank] = result
        except queue_module.Empty:
            for rank, process in processes.items():
                if rank not in outcomes and not process.is_alive():
                    process.join(5)  # a result put just before exiting may still be in flight
                    try:
                        while True:
                            got_rank, result = results.get_nowait()
                            outcomes[got_rank] = result
                    except queue_module.Empty:
                        pass
                    if rank not in outcomes:
                        outcomes[rank] = dict(error=f"replica {rank} exited with code {process.exitcode}")
    for process in processes.values():
        process.join()
    errors = [f"replica {rank}: {result['error']}" for rank, result in sorted(outcomes.items())
              if "error" in result]
    if errors:
        raise RuntimeError("\n".join(errors))


def read_worker_rows(destination):
    """All saved samples, skipping a line cut off by a killed replica."""
    rows = []
    for path in sorted(destination.glob("worker-*.jsonl")):
        for line in path.read_text().splitlines():
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    return rows


def keep_finished_requests(destination, requests):
    """Resume support: keep only requests whose samples were all saved, in one file, and drop
    lines cut off by a killed job. Returns the set of finished request keys."""
    expected = {r["key"]: r["params"]["n"] for r in requests}
    rows, seen = defaultdict(list), set()
    for row in read_worker_rows(destination):
        if row["key"] in expected and (row["key"], row["sample"]) not in seen:
            seen.add((row["key"], row["sample"]))
            rows[row["key"]].append(row)
    finished = {key for key, samples in rows.items() if len(samples) == expected[key]}
    merged, target = destination / "worker-resumed.jsonl.tmp", destination / "worker-resumed.jsonl"
    merged.unlink(missing_ok=True)
    write_jsonl(merged, [row for key in sorted(finished) for row in rows[key]])
    os.replace(merged, target)  # a crash after this leaves duplicates, which the next resume drops
    for path in destination.glob("worker-*.jsonl"):
        if path != target:
            path.unlink()
    return finished


def generate(case, run_engine=None, tokenizer=None):
    """Generate all completions. Rerunning on an output folder without generation-complete.json
    resumes: finished requests are kept and only the rest are generated."""
    destination = Path(case["output"])
    if (destination / "generation-complete.json").exists():
        raise FileExistsError(f"{destination} already has a finished generation")
    resuming = (destination / "requests.jsonl").exists()
    destination.mkdir(parents=True, exist_ok=True)
    suite = load_suite(case.get("suite"))
    if resuming and json.loads((destination / "suite.json").read_text()) != json.loads(json.dumps(suite)):
        raise ValueError("The suite changed since this run started; use a new output folder")
    if tokenizer is None:
        from transformers import AutoTokenizer
        tokenizer = AutoTokenizer.from_pretrained(case["model"], trust_remote_code=True, local_files_only=True)
    requests = build_requests(case, suite, tokenizer)
    if resuming:
        if read_jsonl(destination / "requests.jsonl") != json.loads(json.dumps(requests)):
            raise ValueError("The requests changed since this run started (case, problems or tokenizer); "
                             "use a new output folder")
        finished = keep_finished_requests(destination, requests)
        print(f"resuming {destination}: {len(finished)} of {len(requests)} requests already done", flush=True)
    else:
        save(destination / "suite.json", suite)  # grade/report use this frozen copy
        write_jsonl(destination / "requests.jsonl", requests)
        finished = set()
    todo = [r for r in requests if r["key"] not in finished]
    status, error = "complete", None
    try:
        if todo:
            (run_engine or run_vllm_workers)(case, todo, destination)
    except Exception as exc:  # keep finished workers' rows; missing ones become infra losses
        status, error = "partial", f"{type(exc).__name__}: {exc}"
    rows = read_worker_rows(destination)
    ids = [(r["key"], r["sample"]) for r in rows]
    if len(ids) != len(set(ids)):
        raise ValueError("Duplicate completions")
    rows.sort(key=lambda r: (r["key"], r["sample"]))
    write_jsonl(destination / "generations.jsonl", rows)
    versions = {}
    try:
        import importlib.metadata
        for name in ("vllm", "torch", "transformers"):
            versions[name] = importlib.metadata.version(name)
    except Exception:
        pass
    save(destination / "generation-complete.json", dict(
        case=case, status=status, error=error, requests=len(requests),
        expected_completions=sum(r["params"]["n"] for r in requests), completions=len(rows),
        versions=versions, generations_sha256=sha(destination / "generations.jsonl"),
        requests_sha256=sha(destination / "requests.jsonl")))


# --------------------------------------------------------------------------
# graders
# --------------------------------------------------------------------------

def final_answer(text, think_end):
    """Grade only what follows the reasoning, when the model marks its end."""
    if think_end and think_end in text:
        return text.rsplit(think_end, 1)[1], True
    return text, False


def boxed_contents(text):
    """Official PolyMath extraction (spaces removed, balanced braces)."""
    text = text.replace(" ", "")
    results = []
    for match in re.finditer(r"boxed{", text):
        depth, i = 1, match.end()
        while i < len(text) and depth > 0:
            depth += {"{": 1, "}": -1}.get(text[i], 0)
            i += 1
        if depth == 0:
            results.append(text[match.end():i - 1])
    return results


_MATH_EQUAL = None


def math_equal(prediction, reference, timeout=10):
    global _MATH_EQUAL
    if _MATH_EQUAL is None:
        spec = importlib.util.spec_from_file_location("polymath_eval", POLYMATH_JUDGE)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        _MATH_EQUAL = module.math_equal

    def expired(*_):
        raise TimeoutError("math_equal timed out")
    previous = signal.signal(signal.SIGALRM, expired)
    signal.alarm(timeout)
    try:
        return bool(_MATH_EQUAL(prediction, reference))
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGALRM, previous)


def grade_math(problem, answer):
    spans = boxed_contents(answer)
    if not spans:
        return dict(correct=False, extracted=None)
    prediction = spans[0] if problem.get("extract") == "first" else spans[-1]
    return dict(correct=math_equal(prediction, problem["reference"]), extracted=prediction)


def extract_choice(text, n_options):
    valid = LETTERS[:n_options]
    for span in reversed(boxed_contents(text)):
        letter = re.sub(r"[()\[\].:$]", "", re.sub(r"\\text(?:bf)?\{(.*?)\}", r"\1", span)).strip()
        if len(letter) == 1 and letter in valid:
            return letter
    # Phrase is case-insensitive, the letter is not: "the answer is a number" is no choice.
    matches = re.findall(rf"(?i:answer is|answer:)\s*\(?([{valid}])\)?(?![A-Za-z])", text)
    return matches[-1] if matches else None


def grade_multiple_choice(problem, answer):
    choice = extract_choice(answer, problem["meta"]["n_options"])
    return dict(correct=choice == problem["reference"], extracted=choice)


def load_ifbench_registry(path):
    path = Path(path).resolve()
    sys.path.insert(0, str(path))
    from ifbench import instructions_registry
    if not Path(instructions_registry.__file__).resolve().is_relative_to(path):
        raise ValueError("Imported a different ifbench package than the configured checkout")
    return instructions_registry


def grade_ifbench(problem, answer, registry):
    """Prompt-level strict accuracy, mirroring IFBench evaluation_lib.test_instruction_following_strict."""
    reference = problem["reference"]
    follows = []
    for index, instruction_id in enumerate(reference["instruction_id_list"]):
        instruction = registry.INSTRUCTION_DICT[instruction_id](instruction_id)
        kwargs = {k: v for k, v in reference["kwargs"][index].items() if v is not None}
        instruction.build_description(**kwargs)
        args = instruction.get_instruction_args()
        if args and "prompt" in args:
            instruction.build_description(prompt=problem["prompt"])
        follows.append(bool(answer and answer.strip() and instruction.check_following(answer)))
    return dict(correct=all(follows), follows=follows)


def make_graders(case):
    graders = dict(math=grade_math, multiple_choice=grade_multiple_choice)
    if case.get("ifbench_path"):
        registry = load_ifbench_registry(case["ifbench_path"])
        graders["ifbench"] = lambda problem, answer: grade_ifbench(problem, answer, registry)
    return graders


# --------------------------------------------------------------------------
# grade
# --------------------------------------------------------------------------

def classify(problem, generation, graders, think_end):
    if generation is None:
        return dict(outcome="infra_missing", correct=None)
    base = dict(num_tokens=generation["num_tokens"], finish_reason=generation["finish_reason"])
    if generation["finish_reason"] == "length":
        return dict(base, outcome="truncated", correct=False)
    if generation["finish_reason"] != "stop":
        return dict(base, outcome="infra_" + str(generation["finish_reason"]), correct=None)
    answer, marked = final_answer(generation["text"], think_end)
    try:
        result = graders[problem["grader"]](problem, answer)
    except Exception as exc:  # a grader failure is never a zero
        return dict(base, outcome="infra_grader", correct=None, error=f"{type(exc).__name__}: {exc}")
    return {**base, **result, "outcome": "correct" if result["correct"] else "wrong", "think_end_seen": marked}


def grade(case, graders=None):
    root = Path(case["output"])
    receipt = json.loads((root / "generation-complete.json").read_text())
    if sha(root / "generations.jsonl") != receipt["generations_sha256"]:
        raise ValueError("Saved generations changed after generation")
    graders = graders or make_graders(case)
    requests = read_jsonl(root / "requests.jsonl")
    generations = {(g["key"], g["sample"]): g for g in read_jsonl(root / "generations.jsonl")}
    problems = {}
    for name in {r["benchmark"] for r in requests}:
        problems.update({p["key"]: p for p in read_jsonl(Path(case["problems"]) / f"{name}.jsonl")})
    missing = {p["grader"] for p in problems.values()} - set(graders)
    if missing:
        raise ValueError(f"No grader configured for {sorted(missing)} (IFBench needs ifbench_path)")
    think_end = case.get("think_end", "</think>")
    rows = []
    for request in requests:
        problem = problems[request["key"]]
        for sample in range(request["params"]["n"]):
            verdict = classify(problem, generations.get((request["key"], sample)), graders, think_end)
            rows.append(dict(key=request["key"], benchmark=request["benchmark"],
                             language=request["language"], sample=sample, **verdict))
    path = root / "grades.jsonl"
    path.unlink(missing_ok=True)
    write_jsonl(path, rows)
    save(root / "grades-complete.json", dict(rows=len(rows), generations_sha256=receipt["generations_sha256"],
                                             grades_sha256=sha(path), think_end=think_end))


# --------------------------------------------------------------------------
# report and compare
# --------------------------------------------------------------------------

def summarize(rows, budgets, infra_limit):
    expected = len(rows)
    scored = [r for r in rows if not r["outcome"].startswith("infra")]
    by_problem = defaultdict(list)
    for r in scored:
        by_problem[r["key"]].append(r)

    def per_problem(budget):
        return {key: statistics.mean(bool(r["correct"]) and (budget is None or r["num_tokens"] <= budget)
                                     for r in samples)
                for key, samples in sorted(by_problem.items())}

    def stats(values):
        values = list(values)
        if not values:
            return None, None
        error = statistics.stdev(values) / math.sqrt(len(values)) if len(values) > 1 else None
        return statistics.mean(values), error

    full = per_problem(None)
    value, error = stats(full.values())
    tokens = [r["num_tokens"] for r in scored]
    correct_tokens = [r["num_tokens"] for r in scored if r["correct"]]
    infra_rate = (expected - len(scored)) / expected if expected else 0.0
    summary = dict(
        accuracy=value, standard_error=error, problems=len(full), expected_completions=expected,
        scored_completions=len(scored),
        accuracy_at_budget={str(b): stats(per_problem(b).values())[0] for b in budgets},
        mean_output_tokens=statistics.mean(tokens) if tokens else None,
        median_output_tokens=statistics.median(tokens) if tokens else None,
        mean_tokens_when_correct=statistics.mean(correct_tokens) if correct_tokens else None,
        truncation_rate=sum(r["outcome"] == "truncated" for r in scored) / len(scored) if scored else None,
        infra_loss_rate=infra_rate, reportable=infra_rate <= infra_limit,
        per_problem={"full": full, **{str(b): per_problem(b) for b in budgets}})
    flags = []
    if not summary["reportable"]:
        flags.append(f"infra loss {infra_rate:.1%} exceeds {infra_limit:.0%}: not reportable")
    if value == 0:
        flags.append("score is exactly zero: review at least ten traces before reporting")
    follows = [f for r in scored for f in r.get("follows", [])]
    if follows:
        summary["instruction_level_accuracy"] = statistics.mean(follows)
    summary["flags"] = flags
    return summary


def report(case, include_heldout=False):
    root = Path(case["output"])
    suite = json.loads((root / "suite.json").read_text())
    rows = read_jsonl(root / "grades.jsonl")
    out = dict(model_name=case["model_name"], model=case["model"],
               chat_template_kwargs=case.get("chat_template_kwargs", {}),
               sampling=case.get("sampling", {}), limit=case.get("limit"), benchmarks={})
    for name in sorted({r["benchmark"] for r in rows}):
        spec = suite["benchmarks"][name]
        if spec["role"] == "heldout" and not include_heldout:
            continue
        budgets = [b for b in spec["budgets"] if b <= case.get("max_new_tokens", spec["max_new_tokens"])]
        mine = [r for r in rows if r["benchmark"] == name]
        entry = dict(role=spec["role"], samples=spec["samples"], **summarize(mine, budgets, spec["infra_loss_limit"]))
        languages = sorted({r["language"] for r in mine})
        if len(languages) > 1:
            entry["languages"] = {}
            for language in languages:
                part = summarize([r for r in mine if r["language"] == language], budgets, spec["infra_loss_limit"])
                part.pop("per_problem")
                entry["languages"][language] = part
        out["benchmarks"][name] = entry
    save(root / ("report-with-heldout.json" if include_heldout else "report.json"), out)
    print_report(out)
    return out


def print_report(out):
    print(f"\n{out['model_name']}" + (f"  (smoke run: first {out['limit']} problems per language and tier)" if out.get("limit") else ""))
    print(f"{'benchmark':<16}{'role':<9}{'acc':>7}{'±se':>7}{'trunc':>7}{'tokens':>8}  accuracy at budget")
    for name, b in out["benchmarks"].items():
        acc = "-" if b["accuracy"] is None else f"{b['accuracy']:.3f}"
        se = "-" if b["standard_error"] is None else f"{b['standard_error']:.3f}"
        trunc = "-" if b["truncation_rate"] is None else f"{b['truncation_rate']:.1%}"
        tokens = "-" if b["mean_output_tokens"] is None else f"{b['mean_output_tokens']:.0f}"
        curve = " ".join(f"{int(k)//1024}k:{v:.3f}" for k, v in b["accuracy_at_budget"].items() if v is not None)
        print(f"{name:<16}{b['role']:<9}{acc:>7}{se:>7}{trunc:>7}{tokens:>8}  {curve}")
        for flag in b["flags"]:
            print(f"{'':<16}! {flag}")


def paired_comparison(a, b, z=1.96):
    """Per-problem differences on the problems both models answered."""
    common = sorted(set(a) & set(b))
    if len(common) < 2:
        return None
    diffs = [a[k] - b[k] for k in common]
    mean = statistics.mean(diffs)
    paired = statistics.stdev(diffs) / math.sqrt(len(common))
    unpaired = math.hypot(statistics.stdev([a[k] for k in common]) / math.sqrt(len(common)),
                          statistics.stdev([b[k] for k in common]) / math.sqrt(len(common)))
    decisive = abs(mean) > z * paired
    return dict(problems=len(common), difference=mean, paired_standard_error=paired,
                unpaired_standard_error=unpaired, decisive=decisive,
                outcome=("a" if mean > 0 else "b") if decisive else "tie")


def compare(path_a, path_b, budget="full"):
    a, b = json.loads(Path(path_a).read_text()), json.loads(Path(path_b).read_text())
    print(f"\n{a['model_name']} (a) vs {b['model_name']} (b), budget {budget}")
    print(f"{'benchmark':<16}{'diff':>8}{'paired se':>11}{'unpaired se':>13}  result")
    results = {}
    for name in sorted(set(a["benchmarks"]) & set(b["benchmarks"])):
        result = paired_comparison(a["benchmarks"][name]["per_problem"][budget],
                                   b["benchmarks"][name]["per_problem"][budget])
        results[name] = result
        if result:
            print(f"{name:<16}{result['difference']:>+8.3f}{result['paired_standard_error']:>11.3f}"
                  f"{result['unpaired_standard_error']:>13.3f}  {result['outcome']}")
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("action", choices=["prepare", "generate", "grade", "report", "compare"])
    parser.add_argument("--case", type=Path)
    parser.add_argument("--out", type=Path, help="prepare: run directory")
    parser.add_argument("--suite", help="prepare: suite file or name, e.g. dev-quick (default: the full suite)")
    parser.add_argument("--benchmarks", help="prepare: comma-separated subset")
    parser.add_argument("--include-heldout", action="store_true")
    parser.add_argument("--budget", default="full", help="compare: 'full' or a budget such as 32768")
    parser.add_argument("reports", nargs="*", type=Path, help="compare: two report.json files")
    args = parser.parse_args()
    if args.action == "prepare":
        prepare(args.out, args.suite, args.benchmarks.split(",") if args.benchmarks else None)
    elif args.action == "compare":
        compare(*args.reports, budget=args.budget)
    else:
        case = load_case(args.case)
        if args.action == "generate":
            generate(case)
        elif args.action == "grade":
            if os.environ.get("CUDA_VISIBLE_DEVICES") not in (None, "", "-1"):
                raise ValueError("Grade in a CPU-only process")
            grade(case)
        else:
            report(case, include_heldout=args.include_heldout)


if __name__ == "__main__":
    main()
