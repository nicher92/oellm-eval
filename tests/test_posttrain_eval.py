"""CPU tests for oellm.posttrain_eval: no GPU, network or model weights needed."""
import json
import os
from pathlib import Path
import tempfile
import types
import unittest
from unittest import mock

from oellm import posttrain_eval as pe
from oellm.humaneval_sampling import read_jsonl, write_jsonl


class FakeTokenizer:
    chat_template = "fake"

    def apply_chat_template(self, messages, tokenize, add_generation_prompt, **kwargs):
        assert not tokenize and add_generation_prompt
        think = "<think>\n" if kwargs.get("enable_thinking", True) else ""
        return f"<|user|>{messages[0]['content']}<|assistant|>{think}"

    def encode(self, text, add_special_tokens):
        assert not add_special_tokens
        return [len(word) for word in text.split()]


def stub_registry():
    """IFBench-shaped registry: one keyword-count instruction, one prompt-repeat instruction."""
    class Keyword:
        def __init__(self, instruction_id):
            self.kwargs = {}

        def build_description(self, **kwargs):
            self.kwargs.update(kwargs)

        def get_instruction_args(self):
            return dict(self.kwargs)

        def check_following(self, response):
            return response.count(self.kwargs["keyword"]) >= self.kwargs["times"]

    class RepeatPrompt(Keyword):
        def get_instruction_args(self):
            return {"prompt": None}

        def check_following(self, response):
            return response.startswith(self.kwargs["prompt"])

    return types.SimpleNamespace(INSTRUCTION_DICT={"count:keyword": Keyword, "repeat:prompt": RepeatPrompt})


MATHARENA = [dict(problem_idx=1, problem="What is 1+1?", answer=2),
             dict(problem_idx=2, problem="What is 2+2?", answer=4)]
MMLU = [dict(question="Pick B", answer="B", answer_index=1, category="math", question_id_src=7,
             **{f"option_{j}": (["x", "y", "z"] + ["N/A"] * 7)[j] for j in range(10)})]
IFBENCH = [dict(key=5, prompt="Say moon twice.", instruction_id_list=["count:keyword"],
                kwargs=[dict(keyword="moon", times=2, unused=None)])]
GPQA = [{"Record ID": "rec1", "Question": " Which is a noble gas? ", "Correct Answer": "Neon",
         "Incorrect Answer 1": "Iron", "Incorrect Answer 2": "Oxygen", "Incorrect Answer 3": "Carbon"}]


def fake_loader(spec):
    def load(config, split):
        return {"matharena": MATHARENA, "mmlu_prox": MMLU, "ifbench": IFBENCH,
                "math500": [dict(unique_id="test/algebra/1.json", problem="Solve x+1=2.", answer="1")],
                "polymath": [dict(id=f"{split}-{config}-0", question="1+1?", answer="2")],
                "maime": [dict(id=0, question="Laske 1+1.", solution="2")],
                "gpqa": GPQA}[spec["source"]]
    return load


def many_rows_loader(spec):
    """40 parallel problems per language and tier, enough to take subsets from."""
    def load(config, split):
        if spec["source"] == "polymath":
            return [dict(id=f"{split}-{config}-{i}", question=f"q{i}", answer=str(i)) for i in range(40)]
        if spec["source"] == "mmlu_prox":
            return [dict(question=f"q{i}", answer="A", answer_index=0, category="x", question_id_src=i,
                         **{f"option_{j}": ("a" if j == 0 else "N/A") for j in range(10)}) for i in range(40)]
        if spec["source"] == "maime":
            return [dict(id=i, question=f"Laske {i}.", solution=str(i)) for i in range(30)]
        if spec["source"] == "gpqa":  # the Finnish set translates the English one: shared Record IDs
            return [{"Record ID": f"rec{i}", "Question": f"{spec['language']} q{i}", "Correct Answer": "a",
                     "Incorrect Answer 1": "b", "Incorrect Answer 2": "c", "Incorrect Answer 3": "d"}
                    for i in range(40)]
        return [dict(problem_idx=i, problem=f"p{i}", answer=str(i)) for i in range(30)] \
            if spec["source"] == "matharena" else \
            [dict(key=i, prompt=f"p{i}", instruction_id_list=[], kwargs=[]) for i in range(300)]
    return load



class GraderTests(unittest.TestCase):
    def test_reasoning_is_not_graded(self):
        answer, marked = pe.final_answer("try \\boxed{3} no wait</think>So \\boxed{4}", "</think>")
        self.assertTrue(marked)
        self.assertEqual(pe.boxed_contents(answer), ["4"])
        self.assertEqual(pe.final_answer("no marker \\boxed{1}", "</think>"), ("no marker \\boxed{1}", False))

    def test_math_uses_polymath_judge_and_extraction_policy(self):
        problem = dict(reference="0.5", extract="last")
        self.assertTrue(pe.grade_math(problem, "first \\boxed{1}, final \\boxed{\\frac{1}{2}}")["correct"])
        self.assertFalse(pe.grade_math(dict(problem, extract="first"), "\\boxed{1} then \\boxed{0.5}")["correct"])
        self.assertEqual(pe.grade_math(problem, "no box"), dict(correct=False, extracted=None))
        self.assertTrue(pe.grade_math(dict(reference="277", extract="last"), "\\boxed{277}")["correct"])

    def test_choice_extraction(self):
        self.assertEqual(pe.extract_choice("so \\boxed{B}", 4), "B")
        self.assertEqual(pe.extract_choice("\\boxed{\\text{(C)}}", 4), "C")
        self.assertEqual(pe.extract_choice("The answer is (D).", 4), "D")
        self.assertIsNone(pe.extract_choice("the answer is a number", 4))
        self.assertIsNone(pe.extract_choice("\\boxed{E}", 4))  # not an option of this question

    def test_ifbench_mirrors_strict_evaluation(self):
        registry = stub_registry()
        problem = dict(prompt="Repeat me.", reference=dict(
            instruction_id_list=["count:keyword", "repeat:prompt"],
            kwargs=[dict(keyword="moon", times=2, other=None), dict(prompt=None)]))
        self.assertEqual(pe.grade_ifbench(problem, "Repeat me. moon moon", registry),
                         dict(correct=True, follows=[True, True]))
        self.assertEqual(pe.grade_ifbench(problem, "moon", registry)["follows"], [False, False])
        self.assertFalse(pe.grade_ifbench(problem, "   ", registry)["correct"])


class PreparationTests(unittest.TestCase):
    def test_sources_normalize_with_unique_keys(self):
        suite = pe.load_suite()
        with tempfile.TemporaryDirectory() as tmp:
            pe.write_problems(Path(tmp) / "p", suite, list(suite["benchmarks"]), fake_loader, {})
            manifest = json.loads((Path(tmp) / "p" / "manifest.json").read_text())["benchmarks"]
            mc = read_jsonl(Path(tmp) / "p" / "mmlu_prox_lite.jsonl")
            poly = read_jsonl(Path(tmp) / "p" / "polymath.jsonl")
        self.assertEqual(manifest["aime_2026"]["rows"], 2)
        self.assertEqual(mc[0]["meta"]["n_options"], 3)  # trailing N/A slots removed
        self.assertEqual(mc[0]["reference"], "B")
        self.assertIn("C. z", mc[0]["prompt"])
        self.assertEqual(len(mc), 10)  # one row in each of ten languages
        self.assertEqual(len(poly), 12)  # six languages x two tiers
        german = next(p for p in poly if p["language"] == "de")
        self.assertTrue(german["prompt"].endswith(r"Antwort in $\boxed\{\}$."))

    def test_dev_quick_takes_fixed_parallel_subsets(self):
        suite = pe.load_suite("dev-quick")  # by name
        self.assertEqual(pe.suite_file("dev-quick").name, "posttrain-suite-dev-quick.yaml")
        self.assertTrue(all(spec["role"] != "heldout" for spec in suite["benchmarks"].values()))
        with tempfile.TemporaryDirectory() as tmp:
            for run in ("a", "b"):
                pe.write_problems(Path(tmp) / run, suite, list(suite["benchmarks"]), many_rows_loader, {})
            manifest = json.loads((Path(tmp) / "a" / "manifest.json").read_text())["benchmarks"]
            rows = {run: {n: read_jsonl(Path(tmp) / run / f"{n}.jsonl") for n in manifest} for run in "ab"}
        self.assertEqual({n: m["rows"] for n, m in manifest.items()},
                         dict(aime_2026_quick=10, polymath_medium_quick=30, maime_2026_fi_quick=10,
                              mmlu_prox_lite_quick=100, ifbench_quick=30, ifbench_nothink_quick=30,
                              gpqa_diamond_en_quick=10, gpqa_diamond_fi_quick=10))
        self.assertEqual(manifest["mmlu_prox_lite_quick"]["rows_available"], 400)
        self.assertEqual(manifest["mmlu_prox_lite_quick"]["subset"], dict(n=10, seed=0))
        # the same ten GPQA questions in English and Finnish
        self.assertEqual({r["id"] for r in rows["a"]["gpqa_diamond_en_quick"]},
                         {r["id"] for r in rows["a"]["gpqa_diamond_fi_quick"]})
        self.assertFalse(suite["benchmarks"]["ifbench_nothink_quick"]["thinking"])
        self.assertEqual(rows["a"], rows["b"])  # same questions on every run
        # parallel datasets: the same questions in every language
        picked = {}
        for r in rows["a"]["mmlu_prox_lite_quick"]:
            picked.setdefault(r["language"], set()).add(r["meta"]["parallel_id"])
        self.assertEqual(len({frozenset(v) for v in picked.values()}), 1)
        self.assertEqual(len(picked), 10)
        fi = rows["a"]["maime_2026_fi_quick"][0]
        self.assertEqual(fi["language"], "fi")
        self.assertTrue(fi["key"].startswith("maime_2026_fi_quick/fi-"))
        self.assertTrue(fi["prompt"].endswith(r"muotoon $\boxed{}$."))

    def test_subset_depends_on_seed_and_is_validated(self):
        rows = [pe.problem_row("b", dict(grader="math"), str(i), "en", "p", "1") for i in range(50)]
        a = pe.take_subset(rows, dict(n=5, seed=0))
        self.assertEqual(len(a), 5)
        self.assertNotEqual(a, pe.take_subset(rows, dict(n=5, seed=1)))
        self.assertEqual(pe.take_subset(rows, None), rows)
        with tempfile.TemporaryDirectory() as tmp:
            bad = Path(tmp) / "s.yaml"
            bad.write_text("version: 1\nbenchmarks:\n  x: {role: dev, source: math500, grader: math, "
                           "samples: 1, subset: {n: 0}}\n")
            with self.assertRaises(ValueError):
                pe.load_suite(bad)

    def test_post_trained_model_needs_its_own_template(self):
        with self.assertRaises(ValueError):
            pe.render_prompt(types.SimpleNamespace(chat_template=None), "hi", {})
        self.assertEqual(pe.render_prompt(FakeTokenizer(), "hi", {"enable_thinking": False}),
                         "<|user|>hi<|assistant|>")

    def test_greedy_with_many_samples_is_rejected(self):
        spec = dict(temperature=0.6, top_p=0.95, top_k=0, max_new_tokens=100, samples=4)
        with self.assertRaises(ValueError):
            pe.generation_settings(dict(context_length=1000, sampling=dict(temperature=0)), spec)
        with self.assertRaises(ValueError):
            pe.generation_settings(dict(context_length=100), spec)


def completion(key, sample, text, tokens, finish="stop"):
    return dict(key=key, sample=sample, text=text, num_tokens=tokens, finish_reason=finish,
                stop_reason=None, worker=0)


class EndToEndTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        root = Path(self.tmp.name)
        suite = pe.load_suite()
        pe.write_problems(root / "problems", suite, ["aime_2026", "ifbench", "hmmt_feb_2026"], fake_loader, {})
        self.case = dict(schema=1, model="unused", model_name="fake-9b", problems=str(root / "problems"),
                         output=str(root / "run"), context_length=70000, dp=1, tp=1,
                         benchmarks=["aime_2026", "ifbench"], chat_template_kwargs={"enable_thinking": True})

    def tearDown(self):
        self.tmp.cleanup()

    def run_pipeline(self, engine):
        pe.generate(self.case, run_engine=engine, tokenizer=FakeTokenizer())
        graders = dict(math=pe.grade_math, multiple_choice=pe.grade_multiple_choice,
                       ifbench=lambda p, a: pe.grade_ifbench(p, a, stub_registry()))
        pe.grade(self.case, graders=graders)
        return pe.report(self.case)

    def test_outcomes_budgets_and_infra_accounting(self):
        def engine(case, requests, destination):
            self.assertEqual([r["params"]["n"] for r in requests], [16, 16, 4])
            self.assertEqual(len({r["params"]["seed"] for r in requests}), 3)
            self.assertTrue(all(r["params"]["max_tokens"] == 65536 for r in requests))
            rows = []
            # aime_2026/1: 8 correct (4 short, 4 long), 4 wrong, 4 truncated.
            for s in range(16):
                if s < 8:
                    rows.append(completion("aime_2026/1", s, "x</think>\\boxed{2}", 5000 if s < 4 else 40000))
                elif s < 12:
                    rows.append(completion("aime_2026/1", s, "x</think>\\boxed{3}", 3000))
                else:
                    rows.append(completion("aime_2026/1", s, "x", 65536, "length"))
            # aime_2026/2: 15 correct, one completion missing (crashed worker).
            rows += [completion("aime_2026/2", s, "</think>\\boxed{4}", 10000) for s in range(15)]
            # ifbench/5: one follows, one fails, one aborted (infra), one thinks but answers in the trace only.
            rows += [completion("ifbench/5", 0, "plan</think>moon moon", 900),
                     completion("ifbench/5", 1, "plan</think>moon", 900),
                     completion("ifbench/5", 2, "", 10, "abort"),
                     completion("ifbench/5", 3, "moon moon</think>no", 900)]
            write_jsonl(Path(destination) / "worker-0.jsonl", rows)

        out = self.run_pipeline(engine)["benchmarks"]
        aime = out["aime_2026"]
        self.assertAlmostEqual(aime["accuracy"], (8 / 16 + 15 / 15) / 2)
        # At 8k only the four 5k-token answers count; problem 2's 10k answers do not.
        self.assertAlmostEqual(aime["accuracy_at_budget"]["8192"], (4 / 16 + 0) / 2)
        self.assertAlmostEqual(aime["accuracy_at_budget"]["16384"], (4 / 16 + 1) / 2)
        self.assertAlmostEqual(aime["accuracy_at_budget"]["32768"], (4 / 16 + 1) / 2)
        self.assertAlmostEqual(aime["accuracy_at_budget"]["65536"], aime["accuracy"])
        self.assertAlmostEqual(aime["truncation_rate"], 4 / 31)
        self.assertAlmostEqual(aime["infra_loss_rate"], 1 / 32)
        self.assertTrue(aime["reportable"])
        ifb = out["ifbench"]
        self.assertAlmostEqual(ifb["accuracy"], 1 / 3)  # the aborted completion is dropped, not zero
        self.assertAlmostEqual(ifb["infra_loss_rate"], 1 / 4)
        self.assertFalse(ifb["reportable"])
        self.assertTrue(any("not reportable" in f for f in ifb["flags"]))
        self.assertNotIn("hmmt_feb_2026", out)  # held-out not run unless asked for

    def test_crash_keeps_finished_work_and_counts_the_rest_as_infra(self):
        def engine(case, requests, destination):
            write_jsonl(Path(destination) / "worker-0.jsonl",
                        [completion("aime_2026/1", s, "</think>\\boxed{2}", 100) for s in range(16)])
            raise RuntimeError("vLLM DP rank 1 failed: CUDA out of memory")

        out = self.run_pipeline(engine)["benchmarks"]
        receipt = json.loads((Path(self.case["output"]) / "generation-complete.json").read_text())
        self.assertEqual(receipt["status"], "partial")
        self.assertEqual(out["aime_2026"]["accuracy"], 1.0)
        self.assertAlmostEqual(out["aime_2026"]["infra_loss_rate"], 0.5)
        self.assertFalse(out["aime_2026"]["reportable"])

    def test_grader_failure_is_infra_and_zero_score_is_flagged(self):
        def engine(case, requests, destination):
            write_jsonl(Path(destination) / "worker-0.jsonl",
                        [completion(r["key"], s, "</think>\\boxed{9}", 100)
                         for r in requests for s in range(r["params"]["n"])])
        pe.generate(self.case, run_engine=engine, tokenizer=FakeTokenizer())

        def broken(problem, answer):
            raise RuntimeError("judge unavailable")
        pe.grade(self.case, graders=dict(math=pe.grade_math, multiple_choice=pe.grade_multiple_choice,
                                         ifbench=broken))
        out = pe.report(self.case)["benchmarks"]
        self.assertEqual(out["ifbench"]["infra_loss_rate"], 1.0)
        self.assertEqual(out["aime_2026"]["accuracy"], 0.0)
        self.assertTrue(any("exactly zero" in f for f in out["aime_2026"]["flags"]))

    def test_heldout_needs_explicit_opt_in_and_limit_gives_smoke_runs(self):
        self.case.pop("benchmarks")
        suite = pe.load_suite()
        self.assertEqual(pe.selected_benchmarks(self.case, suite), ["aime_2026", "ifbench"])
        self.case.update(include_heldout=True, limit=1)
        seen = []

        def engine(case, requests, destination):
            seen.extend(r["key"] for r in requests)
            write_jsonl(Path(destination) / "worker-0.jsonl", [])
        pe.generate(self.case, run_engine=engine, tokenizer=FakeTokenizer())
        self.assertEqual(seen, ["aime_2026/1", "hmmt_feb_2026/1", "ifbench/5"])

    def test_changed_generations_are_refused(self):
        def engine(case, requests, destination):
            write_jsonl(Path(destination) / "worker-0.jsonl", [completion("aime_2026/1", 0, "x", 1)])
        pe.generate(self.case, run_engine=engine, tokenizer=FakeTokenizer())
        with (Path(self.case["output"]) / "generations.jsonl").open("a") as stream:
            stream.write("\n")
        with self.assertRaises(ValueError):
            pe.grade(self.case, graders={})


class ComparisonTests(unittest.TestCase):
    def test_pairing_removes_shared_problem_difficulty(self):
        # 200 problems: both models solve the easy 120, miss the hard 60, and
        # model a additionally solves 14 of the remaining 20 versus b's 6.
        a = {f"p{i}": float(i < 120 or 180 <= i < 194) for i in range(200)}
        b = {f"p{i}": float(i < 120 or 180 <= i < 186) for i in range(200)}
        result = pe.paired_comparison(a, b)
        self.assertAlmostEqual(result["difference"], 0.04)
        self.assertLess(result["paired_standard_error"], result["unpaired_standard_error"] / 2)
        self.assertEqual(result["outcome"], "a")
        # The same 4-point gap is a tie under Marin-style independent errors.
        self.assertLess(result["difference"], 1.96 * result["unpaired_standard_error"])


if __name__ == "__main__":
    unittest.main()


class SingleWorkerTests(unittest.TestCase):
    """dp == 1 runs one replica in-process."""

    def run_with(self, worker):
        import os
        original = pe.sampling_worker
        pe.sampling_worker = worker
        old_env = os.environ.get("CUDA_VISIBLE_DEVICES")
        os.environ["CUDA_VISIBLE_DEVICES"] = "3"
        try:
            pe.run_vllm_workers(dict(dp=1, tp=1), [dict(key="a")], Path("unused"))
        finally:
            pe.sampling_worker = original
            if old_env is None:
                os.environ.pop("CUDA_VISIBLE_DEVICES", None)
            else:
                os.environ["CUDA_VISIBLE_DEVICES"] = old_env

    def test_success_uses_visible_device_and_all_requests(self):
        seen = {}

        def worker(case, unused, requests, unused_lora, queue, dp, rank, devices):
            seen.update(requests=requests, dp=dp, rank=rank, devices=devices)
            queue.put((rank, dict(rows=1, requests=len(requests))))

        self.run_with(worker)
        self.assertEqual(seen, dict(requests=[dict(key="a")], dp=1, rank=0, devices=["3"]))

    def test_worker_error_is_raised(self):
        def worker(case, unused, requests, unused_lora, queue, dp, rank, devices):
            queue.put((rank, dict(error="Traceback: engine failed")))

        with self.assertRaisesRegex(RuntimeError, "engine failed"):
            self.run_with(worker)


class LimitTests(unittest.TestCase):
    def test_limit_applies_per_language(self):
        suite = {"defaults": {}, "benchmarks": {"multi": dict(
            role="dev", grader="multiple_choice", samples=1, temperature=0.6, top_p=0.95, top_k=0,
            max_new_tokens=100)}}
        with tempfile.TemporaryDirectory() as tmp:
            problems = Path(tmp)
            rows = [dict(key=f"multi/{lang}/{i}", language=lang, prompt=f"q {lang} {i}", reference="A")
                    for lang in ("cs", "de", "en") for i in range(4)]
            write_jsonl(problems / "multi.jsonl", rows)
            (problems / "manifest.json").write_text(json.dumps({"benchmarks": {"multi": {}}}))
            case = dict(problems=str(problems), limit=2, context_length=1000, benchmarks=["multi"])
            requests = pe.build_requests(case, suite, FakeTokenizer())
        self.assertEqual([r["key"] for r in requests],
                         ["multi/cs/0", "multi/cs/1", "multi/de/0", "multi/de/1", "multi/en/0", "multi/en/1"])

    def test_limit_also_applies_per_tier(self):
        suite = {"defaults": {}, "benchmarks": {"poly": dict(
            role="dev", grader="math", samples=1, temperature=0.6, top_p=0.95, top_k=0,
            max_new_tokens=100)}}
        with tempfile.TemporaryDirectory() as tmp:
            problems = Path(tmp)
            rows = [dict(key=f"poly/{lang}/{tier}/{i}", language=lang, prompt=f"q {lang} {tier} {i}",
                         reference="1", meta=dict(tier=tier))
                    for lang in ("de", "en") for tier in ("medium", "high") for i in range(3)]
            write_jsonl(problems / "poly.jsonl", rows)
            (problems / "manifest.json").write_text(json.dumps({"benchmarks": {"poly": {}}}))
            case = dict(problems=str(problems), limit=1, context_length=1000, benchmarks=["poly"])
            requests = pe.build_requests(case, suite, FakeTokenizer())
        self.assertEqual([r["key"] for r in requests],
                         ["poly/de/medium/0", "poly/de/high/0", "poly/en/medium/0", "poly/en/high/0"])


class Killed(BaseException):
    """Stands in for Slurm's time limit: not an Exception, so generate() does not catch it."""


class ResumeTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        root = Path(self.tmp.name)
        pe.write_problems(root / "problems", pe.load_suite(), ["aime_2026", "ifbench"], fake_loader, {})
        self.case = dict(schema=1, model="unused", model_name="fake-9b", problems=str(root / "problems"),
                         output=str(root / "run"), context_length=70000, dp=1, tp=1,
                         benchmarks=["aime_2026", "ifbench"], chat_template_kwargs={"enable_thinking": True})

    def tearDown(self):
        self.tmp.cleanup()

    def test_killed_run_resumes_with_only_the_unfinished_requests(self):
        def first(case, requests, destination):
            with (Path(destination) / "worker-0.jsonl").open("a") as stream:
                for s in range(16):
                    stream.write(json.dumps(completion("aime_2026/1", s, "</think>\\boxed{2}", 100)) + "\n")
                for s in range(5):  # a request killed halfway: must be regenerated whole
                    stream.write(json.dumps(completion("aime_2026/2", s, "</think>\\boxed{4}", 100)) + "\n")
                stream.write('{"key": "aime_2026/2", "sam')  # line cut off by the kill
            raise Killed()

        with self.assertRaises(Killed):
            pe.generate(self.case, run_engine=first, tokenizer=FakeTokenizer())
        run = Path(self.case["output"])
        self.assertFalse((run / "generation-complete.json").exists())

        seen = []

        def second(case, requests, destination):
            seen.extend(r["key"] for r in requests)
            rows = [completion(r["key"], s, "</think>\\boxed{4}", 100)
                    for r in requests for s in range(r["params"]["n"])]
            write_jsonl(Path(destination) / "worker-0.jsonl", rows)

        pe.generate(self.case, run_engine=second, tokenizer=FakeTokenizer())
        self.assertEqual(seen, ["aime_2026/2", "ifbench/5"])
        receipt = json.loads((run / "generation-complete.json").read_text())
        self.assertEqual((receipt["status"], receipt["completions"]), ("complete", 16 + 16 + 4))
        with self.assertRaises(FileExistsError):
            pe.generate(self.case, run_engine=second, tokenizer=FakeTokenizer())

    def test_resume_refuses_changed_requests(self):
        def killed(case, requests, destination):
            raise Killed()

        with self.assertRaises(Killed):
            pe.generate(self.case, run_engine=killed, tokenizer=FakeTokenizer())
        self.case["sampling"] = {"temperature": 1.0}
        with self.assertRaisesRegex(ValueError, "requests changed"):
            pe.generate(self.case, run_engine=killed, tokenizer=FakeTokenizer())


class FinishedOutputsTests(unittest.TestCase):
    def test_step_loop_yields_requests_as_they_finish(self):
        class Output:
            def __init__(self, request_id, finished):
                self.request_id, self.finished = request_id, finished

        class StepEngine:
            def __init__(self):
                self.added, self.steps = [], [[Output("1", True), Output("0", False)], [Output("0", True)]]

            def add_request(self, request_id, prompt, params):
                self.added.append((request_id, prompt, params.output_kind))

            def has_unfinished_requests(self):
                return bool(self.steps)

            def step(self):
                return self.steps.pop(0)

        class Params:
            output_kind = None

        class Engine:
            llm_engine = StepEngine()

        engine = Engine()
        done = [index for index, _ in pe.finished_outputs(engine, ["p0", "p1"], [Params(), Params()],
                                                           final_only="FINAL")]
        self.assertEqual(done, [1, 0])
        self.assertEqual(engine.llm_engine.added, [("0", "p0", "FINAL"), ("1", "p1", "FINAL")])

    def test_falls_back_to_generate_without_a_step_api(self):
        class Engine:
            def generate(self, prompts, params):
                return ["a", "b"]

        self.assertEqual(list(pe.finished_outputs(Engine(), ["p0", "p1"], [None, None])), [(0, "a"), (1, "b")])


def fake_replica(case, unused, requests, unused_lora, queue, dp, rank, devices):
    rows = [dict(key=r["key"], sample=s, text=f"gpu {','.join(devices)}", num_tokens=1,
                 finish_reason="stop", stop_reason=None, worker=rank)
            for r in requests for s in range(r["params"]["n"])]
    with (Path(case["output"]) / f"worker-{rank}.jsonl").open("a") as stream:
        stream.write("".join(json.dumps(row) + "\n" for row in rows))
    queue.put((rank, dict(rows=len(rows), requests=len(requests))))


def dying_replica(case, unused, requests, unused_lora, queue, dp, rank, devices):
    if rank == 1:
        os._exit(3)  # killed without reporting, like an OOM-killed process
    fake_replica(case, unused, requests, unused_lora, queue, dp, rank, devices)


class DataParallelTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.case = dict(output=self.tmp.name, dp=2, tp=2)
        self.requests = [dict(key=f"b/{i}", params=dict(n=2)) for i in range(5)]

    def tearDown(self):
        self.tmp.cleanup()

    def test_replicas_split_requests_and_gpus(self):
        with mock.patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES": "4,5,6,7"}):
            pe.run_vllm_workers(self.case, self.requests, Path(self.tmp.name), worker=fake_replica, context="fork")
        rows = [json.loads(l) for p in sorted(Path(self.tmp.name).glob("worker-*.jsonl"))
                for l in p.read_text().splitlines()]
        self.assertEqual(sorted({(r["key"], r["text"]) for r in rows}),
                         [("b/0", "gpu 4,5"), ("b/1", "gpu 6,7"), ("b/2", "gpu 4,5"), ("b/3", "gpu 6,7"), ("b/4", "gpu 4,5")])

    def test_a_dead_replica_is_reported(self):
        with mock.patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES": "0,1,2,3"}):
            with self.assertRaisesRegex(RuntimeError, "replica 1 exited with code 3"):
                pe.run_vllm_workers(self.case, self.requests, Path(self.tmp.name), worker=dying_replica, context="fork")
        self.assertTrue((Path(self.tmp.name) / "worker-0.jsonl").exists())

    def test_too_few_gpus(self):
        with mock.patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES": "0,1"}):
            with self.assertRaisesRegex(ValueError, "needs 4 GPUs"):
                pe.run_vllm_workers(self.case, self.requests, Path(self.tmp.name), worker=fake_replica, context="fork")


class SuiteRegistryTests(unittest.TestCase):
    def test_benchmark_names_are_unique_across_suite_files(self):
        names = [n for path in pe.suite_files() for n in pe.load_suite(path)["benchmarks"]]
        self.assertGreaterEqual(len(pe.suite_files()), 2)
        self.assertEqual(len(names), len(set(names)))
        self.assertEqual(pe.suite_for_benchmark("aime_2026").name, "posttrain-suite.yaml")
        self.assertEqual(pe.suite_for_benchmark("aime_2026_quick").name, "posttrain-suite-dev-quick.yaml")
        with self.assertRaises(ValueError):
            pe.suite_for_benchmark("no_such_benchmark")

    def test_policy_v1_scope_of_the_full_suite(self):
        specs = pe.load_suite()["benchmarks"]
        self.assertEqual(specs["polymath"]["samples"], 2)
        self.assertEqual(specs["maime_2025"]["languages"], ["cs", "da", "de", "fi", "sk", "sv"])
        self.assertEqual(specs["maime_2026"]["languages"], ["da", "fi"])
        self.assertEqual([specs[n]["thinking"] for n in ("ifbench", "ifbench_nothink")], [True, False])
        self.assertEqual({specs[n]["language"] for n in ("gpqa_diamond_en", "gpqa_diamond_fi")}, {"en", "fi"})

    def test_prepare_for_schedule_writes_one_folder_per_suite(self):
        with tempfile.TemporaryDirectory() as tmp, \
                mock.patch.object(pe, "prepare") as prepare:
            pe.prepare_for_schedule(tmp, ["aime_2026", "ifbench_quick", "aime_2026", "polymath"])
        calls = {Path(c.args[0]).name: c.args[2] for c in prepare.call_args_list}
        self.assertEqual(calls, {"posttrain-suite": ["aime_2026", "polymath"],
                                 "posttrain-suite-dev-quick": ["ifbench_quick"]})
        self.assertEqual(pe.problems_dir("/r", "ifbench_quick"), Path("/r/posttrain-suite-dev-quick/problems"))


class GpqaTests(unittest.TestCase):
    def test_prompt_and_answer_order_match_the_lighteval_task(self):
        spec = dict(pe.load_suite()["benchmarks"]["gpqa_diamond_en"])
        (row,) = pe.problems_from_source("gpqa_diamond_en", spec, fake_loader(spec))
        choices, gold = pe.gpqa_choices(GPQA[0])
        self.assertEqual(choices[gold], "Neon")
        self.assertEqual(row["reference"], "ABCD"[gold])
        self.assertEqual(row["id"], "rec1")
        self.assertTrue(row["prompt"].startswith(pe.GPQA_INSTRUCTION["en"] + "\n\nWhich is a noble gas?\n\nA) "))
        self.assertEqual(pe.gpqa_choices(GPQA[0]), (choices, gold))  # stable across runs

    def test_finnish_answer_line(self):
        self.assertEqual(pe.extract_choice("Pohdintaa...\nVastaus: C", 4), "C")
        self.assertEqual(pe.extract_choice("Reasoning.\nAnswer: B", 4), "B")


class ThinkingTests(unittest.TestCase):
    def requests_for(self, tokenizer, thinking):
        suite = {"defaults": {}, "benchmarks": {"b": dict(
            role="dev", grader="math", samples=1, temperature=0.6, top_p=0.95, top_k=0,
            max_new_tokens=100, thinking=thinking)}}
        with tempfile.TemporaryDirectory() as tmp:
            write_jsonl(Path(tmp) / "b.jsonl", [dict(key="b/1", language="en", prompt="q", reference="1")])
            (Path(tmp) / "manifest.json").write_text(json.dumps({"benchmarks": {"b": {}}}))
            case = dict(problems=tmp, context_length=1000, benchmarks=["b"],
                        chat_template_kwargs={"enable_thinking": True})
            return pe.build_requests(case, suite, tokenizer)

    def test_benchmark_sets_the_mode(self):
        on, off = self.requests_for(FakeTokenizer(), True), self.requests_for(FakeTokenizer(), False)
        self.assertNotEqual(on[0]["prompt_sha256"], off[0]["prompt_sha256"])

    def test_template_without_a_switch_is_refused(self):
        class NoSwitch(FakeTokenizer):
            def apply_chat_template(self, messages, tokenize, add_generation_prompt, **kwargs):
                return f"<|user|>{messages[0]['content']}<|assistant|>"
        self.requests_for(NoSwitch(), True)
        with self.assertRaisesRegex(ValueError, "ignores enable_thinking"):
            self.requests_for(NoSwitch(), False)


class RunTests(unittest.TestCase):
    """`run`: what one row of a schedule job executes."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        suite_path = pe.suite_for_benchmark("aime_2026_quick")
        pe.write_problems(self.root / "problems" / suite_path.stem / "problems", pe.load_suite(suite_path),
                          ["aime_2026_quick"], fake_loader, {})

    def tearDown(self):
        self.tmp.cleanup()

    def run_with(self, engine, **options):
        return pe.run_benchmark("org/model-9b", "aime_2026_quick", self.root / "problems", self.root / "runs",
                                model_args="dtype=bfloat16,tensor_parallel_size=1,data_parallel_size=1,"
                                           "data_parallel_backend=mp,gpu_memory_utilization=0.8",
                                run_engine=engine, tokenizer=FakeTokenizer(), **options)

    def test_generates_grades_and_reports(self):
        def engine(case, requests, destination):
            self.assertEqual(case["context_length"], 16384 + pe.PROMPT_ALLOWANCE)
            self.assertEqual((case["dp"], case["tp"], case["gpu_memory_utilization"]), (1, 1, 0.8))
            write_jsonl(Path(destination) / "worker-0.jsonl",
                        [completion(r["key"], 0, "</think>\\boxed{2}", 100) for r in requests])
        out = self.run_with(engine)
        run = self.root / "runs" / "org--model-9b" / "aime_2026_quick"
        report = json.loads((run / "report.json").read_text())
        self.assertEqual(report["schema"], pe.REPORT_SCHEMA)
        self.assertEqual(report["model_name"], "org/model-9b")
        self.assertEqual(list(out["benchmarks"]), ["aime_2026_quick"])
        self.assertTrue(out["benchmarks"]["aime_2026_quick"]["thinking"])

    def test_partial_generation_writes_no_report_and_resumes(self):
        def dies(case, requests, destination):
            write_jsonl(Path(destination) / "worker-0.jsonl",
                        [completion(requests[0]["key"], 0, "</think>\\boxed{2}", 100)])
            raise RuntimeError("time limit")
        with self.assertRaisesRegex(RuntimeError, "rerun to resume"):
            self.run_with(dies)
        run = self.root / "runs" / "org--model-9b" / "aime_2026_quick"
        self.assertFalse((run / "report.json").exists())
        seen = []

        def finishes(case, requests, destination):
            seen.extend(r["key"] for r in requests)
            write_jsonl(Path(destination) / "worker-1.jsonl",
                        [completion(r["key"], 0, "</think>\\boxed{4}", 100) for r in requests])
        self.run_with(finishes)
        self.assertEqual(len(seen), 1)  # only the unfinished request
        self.assertTrue((run / "report.json").exists())
        self.run_with(lambda *a: self.fail("a finished generation is not repeated"))

    def test_model_args(self):
        self.assertEqual(pe.parse_model_args(""), dict(dp=1, tp=1))
        self.assertEqual(pe.parse_model_args("data_parallel_size=4,max_num_seqs=32"),
                         dict(dp=4, tp=1, max_num_seqs=32))
        for bad in ("dtype=float16", "enforce_eager=True"):
            with self.assertRaises(ValueError):
                pe.parse_model_args(bad)
        with self.assertRaises(ValueError):
            pe.run_benchmark("org/model,revision=abc", "aime_2026_quick", "/p", "/o")
