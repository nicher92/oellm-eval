"""posttrain benchmarks through `oellm-eval schedule` and `collect`: the rendered job script
runs with a fake Python that writes the report where a real run would."""
import json
import subprocess
import sys
from pathlib import Path
from unittest import mock

import pandas as pd
import pytest
from test_vllm_schedule import render

from oellm import posttrain_eval as pe
from oellm.main import collect_results


def fake_posttrain_python(bindir):
    """Records argv like the other fakes; a posttrain run also writes its report.json."""
    script = f'''#!/bin/bash
printf "%s\\n" "$CUDA_VISIBLE_DEVICES" "$@" >> "$RECORD"
printf "PYTHONPATH=%s\\n" "${{PYTHONPATH:-}}" >> "$RECORD"
if [ "$2" = oellm.posttrain_eval ]; then
    shift 3
    while [ $# -gt 0 ]; do
        case "$1" in --model) m="$2";; --benchmark) b="$2";; --output-root) o="$2";; --limit) l="$2";; esac
        shift 2
    done
    {sys.executable} -c "import sys; from oellm.posttrain_eval import run_output_dir as d; \\
p = d(sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4] or None); p.mkdir(parents=True, exist_ok=True); \\
(p / 'report.json').write_text('{{}}')" "$o" "$m" "$b" "${{l:-}}"
fi
'''
    (bindir / "python").write_text(script)


@pytest.fixture
def scheduled(tmp_path, monkeypatch):
    def schedule(**options):
        with mock.patch.object(pe, "prepare_for_schedule") as prepare:
            script = render(tmp_path, monkeypatch, suite="posttrain",
                            tasks=("aime_2026_quick", "ifbench_nothink_quick"), **options)
        fake_posttrain_python(tmp_path / "bin")
        return script, prepare
    return schedule


def test_schedule_prepares_problems_and_runs_each_benchmark(tmp_path, scheduled):
    # queue_limit=1: both rows in array task 0, the one the test runs
    script, prepare = scheduled(model_backend="vllm", model_args="gpu_memory_utilization=0.8", limit=2,
                                queue_limit=1)
    root, names = prepare.call_args.args
    assert Path(root).name == "posttrain-problems" and sorted(names) == ["aime_2026_quick", "ifbench_nothink_quick"]
    assert "#SBATCH --time=23:59:00" in script.read_text()
    subprocess.run(["bash", "-n", str(script)], check=True)
    result = subprocess.run(["bash", str(script)], capture_output=True, text=True)
    assert result.returncode == 0, result.stdout + result.stderr
    argv = (tmp_path / "argv").read_text().splitlines()
    calls = [argv[i + 1] for i, a in enumerate(argv) if a == "--benchmark"]
    assert sorted(calls) == ["aime_2026_quick", "ifbench_nothink_quick"]  # one call per benchmark
    model_args = argv[argv.index("--model-args") + 1]
    assert "gpu_memory_utilization=0.8" in model_args and "data_parallel_size=1" in model_args
    assert argv[argv.index("--problems-root") + 1] == str(root)
    assert argv[argv.index("--limit") + 1] == "2"
    checkout = str(Path(pe.__file__).resolve().parent.parent)
    assert f"PYTHONPATH={checkout}" in argv  # jobs run this checkout's posttrain_eval
    runs = tmp_path / "output" / "posttrain-runs" / "model--with--spaces"
    assert sorted(p.name for p in runs.iterdir()) == ["aime_2026_quick-limit2", "ifbench_nothink_quick-limit2"]


def test_a_run_without_a_report_fails_the_job(tmp_path, scheduled):
    script, _ = scheduled(model_backend="vllm")
    (tmp_path / "bin" / "python").write_text('#!/bin/bash\nexit 0\n')  # exits 0, writes nothing
    result = subprocess.run(["bash", str(script)], capture_output=True, text=True)
    assert result.returncode == 1
    assert "wrote no result" in result.stdout


def test_posttrain_needs_the_vllm_backend(tmp_path, monkeypatch):
    with mock.patch.object(pe, "prepare_for_schedule"), pytest.raises(ValueError, match="model_backend vllm"):
        render(tmp_path, monkeypatch, suite="posttrain", tasks=("aime_2026_quick",))


def test_collect_reads_posttrain_reports(tmp_path):
    results = tmp_path / "results"
    run = results / "2026-12-21-12-00-00"
    run.mkdir(parents=True)
    pd.DataFrame([dict(model_path="org/model-9b", task_path=t, n_shot=0, eval_suite="posttrain")
                  for t in ("aime_2026_quick", "ifbench_quick")]).to_csv(run / "jobs.csv", index=False)
    report = results / "posttrain-runs" / "org--model-9b" / "aime_2026_quick" / "report.json"
    report.parent.mkdir(parents=True)
    report.write_text(json.dumps(dict(schema=pe.REPORT_SCHEMA, model_name="org/model-9b", benchmarks=dict(
        aime_2026_quick=dict(accuracy=0.4, reportable=True, flags=[])))))
    # what else a run folder holds is not a result
    (report.parent / "case.json").write_text(json.dumps(dict(model="org/model-9b", model_name="org/model-9b")))
    out = tmp_path / "out.csv"
    collect_results(str(results), str(out), check=True)
    table = pd.read_csv(out)
    assert table[["task", "metric_name", "performance"]].values.tolist() == [["aime_2026_quick", "accuracy", 0.4]]
    missing = pd.read_csv(tmp_path / "out_missing.csv")
    assert missing["task_path"].tolist() == ["ifbench_quick"]


def test_every_posttrain_task_in_the_task_groups_has_a_suite():
    from oellm.task_groups import _expand_task_groups, get_all_task_group_names
    names = {r.task for r in _expand_task_groups(get_all_task_group_names()) if r.suite == "posttrain"}
    assert names, "no posttrain task groups"
    for name in names:
        pe.suite_for_benchmark(name)  # raises unless exactly one suite file defines it
    quick = {r.task for r in _expand_task_groups(["posttrain-dev-quick"])}
    assert quick == set(pe.load_suite("dev-quick")["benchmarks"])  # the group is the whole quick suite
