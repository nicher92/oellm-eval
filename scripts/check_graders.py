#!/usr/bin/env python3
"""Run the grader test cases (tests/grader_cases.yaml) through the real posttrain_eval graders.

  python scripts/check_graders.py                 # table per category + every failure; exit 1 if any fail
  python scripts/check_graders.py --json out.json # also write per-case results

A failure means the grader disagrees with the verdict a careful human would give. Two kinds:
  false negative  correct answer graded wrong (scores too low; mostly noise between checkpoints)
  false positive  wrong answer graded correct (scores too high; can reward a bad habit)
"""
import argparse, json, sys
from collections import defaultdict
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from oellm import posttrain_eval as pe  # noqa: E402

CASES = Path(__file__).resolve().parents[1] / "tests" / "grader_cases.yaml"


def math_verify(gold, answer):
    """Hugging Face Math-Verify with its defaults: gold parsed as LaTeX, answer extracted from the text."""
    from math_verify import LatexExtractionConfig, parse, verify
    g = parse(f"${gold}$", extraction_config=[LatexExtractionConfig()])
    p = parse(answer)
    return bool(g and p and verify(g, p)), str(p[1] if len(p) > 1 else p[0]) if p else None


def verifyit_grade(case, answer):
    """Marin's verifyit (lib/verifyit in marin-community/marin), with its pinned math stack."""
    from verifyit.modes.grade_math import grade_math_text_candidate, validate_math
    from verifyit.modes.grade_mcq import grade_mcq_candidate
    from verifyit.spec import MathSpec, MathType, McqSpec
    if case["grader"] == "math":
        spec = MathSpec(expected=case["gold"], math_type=MathType(case.get("math_type", "scalar")))
        validate_math(spec)  # raises on a gold it would reject as invalid_reference
        reward = grade_math_text_candidate(spec, answer)
    else:
        reward = grade_mcq_candidate(McqSpec(expected=case["gold"], options=case["n_options"]), answer)
    if reward.status != "scored":
        raise RuntimeError(f"{reward.status}: {reward.detail}")
    return reward.reward == 1.0, reward.detail.get("extracted")


def run_case(case, engine):
    answer = case["output"]
    if case.get("think"):
        answer, _ = pe.final_answer(answer, "</think>")
    if engine == "verifyit":
        return verifyit_grade(case, answer)
    if case["grader"] == "math" and engine == "math-verify":
        return math_verify(case["gold"], answer)
    if case["grader"] == "math":
        result = pe.grade_math({"reference": case["gold"]}, answer)
    elif case["grader"] == "multiple_choice":
        result = pe.grade_multiple_choice({"reference": case["gold"], "meta": {"n_options": case["n_options"]}}, answer)
    else:
        raise ValueError(f"unknown grader {case['grader']}")
    return result["correct"], result.get("extracted")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cases", default=str(CASES))
    ap.add_argument("--json", help="write per-case results here")
    ap.add_argument("--engine", choices=["ours", "math-verify", "verifyit"], default="ours",
                    help="grader to test: ours (PolyMath math_equal), Hugging Face Math-Verify, or Marin's verifyit")
    a = ap.parse_args()

    cases = yaml.safe_load(Path(a.cases).read_text())
    if a.engine == "math-verify":  # Math-Verify has no multiple-choice grader of ours to compare
        cases = [c for c in cases if c["grader"] == "math"]
    results, by_cat = [], defaultdict(lambda: [0, 0])
    for case in cases:
        try:
            got, extracted = run_case(case, a.engine)
            error = None
        except Exception as exc:  # a crash is a failure of the grader too
            got, extracted, error = None, None, f"{type(exc).__name__}: {exc}"
        ok = got == case["expected"]
        kind = "" if ok else ("crash" if error else "false negative" if case["expected"] else "false positive")
        results.append(dict(case, got=got, extracted=extracted, ok=ok, kind=kind, error=error))
        by_cat[case["category"]][0] += ok
        by_cat[case["category"]][1] += 1

    n_ok = sum(r["ok"] for r in results)
    print(f"Grader agreement ({a.engine}): {n_ok}/{len(results)} cases ({100 * n_ok / len(results):.0f}%)\n")
    print("| category | agree | cases |\n|---|---|---|")
    for cat, (ok, n) in by_cat.items():
        print(f"| {cat} | {ok} | {n} |")
    failures = [r for r in results if not r["ok"]]
    if failures:
        print("\nFailures:\n\n| id | kind | output | gold | extracted | note |\n|---|---|---|---|---|---|")
        for r in failures:
            cell = lambda s: str(s).replace("|", "\\|")
            print(f"| {r['id']} | {r['kind']} | `{cell(r['output'])}` | `{cell(r['gold'])}` | "
                  f"`{cell(r['extracted'])}` | {cell(r.get('note') or r['error'] or '')} |")
    if a.json:
        Path(a.json).write_text(json.dumps(results, indent=1, ensure_ascii=False))
    sys.exit(1 if failures else 0)


if __name__ == "__main__":
    main()
