"""Check that posttrain_eval's IFBench grader reproduces IFBench's own strict scoring.

IFBench ships responses with official strict verdicts (eval/eval_results_strict.jsonl).
That file predates some later fixes to IFBench's checkers, so the reference is IFBench's
own scorer (evaluation_lib.test_instruction_following_strict) run on the same responses
with the checkout's current code; the official file is compared for information only.
Our grader must agree with IFBench's scorer on every prompt. Run once per IFBench
checkout, in the CPU grading environment (NLTK data must be available, see the docs):

    python scripts/check_ifbench_parity.py /path/to/IFBench
"""
import json
from pathlib import Path
import sys

from oellm.posttrain_eval import grade_ifbench, load_ifbench_registry


def read(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def main(checkout):
    checkout = Path(checkout)
    registry = load_ifbench_registry(checkout)
    sys.path.insert(0, str(checkout))
    import evaluation_lib  # IFBench's own scorer, from the same checkout
    # The official file was produced from a slightly different copy of the prompts (some
    # carry trailing whitespace, one is a longer variant): match on the stripped prompt and
    # skip rows that don't correspond to the current input file.
    inputs = {row["prompt"].strip(): row for row in read(checkout / "data" / "IFBench_test.jsonl")}
    official = read(checkout / "eval" / "eval_results_strict.jsonl")
    mismatches, stale, skipped, checked = 0, 0, [], 0
    for expected in official:
        row = inputs.get(expected["prompt"].strip())
        if row is None or row["instruction_id_list"] != expected["instruction_id_list"]:
            skipped.append(expected["prompt"][:60])
            continue
        checked += 1
        response = expected["response"]
        example = evaluation_lib.InputExample(key=row["key"], instruction_id_list=row["instruction_id_list"],
                                              prompt=row["prompt"], kwargs=row["kwargs"])
        reference = evaluation_lib.test_instruction_following_strict(
            example, {row["prompt"]: response}).follow_instruction_list
        problem = dict(prompt=row["prompt"], reference=dict(instruction_id_list=row["instruction_id_list"],
                                                            kwargs=row["kwargs"]))
        ours = grade_ifbench(problem, response, registry)["follows"]
        if ours != reference:
            mismatches += 1
            print("MISMATCH with IFBench's scorer:", row["key"], row["instruction_id_list"], ours, reference)
        if reference != expected["follow_instruction_list"]:
            stale += 1
    print(f"{checked} prompts checked: {mismatches} mismatches with IFBench's own scorer (must be 0); "
          f"IFBench's current scorer differs from its official results file on {stale} (informational)")
    if skipped:
        print(f"skipped {len(skipped)} official rows without a matching input prompt: {skipped}")
    sys.exit(1 if mismatches else 0)


if __name__ == "__main__":
    main(sys.argv[1])
