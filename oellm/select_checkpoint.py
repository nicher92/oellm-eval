"""Pick the best checkpoint with a paired round-robin tournament.

    python -m oellm.select_checkpoint selection.yaml

selection.yaml:

    slots:                      # each slot is one equal-weight check
      competition_math: [aime_2025, aime_2026, hmmt_feb_2025]   # pooled
      instruction_following: [ifbench]
    candidates:                 # report.json files in posttrain_eval format
      ckpt-1000: [runs/ckpt-1000/report.json, runs/ckpt-1000/retention.json]
      ckpt-2000: [runs/ckpt-2000/report.json, runs/ckpt-2000/retention.json]

Per pair and slot: win 1, tie 0.5, loss 0 (paired test, 1.96 x SE). Score = mean
over slots and opponents. Candidates missing a benchmark are excluded. Ties are
broken by fewer mean output tokens. Retention slots need no base: comparing two
candidates' drops from the same base is the same as comparing their scores directly.
"""
import itertools
import json
from pathlib import Path
import statistics
import sys

import yaml

from oellm.posttrain_eval import paired_comparison


def load(paths):
    """Merge report files into {benchmark: {question: score}} and mean output tokens."""
    scores, tokens = {}, []
    for path in paths:
        for name, entry in json.loads(Path(path).read_text())["benchmarks"].items():
            scores[name] = {f"{name}/{k}": v for k, v in entry["per_problem"]["full"].items()}
            if entry.get("mean_output_tokens") is not None:
                tokens.append(entry["mean_output_tokens"])
    return scores, statistics.mean(tokens) if tokens else float("inf")


def select(config):
    slots, results, excluded = config["slots"], {}, {}
    for name, paths in config["candidates"].items():
        scores, tokens = load(paths)
        missing = [b for bs in slots.values() for b in bs if b not in scores]
        if missing:
            excluded[name] = f"missing results: {missing}"
            continue
        results[name] = (scores, tokens)

    points = {name: [] for name in results}
    for a, b in itertools.combinations(results, 2):
        for benchmarks in slots.values():
            pool = lambda name: {k: v for bm in benchmarks for k, v in results[name][0][bm].items()}
            outcome = (paired_comparison(pool(a), pool(b)) or {"outcome": "tie"})["outcome"]
            win = {"a": 1.0, "b": 0.0, "tie": 0.5}[outcome]
            points[a].append(win)
            points[b].append(1 - win)
    ranking = sorted(results, key=lambda n: (-statistics.mean(points[n] or [0.5]), results[n][1]))
    return [dict(candidate=n, score=statistics.mean(points[n] or [0.5]), mean_output_tokens=results[n][1])
            for n in ranking], excluded


def main(path):
    ranking, excluded = select(yaml.safe_load(Path(path).read_text()))
    for i, row in enumerate(ranking, 1):
        print(f"{i:>2}. {row['candidate']:<30} score {row['score']:.3f}   tokens {row['mean_output_tokens']:.0f}")
    for name, reason in excluded.items():
        print(f" -  {name:<30} excluded: {reason}")
    print(json.dumps(dict(winner=ranking[0]["candidate"] if ranking else None, ranking=ranking,
                          excluded=excluded), indent=2))


if __name__ == "__main__":
    main(sys.argv[1])
