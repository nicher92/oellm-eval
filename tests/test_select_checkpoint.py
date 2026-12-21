import json
from pathlib import Path
import random
import tempfile
import unittest

from oellm.select_checkpoint import select


def report(path, tokens=1000, **benchmarks):
    data = {"benchmarks": {name: {"per_problem": {"full": dict(enumerate(scores))},
                                  "mean_output_tokens": tokens}
                           for name, scores in benchmarks.items()}}
    Path(path).write_text(json.dumps(data))
    return str(path)


class SelectTests(unittest.TestCase):
    def test_rules(self):
        rng = random.Random(0)
        noise = [rng.random() < 0.5 for _ in range(400)]
        same = lambda: [float(x) for x in noise]
        better = [1.0 if i < 100 else float(x) for i, x in enumerate(noise)]  # +~12 pts on the first 100
        with tempfile.TemporaryDirectory() as tmp:
            t = Path(tmp)
            config = {
                "slots": {"math": ["aime", "hmmt"], "ruler": ["ruler"]},
                "candidates": {
                    "strong": [report(t / "s.json", 900, aime=better, hmmt=better, ruler=same())],
                    "plain-verbose": [report(t / "p.json", 2000, aime=same(), hmmt=same(), ruler=same())],
                    "plain-short": [report(t / "q.json", 500, aime=same(), hmmt=same(), ruler=same())],
                    "incomplete": [report(t / "i.json", aime=better, ruler=same())],
                },
            }
            ranking, excluded = select(config)
        self.assertEqual([r["candidate"] for r in ranking], ["strong", "plain-short", "plain-verbose"])
        self.assertEqual(ranking[0]["score"], 0.75)  # wins math twice, ties retention twice
        self.assertEqual(ranking[1]["score"], ranking[2]["score"])  # tie broken by fewer tokens
        self.assertEqual(list(excluded), ["incomplete"])
        self.assertIn("missing", excluded["incomplete"])


if __name__ == "__main__":
    unittest.main()
