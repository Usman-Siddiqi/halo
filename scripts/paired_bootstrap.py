"""Paired bootstrap 95% interval for the accuracy gain between two models scored on the same items.

    python scripts/paired_bootstrap.py <base per-item dir> <model per-item dir>

Reads the per-item files `hf_jobs.py eval` uploads (evals/items/<tag>/<suite>.jsonl, one `correct` per item) and
prints, per suite, both accuracies and the gain with its interval (10,000 resamples). SQLForge suites are also split
into the held-out domains and the training domains, and pooled: seeds 0-2 and seeds 9001-9003 as one sample each,
with their held-out domains and held-out question types. Intervals resample items independently, so they ignore
that questions share databases and question types.
"""
import json
import os
import random
import sys

from sqlforge.domains import EVAL_DOMAINS
from sqlforge.generate import HELDOUT_TEMPLATES


def interval(a, b, n=10_000):
    rng = random.Random(0)
    d = [int(y) - int(x) for x, y in zip(a, b)]
    k = len(d)
    means = sorted(sum(d[rng.randrange(k)] for _ in range(k)) / k for _ in range(n))
    return 100 * sum(d) / k, 100 * means[int(0.025 * n)], 100 * means[int(0.975 * n)]


def report(name, a, b):
    gain, lo, hi = interval(a, b)
    print(f"{name:40s} n={len(a):5d}  {100 * sum(a) / len(a):5.1f} -> {100 * sum(b) / len(b):5.1f}  "
          f"{gain:+5.1f} [{lo:+.1f}, {hi:+.1f}]")


def main(base_dir, model_dir):
    pooled = {}
    for f in sorted(os.listdir(model_dir)):
        if not os.path.exists(os.path.join(base_dir, f)):
            continue
        a = [json.loads(line) for line in open(os.path.join(base_dir, f))]
        b = [json.loads(line) for line in open(os.path.join(model_dir, f))]
        if [x["question"] for x in a] != [y["question"] for y in b]:
            raise ValueError(f"{f}: the two runs scored different items")
        suite = f.removesuffix(".jsonl")
        report(suite, [x["correct"] for x in a], [y["correct"] for y in b])
        if suite.startswith("sqlforge"):
            for label, held in (("held-out domains", True), ("training domains", False)):
                idx = [i for i, x in enumerate(a) if (x["domain"] in EVAL_DOMAINS) == held]
                report(f"  {label}", [a[i]["correct"] for i in idx], [b[i]["correct"] for i in idx])
            group = "fresh seeds 9001-9003" if int(suite.removeprefix("sqlforge_s")) >= 9000 else "seeds 0-2"
            pa, pb = pooled.setdefault(group, ([], []))
            pa += a
            pb += b
    for group, (a, b) in pooled.items():
        report(f"sqlforge {group}", [x["correct"] for x in a], [y["correct"] for y in b])
        for label, keep in (("held-out domains", lambda x: x["domain"] in EVAL_DOMAINS),
                            ("held-out question types", lambda x: x["template"] in HELDOUT_TEMPLATES)):
            idx = [i for i, x in enumerate(a) if keep(x)]
            report(f"  {label}", [a[i]["correct"] for i in idx], [b[i]["correct"] for i in idx])


if __name__ == "__main__":
    main(*sys.argv[1:3])
