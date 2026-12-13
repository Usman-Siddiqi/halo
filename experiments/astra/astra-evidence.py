"""Read the JSONL from sqlforge.eval for each model on 9001, 9002, 9003 in order.
Run from the checkout with PYTHONPATH=. python experiments/astra/astra-evidence.py BASE1 BASE2 BASE3 V8_1 V8_2 V8_3
"""
from collections import Counter, defaultdict
from contextlib import ExitStack, closing
import json
import random
import sqlite3
import sys

from sqlforge.domains import EVAL_DOMAINS
from sqlforge.execute import run_sql, same_result
from sqlforge.generate import HELDOUT_TEMPLATES, build_db
from sqlforge.splits import eval_items


def run(paths):
    if len(paths) != 6:
        raise SystemExit(__doc__)
    print("SQLite", sqlite3.sqlite_version)
    deltas = defaultdict(list)
    groups, dbs = defaultdict(list), {}
    with ExitStack() as stack:
        for i, seed in enumerate((9001, 9002, 9003)):
            data = eval_items(seed, "all", 10)
            files = [stack.enter_context(open(paths[j])) for j in (i, i + 3)]
            for it, left, right in zip(data, *files, strict=True):
                k = it["domain"], it["db_seed"]
                if k not in dbs:
                    dbs[k] = stack.enter_context(closing(build_db(*k)[0]))
                ok, gold = run_sql(dbs[k], it["sql"])
                if not ok or not gold:
                    raise ValueError(f"Invalid reference for {k} on {it['question']}")
                models = [json.loads(left), json.loads(right)]
                for m in models:
                    if any(m[v] != it[v] for v in ("domain", "db_seed", "question", "template", "sql")):
                        raise ValueError(f"Check file order or generator version for {k}")
                    ok, rows = run_sql(dbs[k], m["pred_sql"])
                    if bool(ok and same_result(rows, gold, it["ordered"])) != m["correct"]:
                        raise ValueError(f"Verdict changed for {k}, {it['question']}. "
                                         "Use SQLite 3.46.1 for replay of the original files.")
                deltas[k].append(int(models[1]["correct"]) - int(models[0]["correct"]))
                groups[it["domain"], it["question"], it["sql"], it["ordered"]].append((k, gold, models))
        stats, errors, replay = defaultdict(Counter), Counter(), Counter()
        for (domain, _, _, ordered), group in groups.items():
            for k, gold, models in group:
                t = models[0]["template"]
                transfer = (domain in EVAL_DOMAINS, t in HELDOUT_TEMPLATES)
                stats[transfer][tuple(int(m["correct"]) for m in models)] += 1
                if not models[1]["correct"]:
                    errors[t] += 1
                # Use only other valid instances of the same question with a different reference answer.
                others = [(db, expected) for db, expected, _ in group
                          if db != k and not same_result(gold, expected, ordered)]
                if len(others) < 2:
                    continue
                replay["eligible"] += 1
                for name, m in zip(("base", "v8"), models):
                    if m["correct"]:
                        replay[name + "_first"] += 1
                        if all(same_result(run_sql(dbs[db], m["pred_sql"])[1], expected, ordered)
                               for db, expected in others[:2]):
                            replay[name + "_all"] += 1
        for key in sorted(stats):
            print(key, dict(stats[key]))
        if len(deltas) != 300 or any(len(x) != 8 for x in deltas.values()):
            raise ValueError("Expected 300 databases with 8 questions each")
        changes = list(map(sum, deltas.values()))
        print("Change per database", sorted(Counter(changes).items()))
        rng = random.Random(0)
        gains = sorted(100 * sum(rng.choices(changes, k=300)) / 2400 for _ in range(10_000))
        print(f"Paired database bootstrap 95% interval in points [{gains[250]:.1f}, {gains[9750]:.1f}]")
        print(errors)
        print(replay)


if __name__ == "__main__":
    run(sys.argv[1:])
