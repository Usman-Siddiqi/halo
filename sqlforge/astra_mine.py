"""Mine v7 corrections only on difficult train prompts, with verified student replay."""
import hashlib
import json
import random
from collections import Counter
from pathlib import Path

from .answer import answer
from .answer_eval import vllm_generator
from .distill import _row
from .domains import TRAIN_DOMAINS
from .execute import extract_sql, same_result
from .generate import HELDOUT_TEMPLATES
from .prompt import messages
from .rft import _con, _gold, norm_sql

SKIP = Path(__file__).resolve().parents[1] / "configs/astra-skip.txt"


def train_pools(read):
    skip = set(SKIP.read_text().splitlines())
    if not skip:
        raise ValueError("missing train exclusions")
    for src, version in (("spider", "v6"), ("bird", "v6"), ("sqlforge", "v3")):
        pool = {}
        for row in read(f"rates-{src}-{version}", "rates.jsonl"):
            if row["template"] in HELDOUT_TEMPLATES:
                raise ValueError("held-out template")
            if src == "sqlforge":
                if row["domain"] not in TRAIN_DOMAINS or not 0 <= row["db_seed"] < 1_000_000:
                    raise ValueError("not a train database")
            elif row["template"] != src or row["db"] != src + ":" + row["domain"]:
                raise ValueError("unexpected training source")
            if row["domain"] == "formula_1" or hashlib.sha256(row["question"].encode()).hexdigest() in skip:
                continue
            pool.setdefault((row["schema"], row["question"]), row)
        yield src, list(pool.values())


def student_row(row, text, source):
    sql = extract_sql(text or "").strip().rstrip(";").strip()
    if not sql or norm_sql(sql) == norm_sql(row["sql"]):
        return None
    return _row(row, sql, source)


def mine(generate, rows, resolve, stats):
    # Use v6 rates only to shortlist. Recheck the greedy answer and six v7 samples.
    items = []
    for row in rows:
        row["db_path"] = resolve(row["db"])
        items.append(dict(conv=messages(row, with_answer=False), db=row["db_path"], steps=30_000_000))
    chains = answer(generate, items, k=6, temperature=1.0, repair_rounds=1, workers=12)
    cons = {}
    for row, attempts in zip(rows, chains, strict=True):
        ok, gold, _ = _gold(_con(cons, row), row)
        if not ok or not gold:
            continue

        def right(a):
            return a["ok"] and same_result(a["rows"], gold, row["ordered"])

        src = row["template"]
        stats[src + "_checked"] += 1
        if right(attempts[0][0]) or sum(right(c[0]) for c in attempts[1:]) > 3:
            continue
        stats[src + "_hard"] += 1
        # Prefer the most frequent verified SQL. Never include feedback, the failed answer or the reference.
        choices, counts = {}, Counter()
        for chain in attempts:
            for idx, attempt in enumerate(chain):
                if right(attempt):
                    result = student_row(row, attempt["text"], "repair" if idx else "sample")
                    if result:
                        key = norm_sql(attempt["sql"])
                        counts[key] += 1
                        choices.setdefault(key, result)
        if counts:
            picked = choices[counts.most_common(1)[0][0]]
            stats[src + "_" + picked["source"]] += 1
            yield picked
    for con in cons.values():
        con.close()


def build(model, read, resolve, out):
    rng = random.Random(17)
    stats, data, hard = Counter(), [], []
    for src, pool in train_pools(read):
        rng.shuffle(pool)
        if src != "sqlforge":
            shortlist = [r for r in pool if r["rate"] <= .5]
            hard.extend(shortlist[:900])
        # Replay only execution-verified responses from the prior student rates files.
        replay = [r for r in pool if r["rate"] > .5 and (src != "sqlforge" or r["tier"] == "hard")]
        limit = {"sqlforge": 1000, "spider": 720, "bird": 840}[src]
        for row in replay:
            result = student_row(row, row["correct_text"], "replay")
            if result:
                data.append(result)
                stats[src + "_replay"] += 1
                if stats[src + "_replay"] == limit:
                    break
    print("shortlist", len(hard), stats, flush=True)
    for db in sorted({r["db"] for r in hard}):
        resolve(db)
    generate = vllm_generator(model, 17, 384)
    for src in ("spider", "bird"):
        selected = [r for r in hard if r["template"] == src]
        data.extend(mine(generate, selected, resolve, stats))
        print(src, stats, flush=True)
    if not any(r["source"] != "replay" for r in data):
        raise ValueError("no verified corrections")
    rng.shuffle(data)
    stats["rows"] = len(data)
    out.mkdir(parents=True, exist_ok=False)
    with (out / "train.jsonl").open("x") as f:
        for row in data:
            f.write(json.dumps(row) + "\n")
    (out / "stats.json").write_text(json.dumps(stats))
    return stats
