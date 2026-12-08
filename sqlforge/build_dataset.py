"""Write the SFT training set (Halo's `messages` format) and a frozen eval snapshot.

    python -m sqlforge.build_dataset --out data/sqlforge --dbs-per-domain 400

Writes train.jsonl (messages + metadata), eval_seed0.jsonl (the items `sqlforge.eval --seed 0` scores, for the
dataset card and the overlap check) and stats.json. Upload the folder to the HF Hub as a dataset.
"""
import argparse
import json
import os
import re
from collections import Counter

from .prompt import messages
from .splits import eval_items, train_items


def norm(s):
    return re.sub(r"\s+", " ", s).strip().lower()


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/sqlforge")
    ap.add_argument("--dbs-per-domain", type=int, default=400)
    ap.add_argument("--per-db", type=int, default=8)
    ap.add_argument("--eval-dbs-per-domain", type=int, default=10)
    a = ap.parse_args(argv)
    os.makedirs(a.out, exist_ok=True)

    train = train_items(a.dbs_per_domain, a.per_db)
    ev = eval_items(0, "all", a.eval_dbs_per_domain, a.per_db)
    # Overlap guard: no eval (schema+question) may appear in train. Different seeds give different databases,
    # but the prompt text can still coincide when two databases happen to share every value, so check it.
    seen = {norm(t["schema"] + t["question"]) for t in train}
    dup = [e for e in ev if norm(e["schema"] + e["question"]) in seen]
    if dup:
        raise SystemExit(f"{len(dup)} eval prompts also appear in train; refusing to write")

    with open(os.path.join(a.out, "train.jsonl"), "w") as f:
        for it in train:
            f.write(json.dumps({"messages": messages(it), "domain": it["domain"], "db_seed": it["db_seed"],
                                "sql": it["sql"], "ordered": it["ordered"], "template": it["template"],
                                "tier": it["tier"]}) + "\n")
    with open(os.path.join(a.out, "eval_seed0.jsonl"), "w") as f:
        for it in ev:
            f.write(json.dumps(it) + "\n")
    stats = {"train_rows": len(train), "eval_rows": len(ev),
             "train_by_domain": Counter(t["domain"] for t in train),
             "eval_by_domain": Counter(e["domain"] for e in ev),
             "train_by_tier": Counter(t["tier"] for t in train),
             "train_by_template": Counter(t["template"] for t in train).most_common()}
    with open(os.path.join(a.out, "stats.json"), "w") as f:
        json.dump(stats, f, indent=2)
    print(json.dumps({k: v for k, v in stats.items() if k != "train_by_template"}, indent=2))


if __name__ == "__main__":
    main()
