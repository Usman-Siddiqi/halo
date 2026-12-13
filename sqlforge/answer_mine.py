"""Mine training rows with execution-guided answering (sqlforge.answer): on training prompts the model gets wrong
greedily, keep the sampled or repaired queries that execute to the gold result.

    python -m sqlforge.answer_mine --model <merged model> --out /mnt/halo/answer/mined-v2 --dbs-per-domain 40 --start 5000

Writes <out>/train.jsonl (SFT chat rows: system, user, the correct SQL), <out>/pairs.jsonl (the greedy wrong
query beside a correct one, for preference training), <out>/repairs.jsonl (multi-turn rows that end in a repaired,
correct query) and <out>/stats.json. Training prompts only: held-out query types never enter these files.
"""
import argparse
import json
import os
import sys
from collections import Counter

from .answer import answer
from .answer_eval import vllm_generator
from .execute import MAX_STEPS, REAL_DB_STEPS, run_sql, same_result
from .generate import HELDOUT_TEMPLATES, build_db
from .prompt import messages
from .rft import norm_sql


def _items(source, dbs_per_domain, start):
    if source == "spider":
        from .realdb_eval import connect_file
        from .realdb_eval import train_items as spider_train_items
        raw = spider_train_items()
    else:
        from .splits import train_items
        raw = train_items(dbs_per_domain, start=start)
    items, cons = [], {}
    for it in raw:
        if it["template"] in HELDOUT_TEMPLATES:
            continue
        key = it.get("db_path") or f"{it['domain']}:{it['db_seed']}"
        if key not in cons:
            cons[key] = connect_file(key) if "db_path" in it else build_db(it["domain"], it["db_seed"])[0]
        items.append(dict(conv=messages(it, with_answer=False), db=key,
                          steps=REAL_DB_STEPS if "db_path" in it else MAX_STEPS, raw=it))
    return items, cons


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--source", choices=["sqlforge", "spider"], default="sqlforge")
    ap.add_argument("--dbs-per-domain", type=int, default=40)
    ap.add_argument("--start", type=int, default=5000, help="first training database seed (pick an unused range)")
    ap.add_argument("--k", type=int, default=8)
    ap.add_argument("--temperature", type=float, default=0.9)
    ap.add_argument("--repair-rounds", type=int, default=2)
    ap.add_argument("--workers", type=int, default=14, help="processes that execute candidate queries")
    args = ap.parse_args(argv)

    items, cons = _items(args.source, args.dbs_per_domain, args.start)
    print(f"{len(items)} {args.source} training prompts", file=sys.stderr)
    chains = answer(vllm_generator(args.model, 0, 512), items, k=args.k, temperature=args.temperature,
                    repair_rounds=args.repair_rounds, workers=args.workers)

    os.makedirs(args.out, exist_ok=True)
    stats, by_tpl = Counter(), Counter()
    with open(f"{args.out}/train.jsonl", "w") as sft, open(f"{args.out}/pairs.jsonl", "w") as pairs, \
            open(f"{args.out}/repairs.jsonl", "w") as reps:
        for it, ch in zip(items, chains):
            con, raw = cons[it["db"]], it["raw"]
            ok_gold, gold = run_sql(con, raw["sql"], it["steps"])
            if not ok_gold or not gold:
                continue
            right = lambda a: a["ok"] and same_result(a["rows"], gold, raw["ordered"])
            stats["prompts"] += 1
            if right(ch[0][0]):
                stats["greedy_right"] += 1
                continue
            correct = {}
            for chain in ch:
                for a in chain:
                    if right(a):
                        correct.setdefault(norm_sql(a["sql"]), a["sql"].strip().rstrip(";").strip())
            if not correct:
                stats["unsolved"] += 1
                continue
            stats["mined"] += 1
            by_tpl[raw["template"]] += 1
            meta = {k: raw[k] for k in ("domain", "template", "tier") if k in raw}
            meta.update({k: raw[k] for k in ("db_seed", "db_path") if k in raw})
            for sql in list(correct.values())[:2]:
                sft.write(json.dumps({"messages": it["conv"] + [{"role": "assistant",
                                                                  "content": f"```sql\n{sql};\n```"}],
                                      "gold_sql": raw["sql"], **meta}) + "\n")
            pairs.write(json.dumps({"prompt": it["conv"], "chosen": f"```sql\n{next(iter(correct.values()))};\n```",
                                    "rejected": ch[0][0]["text"], **meta}) + "\n")
            for chain in ch:
                if len(chain) > 1 and right(chain[-1]) and not right(chain[0]):
                    conv = list(it["conv"])
                    for a in chain[:-1]:
                        conv += [{"role": "assistant", "content": a["text"]},
                                 {"role": "user", "content": a["note_out"]}]
                    conv.append({"role": "assistant", "content": chain[-1]["text"]})
                    reps.write(json.dumps({"messages": conv, **meta}) + "\n")
                    stats["repair_rows"] += 1
                    break
    out = {**stats, "mined_by_template": dict(by_tpl.most_common())}
    json.dump(out, open(f"{args.out}/stats.json", "w"), indent=1)
    print("MINESTATS " + json.dumps(out))
    return dict(stats)


if __name__ == "__main__":
    main()
