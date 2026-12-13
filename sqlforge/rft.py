"""Rejection-sampling data: sample the model on training prompts, keep only SQL that executes to the gold result.

The kept answers are the model's own SQL, so fine-tuning on them teaches the task without replacing the model's
SQL habits with one template style (which is what gold-SQL SFT did to the held-out query types).
"""
import json
import re
import sqlite3
from collections import Counter, defaultdict

from .execute import MAX_STEPS, REAL_DB_STEPS, extract_sql, run_sql, run_sql_steps, same_result
from .generate import build_db
from .prompt import SYSTEM, user_message


RATE_KEYS = ("domain", "db_seed", "db_path", "schema", "question", "sql", "ordered", "template", "tier")


def _con(cache, it):
    """A connection for the item's database: a generated SQLForge one, or a real SQLite file (Spider) by db_path."""
    key = it.get("db_path") or (it["domain"], it["db_seed"])
    if key not in cache:
        if "db_path" in it:
            con = sqlite3.connect(f"file:{it['db_path']}?mode=ro", uri=True)
            con.text_factory = lambda b: b.decode(errors="replace")
            cache[key] = con
        else:
            cache[key] = build_db(*key)[0]
    return cache[key]


def _gold(con, it):
    """Run the item's gold query; returns (ok, rows, step budget for a sampled query). On a real database a sample
    gets 5x the gold query's steps (at least 20M): a wrong cross join otherwise runs to REAL_DB_STEPS every time."""
    if "db_path" not in it:
        ok, rows = run_sql(con, it["sql"], MAX_STEPS)
        return ok, rows, MAX_STEPS
    ok, rows, used = run_sql_steps(con, it["sql"], REAL_DB_STEPS)
    return ok, rows, min(REAL_DB_STEPS, max(20_000_000, 5 * used))


def norm_sql(sql: str) -> str:
    return re.sub(r"\s+", " ", sql.strip().rstrip(";")).lower()


def select(items, samples, keep_per_prompt: int = 2):
    """items[i] has k sampled texts in samples[i]. Returns (rows, stats) with up to keep_per_prompt distinct
    correct answers per prompt, each as a chat row whose assistant turn is the sampled SQL in a code block."""
    dbs, rows = {}, []
    solved, tried = Counter(), Counter()
    for it, texts in zip(items, samples):
        con = _con(dbs, it)
        ok_gold, gold, steps = _gold(con, it)
        if not ok_gold or not gold:  # an empty gold result can't tell a right query from a wrong one
            continue
        kept = {}
        for text in texts:
            sql = extract_sql(text)
            ok, pred = run_sql(con, sql, steps)
            if ok and same_result(pred, gold, it["ordered"]):
                kept.setdefault(norm_sql(sql), sql.strip().rstrip(";").strip())
        tried[it["template"]] += 1
        solved[it["template"]] += bool(kept)
        for sql in list(kept.values())[:keep_per_prompt]:
            rows.append({"messages": [{"role": "system", "content": SYSTEM},
                                      {"role": "user", "content": user_message(it["schema"], it["question"])},
                                      {"role": "assistant", "content": f"```sql\n{sql};\n```"}],
                         "domain": it["domain"], "template": it["template"], "tier": it["tier"]})
    stats = {"prompts": len(items), "rows": len(rows), "prompts_solved": sum(solved.values()),
             "solve_rate_by_template": {t: round(solved[t] / tried[t], 3) for t in sorted(tried)}}
    return rows, stats


def grpo_groups(items, samples):
    """Offline-GRPO rows (Halo's prompt/completions/rewards shape): reward 1 when a sample's SQL executes to the
    gold result, else 0. Only mixed groups are kept, since a group of all-equal rewards carries no advantage.
    Completions are the raw sampled texts, so the trainer scores exactly what the policy produced."""
    dbs, rows, rates = {}, [], []
    mixed = Counter()
    for it, texts in zip(items, samples):
        con = _con(dbs, it)
        ok_gold, gold, steps = _gold(con, it)
        if not ok_gold or not gold:  # an empty gold result can't tell a right query from a wrong one
            continue
        texts = [t for t in texts if t.strip()]  # chat templates refuse an empty assistant turn
        rewards = []
        for text in texts:
            ok, pred = run_sql(con, extract_sql(text), steps)
            rewards.append(1.0 if ok and same_result(pred, gold, it["ordered"]) else 0.0)
        right = [t for t, r in zip(texts, rewards) if r]
        rates.append({"rate": sum(rewards) / max(1, len(rewards)), "correct_text": right[0] if right else None,
                      **{k: it[k] for k in RATE_KEYS if k in it}})
        if 0.0 < sum(rewards) < len(rewards):
            mixed[it["template"]] += 1
            rows.append({"prompt": [{"role": "system", "content": SYSTEM},
                                    {"role": "user", "content": user_message(it["schema"], it["question"])}],
                         "completions": [[{"role": "assistant", "content": t}] for t in texts],
                         "rewards": rewards, "template": it["template"]})
    stats = {"prompts": len(items), "rows": len(rows), "mixed_groups_by_template": dict(sorted(mixed.items())),
             "rates": rates}
    return rows, stats


def drop_empty_completions(row):
    """Return an offline-GRPO row without its empty completions, or None if it is no longer a mixed group."""
    keep = [(c, r) for c, r in zip(row["completions"], row["rewards"]) if c[0]["content"].strip()]
    rewards = [r for _, r in keep]
    if len(set(rewards)) < 2:
        return None
    return {**row, "completions": [c for c, _ in keep], "rewards": rewards}


def write(rows, stats, out_dir: str):
    import os
    os.makedirs(out_dir, exist_ok=True)
    with open(f"{out_dir}/train.jsonl", "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    with open(f"{out_dir}/stats.json", "w") as f:
        json.dump(stats, f, indent=2)


def by_template(rows):
    d = defaultdict(int)
    for r in rows:
        d[r["template"]] += 1
    return dict(d)
