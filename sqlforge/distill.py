"""Teacher distillation data: sample a stronger teacher and the student on the same training prompts, keep only SQL
that executes to the gold result, and teach the student the teacher's answers where it fails on its own.

`score` turns k sampled texts per item into execution verdicts; `merge` builds SFT rows from a teacher file and a
student file: teacher SQL on the prompts the student solves at most `max_student_rate` of the time, plus the
student's own correct SQL elsewhere (so the student keeps its style on what it already knows).
"""
import json
import os
import random
from collections import Counter

from .execute import MAX_STEPS, REAL_DB_STEPS, extract_sql, run_sql, same_result
from .prompt import SYSTEM, user_message
from .rft import _con, norm_sql


def item_key(it) -> str:
    return f"{it.get('db_path') or (it['domain'], it['db_seed'])}|{it['question']}"


def score(items, samples, real_db_steps=REAL_DB_STEPS):
    """Rows {key, item, sqls (distinct correct), rate} for each item whose gold result is non-empty."""
    dbs, out = {}, []
    for it, texts in zip(items, samples):
        con = _con(dbs, it)
        steps = real_db_steps if "db_path" in it else MAX_STEPS
        ok_gold, gold = run_sql(con, it["sql"], steps)
        if not ok_gold or not gold:
            continue
        good, n_ok = {}, 0
        for text in texts:
            sql = extract_sql(text)
            ok, pred = run_sql(con, sql, steps)
            if ok and same_result(pred, gold, it["ordered"]):
                n_ok += 1
                good.setdefault(norm_sql(sql), sql.strip().rstrip(";").strip())
        out.append({"key": item_key(it), "item": {k: it[k] for k in ("schema", "question", "template", "tier", "domain")},
                    "sqls": list(good.values()), "rate": n_ok / max(1, len(texts))})
    return out


def _score_chunk(args):
    items, samples, steps = args
    return score(items, samples, steps)


def score_parallel(items, samples, workers=16, real_db_steps=50_000_000):
    """score() over worker processes, items grouped by database so each worker opens few connections."""
    from multiprocessing import Pool

    order = sorted(range(len(items)), key=lambda i: str(items[i].get("db_path") or items[i]["domain"]))
    n = max(1, len(order) // (workers * 8))
    chunks = [([items[i] for i in order[j:j + n]], [samples[i] for i in order[j:j + n]], real_db_steps)
              for j in range(0, len(order), n)]
    with Pool(workers) as pool:
        return [r for part in pool.imap_unordered(_score_chunk, chunks) for r in part]


def _row(item, sql, source):
    return {"messages": [{"role": "system", "content": SYSTEM},
                         {"role": "user", "content": user_message(item["schema"], item["question"])},
                         {"role": "assistant", "content": f"```sql\n{sql};\n```"}],
            "template": item["template"], "tier": item["tier"], "source": source}


def merge(teacher_path, student_path, out_dir, max_student_rate=0.5, teacher_per_prompt=2, student_per_prompt=1,
          student_keep_frac=1.0, seed=0):
    teacher = {r["key"]: r for r in map(json.loads, open(teacher_path))} if teacher_path else {}
    student = {r["key"]: r for r in map(json.loads, open(student_path))}
    rng, rows, stats = random.Random(seed), [], Counter()
    for key, s in student.items():
        t = teacher.get(key)
        if s["rate"] <= max_student_rate and t and t["sqls"]:
            stats["teacher_prompts"] += 1
            stats[f"teacher_{s['item']['template']}"] += 1
            rows += [_row(t["item"], sql, "teacher") for sql in t["sqls"][:teacher_per_prompt]]
        elif s["sqls"] and rng.random() < student_keep_frac:
            stats["student_prompts"] += 1
            rows += [_row(s["item"], sql, "student") for sql in s["sqls"][:student_per_prompt]]
        elif s["rate"] <= max_student_rate:
            stats["unsolved_prompts"] += 1
    rng.shuffle(rows)
    os.makedirs(out_dir, exist_ok=True)
    with open(f"{out_dir}/train.jsonl", "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    stats["rows"] = len(rows)
    with open(f"{out_dir}/stats.json", "w") as f:
        json.dump(dict(stats), f, indent=2)
    return dict(stats)


BIRD_TRAIN_ROOT = "/mnt/halo/bird_train"


def bird_train_items(root: str = BIRD_TRAIN_ROOT, sample_rows: int = 3):
    """BIRD's training questions (CC BY-SA 4.0; databases disjoint from dev) in the BIRD Mini-Dev eval's prompt
    format: the evidence hint appended to the question, 3 example rows per table in the schema."""
    import glob

    from .realdb_eval import connect_file, schema_text

    dbs = {os.path.basename(os.path.dirname(p)): p
           for p in glob.glob(f"{root}/**/train_databases/*/*.sqlite", recursive=True)}
    qfile = glob.glob(f"{root}/**/train.json", recursive=True)[0]
    out, schemas = [], {}
    for ex in json.load(open(qfile)):
        path = dbs.get(ex["db_id"])
        if not path:
            continue
        if path not in schemas:
            schemas[path] = schema_text(connect_file(path), sample_rows)
        q = ex["question"] + (f"\nHint: {ex['evidence']}" if ex.get("evidence") else "")
        out.append(dict(domain=ex["db_id"], db_path=path, schema=schemas[path], question=q, sql=ex["SQL"],
                        ordered=False, template="bird", tier="bird"))
    return out


SYNSQL_ROOT = "/mnt/halo/synsql"
SYNSQL_KINDS = {  # general SQL skills, matched on the gold SQL (none of these are SQLForge questions)
    "window": lambda s: " over (" in s or " over(" in s,
    "date": lambda s: "julianday" in s or "strftime" in s,
    "having_sub": lambda s: "having" in s and "(select" in s.replace("( select", "(select"),
    "cte": lambda s: s.lstrip().startswith("with "),
}


def iter_json_array(path, chunk=1 << 22):
    """Stream the objects of a top-level JSON array without loading the file."""
    dec, buf = json.JSONDecoder(), ""
    with open(path) as f:
        buf = f.read(chunk).lstrip().lstrip("[")
        while True:
            buf = buf.lstrip().lstrip(",").lstrip()
            if buf.startswith("]"):
                return
            try:
                obj, end = dec.raw_decode(buf)
            except json.JSONDecodeError:
                more = f.read(chunk)
                if not more:
                    return
                buf += more
                continue
            yield obj
            buf = buf[end:]


def synsql_subset(data_json, db_root, out_path, per_kind=2500, seed=0):
    """Pick up to per_kind SynSQL-2.5M questions (Apache-2.0) per SYNSQL_KINDS skill whose database exists."""
    counts, rng = Counter(), random.Random(seed)
    with open(out_path, "w") as f:
        for ex in iter_json_array(data_json):
            s = " ".join(ex["sql"].lower().split())
            kind = next((k for k, pred in SYNSQL_KINDS.items() if pred(s)), None)
            if kind is None or counts[kind] >= per_kind or rng.random() < 0.5:
                continue
            path = f"{db_root}/{ex['db_id']}/{ex['db_id']}.sqlite"
            if not os.path.exists(path):
                continue
            q = ex["question"] + (f"\nHint: {ex['external_knowledge']}" if ex.get("external_knowledge") else "")
            f.write(json.dumps({"db_path": path, "question": q, "sql": ex["sql"], "kind": kind}) + "\n")
            counts[kind] += 1
            if all(counts[k] >= per_kind for k in SYNSQL_KINDS):
                break
    return dict(counts)


def synsql_items(subset_path=f"{SYNSQL_ROOT}/subset.jsonl"):
    from .realdb_eval import connect_file, schema_text

    out, schemas = [], {}
    for ex in map(json.loads, open(subset_path)):
        if ex["db_path"] not in schemas:
            schemas[ex["db_path"]] = schema_text(connect_file(ex["db_path"]))
        out.append(dict(domain=os.path.basename(ex["db_path"]), db_path=ex["db_path"], schema=schemas[ex["db_path"]],
                        question=ex["question"], sql=ex["sql"], ordered="order by" in ex["sql"].lower(),
                        template="synsql_" + ex["kind"], tier="synsql"))
    return out
