"""Execution accuracy on real SQLite databases: Spider dev (1,034 questions, 20 databases; also its reworded
Spider-Syn and Spider-Realistic versions) and BIRD Mini-Dev
(500 questions, 11 databases, with BIRD's evidence hints).

    python -m sqlforge.realdb_eval --suite spider --model <base> [--lora <adapter>] [--limit N]
    python -m sqlforge.realdb_eval --suite bird --model <base> [--lora <adapter>]

Databases come from the Hub (HAL-9001/spider-databases; egtimer/bird-minidev-databases with questions from
birdsql/bird_mini_dev; all CC-BY-SA-4.0). Prompts use each database's CREATE TABLE statements in SQLForge's chat
format. Spider compares rows in order only when the gold query has ORDER BY; BIRD compares row sets, as its
official script does. Reports strict and lenient (extra columns allowed) accuracy.
"""
import argparse
import glob
import json
import os
import sqlite3
import sys
import time
import zipfile

from .eval import gen_hf, gen_vllm
from .execute import REAL_DB_STEPS, extract_sql, lenient_same_result, run_sql, same_result
from .prompt import SYSTEM, user_message

def _extracted(repo, filename):
    from huggingface_hub import hf_hub_download
    path = hf_hub_download(repo, filename, repo_type="dataset")
    root = os.path.join(os.path.dirname(path), filename + ".extracted")
    if not os.path.isdir(root):
        with zipfile.ZipFile(path) as z:
            z.extractall(root + ".tmp")
        os.rename(root + ".tmp", root)
    return root


def spider_root():
    return os.path.join(_extracted("HAL-9001/spider-databases", "spider_data.zip"), "spider_data")


def connect_file(path):
    con = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
    con.text_factory = lambda b: b.decode(errors="replace")
    return con


def connect(root, db_id):
    return connect_file(f"{root}/database/{db_id}/{db_id}.sqlite")


def spider_dev():
    root = spider_root()
    return [dict(db_path=f"{root}/database/{ex['db_id']}/{ex['db_id']}.sqlite", question=ex["question"],
                 sql=ex["query"], ordered="order by" in ex["query"].lower(), difficulty="all")
            for ex in json.load(open(os.path.join(root, "dev.json")))]


def spider_variant(name):
    """Spider dev reworded: spider-syn (synonyms for schema words, MIT) or spider-realistic (column names dropped from
    the question, CC-BY-4.0), on the Spider dev databases."""
    from huggingface_hub import hf_hub_download
    root = spider_root()
    path = hf_hub_download(f"aherntech/{name}", "dev.json", repo_type="dataset")
    key = "SpiderSynQuestion" if name == "spider-syn" else "question"
    return [dict(db_path=f"{root}/database/{ex['db_id']}/{ex['db_id']}.sqlite", question=ex[key],
                 sql=ex["query"], ordered="order by" in ex["query"].lower(), difficulty="all")
            for ex in json.load(open(path))]


def bird_minidev():
    from huggingface_hub import hf_hub_download
    root = _extracted("egtimer/bird-minidev-databases", "minidev.zip")
    dbs = {os.path.basename(os.path.dirname(p)): p for p in glob.glob(f"{root}/**/dev_databases/*/*.sqlite",
                                                                         recursive=True)}
    qs = hf_hub_download("birdsql/bird_mini_dev", "data/mini_dev_sqlite.jsonl", repo_type="dataset")
    out = []
    for line in open(qs):
        ex = json.loads(line)
        q = ex["question"] + (f"\nHint: {ex['evidence']}" if ex.get("evidence") else "")
        out.append(dict(db_path=dbs[ex["db_id"]], question=q, sql=ex["SQL"], ordered=False,
                        difficulty=ex.get("difficulty", "all")))
    return out


def schema_text(con, sample_rows=0):
    """CREATE TABLE statements; with sample_rows, each is followed by that many example rows as a SQL comment
    (BIRD's questions name stored values such as 'Locally funded' that no schema shows)."""
    rows = con.execute("SELECT name, sql FROM sqlite_master WHERE type = 'table' AND sql IS NOT NULL").fetchall()
    parts = []
    for name, sql in rows:
        text = sql.strip().rstrip(";") + ";"
        if sample_rows:
            ok, sample = run_sql(con, f'SELECT * FROM "{name}" LIMIT {sample_rows}', REAL_DB_STEPS)
            if ok and sample:
                text += "\n/* example rows:\n" + "\n".join(
                    " | ".join(str(v)[:40] for v in r) for r in sample) + "\n*/"
        parts.append(text)
    return "\n".join(parts)


def train_items():
    """Spider's training questions (train_spider.json, databases disjoint from dev) as SQLForge-style items."""
    root = spider_root()
    out, schemas = [], {}
    for ex in json.load(open(os.path.join(root, "train_spider.json"))):
        db = ex["db_id"]
        if db not in schemas:
            schemas[db] = schema_text(connect(root, db))
        out.append(dict(domain=db, db_path=f"{root}/database/{db}/{db}.sqlite", schema=schemas[db],
                        question=ex["question"], sql=ex["query"], ordered="order by" in ex["query"].lower(),
                        template="spider", tier="spider"))
    return out


BIRD_TRAIN_URL = "https://bird-bench.oss-cn-beijing.aliyuncs.com/train.zip"


def bird_train_root(cache="/mnt/halo/bird"):
    """BIRD's training databases (about 70 SQLite files), downloaded once from BIRD's own host (or the Hub dataset
    repo named by BIRD_TRAIN_MIRROR, which holds the same train.zip) and unpacked under `cache`. The archive nests a
    train_databases.zip inside train.zip."""
    import urllib.request

    done = os.path.join(cache, "train_databases")
    if os.path.isdir(done):
        return done
    os.makedirs(cache, exist_ok=True)
    outer = os.path.join(cache, "train.zip")
    if not os.path.exists(outer) and os.environ.get("BIRD_TRAIN_MIRROR"):
        from huggingface_hub import hf_hub_download
        outer = hf_hub_download(os.environ["BIRD_TRAIN_MIRROR"], "train.zip", repo_type="dataset")
    if not os.path.exists(outer):
        urllib.request.urlretrieve(BIRD_TRAIN_URL, outer + ".part")
        os.rename(outer + ".part", outer)
    tmp = os.path.join(cache, "unpacked")
    with zipfile.ZipFile(outer) as z:
        z.extractall(tmp)
    inner = glob.glob(f"{tmp}/**/train_databases.zip", recursive=True)
    if inner:
        with zipfile.ZipFile(inner[0]) as z:
            z.extractall(tmp)
    src = [d for d in glob.glob(f"{tmp}/**/train_databases", recursive=True) if os.path.isdir(d)][0]
    os.rename(src, done)
    return done


def bird_train_items(sample_rows=3, max_schema_chars=9000):
    """BIRD's filtered training questions (birdsql/bird23-train-filtered, 6,601) as SQLForge-style items, prompted
    like bird_minidev: evidence as a hint, example rows in the schema. Databases whose schema text runs past
    max_schema_chars are skipped, so every prompt fits offline GRPO's max_prompt_length."""
    from huggingface_hub import hf_hub_download

    root = bird_train_root()
    dbs = {os.path.basename(os.path.dirname(p)): p for p in glob.glob(f"{root}/*/*.sqlite")}
    qs = hf_hub_download("birdsql/bird23-train-filtered", "data/train-00000-of-00001.jsonl", repo_type="dataset")
    out, schemas = [], {}
    for line in open(qs):
        ex = json.loads(line)
        if ex["db_id"] not in dbs:
            continue
        path = dbs[ex["db_id"]]
        if path not in schemas:
            schemas[path] = schema_text(connect_file(path), sample_rows)
        if len(schemas[path]) > max_schema_chars:
            continue
        q = ex["question"] + (f"\nHint: {ex['evidence']}" if ex.get("evidence") else "")
        out.append(dict(domain=ex["db_id"], db_path=path, schema=schemas[path], question=q, sql=ex["SQL"],
                        ordered=False, template="bird", tier="bird"))
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--suite", choices=["spider", "spider-syn", "spider-realistic", "bird"], default="spider")
    ap.add_argument("--model", default="mistralai/Ministral-3-8B-Instruct-2512-BF16")
    ap.add_argument("--lora", default=None)
    ap.add_argument("--backend", choices=["hf", "vllm"], default="hf")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-tokens", type=int, default=512)
    ap.add_argument("--max-lora-rank", type=int, default=64)
    ap.add_argument("--tokenizer-mode", default=None)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--out", default=None)
    ap.add_argument("--sample-rows", type=int, default=None, help="example rows per table (default: 3 for bird)")
    ap.add_argument("--system", default=SYSTEM, help="system prompt override (to score a model in its own format)")
    args = ap.parse_args(argv)
    sample_rows = args.sample_rows if args.sample_rows is not None else (3 if args.suite == "bird" else 0)

    dev = {"spider": spider_dev, "bird": bird_minidev}.get(args.suite, lambda: spider_variant(args.suite))()
    if args.limit:
        dev = dev[:args.limit]
    cons, schemas = {}, {}
    for ex in dev:
        if ex["db_path"] not in cons:
            cons[ex["db_path"]] = connect_file(ex["db_path"])
            schemas[ex["db_path"]] = schema_text(cons[ex["db_path"]], sample_rows)
    convs = [[{"role": "system", "content": args.system},
              {"role": "user", "content": user_message(schemas[ex["db_path"]], ex["question"])}] for ex in dev]
    print(f"{len(dev)} {args.suite} questions", file=sys.stderr)
    t0 = time.time()
    texts = (gen_hf if args.backend == "hf" else gen_vllm)(args, convs)
    gen_s = time.time() - t0

    strict, lenient, by_diff, gold_oks, pred_oks = [], [], {}, [], []
    out_f = open(args.out, "w") if args.out else None
    for ex, text in zip(dev, texts):
        con = cons[ex["db_path"]]
        ok_gold, gold = run_sql(con, ex["sql"], REAL_DB_STEPS)
        sql = extract_sql(text)
        ok, pred = run_sql(con, sql, REAL_DB_STEPS)
        hit = bool(ok and ok_gold and same_result(pred, gold, ex["ordered"]))
        strict.append(hit)
        lenient.append(bool(ok and ok_gold and lenient_same_result(pred, gold, ex["ordered"])))
        by_diff.setdefault(ex["difficulty"], []).append(hit)
        gold_oks.append(bool(ok_gold))
        pred_oks.append(bool(ok))
        if not hit:
            print("WRONG " + json.dumps({"db": os.path.basename(ex["db_path"]), "question": ex["question"],
                                         "sql": ex["sql"], "pred_sql": sql, "gold_ok": bool(ok_gold),
                                         "pred_ok": bool(ok), "pred_err": None if ok else str(pred)[:200]}),
                  file=sys.stderr)
        if out_f:
            out_f.write(json.dumps({"db": os.path.basename(ex["db_path"]), "question": ex["question"],
                                    "sql": ex["sql"], "pred_sql": sql, "gold_ok": ok_gold, "correct": hit}) + "\n")
    if out_f:
        out_f.close()
    summary = {"model": args.model, "lora": args.lora, "benchmark": args.suite, "n": len(strict),
               "sample_rows": sample_rows,
               "execution_accuracy": round(sum(strict) / len(strict), 4),
               "lenient_accuracy": round(sum(lenient) / len(lenient), 4),
               "gold_runs": round(sum(gold_oks) / len(gold_oks), 4),
               "pred_runs": round(sum(pred_oks) / len(pred_oks), 4),
               "by_difficulty": {d: round(sum(v) / len(v), 4) for d, v in sorted(by_diff.items())},
               "generation_seconds": round(gen_s, 1)}
    print(json.dumps(summary, indent=2))
    return summary


if __name__ == "__main__":
    main()
