"""Check the actual candidate training file before SFT. Run with PYTHONPATH=<repo> in an empty scratch folder."""
import json
from collections import Counter
from pathlib import Path

import pandas as pd
from huggingface_hub import hf_hub_download
from rapidfuzz import fuzz, process
from scripts import audit_overlap
from scripts.hf_jobs import _work_file
from sqlforge.astra_mine import train_pools
from sqlforge.execute import extract_sql
from sqlforge.prompt import user_message
from sqlforge.rft import norm_sql

def dataset(name):
    return hf_hub_download("Usmish/sqlforge-work", f"data/{name}/train.jsonl", repo_type="dataset")

def key(row):
    return row["messages"][1]["content"], norm_sql(extract_sql(row["messages"][2]["content"]))

def main():
    path = dataset("astra-fix-v7")
    train = list(map(json.loads, open(path)))
    refs = {user_message(r["schema"], r["question"]): r for _, pool in train_pools(_work_file) for r in pool}
    old = {key(row) for row in map(json.loads, open(dataset("distill-r5")))}
    prompts = set()
    stats = Counter()
    for row in train:
        prompt, sql = key(row)
        assert prompt not in prompts and sql and len(row["messages"]) == 3
        prompts.add(prompt)
        source = row["source"]
        ref = refs[prompt]
        assert sql != norm_sql(ref["sql"])
        if source == "replay":
            assert ref["rate"] > .5 and sql == norm_sql(extract_sql(ref["correct_text"]))
        else:
            assert source in ("repair", "sample") and ref["rate"] <= .5
            assert row["template"] in ("bird", "spider")
        stats[source] += 1
        if (prompt, sql) not in old:
            stats[source + "_different_from_r5"] += 1
    print("rows", len(train), stats)
    audit_overlap.main([path])
    assert not any(json.loads(Path("overlap.json").read_text()).values())
    train_q = [audit_overlap.norm(audit_overlap.question(p)) for p in prompts]
    for repo, subset in [("cais/mmlu", "all"), ("allenai/ai2_arc", "ARC-Challenge"), ("openai/gsm8k", "main")]:
        file = hf_hub_download(repo, f"{subset}/test-00000-of-00001.parquet", repo_type="dataset")
        qs = list(map(audit_overlap.norm, pd.read_parquet(file, columns=["question"]).question))
        scores = process.cdist(qs, train_q, scorer=fuzz.ratio, workers=-1, score_cutoff=90)
        print(repo, len(qs), "near matches", int((scores.max(axis=1) >= 90).sum()))
        assert scores.max() < 90

if __name__ == "__main__":
    main()
