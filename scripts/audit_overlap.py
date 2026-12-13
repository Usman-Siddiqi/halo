"""Overlap between training rows and every evaluation set, as the competition rules ask.

    python scripts/audit_overlap.py data/distill-r4/train.jsonl [more train.jsonl ...]

Checks each evaluation question against the training rows' questions (exact after normalising, and near matches at
rapidfuzz ratio >= 90) and each SQLForge evaluation prompt (schema plus question) against the training prompts.
Writes the flagged item indices per suite to overlap.json. Needs pandas, pyarrow and rapidfuzz.
"""
import json
import re
import sys

import pandas as pd
from huggingface_hub import hf_hub_download
from rapidfuzz import fuzz, process

from sqlforge.prompt import messages
from sqlforge.splits import eval_items


def norm(s):
    return re.sub(r"[^a-z0-9 ]", "", re.sub(r"\s+", " ", s.lower())).strip()


def question(user):
    q = user.split("\nQuestion: ", 1)[-1]
    return q.split("\nHint:", 1)[0].strip()


def eval_questions():
    get = lambda repo, f: hf_hub_download(repo, f, repo_type="dataset")  # noqa: E731
    dev = pd.read_parquet(get("xlangai/spider", "spider/validation-00000-of-00001.parquet"))
    return {"spider": list(dev.question),
            "spider-syn": [e["SpiderSynQuestion"] for e in json.load(open(get("aherntech/spider-syn", "dev.json")))],
            "spider-realistic": [e["question"] for e in json.load(open(get("aherntech/spider-realistic", "dev.json")))],
            "bird": [json.loads(line)["question"] for line in open(get("birdsql/bird_mini_dev",
                                                                         "data/mini_dev_sqlite.jsonl"))]}


def main(paths):
    users = {json.loads(line)["messages"][1]["content"] for p in paths for line in open(p)}
    train_q = sorted({norm(question(u)) for u in users})
    exact_set = set(train_q)
    flagged = {}
    for name, qs in eval_questions().items():
        normed = [norm(q) for q in qs]
        scores = process.cdist(normed, train_q, scorer=fuzz.ratio, workers=-1, score_cutoff=90)
        flagged[name] = [i for i in range(len(qs)) if scores[i].max() >= 90]
        print(f"{name}: {len(qs)} questions, {sum(q in exact_set for q in normed)} exact, "
              f"{len(flagged[name])} near (ratio >= 90)")
    for seed in (0, 1, 2, 9001, 9002, 9003):
        prompts = [messages(it, with_answer=False)[1]["content"] for it in eval_items(seed, "all", 10)]
        print(f"sqlforge seed {seed}: {sum(p in users for p in prompts)} of {len(prompts)} prompts in training")
    json.dump(flagged, open("overlap.json", "w"))


if __name__ == "__main__":
    main(sys.argv[1:])
