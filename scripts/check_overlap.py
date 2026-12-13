"""Fail if any eval prompt also appears in the training data (exact match after normalisation).
Usage: python scripts/check_overlap.py train.jsonl eval.jsonl [--field prompt]
"""
import argparse, json, re, sys

def norm(s): return re.sub(r"\s+", " ", str(s)).strip().lower()

def load(path, field):
    with open(path) as f:
        for line in f:
            if line.strip():
                yield norm(json.loads(line)[field])

ap = argparse.ArgumentParser()
ap.add_argument("train"); ap.add_argument("eval"); ap.add_argument("--field", default="prompt")
a = ap.parse_args()
train = set(load(a.train, a.field))
dup = [x for x in load(a.eval, a.field) if x in train]
print(f"{len(dup)} eval items overlap the training data")
sys.exit(1 if dup else 0)
