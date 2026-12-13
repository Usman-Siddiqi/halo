"""Hash only train questions to exclude. No evaluation content goes to the job."""
import hashlib
from pathlib import Path

from rapidfuzz import fuzz, process
from scripts.audit_overlap import eval_questions, norm
from scripts.hf_jobs import _work_file

train = sorted({r["question"] for src in ("spider", "bird")
                for r in _work_file(f"rates-{src}-v6", "rates.jsonl")})
queries = [norm(q.split("\nHint:")[0]) for q in train]
excluded = set()
for suite, tests in eval_questions().items():
    scores = process.cdist(queries, list(map(norm, tests)), scorer=fuzz.ratio, workers=-1, score_cutoff=90)
    excluded.update(hashlib.sha256(q.encode()).hexdigest() for q, score in zip(train, scores.max(axis=1))
                    if score >= 90)
    print(suite, len(excluded))
Path("configs/astra-skip.txt").write_text("".join(h + "\n" for h in sorted(excluded)))
