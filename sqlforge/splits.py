"""Deterministic, disjoint seed ranges for every split.

Train databases use seeds [0, 1e6). Eval databases use seeds >= 1e7, derived from the eval seed, so no eval
database (and so no eval item) can come out of the training generator. A new --seed gives fresh eval items.
"""
from .domains import EVAL_DOMAINS, TRAIN_DOMAINS
from .generate import make_items

EVAL_BASE = 10_000_000


def train_items(n_dbs_per_domain: int, per_db: int = 8, start: int = 0):
    out = []
    for dom in TRAIN_DOMAINS:
        for s in range(start, start + n_dbs_per_domain):
            assert s < 1_000_000
            out.extend(make_items(dom, s, per_db, heldout_templates=False))
    return out


def eval_items(seed: int, split: str, n_dbs_per_domain: int, per_db: int = 8):
    """split: 'heldout' (domains never trained on), 'indist' (train domains, fresh databases) or 'all'."""
    doms = {"heldout": EVAL_DOMAINS, "indist": TRAIN_DOMAINS, "all": EVAL_DOMAINS + TRAIN_DOMAINS}[split]
    out = []
    for dom in doms:
        for j in range(n_dbs_per_domain):
            out.extend(make_items(dom, EVAL_BASE + seed * 10_000 + j, per_db))
    return out
