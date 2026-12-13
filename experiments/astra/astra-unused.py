"""Recover execution-verified student answers unused in teacher rounds 2–5 and v8.
With --wide, also replay verified answers to fill the Spider and BIRD quotas.
Run in a new scratch folder with PYTHONPATH pointing to the checkout. No model generation.
"""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import random

from huggingface_hub import hf_hub_download
import pandas as pd
from rapidfuzz import process, fuzz

from scripts import audit_overlap as audit
from scripts.hf_jobs import _work_file, _fresh_prefix, WORK_REPO, api
from sqlforge.astra_mine import train_pools, student_row
from sqlforge.execute import extract_sql
from sqlforge.prompt import messages
from sqlforge.rft import norm_sql
from sqlforge.splits import eval_items


def key(row):
    return row['messages'][1]['content'], norm_sql(extract_sql(row['messages'][2]['content']))


def select(wide=False):
    old = {key(r) for name in ('astra-fix-v7','distill-r5','distill-r4','distill-r3','distill-r2b')
           for r in _work_file(name, 'train.jsonl')}
    rows, stats, rng = [], Counter(), random.Random(27)
    for name, pool in train_pools(_work_file):
        rng.shuffle(pool)
        pool.sort(key=lambda r: r['rate'] > .5)
        limit = {'bird': 1344, 'spider': 832, 'sqlforge': 704}[name]
        if wide:
            limit = {'bird': 2600, 'spider': 2600, 'sqlforge': 2800}[name]
        candidates = []
        for r in pool:
            if r['rate'] <= 0 or (name == 'sqlforge' and r['tier'] != 'hard'):
                continue
            sample = student_row(r, r['correct_text'], 'student')
            if not sample or (not wide and key(sample) in old):
                continue
            assert key(sample)[1] == norm_sql(extract_sql(r['correct_text']))
            assert key(sample)[1] != norm_sql(r['sql'])
            candidates.append((key(sample) in old, r, sample))
            if not wide and len(candidates) == limit:
                break
        candidates.sort(key=lambda c: c[0])
        for replay, r, sample in candidates[:limit]:
            if wide:
                stats[name + ('_replay' if replay else '_new')] += 1
            rows.append(sample)
            stats[name] += 1
            stats[name+'_low_rate'] += int(r['rate'] <= .5)
        assert stats[name] == limit
    rng.shuffle(rows)
    assert len({key(r)[0] for r in rows}) == len(rows) == (8000 if wide else 2880)
    return rows, stats


def check(path):
    prompts = {key(r)[0] for r in map(json.loads, path.open())}
    for seed in (0,1,2,9001,9002,9003):
        assert all(messages(item, False)[1]['content'] not in prompts for item in eval_items(seed,'all',10))
    audit.main([str(path)])
    assert not any(json.loads(Path("overlap.json").read_text()).values())
    questions = [audit.norm(audit.question(p)) for p in prompts]
    for repo, split in [('cais/mmlu','all'),('allenai/ai2_arc','ARC-Challenge'),('openai/gsm8k','main')]:
        test = hf_hub_download(repo, f'{split}/test-00000-of-00001.parquet', repo_type='dataset')
        queries = list(map(audit.norm, pd.read_parquet(test, columns=['question']).question))
        seen = process.cdist(queries, questions, scorer=fuzz.ratio, score_cutoff=90, workers=-1)
        print(repo, len(queries), "near matches", int((seen.max(axis=1) >= 90).sum()))
        assert seen.max() < 90


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--store-private', action='store_true')
    parser.add_argument('--wide', action='store_true')
    args = parser.parse_args()
    if not __debug__:
        raise RuntimeError('Audit assertions required')
    rows, stats = select(args.wide)
    out = Path('astra-wide-v8' if args.wide else 'astra-unused-v8')
    out.mkdir()
    path = out / 'train.jsonl'
    path.write_text(''.join(json.dumps(row)+'\n' for row in rows))
    print(stats, hashlib.sha256(path.read_bytes()).hexdigest())
    check(path)
    if args.store_private:
        expected = 'c312bf0d28a3d02d550127d0210690e0a9f9ee3d4aa6a5cca5ce403a9901477a' if args.wide else '73ba73e7c2ab93fc9ba4e9f446286deb7b63ff0bf230dac0917c8538e801d305'
        if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            raise ValueError('Data changed after local review')
        prefix = 'data/' + out.name
        revision = _fresh_prefix(WORK_REPO, prefix, 'dataset')
        commit = api.upload_file(path_or_fileobj=str(path), path_in_repo=prefix+'/train.jsonl',
                                 repo_id=WORK_REPO, repo_type='dataset', parent_commit=revision)
        print('Stored in private work dataset', commit.oid)
