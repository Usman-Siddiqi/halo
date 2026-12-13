"""Compare merged evaluation tags to v7 and v8. Run with PYTHONPATH=. from the checkout."""
from functools import cache
import json
from pathlib import Path
import sys

from huggingface_hub import HfApi, hf_hub_download
from sqlforge.generate import HELDOUT_TEMPLATES

REPO = 'Usmish/sqlforge-work'
GENERAL = {'arc': 1172, 'gsm8k': 500, 'mmlu': 1000}


@cache
def read(name):
    filename = hf_hub_download(REPO, 'evals/' + name, revision=revision(), repo_type='dataset')
    if name.endswith('.jsonl'):
        with open(filename) as f:
            return [json.loads(line) for line in f]
    return json.loads(Path(filename).read_text())


@cache
def revision():
    return HfApi().dataset_info(REPO).sha


def reference(suite):
    v7 = 'Usmish_ministral3-8b-sqlforge_general2' if suite in ('arc', 'gsm8k') else 'astra-v7-repro'
    group = 'general' if suite in ('arc', 'gsm8k') else 'fresh' if suite.startswith('sqlforge_s9') else 'screen'
    return v7, 'astra-fix-half-' + group


def report(key, n, counts, flips=''):
    first, current, new = counts
    margin = n // 100 if key in ('arc', 'gsm8k') else 2
    failed = [model for model, baseline in zip(('v7','v8'), counts[:2]) if baseline-new > margin]
    print(f'{key:22} {n:4} {first:4} {current:4} {new:4} {new-first:+4} {new-current:+4}',
          flips, 'FAIL ' + ','.join(failed) if failed else 'within tolerance')


def compare(tag):
    print(tag, '  N   v7   v8  new Δv7 Δv8  gained/lost vs v8')
    for suite in read(tag + '.json'):
        tags = (*reference(suite), tag)
        scores = [read(t + '.json')[suite] for t in tags]
        if suite in GENERAL:
            n = GENERAL[suite]
            report(suite, n, [round(s*n) for s in scores])
            continue
        groups = [read(f'items/{t}/{suite}.jsonl') for t in tags]
        identity = ('question', 'sql', 'db', 'domain', 'db_seed', 'template', 'tier')
        if len({tuple(tuple(row.get(k) for k in identity) for row in group) for group in groups}) != 1:
            raise ValueError(f'{suite} item mismatch')
        for unseen in ([False, True] if suite.startswith('sqlforge') else [False]):
            verdicts = [[bool(r['correct']) for r in group if not unseen or r['template'] in HELDOUT_TEMPLATES]
                        for group in groups]
            n = len(verdicts[0])
            counts = list(map(sum, verdicts))
            metric = 'unseen_template_accuracy' if unseen else 'execution_accuracy'
            if any(round(c/n,4) != (s[metric] if isinstance(s, dict) else s) for c,s in zip(counts,scores)):
                raise ValueError(f'{suite} summary mismatch')
            gained = sum(b and not a for a,b in zip(*verdicts[1:]))
            lost = gained + counts[1] - counts[2]
            report(suite + (' unseen' if unseen else ''), n, counts, f'{gained:3}/{lost:<3}')


if __name__ == '__main__':
    for tag in sys.argv[1:]:
        compare(tag)
