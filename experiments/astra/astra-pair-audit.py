"""Validate mined pairs in a new scratch directory before private DPO use."""
from collections import Counter
import hashlib
import json
from pathlib import Path
import runpy

from huggingface_hub import hf_hub_download
from transformers.utils.chat_template_utils import render_jinja_template
from tokenizers import Tokenizer

from scripts.hf_jobs import _work_file
from sqlforge.astra_mine import train_pools
from sqlforge.execute import extract_sql
from sqlforge.prompt import messages
from sqlforge.rft import norm_sql

REV = '371013937833f2fdc10c266b3de9385fea22f3a1'


def file(name):
    return hf_hub_download('Usmish/ministral3-8b-sqlforge', name, revision=REV)


def main():
    if not __debug__:
        raise ValueError('Audit assertions must be active')
    template = Path(file('chat_template.jinja')).read_text()
    tokenizer = Tokenizer.from_file(file('tokenizer.json'))
    origins = {messages(row, False)[1]['content']: row for source, pool in train_pools(_work_file)
               if source in ('spider', 'bird') for row in pool if row['rate'] < 1}
    stats, keep, seen = Counter(), [], set()
    for item in _work_file('astra-pairs-v8b', 'train.jsonl'):
        assert set(item) == {'prompt','chosen','rejected'}
        key = item['prompt'][1]['content']
        source = origins[key]
        assert messages(source, False) == item['prompt'] and key not in seen
        seen.add(key)
        answers, lengths = [], []
        for side in ('chosen', 'rejected'):
            assistant, = item[side]
            assert assistant['role'] == 'assistant'
            sql = norm_sql(extract_sql(assistant['content']))
            assert sql and sql != norm_sql(source['sql'])
            answers.append(sql)
            texts, _ = render_jinja_template([item['prompt'] + item[side]], chat_template=template,
                                             bos_token='<s>', eos_token='</s>', add_generation_prompt=False)
            text = texts[0]
            assert assistant['content'].strip() in text
            lengths.append(len(tokenizer.encode(text, add_special_tokens=False).ids))
        assert answers[0] != answers[1]
        if max(lengths) > 4080:
            stats['too_long'] += 1
            continue
        stats['max_tokens'] = max(stats['max_tokens'], *lengths)
        stats[source['template']] += 1
        keep.append(item)
    assert keep
    path = Path('astra-dpo-data.jsonl')
    with path.open('x') as f, Path('astra-check.jsonl').open('x') as tmp:
        for item in keep:
            f.write(json.dumps(item) + '\n')
            tmp.write(json.dumps({'messages': item['prompt'] + item['chosen']}) + '\n')
    sha = hashlib.sha256(path.read_bytes()).hexdigest()
    print(dict(stats), len(keep), sha, flush=True)
    runpy.run_path(str(Path(__file__).with_name('astra-unused.py')))['check'](Path('astra-check.jsonl'))
    assert sha == 'bf5ff8b75dd411e5a64504d6d5819ac1790bb5fe389bac5a8cb7ec3609368c19'


if __name__ == '__main__':
    main()
