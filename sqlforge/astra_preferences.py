"""Mine on-policy, executable SQL contrasts on train-only databases."""
from collections import Counter
import json
import random

from .answer import answer
from .answer_eval import vllm_generator
from .astra_mine import train_pools
from .execute import same_result
from .prompt import messages
from .rft import _con, _gold, norm_sql


def pair(chains, row, gold):
    """Prefer greedy vs sampled, then the most frequent alternative on either side."""
    groups = {True: {}, False: {}}
    counts = Counter()
    for index, chain in enumerate(chains):
        attempt = chain[0]
        key = norm_sql(attempt['sql'])
        if not attempt['ok'] or not key or key == norm_sql(row['sql']):
            continue
        ok = same_result(attempt['rows'], gold, row['ordered'])
        groups[ok].setdefault(key, (index, attempt['text']))
        counts[key] += 1
    if not all(groups.values()) or groups[True].keys() & groups[False].keys():
        return None
    def best(group):
        return group[max(group, key=lambda k: (group[k][0] == 0, counts[k]))]
    positive, negative = best(groups[True]), best(groups[False])
    return ({'prompt': messages(row, with_answer=False),
             'chosen': [{'role': 'assistant', 'content': positive[1]}],
             'rejected': [{'role': 'assistant', 'content': negative[1]}]},
            'miss' if negative[0] == 0 else 'retain' if positive[0] == 0 else 'sampled')


def build(model, read, resolve, out):
    rng = random.Random(73)
    stats, data = Counter(), []
    generate = vllm_generator(model, 73, 384)
    for src, pool in train_pools(read):
        if src == 'sqlforge':
            continue
        rng.shuffle(pool)
        pool = [r for r in pool if r['rate'] < 1]
        if src == 'bird':
            pool.sort(key=lambda r: not (0 < r['rate'] <= .75))
            pool = pool[:1850]
        items = []
        for row in pool:
            row['db_path'] = resolve(row['db'])
            items.append(dict(conv=messages(row, False), db=row['db_path'], steps=30_000_000))
        stats[src + '_tried'] = len(items)
        print('RESULT ' + json.dumps(dict(stats)), flush=True)
        cons = {}
        for start in range(0, len(items), 600):
            batch = items[start:start+600]
            chains = answer(generate, batch, k=5, temperature=.95, repair_rounds=0, workers=6)
            for row, attempts in zip(pool[start:start+len(batch)], chains, strict=True):
                ok, gold, _ = _gold(_con(cons, row), row)
                if not ok or not gold:
                    continue
                result = pair(attempts, row, gold)
                if result:
                    item, kind = result
                    data.append(item)
                    stats[src + '_' + kind] += 1
            print('RESULT ' + json.dumps(dict(stats)), flush=True)
        for con in cons.values():
            con.close()
    if not data or len({r['prompt'][1]['content'] for r in data}) != len(data):
        raise ValueError('No contrasts or duplicate prompts')
    rng.shuffle(data)
    stats['pairs'] = len(data)
    out.mkdir(parents=True, exist_ok=False)
    with (out / 'train.jsonl').open('x') as f:
        for row in data:
            f.write(json.dumps(row) + '\n')
    (out / 'stats.json').write_text(json.dumps(stats))
    return stats
