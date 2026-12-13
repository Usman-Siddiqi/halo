"""Score execution-guided answering (sqlforge.answer) against plain greedy decoding, on SQLForge, Spider dev or
BIRD Mini-Dev, with vLLM. One generation pass scores every variant, so the comparison is on identical samples.

    python -m sqlforge.answer_eval --suite sqlforge --seed 0 --model <model or merged path>
    python -m sqlforge.answer_eval --suite spider --model <model> --k 8 --repair-rounds 2
"""
import argparse
import json
import sys
import time
from collections import defaultdict

from .answer import answer, pick
from .execute import MAX_STEPS, REAL_DB_STEPS, run_sql, same_result
from .prompt import SYSTEM, messages, user_message

VARIANTS = {  # name: pick() keyword arguments
    "greedy": dict(use_samples=False, repair="none"),
    "greedy+fix_errors": dict(use_samples=False, repair="errors"),
    "greedy+fix_all": dict(use_samples=False, repair="all"),
    "vote": dict(use_samples=True, repair="none"),
    "vote+fix_errors": dict(use_samples=True, repair="errors"),
    "vote+fix_all": dict(use_samples=True, repair="all"),
    "vote+fix_all(empty_ok)": dict(use_samples=True, repair="all", prefer_nonempty=False),
}


def sqlforge_items(seed, dbs_per_domain):
    from .generate import HELDOUT_TEMPLATES, build_db
    from .splits import eval_items

    items, cons = [], {}
    for it in eval_items(seed, "all", dbs_per_domain):
        key = f"{it['domain']}:{it['db_seed']}"
        if key not in cons:
            cons[key] = build_db(it["domain"], it["db_seed"])[0]
        tags = ["unseen" if it["template"] in HELDOUT_TEMPLATES else "seen", it["tier"]]
        items.append(dict(conv=messages(it, with_answer=False), db=key, steps=MAX_STEPS, sql=it["sql"],
                          ordered=it["ordered"], tags=tags, question=it["question"]))
    return items, cons


def realdb_items(suite, sample_rows, limit):
    from .realdb_eval import bird_minidev, connect_file, schema_text, spider_dev

    dev = spider_dev() if suite == "spider" else bird_minidev()
    if limit:
        dev = dev[:limit]
    items, cons, schemas = [], {}, {}
    for ex in dev:
        key = ex["db_path"]
        if key not in cons:
            cons[key] = connect_file(key)
            schemas[key] = schema_text(cons[key], sample_rows)
        conv = [{"role": "system", "content": SYSTEM},
                {"role": "user", "content": user_message(schemas[key], ex["question"])}]
        items.append(dict(conv=conv, db=key, steps=REAL_DB_STEPS, sql=ex["sql"], ordered=ex["ordered"],
                          tags=[ex["difficulty"]], question=ex["question"]))
    return items, cons


def vllm_generator(model, seed, max_tokens, lora=None):
    from vllm import LLM, SamplingParams

    kw = dict(model=model, max_model_len=8192, seed=seed, gpu_memory_utilization=0.9,
              limit_mm_per_prompt={"image": 0})
    if lora:
        kw.update(enable_lora=True, max_lora_rank=64)
    llm = LLM(**kw)
    lreq = None
    if lora:
        from vllm.lora.request import LoRARequest
        lreq = LoRARequest("adapter", 1, lora)

    def generate(convs, n, temperature):
        sp = SamplingParams(n=n, temperature=temperature, top_p=1.0 if temperature == 0 else 0.95,
                            max_tokens=max_tokens, seed=seed)
        outs = llm.chat(convs, sp, lora_request=lreq, use_tqdm=False)
        return [[c.text for c in o.outputs] for o in outs]

    return generate


def hf_generator(model, seed, max_tokens, lora=None, batch_size=16):
    """Same contract as vllm_generator, on plain transformers, so it runs in the Halo image (no vLLM)."""
    import torch
    from transformers import AutoModelForCausalLM, AutoModelForImageTextToText, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model)
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    try:
        net = AutoModelForCausalLM.from_pretrained(model, dtype=torch.bfloat16, device_map="auto")
    except (ValueError, KeyError):
        net = AutoModelForImageTextToText.from_pretrained(model, dtype=torch.bfloat16, device_map="auto")
    if lora:
        from peft import PeftModel
        net = PeftModel.from_pretrained(net, lora)
    net.eval()
    torch.manual_seed(seed)

    def generate(convs, n, temperature):
        out, step = [], max(1, batch_size // n)
        for i in range(0, len(convs), step):
            enc = tok.apply_chat_template(convs[i:i + step], add_generation_prompt=True, return_tensors="pt",
                                          padding=True, return_dict=True).to(net.device)
            kw = dict(do_sample=True, temperature=temperature, top_p=0.95) if temperature > 0 else dict(do_sample=False)
            with torch.no_grad():
                gen = net.generate(**enc, max_new_tokens=max_tokens, num_return_sequences=n, **kw)
            texts = tok.batch_decode(gen[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)
            out += [texts[j:j + n] for j in range(0, len(texts), n)]
            print(f"  {len(out)}/{len(convs)}", file=sys.stderr)
        return out

    return generate


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--suite", choices=["sqlforge", "spider", "bird"], default="sqlforge")
    ap.add_argument("--model", default="mistralai/Ministral-3-8B-Instruct-2512-BF16")
    ap.add_argument("--lora", default=None)
    ap.add_argument("--backend", choices=["vllm", "hf"], default="vllm")
    ap.add_argument("--batch-size", type=int, default=32, help="hf backend: sequences per generate call")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--dbs-per-domain", type=int, default=10)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--sample-rows", type=int, default=None, help="example rows per table (default: 3 for bird)")
    ap.add_argument("--k", type=int, default=8, help="sampled queries per question, besides the greedy one")
    ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--repair-rounds", type=int, default=2)
    ap.add_argument("--workers", type=int, default=14, help="processes that execute candidate queries")
    ap.add_argument("--max-tokens", type=int, default=512)
    ap.add_argument("--out", default=None, help="write per-item choices as JSONL here")
    args = ap.parse_args(argv)

    if args.suite == "sqlforge":
        items, cons = sqlforge_items(args.seed, args.dbs_per_domain)
    else:
        sample_rows = args.sample_rows if args.sample_rows is not None else (3 if args.suite == "bird" else 0)
        items, cons = realdb_items(args.suite, sample_rows, args.limit)
    print(f"{len(items)} {args.suite} questions", file=sys.stderr)

    t0 = time.time()
    generate = (vllm_generator(args.model, args.seed, args.max_tokens, args.lora) if args.backend == "vllm" else
                hf_generator(args.model, args.seed, args.max_tokens, args.lora, args.batch_size))
    chains = answer(generate, items, k=args.k, temperature=args.temperature,
                    repair_rounds=args.repair_rounds, workers=args.workers)
    seconds = round(time.time() - t0, 1)

    hits = {v: defaultdict(list) for v in VARIANTS}
    oracle = defaultdict(list)
    out_f = open(args.out, "w") if args.out else None
    for it, ch in zip(items, chains):
        con = cons[it["db"]]
        ok_gold, gold = run_sql(con, it["sql"], it["steps"])
        row = {"question": it["question"], "gold": it["sql"], "tags": it["tags"]}
        for v, kw in VARIANTS.items():
            cand = pick(ch, **kw)
            hit = bool(ok_gold and cand["ok"] and same_result(cand["rows"], gold, it["ordered"]))
            for tag in ["all"] + it["tags"]:
                hits[v][tag].append(hit)
            row[v] = {"sql": cand["sql"], "correct": hit}
        any_hit = bool(ok_gold) and any(a["ok"] and same_result(a["rows"], gold, it["ordered"])
                                        for chain in ch for a in chain)
        for tag in ["all"] + it["tags"]:
            oracle[tag].append(any_hit)
        if out_f:
            row["repairs"] = sum(len(chain) - 1 for chain in ch)
            out_f.write(json.dumps(row) + "\n")
    if out_f:
        out_f.close()

    acc = lambda v: round(100 * sum(v) / len(v), 1)
    summary = {"suite": args.suite, "model": args.model, "lora": args.lora, "seed": args.seed, "n": len(items),
               "k": args.k, "temperature": args.temperature, "repair_rounds": args.repair_rounds,
               "seconds": seconds,
               "accuracy": {v: {t: acc(h) for t, h in sorted(hits[v].items())} for v in VARIANTS},
               "oracle_any_candidate": {t: acc(h) for t, h in sorted(oracle.items())}}
    print("ANSWERSUMMARY " + json.dumps(summary))
    return summary


if __name__ == "__main__":
    main()
