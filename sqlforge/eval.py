"""One-command eval: execution accuracy of a model's SQL on freshly generated databases.

    python -m sqlforge.eval --model mistralai/Ministral-3-8B-Instruct-2512-BF16 --seed 0
    python -m sqlforge.eval --model <base> --lora <adapter dir or Hub id> --seed 1
    python -m sqlforge.eval --backend gold --seed 0          # sanity check, must print 1.0

Backends: hf (default, greedy transformers generate; runs in the plain Halo image), vllm (greedy, needs vLLM), openai (any OpenAI-compatible endpoint, e.g. a
vLLM server or OpenRouter; reads OPENAI_BASE_URL / OPENAI_API_KEY), gold (answers with the gold SQL).
Needs no API key with hf/vllm, so the judges can rerun it as is.
"""
import argparse
import json
import os
import sys
import time
from collections import defaultdict

from .execute import extract_sql, lenient_same_result, run_sql, same_result
from .generate import HELDOUT_TEMPLATES, build_db
from .prompt import messages
from .splits import eval_items


def gen_vllm(args, convs):
    from vllm import LLM, SamplingParams
    kw = dict(model=args.model, max_model_len=4096, seed=args.seed, gpu_memory_utilization=0.85,
              limit_mm_per_prompt={"image": 0})
    if args.lora:
        kw.update(enable_lora=True, max_lora_rank=args.max_lora_rank)
    if args.tokenizer_mode:
        kw["tokenizer_mode"] = args.tokenizer_mode
    llm = LLM(**kw)
    sp = SamplingParams(temperature=0.0, max_tokens=args.max_tokens, seed=args.seed)
    lora = None
    if args.lora:
        from vllm.lora.request import LoRARequest
        lora = LoRARequest("adapter", 1, args.lora)
    outs = llm.chat(convs, sp, lora_request=lora, use_tqdm=True)
    return [o.outputs[0].text for o in outs]


def gen_hf(args, convs):
    import torch
    from transformers import AutoModelForCausalLM, AutoModelForImageTextToText, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(args.model)
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    try:
        model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16, device_map="auto")
    except (ValueError, KeyError):
        model = AutoModelForImageTextToText.from_pretrained(args.model, dtype=torch.bfloat16, device_map="auto")
    if args.lora:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, args.lora)
    model.eval()
    torch.manual_seed(args.seed)
    texts = []
    for i in range(0, len(convs), args.batch_size):
        batch = convs[i:i + args.batch_size]
        enc = tok.apply_chat_template(batch, add_generation_prompt=True, return_tensors="pt", padding=True,
                                      return_dict=True).to(model.device)
        with torch.no_grad():
            out = model.generate(**enc, max_new_tokens=args.max_tokens, do_sample=False)
        texts += tok.batch_decode(out[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)
        print(f"  {len(texts)}/{len(convs)}", file=sys.stderr)
    return texts


def gen_openai(args, convs):
    from concurrent.futures import ThreadPoolExecutor
    from openai import OpenAI
    client = OpenAI(base_url=os.environ.get("OPENAI_BASE_URL"), api_key=os.environ.get("OPENAI_API_KEY", "none"))

    def one(c):
        for attempt in range(5):
            try:
                r = client.chat.completions.create(model=args.model, messages=c, temperature=0,
                                                   max_tokens=args.max_tokens, seed=args.seed)
                return r.choices[0].message.content or ""
            except Exception as e:  # noqa: BLE001 - retry transient API errors
                if attempt == 4:
                    print(f"request failed: {e}", file=sys.stderr)
                    return ""
                time.sleep(2 ** attempt)

    with ThreadPoolExecutor(args.concurrency) as ex:
        return list(ex.map(one, convs))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="mistralai/Ministral-3-8B-Instruct-2512-BF16")
    ap.add_argument("--lora", default=None, help="LoRA adapter path or Hub id (vllm/hf backends)")
    ap.add_argument("--backend", choices=["vllm", "hf", "openai", "gold"], default="hf")
    ap.add_argument("--seed", type=int, default=0, help="selects a fresh set of eval databases")
    ap.add_argument("--split", choices=["heldout", "indist", "all"], default="all")
    ap.add_argument("--dbs-per-domain", type=int, default=10)
    ap.add_argument("--per-db", type=int, default=8)
    ap.add_argument("--max-tokens", type=int, default=512)
    ap.add_argument("--max-lora-rank", type=int, default=64)
    ap.add_argument("--tokenizer-mode", default=None, help="e.g. 'mistral' for vLLM's Mistral tokenizer")
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--concurrency", type=int, default=16)
    ap.add_argument("--out", default=None, help="write per-item predictions as JSONL here")
    ap.add_argument("--system", default=None, help="system prompt override (to score a model in its own format)")
    args = ap.parse_args(argv)

    items = eval_items(args.seed, args.split, args.dbs_per_domain, args.per_db)
    convs = [messages(it, with_answer=False) for it in items]
    if args.system:
        for c in convs:
            c[0]["content"] = args.system
    print(f"{len(items)} eval items (split={args.split}, seed={args.seed})", file=sys.stderr)

    t0 = time.time()
    if args.backend == "gold":
        texts = [f"```sql\n{it['sql']}\n```" for it in items]
    else:
        texts = {"vllm": gen_vllm, "hf": gen_hf, "openai": gen_openai}[args.backend](args, convs)
    gen_s = time.time() - t0

    dbs, per_dom, per_kind, per_tpl, lenient = {}, defaultdict(list), defaultdict(list), defaultdict(list), []
    held = set()
    from .domains import EVAL_DOMAINS
    held.update(EVAL_DOMAINS)
    out_f = open(args.out, "w") if args.out else None
    for it, text in zip(items, texts):
        key = (it["domain"], it["db_seed"])
        if key not in dbs:
            dbs[key] = build_db(*key)[0]
        con = dbs[key]
        sql = extract_sql(text)
        _, gold = run_sql(con, it["sql"])
        ok, pred = run_sql(con, sql)
        hit = bool(ok and same_result(pred, gold, it["ordered"]))
        lenient.append(bool(ok and lenient_same_result(pred, gold, it["ordered"])))
        per_dom[it["domain"]].append(hit)
        per_kind["heldout" if it["domain"] in held else "indist"].append(hit)
        per_kind[it["tier"]].append(hit)
        per_kind["unseen_template" if it["template"] in HELDOUT_TEMPLATES else "seen_template"].append(hit)
        per_tpl[it["template"]].append(hit)
        if out_f:
            out_f.write(json.dumps({**it, "completion": text, "pred_sql": sql, "correct": hit}) + "\n")
    if out_f:
        out_f.close()

    allhits = [h for v in per_dom.values() for h in v]
    acc = lambda v: round(sum(v) / len(v), 4) if v else None  # noqa: E731
    summary = {
        "model": args.model, "lora": args.lora, "backend": args.backend, "seed": args.seed, "split": args.split,
        "n": len(allhits), "execution_accuracy": acc(allhits),
        "heldout_accuracy": acc(per_kind["heldout"]), "indist_accuracy": acc(per_kind["indist"]),
        "core_accuracy": acc(per_kind["core"]), "hard_accuracy": acc(per_kind["hard"]),
        "seen_template_accuracy": acc(per_kind["seen_template"]),
        "unseen_template_accuracy": acc(per_kind["unseen_template"]),
        "lenient_accuracy": acc(lenient),
        "per_domain": {d: acc(v) for d, v in sorted(per_dom.items())},
        "per_template": {t: acc(v) for t, v in sorted(per_tpl.items())}, "generation_seconds": round(gen_s, 1),
    }
    print(json.dumps(summary, indent=2))
    return summary


if __name__ == "__main__":
    main()
