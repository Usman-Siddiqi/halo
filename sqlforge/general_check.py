"""Regression check for general ability, base vs trained: MMLU and ARC-Challenge (multiple choice) and GSM8K (math).

    python -m sqlforge.general_check --model <base> [--lora <adapter>] --suite mmlu --n 1000

Multiple-choice suites score each question by the next-token logits of the option letters after a chat-formatted
prompt (no generation). GSM8K generates greedily and compares the last number of the reply with the reference. Each
sample is a fixed random subset of the test split (all of it when --n is 0 or larger than the split).
"""
import argparse
import json
import random
import re

LETTERS = "ABCDE"
MC_SYSTEM = "Answer the multiple-choice question with a single letter."
MATH_SYSTEM = ("Solve the math problem. Reason step by step, then give the final answer on the last line as "
               "'Answer: <number>'.")


def _mmlu():
    from datasets import load_dataset

    return [(r["question"], r["choices"], r["answer"]) for r in load_dataset("cais/mmlu", "all", split="test")]


def _arc():
    from datasets import load_dataset

    out = []
    for r in load_dataset("allenai/ai2_arc", "ARC-Challenge", split="test"):
        labels = r["choices"]["label"]
        out.append((r["question"], r["choices"]["text"], labels.index(r["answerKey"])))
    return out


def _gsm8k():
    from datasets import load_dataset

    return [(r["question"], None, r["answer"].split("####")[-1].strip().replace(",", ""))
            for r in load_dataset("openai/gsm8k", "main", split="test")]


def _last_number(text):
    tail = text.rsplit("Answer:", 1)[-1]
    nums = re.findall(r"-?\d[\d,]*\.?\d*", tail) or re.findall(r"-?\d[\d,]*\.?\d*", text)
    return nums[-1].replace(",", "").rstrip(".") if nums else None


def _same_number(pred, gold):
    try:
        return pred is not None and abs(float(pred) - float(gold)) < 1e-6
    except ValueError:
        return False


def main(argv=None):
    import torch
    from transformers import AutoModelForCausalLM, AutoModelForImageTextToText, AutoTokenizer

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="mistralai/Ministral-3-8B-Instruct-2512-BF16")
    ap.add_argument("--lora", default=None)
    ap.add_argument("--suite", choices=["mmlu", "arc", "gsm8k"], default="mmlu")
    ap.add_argument("--n", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--max-tokens", type=int, default=512)
    args = ap.parse_args(argv)

    data = {"mmlu": _mmlu, "arc": _arc, "gsm8k": _gsm8k}[args.suite]()
    idx = (random.Random(args.seed).sample(range(len(data)), args.n) if 0 < args.n < len(data)
           else list(range(len(data))))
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
    letter_ids = [tok.encode(c, add_special_tokens=False)[-1] for c in LETTERS]

    convs, gold, n_opts = [], [], []
    for i in idx:
        question, choices, answer = data[i]
        if choices is None:
            convs.append([{"role": "system", "content": MATH_SYSTEM}, {"role": "user", "content": question}])
        else:
            opts = "\n".join(f"{LETTERS[j]}. {c}" for j, c in enumerate(choices))
            ask = ", ".join(LETTERS[:len(choices) - 1]) + f" or {LETTERS[len(choices) - 1]}"
            convs.append([{"role": "system", "content": MC_SYSTEM},
                          {"role": "user", "content": f"{question}\n\n{opts}\n\nAnswer with {ask}."}])
            n_opts.append(len(choices))
        gold.append(answer)
    hits = []
    for b in range(0, len(convs), args.batch_size):
        enc = tok.apply_chat_template(convs[b:b + args.batch_size], add_generation_prompt=True, return_tensors="pt",
                                      padding=True, return_dict=True).to(model.device)
        with torch.no_grad():
            if args.suite == "gsm8k":
                out = model.generate(**enc, max_new_tokens=args.max_tokens, do_sample=False)
                texts = tok.batch_decode(out[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)
                hits += [_same_number(_last_number(t), g) for t, g in zip(texts, gold[b:b + args.batch_size])]
            else:
                logits = model(**enc).logits[:, -1, :]
                for row, g, k in zip(logits, gold[b:b + args.batch_size], n_opts[b:b + args.batch_size]):
                    hits.append(int(row[letter_ids[:k]].argmax()) == g)
    summary = {"model": args.model, "lora": args.lora, "benchmark": args.suite, "n": len(hits),
               "accuracy": round(sum(hits) / len(hits), 4)}
    print(json.dumps(summary))
    return summary


if __name__ == "__main__":
    main()
