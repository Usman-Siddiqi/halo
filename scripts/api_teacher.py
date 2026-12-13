"""Teacher answers from an API model (OpenRouter or Mistral's own API) for the prompts the student still gets wrong.

Reads a rates.jsonl written by hf_jobs.py sample, keeps prompts the student solves at most --max-rate of the time,
asks the teacher --k times per prompt in SQLForge's chat format, and writes --out (the row's database and question,
plus `teacher_texts`). Verification by execution happens in a job (hf_jobs.py distill), where the databases are. Needs
OPENROUTER_API_KEY or MISTRAL_API_KEY; stops at --budget dollars (OpenRouter reports cost) or --max-tokens-total.

    python scripts/api_teacher.py --rates rates.jsonl --out teacher.jsonl --provider mistral --model codestral-2508
"""
import argparse
import json
import os
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from sqlforge.prompt import SYSTEM, user_message  # noqa: E402

URLS = {"openrouter": "https://openrouter.ai/api/v1/chat/completions",
        "mistral": "https://api.mistral.ai/v1/chat/completions"}
KEYS = {"openrouter": "OPENROUTER_API_KEY", "mistral": "MISTRAL_API_KEY"}


def _text(content):
    """Message text; Mistral's reasoning models return a list of parts, of which only "text" parts are the answer."""
    if isinstance(content, list):
        return "".join(p.get("text", "") for p in content if isinstance(p, dict) and p.get("type") == "text")
    return content or ""


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--rates", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--provider", choices=sorted(URLS), default="openrouter")
    ap.add_argument("--model", default="deepseek/deepseek-v4-pro")
    ap.add_argument("--max-tokens-total", type=int, default=0, help="stop after this many prompt+completion tokens")
    ap.add_argument("--k", type=int, default=2)
    ap.add_argument("--max-rate", type=float, default=0.5)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--offset", type=int, default=0, help="skip this many prompts (to resume a run)")
    ap.add_argument("--temperature", type=float, default=0.6)
    ap.add_argument("--budget", type=float, default=5.0)
    ap.add_argument("--workers", type=int, default=24)
    ap.add_argument("--max-new-tokens", type=int, default=4096)
    a = ap.parse_args()

    rows = [r for r in map(json.loads, open(a.rates)) if r["rate"] <= a.max_rate]
    rows = rows[a.offset:]
    if a.limit:
        rows = rows[:a.limit]
    print(f"{len(rows)} prompts at rate <= {a.max_rate}", flush=True)
    key = os.environ[KEYS[a.provider]]
    spent, tokens, lock, stop = [0.0], [0], threading.Lock(), threading.Event()

    def ask(row):
        texts = []
        for _ in range(a.k):
            if stop.is_set():
                break
            body = {"model": a.model, "temperature": a.temperature, "max_tokens": a.max_new_tokens,
                    "messages": [{"role": "system", "content": SYSTEM},
                                 {"role": "user", "content": user_message(row["schema"], row["question"])}]}
            if a.provider == "openrouter":
                body["usage"] = {"include": True}
            for attempt in range(4):
                try:
                    r = requests.post(URLS[a.provider], headers={"Authorization": f"Bearer {key}"}, json=body,
                                      timeout=300)
                    d = r.json()
                    if "choices" in d:
                        texts.append(_text(d["choices"][0]["message"].get("content")))
                        usage = d.get("usage", {})
                        with lock:
                            spent[0] += float(usage.get("cost") or 0)
                            tokens[0] += int(usage.get("total_tokens") or 0)
                            if spent[0] >= a.budget or (a.max_tokens_total and tokens[0] >= a.max_tokens_total):
                                stop.set()
                        break
                    if r.status_code == 429:
                        time.sleep(10)
                except (requests.RequestException, ValueError):
                    pass
                time.sleep(2 ** attempt)
        ids = {k: row[k] for k in ("db", "domain", "db_seed", "question") if k in row}
        return {**ids, "teacher_model": a.model, "teacher_texts": texts}

    done = 0
    with ThreadPoolExecutor(a.workers) as pool, open(a.out, "w") as f:
        for res in pool.map(ask, rows):
            f.write(json.dumps(res) + "\n")
            done += 1
            if done % 100 == 0:
                print(f"{done}/{len(rows)} spent ${spent[0]:.3f} tokens {tokens[0]}", flush=True)
    print(f"done {done} prompts, spent ${spent[0]:.3f} tokens {tokens[0]}", flush=True)


if __name__ == "__main__":
    main()
