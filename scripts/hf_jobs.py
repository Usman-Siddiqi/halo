"""SQLForge steps as Hugging Face Jobs: the same sampling, offline GRPO, merge and eval as scripts/modal_sqlforge.py,
with the Hub as storage instead of a Modal volume.

Each job downloads this code from a private Hub repo (CODE_REPO), runs one step and uploads what it made to WORK_REPO
(a private dataset: data/<name>/, evals/) or CKPT_REPO (a private model repo: <run>/checkpoint-N, merged/<name>).
Launched with scripts/hf_launch.py.

    python scripts/hf_jobs.py sample --model Usmish/ministral3-8b-sqlforge --source spider --out grpo-spider-v3
    python scripts/hf_jobs.py concat --sources grpo-spider-v3 grpo-sqlforge-v3 --caps 0 800 --out grpo-mix-v3
    python scripts/hf_jobs.py grpo --model Usmish/ministral3-8b-sqlforge --data grpo-mix-v3 --run grpo-v3
    python scripts/hf_jobs.py eval --model Usmish/ministral3-8b-sqlforge --lora grpo-v3/checkpoint-400
    python scripts/hf_jobs.py merge --model Usmish/ministral3-8b-sqlforge --lora grpo-v3/checkpoint-400 --out final-v4
"""
import argparse
import json
import os
import random
import re
import sys
from pathlib import Path

from huggingface_hub import HfApi, snapshot_download

WORK_REPO = "Usmish/sqlforge-work"
CKPT_REPO = "Usmish/sqlforge-work-ckpt"
ROOT = Path(__file__).resolve().parent.parent
SCRATCH = Path(os.environ.get("SCRATCH", "/tmp/sqlforge"))
sys.path.insert(0, str(ROOT))

api = HfApi()


def _ensure_repos():
    # repo_exists first: a token scoped to existing repos may not be allowed to call create_repo at all
    if not api.repo_exists(WORK_REPO, repo_type="dataset"):
        api.create_repo(WORK_REPO, repo_type="dataset", private=True)
    if not api.repo_exists(CKPT_REPO):
        api.create_repo(CKPT_REPO, private=True)


def _data(name):
    local = snapshot_download(WORK_REPO, repo_type="dataset", allow_patterns=[f"data/{name}/*"],
                              local_dir=SCRATCH / "work")
    return Path(local) / "data" / name / "train.jsonl"


def _soup(spec):
    """`soup:w1*<run>/checkpoint-N,w2*...` as one adapter whose update is the weighted sum of theirs: the A matrices
    stacked, each B scaled by its weight, rank and alpha summed so alpha/r stays the same. No base model is needed."""
    import torch
    from safetensors.torch import load_file, save_file

    parts = [(float(w), _lora(p)) for w, p in (x.split("*", 1) for x in spec[len("soup:"):].split(","))]
    out = SCRATCH / "soup" / re.sub(r"[^A-Za-z0-9_.-]", "_", spec)
    if (out / "adapter_model.safetensors").exists():
        return str(out)
    cfgs = [json.load(open(Path(p) / "adapter_config.json")) for _, p in parts]
    if any((c["r"], c["lora_alpha"], bool(c.get("use_rslora"))) != (cfgs[0]["r"], cfgs[0]["lora_alpha"], False)
           for c in cfgs):
        raise ValueError("soup needs adapters with one rank and alpha and no rsLoRA")
    if any(c.get("rank_pattern") or c.get("alpha_pattern") for c in cfgs):
        raise ValueError("soup cannot keep alpha/r for adapters with per-module rank or alpha patterns")
    tensors = [load_file(str(Path(p) / "adapter_model.safetensors")) for _, p in parts]
    merged = {}
    for key in tensors[0]:
        if "lora_A" in key:
            merged[key] = torch.cat([t[key] for t in tensors], dim=0)
        elif "lora_B" in key:
            merged[key] = torch.cat([w * t[key].float() for (w, _), t in zip(parts, tensors)], dim=1).to(
                tensors[0][key].dtype)
        else:
            raise ValueError(f"soup cannot combine {key}")
    out.mkdir(parents=True, exist_ok=True)
    save_file(merged, str(out / "adapter_model.safetensors"))
    n = len(parts)
    json.dump({**cfgs[0], "r": cfgs[0]["r"] * n, "lora_alpha": cfgs[0]["lora_alpha"] * n},
              open(out / "adapter_config.json", "w"), indent=2)
    return str(out)


def _component(spec):
    """Keep only attention or MLP contributions in a scratch copy of a language LoRA."""
    import tempfile
    import torch
    from safetensors.torch import load_file, save_file

    part, adapter = spec.split(":", 1)
    if part not in ("attention", "mlp") or not re.fullmatch(r"astra-[a-z0-9-]+/checkpoint-\d+", adapter):
        raise ValueError("Expected attention: or mlp: and an astra checkpoint")
    root = Path(_lora(adapter))
    tensors = load_file(str(root / "adapter_model.safetensors"))
    groups = set()
    for key, value in tensors.items():
        match = re.search(r"\.language_model\.layers\.\d+\.(self_attn|mlp)\.\w+\.lora_([AB])\.weight$", key)
        if not match:
            raise ValueError(f"Unexpected tensor: {key}")
        group = "attention" if match[1] == "self_attn" else "mlp"
        groups.add(group)
        if group != part and match[2] == "B":
            tensors[key] = torch.zeros_like(value)
    if groups != {"attention", "mlp"}:
        raise ValueError("Incomplete adapter")
    out = Path(tempfile.mkdtemp(prefix="astra-component-", dir=SCRATCH))
    save_file(tensors, str(out / "adapter_model.safetensors"))
    (out / "adapter_config.json").write_bytes((root / "adapter_config.json").read_bytes())
    return str(out)


def _lora(path):
    """A Hub adapter as `<run>/checkpoint-N` in CKPT_REPO, downloaded; `soup:...` combines several (see _soup);
    anything else is passed through."""
    if path and path.startswith(("attention:", "mlp:")):
        return _component(path)
    if path and path.startswith("soup:"):
        return _soup(path)
    if not path or os.path.exists(path) or path.count("/") != 1 or not path.split("/")[1].startswith("checkpoint-"):
        return path
    local = snapshot_download(CKPT_REPO, allow_patterns=[f"{path}/*"], local_dir=SCRATCH / "ckpt")
    return str(Path(local) / path)


def _merge_local(model, lora, out):
    """Fold a LoRA adapter into its base model and save the result to `out` (bf16 safetensors plus the processor)."""
    import gc

    import torch
    from peft import PeftModel
    from transformers import AutoModelForImageTextToText, AutoProcessor

    base = AutoModelForImageTextToText.from_pretrained(model, dtype=torch.bfloat16, device_map="cuda")
    PeftModel.from_pretrained(base, lora).merge_and_unload().save_pretrained(str(out), safe_serialization=True)
    AutoProcessor.from_pretrained(model).save_pretrained(str(out))
    del base
    gc.collect()
    torch.cuda.empty_cache()  # a vLLM engine started next in this process needs the memory back


def _lerp_parameters(left, right, t):
    """Blend in fp32, rounding once to the stored dtype. Visit tied parameters once."""
    import math
    import torch

    if not math.isfinite(t):
        raise ValueError("non-finite weight")
    a, b = dict(left.named_parameters()), dict(right.named_parameters())
    if a.keys() != b.keys():
        raise ValueError("different parameter names")
    with torch.no_grad():
        for name, x in a.items():
            y = b[name]
            if x.shape != y.shape or x.dtype != y.dtype or not x.is_floating_point():
                raise ValueError(f"incompatible weights: {name}")
            x.copy_(torch.lerp(x.float(), y.float(), t))


def _lerp_local(spec):
    """lerp:repo@v6,repo@v7,t. Only the job's local scratch holds the blended model."""
    import tempfile

    import torch
    from transformers import AutoModelForImageTextToText, AutoProcessor

    first, second, t = spec.removeprefix("lerp:").split(",")
    model_a, model_b = _model(first), _model(second)
    kwargs = dict(dtype=torch.bfloat16, device_map="cuda")
    left = AutoModelForImageTextToText.from_pretrained(model_a, **kwargs)
    right = AutoModelForImageTextToText.from_pretrained(model_b, **kwargs)
    _lerp_parameters(left, right, float(t))
    SCRATCH.mkdir(parents=True, exist_ok=True)
    out = tempfile.mkdtemp(prefix="astra-lerp-", dir=SCRATCH)
    left.save_pretrained(out, safe_serialization=True)
    AutoProcessor.from_pretrained(model_b).save_pretrained(out)
    return out


def _model(path):
    """A merged model saved by `merge` as merged/<name> in CKPT_REPO, downloaded; `<base>+<run>/checkpoint-N` merges
    that adapter into the base inside the job, so a candidate is usable before it is stored on the Hub; a Hub model id
    is passed through."""
    if path.startswith("lerp:"):
        return _lerp_local(path)
    if "+" in path:
        base, lora = path.split("+", 1)
        out = SCRATCH / "local-merged" / re.sub(r"[^A-Za-z0-9_.-]", "_", path.replace("+", "__"))
        if not (out / "config.json").exists():
            _merge_local(_model(base), _lora(lora), out)
        return str(out)
    if "@" in path:
        repo, revision = path.rsplit("@", 1)
        return snapshot_download(repo, revision=revision)
    if path.startswith("merged/"):
        local = snapshot_download(CKPT_REPO, allow_patterns=[f"{path}/*"], local_dir=SCRATCH / "ckpt")
        return str(Path(local) / path)
    return path


def _score_chunk(args):
    from sqlforge.rft import grpo_groups, select

    mode, items, samples, keep = args
    return select(items, samples, keep) if mode == "rft" else grpo_groups(items, samples)


def _score_parallel(mode, items, samples, keep, procs):
    from collections import Counter
    from multiprocessing import get_context

    groups = {}
    for i, it in enumerate(items):
        groups.setdefault(str(it.get("db_path") or (it["domain"], it.get("db_seed"))), []).append(i)
    chunks, sizes = [[] for _ in range(procs)], [0] * procs
    for idx in sorted(groups.values(), key=len, reverse=True):
        j = sizes.index(min(sizes))
        chunks[j] += idx
        sizes[j] += len(idx)
    jobs = [(mode, [items[i] for i in c], [samples[i] for i in c], keep) for c in chunks if c]
    with get_context("fork").Pool(len(jobs)) as pool:
        parts = pool.map(_score_chunk, jobs)
    rows, stats = [], {}
    for r, st in parts:
        rows += r
        for k, v in st.items():
            if isinstance(v, list):
                stats[k] = stats.get(k, []) + v
            elif isinstance(v, (int, float)):
                stats[k] = stats.get(k, 0) + v
            elif k.startswith("mixed"):
                stats[k] = dict(Counter(stats.get(k, {})) + Counter(v))
    return rows, stats


def sample(a):
    from vllm import LLM, SamplingParams

    from sqlforge.prompt import messages
    from sqlforge.rft import write

    if a.source == "spider":
        from sqlforge.realdb_eval import train_items
        items = train_items()
    elif a.source == "bird":
        from sqlforge.realdb_eval import bird_train_items
        items = bird_train_items()
    else:
        from sqlforge.splits import train_items
        items = train_items(a.dbs_per_domain, start=a.start)
    llm = LLM(model=_model(a.model), max_model_len=8192, gpu_memory_utilization=0.9,
              limit_mm_per_prompt={"image": 0}, seed=0)
    outs = llm.chat([messages(it, with_answer=False) for it in items],
                    SamplingParams(n=a.k, temperature=a.temperature, top_p=0.95, max_tokens=512, seed=0),
                    use_tqdm=True)
    samples = [[c.text for c in o.outputs] for o in outs]
    rows, stats = _score_parallel(a.mode, items, samples, 2, os.cpu_count() or 8)
    out = SCRATCH / "data" / a.out
    rates = stats.pop("rates", [])
    for r in rates:  # a real database is named by source and id, so another job can find its own copy
        if "db_path" in r:
            r["db"] = f"{a.source}:{Path(r.pop('db_path')).parent.name}"
    write(rows, stats, str(out))
    with open(out / "rates.jsonl", "w") as f:
        f.writelines(json.dumps(r) + "\n" for r in rates)
    api.upload_folder(folder_path=str(out), path_in_repo=f"data/{a.out}", repo_id=WORK_REPO, repo_type="dataset")
    print("RESULT " + json.dumps({"prompts": stats["prompts"], "rows": stats["rows"]}))


OMNISQL_PROMPT = """Task Overview:
You are a data science expert. Below, you are provided with a database schema and a natural language question. Your task is to understand the schema and generate a valid SQL query to answer the question.

Database Engine:
SQLite

Database Schema:
{db_details}
This schema describes the database's structure, including tables, columns, primary keys, foreign keys, and any relevant relationships or constraints.

Question:
{question}

Instructions:
- Make sure you only output the information that is asked in the question. If the question asks for a specific column, make sure to only include that column in the SELECT clause, nothing more.
- The generated query should return all of the information asked in the question without any missing or extra information.
- Before generating the final SQL query, please think through the steps of how to write the query.

Output Format:
In your answer, please enclose the generated SQL query in a code block:
```sql
-- Your SQL query
```

Take a deep breath and think step by step to find the correct SQL query."""


XIYAN_PROMPT = """你是一名{dialect}专家，现在需要阅读并理解下面的【数据库schema】描述，以及可能用到的【参考信息】，并运用{dialect}知识生成sql语句回答【用户问题】。
【用户问题】
{question}

【数据库schema】
{db_schema}

【参考信息】
{evidence}

【用户问题】
{question}

```sql"""


def _last_code_block(text):
    import re

    blocks = re.findall(r"```[a-zA-Z]*\n(.*?)```", text or "", re.S)
    return blocks[-1].strip() if blocks else ""


def teach(a):
    """Answers from an open-weight teacher, served by vLLM in the job, for the prompts the student solves at most
    --max-rate of the time; written as data/<out>/teacher.jsonl for `distill`, which verifies them by execution.
    --prompt omnisql or xiyan uses that teacher's own template; only the final SQL is kept."""
    from vllm import LLM, SamplingParams

    from sqlforge.prompt import messages

    rows = [r for name in a.rates for r in _work_file(name, "rates.jsonl") if r["rate"] <= a.max_rate]
    if a.limit:
        rows = random.Random(0).sample(rows, min(a.limit, len(rows)))

    def chat(r):
        if a.prompt == "omnisql":
            return [{"role": "user", "content": OMNISQL_PROMPT.format(db_details=r["schema"], question=r["question"])}]
        if a.prompt == "xiyan":
            question, _, evidence = r["question"].partition("\nHint: ")
            return [{"role": "user", "content": XIYAN_PROMPT.format(dialect="SQLite", db_schema=r["schema"],
                                                                     question=question, evidence=evidence)}]
        return messages(r, with_answer=False)

    def final_sql(text):  # XiYan's template opens the ```sql fence itself, so its reply may hold only the closing one
        if a.prompt == "xiyan" and "```sql" not in text:
            return text.split("```")[0].strip()
        return _last_code_block(text)

    llm = LLM(model=a.model, max_model_len=a.max_model_len, gpu_memory_utilization=0.92, seed=0,
              enable_prefix_caching=True)
    outs = llm.chat([chat(r) for r in rows],
                    SamplingParams(n=a.k, temperature=a.temperature, top_p=0.95, max_tokens=a.max_tokens, seed=0),
                    use_tqdm=True)
    out = SCRATCH / "data" / a.out
    out.mkdir(parents=True, exist_ok=True)
    found = 0
    with open(out / "teacher.jsonl", "w") as f:
        for r, o in zip(rows, outs):
            sqls = [sql for c in o.outputs if (sql := final_sql(c.text))]
            found += bool(sqls)
            ids = {k: r[k] for k in ("db", "domain", "db_seed", "question") if k in r}
            f.write(json.dumps({**ids, "teacher_model": a.model,
                                "teacher_texts": [f"```sql\n{sql}\n```" for sql in sqls]}) + "\n")
    api.upload_folder(folder_path=str(out), path_in_repo=f"data/{a.out}", repo_id=WORK_REPO, repo_type="dataset")
    print("RESULT " + json.dumps({"prompts": len(rows), "with_sql": found}))


def concat(a):
    from sqlforge.rft import drop_empty_completions

    rows = []
    caps = a.caps or [0] * len(a.sources)
    for src, cap in zip(a.sources, caps):
        lines = open(_data(src)).readlines()
        if cap:
            lines = random.Random(0).sample(lines, min(cap, len(lines)))
        for line in lines:
            row = json.loads(line)
            if "completions" in row:
                row = drop_empty_completions(row)
                if row is None:
                    continue
                row = {k: row[k] for k in ("prompt", "completions", "rewards")}
            rows.append(json.dumps(row) + "\n")
    random.Random(0).shuffle(rows)
    out = SCRATCH / "data" / a.out
    out.mkdir(parents=True, exist_ok=True)
    (out / "train.jsonl").write_text("".join(rows))
    api.upload_folder(folder_path=str(out), path_in_repo=f"data/{a.out}", repo_id=WORK_REPO, repo_type="dataset")
    print("RESULT " + json.dumps({"rows": len(rows)}))


def _key(r):
    return f"{r.get('db') or (r['domain'], r['db_seed'])}|{r['question']}"


def _work_file(name, fname):
    local = snapshot_download(WORK_REPO, repo_type="dataset", allow_patterns=[f"data/{name}/{fname}"],
                              local_dir=SCRATCH / "work")
    return [json.loads(line) for line in open(Path(local) / "data" / name / fname)]


def _db_resolver():
    """Maps a rates row's `db` ("spider:<id>" or "bird:<id>") to its SQLite file, fetching each source once."""
    import glob

    from sqlforge.realdb_eval import bird_train_root, spider_root

    roots = {}

    def path(db):
        src, db_id = db.split(":", 1)
        if src not in roots:
            if src == "spider":
                root = spider_root()
                roots[src] = {os.path.basename(d): f"{d}/{os.path.basename(d)}.sqlite"
                              for d in glob.glob(f"{root}/database/*")}
            else:
                roots[src] = {os.path.basename(os.path.dirname(p)): p
                              for p in glob.glob(f"{bird_train_root(str(SCRATCH / 'bird'))}/*/*.sqlite")}
        return roots[src][db_id]
    return path


def _verify_chunk(rows):
    """For each (rate row, [(teacher, text)]): the distinct teacher SQL that returns the gold result."""
    from sqlforge.execute import extract_sql, run_sql, same_result
    from sqlforge.rft import _con, _gold, norm_sql

    dbs, out = {}, []
    for it, answers in rows:
        con = _con(dbs, it)
        ok_gold, gold, steps = _gold(con, it)
        good, by_teacher, verdict = {}, {}, {}
        if ok_gold and gold:
            for teacher, text in answers:
                sql = extract_sql(text)
                key = " ".join(sql.split()).rstrip(";")  # case kept: string literals are case-sensitive
                if key not in verdict:  # teachers often repeat a query; a capped BIRD query can take seconds
                    ok, pred = run_sql(con, sql, steps)
                    verdict[key] = bool(ok and same_result(pred, gold, it["ordered"]))
                hit = verdict[key]
                by_teacher[teacher] = by_teacher.get(teacher, False) or hit
                if hit:
                    good.setdefault(norm_sql(sql), (teacher, sql.strip().rstrip(";").strip()))
        out.append((_key(it), ok_gold and bool(gold), list(good.values()), by_teacher))
    return out


def distill(a):
    """SFT rows for a teacher round: teacher SQL verified by execution on the prompts the student solves at most
    --max-rate of the time, and the student's own correct answer on the rest (capped per rates file)."""
    from collections import Counter, defaultdict
    from multiprocessing import get_context

    from sqlforge.distill import _row
    from sqlforge.execute import extract_sql

    resolve = _db_resolver()
    rates, caps = {}, dict(zip(a.rates, a.student_caps or [0] * len(a.rates)))
    for name in a.rates:
        for r in _work_file(name, "rates.jsonl"):
            r["_src"] = name
            rates[_key(r)] = r
    answers = defaultdict(list)
    for name in a.teachers:
        for t in _work_file(name, "teacher.jsonl"):
            k = _key(t)
            if k in rates and rates[k]["rate"] <= a.max_rate:
                answers[k] += [(t["teacher_model"], text) for text in t["teacher_texts"] if text]
    for k in answers:  # only verified prompts need their database (BIRD's archive is 9 GB)
        if "db" in rates[k]:
            rates[k]["db_path"] = resolve(rates[k]["db"])
    by_db = defaultdict(list)
    for k, ans in answers.items():
        by_db[str(rates[k].get("db_path") or (rates[k]["domain"], rates[k]["db_seed"]))].append((rates[k], ans))
    procs = os.cpu_count() or 8
    chunks = [[] for _ in range(procs)]
    for group in sorted(by_db.values(), key=len, reverse=True):
        min(chunks, key=len).extend(group)
    with get_context("fork").Pool(procs) as pool:
        verdicts = [v for part in pool.map(_verify_chunk, [c for c in chunks if c]) for v in part]
    stats, rows, taught = Counter(), [], set()
    for k, gold_ok, good, by_teacher in verdicts:
        for teacher, hit in by_teacher.items():
            stats[f"tried_{teacher}"] += 1
            stats[f"right_{teacher}"] += hit
        if not good:
            stats[f"unsolved_{rates[k]['_src']}"] += 1
            continue
        taught.add(k)
        stats[f"teacher_prompts_{rates[k]['_src']}"] += 1
        firsts = {}
        for teacher, sql in good:  # one answer per teacher first, so a prompt's rows differ in style
            firsts.setdefault(teacher, sql)
        picks = list(firsts.values()) + [sql for _, sql in good if sql not in firsts.values()]
        rows += [_row(rates[k], sql, "teacher") for sql in picks[:a.teacher_per_prompt]]
    rng = random.Random(0)
    for name in a.rates:
        own = [r for k, r in rates.items() if r["_src"] == name and k not in taught and r.get("correct_text")]
        rng.shuffle(own)
        own = own[:caps[name] or len(own)]
        stats[f"student_prompts_{name}"] = len(own)
        rows += [_row(r, sql, "student") for r in own if (sql := extract_sql(r["correct_text"]).rstrip(";").strip())]
    rng.shuffle(rows)
    out = SCRATCH / "data" / a.out
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "train.jsonl", "w") as f:
        f.writelines(json.dumps(r) + "\n" for r in rows)
    stats["rows"] = len(rows)
    (out / "stats.json").write_text(json.dumps(dict(stats), indent=2))
    api.upload_folder(folder_path=str(out), path_in_repo=f"data/{a.out}", repo_id=WORK_REPO, repo_type="dataset")
    print("RESULT " + json.dumps(dict(stats)))


def _fresh_prefix(repo, prefix, repo_type):
    if not re.fullmatch(r"astra-[a-z0-9-]+", prefix.split("/")[-1]):
        raise ValueError("expected a new astra name")
    info = api.repo_info(repo, repo_type=repo_type)
    if not info.private or any(f.rfilename.startswith(prefix + "/") for f in info.siblings):
        raise ValueError("expected unused prefix in private storage")
    return info.sha


def mine(a):
    if a.cmd == "pairs":
        from sqlforge.astra_preferences import build
    else:
        from sqlforge.astra_mine import build

    prefix = f"data/{a.out}"
    _fresh_prefix(WORK_REPO, prefix, "dataset")
    out = SCRATCH / prefix
    stats = build(_model(a.model), _work_file, _db_resolver(), out)
    api.upload_folder(folder_path=out, path_in_repo=prefix, repo_id=WORK_REPO, repo_type="dataset",
                      parent_commit=_fresh_prefix(WORK_REPO, prefix, "dataset"))
    print("RESULT " + json.dumps(stats))


def _upload_checkpoints(out_dir, run):
    parent = _fresh_prefix(CKPT_REPO, run, "model") if run.startswith("astra-") else None
    for ck in sorted(Path(out_dir).glob("checkpoint-*")):
        # Skip trainer state and the generated model card (which can name a local path).
        commit = api.upload_folder(
            parent_commit=parent, folder_path=str(ck), path_in_repo=f"{run}/{ck.name}", repo_id=CKPT_REPO,
            ignore_patterns=["optimizer.pt", "*.pth", "rng_state*", "scheduler.pt", "README.md"])
        if parent:
            parent = commit.oid


def _halo_run(kind, cfg_path, overrides, run):
    import tempfile

    import whitehalo as wh
    import yaml

    cfg = yaml.safe_load(open(ROOT / cfg_path))
    cfg.update(overrides)
    cfg["output_dir"] = str(SCRATCH / "checkpoints" / run)
    path = Path(tempfile.mkdtemp()) / f"{kind}.yaml"
    path.write_text(yaml.safe_dump(cfg, sort_keys=False))
    os.chdir("/workspace")
    if kind == "grpo":
        result = wh.grpo(wh.ConfigFile(path=path), mode=wh.GrpoMode.OFFLINE)
    elif kind == "dpo":
        result = wh.dpo(wh.ConfigFile(path=path))
    else:
        result = wh.sft(wh.ConfigFile(path=path))
    _upload_checkpoints(cfg["output_dir"], run)
    print("RESULT " + json.dumps({"returncode": result.returncode}))


def grpo(a):
    over = {"model_name_or_path": _model(a.model), "dataset": [str(_data(a.data))]}
    if a.max_steps > 0:
        over["max_steps"] = a.max_steps
    if a.lr > 0:
        over["learning_rate"] = a.lr
    if a.kl >= 0:
        over["kl_beta"] = a.kl
    if a.save_steps > 0:
        over["save_steps"], over["eval_steps"], over["save_total_limit"] = a.save_steps, a.save_steps, 10
    _halo_run("grpo", "configs/ft-mistral/ministral3-8b-sqlforge-grpo.yaml", over, a.run)


def dpo(a):
    import hashlib

    if a.data != "astra-pairs-v8b" or min(a.max_steps, a.save_steps, a.lr) <= 0:
        raise ValueError("Expected audited data and explicit DPO schedule")
    path = _data(a.data)
    if hashlib.sha256(path.read_bytes()).hexdigest() != "bf5ff8b75dd411e5a64504d6d5819ac1790bb5fe389bac5a8cb7ec3609368c19":
        raise ValueError("DPO data has not passed the overlap audit")
    over = {"model_name_or_path": _model(a.model), "dataset": [str(path)],
            "learning_rate": a.lr, "max_steps": a.max_steps, "save_steps": a.save_steps}
    _halo_run("dpo", "configs/ft-mistral/astra-dpo.yaml", over, a.run)


def sft(a):
    over = {"model_name_or_path": _model(a.model), "dataset": [str(_data(a.data))], "lora_r": 32,
            "lora_alpha": 64, "learning_rate": a.lr or 2e-5, "max_length": 4096}  # BIRD prompts run past 2,048
    if a.max_steps > 0:
        over["max_steps"] = a.max_steps
    if a.save_steps > 0:
        over["save_steps"], over["eval_steps"], over["save_total_limit"] = a.save_steps, a.save_steps, 10
    _halo_run("sft", "configs/ft-mistral/ministral3-8b-sqlforge-lora.yaml", over, a.run)


def evaluate(a):
    """Scores each suite in a.what, uploads the summary as evals/<tag>.json and the per-item verdicts (question, gold
    and predicted SQL, correct) as evals/items/<tag>/<suite>.jsonl for paired comparisons."""
    from sqlforge.eval import main as sqlforge_eval
    from sqlforge.general_check import main as mmlu
    from sqlforge.realdb_eval import main as realdb

    model, lora = _model(a.model), _lora(a.lora)
    tag = re.sub(r"[^A-Za-z0-9_.=-]", "_", (a.lora or a.model).replace("/", "_") + (f"_{a.tag}" if a.tag else ""))
    if re.fullmatch(r"astra-[a-z0-9-]+", a.tag):
        tag = a.tag
    extra = (["--lora", lora] if lora else []) + (["--system", a.system] if a.system else [])
    out = SCRATCH / "evals"
    items = out / "items" / tag
    items.mkdir(parents=True, exist_ok=True)
    results = {}
    for what in a.what:
        if what.startswith("sqlforge"):
            for seed in what.split(":")[1].split(","):
                raw = items / f"sqlforge_s{seed}.raw.jsonl"
                r = sqlforge_eval(["--backend", "hf", "--model", model, "--seed", seed, "--batch-size", "32",
                                   "--out", str(raw)] + extra)
                results[f"sqlforge_s{seed}"] = {k: r[k] for k in (
                    "execution_accuracy", "unseen_template_accuracy", "hard_accuracy", "seen_template_accuracy",
                    "heldout_accuracy", "indist_accuracy")}
                with open(raw) as f, open(items / f"sqlforge_s{seed}.jsonl", "w") as g:
                    for line in f:
                        it = json.loads(line)
                        g.write(json.dumps({k: it[k] for k in ("domain", "db_seed", "template", "tier", "question",
                                                               "sql", "pred_sql", "correct")}) + "\n")
                raw.unlink()
        elif what in ("spider", "spider-syn", "spider-realistic", "bird"):
            r = realdb(["--suite", what, "--model", model, "--batch-size", "32", "--out",
                        str(items / f"{what}.jsonl")] + extra)
            results[what] = r["execution_accuracy"]
        elif what in ("mmlu", "arc", "gsm8k"):
            n = {"mmlu": "1000", "arc": "0", "gsm8k": "500"}[what]
            results[what] = mmlu(["--model", model, "--suite", what, "--n", n,
                                  "--batch-size", "32" if what == "gsm8k" else "16"]
                                 + (["--lora", lora] if lora else []))["accuracy"]
        print("RESULT " + json.dumps({"tag": tag, **results}), flush=True)
    (out / f"{tag}.json").write_text(json.dumps(results, indent=2))
    if tag.startswith("astra-"):
        head = api.dataset_info(WORK_REPO).sha
        paths = api.list_repo_files(WORK_REPO, repo_type="dataset", revision=head)
        if any(p == f"evals/{tag}.json" or p.startswith(f"evals/items/{tag}/") for p in paths):
            raise FileExistsError(tag)
        api.upload_folder(folder_path=str(out), path_in_repo="evals", repo_id=WORK_REPO, repo_type="dataset",
                          parent_commit=head, allow_patterns=[f"{tag}.json", f"items/{tag}/*"])
        return
    api.upload_file(path_or_fileobj=str(out / f"{tag}.json"), path_in_repo=f"evals/{tag}.json", repo_id=WORK_REPO,
                    repo_type="dataset")
    api.upload_folder(folder_path=str(items), path_in_repo=f"evals/items/{tag}", repo_id=WORK_REPO,
                      repo_type="dataset")


def merge(a):
    """Merge to CKPT_REPO as merged/<out>, or with --publish straight into that model repo's main, replacing its
    weights and keeping its other files (the model card), so the weights are stored once."""
    out = SCRATCH / "merged" / a.out
    _merge_local(_model(a.model), _lora(a.lora), out)
    if a.publish:
        if a.keep_tag:
            api.create_tag(a.publish, tag=a.keep_tag, tag_message="previous final, kept as the fallback")
        api.upload_folder(folder_path=str(out), repo_id=a.publish, commit_message=f"Replace weights with {a.out}",
                          delete_patterns=["*.safetensors", "*.safetensors.index.json"])
        print("RESULT " + json.dumps({"published": a.publish, "sha": api.model_info(a.publish).sha}))
        return
    api.upload_folder(folder_path=str(out), path_in_repo=f"merged/{a.out}", repo_id=CKPT_REPO)
    print("RESULT " + json.dumps({"merged": f"merged/{a.out}"}))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    miner = sub.add_parser("mine")
    miner.add_argument("--model", required=True)
    miner.add_argument("--out", required=True)
    pairs = sub.add_parser("pairs")
    pairs.add_argument("--model", required=True)
    pairs.add_argument("--out", required=True)
    s = sub.add_parser("sample")
    s.add_argument("--model", required=True)
    s.add_argument("--source", choices=["sqlforge", "spider", "bird"], default="sqlforge")
    s.add_argument("--mode", choices=["grpo", "rft"], default="grpo")
    s.add_argument("--out", required=True)
    s.add_argument("--dbs-per-domain", type=int, default=200)
    s.add_argument("--start", type=int, default=0)
    s.add_argument("--k", type=int, default=8)
    s.add_argument("--temperature", type=float, default=1.0)
    t = sub.add_parser("teach")
    t.add_argument("--model", required=True)
    t.add_argument("--rates", nargs="+", required=True)
    t.add_argument("--out", required=True)
    t.add_argument("--prompt", choices=["ours", "omnisql", "xiyan"], default="ours")
    t.add_argument("--max-rate", type=float, default=0.5)
    t.add_argument("--k", type=int, default=8)
    t.add_argument("--temperature", type=float, default=0.8)
    t.add_argument("--max-tokens", type=int, default=2048)
    t.add_argument("--max-model-len", type=int, default=16384)
    t.add_argument("--limit", type=int, default=0)
    c = sub.add_parser("concat")
    c.add_argument("--sources", nargs="+", required=True)
    c.add_argument("--caps", nargs="+", type=int, default=None)
    c.add_argument("--out", required=True)
    for name in ("grpo", "sft", "dpo"):
        g = sub.add_parser(name)
        g.add_argument("--model", required=True)
        g.add_argument("--data", required=True)
        g.add_argument("--run", required=True)
        g.add_argument("--max-steps", type=int, default=-1)
        g.add_argument("--lr", type=float, default=0.0)
        g.add_argument("--kl", type=float, default=-1.0)
        g.add_argument("--save-steps", type=int, default=0)
    d = sub.add_parser("distill")
    d.add_argument("--rates", nargs="+", required=True)
    d.add_argument("--student-caps", nargs="+", type=int, default=None)
    d.add_argument("--teachers", nargs="+", required=True)
    d.add_argument("--max-rate", type=float, default=0.5)
    d.add_argument("--teacher-per-prompt", type=int, default=2)
    d.add_argument("--out", required=True)
    e = sub.add_parser("eval")
    e.add_argument("--model", required=True)
    e.add_argument("--lora", default="")
    e.add_argument("--what", nargs="+", default=["sqlforge:0,1,2", "spider", "mmlu"])
    e.add_argument("--system", default="", help="system prompt override for the SQL evals")
    e.add_argument("--tag", default="", help="suffix for the result file name")
    m = sub.add_parser("merge")
    m.add_argument("--model", required=True)
    m.add_argument("--lora", required=True)
    m.add_argument("--out", required=True)
    m.add_argument("--publish", default="", help="model repo to put the merged weights in, instead of CKPT_REPO")
    m.add_argument("--keep-tag", default="", help="with --publish: tag the repo's current main first (the fallback)")
    a = ap.parse_args()
    if a.cmd == "dpo" or (a.cmd == "sft" and a.run.startswith("astra-")):
        _fresh_prefix(CKPT_REPO, a.run, "model")
    elif a.cmd not in ("eval", "mine", "pairs"):
        _ensure_repos()
    {"pairs": mine, "mine": mine, "sample": sample, "teach": teach, "concat": concat, "grpo": grpo, "sft": sft, "dpo": dpo, "distill": distill, "eval": evaluate,
     "merge": merge}[a.cmd](a)


if __name__ == "__main__":
    main()
