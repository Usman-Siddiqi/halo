"""Train and evaluate the ft-mistral SQLForge entry on Modal, following Halo's human-docs/modal.md.

Setup (once, on your machine):
    pip install -U modal && modal setup
    modal secret create huggingface-secret HF_TOKEN=hf_...
    MODAL_IMAGE_BUILDER_VERSION=2025.06 ...   (or set it in your Modal profile)

Then, from the root of this repo:
    modal run scripts/modal_sqlforge.py::evaluate --seed 0                         # base model score
    modal run scripts/modal_sqlforge.py::train --dataset <you>/sqlforge-train      # ~1 h on one H100
    modal run scripts/modal_sqlforge.py::evaluate --seed 0 --lora /mnt/halo/checkpoints/ministral3-8b-sqlforge-lora/checkpoint-<step>

Every job runs the Halo 1.3.0 that the image holds, which is right for a post-training track: we change no Halo code.
"""
from pathlib import Path

import modal

GPU = "H100"
HALO_IMAGE = "public.ecr.aws/whitecircle/halo:hopper-1.3.0"
BASE = "mistralai/Ministral-3-8B-Instruct-2512-BF16"
REPO = Path(__file__).resolve().parent.parent

app = modal.App("halo-sqlforge")
image = (
    modal.Image.from_registry(HALO_IMAGE)
    .entrypoint([])
    .run_commands("pip install --upgrade 'typing_extensions>=4.14' 'aiohttp>=3.12' 'whitehalo==1.3.0'")
    .env({"PYTHONPATH": "/workspace:/sqlforge_root", "CUDA_DEVICE_MAX_CONNECTIONS": "1",
          "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True", "HF_HOME": "/mnt/halo/hf",
          "HF_DATASETS_CACHE": "/mnt/halo/hf/datasets", "TMPDIR": "/mnt/halo/tmp", "HALO_DATA_ROOT": "/mnt/halo",
          "HALO_IN_CONTAINER": "1"})
    .add_local_dir(REPO / "sqlforge", "/sqlforge_root/sqlforge")
    .add_local_dir(REPO / "configs", "/sqlforge_root/configs")
)
vllm_image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("vllm==0.32.0", "huggingface_hub")
    .env({"HF_HOME": "/mnt/halo/hf", "PYTHONPATH": "/sqlforge_root", "VLLM_USE_FLASHINFER_SAMPLER": "0"})
    .add_local_dir(REPO / "sqlforge", "/sqlforge_root/sqlforge")
)
volume = modal.Volume.from_name("halo-runs", create_if_missing=True, version=2)
SECRETS = [modal.Secret.from_name("huggingface-secret")]


def _dirs():
    for sub in ("hf", "hf/datasets", "tmp", "checkpoints", "evals"):
        (Path("/mnt/halo") / sub).mkdir(parents=True, exist_ok=True)


@app.function(image=image, gpu=GPU, volumes={"/mnt/halo": volume}, secrets=SECRETS, timeout=6 * 3600)
def train(dataset: str, max_steps: int = -1, run_name: str = "ministral3-8b-sqlforge-lora", learning_rate: float = 0.0,
          lora_r: int = 0) -> int:
    import os
    import tempfile

    import yaml
    import whitehalo as wh

    _dirs()
    cfg = yaml.safe_load(open("/sqlforge_root/configs/ft-mistral/ministral3-8b-sqlforge-lora.yaml"))
    cfg["dataset"] = [dataset]
    cfg["output_dir"] = f"/mnt/halo/checkpoints/{run_name}"
    if max_steps > 0:
        cfg["max_steps"] = max_steps
    if learning_rate > 0:
        cfg["learning_rate"] = learning_rate
    if lora_r > 0:
        cfg["lora_r"], cfg["lora_alpha"] = lora_r, 2 * lora_r
    path = Path(tempfile.mkdtemp()) / "sqlforge.yaml"
    path.write_text(yaml.safe_dump(cfg, sort_keys=False))
    os.chdir("/workspace")
    result = wh.sft(wh.ConfigFile(path=path))
    volume.commit()
    return result.returncode


@app.function(image=image, gpu=GPU, volumes={"/mnt/halo": volume}, secrets=SECRETS, timeout=3 * 3600)
def evaluate(seed: int = 0, lora: str = "", model: str = BASE, split: str = "all", dbs_per_domain: int = 10,
             batch_size: int = 32) -> dict:
    import json

    from sqlforge.eval import main

    _dirs()
    tag = (Path(lora).parent.name + "-" + Path(lora).name) if lora else model.split("/")[-1]
    args = ["--backend", "hf", "--model", model, "--seed", str(seed), "--split", split,
            "--dbs-per-domain", str(dbs_per_domain), "--batch-size", str(batch_size),
            "--out", f"/mnt/halo/evals/{tag}-seed{seed}.jsonl"]
    if lora:
        args += ["--lora", lora]
    summary = main(args)
    volume.commit()
    for line in open(f"/mnt/halo/evals/{tag}-seed{seed}.jsonl"):
        row = json.loads(line)
        if not row["correct"]:
            print("WRONG " + json.dumps({k: row[k] for k in ("domain", "template", "question", "sql", "pred_sql")}))
    return summary


@app.function(image=image, volumes={"/mnt/halo": volume}, secrets=SECRETS, timeout=3600)
def build_data(repo: str = "", private: bool = True, name: str = "sqlforge") -> str:
    """Build SQLForge into the volume (/mnt/halo/data/<name>) and, given a repo name, push train.jsonl to the Hub.

    `repo` may be bare ("sqlforge-train"), in which case it goes under the HF_TOKEN's own account.
    Returns the volume path of train.jsonl, which `train --dataset` accepts as is.
    """
    from huggingface_hub import HfApi

    from sqlforge.build_dataset import main

    _dirs()
    out = f"/mnt/halo/data/{name}"
    main(["--out", out])
    volume.commit()
    if repo:
        api = HfApi()
        if "/" not in repo:
            repo = f"{api.whoami()['name']}/{repo}"
        api.create_repo(repo, repo_type="dataset", private=private, exist_ok=True)
        api.upload_file(path_or_fileobj=f"{out}/train.jsonl", path_in_repo="train.jsonl", repo_id=repo,
                        repo_type="dataset")
        print(f"pushed https://huggingface.co/datasets/{repo}")
    return f"{out}/train.jsonl"



@app.function(image=image, gpu=GPU, volumes={"/mnt/halo": volume}, secrets=SECRETS, timeout=3600)
def general(lora: str = "", model: str = BASE, n: int = 1000) -> dict:
    """MMLU regression check (sqlforge.general_check) for the base model or an adapter."""
    from sqlforge.general_check import main

    _dirs()
    args = ["--model", model, "--n", str(n)]
    if lora:
        args += ["--lora", lora]
    return main(args)


def _score_chunk(args):
    from sqlforge.rft import grpo_groups, select

    mode, items, samples, keep_per_prompt = args
    return select(items, samples, keep_per_prompt) if mode == "rft" else grpo_groups(items, samples)


def _score_parallel(mode, items, samples, keep_per_prompt, procs=16):
    """Run select/grpo_groups over database-grouped chunks in worker processes (real databases make execution,
    not generation, the slow part). Counts in the stats are summed; per-template rates are dropped."""
    from collections import Counter
    from multiprocessing import get_context

    groups = {}
    for i, it in enumerate(items):
        groups.setdefault(str(it.get("db_path") or (it["domain"], it.get("db_seed"))), []).append(i)
    chunks, sizes = [[] for _ in range(procs)], [0] * procs
    for idx in sorted(groups.values(), key=len, reverse=True):  # each database stays in one worker
        j = sizes.index(min(sizes))
        chunks[j] += idx
        sizes[j] += len(idx)
    jobs = [(mode, [items[i] for i in c], [samples[i] for i in c], keep_per_prompt) for c in chunks if c]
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


@app.function(image=vllm_image, gpu=GPU, cpu=16, volumes={"/mnt/halo": volume}, secrets=SECRETS, timeout=4 * 3600)
def sample_rft(out: str, dbs_per_domain: int = 200, start: int = 0, k: int = 8, temperature: float = 0.8,
               lora: str = "", model: str = BASE, keep_per_prompt: int = 2, mode: str = "rft",
               source: str = "sqlforge") -> dict:
    """Sample k answers per training prompt with vLLM and write /mnt/halo/data/<out>/train.jsonl: with mode "rft",
    the answers that execute correctly (SFT rows for `train`); with mode "grpo", every mixed-reward group (offline
    GRPO rows). source "spider" samples Spider's training questions instead (all of them; dbs_per_domain and
    start are ignored). Returns row counts; per-template stats go to the log."""
    import json

    from vllm import LLM, SamplingParams

    from sqlforge.prompt import messages
    from sqlforge.rft import write
    from sqlforge.splits import train_items

    _dirs()
    if source == "spider":
        from sqlforge.realdb_eval import train_items as spider_train_items
        items = spider_train_items()
    elif source == "bird":
        from sqlforge.realdb_eval import bird_train_items
        items = bird_train_items()
    else:
        items = train_items(dbs_per_domain, start=start)
    kw = dict(model=model, max_model_len=8192, gpu_memory_utilization=0.9, limit_mm_per_prompt={"image": 0}, seed=0)
    if lora:
        kw.update(enable_lora=True, max_lora_rank=64)
    llm = LLM(**kw)
    lreq = None
    if lora:
        from vllm.lora.request import LoRARequest
        lreq = LoRARequest("adapter", 1, lora)
    outs = llm.chat([messages(it, with_answer=False) for it in items],
                    SamplingParams(n=k, temperature=temperature, top_p=0.95, max_tokens=512, seed=0),
                    lora_request=lreq, use_tqdm=True)
    samples = [[c.text for c in o.outputs] for o in outs]
    rows, stats = _score_parallel(mode, items, samples, keep_per_prompt)
    stats.pop("rates", None)
    write(rows, stats, f"/mnt/halo/data/{out}")
    volume.commit()
    print("RFTSTATS " + json.dumps(stats))
    return {"prompts": stats["prompts"], "rows": stats["rows"]}


@app.function(image=image, gpu=GPU, volumes={"/mnt/halo": volume}, secrets=SECRETS, timeout=3 * 3600)
def realdb(suite: str = "spider", lora: str = "", model: str = BASE, limit: int = 0, batch_size: int = 32) -> dict:
    """Execution accuracy on Spider dev or BIRD Mini-Dev (sqlforge.realdb_eval) for a model or an adapter."""
    from sqlforge.realdb_eval import main

    _dirs()
    tag = (Path(lora).parent.name + "-" + Path(lora).name) if lora else model.split("/")[-1]
    args = ["--suite", suite, "--model", model, "--batch-size", str(batch_size),
            "--out", f"/mnt/halo/evals/{suite}-{tag}.jsonl"]
    if limit:
        args += ["--limit", str(limit)]
    if lora:
        args += ["--lora", lora]
    summary = main(args)
    volume.commit()
    return summary


@app.function(image=image, volumes={"/mnt/halo": volume}, timeout=1800)
def concat_data(sources: list[str], out: str, seed: int = 0, caps: list[int] | None = None) -> int:
    """Shuffle the rows of /mnt/halo/data/<source>/train.jsonl for each source into /mnt/halo/data/<out>/train.jsonl,
    taking at most caps[i] random rows from source i (0 = all). Offline-GRPO rows lose their empty completions, and
    groups that stop being mixed are dropped."""
    import json
    import random

    from sqlforge.rft import drop_empty_completions

    rows = []
    for i, src in enumerate(sources):
        lines = open(f"/mnt/halo/data/{src}/train.jsonl").readlines()
        if caps and caps[i]:
            lines = random.Random(seed).sample(lines, min(caps[i], len(lines)))
        for line in lines:
            row = json.loads(line)
            if "completions" in row:
                row = drop_empty_completions(row)
                if row is None:
                    continue
                row = {k: row[k] for k in ("prompt", "completions", "rewards")}
                line = json.dumps(row) + "\n"
            rows.append(line)
    random.Random(seed).shuffle(rows)
    (Path("/mnt/halo/data") / out).mkdir(parents=True, exist_ok=True)
    with open(f"/mnt/halo/data/{out}/train.jsonl", "w") as f:
        f.writelines(rows)
    volume.commit()
    return len(rows)


@app.function(image=image, gpu=GPU, volumes={"/mnt/halo": volume}, secrets=SECRETS, timeout=3600)
def merge(lora: str, out: str, model: str = BASE) -> str:
    """Merge a LoRA adapter into the base model and save it, with its processor, to /mnt/halo/models/<out>."""
    import torch
    from peft import PeftModel
    from transformers import AutoModelForImageTextToText, AutoProcessor

    _dirs()
    base = AutoModelForImageTextToText.from_pretrained(model, dtype=torch.bfloat16, device_map="cuda")
    merged = PeftModel.from_pretrained(base, lora).merge_and_unload()
    path = f"/mnt/halo/models/{out}"
    merged.save_pretrained(path, safe_serialization=True)
    AutoProcessor.from_pretrained(model).save_pretrained(path)
    volume.commit()
    return path


@app.function(image=image, gpu=GPU, volumes={"/mnt/halo": volume}, secrets=SECRETS, timeout=8 * 3600)
def grpo(model_path: str, dataset: str, run_name: str = "ministral3-8b-sqlforge-grpo", max_steps: int = -1,
         learning_rate: float = 0.0, kl_beta: float = -1.0) -> int:
    """Offline GRPO (LoRA) on prompt/completions/rewards rows, starting from a merged model on the volume."""
    import os
    import tempfile

    import whitehalo as wh
    import yaml

    _dirs()
    cfg = yaml.safe_load(open("/sqlforge_root/configs/ft-mistral/ministral3-8b-sqlforge-grpo.yaml"))
    cfg["model_name_or_path"], cfg["dataset"] = model_path, [dataset]
    cfg["output_dir"] = f"/mnt/halo/checkpoints/{run_name}"
    if max_steps > 0:
        cfg["max_steps"] = max_steps
    if learning_rate > 0:
        cfg["learning_rate"] = learning_rate
    if kl_beta >= 0:
        cfg["kl_beta"] = kl_beta
    path = Path(tempfile.mkdtemp()) / "grpo.yaml"
    path.write_text(yaml.safe_dump(cfg, sort_keys=False))
    os.chdir("/workspace")
    result = wh.grpo(wh.ConfigFile(path=path), mode=wh.GrpoMode.OFFLINE)
    volume.commit()
    return result.returncode


@app.function(image=image, volumes={"/mnt/halo": volume}, secrets=SECRETS, timeout=1800)
def render_grpo_rows(source: str, out: str, model: str = BASE) -> int:
    """Rewrite /mnt/halo/data/<source>/train.jsonl's offline-GRPO rows as text: the prompt rendered by the chat
    template with its generation prompt, each completion as the sampled text. Halo 1.3.0's conversational path
    renders an empty assistant turn, which Ministral 3's template refuses."""
    import json

    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model)
    (Path("/mnt/halo/data") / out).mkdir(parents=True, exist_ok=True)
    n = 0
    with open(f"/mnt/halo/data/{out}/train.jsonl", "w") as f:
        for line in open(f"/mnt/halo/data/{source}/train.jsonl"):
            row = json.loads(line)
            prompt = tok.apply_chat_template(row["prompt"], tokenize=False, add_generation_prompt=True)
            f.write(json.dumps({"prompt": prompt, "completions": [c[0]["content"] for c in row["completions"]],
                                "rewards": row["rewards"]}) + "\n")
            n += 1
    volume.commit()
    return n


@app.function(image=image, timeout=300)
def show_source(path: str, start: int = 1, end: int = 0, grep: str = "") -> int:
    """Print a file of the Halo image (lines start..end, or those containing grep) to the log, for debugging."""
    lines = open(path).read().splitlines()
    for i, line in enumerate(lines, 1):
        if (grep and grep in line) or (not grep and start <= i <= (end or len(lines))):
            print(f"SRC {i}: {line}")
    return len(lines)


@app.function(image=image, volumes={"/mnt/halo": volume}, secrets=SECRETS, timeout=1800)
def check_grpo_rows(dataset: str, model: str = BASE) -> int:
    """Render an offline-GRPO file the way Halo's offline script does and print the rows that fail."""
    import sys
    from functools import partial

    from datasets import load_dataset
    from transformers import AutoTokenizer

    sys.path.insert(0, "/workspace")
    from halo.data.chat_render import render_chat_template
    from halo.data.pipeline.prompt_completion import render_prompt_completions

    tok = AutoTokenizer.from_pretrained(model)
    bad = 0
    for i, row in enumerate(load_dataset("json", data_files=dataset, split="train")):
        try:
            render_prompt_completions(partial(render_chat_template, tok), row["prompt"],
                                      [("completions", c) for c in row["completions"]])
        except Exception as e:  # noqa: BLE001 - collecting failures
            bad += 1
            if bad <= 5:
                print("BADROW", i, repr(row["prompt"])[-200:], repr(row["completions"])[:400], str(e)[:150])
    return bad


@app.function(image=image, volumes={"/mnt/halo": volume}, secrets=SECRETS, timeout=3 * 3600, cpu=4)
def upload(path: str, repo: str, repo_type: str = "model", private: bool = True, path_in_repo: str = "") -> str:
    """Upload a volume folder (a merged model, an adapter or a data folder) to a Hub repo, private by default.
    A bare `repo` goes under the HF_TOKEN's own account."""
    from huggingface_hub import HfApi

    api = HfApi()
    if "/" not in repo:
        repo = f"{api.whoami()['name']}/{repo}"
    api.create_repo(repo, repo_type=repo_type, private=private, exist_ok=True)
    api.upload_folder(folder_path=path, repo_id=repo, repo_type=repo_type, path_in_repo=path_in_repo or None)
    return repo


@app.function(image=image, volumes={"/mnt/halo": volume}, timeout=4 * 3600, cpu=4, memory=16384)
def fetch_bird_train() -> int:
    """Download and unpack BIRD's training databases into the volume; returns how many training questions load."""
    from sqlforge.realdb_eval import bird_train_items

    n = len(bird_train_items())
    volume.commit()
    return n


@app.function(image=image, volumes={"/mnt/halo": volume}, secrets=SECRETS, timeout=3 * 3600, cpu=2)
def upload_file(path: str, repo: str, path_in_repo: str, repo_type: str = "dataset") -> str:
    """Upload one volume file to a private Hub repo (created if missing)."""
    from huggingface_hub import HfApi

    api = HfApi()
    api.create_repo(repo, repo_type=repo_type, private=True, exist_ok=True)
    api.upload_file(path_or_fileobj=path, path_in_repo=path_in_repo, repo_id=repo, repo_type=repo_type)
    return repo
