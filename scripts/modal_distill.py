"""Teacher distillation for SQLForge on Modal (app `halo-sqlforge-distill`, same volume as scripts/modal_sqlforge.py).

    sample: a teacher (e.g. Qwen2.5-Coder-32B, OmniSQL-32B) or the student samples k answers per training prompt;
            execution verdicts go to /mnt/halo/distill/<out>.jsonl (sqlforge.distill.score)
    build:  teacher answers where the student fails + the student's own correct answers -> SFT rows
    train:  LoRA SFT from a merged model on the volume (the current final), via Halo's sft entry point
Evals reuse halo-sqlforge's evaluate/realdb/general with model=<merged path>, lora=<adapter>.
"""
from pathlib import Path

import modal

HALO_IMAGE = "public.ecr.aws/whitecircle/halo:hopper-1.3.0"
BASE = "mistralai/Ministral-3-8B-Instruct-2512-BF16"
REPO = Path(__file__).resolve().parent.parent

app = modal.App("halo-sqlforge-distill")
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


def _items(source, dbs_per_domain, start, limit):
    if source == "sqlforge":
        from sqlforge.splits import train_items
        items = train_items(dbs_per_domain, start=start)
    elif source == "synsql":
        from sqlforge.distill import synsql_items
        items = [it for it in synsql_items() if len(it["schema"]) + len(it["question"]) < 20000]
    elif source == "bird":
        from sqlforge.distill import bird_train_items
        items = [it for it in bird_train_items() if len(it["schema"]) + len(it["question"]) < 20000]  # fits 8k ctx
    else:
        from sqlforge.realdb_eval import train_items as spider_train_items
        items = spider_train_items()
    return items[:limit] if limit else items


def _sample(model, source, out, k, temperature, max_tokens, dbs_per_domain, start, limit, quantization="", lora="",
            defer_score=False):
    import json
    import os

    from vllm import LLM, SamplingParams

    from sqlforge.distill import score
    from sqlforge.prompt import messages

    items = _items(source, dbs_per_domain, start, limit)
    kw = dict(model=model, max_model_len=16384 if quantization else 8192, gpu_memory_utilization=0.9, seed=0)
    if quantization:
        kw["quantization"] = quantization  # fp8 fits a 32B teacher on one H100
    if "inistral" in model or model.startswith("/mnt/halo/models"):
        kw["limit_mm_per_prompt"] = {"image": 0}
    if lora:
        kw.update(enable_lora=True, max_lora_rank=64)
    llm = LLM(**kw)
    lreq = None
    if lora:
        from vllm.lora.request import LoRARequest
        lreq = LoRARequest("adapter", 1, lora)
    outs = llm.chat([messages(it, with_answer=False) for it in items],
                    SamplingParams(n=k, temperature=temperature, top_p=0.95, max_tokens=max_tokens, seed=0),
                    lora_request=lreq, use_tqdm=True)
    samples = [[c.text for c in o.outputs] for o in outs]
    os.makedirs("/mnt/halo/distill/raw", exist_ok=True)
    with open(f"/mnt/halo/distill/raw/{out}.json", "w") as f:
        json.dump(samples, f)
    volume.commit()
    print("SAMPLEEXAMPLE " + repr(samples[0][0][:1500]))
    if defer_score:  # real databases with slow queries: score on CPU with score_raw instead of holding the GPU
        return {"raw": len(samples)}
    rows = score(items, samples)
    os.makedirs("/mnt/halo/distill", exist_ok=True)
    with open(f"/mnt/halo/distill/{out}.jsonl", "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    volume.commit()
    solved = sum(bool(r["sqls"]) for r in rows)
    mean = sum(r["rate"] for r in rows) / max(1, len(rows))
    print("SAMPLESTATS " + json.dumps({"items": len(items), "scored": len(rows), "solved": solved, "mean_rate": mean}))
    return {"scored": len(rows), "solved": solved, "mean_rate": round(mean, 4)}


@app.function(image=vllm_image, gpu="H100", volumes={"/mnt/halo": volume}, secrets=SECRETS, timeout=5 * 3600)
def sample_teacher(model: str, source: str, out: str, k: int = 4, temperature: float = 0.7, max_tokens: int = 2048,
                   dbs_per_domain: int = 200, start: int = 0, limit: int = 0, defer_score: bool = False) -> dict:
    return _sample(model, source, out, k, temperature, max_tokens, dbs_per_domain, start, limit, quantization="fp8",
                   defer_score=defer_score)


@app.function(image=vllm_image, gpu="H100", volumes={"/mnt/halo": volume}, secrets=SECRETS, timeout=4 * 3600)
def sample_student(model: str, source: str, out: str, k: int = 4, temperature: float = 0.7, max_tokens: int = 512,
                   dbs_per_domain: int = 200, start: int = 0, limit: int = 0, lora: str = "",
                   defer_score: bool = False) -> dict:
    return _sample(model, source, out, k, temperature, max_tokens, dbs_per_domain, start, limit, lora=lora,
                   defer_score=defer_score)


@app.function(image=vllm_image, volumes={"/mnt/halo": volume}, secrets=SECRETS, timeout=6 * 3600, cpu=32,
              memory=65536)
def score_raw(source: str, out: str, dbs_per_domain: int = 200, start: int = 0, limit: int = 0) -> dict:
    """Score /mnt/halo/distill/raw/<out>.json (from a defer_score sample) into /mnt/halo/distill/<out>.jsonl."""
    import json

    from sqlforge.distill import score_parallel

    items = _items(source, dbs_per_domain, start, limit)
    samples = json.load(open(f"/mnt/halo/distill/raw/{out}.json"))
    assert len(samples) == len(items), (len(samples), len(items))
    rows = score_parallel(items, samples, workers=30)
    with open(f"/mnt/halo/distill/{out}.jsonl", "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    volume.commit()
    solved = sum(bool(r["sqls"]) for r in rows)
    mean = sum(r["rate"] for r in rows) / max(1, len(rows))
    print("SAMPLESTATS " + json.dumps({"items": len(items), "scored": len(rows), "solved": solved, "mean_rate": mean}))
    return {"scored": len(rows), "solved": solved, "mean_rate": round(mean, 4)}


@app.function(image=image, volumes={"/mnt/halo": volume}, timeout=1800)
def build(pairs: list[list[str]], out: str, max_student_rate: float = 0.5, teacher_per_prompt: int = 2,
          student_per_prompt: int = 1, student_keep_frac: float = 1.0) -> dict:
    """pairs: [[teacher_file, student_file], ...] under /mnt/halo/distill (no .jsonl); rows of all pairs are pooled
    into /mnt/halo/data/<out>/train.jsonl."""
    import json
    import random

    from sqlforge.distill import merge

    total, rows = {}, []
    for i, pair in enumerate(pairs):  # [teacher or "", student] or [teacher, student, student_keep_frac]
        t, s = pair[0], pair[1]
        frac = float(pair[2]) if len(pair) > 2 else student_keep_frac
        part = f"/mnt/halo/tmp/distill-{out}-{i}"
        st = merge(f"/mnt/halo/distill/{t}.jsonl" if t else "", f"/mnt/halo/distill/{s}.jsonl", part, max_student_rate,
                   teacher_per_prompt, student_per_prompt, frac)
        print("BUILDSTATS " + t + " " + json.dumps(st))
        rows += open(f"{part}/train.jsonl").readlines()
        for k_, v in st.items():
            total[k_] = total.get(k_, 0) + v
    random.Random(0).shuffle(rows)
    Path(f"/mnt/halo/data/{out}").mkdir(parents=True, exist_ok=True)
    with open(f"/mnt/halo/data/{out}/train.jsonl", "w") as f:
        f.writelines(rows)
    volume.commit()
    return {k_: v for k_, v in total.items() if not k_.startswith("teacher_") or k_ == "teacher_prompts"}


@app.function(image=image, gpu="H100", volumes={"/mnt/halo": volume}, secrets=SECRETS, timeout=6 * 3600)
def train(dataset: str, model_path: str, run_name: str, learning_rate: float = 2e-5, lora_r: int = 32,
          max_steps: int = -1, epochs: float = 1.0) -> int:
    import os
    import tempfile

    import whitehalo as wh
    import yaml

    cfg = yaml.safe_load(open("/sqlforge_root/configs/ft-mistral/ministral3-8b-sqlforge-lora.yaml"))
    cfg.update(model_name_or_path=model_path, dataset=[dataset], output_dir=f"/mnt/halo/checkpoints/{run_name}",
               learning_rate=learning_rate, lora_r=lora_r, lora_alpha=2 * lora_r, num_train_epochs=epochs)
    if max_steps > 0:
        cfg["max_steps"] = max_steps
    path = Path(tempfile.mkdtemp()) / "distill.yaml"
    path.write_text(yaml.safe_dump(cfg, sort_keys=False))
    os.chdir("/workspace")
    result = wh.sft(wh.ConfigFile(path=path))
    volume.commit()
    return result.returncode


@app.function(image=image, volumes={"/mnt/halo": volume}, timeout=3 * 3600, cpu=4, ephemeral_disk=524288)
def fetch_bird_train(url: str = "https://bird-bench.oss-cn-beijing.aliyuncs.com/train.zip") -> int:
    """Download BIRD's training set into /mnt/halo/bird_train (outer zip, then its nested train_databases.zip)."""
    import glob
    import os
    import shutil
    import subprocess
    import urllib.request
    import zipfile

    os.makedirs("/tmp/bird", exist_ok=True)
    urllib.request.urlretrieve(url, "/tmp/bird/train.zip")
    zipfile.ZipFile("/tmp/bird/train.zip").extractall("/tmp/bird/x")
    os.remove("/tmp/bird/train.zip")
    for z in glob.glob("/tmp/bird/x/**/*.zip", recursive=True):
        zipfile.ZipFile(z).extractall(os.path.dirname(z))
        os.remove(z)
    shutil.rmtree("/mnt/halo/bird_train", ignore_errors=True)
    shutil.copytree("/tmp/bird/x", "/mnt/halo/bird_train")
    volume.commit()
    n = len(glob.glob("/mnt/halo/bird_train/**/*.sqlite", recursive=True))
    print("BIRDFILES", n, subprocess.run(["du", "-sh", "/mnt/halo/bird_train"], capture_output=True, text=True).stdout)
    return n


@app.function(image=image, volumes={"/mnt/halo": volume}, secrets=SECRETS, timeout=3 * 3600, cpu=4,
              ephemeral_disk=524288)
def fetch_synsql(per_kind: int = 2500) -> dict:
    """SynSQL-2.5M databases into /mnt/halo/synsql/databases and a skill-balanced question subset (subset.jsonl)."""
    import glob
    import os
    import zipfile

    from huggingface_hub import hf_hub_download

    from sqlforge.distill import SYNSQL_ROOT, synsql_subset

    z = hf_hub_download("seeklhy/SynSQL-2.5M", "databases.zip", repo_type="dataset", local_dir="/tmp/syn")
    zipfile.ZipFile(z).extractall(f"{SYNSQL_ROOT}/x")
    dbs = glob.glob(f"{SYNSQL_ROOT}/x/**/*.sqlite", recursive=True)
    root = os.path.dirname(os.path.dirname(dbs[0]))
    data = hf_hub_download("seeklhy/SynSQL-2.5M", "data.json", repo_type="dataset", local_dir="/tmp/syn")
    counts = synsql_subset(data, root, f"{SYNSQL_ROOT}/subset.jsonl", per_kind)
    volume.commit()
    print("SYNSQL", len(dbs), root, counts)
    return counts


@app.function(image=image, volumes={"/mnt/halo": volume}, timeout=600)
def ls(path: str) -> int:
    import os
    for root, dirs, files in os.walk(path):
        depth = root[len(path):].count("/")
        if depth > 2:
            continue
        print("LS", root, sorted(files)[:30])
    return 0
