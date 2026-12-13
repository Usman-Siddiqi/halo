"""Launch a scripts/hf_jobs.py step as a Hugging Face Job, from Modal (where the HF token lives).

    modal deploy scripts/hf_launch.py
    Function.from_name("sqlforge-hf", "launch").spawn("eval --model Usmish/ministral3-8b-sqlforge", "a100-large")

`launch` uploads this repo's sqlforge/, scripts/ and configs/ to CODE_REPO, then starts the job: training on the Halo
image, sampling on the vLLM image, everything else on the Halo image, CPU-only steps (distill, concat) on a slim Python image. `status` returns a job's stage and log tail.
"""
from pathlib import Path

import modal

REPO = Path(__file__).resolve().parent.parent
CODE_REPO = "Usmish/sqlforge-code"
WORK_REPO = "Usmish/sqlforge-work"
HALO_IMAGE = "public.ecr.aws/whitecircle/halo:hopper-1.3.0"
VLLM_IMAGE = "vllm/vllm-openai:v0.32.0"
CPU_IMAGE = "python:3.12-slim"

app = modal.App("sqlforge-hf")
image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("huggingface_hub>=1.0")
    .add_local_dir(REPO / "sqlforge", "/code/sqlforge", ignore=["__pycache__"])
    .add_local_dir(REPO / "scripts", "/code/scripts", ignore=["__pycache__"])
    .add_local_dir(REPO / "configs", "/code/configs")
)
SECRETS = [modal.Secret.from_name("huggingface-secret")]

PREP = {
    "halo": "pip install -q --upgrade 'typing_extensions>=4.14' 'aiohttp>=3.12' 'whitehalo==1.3.0' pyyaml && "
            "export PYTHONPATH=/workspace:$PYTHONPATH HALO_IN_CONTAINER=1 CUDA_DEVICE_MAX_CONNECTIONS=1 "
            "PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True HALO_DATA_ROOT=/tmp/sqlforge",
    "vllm": "pip install -q 'huggingface_hub>=0.34' peft && export VLLM_USE_FLASHINFER_SAMPLER=0",
    "cpu": "pip install -q 'huggingface_hub>=1.0'",
}


@app.function(image=image, secrets=SECRETS, timeout=900)
def launch(args: str, flavor: str = "a100-large", timeout: str = "6h") -> str:
    import os

    from huggingface_hub import HfApi

    api = HfApi()
    api.create_repo(CODE_REPO, private=True, exist_ok=True)
    api.upload_folder(folder_path="/code", repo_id=CODE_REPO, delete_patterns=["*"])
    kind = {"sample": "vllm", "teach": "vllm", "distill": "cpu", "concat": "cpu"}.get(args.split()[0], "halo")
    fetch = (f"python3 -c \"from huggingface_hub import snapshot_download as s; s('{CODE_REPO}', local_dir='/code')\"")
    cmd = f"{PREP[kind]} && {fetch} && cd /code && python3 scripts/hf_jobs.py {args}"
    job = api.run_job(image={"halo": HALO_IMAGE, "vllm": VLLM_IMAGE, "cpu": CPU_IMAGE}[kind], command=["bash", "-lc", cmd],
                      flavor=flavor, timeout=timeout, secrets={"HF_TOKEN": os.environ["HF_TOKEN"]},
                      env={"SCRATCH": "/tmp/sqlforge", "HF_HUB_ENABLE_HF_TRANSFER": "0",
                           "BIRD_TRAIN_MIRROR": "Usmish/bird-train-dbs"})
    return job.id


@app.function(image=image, secrets=SECRETS, timeout=600)
def status(job_id: str, tail: int = 3000, grep: str = "") -> str:
    from huggingface_hub import HfApi

    api = HfApi()
    stage = api.inspect_job(job_id=job_id).status.stage
    lines = list(api.fetch_job_logs(job_id=job_id)) if stage != "RUNNING" or tail else []
    if grep:
        lines = [l for l in lines if grep in l]
    return f"{stage}\n" + "\n".join(lines)[-tail:]


@app.function(image=image, secrets=SECRETS, timeout=600)
def cancel(job_id: str) -> str:
    from huggingface_hub import HfApi

    HfApi().cancel_job(job_id=job_id)
    return "cancelled"


@app.function(image=image, secrets=SECRETS, timeout=600)
def jobs(limit: int = 15) -> str:
    from huggingface_hub import HfApi

    rows = sorted(HfApi().list_jobs(), key=lambda j: str(j.created_at), reverse=True)[:limit]
    return "\n".join(f"{j.id} {j.status.stage:<11} {j.flavor:<12} {j.created_at} {j.status.message or ''}"
                     for j in rows)


@app.function(image=image, secrets=SECRETS, timeout=900)
def fetch(path_in_repo: str, repo: str = WORK_REPO, repo_type: str = "dataset") -> bytes:
    """A file from a private repo (the work dataset by default), for steps that run where the API keys are."""
    from huggingface_hub import hf_hub_download

    return open(hf_hub_download(repo, path_in_repo, repo_type=repo_type), "rb").read()


@app.function(image=image, secrets=SECRETS, timeout=1800)
def copy_files(paths: list, dst_repo: str, dst_prefix: str = "", src_repo: str = WORK_REPO,
               repo_type: str = "dataset") -> str:
    """Copy files between private repos without passing them through the caller: each path keeps its name under
    dst_prefix, with a leading data/ dropped."""
    from huggingface_hub import CommitOperationAdd, HfApi, hf_hub_download

    ops = []
    for p in paths:
        dst = "/".join(x for x in (dst_prefix, p.removeprefix("data/")) if x)
        ops.append(CommitOperationAdd(path_in_repo=dst, path_or_fileobj=hf_hub_download(src_repo, p,
                                                                                        repo_type=repo_type)))
    HfApi().create_commit(dst_repo, operations=ops, repo_type=repo_type, commit_message=f"Add {len(ops)} files")
    return "\n".join(o.path_in_repo for o in ops)


@app.function(image=image, secrets=SECRETS, timeout=900)
def put(data: bytes, path_in_repo: str, repo: str = WORK_REPO, repo_type: str = "dataset") -> str:
    from huggingface_hub import HfApi

    HfApi().upload_file(path_or_fileobj=data, path_in_repo=path_in_repo, repo_id=repo, repo_type=repo_type)
    return path_in_repo


@app.function(image=image, secrets=SECRETS, timeout=3600)
def publish(merged: str, model_repo: str, keep_tag: str) -> str:
    """Tag the model repo's current main as `keep_tag` (the fallback), then replace its weights with merged/<name>
    from the checkpoint repo. Files other than weights and processor files (the model card) are kept."""
    from huggingface_hub import HfApi, snapshot_download

    api = HfApi()
    if keep_tag not in {t.name for t in api.list_repo_refs(model_repo).tags}:
        api.create_tag(model_repo, tag=keep_tag, tag_message=f"previous final, kept as {keep_tag}")
    local = snapshot_download("Usmish/sqlforge-work-ckpt", allow_patterns=[f"merged/{merged}/*"],
                              local_dir="/tmp/pub")
    api.upload_folder(folder_path=f"{local}/merged/{merged}", repo_id=model_repo,
                      delete_patterns=["*.safetensors", "*.safetensors.index.json"],
                      commit_message=f"Replace weights with {merged}")
    return api.model_info(model_repo).sha


@app.function(image=image, secrets=SECRETS, timeout=600)
def storage_report() -> str:
    """Storage used by each of the account's repos (all revisions where the Hub reports it), largest first."""
    from huggingface_hub import HfApi

    api = HfApi()
    me = api.whoami()["name"]
    rows = []
    for kind, repos in (("model", api.list_models(author=me, expand=["private"])),
                        ("dataset", api.list_datasets(author=me, expand=["private"]))):
        for r in repos:
            try:
                info = api.repo_info(r.id, repo_type=kind, expand=["usedStorage"])
                used = info.used_storage or 0
            except Exception:  # noqa: BLE001 - fall back to the current files' sizes
                info = api.repo_info(r.id, repo_type=kind, files_metadata=True)
                used = sum(f.size or 0 for f in info.siblings or [])
            rows.append((used, kind, r.id, r.private))
    rows.sort(reverse=True)
    total = sum(r[0] for r in rows if r[3])
    return f"private total {total / 1e9:.1f} GB\n" + "\n".join(
        f"{u / 1e9:7.2f} GB {k:7} {i} private={p}" for u, k, i, p in rows)


@app.function(image=image, secrets=SECRETS, timeout=900)
def prune_repo(model_repo: str, dry_run: bool = True, delete_path: str = "") -> str:
    """Squash a model repo's main branch to its current files, so superseded weights in older commits stop counting
    toward private storage. Tags would keep old commits alive, so they are deleted first (re-tag after)."""
    from huggingface_hub import HfApi

    api = HfApi()
    refs = api.list_repo_refs(model_repo, include_pull_requests=True)
    commits = api.list_repo_commits(model_repo)
    report = (f"branches {[b.name for b in refs.branches]} tags {[t.name for t in refs.tags]} "
              f"prs {[p.ref for p in (refs.pull_requests or [])]} commits {len(commits)}: "
              + "; ".join(f"{c.commit_id[:8]} {c.title}" for c in commits))
    if dry_run:
        return report
    if delete_path:
        api.delete_folder(delete_path, repo_id=model_repo, commit_message=f"Delete {delete_path}")
    for t in refs.tags:
        api.delete_tag(model_repo, tag=t.name)
    api.super_squash_history(model_repo, branch="main", commit_message="Keep only the current weights")
    return report + f"\nsquashed; now {len(api.list_repo_commits(model_repo))} commit(s)"


@app.function(image=image, secrets=SECRETS, timeout=1800)
def prune_folders(repo: str, folders: list, dry_run: bool = True) -> str:
    """Delete these folders from a model repo in one commit, then squash its history (tags first) so their files
    stop counting toward private storage at the Hub's next recount."""
    from huggingface_hub import CommitOperationDelete, HfApi

    api = HfApi()
    present = {"/".join(f.split("/")[:2]) for f in api.list_repo_files(repo)}
    missing = [f for f in folders if f not in present]
    if missing:
        raise ValueError(f"not in {repo}: {missing}")
    if dry_run:
        return f"would delete {len(folders)} folders; keeping {sorted(present - set(folders))}"
    api.create_commit(repo, operations=[CommitOperationDelete(path_in_repo=f + "/", is_folder=True) for f in folders],
                      commit_message=f"Delete {len(folders)} superseded folders")
    for t in api.list_repo_refs(repo).tags:
        api.delete_tag(repo, tag=t.name)
    api.super_squash_history(repo, branch="main", commit_message="Keep only the current files")
    return f"deleted {len(folders)}; now {len(api.list_repo_commits(repo))} commit(s); files {len(api.list_repo_files(repo))}"


PRICE_PER_HOUR = {"h200": 5.0, "h200x2": 10.0, "a100-large": 2.5, "l40sx1": 1.8, "rtx-pro-6000": 2.75,
                  "cpu-upgrade": 0.03, "cpu-basic": 0.0, "a10g-large": 1.5, "l4x1": 0.8}


@app.function(image=image, secrets=SECRETS, timeout=900)
def spend() -> str:
    """Estimated spend over every job of the account (all pages): running seconds times the flavor's hourly price."""
    from datetime import datetime, timezone

    from huggingface_hub import HfApi, get_token
    from huggingface_hub.utils._pagination import paginate

    who = HfApi().whoami()["name"]
    rows = list(paginate(f"https://huggingface.co/api/jobs/{who}", params={},
                         headers={"Authorization": f"Bearer {get_token()}"}))
    by_flavor, unknown = {}, set()
    for j in rows:
        secs = (j.get("durations") or {}).get("runningSecs") or 0
        if j["status"]["stage"] == "RUNNING" and j.get("startedAt"):
            started = datetime.fromisoformat(j["startedAt"].replace("Z", "+00:00"))
            secs = (datetime.now(timezone.utc) - started).total_seconds()
        f = j["flavor"]
        if f not in PRICE_PER_HOUR:
            unknown.add(f)
        h, n = by_flavor.get(f, (0.0, 0))
        by_flavor[f] = (h + secs / 3600, n + 1)
    total = sum(h * PRICE_PER_HOUR.get(f, 0) for f, (h, _) in by_flavor.items())
    lines = [f"{f:<14} {n:>3} jobs {h:7.2f} h  ${h * PRICE_PER_HOUR.get(f, 0):7.2f}"
             for f, (h, n) in sorted(by_flavor.items())]
    return "\n".join(lines + [f"total ${total:.2f} over {len(rows)} jobs; unpriced flavors: {sorted(unknown)}"])


@app.function(image=image, secrets=SECRETS, timeout=600)
def list_work(prefix: str = "data/", repo: str = WORK_REPO, repo_type: str = "dataset") -> str:
    from huggingface_hub import HfApi

    return "\n".join(f for f in HfApi().list_repo_files(repo, repo_type=repo_type) if f.startswith(prefix))


@app.function(image=image, secrets=SECRETS, timeout=600)
def drop_repo(repo: str, repo_type: str = "dataset") -> str:
    """Delete a whole repo of the account. Space held by a deleted repo leaves the private-storage count at once,
    unlike files removed from a repo's history, which wait for the Hub's recount."""
    from huggingface_hub import HfApi

    HfApi().delete_repo(repo, repo_type=repo_type)
    return f"deleted {repo_type} {repo}"
