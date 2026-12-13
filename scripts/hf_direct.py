"""Launch and watch scripts/hf_jobs.py steps as Hugging Face Jobs straight from a shell that has HF_TOKEN set.

The same jobs as scripts/hf_launch.py (same images, same setup line), without Modal. The code goes to the
`astra/` folder of CODE_REPO, so it never replaces the code other launches upload to the repo's root.

    export HF_TOKEN=...            # never commit it, never print it
    python scripts/hf_direct.py launch "eval --model Usmish/ministral3-8b-sqlforge --what spider --tag astra-check"
    python scripts/hf_direct.py status <job_id>
    python scripts/hf_direct.py jobs
    python scripts/hf_direct.py spend
    python scripts/hf_direct.py ls evals/

Refuses `merge --publish`: the published model is never written from here (see HANDOFF.md).
"""
import argparse
import os
import re
import shlex
import sys
from datetime import datetime, timezone
from pathlib import Path

from huggingface_hub import HfApi, get_token
from huggingface_hub.utils._pagination import paginate

REPO = Path(__file__).resolve().parent.parent
CODE_REPO = "Usmish/sqlforge-code"
CODE_DIR = "astra"
WORK_REPO = "Usmish/sqlforge-work"
HALO_IMAGE = "public.ecr.aws/whitecircle/halo:hopper-1.3.0"
VLLM_IMAGE = "vllm/vllm-openai:v0.32.0"
CPU_IMAGE = "python:3.12-slim"

PREP = {
    "halo": "pip install -q --upgrade 'typing_extensions>=4.14' 'aiohttp>=3.12' 'whitehalo==1.3.0' pyyaml && "
            "export PYTHONPATH=/workspace:$PYTHONPATH HALO_IN_CONTAINER=1 CUDA_DEVICE_MAX_CONNECTIONS=1 "
            "PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True HALO_DATA_ROOT=/tmp/sqlforge",
    "vllm": "pip install -q 'huggingface_hub>=0.34' peft && export VLLM_USE_FLASHINFER_SAMPLER=0",
    "cpu": "pip install -q 'huggingface_hub>=1.0'",
}
PRICE_PER_HOUR = {"h200": 5.0, "h200x2": 10.0, "a100-large": 2.5, "l40sx1": 1.8, "rtx-pro-6000": 2.75,
                  "cpu-upgrade": 0.03, "cpu-basic": 0.0, "a10g-large": 1.5, "l4x1": 0.8}

api = HfApi()


def _check_limits():
    if datetime.now(timezone.utc) >= datetime(2026, 12, 13, 18, tzinfo=timezone.utc) or spend(report=False) >= 145:
        sys.exit("launch limit reached")


def launch(args, flavor, timeout):
    words = shlex.split(args)
    if words[0] == "merge" or any(w.split("=")[0] in {"--publish", "--keep-tag"} for w in words):
        sys.exit("refused: use an in-job merge spec for evaluation")
    # Use a fresh directory per launch. Reusing one snapshot can change a queued job.
    key = {"eval": "--tag", "sft": "--run", "grpo": "--run"}.get(words[0], "--out")
    if words.count(key) != 1 or words[-1] == key:
        sys.exit(f"expected one {key} astra-... argument")
    name = words[words.index(key) + 1]
    if not re.fullmatch(r"astra-[a-z0-9-]+", name):
        sys.exit("expected a new astra- name")
    code_dir = f"{CODE_DIR}/{name}"
    _check_limits()
    head = api.model_info(CODE_REPO).sha
    if any(p.startswith(code_dir + "/") for p in api.list_repo_files(CODE_REPO, revision=head)):
        sys.exit("code directory already used")
    if words[0] == "eval":
        if any(p == f"evals/{name}.json" or p.startswith(f"evals/items/{name}/")
               for p in api.list_repo_files(WORK_REPO, repo_type="dataset")):
            sys.exit("eval tag already used")
    commit = api.upload_folder(folder_path=str(REPO), path_in_repo=code_dir, repo_id=CODE_REPO,
                               parent_commit=head, allow_patterns=["sqlforge/**", "scripts/**", "configs/**"],
                               ignore_patterns=["**/__pycache__/**"])
    kind = {"mine": "vllm", "sample": "vllm", "teach": "vllm", "distill": "cpu", "concat": "cpu"}.get(words[0], "halo")
    fetch = (f"python3 -c \"from huggingface_hub import snapshot_download as s; "
             f"s('{CODE_REPO}', revision='{commit.oid}', local_dir='/code', allow_patterns=['{code_dir}/*'])\"")
    cmd = f"{PREP[kind]} && {fetch} && cd /code/{code_dir} && python3 scripts/hf_jobs.py {shlex.join(words)}"
    _check_limits()
    job = api.run_job(name=name, image={"halo": HALO_IMAGE, "vllm": VLLM_IMAGE, "cpu": CPU_IMAGE}[kind],
                      command=["bash", "-lc", cmd], flavor=flavor, timeout=timeout,
                      secrets={"HF_TOKEN": get_token()},
                      env={"SCRATCH": "/tmp/sqlforge", "HF_HUB_ENABLE_HF_TRANSFER": "0",
                           "BIRD_TRAIN_MIRROR": os.environ.get("BIRD_TRAIN_MIRROR", "")})
    print(job.id)


def status(job_id, tail, grep):
    stage = api.inspect_job(job_id=job_id).status.stage
    lines = list(api.fetch_job_logs(job_id=job_id)) if stage != "RUNNING" or tail else []
    if grep:
        lines = [line for line in lines if grep in line]
    print(stage)
    print("\n".join(lines)[-tail:])


def jobs(limit):
    rows = sorted(api.list_jobs(), key=lambda j: str(j.created_at), reverse=True)[:limit]
    for j in rows:
        print(f"{j.id} {j.status.stage:<11} {j.flavor:<12} {j.created_at} {j.status.message or ''}")


def spend(report=True):
    """Estimated spend over every job of the account: running seconds times the flavor's hourly price."""
    who = api.whoami()["name"]
    rows = list(paginate(f"https://huggingface.co/api/jobs/{who}", params={},
                         headers={"Authorization": f"Bearer {get_token()}"}))
    by_flavor = {}
    for j in rows:
        secs = (j.get("durations") or {}).get("runningSecs") or 0
        if j["status"]["stage"] == "RUNNING" and j.get("startedAt"):
            started = datetime.fromisoformat(j["startedAt"].replace("Z", "+00:00"))
            secs = (datetime.now(timezone.utc) - started).total_seconds()
        h, n = by_flavor.get(j["flavor"], (0.0, 0))
        by_flavor[j["flavor"]] = (h + secs / 3600, n + 1)
    total = 0.0
    for f, (h, n) in sorted(by_flavor.items()):
        if f not in PRICE_PER_HOUR:
            sys.exit(f"unknown HF price for {f}")
        cost = h * PRICE_PER_HOUR[f]
        total += cost
        if report:
            print(f"{f:<14} {n:>3} jobs {h:7.2f} h  ${cost:7.2f}")
    if report:
        print(f"total ${total:.2f} over {len(rows)} jobs (credits were $150)")
    return total


def ls(prefix, repo, repo_type):
    for f in api.list_repo_files(repo, repo_type=repo_type):
        if f.startswith(prefix):
            print(f)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("astra-modal", help="isolated Modal run using the pinned Halo image, no HF compute")
    p.add_argument("args", help="quoted eval or sft command, or billing")
    p.add_argument("--minutes", type=int, default=12)
    p.add_argument("--detach", action="store_true", help="Submit and print a Modal function call ID")
    p = sub.add_parser("launch")
    p.add_argument("args", help="one hf_jobs.py command line, quoted")
    p.add_argument("--flavor", default="h200")
    p.add_argument("--timeout", default="3h")
    p = sub.add_parser("status")
    p.add_argument("job_id")
    p.add_argument("--tail", type=int, default=3000)
    p.add_argument("--grep", default="")
    p = sub.add_parser("cancel")
    p.add_argument("job_id")
    p = sub.add_parser("jobs")
    p.add_argument("--limit", type=int, default=15)
    sub.add_parser("spend")
    p = sub.add_parser("ls")
    p.add_argument("prefix", nargs="?", default="")
    p.add_argument("--repo", default=WORK_REPO)
    p.add_argument("--repo-type", default="dataset")
    a = ap.parse_args()
    if a.cmd == "astra-modal":
        import runpy
        runner = runpy.run_path(str(REPO / "scripts/astra-modal.py"))
        runner["launch_modal"](a.args, a.minutes, REPO, HALO_IMAGE, _check_limits, detach=a.detach)
    elif a.cmd == "launch":
        launch(a.args, a.flavor, a.timeout)
    elif a.cmd == "status":
        status(a.job_id, a.tail, a.grep)
    elif a.cmd == "cancel":
        api.cancel_job(job_id=a.job_id)
    elif a.cmd == "jobs":
        jobs(a.limit)
    elif a.cmd == "spend":
        spend()
    else:
        ls(a.prefix, a.repo, a.repo_type)


if __name__ == "__main__":
    main()
