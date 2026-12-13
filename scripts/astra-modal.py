"""Ephemeral, one-job Modal backend for hf_direct.py. No deployments or shared volumes."""
from datetime import datetime, timezone
import os
from pathlib import Path
import re
import shlex
import ssl

STOP = datetime(2026, 12, 13, 18, tzinfo=timezone.utc)


def plan(command, minutes):
    if not 1 <= minutes <= 60:
        raise ValueError("Set a timeout between 1 and 60 minutes")
    words = shlex.split(command)
    if not words or words[0] not in ("sft", "eval", "pairs", "dpo"):
        raise ValueError("Expected eval, sft, dpo or pairs")
    key = {"eval": "--tag", "pairs": "--out", "sft": "--run", "dpo": "--run"}[words[0]]
    if words.count(key) != 1 or words[-1] == key or words.count("--model") != 1:
        raise ValueError("Require a single output and model")
    flags = {"--model", key} | ({"--what"} if words[0] == "eval" else
                                 {"--data", "--save-steps", "--max-steps", "--lr"})
    if words[0] == "pairs":
        flags = {"--model", "--out"}
    if any(w.startswith("--") and w not in flags for w in words):
        raise ValueError(f"Expected one {key}")
    name = words[words.index(key) + 1]
    if not re.fullmatch("astra-[a-z0-9-]+", name):
        raise ValueError("Use an astra name and in-job merged weights")
    model = words[words.index("--model") + 1]
    joint = ("Usmish/ministral3-8b-sqlforge@8037e4ec50f56dc310e0a6825563e696e3f894cc"
             "+soup:0.5*astra-fix/checkpoint-80,0.75*astra-dpo-v8/checkpoint-80")
    if not (words[0] == "eval" and model == joint) and not re.fullmatch(
        r"Usmish/ministral3-8b-sqlforge@[a-f0-9]{40}(?:\+(?:soup:[0-9.]+\*|attention:|mlp:)?astra-[a-z0-9-]+/checkpoint-\d+)?",
        model,
    ):
        raise ValueError("Pin the model and use only an astra adapter")
    if words[0] == "sft" and (words.count("--data") != 1 or
                              words[words.index("--data") + 1] not in ("astra-unused-v8", "astra-wide-v8")):
        raise ValueError("Use only audited astra data")
    if words[0] == "dpo" and (words.count("--data") != 1 or
                              words[words.index("--data") + 1] != "astra-pairs-v8b"):
        raise ValueError("Use audited DPO pairs only")
    return name, words


def committed_cost(rows):
    # All calls in this group were confirmed stopped at 09:51 UTC, Dec 13.
    # Reserve $32 against the observed $29.43 credit delta, plus full outstanding
    # reservations. The independent live workspace gross check still applies.
    closed = {"astra-modal-v8", "astra-bird-v8", "astra-wide-sft", "astra-bird-80-half-dev",
              "astra-wide-100-screen", "astra-wide-150-screen", "astra-wide-200-screen",
              "astra-wide-50-screen", "astra-bird-40-screen", "astra-bird-80-screen",
              "astra-wide-150-half", "astra-bird-80-half", "astra-pairs-v8", "astra-pairs-v8b",
              "astra-dpo-v8", "astra-dpo-80-half", "astra-dpo-80-075", "astra-dpo-80-dev",
              "astra-dpo-80-attention", "astra-dpo-80-mlp"}
    closed.update(f"astra-dpo-{step}-screen" for step in (20, 40, 60, 80))
    # Both follow-up dev checks and the single-merge screen completed before 10:12.
    # Credit delta now $32.09. Allow $36 total, plus all new outstanding reservations.
    closed.update(("astra-dpo-attention-dev", "astra-dpo-075-dev", "astra-joint-screen"))
    return 36 + sum(float(cost) for tag, cost in rows if tag not in closed)


def reserve(name, minutes, total):
    # Allow for slow billing reports. Reserve worst-case cost, including startup, before each run.
    # The original ledger is append-only, including the names of completed jobs.
    import fcntl
    ledger = Path("/tmp/astra-modal-reservations-20261213.tsv")
    with ledger.open("a+") as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        f.seek(0)
        rows = [line.strip().split() for line in f]
        used = committed_cost(rows)
        estimate = (minutes + 6) * 0.12
        if name in {tag for tag, _ in rows}:
            raise SystemExit("Already launched")
        if max(181.35 + used, total) + estimate + 5 > 230:
            raise SystemExit("Insufficient Modal credits")
        f.write(f"{name}\t{estimate:.2f}\n")
        f.flush()
        os.fsync(f.fileno())
        print(f"Reserved up to ${estimate:.2f}, cumulative ${used + estimate:.2f}", flush=True)


def _step(args):
    import subprocess
    import time
    import re
    # No new work if a queued container starts after the cutoff.
    if time.time() >= 1797184800:
        raise RuntimeError("Launch cutoff")
    started = time.monotonic()
    proc = subprocess.Popen(["python3", "-u", "scripts/hf_jobs.py", *args], cwd="/astra",
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    tail, results = [], []
    for line in proc.stdout:
        text = re.sub(r"hf_[a-zA-Z0-9]{18,}", "[redacted]", line.rstrip())
        tail = (tail + [text[-400:]])[-22:]
        if text.startswith("RESULT "):
            results.append(text)
            print(text, flush=True)
    return proc.wait(), results, tail if proc.returncode else [], round(time.monotonic() - started)


def launch_modal(command, minutes, repo, halo_image, check_limits, *, detach=False):
    # grpclib defaults to certifi. In cloud workspaces use the system's trusted CA file.
    if os.environ.get("SSL_CERT_FILE"):
        import certifi
        certifi.where = lambda: ssl.get_default_verify_paths().cafile
    import modal
    from huggingface_hub import HfApi
    ws = modal.Workspace.from_context()
    ws.hydrate()
    if ws.name != os.environ.get("ASTRA_MODAL_WORKSPACE"):
        raise SystemExit("Set ASTRA_MODAL_WORKSPACE to the Modal workspace this job may spend on")
    summary = ws.billing.summary()
    total = float(summary.metered_cost)
    print(f"Modal {ws.name}: metered ${total:.3f}, billed ${summary.billed_cost}", flush=True)
    if command == "billing":
        print(ws.billing.rates())
        return
    name, words = plan(command, minutes)
    check_limits()
    # Include startup, CPU, memory and a billing-delay cushion. Keep $5 for other activity.
    if summary.billed_cost > 0 or max(181.35, total) + (minutes + 6) * 0.12 + 5 > 230:
        raise SystemExit("Insufficient Modal credits or billing no longer covered")
    api = HfApi()
    is_eval = words[0] == "eval"
    mining = words[0] == "pairs"
    target = "Usmish/sqlforge-work" if is_eval or mining else "Usmish/sqlforge-work-ckpt"
    prefixes = (f"evals/{name}.json", f"evals/items/{name}/") if is_eval else (name + "/",)
    if mining:
        prefixes = ("data/" + name + "/",)
    info = api.repo_info(target, repo_type="dataset" if is_eval or mining else "model")
    if not info.private or any(f.rfilename.startswith(prefixes) for f in info.siblings):
        raise SystemExit("Expected a new name in private storage")
    image = (modal.Image.from_registry(halo_image).entrypoint([])
             .run_commands("pip install --upgrade 'typing_extensions>=4.14' 'aiohttp>=3.12' 'whitehalo==1.3.0'")
             .env({"PYTHONPATH": "/workspace:/astra", "CUDA_DEVICE_MAX_CONNECTIONS": "1",
                   "HALO_IN_CONTAINER": "1", "HALO_DATA_ROOT": "/tmp/sqlforge", "SCRATCH": "/tmp/sqlforge",
                   "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True", "HF_HOME": "/tmp/astra-hf"}))
    if mining:
        image = (modal.Image.from_registry("vllm/vllm-openai:v0.32.0").entrypoint([])
                 .run_commands("python3 --version && ln -sf $(command -v python3) /usr/local/bin/python && python --version")
                 .env({"PYTHONPATH": "/astra", "SCRATCH": "/tmp/sqlforge", "HF_HOME": "/tmp/astra-hf",
                       "BIRD_TRAIN_MIRROR": "Usmish/bird-train-dbs", "VLLM_USE_FLASHINFER_SAMPLER": "0"}))
    for folder in ("sqlforge", "configs"):
        image = image.add_local_dir(repo / folder, f"/astra/{folder}", ignore=["**/__pycache__/**"])
    image = image.add_local_file(repo / "scripts/hf_jobs.py", "/astra/scripts/hf_jobs.py")
    app = modal.App(name)
    worker = app.function(name=name, image=image, serialized=True, include_source=False, gpu="H200",
                          max_containers=1, single_use_containers=True, cpu=(2, 8), memory=(8192, 65536),
                          timeout=minutes * 60, startup_timeout=300, retries=0,
                          secrets=[modal.Secret.from_name("huggingface-secret", required_keys=["HF_TOKEN"])])(_step)
    reserve(name, minutes, total)
    from contextlib import nullcontext
    output = nullcontext() if detach else modal.enable_output()
    with output, app.run(detach=detach):
        if datetime.now(timezone.utc) >= STOP:
            raise SystemExit("Launch cutoff")
        print("APP", app.app_id, name, flush=True)
        if detach:
            call = worker.spawn(words)
            print("CALL", call.object_id, flush=True)
            return
        code, results, errors, seconds = worker.remote(words)
        print("RUN_SECONDS", seconds, *results, *errors, sep="\n", flush=True)
        if code or not results:
            raise SystemExit("Modal job failed")
