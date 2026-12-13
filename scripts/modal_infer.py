"""Execution-guided answering (sqlforge.answer) on Modal: scores greedy vs. sample-repair-vote on one H100.

    modal deploy scripts/modal_infer.py
    then spawn sqlforge-infer/answer_eval with the sqlforge.answer_eval arguments as a list
"""
from pathlib import Path

import modal

REPO = Path(__file__).resolve().parent.parent

app = modal.App("sqlforge-infer")
image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("vllm==0.32.0", "huggingface_hub")
    .env({"HF_HOME": "/mnt/halo/hf", "PYTHONPATH": "/sqlforge_root", "VLLM_USE_FLASHINFER_SAMPLER": "0"})
    .add_local_dir(REPO / "sqlforge", "/sqlforge_root/sqlforge")
)
volume = modal.Volume.from_name("halo-runs", create_if_missing=True, version=2)


@app.function(image=image, gpu="H100", volumes={"/mnt/halo": volume},
              secrets=[modal.Secret.from_name("huggingface-secret")], timeout=4 * 3600, cpu=16)
def answer_eval(argv: list[str], out: str = "") -> dict:
    from sqlforge.answer_eval import main

    Path("/mnt/halo/evals/answer").mkdir(parents=True, exist_ok=True)
    if out:
        argv = argv + ["--out", f"/mnt/halo/evals/answer/{out}.jsonl"]
    summary = main(argv)
    volume.commit()
    return {v: s["all"] for v, s in summary["accuracy"].items()}


@app.function(image=image, gpu="H100", volumes={"/mnt/halo": volume},
              secrets=[modal.Secret.from_name("huggingface-secret")], timeout=4 * 3600, cpu=16)
def answer_mine(argv: list[str]) -> dict:
    from sqlforge.answer_mine import main

    stats = main(argv)
    volume.commit()
    return stats
