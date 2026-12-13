"""Run from the repo root with PYTHONPATH=. to reproduce the paired comparison."""
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

from huggingface_hub import snapshot_download

with tempfile.TemporaryDirectory(prefix="astra-paired-") as scratch:
    base, screen, fresh = "astra-v7-repro", "astra-fix-half-screen", "astra-fix-half-fresh"
    snapshot_download("Usmish/sqlforge-work", repo_type="dataset",
                      allow_patterns=[f"evals/items/{tag}/*" for tag in (base, screen, fresh)], local_dir=scratch)
    root = Path(scratch) / "evals/items"
    combined = root / "astra-fix-half"
    combined.mkdir()
    for tag in (screen, fresh):
        for path in (root / tag).glob("*.jsonl"):
            assert not (combined / path.name).exists()
            shutil.copyfile(path, combined / path.name)
    files = {p.name for p in combined.glob("*.jsonl")}
    assert len(files) == 10 and files == {p.name for p in (root / base).glob("*.jsonl")}
    subprocess.run([sys.executable, "scripts/paired_bootstrap.py", root / base, combined], check=True)
    # Pool separately for the development and confirmation seeds, preserving item pairing.
    import json
    from scripts.paired_bootstrap import report
    from sqlforge.generate import HELDOUT_TEMPLATES

    for label, seeds in (("Development", (0, 1, 2)), ("Fresh", (9001, 9002, 9003))):
        groups = [[json.loads(line) for seed in seeds
                   for line in (folder / f"sqlforge_s{seed}.jsonl").read_text().splitlines()]
                  for folder in (root / base, combined)]
        assert [(x["domain"], x["db_seed"], x["question"]) for x in groups[0]] == [
            (x["domain"], x["db_seed"], x["question"]) for x in groups[1]]
        report(label, *[[x["correct"] for x in group] for group in groups])
        report(label + " unseen", *[[x["correct"] for x in group if x["template"] in HELDOUT_TEMPLATES]
                                   for group in groups])
