# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: ft-mistral
- Model: mistralai/Ministral-3-8B-Instruct-2512-BF16
- Category (optimization tracks): n/a
- Reference row (optimization tracks): n/a
- Best-use tracks: modal, openrouter, lovable
- Team lead: @Usman-Siddiqi
- Branch of the public fork that holds the final code: work

## What changed and why

SQLForge (`sqlforge/`) generates SQLite databases and English questions from a seed and scores a query only by running it, so every eval seed is a fresh test. We post-trained Ministral 3 8B with Halo (LoRA SFT with `configs/ft-mistral/ministral3-8b-sqlforge-lora.yaml`, offline GRPO with `configs/ft-mistral/ministral3-8b-sqlforge-grpo.yaml`) on data that never uses the reference SQL as a target: first the model's own answers that ran correctly, then five rounds where seven other models answered only the questions the model still missed and only answers that returned the right rows were kept, then a round on the model's own repaired answers. The model now writes SQL that runs and returns the right rows far more often, on our generated databases, on held-out domains and question types, and on Spider and BIRD, while keeping MMLU, ARC and GSM8K within 1.8 points. The pipeline drivers are `scripts/hf_jobs.py` and `scripts/modal_sqlforge.py`; the full account is `docs/writeup.md`.

## Result

SQLForge execution accuracy on fresh databases (seeds 9001, 9002, 9003; 800 questions each; greedy, plain transformers in the public Halo image, one H200): base `mistralai/Ministral-3-8B-Instruct-2512-BF16` 74.0%, ours 96.8%. Training seed 42.

- SQLForge dev seeds 0-2 (2,400): 73.2 → 96.0
- SQLForge fresh, held-out domains (720): 72.4 → 96.3
- SQLForge fresh, held-out question types (423): 53.9 → 84.4
- Spider dev (1,034): 65.0 → 80.9
- Spider-Syn (1,034): 54.3 → 69.3
- Spider-Realistic (508): 62.6 → 74.0
- BIRD Mini-Dev (500): 9.4 → 13.0
- MMLU (1,000): 71.2 → 69.6
- ARC-Challenge (1,172): 90.2 → 90.4
- GSM8K (500): 90.0 → 88.2

## How to reproduce

```bash
python -m sqlforge.eval --model Usmish/ministral3-8b-sqlforge --seed 9001
```

One GPU; we measured on an H200, about 3 minutes per seed. Run it with `--model mistralai/Ministral-3-8B-Instruct-2512-BF16` for the base, and with `--seed 9002` and `--seed 9003` for the other fresh seeds. Every training stage's command is in `docs/writeup.md`, under Reproduce.

## Links

- Write-up: https://huggingface.co/spaces/Usmish/sqlforge-writeup
- Model: https://huggingface.co/Usmish/ministral3-8b-sqlforge
- Training data, every stage: https://huggingface.co/datasets/Usmish/sqlforge-final-train
- Demo (Lovable, base model and ours side by side): https://sqlforge-explorer.lovable.app

## What it builds on

Nothing from another team. Third-party models and datasets, with revisions and licenses, are listed in `docs/writeup.md` under Third-party materials.

## Limits

SQLite only, one question per turn. BIRD-style questions that hinge on stored codes stay hard (13.0 on BIRD Mini-Dev). Held-out SQLForge question types score about 15 points below trained ones. All ten SQLForge domains share one three-table layout, so held-out domains test new names and values; Spider and BIRD test other schemas. Checkpoints were chosen on the dev seeds, Spider dev and BIRD; the fresh seeds only confirmed the chosen candidate. MMLU drops 1.6 points and GSM8K 1.8.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @Usman-Siddiqi, 2026-12-08
