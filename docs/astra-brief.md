# HANDOFF: improve SQLForge 8B before the Halo cutoff

You are a coding agent picking up a fine-tuning project that is already done and published. Your job is to try to
make the model better, **without putting the current entry at risk**. If nothing you try beats the current model
on every test, the right outcome is "no change", and that is fine. Read this whole file before you run anything.

State as of 2026-12-11 20:45 UTC. Things on the Hub may have moved since; check before you trust a number here.

## 1. Hard rules (read first)

Break any of these and the entry can be disqualified or lost. None of them has an exception.

1. **Never write to, overwrite, retag or delete `Usmish/ministral3-8b-sqlforge`** (the published model; its tag
   `final-v6` is the fallback). Never run `hf_jobs.py merge --publish` or `--keep-tag`. `scripts/hf_direct.py`
   refuses both. If you find a better model, report its spec (section 7); Usman publishes it.
2. **Never delete anything** on the Hub: no repo, file, folder, tag or history squash, in any `Usmish/*` repo.
   Never touch `Usmish/sqlforge-final-train` (the published training data).
3. **Write only to new names that start with `astra-`**: data folders `data/astra-*`, runs `astra-*` (their
   checkpoints land in the ckpt repo as `astra-*/checkpoint-N`), eval tags `--tag astra-*`.
4. **No training on anything that is tested.** The judges check for duplicates and test on fresh items. Never
   put in training data: Spider dev, Spider-Syn, Spider-Realistic (both are reworded Spider dev), BIRD Mini-Dev,
   MMLU/ARC/GSM8K items, or SQLForge eval databases (seeds at or above `EVAL_BASE` = 10,000,000 in
   `sqlforge/splits.py`; only ever generate with `splits.train_items`), or the 6 held-out question types
   (`HELDOUT_TEMPLATES` in `sqlforge/generate.py`; `train_items` already excludes them).
5. **Never use the reference (gold) SQL as a training target.** It makes the model memorize (section 4). Training
   rows are the model's own verified answers or a teacher's answers that execute to the gold result.
6. **No outputs of OpenAI models as training data** (OpenAI's terms forbid training competing models on them).
   That includes you: do not write SQL answers or training examples yourself. You write code and run jobs; the
   training text comes from the student model or an allowed open-weight teacher, checked by execution.
7. **No teacher that has seen the answer key.** XiYanSQL-QwenCoder-32B reproduced Spider/BIRD reference SQL
   character for character 29% of the time and its data wrecked unseen types. Never use `teach5-xiyan32b`.
8. **Halo 1.3.0 only.** Training runs through `whitehalo==1.3.0` in `public.ecr.aws/whitecircle/halo:hopper-1.3.0`
   (what `hf_jobs.py sft`/`grpo` already do). Do not upgrade to Halo 1.3.1: judges rerun in the 1.3.0 image.
9. **Do not touch the GitHub repos `Usman-Siddiqi/halo` or `Usman-Siddiqi/halo-private`** (the submission
   repos), the Modal apps, or `docs/writeup.md` / `docs/model_card.md` / `docs/dataset_card.md`. In this repo,
   commit only on your own branch (`astra/experiments`), never on `main` or any `claude/*` branch.
10. **Money**: about **$30 of Hugging Face credit** is left and nothing else. Check `python scripts/hf_direct.py
    spend` before every launch; stop launching when the total passes **$145**. No other paid service.
11. **Deadline**: stop launching jobs by **Dec 13 18:00 UTC** and hand back by **Dec 13 20:00 UTC** (12:00 PT).
    The hard cutoff is Dec 14 07:59 UTC; Usman needs the time after your hand-back to publish.
12. Secrets: never print, log, commit or upload a token. `.env` is git-ignored; keep it that way.

## 2. The goal and where things stand

**Competition**: White Circle's Halo Competition, track `ft-mistral`. Post-train Ministral 3 8B
(`mistralai/Ministral-3-8B-Instruct-2512-BF16`) for a task we chose: **SQLForge**, execution-checked text-to-SQL
on SQLite. Scored on generated databases with held-out domains and question types, and on real benchmarks.
Full story and method: `docs/writeup.md` (read it; do not edit it).

**Current final: v7**, published at `Usmish/ministral3-8b-sqlforge` main (private, sha `8037e4ec`). Fallback:
tag `final-v6` on the same repo. v7 = v6 + LoRA `distill-r5/checkpoint-150`, merged to bf16.

Every number is greedy decoding, plain transformers (`--backend hf`), our prompt (`sqlforge/prompt.py`).

| Test | Base | v6 | **v7 (beat this)** |
|---|---|---|---|
| SQLForge seed 0 / 1 / 2 | 72.6 / 74.4 / 72.6 | 95.75 / 96.25 / 95.63 | **95.87 / 95.63 / 95.87** (mean 95.79) |
| … unseen types, seeds 0 / 1 / 2 | ~52 | 78.1 / 82.6 / 79.5 | **79.5 / 79.5 / 80.8** |
| SQLForge fresh 9001 / 9002 / 9003 | 74.0 mean | 97.25 / 96.88 / 95.87 | **97.25 / 97.0 / 95.75** (96.67, unseen 83.3) |
| Spider dev (1,034) | 65.0 | 79.98 | **80.75** |
| Spider-Syn (1,034) | 54.3 | 68.96 | **69.44** |
| Spider-Realistic (508) | 62.6 | 74.02 | **74.02** |
| BIRD Mini-Dev (500) | 9.4 | 12.2 | **12.2** |
| MMLU (1,000) | 71.2 | 69.3 | **69.7** |
| ARC-Challenge / GSM8K (500) | 90.2 / 90.0 | | **90.3 / 88.4** |

The fresh seeds 9001-9003 are the closest thing to the judges' fresh items. They never picked a checkpoint; keep
it that way (screen on seed 0 + Spider + BIRD, confirm on everything).

## 3. Adopt rule

A candidate replaces v7 **only if it is level or better on every row of the table above** (SQLForge seeds 0-2
and their unseen share, fresh seeds 9001-9003 and their unseen share, Spider, Syn, Realistic, BIRD, MMLU; ARC and
GSM8K, run with `--what arc gsm8k` on the final candidate only, must not drop more than 1 point). "Level" means within 2 questions. A gain on one test bought with a loss
on another is a reject. Always score the **merged** candidate through the in-job merge spec
`Usmish/ministral3-8b-sqlforge+astra-<run>/checkpoint-N` (that is exactly what would be published; an adapter
on top via `--lora` scores a few questions higher than the merge, so it overstates).

## 4. What has been tried (and what it taught)

Pipeline so far: base → RFT r1 → RFT r2 → offline GRPO → teacher rounds 1-5. Each stage is a LoRA (r32, alpha 64,
attention + MLP of the language model only, lr 2e-5 cosine, 32 rows/step, max_length 4096) merged before the next.

| Stage | Data | SQLForge | Unseen | Spider | MMLU |
|---|---|---|---|---|---|
| Base | | 73.2 | 52.6 | 65.0 | 71.2 |
| RFT r1 | own correct answers on SQLForge | 90.4 | 60.5 | 72.2 | 67.2 |
| RFT r2 | resampled from r1, 40k rows | 93.9 | 72.4 | 71.7 | 68.4 |
| Offline GRPO | on-policy groups, 809 SQLForge + 2,182 Spider-train | 93.6 | 68.9 | 75.2 | 69.5 |
| Teacher r1 | OmniSQL-32B + Qwen2.5-Coder-32B, 15,151 rows | 94.5 | 73.5 | 78.6 | 69.2 |
| Teacher r2 | 4 API teachers (Spider + BIRD train misses), 10,679 | 94.9 | 75.1 | 79.9 | 69.0 |
| Teacher r3 | same, 9,768 | 95.2 | 76.4 | 80.0 | 69.6 |
| Teacher r4 | OmniSQL-32B in-job + all earlier answers, 10,042 | 95.9 | 80.1 | 80.0 | 69.3 |
| Teacher r5 (v7) | same teachers on v6's misses, 9,814 | 95.8 | 79.9 | 80.8 | 69.7 |

A teacher round: sample the student 8 times (T=1) on Spider-train and BIRD-train questions (`sample --mode rft`
writes `rates.jsonl`, the share right per question); teachers answer the questions the student gets right at most
4 of 8 times; `distill` keeps teacher SQL that executes to the gold rows, plus the student's own correct answers on
everything else (capped 3,000 Spider / 3,000 SQLForge / 1,500 BIRD); SFT 250 steps, keep checkpoint 150.

What failed, do not repeat:
- **SFT on gold SQL**: seen types 100%, unseen types 53% → 20%, Spider down. It memorizes the reference style.
- **GRPO on groups sampled from an older model**: Spider up, unseen types −9. On-policy groups only cost −3.
  A second on-policy GRPO round from v3 did not pay (Spider 78.6, SQLForge s0 95.5 → 94.8). Online GRPO is not
  possible here (Halo needs a separate vLLM server container; one HF job is one container).
- **XiYan teacher** (rule 7): s0 95.8 → 94.3, unseen 78 → 70.
- **Adapter soups**: average of round-4 checkpoints 100-250 scored s0 95.1 vs 95.8, unseen −3.
- **Full epochs**: overcook unseen types; step 150 of ~250-466 was best in every round.
- **More teacher rounds**: plateaued; r5 changed each test by a few questions. A plain r6 is unlikely to pay.
- Mining SQLForge train prompts: useless, the model already solves 8,392 of 8,400.

What works but is not in the headline: answer-time sampling + repair + voting (`sqlforge/answer*.py`) lifts
SQLForge s0 94.5 → 97.0, Spider 75.8 → 80.1, BIRD 11.4 → 19.0. The scored model must answer greedily in one shot,
so it is a bonus row only, but it is also a good source of training data (idea B).

## 5. Layout

**This repo** (`Usman-Siddiqi/HaloCompUsman`, private): `sqlforge/` (generator, prompt, execution scoring, evals,
RFT/distill row builders, answer-time checking), `scripts/hf_jobs.py` (every job step), `scripts/hf_direct.py`
(launcher for you), `configs/ft-mistral/*.yaml` (Halo SFT and offline GRPO configs), `docs/` (write-up, cards).
`scripts/hf_launch.py` and `scripts/modal_*.py` are the Modal-side launchers; you do not need them.

**Hugging Face** (account `Usmish`, all private):

| Repo | What | You may |
|---|---|---|
| `Usmish/ministral3-8b-sqlforge` (model) | published v7; tag `final-v6` | read only |
| `Usmish/sqlforge-final-train` (dataset) | published training data, every stage | read only |
| `Usmish/sqlforge-work` (dataset) | `data/<name>/` (rates, teacher answers, train rows), `evals/<tag>.json`, `evals/items/<tag>/<suite>.jsonl` | add `astra-*` |
| `Usmish/sqlforge-work-ckpt` (model) | LoRA ckpts `distill-r{2b,3,4,5}/checkpoint-150` | add `astra-*` |
| `Usmish/sqlforge-code` (model) | code the jobs download; yours goes under `astra/` | `hf_direct.py` writes it |

Useful files in `Usmish/sqlforge-work` `data/`: rates of v6 `rates-spider-v6` (970 questions ≤0.5, 490 never
solved) and `rates-bird-v6` (1,598 ≤0.5, 721 never), `rates-sqlforge-v3`; teacher answers
`teach-{spider,bird}-{dsflash,glm53,mlarge,mmedium}`, `teach3-spider-{dsflash,dspro,glm53,mmedium}`,
`teach3-bird-{dsflash,mmedium}`, `teach4-omni32b` (15 allowed files); `distill-r2a`..`distill-r5` (train rows).
There are no v7 rates yet. Find v7's eval files with `python scripts/hf_direct.py ls evals/` (look for `v7` and
`distill-r5_checkpoint-150` in the names; `eval-final-v7-published` was a quick s0+Spider check).

Hub private storage is capped at 100 GB and the counter lags by hours. A merged model is 17.85 GB: **do not store
merged models**; use the in-job merge spec. LoRA checkpoints are small and fine.

## 6. How to run things

Setup on your machine (no GPU needed; everything heavy runs as a Hugging Face Job):

```bash
git clone https://github.com/Usman-Siddiqi/HaloCompUsman && cd HaloCompUsman
git checkout claude/project-thread-2qlwlw && git checkout -b astra/experiments
pip install 'huggingface_hub>=1.0'
export HF_TOKEN=...        # given by Usman; never echo it
python scripts/hf_direct.py jobs && python scripts/hf_direct.py spend
```

Every job is one `hf_jobs.py` command line. `hf_direct.py launch` uploads your working copy's `sqlforge/`,
`scripts/`, `configs/` to `Usmish/sqlforge-code/astra/` and starts the job on the right image (Halo image for
sft/grpo/eval/merge, vLLM image for sample/teach, slim Python for distill/concat). Default flavor `h200` ($5/h;
it starts at once, `a100-large` $2.50/h often waits for hardware). Default timeout 3h.

```bash
# screen a candidate (merged in the job): ~10-15 min
python scripts/hf_direct.py launch "eval --model Usmish/ministral3-8b-sqlforge+astra-r1/checkpoint-150 --what sqlforge:0 spider bird --tag astra-r1-150-screen"
# full check, ~20-25 min, ~$2
python scripts/hf_direct.py launch "eval --model Usmish/ministral3-8b-sqlforge+astra-r1/checkpoint-150 --what sqlforge:0,1,2 sqlforge:9001,9002,9003 spider spider-syn spider-realistic bird mmlu --tag astra-r1-150-full"
# student rates on Spider / BIRD train (vLLM): needed by teach/distill
python scripts/hf_direct.py launch "sample --model Usmish/ministral3-8b-sqlforge --source spider --mode rft --out astra-rates-spider-v7"
python scripts/hf_direct.py launch "sample --model Usmish/ministral3-8b-sqlforge --source bird --mode rft --out astra-rates-bird-v7"
# build SFT rows (BIRD verification needs the 9 GB BIRD archive: run distill on --flavor h200, not cpu)
python scripts/hf_direct.py launch "distill --rates astra-rates-spider-v7 rates-sqlforge-v3 astra-rates-bird-v7 --student-caps 3000 3000 1500 --teachers <the 15 allowed files> --out astra-distill-r6"
# Halo SFT from v7, ~30 min
python scripts/hf_direct.py launch "sft --model Usmish/ministral3-8b-sqlforge --data astra-distill-r6 --run astra-r6 --save-steps 50 --max-steps 250"
# watch
python scripts/hf_direct.py status <job_id> --grep RESULT
python scripts/hf_direct.py status <job_id> --tail 4000
```

Each step prints a `RESULT {...}` line at the end; evals also upload `evals/<tag>.json` and per-item verdicts.
Paired comparison against v7: download both `evals/items/<tag>/` folders and run
`python scripts/paired_bootstrap.py <v7 items dir> <candidate items dir>`.

Gotchas: `sft`/`grpo` need `HALO_IN_CONTAINER=1` (the launcher sets it). Offline GRPO rows must hold only
`prompt`/`completions`/`rewards` (`concat` strips the rest). BIRD-train jobs download BIRD's `train.zip` from BIRD's
own host; if `ls --repo Usmish/bird-train-dbs` shows a mirror, `export BIRD_TRAIN_MIRROR=Usmish/bird-train-dbs`
before launching. Only one launcher at a time: Claude's own launcher re-uploads the code repo root.

Costs seen: full eval ~20 min ($1.7), SFT 250 steps ~30-40 min with setup ($3), Spider or BIRD rates ~30-45 min,
OmniSQL-32B teach ~50 min ($4.2), distill with BIRD verification ~55 min on h200 ($4.6). $30 buys about two
complete experiments, so pick carefully and screen cheaply before a full check.

## 7. What to hand back

Keep a running log in `experiments/astra/LOG.md` on your branch (each job: id, command, cost, RESULT) and push
it. When you stop, send Usman:
- either "no candidate beat v7" with the best attempt's numbers, or
- the winning spec `Usmish/ministral3-8b-sqlforge+astra-<run>/checkpoint-N`, its full-check table beside v7's,
  the paired-bootstrap output, the training data folder, and an overlap check of the new training rows against
  every test (`scripts/audit_overlap.py`). Usman (with Claude) does the publish, the write-up and the cards.

## 8. Ideas not tried yet (best first)

A. **Weight interpolation/extrapolation between v6 and v7** (eval only, no training). Add a model spec to
   `hf_jobs._model`, e.g. `lerp:<a>,<b>,<t>` = a + t·(b − a) over all weights. Try t = 1.5 (extrapolate past v7
   along the r5 update) and t = 0.5. Costs a screen each (~$1). Adapter averaging inside one round failed, so
   expect small effects; but it is the cheapest thing to try.
B. **Repair-mined self-training**: `sqlforge/answer_mine.py` already runs sample + execute + repair + vote on
   training questions and keeps only answers that hit the gold rows (`train.jsonl`), plus `pairs.jsonl` (greedy
   wrong vs a correct answer). It runs on vLLM but is not wired into `hf_jobs.py` and covers only Spider-train and
   SQLForge; add a `mine` step on the vLLM image, limit it to the Spider-train questions v7 still misses
   (rates ≤ 0.5), and add BIRD-train (`realdb_eval.bird_train_items`) the same way. It reaches questions no teacher
   solved, in the model's own voice. Then one SFT round mixed with student replay, as in `distill`.
C. **Offline DPO/SMPO on the model's own right-vs-wrong pairs** (Halo 1.3.0 has both). Use `pairs.jsonl` from B,
   or build pairs from v7 `sample --mode grpo` groups. Low lr, one short run, screen at several steps. GRPO
   traded SQLForge for Spider before, so watch unseen types closely.
D. **BIRD-weighted round**: BIRD is the weakest score (12.2). A round with more BIRD rows (student cap 3,000,
   OmniSQL answers on v7's BIRD misses) and a lower lr (1e-5). Only adopt if Spider and SQLForge hold.

If a step will clearly not fit the remaining money or time, do not start it.
