# Astra experiment log

## Final handoff, Dec 12 at 03:27 UTC

**Astra half-strength step 80 qualifies under HANDOFF §3.** All individual SQLForge seeds and unseen subsets passed. The largest loss on any test was one question. The v7 main revision and final-v6 fallback were unchanged at handoff. No model was published. Usman controls any release.

### Exact merged candidate

```text
Usmish/ministral3-8b-sqlforge@8037e4ec50f56dc310e0a6825563e696e3f894cc+soup:0.5*astra-fix/checkpoint-80
```

Use this branch's `scripts/hf_jobs.py` model resolver with the entire quoted spec. The single term scales every LoRA B matrix by 0.5 in fp32 and casts it back to the adapter dtype before merging into bf16 v7. The unscaled step 80 failed two tests. The private work checkpoint is `Usmish/sqlforge-work-ckpt/astra-fix/checkpoint-80`, repository revision `2dda76e4e371d3c2e05ce2bc61bde01a86dd760f`. The adapter_model.safetensors SHA-256 is `f89dfaac3b68c64210b90361f5ef953592eddbfe85f35df5bd567df2fa3d25b7`. Only the adapter is stored, with merged weights created in job scratch.

### Full comparison

Greedy merged results, expressed as correct answers. For SQLForge groups the order is seeds 0, 1, 2 or 9001, 9002, 9003. The v7 reproduction matched the archived merged scores exactly, including all 7,876 SQL verdicts. ARC and GSM8K use the archived v7 baseline as required by the final-only rule.

| Test | Questions | v7 | Half-strength step 80 | Change |
|---|---:|---:|---:|---:|
| SQLForge | 800 each | 767 / 765 / 767 | 770 / 768 / 766 | +3 / +3 / −1 |
| Unseen | 146 / 161 / 151 | 116 / 128 / 122 | 119 / 131 / 121 | +3 / +3 / −1 |
| Fresh | 800 each | 778 / 776 / 766 | 779 / 778 / 767 | +1 / +2 / +1 |
| Fresh unseen | 133 / 142 / 148 | 115 / 120 / 117 | 117 / 122 / 118 | +2 / +2 / +1 |
| Spider | 1,034 | 835 | 837 | +2 |
| Spider-Syn | 1,034 | 718 | 717 | −1 |
| Spider-Realistic | 508 | 376 | 376 | 0 |
| BIRD Mini-Dev | 500 | 61 | 65 | +4 |
| MMLU | 1,000 | 697 | 696 | −1 |
| ARC-Challenge | 1,172 | 1,058 | 1,060 | +2 |
| GSM8K | 500 | 442 | 441 | −1 |

[Paired bootstrap output](astra-fix-half-bootstrap.txt) covers all SQL suites with 10,000 paired resamples. Run `PYTHONPATH=. python experiments/astra/astra-paired.py` from the root. The fresh unseen gain was 5/423 or 1.18 percentage points, with a 95% item-bootstrap interval of +0.2 to +2.4 points. Most individual intervals include zero. The intervals do not adjust for multiple comparisons or shared databases. The adoption test is a tolerance rule, not a statistical significance test.

### Training and audit

- Data in private dataset `Usmish/sqlforge-work`, folder `data/astra-fix-v7`. The train.jsonl SHA-256 is `a1b5388121eeb8a942e1c9ef9e2a4dc72436b0e1d382d9ac9ab773be50188052`.
- 368 v7 corrections on Spider and BIRD training databases, including 61 from SQLite feedback. 2,560 verified prior student answers for replay, including 1,000 hard SQLForge items. The v6 rates served as a shortlist. v7 had to miss greedily and solve at most 3/6 direct samples. All targets were student outputs. No new teacher, gold targets or evaluation items.
- Before training, [audit script](astra-audit.py) checked all 2,928 rows against their training source and ran `scripts/audit_overlap.py`. Zero SQLForge prompt matches across 4,800 items. Zero exact or near question matches at ratio ≥90 on Spider, Syn, Realistic and BIRD. The supplemental check found zero near matches against all 14,042 MMLU, 1,172 ARC and 1,319 GSM8K test questions. The train pool excluded Formula 1 and 42 similar questions. The audit needs pandas, pyarrow and rapidfuzz and writes overlap.json in the working directory.
- Halo 1.3.0 SFT from v7, language attention and MLP LoRA rank 32, alpha 64, LR 1.25e-5 cosine, 20 warmup steps, batch 32, max length 4,096. Of the full-strength adapters, step 40 missed on MMLU and Realistic by 3 and 6 questions. Step 80 missed both by 3. The scaled version passed the screen and all non-fresh checks before fresh confirmation. Fresh items never ranked candidates.
- Eval tags in the work dataset are `astra-fix-half-screen`, `astra-fix-half-fresh` and `astra-fix-half-general`. Each job's command, RESULT data, ID and cost appear below.

### Cost

All 15 H200 jobs completed in 12,458 billed running seconds at the launcher's $5/hour estimate. Total $17.30, including $7.67 for the first six jobs and $9.63 for the follow-up. About $1.90 remains of the user-reported $19.20. The launcher account estimate rose from $119.74 to $137.05. These figures are estimates based on job durations.

## Earlier v6–v7 blend experiment, Dec 12 at 01:37 UTC

No v6–v7 blend qualified. All six initial HF jobs finished. This first phase used 5,522 H200 seconds at $5/hour, an estimated $7.67 of the $19.20 budget. The launcher account estimate rose from $119.74 to $127.41. No training, model uploads or publishing. Only job code and evaluation results were added to the private work repos.

The v7 rerun matched every saved SQL verdict and the MMLU total. We evaluated idea A using v6 + t × (v7 − v6), blended in fp32 and rounded to bf16 inside each job. We added two smaller changes around v7 to see whether the BIRD gain could survive without a Spider regression.

| t | Seed 0 /800 | Unseen /146 | Spider /1034 | BIRD /500 | Decision |
|---|---:|---:|---:|---:|---|
| 1 (v7) | 767 | 116 | 835 | 61 | Reference |
| 0.5 | 766 | 115 | 835 | 62 | Passed screen |
| 0.75 | 768 | 117 | 832 | 62 | Spider −3 |
| 1.25 | 765 | 114 | 830 | 65 | Spider −5 |
| 1.5 | 765 | 114 | 830 | 66 | Spider −5 |

Full confirmation of the only passing screen, in correct answers

| Suite | v7 | t = 0.5 | Change |
|---|---:|---:|---:|
| SQLForge 0 / 1 / 2 | 767 / 765 / 767 | 766 / 769 / 764 | −1 / +4 / **−3** |
| Unseen 0 / 1 / 2 | 116 / 128 / 122 | 115 / 132 / 119 | −1 / +4 / **−3** |
| Fresh 9001 / 9002 / 9003 | 778 / 776 / 766 | 777 / 778 / 768 | −1 / +2 / +2 |
| Fresh unseen | 115 / 120 / 117 | 115 / 122 / 119 | 0 / +2 / +2 |
| Spider / Syn / Realistic | 835 / 718 / 376 | 835 / 718 / 375 | 0 / 0 / −1 |
| BIRD | 61 | 62 | +1 |
| MMLU | 697 | 696 | −1 |

The three-question loss on seed 2 exceeded the per-test tolerance despite a tie across seeds 0–2 combined. No finalist advanced to ARC or GSM8K. There were no new training rows to audit. No decisions used fresh seeds for selection.


## 2026-12-12 UTC — v7 preflight blocked

Started from `92a23d2` on `astra/experiments`. Read HANDOFF.md and docs/writeup.md.
Both `python scripts/hf_direct.py jobs` and `python scripts/hf_direct.py spend` failed
at the cloud proxy with HTTP 403 for huggingface.co. The account total, model
revision and prior eval artifacts remain unverified. No jobs launched, no new
charges ($0.00), no RESULT lines. No change to v7.

Local checks passed with `python tests/test_sqlforge.py` and
`python experiments/astra/astra-checks.py`. Each SQLForge seed generated 800 items.
Unseen counts were 146, 161, 151 for seeds 0–2 and 133, 142, 148 for 9001–9003.
These are dataset counts only.

## Original plan before access was restored

1. Recheck jobs, spend and eval artifacts. Verify the main revision against v7
   (`8037e4ec` prefix) and resolve final-v6. Record both full SHAs. Check time,
   spend, existing tags and projected cost before every launch.
2. Run the v7 baseline through the direct launcher with the verified v7 SHA.
   Compare with HANDOFF.md and the saved v7 item results before any screen.
3. Idea A uses `lerp:Usmish/ministral3-8b-sqlforge@<v6-sha>,Usmish/ministral3-8b-sqlforge@<v7-sha>,<t>`.
   The job blends parameters in fp32 and saves bf16 weights in scratch only.
   Screen 1.5 and 0.5 on seed 0 including unseen types, Spider and BIRD.
   Choose on screens only. Reserve fresh seeds for confirmation and ARC/GSM8K
   for the final candidate. Apply the handoff's two-question tolerance per
   comparison and one percentage point on ARC and GSM8K.

Planned baseline command, pending preflight

```sh
python scripts/hf_direct.py launch "eval --model Usmish/ministral3-8b-sqlforge@${V7_SHA:?} --what sqlforge:0,1,2 sqlforge:9001,9002,9003 spider spider-syn spider-realistic bird mmlu --tag astra-v7-repro"
```

## astra-v7-repro

Network restored Dec 12. Starting account estimate $119.74 over 107 jobs.
Verified main 55d89d7b differs from v7 only in README.md.
Pinned v7 to `Usmish/ministral3-8b-sqlforge@8037e4ec50f56dc310e0a6825563e696e3f894cc` and final-v6 to `Usmish/ministral3-8b-sqlforge@2b8c8e3ff7d95558bd6d5d7fc09dfcabb568b976`.
Reference files in the private work dataset are
`evals/Usmish_ministral3-8b-sqlforge_distill-r5_checkpoint-150_v7merged.json`
and `evals/Usmish_ministral3-8b-sqlforge_general2.json`.
The latter confirms ARC 90.27% and GSM8K 88.40%. Per HANDOFF §3 those suites run only on a finalist.

Job `6b1c957bcc12545d6563a0a5`

```sh
python scripts/hf_direct.py launch "eval --model Usmish/ministral3-8b-sqlforge@8037e4ec50f56dc310e0a6825563e696e3f894cc --what sqlforge:0,1,2 sqlforge:9001,9002,9003 spider bird spider-syn spider-realistic mmlu --tag astra-v7-repro" --timeout 1h
```

H200 1463 s, estimated $2.0319. COMPLETED.

```json
{
  "tag": "astra-v7-repro",
  "sqlforge_s0": {
    "execution_accuracy": 0.9587,
    "unseen_template_accuracy": 0.7945,
    "hard_accuracy": 0.9213,
    "seen_template_accuracy": 0.9954,
    "heldout_accuracy": 0.9458,
    "indist_accuracy": 0.9643
  },
  "sqlforge_s1": {
    "execution_accuracy": 0.9563,
    "unseen_template_accuracy": 0.795,
    "hard_accuracy": 0.9156,
    "seen_template_accuracy": 0.9969,
    "heldout_accuracy": 0.9625,
    "indist_accuracy": 0.9536
  },
  "sqlforge_s2": {
    "execution_accuracy": 0.9587,
    "unseen_template_accuracy": 0.8079,
    "hard_accuracy": 0.9216,
    "seen_template_accuracy": 0.9938,
    "heldout_accuracy": 0.95,
    "indist_accuracy": 0.9625
  },
  "sqlforge_s9001": {
    "execution_accuracy": 0.9725,
    "unseen_template_accuracy": 0.8647,
    "hard_accuracy": 0.9529,
    "seen_template_accuracy": 0.994,
    "heldout_accuracy": 0.9583,
    "indist_accuracy": 0.9786
  },
  "sqlforge_s9002": {
    "execution_accuracy": 0.97,
    "unseen_template_accuracy": 0.8451,
    "hard_accuracy": 0.9345,
    "seen_template_accuracy": 0.997,
    "heldout_accuracy": 0.9792,
    "indist_accuracy": 0.9661
  },
  "sqlforge_s9003": {
    "execution_accuracy": 0.9575,
    "unseen_template_accuracy": 0.7905,
    "hard_accuracy": 0.9158,
    "seen_template_accuracy": 0.9954,
    "heldout_accuracy": 0.95,
    "indist_accuracy": 0.9607
  },
  "spider": 0.8075,
  "bird": 0.122,
  "spider-syn": 0.6944,
  "spider-realistic": 0.7402,
  "mmlu": 0.697
}
```

Matched all 7,876 SQL verdicts with identical items and 697/1,000 MMLU. The user reports $19.20 available. Count the entire baseline against this session limit in addition to checking account spend.

## astra-lerp15-screen

Spend before launch $121.78. Extrapolation t = 1.5.

Job `6b1c9b77cc12545d6563b2f1`

```sh
python scripts/hf_direct.py launch "eval --model lerp:Usmish/ministral3-8b-sqlforge@2b8c8e3ff7d95558bd6d5d7fc09dfcabb568b976,Usmish/ministral3-8b-sqlforge@8037e4ec50f56dc310e0a6825563e696e3f894cc,1.5 --what sqlforge:0 spider bird --tag astra-lerp15-screen" --timeout 30m
```

## astra-lerp05-screen

Spend before launch $121.78. Interpolation t = 0.5.

Job `6b1c9b7ccc12545d6563b2fe`

```sh
python scripts/hf_direct.py launch "eval --model lerp:Usmish/ministral3-8b-sqlforge@2b8c8e3ff7d95558bd6d5d7fc09dfcabb568b976,Usmish/ministral3-8b-sqlforge@8037e4ec50f56dc310e0a6825563e696e3f894cc,0.5 --what sqlforge:0 spider bird --tag astra-lerp05-screen" --timeout 30m
```

### astra-lerp15-screen results

H200 675 s, estimated $0.9375. COMPLETED.

```json
{
  "tag": "astra-lerp15-screen",
  "sqlforge_s0": {
    "execution_accuracy": 0.9563,
    "unseen_template_accuracy": 0.7808,
    "hard_accuracy": 0.916,
    "seen_template_accuracy": 0.9954,
    "heldout_accuracy": 0.9458,
    "indist_accuracy": 0.9607
  },
  "spider": 0.8027,
  "bird": 0.132
}
```

Reject. Spider down five answers. BIRD up five.

### astra-lerp05-screen results

H200 671 s, estimated $0.9319. COMPLETED.

```json
{
  "tag": "astra-lerp05-screen",
  "sqlforge_s0": {
    "execution_accuracy": 0.9575,
    "unseen_template_accuracy": 0.7877,
    "hard_accuracy": 0.9186,
    "seen_template_accuracy": 0.9954,
    "heldout_accuracy": 0.95,
    "indist_accuracy": 0.9607
  },
  "spider": 0.8075,
  "bird": 0.124
}
```

Screen passed. Seed 0 down one, Spider unchanged, BIRD up one.

## astra-lerp125-screen

Spend before launch $123.65. Test a smaller step to preserve Spider and improve BIRD. Choose the passing screen with the highest net change in correct answers across seed 0, Spider, BIRD. Break ties on unseen types then BIRD.

Job `6b1c9e4ecc12545d6563ba13`

```sh
python scripts/hf_direct.py launch "eval --model lerp:Usmish/ministral3-8b-sqlforge@2b8c8e3ff7d95558bd6d5d7fc09dfcabb568b976,Usmish/ministral3-8b-sqlforge@8037e4ec50f56dc310e0a6825563e696e3f894cc,1.25 --what sqlforge:0 spider bird --tag astra-lerp125-screen" --timeout 25m
```

## astra-lerp075-screen

Spend before launch $123.65. Test a smaller step to preserve Spider and improve BIRD. Choose the passing screen with the highest net change in correct answers across seed 0, Spider, BIRD. Break ties on unseen types then BIRD.

Job `6b1c9e51cc12545d6563ba16`

```sh
python scripts/hf_direct.py launch "eval --model lerp:Usmish/ministral3-8b-sqlforge@2b8c8e3ff7d95558bd6d5d7fc09dfcabb568b976,Usmish/ministral3-8b-sqlforge@8037e4ec50f56dc310e0a6825563e696e3f894cc,0.75 --what sqlforge:0 spider bird --tag astra-lerp075-screen" --timeout 25m
```

## astra-lerp05-full

Spend before launch $124.76. Locked t = 0.5 as only screen survivor. Both remaining screens had already failed Spider. Fresh seeds for confirmation only.

Job `6b1c9fef83f78225c49f6928`

```sh
python scripts/hf_direct.py launch "eval --model lerp:Usmish/ministral3-8b-sqlforge@2b8c8e3ff7d95558bd6d5d7fc09dfcabb568b976,Usmish/ministral3-8b-sqlforge@8037e4ec50f56dc310e0a6825563e696e3f894cc,0.5 --what sqlforge:0,1,2 sqlforge:9001,9002,9003 spider bird spider-syn spider-realistic mmlu --tag astra-lerp05-full" --timeout 45m
```

### astra-lerp075-screen results

H200 655 s, estimated $0.9097. COMPLETED.

```json
{
  "tag": "astra-lerp075-screen",
  "sqlforge_s0": {
    "execution_accuracy": 0.96,
    "unseen_template_accuracy": 0.8014,
    "hard_accuracy": 0.9239,
    "seen_template_accuracy": 0.9954,
    "heldout_accuracy": 0.9458,
    "indist_accuracy": 0.9661
  },
  "spider": 0.8046,
  "bird": 0.124
}
```

### astra-lerp125-screen results

H200 736 s, estimated $1.0222. COMPLETED.

```json
{
  "tag": "astra-lerp125-screen",
  "sqlforge_s0": {
    "execution_accuracy": 0.9563,
    "unseen_template_accuracy": 0.7808,
    "hard_accuracy": 0.916,
    "seen_template_accuracy": 0.9954,
    "heldout_accuracy": 0.95,
    "indist_accuracy": 0.9589
  },
  "spider": 0.8027,
  "bird": 0.13
}
```

### astra-lerp05-full results

H200 1322 s, estimated $1.8361. COMPLETED.

```json
{
  "tag": "astra-lerp05-full",
  "sqlforge_s0": {
    "execution_accuracy": 0.9575,
    "unseen_template_accuracy": 0.7877,
    "hard_accuracy": 0.9186,
    "seen_template_accuracy": 0.9954,
    "heldout_accuracy": 0.95,
    "indist_accuracy": 0.9607
  },
  "sqlforge_s1": {
    "execution_accuracy": 0.9613,
    "unseen_template_accuracy": 0.8199,
    "hard_accuracy": 0.9258,
    "seen_template_accuracy": 0.9969,
    "heldout_accuracy": 0.9583,
    "indist_accuracy": 0.9625
  },
  "sqlforge_s2": {
    "execution_accuracy": 0.955,
    "unseen_template_accuracy": 0.7881,
    "hard_accuracy": 0.9135,
    "seen_template_accuracy": 0.9938,
    "heldout_accuracy": 0.9542,
    "indist_accuracy": 0.9554
  },
  "sqlforge_s9001": {
    "execution_accuracy": 0.9712,
    "unseen_template_accuracy": 0.8647,
    "hard_accuracy": 0.9503,
    "seen_template_accuracy": 0.9925,
    "heldout_accuracy": 0.9542,
    "indist_accuracy": 0.9786
  },
  "sqlforge_s9002": {
    "execution_accuracy": 0.9725,
    "unseen_template_accuracy": 0.8592,
    "hard_accuracy": 0.9402,
    "seen_template_accuracy": 0.997,
    "heldout_accuracy": 0.9792,
    "indist_accuracy": 0.9696
  },
  "sqlforge_s9003": {
    "execution_accuracy": 0.96,
    "unseen_template_accuracy": 0.8041,
    "hard_accuracy": 0.9209,
    "seen_template_accuracy": 0.9954,
    "heldout_accuracy": 0.95,
    "indist_accuracy": 0.9643
  },
  "spider": 0.8075,
  "bird": 0.124,
  "spider-syn": 0.6944,
  "spider-realistic": 0.7382,
  "mmlu": 0.696
}
```

## astra-fix-v7

Dec 12 follow-up. Starting estimate $127.41 with $11.53 remaining of the $19.20 cap. Mine greedy failures from up to 900 difficult train prompts per source, six v7 samples at T=1 plus one execution-guided repair. Require at most 3/6 direct successes, a nonempty reference result, exact execution agreement and an answer distinct from the normalized reference. Exclude near-matching questions and Formula 1. Add prior student replay with emphasis on hard SQLForge templates.

Job `6b1ca666cc12545d6563d427`

```sh
BIRD_TRAIN_MIRROR=Usmish/bird-train-dbs python scripts/hf_direct.py launch "mine --model Usmish/ministral3-8b-sqlforge@8037e4ec50f56dc310e0a6825563e696e3f894cc --out astra-fix-v7" --timeout 39m
```

### astra-fix-v7 results

COMPLETED on H200, 796 seconds, $1.1056.

```json
{
  "spider_replay": 720,
  "bird_replay": 840,
  "sqlforge_replay": 1000,
  "spider_checked": 900,
  "spider_hard": 611,
  "spider_sample": 139,
  "spider_repair": 24,
  "bird_checked": 900,
  "bird_hard": 584,
  "bird_sample": 168,
  "bird_repair": 37,
  "rows": 2928
}
```

Training data in data/astra-fix-v7. Before SFT, experiments/astra/astra-audit.py verified all 2,928 prompts and target provenance. Of 368 mined responses, 307 were new prompt-answer pairs compared with distill-r5. No exact SQLForge prompt matches across six seeds. No near matches at ratio ≥90 on Spider, Syn, Realistic, BIRD, or the complete test sets of MMLU, ARC and GSM8K. No normalized reference targets.

## astra-fix

Spend $128.52 before SFT. Whitehalo 1.3.0, language-only LoRA r32 alpha 64, cosine LR with 20 warmup steps, 32 rows per step. Compare merged checkpoints on seed 0 including unseen, Spider and BIRD. Select the passing checkpoint with the most additional answers correct across those three suites. Break ties by unseen types then BIRD.

Job `6b1ca9b5cc12545d6563dad9`

```sh
BIRD_TRAIN_MIRROR=Usmish/bird-train-dbs python scripts/hf_direct.py launch "sft --model Usmish/ministral3-8b-sqlforge@8037e4ec50f56dc310e0a6825563e696e3f894cc --data astra-fix-v7 --run astra-fix --lr 1.25e-5 --max-steps 80 --save-steps 40" --timeout 27m
```

### astra-fix results

COMPLETED on H200, 619 seconds, $0.8597.

```json
{
  "returncode": 0
}
```

Verified both checkpoint folders and adapter weights in the private ckpt repo.

## astra-fix-40-screen

Spend before launch $129.38.

Job `6b1cac48cc12545d6563e043`

```sh
BIRD_TRAIN_MIRROR=Usmish/bird-train-dbs python scripts/hf_direct.py launch "eval --model Usmish/ministral3-8b-sqlforge@8037e4ec50f56dc310e0a6825563e696e3f894cc+astra-fix/checkpoint-40 --what sqlforge:0 spider bird --tag astra-fix-40-screen" --timeout 24m
```

## astra-fix-80-screen

Spend before launch $129.38.

Job `6b1cac4a83f78225c49f8c0f`

```sh
BIRD_TRAIN_MIRROR=Usmish/bird-train-dbs python scripts/hf_direct.py launch "eval --model Usmish/ministral3-8b-sqlforge@8037e4ec50f56dc310e0a6825563e696e3f894cc+astra-fix/checkpoint-80 --what sqlforge:0 spider bird --tag astra-fix-80-screen" --timeout 24m
```

### astra-fix-40-screen results

H200 765 s, estimated $1.0625. COMPLETED.

```json
{
  "tag": "astra-fix-40-screen",
  "sqlforge_s0": {
    "execution_accuracy": 0.96,
    "unseen_template_accuracy": 0.8014,
    "hard_accuracy": 0.9239,
    "seen_template_accuracy": 0.9954,
    "heldout_accuracy": 0.95,
    "indist_accuracy": 0.9643
  },
  "spider": 0.8056,
  "bird": 0.13
}
```

### astra-fix-80-screen results

H200 715 s, estimated $0.9931. COMPLETED.

```json
{
  "tag": "astra-fix-80-screen",
  "sqlforge_s0": {
    "execution_accuracy": 0.9637,
    "unseen_template_accuracy": 0.8219,
    "hard_accuracy": 0.9318,
    "seen_template_accuracy": 0.9954,
    "heldout_accuracy": 0.9542,
    "indist_accuracy": 0.9679
  },
  "spider": 0.8066,
  "bird": 0.126
}
```

## astra-fix-80-full

Spend $131.44 before launch. Step 80 selected on the three screen suites, net +5 versus +3 at step 40. No fresh items were used to select it.

Job `6b1caf8983f78225c49f9485`

```sh
BIRD_TRAIN_MIRROR=Usmish/bird-train-dbs python scripts/hf_direct.py launch "eval --model Usmish/ministral3-8b-sqlforge@8037e4ec50f56dc310e0a6825563e696e3f894cc+astra-fix/checkpoint-80 --what sqlforge:0,1,2 sqlforge:9001,9002,9003 spider bird spider-syn spider-realistic mmlu --tag astra-fix-80-full" --timeout 38m
```

### astra-fix-80-full results

H200 1565 s, estimated $2.1736. COMPLETED.

```json
{
  "tag": "astra-fix-80-full",
  "sqlforge_s0": {
    "execution_accuracy": 0.9637,
    "unseen_template_accuracy": 0.8219,
    "hard_accuracy": 0.9318,
    "seen_template_accuracy": 0.9954,
    "heldout_accuracy": 0.9542,
    "indist_accuracy": 0.9679
  },
  "sqlforge_s1": {
    "execution_accuracy": 0.9625,
    "unseen_template_accuracy": 0.8261,
    "hard_accuracy": 0.9284,
    "seen_template_accuracy": 0.9969,
    "heldout_accuracy": 0.9583,
    "indist_accuracy": 0.9643
  },
  "sqlforge_s2": {
    "execution_accuracy": 0.9575,
    "unseen_template_accuracy": 0.8013,
    "hard_accuracy": 0.9189,
    "seen_template_accuracy": 0.9938,
    "heldout_accuracy": 0.9542,
    "indist_accuracy": 0.9589
  },
  "sqlforge_s9001": {
    "execution_accuracy": 0.9762,
    "unseen_template_accuracy": 0.8872,
    "hard_accuracy": 0.9607,
    "seen_template_accuracy": 0.994,
    "heldout_accuracy": 0.9667,
    "indist_accuracy": 0.9804
  },
  "sqlforge_s9002": {
    "execution_accuracy": 0.97,
    "unseen_template_accuracy": 0.8451,
    "hard_accuracy": 0.9345,
    "seen_template_accuracy": 0.997,
    "heldout_accuracy": 0.975,
    "indist_accuracy": 0.9679
  },
  "sqlforge_s9003": {
    "execution_accuracy": 0.96,
    "unseen_template_accuracy": 0.8041,
    "hard_accuracy": 0.9209,
    "seen_template_accuracy": 0.9954,
    "heldout_accuracy": 0.95,
    "indist_accuracy": 0.9643
  },
  "spider": 0.8066,
  "bird": 0.126,
  "spider-syn": 0.6963,
  "spider-realistic": 0.7343,
  "mmlu": 0.694
}
```

## astra-fix-40-check

Step 80 rejected because both Spider-Realistic and MMLU dropped three answers. Check the other passing screen (step 40) on remaining non-fresh suites before fresh confirmation. Spend $133.61.

Job `6b1cb5c1cc12545d6563f7cb`

```sh
BIRD_TRAIN_MIRROR=Usmish/bird-train-dbs python scripts/hf_direct.py launch "eval --model Usmish/ministral3-8b-sqlforge@8037e4ec50f56dc310e0a6825563e696e3f894cc+astra-fix/checkpoint-40 --what mmlu spider-realistic spider-syn sqlforge:1,2 --tag astra-fix-40-check" --timeout 18m
```

## astra-fix-half-screen

Spend $133.94. Both checkpoints dropped more than two answers on MMLU and Realistic. Scale the single step 80 adapter's B matrices by 0.5 before merging. Score the three screening suites first, then other non-fresh tests in one job to avoid a second setup. Only confirm on fresh seeds if all pass.

Job `6b1cb6bdcc12545d6563face`

```sh
BIRD_TRAIN_MIRROR=Usmish/bird-train-dbs python scripts/hf_direct.py launch "eval --model Usmish/ministral3-8b-sqlforge@8037e4ec50f56dc310e0a6825563e696e3f894cc+soup:0.5*astra-fix/checkpoint-80 --what sqlforge:0 spider bird mmlu spider-realistic spider-syn sqlforge:1,2 --tag astra-fix-half-screen" --timeout 27m
```

### astra-fix-40-check results

H200 508 s, estimated $0.7056. COMPLETED.

```json
{
  "tag": "astra-fix-40-check",
  "mmlu": 0.694,
  "spider-realistic": 0.7283,
  "spider-syn": 0.6934,
  "sqlforge_s1": {
    "execution_accuracy": 0.9688,
    "unseen_template_accuracy": 0.8571,
    "hard_accuracy": 0.9412,
    "seen_template_accuracy": 0.9969,
    "heldout_accuracy": 0.9667,
    "indist_accuracy": 0.9696
  },
  "sqlforge_s2": {
    "execution_accuracy": 0.9563,
    "unseen_template_accuracy": 0.8013,
    "hard_accuracy": 0.9189,
    "seen_template_accuracy": 0.9923,
    "heldout_accuracy": 0.9417,
    "indist_accuracy": 0.9625
  }
}
```

### astra-fix-half-screen results

H200 1221 s, estimated $1.6958. COMPLETED.

```json
{
  "tag": "astra-fix-half-screen",
  "sqlforge_s0": {
    "execution_accuracy": 0.9625,
    "unseen_template_accuracy": 0.8151,
    "hard_accuracy": 0.9291,
    "seen_template_accuracy": 0.9954,
    "heldout_accuracy": 0.95,
    "indist_accuracy": 0.9679
  },
  "spider": 0.8095,
  "bird": 0.13,
  "mmlu": 0.696,
  "spider-realistic": 0.7402,
  "spider-syn": 0.6934,
  "sqlforge_s1": {
    "execution_accuracy": 0.96,
    "unseen_template_accuracy": 0.8137,
    "hard_accuracy": 0.9233,
    "seen_template_accuracy": 0.9969,
    "heldout_accuracy": 0.9583,
    "indist_accuracy": 0.9607
  },
  "sqlforge_s2": {
    "execution_accuracy": 0.9575,
    "unseen_template_accuracy": 0.8013,
    "hard_accuracy": 0.9189,
    "seen_template_accuracy": 0.9938,
    "heldout_accuracy": 0.9542,
    "indist_accuracy": 0.9589
  }
}
```

## astra-fix-half-fresh

Spend $136.01. Half-strength step 80 passed all non-fresh comparisons. Lock this exact merge for final confirmation.

Job `6b1cbbaf83f78225c49fb2ff`

```sh
BIRD_TRAIN_MIRROR=Usmish/bird-train-dbs python scripts/hf_direct.py launch "eval --model Usmish/ministral3-8b-sqlforge@8037e4ec50f56dc310e0a6825563e696e3f894cc+soup:0.5*astra-fix/checkpoint-80 --what sqlforge:9001,9002,9003 --tag astra-fix-half-fresh" --timeout 16m
```

### astra-fix-half-fresh results

H200 397 s, estimated $0.5514. COMPLETED.

```json
{
  "tag": "astra-fix-half-fresh",
  "sqlforge_s9001": {
    "execution_accuracy": 0.9738,
    "unseen_template_accuracy": 0.8797,
    "hard_accuracy": 0.9555,
    "seen_template_accuracy": 0.9925,
    "heldout_accuracy": 0.9583,
    "indist_accuracy": 0.9804
  },
  "sqlforge_s9002": {
    "execution_accuracy": 0.9725,
    "unseen_template_accuracy": 0.8592,
    "hard_accuracy": 0.9402,
    "seen_template_accuracy": 0.997,
    "heldout_accuracy": 0.9792,
    "indist_accuracy": 0.9696
  },
  "sqlforge_s9003": {
    "execution_accuracy": 0.9587,
    "unseen_template_accuracy": 0.7973,
    "hard_accuracy": 0.9184,
    "seen_template_accuracy": 0.9954,
    "heldout_accuracy": 0.95,
    "indist_accuracy": 0.9625
  }
}
```

## astra-fix-half-general

Spend $136.56. Confirmed gains on all three fresh seeds. Run final-only ARC and GSM8K with the same merged spec.

Job `6b1cbd88cc12545d65640a43`

```sh
BIRD_TRAIN_MIRROR=Usmish/bird-train-dbs python scripts/hf_direct.py launch "eval --model Usmish/ministral3-8b-sqlforge@8037e4ec50f56dc310e0a6825563e696e3f894cc+soup:0.5*astra-fix/checkpoint-80 --what arc gsm8k --tag astra-fix-half-general" --timeout 16m
```

### astra-fix-half-general results

H200 350 s, estimated $0.4861. COMPLETED.

```json
{
  "tag": "astra-fix-half-general",
  "arc": 0.9044,
  "gsm8k": 0.882
}
```

## Dec 13, isolated Modal experiments on v8

Usman authorized using the remaining Modal credits after sharing the dashboard showing $181.35 used, $48.65 left, $0 billed. The Modal workspace API confirmed those figures before launch. Metered costs also included $6.56 of waived storage and network charges. HF launcher estimate $137.47 over 124 jobs. No new HF compute jobs. No changes to the existing apps, billing, submission repos, model or public training dataset.

V8 is pinned at weight revision 371013937833f2fdc10c266b3de9385fea22f3a1. Evaluate each merged candidate against v8 and the original v7 acceptance thresholds. Screen on SQLForge seed 0 (including unseen), Spider and BIRD. Check development seeds 1 and 2, MMLU and variants before fresh confirmation. Reserve ARC and GSM8K for a finalist.

The new local builder uses execution-verified student answers from rates-spider-v6, rates-bird-v6 and rates-sqlforge-v3. Keep only prompt and normalized SQL pairs absent from the four latest teacher datasets and v8 correction set. Exclude near matches and Formula 1 using the original exclusion file, exclude answers matching normalized references and favor low success rates on the two external training pools. Use only hard SQLForge training questions for replay. No new generated answers or teacher calls.

From a new scratch directory, with PYTHONPATH set to the checkout, ran python experiments/astra/astra-unused.py --store-private after the local audit. Private data folder data/astra-unused-v8 in Usmish/sqlforge-work at f90ddd1690553cc4b81663c08bd1603fc3bbbf69. SHA-256 73ba73e7c2ab93fc9ba4e9f446286deb7b63ff0bf230dac0917c8538e801d305. 2,880 distinct prompts including 1,344 BIRD (599 low rate), 832 Spider (257 low rate), and 704 hard SQLForge. Zero full matches on 4,800 SQLForge prompts. Zero exact or near questions at ratio 90 on Spider, Syn, Realistic, BIRD, full MMLU, ARC-Challenge and GSM8K.

### astra-modal-v8

Modal H200 app ap-bWhxjsJqNQOxTE7R73W61b. Compare seed 0 with the saved v8 reference (770/800, 119/146 unseen).

```sh
python scripts/hf_direct.py astra-modal "eval --model Usmish/ministral3-8b-sqlforge@371013937833f2fdc10c266b3de9385fea22f3a1 --what sqlforge:0 --tag astra-modal-v8" --minutes 12
```

### astra-bird-v8

Modal H200 app ap-u8Orofi3OgeskjslrpoHZi. Start training while baseline is running at Usman's request. Halo 1.3.0 SFT, language-only rank 32 alpha 64, cosine 1e-5 with 20 warmup steps, batch 32, max length 4096. Keep step 40 and 80 for development screening.

```sh
python scripts/hf_direct.py astra-modal "sft --model Usmish/ministral3-8b-sqlforge@371013937833f2fdc10c266b3de9385fea22f3a1 --data astra-unused-v8 --run astra-bird-v8 --lr 1e-5 --max-steps 80 --save-steps 40" --minutes 32
```

### Modal results before astra-wide-sft (Dec 13 UTC)

- astra-modal-v8 finished in 205 worker seconds (about $0.28 GPU compute). RESULT sqlforge_s0 execution 0.9625, unseen 0.8151, hard 0.9291, seen 0.9954, heldout 0.9500, indist 0.9679. All 800 predicted SQL strings matched the saved HF v8 run.
- astra-bird-v8 finished in 754 worker seconds (about $1.05 GPU compute). RESULT returncode 0, adapter weights confirmed in private storage at steps 40 and 80. Screening pending.
- Modal workspace credit usage moved from $181.35 to $182.81 ($1.46 net increase, $0 billed). HF Jobs estimate unchanged at $137.47.

### astra-wide-sft

At Usman's request, run one longer detached H200 job during the break. Start independently from pinned v8. Test a lower LR and a larger mixed dataset to avoid cycling the small batch of unused examples. Same Halo 1.3.0 setup as astra-bird-v8, 200 steps at batch 32, 6e-6 peak LR, save every 50 steps.

From a fresh scratch directory with the checkout on PYTHONPATH, run `python "$PYTHONPATH/experiments/astra/astra-unused.py" --wide --store-private`. Private data commit 03f9f8aca07528d41e7cc15957e33ed8a84773e4. SHA256 c312bf0d28a3d02d550127d0210690e0a9f9ee3d4aa6a5cca5ce403a9901477a. 8,000 distinct train prompts paired with verified student SQL, excluding normalized gold. Of 2,600 BIRD, 2,600 Spider and 2,800 hard SQLForge pairs, 5,222 were absent from distill-r2b/r3/r4/r5 and astra-fix-v7, with 2,778 replay pairs. Zero exact prompt hits on six SQLForge seeds, zero question hits at ratio >=90 on Spider/dev variants, BIRD Mini-Dev, MMLU, ARC-Challenge and GSM8K.

```sh
python scripts/hf_direct.py astra-modal "sft --model Usmish/ministral3-8b-sqlforge@371013937833f2fdc10c266b3de9385fea22f3a1 --data astra-wide-v8 --run astra-wide-sft --lr 6e-6 --max-steps 200 --save-steps 50" --minutes 55 --detach
```

Modal app ap-ehYgrDTH5vwqfF38h5CoEi, call fc-01M9PVW30TK7VZHWMM91R6QJJM. Estimated ~$2–3, reserved $7.32 including startup buffer. RESULT pending. Check the Modal call and private checkpoint files before starting any evaluation.

### astra-wide-sft result

RESULT {"returncode": 0}, 1,489 seconds ($2.06 estimated GPU time). The credit total moved from $182.81 to $184.86 with $0 billed. Verified all four adapter files in private storage. SHA-256 prefixes at 50, 100, 150 and 200 steps are 0f4e4163af51, 239ec68d939c, e51d39db3595 and fcae551399f9. For astra-bird-v8 at 40 and 80 steps they are 14bc458b8cd0 and a0d2a0484259.

## Dec 13, v8 checkpoint screens

The current private main e47c65ae differs from pinned revision 37101393 only in README.md. No HF compute was launched. The HF estimate was $137.47 before each screen. Use merged greedy scores against both v7 and v8. Require at least 768/800 on seed 0, 117/146 on unseen types, 835/1,034 on Spider and 63/500 on BIRD. Rank eligible candidates by the sum of correct answers on the three suites, counting seed 0 only once. No fresh seeds for ranking. Run `PYTHONPATH=. python experiments/astra/astra-compare.py <tags>` to verify question identity, recompute SQL counts and compare against both references.

### astra-wide-100-screen

Modal H200 app `ap-D3dQwN3Zt7XKXJ2I1oxUHJ`, call `fc-01M9Q61W8NQHS1RJ0075JR50B2`. Reserved $3.36.

```sh
python scripts/hf_direct.py astra-modal "eval --model Usmish/ministral3-8b-sqlforge@371013937833f2fdc10c266b3de9385fea22f3a1+astra-wide-sft/checkpoint-100 --what sqlforge:0 spider bird --tag astra-wide-100-screen" --minutes 22 --detach
```

### astra-bird-80-screen

Modal H200 app `ap-T2JecQVo3HQ5i5WAi8N0eA`, call `fc-01M9Q61ZQ58G9PAVJCY7FM1VEE`. Reserved $3.36.

```sh
python scripts/hf_direct.py astra-modal "eval --model Usmish/ministral3-8b-sqlforge@371013937833f2fdc10c266b3de9385fea22f3a1+astra-bird-v8/checkpoint-80 --what sqlforge:0 spider bird --tag astra-bird-80-screen" --minutes 22 --detach
```

### astra-wide-150-screen

Modal H200 app `ap-Q3iyjfrDJkE2ExYYxv0yMn`, call `fc-01M9Q62E85CAFDX79ZQ05WKB2M`. Reserved $3.36.

```sh
python scripts/hf_direct.py astra-modal "eval --model Usmish/ministral3-8b-sqlforge@371013937833f2fdc10c266b3de9385fea22f3a1+astra-wide-sft/checkpoint-150 --what sqlforge:0 spider bird --tag astra-wide-150-screen" --minutes 22 --detach
```

### astra-bird-40-screen

Modal H200 app `ap-lsTj82pUFs9UQ6SWtDhc08`, call `fc-01M9Q64GE0HMGMJ0XN2MCETN9Q`. Reserved $3.36.

```sh
python scripts/hf_direct.py astra-modal "eval --model Usmish/ministral3-8b-sqlforge@371013937833f2fdc10c266b3de9385fea22f3a1+astra-bird-v8/checkpoint-40 --what sqlforge:0 spider bird --tag astra-bird-40-screen" --minutes 22 --detach
```

### astra-wide-50-screen

Modal H200 app `ap-eOPXabUgDmVzN0q8Ua1OGC`, call `fc-01M9Q64M20YN77N8WPK70SWRPJ`. Reserved $3.36.

```sh
python scripts/hf_direct.py astra-modal "eval --model Usmish/ministral3-8b-sqlforge@371013937833f2fdc10c266b3de9385fea22f3a1+astra-wide-sft/checkpoint-50 --what sqlforge:0 spider bird --tag astra-wide-50-screen" --minutes 22 --detach
```

### astra-wide-200-screen

Modal H200 app `ap-NY15gfqJTFs5gK0MHOi5m7`, call `fc-01M9Q64ZWPVEGAT46JYNASBWCG`. Reserved $3.36.

```sh
python scripts/hf_direct.py astra-modal "eval --model Usmish/ministral3-8b-sqlforge@371013937833f2fdc10c266b3de9385fea22f3a1+astra-wide-sft/checkpoint-200 --what sqlforge:0 spider bird --tag astra-wide-200-screen" --minutes 22 --detach
```

### Dec 13, half-strength screens

The first full-strength results lost four or five Spider answers against v8 at wide steps 100, 150, 200 and BIRD step 80. Test halving the step 150 and BIRD step 80 LoRA B matrices before merging, as in v8. HF launcher estimate $137.47 before both. Same thresholds. No fresh evaluations used in screening.

### astra-wide-150-half

Modal H200 app `ap-tdqII83QoAWThzoVfAo1WK`, call `fc-01M9Q6FF1GPX49AN2VNGYWA5HA`. Reserved $3.36.

```sh
python scripts/hf_direct.py astra-modal "eval --model Usmish/ministral3-8b-sqlforge@371013937833f2fdc10c266b3de9385fea22f3a1+soup:0.5*astra-wide-sft/checkpoint-150 --what sqlforge:0 spider bird --tag astra-wide-150-half" --minutes 22 --detach
```

### astra-bird-80-half

Modal H200 app `ap-T3CoTf53Jt0oh4XF9BXuey`, call `fc-01M9Q6FK5FVC9715N5JPRT00CZ`. Reserved $3.36.

```sh
python scripts/hf_direct.py astra-modal "eval --model Usmish/ministral3-8b-sqlforge@371013937833f2fdc10c266b3de9385fea22f3a1+soup:0.5*astra-bird-v8/checkpoint-80 --what sqlforge:0 spider bird --tag astra-bird-80-half" --minutes 22 --detach
```

### Modal accounting

The 08:00 UTC hourly report for the three completed 04:00–06:00 jobs showed gross costs $0.32853 (baseline), $1.13032 (BIRD training) and $2.14782 (wide training), or $3.51 combined after waived egress. Use rounded-up allowances of $1, $2 and $3 for these closed jobs in the reservation check, with all later reservations held in full. The workspace ceiling, $5 cushion, gross usage check and rejection on any billed cost remain in place. Verified duplicate and over-budget rejection with a scratch ledger.

### Full-strength merged screen results

Worker duration and GPU cost at $4.99/h, excluding startup, CPU and RAM. The last RESULT line is cumulative.

- astra-wide-100-screen, 902 s, $1.25. `RESULT {"tag": "astra-wide-100-screen", "sqlforge_s0": {"execution_accuracy": 0.96, "unseen_template_accuracy": 0.8014, "hard_accuracy": 0.9239, "seen_template_accuracy": 0.9954, "heldout_accuracy": 0.9542, "indist_accuracy": 0.9625}, "spider": 0.8056, "bird": 0.122}`
- astra-bird-80-screen, 914 s, $1.27. `RESULT {"tag": "astra-bird-80-screen", "sqlforge_s0": {"execution_accuracy": 0.9613, "unseen_template_accuracy": 0.8082, "hard_accuracy": 0.9265, "seen_template_accuracy": 0.9954, "heldout_accuracy": 0.95, "indist_accuracy": 0.9661}, "spider": 0.8046, "bird": 0.13}`
- astra-wide-150-screen, 861 s, $1.19. `RESULT {"tag": "astra-wide-150-screen", "sqlforge_s0": {"execution_accuracy": 0.9625, "unseen_template_accuracy": 0.8151, "hard_accuracy": 0.9291, "seen_template_accuracy": 0.9954, "heldout_accuracy": 0.95, "indist_accuracy": 0.9679}, "spider": 0.8046, "bird": 0.116}`
- astra-bird-40-screen, 855 s, $1.19. `RESULT {"tag": "astra-bird-40-screen", "sqlforge_s0": {"execution_accuracy": 0.9563, "unseen_template_accuracy": 0.7808, "hard_accuracy": 0.916, "seen_template_accuracy": 0.9954, "heldout_accuracy": 0.9458, "indist_accuracy": 0.9607}, "spider": 0.8056, "bird": 0.126}`
- astra-wide-50-screen, 825 s, $1.14. `RESULT {"tag": "astra-wide-50-screen", "sqlforge_s0": {"execution_accuracy": 0.96, "unseen_template_accuracy": 0.8014, "hard_accuracy": 0.9239, "seen_template_accuracy": 0.9954, "heldout_accuracy": 0.95, "indist_accuracy": 0.9643}, "spider": 0.8085, "bird": 0.116}`
- astra-wide-200-screen, 905 s, $1.25. `RESULT {"tag": "astra-wide-200-screen", "sqlforge_s0": {"execution_accuracy": 0.9625, "unseen_template_accuracy": 0.8151, "hard_accuracy": 0.9291, "seen_template_accuracy": 0.9954, "heldout_accuracy": 0.9542, "indist_accuracy": 0.9661}, "spider": 0.8056, "bird": 0.12}`

### Half-strength merged screen results

Worker duration and GPU cost at $4.99/h, excluding startup, CPU and RAM. The last RESULT line is cumulative.

- astra-wide-150-half, 898 s, $1.24. `RESULT {"tag": "astra-wide-150-half", "sqlforge_s0": {"execution_accuracy": 0.9637, "unseen_template_accuracy": 0.8219, "hard_accuracy": 0.9318, "seen_template_accuracy": 0.9954, "heldout_accuracy": 0.9542, "indist_accuracy": 0.9679}, "spider": 0.8046, "bird": 0.126}`
- astra-bird-80-half, 874 s, $1.21. `RESULT {"tag": "astra-bird-80-half", "sqlforge_s0": {"execution_accuracy": 0.9625, "unseen_template_accuracy": 0.8151, "hard_accuracy": 0.9291, "seen_template_accuracy": 0.9954, "heldout_accuracy": 0.95, "indist_accuracy": 0.9679}, "spider": 0.8075, "bird": 0.128}`

### Screen decision

Verified all 8 sets of item identities and verdict counts against both baselines. Each row is correct answers. The unseen column is part of seed 0.

| Merged model | Seed 0 /800 | Unseen /146 | Spider /1034 | BIRD /500 | Outside tolerance vs v8 |
|---|---:|---:|---:|---:|---|
| v7 | 767 | 116 | 835 | 61 | Reference |
| v8 | 770 | 119 | 837 | 65 | Reference |
| Wide 50 | 768 | 117 | 836 | 58 | BIRD |
| Wide 100 | 768 | 117 | 833 | 61 | Spider, BIRD |
| Wide 150 | 770 | 119 | 832 | 58 | Spider, BIRD |
| Wide 200 | 770 | 119 | 833 | 60 | Spider, BIRD |
| BIRD 40 | 765 | 114 | 833 | 63 | Seed 0, unseen, Spider |
| BIRD 80 | 769 | 118 | 832 | 65 | Spider |
| Wide 150 × 0.5 | 771 | 120 | 832 | 63 | Spider |
| BIRD 80 × 0.5 | 770 | 119 | 835 | 64 | None |

The only new configuration passing both references was BIRD 80 × 0.5. It answered three fewer questions overall than v8 on the three screens, six more than v7. Verify on the remaining development suites. No HF compute, launcher estimate $137.47.

### astra-bird-80-half-dev

Modal H200 app `ap-1ubLK9drqdJQjdcbaxQJSV`, call `fc-01M9Q7B5C8JFR3K0D4MBNQX3W7`. Reserved $4.08.

```sh
python scripts/hf_direct.py astra-modal "eval --model Usmish/ministral3-8b-sqlforge@371013937833f2fdc10c266b3de9385fea22f3a1+soup:0.5*astra-bird-v8/checkpoint-80 --what mmlu spider-realistic spider-syn sqlforge:1,2 --tag astra-bird-80-half-dev" --minutes 28 --detach
```

### BIRD half-strength development confirmation

Worker duration and GPU cost at $4.99/h, excluding startup, CPU and RAM. The last RESULT line is cumulative.

- astra-bird-80-half-dev, 502 s, $0.70. `RESULT {"tag": "astra-bird-80-half-dev", "mmlu": 0.695, "spider-realistic": 0.7343, "spider-syn": 0.6925, "sqlforge_s1": {"execution_accuracy": 0.9575, "unseen_template_accuracy": 0.8012, "hard_accuracy": 0.9182, "seen_template_accuracy": 0.9969, "heldout_accuracy": 0.9625, "indist_accuracy": 0.9554}, "sqlforge_s2": {"execution_accuracy": 0.9563, "unseen_template_accuracy": 0.7947, "hard_accuracy": 0.9162, "seen_template_accuracy": 0.9938, "heldout_accuracy": 0.95, "indist_accuracy": 0.9589}}`

### Decision at 08:21 UTC on Dec 13

Keep v8. The closest new attempt was `Usmish/ministral3-8b-sqlforge@371013937833f2fdc10c266b3de9385fea22f3a1+soup:0.5*astra-bird-v8/checkpoint-80`. This is a second, independent adapter on top of v8. It failed Spider-Realistic against both baselines. No new finalist. No fresh seeds, ARC or GSM8K used this round. No change to published weights, cards or submission repositories.

| Suite | v7 | v8 | BIRD 80 × 0.5 |
|---|---:|---:|---:|
| SQLForge 0 / 1 / 2 | 767 / 765 / 767 | 770 / 768 / 766 | 770 / 766 / 765 |
| Unseen 0 / 1 / 2 | 116 / 128 / 122 | 119 / 131 / 121 | 119 / 129 / 120 |
| Spider | 835 | 837 | 835 |
| Spider-Syn | 718 | 717 | 716 |
| Spider-Realistic | 376 | 376 | 373 |
| BIRD | 61 | 65 | 64 |
| MMLU | 697 | 696 | 695 |

The 3-answer Realistic loss consisted of 2 gains and 5 losses relative to v8. The candidate did not improve any measured suite over v8. Reproduce with `PYTHONPATH=. python experiments/astra/astra-compare.py astra-bird-80-half astra-bird-80-half-dev`.

All nine screening and development jobs were stopped with zero tasks at the final check. Modal reported $195.95 in credit usage, $0 billed, $34.05 left. That is a $14.60 increase from the $181.35 baseline for the Modal experiments, including $11.09 since the two training runs and v8 reproduction finished. Current-hour billing can settle later. HF Jobs stayed at $137.47 across 124 jobs. Including the original $17.30 HF estimate, the combined Astra usage estimate is $31.90.

## Dec 13, preference optimization from v8

Usman requested further experiments. At 08:26 UTC the workspace reported $195.80 in credits used ($34.20 left), zero billed. All prior calls had completed. The launcher allows $16 for the original $14.45 credit delta, with new reservations added to that, a $5 buffer, and an independent gross metering check. HF estimate $137.47 before both attempts. No HF Jobs launched.

Test idea C from HANDOFF. Have the pinned v8 student supply both sides of the preference, keeping only executable contrasts on nonempty reference results. V6 rates select training prompts only. Each eligible Spider train and shortlisted BIRD train question gets a greedy answer and five direct samples (seed 73, temperature 0.95, top-p 0.95). Prefer the greedy response on its side and frequent sampled SQL otherwise. Only answers distinct from normalized reference SQL on both sides. No SQLForge evaluation rows or OpenAI targets.

### astra-pairs-v8

Modal app ap-IDAjRZ9yVFceMPw0d7EEDz. RESULT failed before function creation because the registry image had python3 but no discoverable python executable. No GPU call or output, estimated GPU cost $0. Use a new output prefix on retry.

```sh
python scripts/hf_direct.py astra-modal "pairs --model Usmish/ministral3-8b-sqlforge@371013937833f2fdc10c266b3de9385fea22f3a1 --out astra-pairs-v8" --minutes 45 --detach
```

### astra-pairs-v8b

Modal H200 app `ap-fZgbpljl8TAEW21hbNkoDN`, call `fc-01M9Q8G97H1H0CJ19849H41H76`. Reserved $6.12.

```sh
python scripts/hf_direct.py astra-modal "pairs --model Usmish/ministral3-8b-sqlforge@371013937833f2fdc10c266b3de9385fea22f3a1 --out astra-pairs-v8b" --minutes 45 --detach
```

### astra-pairs-v8b result

Modal ran for 1,451 seconds, approximately $2.01 H200 GPU time. RESULT {"spider_tried":2147,"spider_miss":193,"spider_retain":575,"spider_sampled":25,"bird_tried":1850,"bird_sampled":44,"bird_retain":699,"bird_miss":314,"pairs":1850}. Miss means that the erroneous greedy output is the rejected answer. Retain means that the greedy output is preferred. Sampled indicates neither side used the greedy result.

From a new scratch directory with PYTHONPATH set to this checkout, run `python "$PYTHONPATH/experiments/astra/astra-pair-audit.py"`. All 1,850 unique prompts matched the filtered training sources. Neither answer matched normalized reference SQL. Maximum rendered length 2,750 tokens. Zero SQLForge prompt hits on 4,800 items and zero question hits at ratio ≥90 on Spider, Spider-Syn, Spider-Realistic, BIRD Mini-Dev, MMLU, ARC-Challenge and GSM8K. The audited data is identical to the original private data/astra-pairs-v8b/train.jsonl. The trainer checks SHA-256 bf5ff8b75dd411e5a64504d6d5819ac1790bb5fe389bac5a8cb7ec3609368c19 before using it.

### astra-dpo-v8

Modal H200 app `ap-5QrWjHPtEb0FwchYpyyE2f`, call `fc-01M9Q9YE347DMGTYCY37H43JTV`. Reserved $4.92.

```sh
python scripts/hf_direct.py astra-modal "dpo --model Usmish/ministral3-8b-sqlforge@371013937833f2fdc10c266b3de9385fea22f3a1 --data astra-pairs-v8b --run astra-dpo-v8 --lr 5e-6 --max-steps 80 --save-steps 20" --minutes 35 --detach
```

Use Halo 1.3.0 DPO with the frozen v8 reference (LoRA disabled). Sigmoid loss with beta 0.1, rank 32, alpha 64, language attention and MLP only, batch 16, warmup 6, cosine LR, train up to 1,280 pairs. HF preflight total $137.47. Same v7 and v8 comparison rules as the prior screens.

### astra-dpo-v8 result

RESULT {"returncode":0}, 947 seconds, approximately $1.31 H200 GPU time. Verified all four LoRA files in the private checkpoint workspace at revision 7ab6f27604971270f7485a7d681763b5a5007730. SHA-256 prefixes for steps 20, 40, 60, 80 are d7880106f6ad134f, c98dc8d9003023c6, 1ccd128627d266a5, fc2f6b37cd81ae68. The 09:00 UTC Modal report for astra-pairs-v8b showed $2.10 including CPU and memory after waived network charges, and the failed build used about $0.001.

### DPO merged screens

HF estimate $137.47 before each launch. Merge into pinned v8 and use the existing three-suite ranking among candidates within two questions of each reference, including unseen. Use fresh seeds only after selection.

### astra-dpo-20-screen

Modal H200 app `ap-YkgcUTtx7685r1tpstRoPP`, call `fc-01M9QAVYPHGHYGGBTDK6C57DZS`. Reserved $3.60.

```sh
python scripts/hf_direct.py astra-modal "eval --model Usmish/ministral3-8b-sqlforge@371013937833f2fdc10c266b3de9385fea22f3a1+astra-dpo-v8/checkpoint-20 --what sqlforge:0 spider bird --tag astra-dpo-20-screen" --minutes 24 --detach
```

### astra-dpo-40-screen

Modal H200 app `ap-ARRsrLGneaRC2fdPgqMg39`, call `fc-01M9QAW2FC3GNF6NC3EPA8EZ5V`. Reserved $3.60.

```sh
python scripts/hf_direct.py astra-modal "eval --model Usmish/ministral3-8b-sqlforge@371013937833f2fdc10c266b3de9385fea22f3a1+astra-dpo-v8/checkpoint-40 --what sqlforge:0 spider bird --tag astra-dpo-40-screen" --minutes 24 --detach
```

### astra-dpo-60-screen

Modal H200 app `ap-Pv8GSy77yJPv7weUd58Jjp`, call `fc-01M9QAWTS7BXT2TA6CNKK24DXK`. Reserved $3.60.

```sh
python scripts/hf_direct.py astra-modal "eval --model Usmish/ministral3-8b-sqlforge@371013937833f2fdc10c266b3de9385fea22f3a1+astra-dpo-v8/checkpoint-60 --what sqlforge:0 spider bird --tag astra-dpo-60-screen" --minutes 24 --detach
```

### astra-dpo-80-screen

Modal H200 app `ap-YINKyAoSegAp59Ag2UOMcF`, call `fc-01M9QAWYMQ3HGQPS56SKJ3TDXP`. Reserved $3.60.

```sh
python scripts/hf_direct.py astra-modal "eval --model Usmish/ministral3-8b-sqlforge@371013937833f2fdc10c266b3de9385fea22f3a1+astra-dpo-v8/checkpoint-80 --what sqlforge:0 spider bird --tag astra-dpo-80-screen" --minutes 24 --detach
```

### DPO merge strength

Seed 0 at step 80 gained three unseen answers over v8. Spider lost two answers at step 80 and at least three at each earlier checkpoint. Test 0.5 and 0.75 as alternatives, keeping the same aggregate screen and no fresh-seed ranking. For tied sums, prefer higher unseen, then BIRD, then the smaller update. Prior stopped mining and training calls had 1,451 and 947 seconds of worker time. Carry $3 and $2 respectively toward the budget, with full reservations for every ongoing screen. HF total $137.47.

### astra-dpo-80-half

Modal H200 app `ap-N3PhsgFP6c8RgJi3mDuN6R`, call `fc-01M9QBA0KRZQHT4AJG0B00RQ4D`. Reserved $3.60.

```sh
python scripts/hf_direct.py astra-modal "eval --model Usmish/ministral3-8b-sqlforge@371013937833f2fdc10c266b3de9385fea22f3a1+soup:0.5*astra-dpo-v8/checkpoint-80 --what sqlforge:0 spider bird --tag astra-dpo-80-half" --minutes 24 --detach
```

### astra-dpo-80-075

Modal H200 app `ap-b9SxmFDjaGX0oUMVKgcj5G`, call `fc-01M9QBA4BM7SR6EPF5Z0R7TXYM`. Reserved $3.60.

```sh
python scripts/hf_direct.py astra-modal "eval --model Usmish/ministral3-8b-sqlforge@371013937833f2fdc10c266b3de9385fea22f3a1+soup:0.75*astra-dpo-v8/checkpoint-80 --what sqlforge:0 spider bird --tag astra-dpo-80-075" --minutes 24 --detach
```

### DPO screens at original strength

Worker duration and GPU cost at $4.99/h, excluding startup, CPU and RAM. The last RESULT line is cumulative.

- astra-dpo-20-screen, 885 s, $1.23. `RESULT {"tag": "astra-dpo-20-screen", "sqlforge_s0": {"execution_accuracy": 0.9613, "unseen_template_accuracy": 0.8082, "hard_accuracy": 0.9265, "seen_template_accuracy": 0.9954, "heldout_accuracy": 0.95, "indist_accuracy": 0.9661}, "spider": 0.8066, "bird": 0.124}`
- astra-dpo-40-screen, 866 s, $1.20. `RESULT {"tag": "astra-dpo-40-screen", "sqlforge_s0": {"execution_accuracy": 0.965, "unseen_template_accuracy": 0.8288, "hard_accuracy": 0.9344, "seen_template_accuracy": 0.9954, "heldout_accuracy": 0.9542, "indist_accuracy": 0.9696}, "spider": 0.8037, "bird": 0.13}`
- astra-dpo-60-screen, 878 s, $1.22. `RESULT {"tag": "astra-dpo-60-screen", "sqlforge_s0": {"execution_accuracy": 0.9663, "unseen_template_accuracy": 0.8356, "hard_accuracy": 0.937, "seen_template_accuracy": 0.9954, "heldout_accuracy": 0.9542, "indist_accuracy": 0.9714}, "spider": 0.8046, "bird": 0.136}`
- astra-dpo-80-screen, 865 s, $1.20. `RESULT {"tag": "astra-dpo-80-screen", "sqlforge_s0": {"execution_accuracy": 0.9663, "unseen_template_accuracy": 0.8356, "hard_accuracy": 0.937, "seen_template_accuracy": 0.9954, "heldout_accuracy": 0.9542, "indist_accuracy": 0.9714}, "spider": 0.8075, "bird": 0.132}`

### Development selection

DPO step 80 gained 3 SQLForge answers, all on unseen types, and 1 BIRD answer over v8. Spider lost two (8 gains and 10 losses). The other five DPO specs all lost at least three on Spider. Advance the unscaled step 80 only. Four original-strength screens completed with 3,494 worker seconds in total, reserved $7 for the completed group. HF total $137.47.

### astra-dpo-80-dev

Modal H200 app `ap-C3EBaWP9XvxEKRC0dONnwo`, call `fc-01M9QBRH6PJBGZCN63YX0345NG`. Reserved $3.36.

```sh
python scripts/hf_direct.py astra-modal "eval --model Usmish/ministral3-8b-sqlforge@371013937833f2fdc10c266b3de9385fea22f3a1+astra-dpo-v8/checkpoint-80 --what mmlu spider-realistic spider-syn sqlforge:1,2 --tag astra-dpo-80-dev" --minutes 22 --detach
```

### DPO screens at reduced strength

Worker duration and GPU cost at $4.99/h, excluding startup, CPU and RAM. The last RESULT line is cumulative.

- astra-dpo-80-half, 783 s, $1.09. `RESULT {"tag": "astra-dpo-80-half", "sqlforge_s0": {"execution_accuracy": 0.9637, "unseen_template_accuracy": 0.8219, "hard_accuracy": 0.9318, "seen_template_accuracy": 0.9954, "heldout_accuracy": 0.95, "indist_accuracy": 0.9696}, "spider": 0.8056, "bird": 0.128}`
- astra-dpo-80-075, 856 s, $1.19. `RESULT {"tag": "astra-dpo-80-075", "sqlforge_s0": {"execution_accuracy": 0.9637, "unseen_template_accuracy": 0.8219, "hard_accuracy": 0.9318, "seen_template_accuracy": 0.9954, "heldout_accuracy": 0.95, "indist_accuracy": 0.9696}, "spider": 0.8066, "bird": 0.14}`

### Separate attention and feed-forward updates

Step 80 at full strength lost six answers on Spider-Realistic. The 0.75 merge improved BIRD but lost three Spider answers versus v8. To localize this trade-off, test each component by zeroing the other group's LoRA B matrices in a temporary copy, then merge into pinned v8. On all 476 adapter tensors, checked that A is unchanged, excluded B matrices are zero, and the two B components sum exactly to the original. The original file hash remains fc2f6b37cd81ae68b8d27a3c6953dde650bc92f540cbf15ab74d5bd6cc465776. Closed 1,639 seconds of scaled screening with a $3.50 allowance. HF spend estimate remained $137.47.

### astra-dpo-80-attention

Modal H200 app `ap-ZDMkGnEc7I2tUwhrsSiVyk`, call `fc-01M9QC4TH6GN7JDYX6MMBPTBQX`. Reserved $3.60.

```sh
python scripts/hf_direct.py astra-modal "eval --model Usmish/ministral3-8b-sqlforge@371013937833f2fdc10c266b3de9385fea22f3a1+attention:astra-dpo-v8/checkpoint-80 --what sqlforge:0 spider bird --tag astra-dpo-80-attention" --minutes 24 --detach
```

### astra-dpo-80-mlp

Modal H200 app `ap-2gyb5RZBw8psmpcNswiky1`, call `fc-01M9QC4Y89JD05P1J0BDHWA2QV`. Reserved $3.60.

```sh
python scripts/hf_direct.py astra-modal "eval --model Usmish/ministral3-8b-sqlforge@371013937833f2fdc10c266b3de9385fea22f3a1+mlp:astra-dpo-v8/checkpoint-80 --what sqlforge:0 spider bird --tag astra-dpo-80-mlp" --minutes 24 --detach
```

### Full-strength step 80 development result

Worker duration and GPU cost at $4.99/h, excluding startup, CPU and RAM. The last RESULT line is cumulative.

- astra-dpo-80-dev, 562 s, $0.78. `RESULT {"tag": "astra-dpo-80-dev", "mmlu": 0.696, "spider-realistic": 0.7283, "spider-syn": 0.6886, "sqlforge_s1": {"execution_accuracy": 0.9575, "unseen_template_accuracy": 0.8012, "hard_accuracy": 0.9182, "seen_template_accuracy": 0.9969, "heldout_accuracy": 0.9625, "indist_accuracy": 0.9554}, "sqlforge_s2": {"execution_accuracy": 0.9525, "unseen_template_accuracy": 0.7748, "hard_accuracy": 0.9081, "seen_template_accuracy": 0.9938, "heldout_accuracy": 0.9417, "indist_accuracy": 0.9571}}`

### DPO component screen results

Worker duration and GPU cost at $4.99/h, excluding startup, CPU and RAM. The last RESULT line is cumulative.

- astra-dpo-80-attention, 889 s, $1.23. `RESULT {"tag": "astra-dpo-80-attention", "sqlforge_s0": {"execution_accuracy": 0.9613, "unseen_template_accuracy": 0.8082, "hard_accuracy": 0.9265, "seen_template_accuracy": 0.9954, "heldout_accuracy": 0.95, "indist_accuracy": 0.9661}, "spider": 0.8085, "bird": 0.128}`
- astra-dpo-80-mlp, 837 s, $1.16. `RESULT {"tag": "astra-dpo-80-mlp", "sqlforge_s0": {"execution_accuracy": 0.9637, "unseen_template_accuracy": 0.8219, "hard_accuracy": 0.9318, "seen_template_accuracy": 0.9954, "heldout_accuracy": 0.95, "indist_accuracy": 0.9696}, "spider": 0.8066, "bird": 0.136}`

### Component decisions and supplemental checks

Attention alone lost one question against v8 on each screen suite, within tolerance. MLP alone gained three BIRD answers but lost three on Spider. Check attention on the remaining development suites. Also check the 0.75 update because it had the highest BIRD score and met the original v7 screen. It remains ineligible against v8. Reserve $32 against the completed calls through 09:51 UTC (observed credit delta $29.43). HF estimate $137.47, no new HF compute.

### astra-dpo-attention-dev

Modal H200 app `ap-TMXH1t0CR1pODiKnDAeMN5`, call `fc-01M9QD16D651PQ1PEKPAMT49QT`. Reserved $3.00.

```sh
python scripts/hf_direct.py astra-modal "eval --model Usmish/ministral3-8b-sqlforge@371013937833f2fdc10c266b3de9385fea22f3a1+attention:astra-dpo-v8/checkpoint-80 --what mmlu spider-realistic spider-syn sqlforge:1,2 --tag astra-dpo-attention-dev" --minutes 19 --detach
```

### astra-dpo-075-dev

Modal H200 app `ap-OT3dp5sL3Iux9nNicqGf8g`, call `fc-01M9QD1AJH30HGZ1B5QXSSZVWN`. Reserved $3.00.

```sh
python scripts/hf_direct.py astra-modal "eval --model Usmish/ministral3-8b-sqlforge@371013937833f2fdc10c266b3de9385fea22f3a1+soup:0.75*astra-dpo-v8/checkpoint-80 --what mmlu spider-realistic spider-syn sqlforge:1,2 --tag astra-dpo-075-dev" --minutes 19 --detach
```

### Attention-only and 0.75 development results

Worker duration and GPU cost at $4.99/h, excluding startup, CPU and RAM. The last RESULT line is cumulative.

- astra-dpo-attention-dev, 558 s, $0.77. `RESULT {"tag": "astra-dpo-attention-dev", "mmlu": 0.694, "spider-realistic": 0.7303, "spider-syn": 0.6905, "sqlforge_s1": {"execution_accuracy": 0.9575, "unseen_template_accuracy": 0.8012, "hard_accuracy": 0.9182, "seen_template_accuracy": 0.9969, "heldout_accuracy": 0.9625, "indist_accuracy": 0.9554}, "sqlforge_s2": {"execution_accuracy": 0.9563, "unseen_template_accuracy": 0.7947, "hard_accuracy": 0.9162, "seen_template_accuracy": 0.9938, "heldout_accuracy": 0.95, "indist_accuracy": 0.9589}}`
- astra-dpo-075-dev, 562 s, $0.78. `RESULT {"tag": "astra-dpo-075-dev", "mmlu": 0.695, "spider-realistic": 0.7343, "spider-syn": 0.6963, "sqlforge_s1": {"execution_accuracy": 0.9563, "unseen_template_accuracy": 0.795, "hard_accuracy": 0.9156, "seen_template_accuracy": 0.9969, "heldout_accuracy": 0.9625, "indist_accuracy": 0.9536}, "sqlforge_s2": {"execution_accuracy": 0.9563, "unseen_template_accuracy": 0.7947, "hard_accuracy": 0.9162, "seen_template_accuracy": 0.9938, "heldout_accuracy": 0.95, "indist_accuracy": 0.9589}}`

### Single merge from v7

The two-stage 0.75 merge reached 70/500 on BIRD but missed Realistic by three answers against v7 and v8. Test rounding sensitivity by combining the v7 correction (0.5) and DPO (0.75) adapters in rank 64, alpha 128, then merging into the original v7 once. DPO was still trained from pinned v8. Verified all 476 tensors in the scratch adapter by splitting along rank and checking each half against the original (A) or scaled (B) matrix. HF estimate $137.47.

### astra-joint-screen

Modal H200 app `ap-difulGOKYe1hsk85rhoZb7`, call `fc-01M9QDAB7KTF0GG238T1RA4PZC`. Reserved $3.60.

```sh
python scripts/hf_direct.py astra-modal "eval --model Usmish/ministral3-8b-sqlforge@8037e4ec50f56dc310e0a6825563e696e3f894cc+soup:0.5*astra-fix/checkpoint-80,0.75*astra-dpo-v8/checkpoint-80 --what sqlforge:0 spider bird --tag astra-joint-screen" --minutes 24 --detach
```

### Single-merge screen results

Worker duration and GPU cost at $4.99/h, excluding startup, CPU and RAM. The last RESULT line is cumulative.

- astra-joint-screen, 891 s, $1.24. `RESULT {"tag": "astra-joint-screen", "sqlforge_s0": {"execution_accuracy": 0.9663, "unseen_template_accuracy": 0.8356, "hard_accuracy": 0.937, "seen_template_accuracy": 0.9954, "heldout_accuracy": 0.9542, "indist_accuracy": 0.9714}, "spider": 0.8095, "bird": 0.14}`

### Single-merge confirmation

The single merge gained three SQLForge and five BIRD correct answers at equal Spider accuracy versus v8. On seed 0 the gains came from four unseen misses becoming hits and one unseen hit becoming a miss. All other calls completed. Modal workspace credit delta $32.09 at 10:11 UTC, allow $36 for all completed calls. HF Jobs estimate $137.47.

### astra-joint-dev

Modal H200 app `ap-m1q7ZawqloeKKn46LRp3ih`, call `fc-01M9QE6A9G34EAZ6148HVHGS69`. Reserved $2.88.

```sh
python scripts/hf_direct.py astra-modal "eval --model Usmish/ministral3-8b-sqlforge@8037e4ec50f56dc310e0a6825563e696e3f894cc+soup:0.5*astra-fix/checkpoint-80,0.75*astra-dpo-v8/checkpoint-80 --what mmlu spider-realistic spider-syn sqlforge:1,2 --tag astra-joint-dev" --minutes 18 --detach
```

### Single-merge development results

Worker duration and GPU cost at $4.99/h, excluding startup, CPU and RAM. The last RESULT line is cumulative.

- astra-joint-dev, 560 s, $0.78. `RESULT {"tag": "astra-joint-dev", "mmlu": 0.695, "spider-realistic": 0.7283, "spider-syn": 0.6944, "sqlforge_s1": {"execution_accuracy": 0.9575, "unseen_template_accuracy": 0.8012, "hard_accuracy": 0.9182, "seen_template_accuracy": 0.9969, "heldout_accuracy": 0.9625, "indist_accuracy": 0.9554}, "sqlforge_s2": {"execution_accuracy": 0.9537, "unseen_template_accuracy": 0.7815, "hard_accuracy": 0.9108, "seen_template_accuracy": 0.9938, "heldout_accuracy": 0.9417, "indist_accuracy": 0.9589}}`

### Decision at 10:21 UTC on Dec 13

Keep v8. The DPO round tested nine merged variants (four training checkpoints, two lower strengths, two component selections, one combined merge). Four received follow-up development checks. All four lost 3–6 correct answers on Spider-Realistic against both v7 and v8. Five items v8 got right were lost by every one of those four variants. No new candidate qualified for fresh, ARC or GSM8K confirmation. No evaluation data entered training.

The strongest screen was `Usmish/ministral3-8b-sqlforge@8037e4ec50f56dc310e0a6825563e696e3f894cc+soup:0.5*astra-fix/checkpoint-80,0.75*astra-dpo-v8/checkpoint-80`. This is a rejected experiment. The two terms were applied together to pinned v7 in scratch. Results in correct answers:

| Suite | v7 | v8 | Single merge |
|---|---:|---:|---:|
| SQLForge 0 / 1 / 2 | 767 / 765 / 767 | 770 / 768 / 766 | 773 / 766 / 763 |
| Unseen 0 / 1 / 2 | 116 / 128 / 122 | 119 / 131 / 121 | 122 / 129 / 118 |
| Spider | 835 | 837 | 837 |
| Spider-Syn | 718 | 717 | 718 |
| Spider-Realistic | 376 | 376 | 370 |
| BIRD | 61 | 65 | 70 |
| MMLU | 697 | 696 | 695 |

Across the development seeds the single merge got 2,302/2,400 and 369/458 unseen, versus 2,304 and 371 for v8. Its 6-answer Realistic loss was 2 gains and 8 losses, and seed 2 fell by 3 against v8 and 4 against v7. Compare with `PYTHONPATH=. python experiments/astra/astra-compare.py astra-joint-screen astra-joint-dev`.

No Astra apps active. The main model file list and blob IDs matched the pinned v8 revision except README.md. No model or dataset published, overwritten or deleted. At 10:21 UTC Modal reported $214.58 credits used, $0 billed and $15.42 left, subject to billing lag. That is $18.78 for the preference round and $33.23 across all Astra Modal work. HF Jobs still $137.47 across 124 jobs, no new compute. Combined Astra usage estimate $50.53 including the original $17.30 HF work.
