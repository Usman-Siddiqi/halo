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
