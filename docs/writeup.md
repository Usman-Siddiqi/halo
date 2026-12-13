# SQLForge: teaching Ministral 3 8B to write SQL that runs

White Circle Halo Competition, track **ft-mistral**. Partner tracks: Modal, OpenRouter, Lovable.
Team lead: @Usman-Siddiqi

Model: [`Usmish/ministral3-8b-sqlforge`](https://huggingface.co/Usmish/ministral3-8b-sqlforge) (from `mistralai/Ministral-3-8B-Instruct-2512-BF16`) · Data: [`Usmish/sqlforge-final-train`](https://huggingface.co/datasets/Usmish/sqlforge-final-train) · Code: [`Usman-Siddiqi/halo`](https://github.com/Usman-Siddiqi/halo/tree/work), branch `work` (`sqlforge/`, `scripts/`, `configs/ft-mistral/`)

Ministral 3 8B writes a query that returns the right rows for 74% of questions about databases it has never seen. After post-training with Halo it gets 96.8%. On the seeds we developed on it scores 96.0%, where Mistral's own 14B model gets 78% and a 32B coding model 92%. It also gains 16.0 points on Spider dev, a public benchmark on real databases. We got there by training on the model's own mistakes: each round finds the questions the model still misses, asks several other models to answer them, and keeps only the answers that return the right rows when they are run. A last round trained on the model's own verified answers to questions it still missed, found by sampling it several times and letting it repair a failed query once.

![Base model vs SQLForge 8B on every test](figures/fig1.png)

## Why this task

- **Useful.** Asking a database a question in plain English is something every team with data wants, and a small model can do it on private data without sending it anywhere.
- **Checkable.** A query is right only if running it returns the same rows as the reference query. No judge model and no string matching, and fresh test items cost nothing: every eval seed builds new databases.
- **Not saturated.** On our test the base model gets 73%, Mistral's 14B model 78%, Qwen2.5-Coder 7B 77% and Qwen2.5-Coder 32B 92%. On Spider dev the base model gets 65%, and on BIRD Mini-Dev 9%.

## What we did differently

![One teacher round](figures/fig3.png)

1. **Train on the misses, found again every round.** Each round samples the current model 8 times on the real-database training questions (Spider's train split, and BIRD's from round 2) and runs every answer. SQLForge's training questions were measured only in rounds 1 and 2, since by then the model solved nearly all of them. A question it solves 4 times in 8 or less is a miss, and only misses get teacher answers. The next round starts from the improved model and its remaining misses.
2. **Many teachers, checked by running.** Seven other models supplied answers for the misses over five rounds. We ran two open-weight models ourselves, OmniSQL-32B and Qwen2.5-Coder-32B; Mistral Medium and Mistral Large came through Mistral's API, and GLM-5.3, DeepSeek-V4-Flash and DeepSeek-V4-Pro through OpenRouter. A teacher's answer is kept only if executing it returns the reference rows on that database. That filters out most wrong answers, though a wrong query can still return the right rows by chance. In a 60-question pilot, GLM-5.3, DeepSeek-V4-Flash, Mistral Medium and Mistral Large together solved 31, against about 25 for the best one alone. We never feed in the reference SQL as a target: training on it made the model memorize, as [What did not work](#what-did-not-work) shows. Answers are kept for the rows they return, so a few match the reference text anyway (2% of OmniSQL's); the last round drops those too.
3. **The model's own voice everywhere else.** The rest of each round's data is the model's own correct answers, capped from round 2 on at 3,000 Spider, 3,000 SQLForge and 1,500 BIRD questions. In our runs this taught the hard cases without the model drifting from what it already did well: SQLForge, Spider, BIRD and the reworded Spider tests rose together. Reinforcement learning on the same reward traded one benchmark for another.

## The task and the tests

SQLForge (`sqlforge/`) generates the databases and questions itself, from a seed:

- **10 domains**: retail, library, clinic, school, fleet, studio and gym for training; brewery, observatory and harbor held out. All ten share one shape, three linked tables (a parent, a child that points to it, and a lookup table), and differ in names, values and distractor columns, with realistic random rows and shuffled column order. Spider and BIRD are the tests on other schemas.
- **34 question types**: 18 core (filters, joins, group-by, top-k) and 16 hard (running totals, second-highest, date spans, pivots, "above the group average", anti-joins).
- **Checked at build time**: a question is kept only if its reference answer is non-empty and passes its type's checks, such as no tie at a LIMIT boundary. The wording is templated and not every question is perfectly precise: "above the average total" averages only over the parents that have rows.
- **Scored strictly**: the rows must match, with the asked columns in the asked order (numbers rounded to 2 decimals). Row order matters only when the question asks for one.

| Test | Size | What it checks |
|---|---|---|
| SQLForge seeds 0-2 | 3 × 800 | Our development test. With Spider dev and BIRD, these seeds picked checkpoints |
| SQLForge seeds 9001-9003 | 3 × 800 | Fresh databases kept for confirmation: never used to rank checkpoints, only as a pass/fail check on a chosen candidate |
| … held-out domains | 3 of 10 domains | Brewery, harbor and observatory never appear in training |
| … held-out question types | 6 of 34 types | Withheld from SQLForge training (`HELDOUT_TEMPLATES`). Similar SQL does occur in Spider and BIRD training answers (`OFFSET`, `julianday`, `SUM(CASE WHEN …)`), so these are new SQLForge question types, not SQL the model never saw |
| Spider dev | 1,034 | Real databases, none of them in training |
| Spider-Syn, Spider-Realistic | 1,034, 508 | Spider dev reworded: synonyms for schema words; column names dropped from the question |
| BIRD Mini-Dev | 500 | Real databases with coded values, mostly "challenging" questions; 3 example rows per table and BIRD's evidence hint in the prompt |
| MMLU, ARC-Challenge, GSM8K | 1,000, 1,172, 500 | General ability, to catch regressions |

Every SQL number is execution accuracy in our harness: greedy decoding with plain Hugging Face transformers in the public Halo image, with the same prompt for every model. The one exception is a rival also scored with its own prompt, marked where it appears. Row order counts on SQLForge only where the question asks for one, on Spider only where the reference query has ORDER BY, and never on BIRD, which compares rows in any order. 2 of BIRD Mini-Dev's 500 reference queries (questions 41 and 230) fail to run in SQLite; they count as wrong for every model. MMLU and ARC are scored by the next-token letter, GSM8K by its final number.

## Results

| Test | Questions | Base | Ours | Gain [95% interval] |
|---|---|---|---|---|
| SQLForge seeds 0-2 | 2,400 | 73.2 | **96.0** | +22.8 [+21.1, +24.5] |
| SQLForge fresh seeds 9001-9003 | 2,400 | 74.0 | **96.8** | +22.9 [+21.2, +24.6] |
| … held-out domains | 720 | 72.4 | **96.3** | +23.9 [+20.8, +27.1] |
| … held-out question types | 423 | 53.9 | **84.4** | +30.5 [+25.8, +35.2] |
| Spider dev | 1,034 | 65.0 | **80.9** | +16.0 [+13.4, +18.6] |
| Spider-Syn | 1,034 | 54.3 | **69.3** | +15.1 |
| Spider-Realistic | 508 | 62.6 | **74.0** | +11.4 |
| BIRD Mini-Dev | 500 | 9.4 | **13.0** | +3.6 [+0.8, +6.4] |

Intervals are a paired bootstrap over the per-item results, 10,000 resamples with `scripts/paired_bootstrap.py`, which also pools the three seeds of each group. Questions on one database are not independent, so we also resampled whole databases: the intervals stay above zero (fresh seeds +21.2 to +24.6 over 300 databases, held-out question types +26.0 to +34.9, Spider +12.1 to +20.1 over its 20 databases, BIRD +0.5 to +6.9 over its 11). None of the intervals is adjusted for comparing many tests. The BIRD gain is small, 18 questions of 500; every other gain is large. On domains it never trained on, the model scores within a point of the domains it did train on: 96.3 against 97.1. All ten domains share one table layout, so this shows transfer to new names and values; Spider and BIRD show it on schemas of other shapes.

**By domain and question type** (fresh seeds 9001-9003, base model then ours, number of questions in parentheses):

| | Training domains | Held-out domains |
|---|---|---|
| Question types trained on | 79.1 → **100.0** (1,376) | 76.4 → **98.3** (601) |
| Held-out question types | 54.6 → **83.9** (304) | 52.1 → **85.7** (119) |

Questions new on both counts, a held-out type on a held-out domain, go from 52.1 to 85.7 (102 of 119), level with held-out types on the training domains. The dev seeds show the same pattern: 58.4 to 82.5 on 137 such questions.

**Against larger models** (SQLForge seeds 0, 1, 2; the three other models were scored with the same code and prompt earlier in the project):

| Model | SQLForge |
|---|---|
| Ministral 3 8B (base) | 73.2 (72.6 / 74.4 / 72.6) |
| Qwen2.5-Coder 7B | 76.7 (77.0 / 76.1 / 76.9) |
| Ministral 3 14B | 78.0 (76.7 / 78.0 / 79.2) |
| Qwen2.5-Coder 32B | 92.0 (92.4 / 91.6 / 92.1) |
| **SQLForge 8B (ours)** | **96.0 (96.3 / 96.0 / 95.8)** |

**Against the other Ministral 3 8B SQL entries**, scored with our code and greedy decoding (the Spider-trained one also with its own system prompt):

| Model | Spider dev | Spider-Syn | Spider-Realistic | BIRD Mini-Dev | SQLForge seed 9001 |
|---|---|---|---|---|---|
| Ministral 3 8B (base) | 65.0 | 54.3 | 62.6 | 9.4 | 73.8 |
| raunak2007/ministral3-8b-spider-sql (own prompt) | 77.0 | 68.3 | 68.7 | 3.8 | 53.1 |
| AlbertSteenstrup/Ministral-3-8B-DualDB-SQL-LoRA | 65.7 | | | 9.4 | 71.6 |
| **SQLForge 8B (ours)** | **80.9** | **69.3** | **74.0** | **13.0** | **97.4** |

The Spider-trained adapter scores 77.5 on Spider with our prompt, closer to us, but it falls below the base model on BIRD and on fresh SQLForge databases. In our tests, training on verified answers from both synthetic and real databases kept the gain broad, though BIRD stays low for every model here.

## Did it forget anything?

| General check | Base | Ours |
|---|---|---|
| MMLU (1,000 questions, next-token letter) | 71.2 | 69.6 |
| ARC-Challenge (1,172, next-token letter) | 90.2 | 90.4 |
| GSM8K (500, greedy, final number) | 90.0 | 88.2 |

MMLU drops by 16 questions of 1,000 and GSM8K by 9 of 500; ARC does not drop.

The LoRA adapters touch only the language model's attention and MLP layers; the vision tower is unchanged.

## Overlap check

The judges check for duplicates, so we checked every training row of every stage, 101,711 in all (both RFT rounds, the GRPO prompts, teacher rounds 1 to 5 and the self-correction round), against the SQL tests with `scripts/audit_overlap.py`. It looks for exact matches after normalizing case and punctuation, and near matches at a fuzzy ratio of 90 or more. We also compared the 15,529 distinct training questions with the full MMLU, ARC-Challenge and GSM8K test sets at the same threshold and found no near match.

- **SQLForge.** No test prompt (schema plus question) of seeds 0-2 or 9001-9003 appears in training: test databases come from a seed range the training generator never uses. The questions come from templates, so in the 7 training domains about 78% of test questions share their wording with some training question asked of a different database. The 3 held-out domains share none, and the model scores the same there.
- **Spider.** Training uses Spider's train split, whose databases are disjoint from dev's 20. 6 dev questions match a training question word for word and 23 come within the threshold, all generic ones such as "What is the total number of airlines?" asked of another database. Without those 23 we score 80.9 against the base model's 65.0.
- **BIRD.** Training uses BIRD's train split, whose databases are disjoint from Mini-Dev's, and no Mini-Dev question comes within the threshold. One caveat: Spider's train split has its own copy of a Formula 1 database, and 55 Mini-Dev questions use BIRD's. We get 8 of those 55 right and the base model 4; without them we score 12.8 against the base model's 9.7. The last round's questions leave out that Formula 1 database, and every training question that comes within the threshold of any test question.
- **Spider-Syn and Spider-Realistic**: 15 and 2 near matches; without them we score 69.1 and 73.9.

## Method, round by round

All training ran through Halo 1.3.0 (`whitehalo`, the public `halo:hopper-1.3.0` image) on one GPU: H100s on Modal for the first stages, H200s on Hugging Face Jobs after that. Every stage trains a LoRA adapter on the language model only. RFT round 2 trained a new adapter on the base model with both rounds' rows; from the GRPO stage on, each stage starts from the previous stage's model merged into bf16 weights.

![Accuracy after each stage](figures/fig2.png)

| Stage | Training rows available | SQLForge | Held-out types | Spider | MMLU |
|---|---|---|---|---|---|
| Base | | 73.2 | 52.6 | 65.0 | 71.2 |
| RFT round 1 | own correct answers on SQLForge | 90.4 | 60.5 | 72.2 | 67.2 |
| RFT round 2 | resampled with the round 1 model, 40,338 rows with round 1's | 93.9 | 72.4 | 71.7 | 68.4 |
| Offline GRPO | 809 SQLForge + 2,182 Spider-train groups | 93.6 | 68.9 | 75.2 | 69.5 |
| Teacher round 1 | 2 open-weight teachers, 15,151 rows | 94.5 | 73.5 | 78.6 | 69.2 |
| Teacher round 2 | 4 API teachers (GLM-5.3, DeepSeek-V4-Flash, Mistral Medium, Mistral Large), 10,679 rows | 94.9 | 75.1 | 79.9 | 69.0 |
| Teacher round 3 | 4 API teachers (DeepSeek-V4-Pro in place of Mistral Large), 9,768 rows | 95.2 | 76.4 | 80.0 | 69.6 |
| Teacher round 4 | OmniSQL-32B + all earlier answers, 10,042 rows | 95.9 | 80.1 | 80.0 | 69.3 |
| Teacher round 5 | same teachers, 9,814 rows | 95.8 | 79.9 | 80.8 | 69.7 |
| **Self-correction (final)** | 368 of the model's own verified answers + 2,560 replay rows | **96.0** | **81.0** | **80.9** | **69.6** |

- **Rejection-sampling fine-tuning (RFT).** Sample 8 answers per SQLForge training question from the model itself, run them, keep at most 2 distinct correct ones, and train with Halo SFT. Round 2 samples from the round 1 model on fresh databases, then trains a new adapter on the base model with both rounds' rows.
- **Offline GRPO.** Sample 8 answers per question from the current model, reward 1 if the query returns the right rows and 0 otherwise, keep groups with both right and wrong answers, and train with Halo's offline GRPO (DAPO loss, KL 0.05). Spider's training split joins here.
- **Teacher round 1.** OmniSQL-32B and Qwen2.5-Coder-32B (fp8, one H100) answered every Spider-train and SQLForge training question; their verified answers were used only where the model solved a question 4 times in 8 or less: 900 Spider and 44 SQLForge questions. Details: `docs/distillation.md`.
- **Teacher rounds 2 and 3.** Four API teachers per round, on Spider-train and BIRD-train misses: GLM-5.3, DeepSeek-V4-Flash and Mistral Medium in both, Mistral Large in round 2 and DeepSeek-V4-Pro in round 3, which used only DeepSeek-V4-Flash and Mistral Medium on BIRD (1,201 and 2,312 in round 2; 1,086 and 1,817 in round 3). Verified answers for 494 Spider and 1,352 BIRD questions in round 2, and 428 and 912 in round 3, where round 2's answers were pooled in.
- **Teacher round 4.** With the API budgets spent, we ran OmniSQL-32B ourselves in a Hugging Face Job with vLLM and its own step-by-step prompt (8 answers per question, final SQL kept). It was right on 1,143 of the 2,474 misses it tried (46.2%, with 8 answers per question), more verified answers than any API teacher gave in its round, though prompts and sample counts differed. Pooled with every earlier answer: 498 Spider and 954 BIRD questions taught.
- **Teacher round 5.** No new teacher calls: the pooled answers of rounds 2 to 4 on the remaining 970 Spider and 1,598 BIRD misses, 445 and 888 taught. Merged, it is level on SQLForge, with 2 fewer right out of 2,400, and up by 8 questions on Spider, 5 on Spider-Syn and 4 on MMLU. Gains per round had shrunk to a few questions, so we stopped adding teachers.
- **Self-correction.** A shortlist of 900 Spider-train and 900 BIRD-train questions that round 4's model solved 4 times in 8 or less went to the round-5 model: one greedy answer and 6 samples per question, each run, and every attempt that failed or returned no rows got one repair with the database's error or empty result in front of it. A question still counted as missed if the greedy answer was wrong and at most 3 of the 6 samples were right: 611 Spider and 584 BIRD questions. For those, the most frequent query that returned the reference rows became the target, asked with the plain prompt and no feedback: 307 questions taught by a sample and 61 by a repair. Answers equal to the reference SQL after normalizing were dropped. These 368 rows were mixed with 2,560 verified answers from earlier rounds' sampling (720 Spider, 840 BIRD, 1,000 hard SQLForge) and trained for 80 steps at learning rate 1.25e-5. At full strength the adapter lost 3 questions on MMLU and on Spider-Realistic, so we merged it at half strength (each LoRA B matrix times 0.5, the same as alpha 32).
- **Adopting a round.** A round replaced the previous model only if it was level or better on every test, where level means within 2 questions, and within 1 point on ARC and GSM8K. The self-correction round gained 3 to 5 questions on several tests (BIRD +4, held-out types on the fresh seeds +5) and lost 1 question on seed 2, Spider-Syn, MMLU and GSM8K. Paired against round 5, only the held-out types on the fresh seeds clear zero, +1.2 points [+0.2, +2.4]; the other intervals include it. We did not test which of its ingredients made the difference.

**Settings.** Every stage trains LoRA on the attention and MLP projections with a cosine schedule (20 warmup steps for SFT, 10 for GRPO). One step is 32 conversations for SFT and 8 groups of 8 answers for GRPO.

| Stage | Starts from | LoRA rank / alpha | Learning rate | Max length | Steps kept / run | Rows seen |
|---|---|---|---|---|---|---|
| RFT round 1 | base | 64 / 128 | 1e-4 | 2,048 | one epoch | 18,989 |
| RFT round 2 | base (new adapter) | 32 / 64 | 5e-5 | 2,048 | 1,248 / 1,261 | about 39,900 |
| Offline GRPO | RFT round 2, merged | 32 / 64 | 2e-5 | 3,072 prompt + 512 answer | 367 / 374 | 2,936 groups |
| Teacher round 1 | GRPO, merged | 32 / 64 | 2e-5 | 2,048 | 200 / 466 | 6,400 |
| Teacher rounds 2 to 5 | previous round, merged | 32 / 64 | 2e-5 | 4,096 | 150 / 331, 303, 250, 250 | 4,800 each |
| Self-correction | round 5, merged | 32 / 64, merged at half strength | 1.25e-5 | 4,096 | 80 / 80 | 2,560 |

A teacher round's checkpoint saw only part of its rows, so the row counts in the stage table are what was available, not what was trained on. Round 1 kept step 200, chosen on SQLForge seeds 0-2, Spider dev and MMLU. Rounds 2 to 5 kept step 150, chosen on SQLForge seed 0, Spider dev and BIRD. The fresh seeds never ranked checkpoints; they were run on the chosen candidate as a pass/fail check before adopting it.

## What did not work

- **SFT on the reference SQL.** 100% on question types it trained on, but held-out types collapsed from 53% to about 20% and Spider dropped to 63.4. It memorized the reference style instead of learning SQL. That is why we never feed in the reference query as a target.
- **GRPO on groups sampled from an older model.** Spider rose to 75.7 but held-out types fell 9 points, from 72 to 63. With groups resampled from the current model they fell only 3 points, to 69, and that is the stage we kept. A second GRPO round on freshly sampled groups did not pay: Spider stayed at 78.6 and SQLForge seed 0 fell from 95.5 to 94.8.
- **A teacher that has seen the answer key.** XiYanSQL-QwenCoder-32B was right on 1,678 of 2,692 misses, the most verified answers of any teacher we tried under its own prompt and settings, but 29% of its answers were the reference SQL character for character (OmniSQL: 2%), so it had most likely trained on these questions. Adding them dropped SQLForge seed 0 from 95.8 to 94.3 and held-out types from 78 to 70. A matching result says an answer is probably right; it does not make it a good example.
- **Averaging a round's checkpoints.** The average of round 4's checkpoints 100 to 250 scored 95.1 on SQLForge seed 0, against 95.8 for checkpoint 150 alone, and lost 3 points on held-out types.
- **Blending two finished models.** Stepping from round 4's merged model toward round 5's by 0.5, 0.75, 1.25 and 1.5 times the difference never beat round 5 on every test. Past round 5, BIRD rose by 4 or 5 questions but Spider lost 5.
- **More rounds on top of the final model.** Two more attempts started from the final model. An SFT adapter on verified answers of its own that no earlier round had used gained nothing and lost 3 questions on Spider-Realistic. Halo DPO on 1,850 pairs of the final model's own right and wrong SQL for the same Spider-train or BIRD-train question gave nine merged variants (four checkpoints, two lower strengths, two partial merges and one combined with the self-correction adapter). The four that reached the full development check each lost 3 to 6 questions on Spider-Realistic; the best gained 5 on BIRD and lost 6 there. The self-correction model stayed final.

**Bonus, not in the headline: answer-time checking.** Sampling several answers, running them, repairing the ones that fail and voting on the results (`sqlforge/answer_eval.py`, plain transformers) lifts the GRPO-stage model from 94.5 to 97.0 on SQLForge seed 0, 75.8 to 80.1 on Spider and 11.4 to 19.0 on BIRD. Those baselines are the greedy pass of that harness, which runs its own batching and stop rules; the stage table's 94.6 and 75.2 come from the main harness. Every number above is a single greedy answer.

## Reproduce

Score a model (one command per seed; about 3 minutes per seed on one H200, in the public Halo image):

```bash
python -m sqlforge.eval --model Usmish/ministral3-8b-sqlforge --seed 9001       # any seed builds fresh databases
python -m sqlforge.eval --model mistralai/Ministral-3-8B-Instruct-2512-BF16 --seed 9001
python -m sqlforge.realdb_eval --suite spider --model Usmish/ministral3-8b-sqlforge   # spider-syn, spider-realistic, bird
python -m sqlforge.general_check --suite mmlu --model Usmish/ministral3-8b-sqlforge   # also --suite arc --n 0, --suite gsm8k --n 500
```

Train. The first stages ran on Modal (`scripts/modal_sqlforge.py`: `build_data`, `train`, `sample_rft`, `grpo`, `merge`; teacher round 1 in `scripts/modal_distill.py`). Teacher rounds 2 to 5 ran on Hugging Face Jobs through `scripts/hf_jobs.py`, one job per line, each round starting from the previous round's merged model:

```bash
python scripts/hf_jobs.py sample --model <current> --source spider --out rates-spider-vN   # 8 samples per question
python scripts/hf_jobs.py sample --model <current> --source sqlforge --start 1200 --dbs-per-domain 300 --out rates-sqlforge-v3   # once, round 2
python scripts/hf_jobs.py sample --model <current> --source bird --out rates-bird-vN
python scripts/hf_jobs.py teach --model seeklhy/OmniSQL-32B --prompt omnisql --rates rates-spider-vN rates-bird-vN --out teach-omni-vN
python scripts/api_teacher.py --provider openrouter --model z-ai/glm-5.3 --rates <rates file> --out <teacher file>   # API teachers
python scripts/hf_jobs.py distill --rates rates-spider-vN rates-sqlforge-v3 rates-bird-vN --student-caps 3000 3000 1500 --teachers <teacher files> --out distill-rN
python scripts/hf_jobs.py sft --model <current> --data distill-rN --run distill-rN --save-steps 50 --max-steps 250
python scripts/hf_jobs.py eval --model <current> --lora distill-rN/checkpoint-150 --what sqlforge:0 spider bird
python scripts/hf_jobs.py merge --model <current> --lora distill-rN/checkpoint-150 --out final-vN
# self-correction round, from the round-5 model
python scripts/hf_jobs.py mine --model <round-5 model> --out astra-fix-v7   # sample, run, repair on hard Spider/BIRD-train questions
python scripts/hf_jobs.py sft --model <round-5 model> --data astra-fix-v7 --run astra-fix --lr 1.25e-5 --max-steps 80 --save-steps 40
python scripts/hf_jobs.py merge --model <round-5 model> --lora 'soup:0.5*astra-fix/checkpoint-80' --out final-v8   # half strength
```

These commands read and write our private work repositories (`WORK_REPO` and `CKPT_REPO` in `scripts/hf_jobs.py`) and need the rates and teacher files each step names. Point those two names at your own repositories to run them. To retrain one stage from the released rows instead, copy its folder from the dataset repo to `data/<name>/train.jsonl` in your work repository and run `sft --data <name>`. `sft` runs Halo SFT with `configs/ft-mistral/ministral3-8b-sqlforge-lora.yaml` and the overrides above; `grpo` runs Halo offline GRPO with `configs/ft-mistral/ministral3-8b-sqlforge-grpo.yaml`. The dataset repo holds the training rows of every stage: `sft/` (both RFT rounds, 40,338 rows), `grpo/` (the 2,991 GRPO groups), `distill/` (teacher round 1), `distill-r2b/` to `distill-r5/` (teacher rounds 2 to 5) and `self-correct/` (the last round).

## Platforms used

- **Modal**: the first stages (SFT, RFT sampling, offline GRPO), teacher round 1 with two 32B teachers on H100, their evals, and the demo API on an A10G that scales to zero. About $215 of credits by Modal's own count, about $33 of it for the second agent's experiments, launched from cloud coding agents with `modal deploy` and `Function.spawn`.
- **Hugging Face**: model and dataset hosting, and Hugging Face Jobs (H200; Halo image for training and evals, vLLM image for sampling and the OmniSQL teacher) for teacher rounds 2 to 5, the self-correction round and every eval after them. About $140 over 124 jobs.
- **OpenRouter**: about $15 of teacher calls (GLM-5.3, DeepSeek-V4-Flash, DeepSeek-V4-Pro) for teacher rounds 2 and 3.
- **Mistral's API**: about $100 of teacher calls (Mistral Medium, Mistral Large) for the same rounds.
- **Lovable**: the demo page, [sqlforge-explorer.lovable.app](https://sqlforge-explorer.lovable.app), where you can ask the base model and SQLForge 8B the same question side by side.

## Third-party materials

| Material | Source and version | License | Used for |
|---|---|---|---|
| Ministral 3 8B Instruct | `mistralai/Ministral-3-8B-Instruct-2512-BF16` @ fb3313d | Apache-2.0 | base model |
| OmniSQL-32B | `seeklhy/OmniSQL-32B` @ 409cf67 | Apache-2.0 | teacher (rounds 1, 4) |
| Qwen2.5-Coder-32B-Instruct | `Qwen/Qwen2.5-Coder-32B-Instruct` @ 381fc96 | Apache-2.0 | teacher (round 1), baseline |
| Mistral Medium, Mistral Large | Mistral API, `mistral-medium-latest` and `mistral-large-latest`, Dec 9, 2026 | Mistral terms (restrict image outputs only) | teachers (rounds 2, 3) |
| GLM-5.3, DeepSeek-V4-Flash, DeepSeek-V4-Pro | OpenRouter `z-ai/glm-5.3`, `deepseek/deepseek-v4-flash`, `deepseek/deepseek-v4-pro`, Dec 9, 2026 | GLM-5.3 License; MIT | teachers (rounds 2, 3) |
| Ministral 3 14B, Qwen2.5-Coder-7B | `mistralai/Ministral-3-14B-Instruct-2512-BF16` @ e4cc034, `Qwen/Qwen2.5-Coder-7B-Instruct` @ c03e6d3 | Apache-2.0 | baselines only |
| Spider (train for training, dev for eval) | `HAL-9001/spider-databases` @ 4a01bba | CC BY-SA 4.0 | training questions, eval |
| BIRD train | `birdsql/bird23-train-filtered` @ 4068469, databases from BIRD's site | CC BY-SA 4.0 | training questions |
| BIRD Mini-Dev | `birdsql/bird_mini_dev` @ 5b256b5, `egtimer/bird-minidev-databases` @ 10464f6 | CC BY-SA 4.0 | eval only |
| Spider-Syn, Spider-Realistic | `aherntech/spider-syn` @ 36e6aef, `aherntech/spider-realistic` @ 5763d53 | MIT; CC BY 4.0 | eval only |
| Spider (original release) | `xlangai/spider` @ 0c35091 | CC BY-SA 4.0 | overlap audit only |
| Rival SQL adapters | `raunak2007/ministral3-8b-spider-sql` @ 8e8c76a, `AlbertSteenstrup/Ministral-3-8B-DualDB-SQL-LoRA` @ fa23d64 | Apache-2.0 | evaluation only, for the comparison table |
| XiYanSQL-QwenCoder-32B | `XGenerationLab/XiYanSQL-QwenCoder-32B-2504` @ 5bc7165 | Apache-2.0 | rejected teacher; none of its answers are in the released data or the model |
| MMLU, ARC-Challenge, GSM8K | `cais/mmlu` @ c30699e, `allenai/ai2_arc` @ 210d026, `openai/gsm8k` @ 740312a | MIT; CC BY-SA 4.0; MIT | eval only |

The revisions of the last three rows are the ones current on Dec 13; those runs did not pin a revision. No OpenAI model wrote training data: OpenAI's terms forbid using its output to build competing models. SQLForge's databases and questions are generated by our code.

## How we worked

Built by the team lead with Claude Code agents (Claude Opus) in cloud sessions: the agents wrote the generator and the pipeline, launched every job through Modal and Hugging Face Jobs, and kept a running log of results and decisions. The self-correction round, and the two later attempts that did not beat it, were run by a second coding agent, an OpenAI model in Codex, from a written brief: it wrote the mining and pair-building steps and launched the jobs. Every training target in that round is the model's own SQL, checked by running it; the agent wrote code, not training data.

## Limitations

- SQLite only, one question per turn, no multi-turn repair.
- BIRD-style questions that hinge on stored codes and values stay hard: 13.0 on BIRD Mini-Dev.
- SQLForge question types held out of training score about 18 points below trained ones, 81 against 99.5 on the dev seeds.
- All ten SQLForge domains share one table layout, so the held-out domains test new names and values, not new schema shapes; Spider and BIRD carry that test.
- SQLForge's questions come from templates, so most questions in the training domains have training twins on other databases ([Overlap check](#overlap-check)). The held-out domains, which have none, are the cleaner measure.
- Checkpoints were chosen on the development seeds, Spider dev and BIRD (MMLU in round 1), with no separate validation split. The fresh seeds never ranked checkpoints, but every adopted candidate was run on them as a pass/fail check.
- Merging an adapter into bf16 weights moves scores by a few questions either way (round 4: Spider 80.6 before merging, 80.0 after; round 5: 80.6 before, 80.8 after). Every number for the final model is from the merged weights, built in the scoring job with the same merge code that published them; scoring the published weights again on seed 0 gave the same 800 queries, character for character.
