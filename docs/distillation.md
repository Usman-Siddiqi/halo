# Teacher distillation (final-v3)

final-v3 = final-v2 + LoRA adapter `distill-spsf-v1/checkpoint-200` (r32, alpha 64, lr 2e-5 cosine, 20 warmup
steps, batch 32). Code: `sqlforge/distill.py`, `scripts/modal_distill.py`.

## Data selection

1. **Prompts.** Spider's `train_spider.json` (7,000 questions; databases disjoint from Spider dev) and fresh
   SQLForge training databases, seeds 2000-2149 of the 7 training domains (8,400 questions; `train_items`, which
   drops every `HELDOUT_TEMPLATES` type). Items whose gold query fails or returns no rows are skipped: 6,743
   Spider and 8,400 SQLForge prompts remain.
2. **Student pass.** final-v2 samples 8 answers per prompt (vLLM, T=0.7, top-p 0.95). Each answer is executed
   and compared to the gold result; a prompt's rate is the share of its 8 answers that match.
3. **Teacher pass.** On the same prompts, 8 answers each at the same settings: OmniSQL-32B (Apache-2.0) on
   Spider, Qwen2.5-Coder-32B-Instruct (Apache-2.0) on SQLForge, both fp8 on one H100, same prompt as the student.
   Teacher answers are kept only if they execute to the gold result.
4. **Rows** (`distill.merge`, `max_student_rate=0.5`):
   - a prompt where final-v2's rate is <= 0.5 and the teacher has a correct answer gets up to 2 distinct correct
     teacher queries: **900 Spider prompts** and 44 SQLForge prompts;
   - any other prompt final-v2 solves gets 1 of its own correct queries (5,218 Spider, 8,354 SQLForge);
   - 618 prompts that neither solved are dropped.
   These add up to 15,134 of the 15,143 prompts. `distill.merge` keys prompts by database and question, so a question
   that appears twice for the same database counts once; that most likely accounts for the other 9.
   Total 15,151 rows (6,715 Spider, 8,436 SQLForge), shuffled with seed 0, in the SQLForge chat format with the
   SQL in a ```sql block. The gold SQL itself is never a training target.
5. **Training.** One epoch is 466 steps. Checkpoint 200 has seen the first 200 x 32 = **6,400 rows** of the
   shuffled file (a random ~42% of it); the cosine schedule ran over all 466 steps.

## Checkpoint choice (disclosed)

Checkpoints 200 and 466 were both scored on the same evals we report, and 200 was picked because it scored
better on them:

| | SQLForge s0 / s1 / s2 | unseen types | Spider dev | MMLU (1k) |
|---|---|---|---|---|
| final-v2 | 94.6 / 94.4 / 91.9 | 73 / 73 / 60 | 75.2 | 69.5 |
| checkpoint-200 | 94.9 / 95.4 / 93.4 | 74.0 / 78.3 / 68.2 | 78.6 | 69.2 |
| checkpoint-466 | 93.3 / 93.1 / 91.9 | 65.1 / 67.1 / 60.3 | 78.3 | 69.3 |

So the checkpoint was selected on the test sets; no separate validation split was used for that choice.
