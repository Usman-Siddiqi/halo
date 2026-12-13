---
license: apache-2.0
base_model: mistralai/Ministral-3-8B-Instruct-2512-BF16
library_name: transformers
pipeline_tag: text-generation
language:
- en
tags:
- text-to-sql
- sql
- sqlite
- halo
- white-circle-halo-competition
datasets:
- Usmish/sqlforge-final-train
---

# SQLForge 8B: Ministral 3 8B that writes SQL that runs

Built for the **White Circle Halo Competition** (ft-mistral track), post-trained with [Halo](https://github.com/whitecircle/halo).

Give it a SQLite schema and a question in English; it answers with one SQLite query in a ```` ```sql ```` block. It was trained only on answers that were checked by running them: its own correct samples, plus teacher answers on the questions it kept missing, kept only when they returned the right rows.

## Results

Greedy decoding, Hugging Face transformers, scored by executing the query and comparing rows with the reference query's (row order counts on SQLForge when the question asks for one, on Spider when the reference has ORDER BY, never on BIRD; 2 BIRD reference queries fail to run and count as wrong for both models).

| Test | Ministral 3 8B (base) | SQLForge 8B |
|---|---|---|
| SQLForge, seeds 0 / 1 / 2 (800 questions each) | 72.6 / 74.4 / 72.6 | **96.3 / 96.0 / 95.8** |
| SQLForge, fresh seeds 9001 / 9002 / 9003 | 73.8 / 75.1 / 73.0 | **97.4 / 97.3 / 95.9** |
| SQLForge, domains never trained on (720 questions, fresh seeds) | 72.4 | **96.3** |
| SQLForge, question types held out of training (seeds 0-2 pooled, 458 questions) | 52.6 | **81.0** |
| SQLForge, held-out types on held-out domains (119 questions, fresh seeds) | 52.1 | **85.7** |
| Spider dev (1,034) | 65.0 | **80.9** |
| Spider-Syn (1,034) | 54.3 | **69.3** |
| Spider-Realistic (508) | 62.6 | **74.0** |
| BIRD Mini-Dev (500) | 9.4 | **13.0** |
| MMLU (1,000 questions) | 71.2 | 69.6 |

Paired bootstrap 95% intervals: SQLForge +22.9 [+21.2, +24.6] on the fresh seeds, Spider +16.0 [+13.4, +18.6], BIRD +3.6 [+0.8, +6.4]. Resampling whole databases instead keeps all three above zero. All ten SQLForge domains share one three-table layout, so held-out domains test new names and values; Spider and BIRD test other schemas. The held-out question types are new to SQLForge training, though Spider and BIRD training answers contain similar SQL.

## Use

```python
from transformers import AutoModelForImageTextToText, AutoTokenizer

repo = "Usmish/ministral3-8b-sqlforge"
model = AutoModelForImageTextToText.from_pretrained(repo, dtype="bfloat16", device_map="auto")
tokenizer = AutoTokenizer.from_pretrained(repo)

system = ("You are an expert SQLite analyst. Given a database schema and a question, write ONE SQLite query that "
          "answers it. Select only the columns the question asks for, in the order it asks. Reply with the query in a "
          "```sql code block and nothing else.")
schema = "CREATE TABLE ships (id INTEGER PRIMARY KEY, name TEXT, built_year INTEGER, tonnage REAL);"
question = "Which ship is the heaviest?"
messages = [{"role": "system", "content": system},
            {"role": "user", "content": f"Database schema:\n{schema}\n\nQuestion: {question}"}]
inputs = tokenizer.apply_chat_template(messages, add_generation_prompt=True, return_dict=True,
                                       return_tensors="pt").to(model.device)
out = model.generate(**inputs, max_new_tokens=512, do_sample=False)
print(tokenizer.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True))
```

For real databases with coded values (BIRD style), add a few example rows per table to the schema as a SQL comment, and put any hint after the question as `\nHint: ...`.

## Training

LoRA (r32, language model only; the vision tower is unchanged) with Halo 1.3.0 SFT and offline GRPO, merged after each round:

1. Two rounds of rejection-sampling fine-tuning on SQLForge (the model's own executed-and-correct answers).
2. Offline GRPO with an execution reward, on groups sampled from the current model.
3. Five rounds of targeted distillation: find the Spider-train and BIRD-train questions the model solves at most 4 times in 8, have teachers answer them (OmniSQL-32B, Qwen2.5-Coder-32B, Mistral Medium and Large, GLM-5.3, DeepSeek-V4-Flash and -Pro), keep only answers that return the reference rows, and mix them with the model's own correct answers.
4. One self-correction round: on Spider-train and BIRD-train questions it still missed, the model answered once greedily and 6 times by sampling, and each failed or empty answer got one repair attempt with the database's error or empty result. Its own answers that returned the reference rows on 368 of those questions became targets, mixed with 2,560 verified answers from earlier rounds. This adapter is merged at half strength.

The reference SQL is never fed in as a target; answers are kept for the rows they return, which filters out most wrong ones. Data: [`Usmish/sqlforge-final-train`](https://huggingface.co/datasets/Usmish/sqlforge-final-train). Write-up, code and evals: see the competition submission.

## Overlap with the evaluation

No SQLForge evaluation prompt (schema plus question) appears in training; evaluation databases come from seeds the training generator never uses, and three domains are held out entirely. Spider and BIRD training questions come from their train splits, whose databases are disjoint from dev and Mini-Dev. Fuzzy matching over every training row finds 23 generic near-duplicate questions between Spider train and dev (on different databases); without them Spider dev is 80.9. Spider's train split has its own Formula 1 database, and 55 BIRD Mini-Dev questions use BIRD's; without them BIRD is 12.8.

## Limitations

SQLite only, one question per turn. BIRD-style questions that hinge on stored codes and values stay hard. SQLForge question types held out of training score about 18 points below trained ones (81 against 99.5).
