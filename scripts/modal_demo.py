"""Public demo API for the SQLForge model on Modal: the front end (Lovable) calls it over HTTPS.

    modal deploy scripts/modal_demo.py

GET  /databases                      demo databases (fresh SQLForge databases from held-out domains): schema,
                                     example rows and example questions
POST /ask {database, question}       our model and the untouched base model each write a query; both run on the
                                     database and come back with their rows and whether they match the reference
                                     answer when the question is one of the examples
POST /ask {schema, question}         bring your own schema: both models write a query, nothing runs

Each model runs on its own GPU and scales to zero when idle.
"""
import time
from pathlib import Path

import modal

REPO = Path(__file__).resolve().parent.parent
OURS = "Usmish/ministral3-8b-sqlforge"
BASE = "mistralai/Ministral-3-8B-Instruct-2512-BF16"
DEMO_SEED = 900_000
DEMO_DOMAINS = ["brewery", "observatory", "harbor"]

app = modal.App("sqlforge-demo")
llm_image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("vllm==0.32.0", "huggingface_hub")
    .env({"HF_HOME": "/mnt/halo/hf", "PYTHONPATH": "/sqlforge_root", "VLLM_USE_FLASHINFER_SAMPLER": "0"})
    .add_local_dir(REPO / "sqlforge", "/sqlforge_root/sqlforge")
)
web_image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("fastapi[standard]")
    .env({"PYTHONPATH": "/sqlforge_root"})
    .add_local_dir(REPO / "sqlforge", "/sqlforge_root/sqlforge")
)
volume = modal.Volume.from_name("halo-runs", create_if_missing=True, version=2)
SECRETS = [modal.Secret.from_name("huggingface-secret")]


class _Writer:
    model_id = ""

    @modal.enter()
    def load(self):
        from vllm import LLM, SamplingParams

        self.llm = LLM(model=self.model_id, max_model_len=4096, gpu_memory_utilization=0.9,
                       limit_mm_per_prompt={"image": 0}, seed=0)
        self.params = SamplingParams(temperature=0.0, max_tokens=512)

    @modal.method()
    def write(self, schema: str, question: str) -> str:
        from sqlforge.prompt import SYSTEM, user_message

        conv = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user_message(schema, question)}]
        return self.llm.chat([conv], self.params, use_tqdm=False)[0].outputs[0].text

    @modal.method()
    def generate(self, convs: list, n: int, temperature: float) -> list:
        """n texts per conversation; the generator sqlforge.answer drives for the self-checking mode."""
        from vllm import SamplingParams

        sp = SamplingParams(n=n, temperature=temperature, top_p=1.0 if temperature == 0 else 0.95, max_tokens=512)
        return [[c.text for c in o.outputs] for o in self.llm.chat(convs, sp, use_tqdm=False)]


@app.cls(image=llm_image, gpu="A10G", volumes={"/mnt/halo": volume}, secrets=SECRETS, scaledown_window=300,
         timeout=600)
class Ours(_Writer):
    model_id = OURS


@app.cls(image=llm_image, gpu="A10G", volumes={"/mnt/halo": volume}, secrets=SECRETS, scaledown_window=300,
         timeout=600)
class Base(_Writer):
    model_id = BASE


def _databases():
    from sqlforge.generate import build_db, make_items

    out = {}
    for domain in DEMO_DOMAINS:
        con, ddl, _ = build_db(domain, DEMO_SEED)
        tables = [r[0] for r in con.execute("SELECT name FROM sqlite_master WHERE type = 'table'")]
        examples = {t: [list(r) for r in con.execute(f"SELECT * FROM {t} LIMIT 3")] for t in tables}
        columns = {t: [c[1] for c in con.execute(f"PRAGMA table_info({t})")] for t in tables}
        items = make_items(domain, DEMO_SEED, per_db=8)
        out[domain] = dict(schema=ddl, tables=tables, columns=columns, example_rows=examples,
                           questions=[dict(question=it["question"], sql=it["sql"], ordered=it["ordered"],
                                           tier=it["tier"]) for it in items])
    return out


def _answer(con, text, gold):
    from sqlforge.execute import extract_sql, lenient_same_result, run_sql

    sql = extract_sql(text)
    if con is None:
        return {"sql": sql}
    ok, rows = run_sql(con, sql)
    res = {"sql": sql, "ran": ok, "rows": [list(r) for r in (rows or [])[:50]],
           "error": None if ok else "the query did not run on this database"}
    if gold is not None:
        gok, grows = run_sql(con, gold["sql"])
        res["correct"] = bool(ok and gok and lenient_same_result(rows, grows, gold["ordered"]))
    return res


def _verified(database, schema, question, k=6):
    """Our model's self-checked answer on a demo database: sample k queries, run them, send failures back with the
    SQLite error, and keep the result most candidates agree on (sqlforge.answer)."""
    from sqlforge.answer import answer, pick, result_key
    from sqlforge.prompt import SYSTEM, user_message

    conv = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user_message(schema, question)}]
    item = {"conv": conv, "db": f"{database}:{DEMO_SEED}", "steps": 2_000_000}
    chains = answer(lambda convs, n, t: Ours().generate.remote(convs, n, t), [item], k=k, workers=2)[0]
    best = pick(chains)
    agreeing = sum(1 for ch in chains if ch[-1]["ok"] and best["ok"]
                   and result_key(ch[-1]["rows"]) == result_key(best["rows"]))
    return {"text": best["text"], "tries": sum(len(ch) for ch in chains), "agreeing": f"{agreeing}/{len(chains)}"}


@app.function(image=web_image, timeout=600, min_containers=0)
@modal.asgi_app()
def api():
    from fastapi import FastAPI, HTTPException
    from fastapi.middleware.cors import CORSMiddleware
    from pydantic import BaseModel

    web = FastAPI(title="SQLForge demo")
    web.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])
    dbs = _databases()

    class Ask(BaseModel):
        question: str
        database: str | None = None
        schema_sql: str | None = None
        verify: bool = False  # self-checking mode: our model also samples, runs, repairs and votes

    @web.get("/databases")
    def databases():
        return [{"name": k, "schema": v["schema"], "tables": v["tables"], "columns": v["columns"],
                 "example_rows": v["example_rows"], "example_questions": [q["question"] for q in v["questions"]]}
                for k, v in dbs.items()]

    @web.post("/ask")
    def ask(req: Ask):
        if len(req.question) > 500 or (req.schema_sql and len(req.schema_sql) > 8000):
            raise HTTPException(400, "question or schema too long")
        if req.database:
            if req.database not in dbs:
                raise HTTPException(404, f"unknown database; choose one of {sorted(dbs)}")
            db = dbs[req.database]
            from sqlforge.generate import build_db

            con = build_db(req.database, DEMO_SEED)[0]  # per request: a sqlite connection stays on its thread
            schema = db["schema"]
            gold = next((q for q in db["questions"] if q["question"] == req.question), None)
        elif req.schema_sql:
            schema, con, gold = req.schema_sql, None, None
        else:
            raise HTTPException(400, "give a database or a schema_sql")
        t0 = time.time()
        ours_call = Ours().write.spawn(schema, req.question)
        base_call = Base().write.spawn(schema, req.question)
        verified = None
        if req.verify and req.database:
            verified = _verified(req.database, schema, req.question)
        ours, base = ours_call.get(), base_call.get()
        out = {"question": req.question, "ours": _answer(con, ours, gold), "base": _answer(con, base, gold),
               "has_reference": gold is not None, "seconds": round(time.time() - t0, 1)}
        if verified is not None:
            out["ours_verified"] = {**_answer(con, verified["text"], gold), "tries": verified["tries"],
                                    "agreeing": verified["agreeing"]}
        return out

    return web



@app.function(image=modal.Image.debian_slim(python_version="3.12").pip_install("httpx"), timeout=900)
def selftest(url: str) -> str:
    """Call the deployed API from inside Modal: list databases and ask the first example question."""
    import httpx

    dbs = httpx.get(f"{url}/databases", timeout=300, follow_redirects=True).json()
    q = dbs[0]["example_questions"][0]
    resp = httpx.post(f"{url}/ask", json={"database": dbs[0]["name"], "question": q, "verify": True}, timeout=900,
                   follow_redirects=True)
    print(resp.status_code, resp.text[:2000])
    r = resp.json()
    return (f"{dbs[0]['name']}: {q} | ours={r['ours'].get('correct')} base={r['base'].get('correct')} "
            f"verified={r.get('ours_verified', {}).get('correct')} {r['seconds']}s")
