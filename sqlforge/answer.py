"""Execution-guided answering: sample several queries, run them, repair the ones that fail, vote on the results.

The model writes a greedy query plus k sampled ones. Every query runs on the database; a query that errors (or,
with repair_empty, returns no rows) goes back to the model with the error as a second turn, for up to
repair_rounds rounds. The answer is the query whose result most candidates agree on, ties going to the greedy one.
Nothing here sees the gold SQL: it only uses the database the question is asked about.
"""
import sqlite3
import sys
from collections import defaultdict
import multiprocessing
from concurrent.futures import ProcessPoolExecutor

from .execute import _norm, extract_sql, run_sql
from .generate import build_db

CANDIDATE_STEPS = 100_000_000  # a model query past this many SQLite VM steps counts as failed

FIX_ERROR = ("That query fails in SQLite with: {err}\nWrite a corrected query. Reply with the query in a ```sql "
             "code block and nothing else.")
FIX_EMPTY = ("That query runs but returns no rows. If the question's values are spelled or cased differently in "
             "the data, or a condition is wrong, fix it; if no rows is the right answer, repeat the query. Reply "
             "with the query in a ```sql code block and nothing else.")


def sqlite_error(con: sqlite3.Connection, sql: str, max_steps: int) -> str:
    """The reason run_sql refused or failed a query, as one line for the model."""
    s = sql.strip().rstrip(";").strip()
    if not s:
        return "no SQL query found in the reply"
    if ";" in s:
        return "more than one statement; write a single SELECT"
    if not s.lower().startswith(("select", "with")):
        return "only a single SELECT (or WITH) query is allowed"
    steps = [0]

    def guard():
        steps[0] += 1
        return 1 if steps[0] * 1000 > max_steps else 0

    con.set_progress_handler(guard, 1000)
    try:
        con.execute(s).fetchmany(1)
        return "the query ran too long (likely an unintended cross join)"
    except Exception as e:
        msg = str(e)
        return "the query ran too long (likely an unintended cross join)" if msg == "interrupted" else msg
    finally:
        con.set_progress_handler(None, 0)


def result_key(rows):
    """Order-insensitive fingerprint of a result set, for grouping candidates that return the same answer."""
    width = len(rows[0]) if rows else 0
    return width, tuple(sorted((tuple(_norm(v) for v in r) for r in rows), key=repr))


def open_db(key: str) -> sqlite3.Connection:
    """A read-only connection for a database key: a SQLite file path, or "<domain>:<seed>" for a generated one."""
    if key.endswith((".sqlite", ".db")):
        con = sqlite3.connect(f"file:{key}?mode=ro", uri=True)
        con.text_factory = lambda b: b.decode(errors="replace")
        return con
    domain, seed = key.rsplit(":", 1)
    return build_db(domain, int(seed))[0]


_worker_dbs = {}


def _run(job):
    """Worker: execute one candidate; returns (ok, rows, error message or None)."""
    key, sql, steps = job
    if key not in _worker_dbs:
        _worker_dbs[key] = open_db(key)
    con = _worker_dbs[key]
    ok, rows = run_sql(con, sql, steps)
    return ok, rows, None if ok else sqlite_error(con, sql, steps)


def _execute_all(cands, pool):
    """cands: list of (candidate dict, db key, steps). Fills sql/ok/rows/err in place, in parallel."""
    for cand, _, _ in cands:
        cand["sql"] = extract_sql(cand["text"])
    jobs = [(key, cand["sql"], min(steps, CANDIDATE_STEPS)) for cand, key, steps in cands]
    for (cand, _, _), (ok, rows, err) in zip(cands, pool.map(_run, jobs, chunksize=8)):
        cand["ok"], cand["rows"], cand["err"] = ok, rows, err


def _needs_fix(cand, repair_empty):
    return (not cand["ok"]) or (repair_empty and cand["ok"] and not cand["rows"])


def answer(generate, items, k=8, temperature=0.7, repair_rounds=2, repair_empty=True, workers=8):
    """generate(convs, n, temperature) -> list of n texts per conv. items[i] has "conv" (system + user messages),
    "db" (a key open_db accepts) and "steps" (the SQLite VM step budget). Returns, per item, its chains: lists of
    attempts, the greedy query's chain first, then one per sampled query; each repair appends an attempt."""
    greedy = generate([it["conv"] for it in items], 1, 0.0)
    sampled = generate([it["conv"] for it in items], k, temperature) if k else [[] for _ in items]
    chains = [[[{"text": greedy[i][0]}]] + [[{"text": t}] for t in sampled[i]] for i in range(len(items))]
    with ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context("spawn")) as pool:
        _execute_all([(chain[0], it["db"], it["steps"]) for it, ch in zip(items, chains) for chain in ch], pool)
        for _ in range(repair_rounds):
            todo = []
            for i, it in enumerate(items):
                for c, chain in enumerate(chains[i]):
                    last = chain[-1]
                    if _needs_fix(last, repair_empty):
                        last["note_out"] = FIX_ERROR.format(err=last["err"]) if not last["ok"] else FIX_EMPTY
                        conv = list(it["conv"])
                        for att in chain:  # the whole repair history, so the model doesn't loop
                            conv += [{"role": "assistant", "content": att["text"]},
                                     {"role": "user", "content": att["note_out"]}]
                        todo.append((i, c, conv))
            print(f"repair round: {len(todo)} queries to fix", file=sys.stderr)
            if not todo:
                break
            outs = generate([conv for _, _, conv in todo], 1, 0.0)
            new = []
            for (i, c, _), out in zip(todo, outs):
                cand = {"text": out[0]}
                chains[i][c].append(cand)
                new.append((cand, items[i]["db"], items[i]["steps"]))
            _execute_all(new, pool)
    return chains


def _version(chain, repair):
    """repair "none": the first attempt; "errors": the first attempt that executes (empty results kept);
    "all": the last attempt."""
    if repair == "none":
        return chain[0]
    if repair == "errors":
        return next((a for a in chain if a["ok"]), chain[-1])
    return chain[-1]


def pick(chains, use_samples=True, repair="all", prefer_nonempty=True):
    """Choose one candidate from an item's chains: the most common result among executable candidates, ties to
    the greedy chain. Falls back to the greedy candidate when nothing executes."""
    pool = chains if use_samples else chains[:1]
    cands = [(c, _version(chain, repair)) for c, chain in enumerate(pool)]
    greedy = cands[0][1]
    votes = defaultdict(list)
    for c, cand in cands:
        if cand["ok"]:
            votes[result_key(cand["rows"])].append(c)
    if not votes:
        return greedy
    def score(key):
        members = votes[key]
        nonempty = 1 if (key[1] or not prefer_nonempty) else 0
        return (nonempty, len(members), 0 in members)
    best = max(votes, key=score)
    return cands[votes[best][0]][1]
