"""Run SQL safely against an in-memory SQLite database and compare result sets."""
import re
import sqlite3
from itertools import combinations

MAX_STEPS = 2_000_000  # SQLite VM steps before a query is aborted (guards against runaway cross joins)


def run_sql(con: sqlite3.Connection, sql: str):
    """Return (ok, rows). Read-only: anything but a single SELECT/WITH statement fails."""
    s = sql.strip().rstrip(";").strip()
    if not re.match(r"(?is)^\s*(select|with)\b", s) or ";" in s:
        return False, None
    steps = [0]

    def guard():
        steps[0] += 1
        return 1 if steps[0] * 1000 > MAX_STEPS else 0

    con.set_progress_handler(guard, 1000)
    try:
        return True, con.execute(s).fetchall()
    except (sqlite3.Error, sqlite3.Warning, OverflowError, ValueError):
        return False, None
    finally:
        con.set_progress_handler(None, 0)


def _norm(v):
    if isinstance(v, float):
        return round(v, 2) + 0.0
    if isinstance(v, int) and not isinstance(v, bool):
        return float(v)
    if isinstance(v, str):
        try:
            return round(float(v), 2) + 0.0
        except ValueError:
            return v.strip()
    return v


def same_result(pred_rows, gold_rows, ordered: bool) -> bool:
    """Execution match. Column order must match; row order only when the question asks for an order."""
    if pred_rows is None:
        return False
    p = [tuple(_norm(v) for v in r) for r in pred_rows]
    g = [tuple(_norm(v) for v in r) for r in gold_rows]
    if ordered:
        return p == g
    return sorted(p, key=repr) == sorted(g, key=repr)


def lenient_same_result(pred_rows, gold_rows, ordered: bool) -> bool:
    """Like same_result, but extra predicted columns are allowed: some in-order subset of the predicted columns
    must match. Separates "wrong answer" from "answered with more columns than asked"."""
    if pred_rows is None or not gold_rows or not pred_rows:
        return same_result(pred_rows, gold_rows, ordered)
    wp, wg = len(pred_rows[0]), len(gold_rows[0])
    if wp < wg:
        return False
    return any(same_result([tuple(r[i] for i in cols) for r in pred_rows], gold_rows, ordered)
               for cols in combinations(range(wp), wg))


SQL_BLOCK = re.compile(r"```(?:sql|sqlite)?\s*(.*?)```", re.S | re.I)


def extract_sql(text: str) -> str:
    """Take the last ```sql block if there is one, else the text from the first SELECT/WITH on."""
    blocks = SQL_BLOCK.findall(text or "")
    if blocks:
        return blocks[-1].strip()
    m = re.search(r"(?is)\b(select|with)\b.*", text or "")
    return m.group(0).strip() if m else ""
