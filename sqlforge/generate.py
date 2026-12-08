"""Build random SQLite databases from a domain spec, and questions with gold SQL over them.

Everything is a pure function of (domain, seed), so a split is reproducible and a new seed gives fresh items.
"""
import random
import sqlite3

from .domains import DOMAINS, FIRST, LAST
from .execute import run_sql

YEARS = [2022, 2023, 2024, 2025]
# Query types never shown in training: the eval scores them separately, so a gain there is transfer to new SQL
# shapes, not recall of a trained template.
HELDOUT_TEMPLATES = frozenset({"running_total", "second_highest", "span_days", "pivot_counts", "group_avg_above_overall",
                               "lookup_attr_by_group"})
DISTRACTORS = [("notes", "TEXT"), ("created_at", "TEXT"), ("is_active", "INTEGER"), ("external_ref", "TEXT"),
               ("updated_by", "TEXT"), ("priority", "INTEGER"), ("legacy_code", "TEXT"), ("score_v2", "REAL")]


def _filler(rng, col, typ):
    if "INTEGER" in typ:
        return rng.randint(0, 9)
    if "REAL" in typ:
        return round(rng.uniform(0, 10), 2)
    if col == "created_at":
        return f"20{rng.randint(18, 25)}-{rng.randint(1, 12):02d}-{rng.randint(1, 28):02d}"
    return rng.choice(["", "n/a", "ok", "check", "x" + str(rng.randint(100, 999))])


def build_db(domain: str, seed: int):
    """Return (sqlite3 connection in memory, schema DDL text, spec)."""
    d = DOMAINS[domain]
    rng = random.Random(f"db:{domain}:{seed}")
    con = sqlite3.connect(":memory:")
    # Column order and a few distractor columns vary per database, so the same question rarely meets the
    # same schema text twice and the model has to read the schema rather than memorise it.
    def table(name, cols):
        extra = rng.sample(DISTRACTORS, rng.randint(0, 3))
        body = cols + [(c, t, None) for c, t in extra]
        head, rest = body[:1], body[1:]
        rng.shuffle(rest)
        body = head + rest
        con.execute(f"CREATE TABLE {name} (" + ", ".join(f"{c} {t}" for c, t, _ in body) + ")")
        ddl.append(f"CREATE TABLE {name} (" + ", ".join(f"{c} {t}" for c, t, _ in body) + ");")
        return [c for c, _, _ in body], {c: t for c, t, _ in body}

    def insert(name, cols, types, values):
        row = [values.get(c, _filler(rng, c, types[c])) for c in cols]
        con.execute(f"INSERT INTO {name} ({', '.join(cols)}) VALUES ({','.join('?' * len(cols))})", row)

    ddl = []
    pcols, ptypes = table(d["parent"], [("id", "INTEGER PRIMARY KEY", 0), (d["parent_name"], "TEXT NOT NULL", 0),
                                        (d["parent_group"], "TEXT NOT NULL", 0), (d["parent_num"], "INTEGER NOT NULL", 0),
                                        (d["parent_year"], "INTEGER NOT NULL", 0)])
    lcols, ltypes = table(d["lookup"], [("id", "INTEGER PRIMARY KEY", 0), (d["lookup_name"], "TEXT NOT NULL", 0),
                                        (d["lookup_num"], "INTEGER NOT NULL", 0)])
    ccols, ctypes = table(d["child"], [("id", "INTEGER PRIMARY KEY", 0),
                                       (d["child_fk"], f"INTEGER NOT NULL REFERENCES {d['parent']}(id)", 0),
                                       (d["child_lookup_fk"], f"INTEGER NOT NULL REFERENCES {d['lookup']}(id)", 0),
                                       (d["child_amount"], "REAL NOT NULL", 0), (d["child_date"], "TEXT NOT NULL", 0),
                                       (d["child_cat"], "TEXT NOT NULL", 0)])
    ddl = "\n".join(ddl)

    n_parent = rng.randint(12, 28)
    names = rng.sample([f"{f} {l}" for f in FIRST for l in LAST], n_parent)
    groups = rng.sample(d["groups"], rng.randint(3, len(d["groups"])))
    for i, name in enumerate(names, 1):
        insert(d["parent"], pcols, ptypes, {"id": i, d["parent_name"]: name, d["parent_group"]: rng.choice(groups),
                                            d["parent_num"]: rng.randint(1, 500),
                                            d["parent_year"]: rng.choice(YEARS[:-1] + [2021, 2020])})
    lookups = rng.sample(d["lookup_values"], rng.randint(4, len(d["lookup_values"])))
    for i, v in enumerate(lookups, 1):
        insert(d["lookup"], lcols, ltypes, {"id": i, d["lookup_name"]: v, d["lookup_num"]: rng.randint(5, 900)})
    active = rng.sample(range(1, n_parent + 1), max(3, int(n_parent * rng.uniform(0.6, 0.9))))
    cats = rng.sample(d["cats"], rng.randint(2, len(d["cats"])))
    for i in range(1, rng.randint(40, 140) + 1):
        y, m, dd = rng.choice(YEARS), rng.randint(1, 12), rng.randint(1, 28)
        insert(d["child"], ccols, ctypes, {"id": i, d["child_fk"]: rng.choice(active),
                                           d["child_lookup_fk"]: rng.randint(1, len(lookups)),
                                           d["child_amount"]: round(rng.uniform(5, 950), 2),
                                           d["child_date"]: f"{y:04d}-{m:02d}-{dd:02d}", d["child_cat"]: rng.choice(cats)})
    con.commit()
    return con, ddl, d


def _vals(con, sql):
    return [r[0] for r in con.execute(sql).fetchall()]


def _templates(con, d, rng):
    """Yield candidate items as dicts: name, tier ('core' or 'hard'), question, sql, ordered, plus optional
    `key` (result column holding the ORDER BY key, for the tie check) and `check` (an extra well-posedness test)."""
    P, C, L = d["parent"], d["child"], d["lookup"]
    pn, pg, pnum, py = d["parent_name"], d["parent_group"], d["parent_num"], d["parent_year"]
    fk, amt, dt, cat, lfk = d["child_fk"], d["child_amount"], d["child_date"], d["child_cat"], d["child_lookup_fk"]
    ln, lnum = d["lookup_name"], d["lookup_num"]
    ps, pp, cs, cp, ls, lp, amt_w, num_w, grp_w, cat_w = d["nouns"]
    year_w = py.replace("_", " ")
    pick = rng.choice

    def T(name, q, sql, ordered=False, tier="core", key=-1, check=None):
        return dict(name=name, tier=tier, question=pick(q), sql=sql, ordered=ordered, key=key, check=check)

    g = pick(_vals(con, f"SELECT DISTINCT {pg} FROM {P}"))
    c = pick(_vals(con, f"SELECT DISTINCT {cat} FROM {C}"))
    cats = _vals(con, f"SELECT DISTINCT {cat} FROM {C}")
    y = pick(YEARS)
    y2 = pick(YEARS[1:])
    k = rng.randint(2, 5)
    thr = rng.choice([50, 100, 150, 200, 250, 300])
    nmin = rng.randint(2, 6)
    who = pick(_vals(con, f"SELECT {pn} FROM {P} WHERE id IN (SELECT {fk} FROM {C})"))
    who2 = pick(_vals(con, f"SELECT {pn} FROM {P} p WHERE (SELECT COUNT(*) FROM {C} WHERE {fk} = p.id) >= 2"))
    lv = pick(_vals(con, f"SELECT {ln} FROM {L}"))
    per_parent = f"SELECT p.id, p.{pn} AS n, p.{pg} AS g, SUM(c.{amt}) AS s FROM {P} p JOIN {C} c ON c.{fk} = p.id GROUP BY p.id"

    # ---- core: one table or one join, one aggregate
    yield T("count_filter", [f"How many {pp} have {grp_w} '{g}'?", f"Count the {pp} whose {grp_w} is {g}."],
            f"SELECT COUNT(*) FROM {P} WHERE {pg} = '{g}'")
    yield T("filter_sorted", [f"List the names of {pp} with more than {thr} {num_w}, alphabetically.",
                              f"Which {pp} have {num_w} above {thr}? Give their names sorted A to Z."],
            f"SELECT {pn} FROM {P} WHERE {pnum} > {thr} ORDER BY {pn}", True)
    yield T("avg_filter", [f"What is the average {amt_w} of {cp} with {cat_w} '{c}'? Round to 2 decimals.",
                           f"Average {amt_w} across {c} {cp}, rounded to two decimal places?"],
            f"SELECT ROUND(AVG({amt}), 2) FROM {C} WHERE {cat} = '{c}'")
    yield T("topk_total", [f"Which {k} {pp} have the highest total {amt_w}? Return name and total, highest first.",
                           f"Top {k} {pp} by summed {amt_w}: show each name with its total, descending."],
            f"SELECT p.{pn}, ROUND(SUM(c.{amt}), 2) AS total FROM {P} p JOIN {C} c ON c.{fk} = p.id "
            f"GROUP BY p.id ORDER BY total DESC LIMIT {k}", True)
    yield T("count_per_group", [f"For each {grp_w}, how many {cp} were placed by its {pp}? Return {grp_w} and count.",
                                f"Count {cp} per {ps} {grp_w}."],
            f"SELECT p.{pg}, COUNT(*) FROM {P} p JOIN {C} c ON c.{fk} = p.id GROUP BY p.{pg}")
    yield T("anti_join", [f"Which {pp} have no {cp} at all? List their names.", f"Names of {pp} without any {cs}."],
            f"SELECT {pn} FROM {P} WHERE id NOT IN (SELECT {fk} FROM {C})")
    yield T("having_count", [f"Which {pp} have at least {nmin} {cp}? Give name and number of {cp}.",
                             f"List {pp} with {nmin} or more {cp}, with their {cs} count."],
            f"SELECT p.{pn}, COUNT(*) FROM {P} p JOIN {C} c ON c.{fk} = p.id GROUP BY p.id HAVING COUNT(*) >= {nmin}")
    yield T("max_in_year", [f"What was the largest {amt_w} of any {cs} in {y}?", f"Maximum {amt_w} among {cp} dated in {y}?"],
            f"SELECT MAX({amt}) FROM {C} WHERE strftime('%Y', {dt}) = '{y}'")
    yield T("argmax_cat", [f"Which {cat_w} has the highest total {amt_w}?", f"Name the {cat_w} with the biggest summed {amt_w}."],
            f"SELECT {cat} FROM {C} GROUP BY {cat} ORDER BY SUM({amt}) DESC LIMIT 1")
    if len(cats) >= 2:
        a, b = rng.sample(cats, 2)
        yield T("intersect", [f"Which {pp} have {cp} with {cat_w} '{a}' and also with '{b}'? List names.",
                              f"Names of {pp} who have both a {a} {cs} and a {b} {cs}."],
                f"SELECT p.{pn} FROM {P} p JOIN {C} c ON c.{fk} = p.id WHERE c.{cat} = '{a}' INTERSECT "
                f"SELECT p.{pn} FROM {P} p JOIN {C} c ON c.{fk} = p.id WHERE c.{cat} = '{b}'")
    yield T("count_distinct_date", [f"How many different {pp} had a {cs} on or after {y}-07-01?",
                                    f"Count distinct {pp} with any {cs} dated {y}-07-01 or later."],
            f"SELECT COUNT(DISTINCT {fk}) FROM {C} WHERE {dt} >= '{y}-07-01'")
    yield T("sum_for_name", [f"What is the total {amt_w} of all {cp} by {who}? Round to 2 decimals.",
                             f"Sum of {amt_w} for {who}'s {cp}, rounded to 2 decimals?"],
            f"SELECT ROUND(SUM(c.{amt}), 2) FROM {C} c JOIN {P} p ON p.id = c.{fk} WHERE p.{pn} = '{who}'")
    yield T("above_avg", [f"Which {pp} have more {num_w} than the average {ps}? List names.",
                          f"Names of {pp} whose {num_w} exceed the mean across all {pp}."],
            f"SELECT {pn} FROM {P} WHERE {pnum} > (SELECT AVG({pnum}) FROM {P})")
    yield T("busiest_month", [f"In {y}, which month (as a two-digit number) had the most {cp}?",
                              f"Busiest month of {y} by number of {cp}? Answer with the month number like '03'."],
            f"SELECT strftime('%m', {dt}) AS m FROM {C} WHERE strftime('%Y', {dt}) = '{y}' "
            f"GROUP BY m ORDER BY COUNT(*) DESC LIMIT 1")
    yield T("count_lookup", [f"How many {cp} involved the {ls} '{lv}'?", f"Count {cp} for {ls} {lv}."],
            f"SELECT COUNT(*) FROM {C} c JOIN {L} l ON l.id = c.{lfk} WHERE l.{ln} = '{lv}'")
    yield T("total_per_lookup", [f"For each {ls}, what is the total {amt_w} of its {cp}? Return {ls} and total rounded to 2 decimals, highest first.",
                                 f"Total {amt_w} per {ls}, rounded to 2 decimals, sorted from highest to lowest."],
            f"SELECT l.{ln}, ROUND(SUM(c.{amt}), 2) AS t FROM {L} l JOIN {C} c ON c.{lfk} = l.id GROUP BY l.id ORDER BY t DESC", True)
    yield T("year_and_amount", [f"Which {pp} with a {year_w} before {y - 1} have a {cs} with {amt_w} over {thr * 2}? List distinct names.",
                                f"Distinct names of {pp} with {year_w} earlier than {y - 1} and some {cs} above {thr * 2} {amt_w}."],
            f"SELECT DISTINCT p.{pn} FROM {P} p JOIN {C} c ON c.{fk} = p.id WHERE p.{py} < {y - 1} AND c.{amt} > {thr * 2}")
    yield T("lookup_unused_by_group", [f"Which {lp} were never used in any {cs} by a {ps} from {grp_w} '{g}'? List names.",
                                       f"{lp.capitalize()} with no {cp} from {g} {pp}: give their names."],
            f"SELECT {ln} FROM {L} WHERE id NOT IN (SELECT c.{lfk} FROM {C} c JOIN {P} p ON p.id = c.{fk} WHERE p.{pg} = '{g}')")

    # ---- hard: multi-hop joins, nested aggregates, window functions, outer joins, conditional aggregation
    H = dict(tier="hard")
    yield T("two_hop_filter", [f"How many {cp} by {pp} with {grp_w} '{g}' involved the {ls} '{lv}'?",
                               f"Count the {lv} {cp} made by {pp} whose {grp_w} is {g}."],
            f"SELECT COUNT(*) FROM {C} c JOIN {P} p ON p.id = c.{fk} JOIN {L} l ON l.id = c.{lfk} "
            f"WHERE p.{pg} = '{g}' AND l.{ln} = '{lv}'", **H)
    yield T("left_join_zero", [f"For every {ps} with {grp_w} '{g}', how many {cp} do they have? Include those with none. Return name and count, sorted by name.",
                               f"List each {g} {ps} by name (A to Z) with their number of {cp}, showing 0 for those without any."],
            f"SELECT p.{pn}, COUNT(c.id) FROM {P} p LEFT JOIN {C} c ON c.{fk} = p.id WHERE p.{pg} = '{g}' "
            f"GROUP BY p.id ORDER BY p.{pn}", True, key=0, **H)
    yield T("avg_of_totals", [f"What is the average total {amt_w} per {ps}, over {pp} with at least one {cs}? Round to 2 decimals.",
                              f"Take each {ps}'s summed {amt_w}; what is the mean of those totals, rounded to 2 decimals?"],
            f"SELECT ROUND(AVG(s), 2) FROM (SELECT SUM({amt}) AS s FROM {C} GROUP BY {fk})", **H)
    yield T("total_above_avg_total", [f"Which {pp} have a total {amt_w} above the average {ps} total? List names.",
                                      f"Names of {pp} whose summed {amt_w} beats the mean of all {ps} totals."],
            f"SELECT p.{pn} FROM {P} p JOIN {C} c ON c.{fk} = p.id GROUP BY p.id HAVING SUM(c.{amt}) > "
            f"(SELECT AVG(s) FROM (SELECT SUM({amt}) AS s FROM {C} GROUP BY {fk}))", **H)
    yield T("argmax_per_group", [f"For each {grp_w}, which {ps} has the highest total {amt_w}? Return {grp_w} and name.",
                                 f"Top {ps} by summed {amt_w} within every {grp_w}: give the {grp_w} and the name."],
            f"SELECT g, n FROM (SELECT g, n, RANK() OVER (PARTITION BY g ORDER BY s DESC) AS r FROM ({per_parent})) WHERE r = 1",
            check=lambda rows: len({r[0] for r in rows}) == len(rows), **H)
    yield T("second_highest", [f"Which {ps} has the second-highest total {amt_w}?",
                               f"Name the runner-up {ps} by summed {amt_w}."],
            f"SELECT p.{pn} FROM {P} p JOIN {C} c ON c.{fk} = p.id GROUP BY p.id ORDER BY SUM(c.{amt}) DESC LIMIT 1 OFFSET 1",
            check=lambda rows, _s=f"SELECT ROUND(SUM({amt}), 6) FROM {C} GROUP BY {fk} ORDER BY 1 DESC LIMIT 3": len(set(_vals(con, _s))) == 3, **H)
    yield T("year_over_year", [f"How many more {cp} were there in {y2} than in {y2 - 1}? Give a negative number if there were fewer.",
                               f"Change in the number of {cp} from {y2 - 1} to {y2} ({y2} count minus {y2 - 1} count)?"],
            f"SELECT SUM(strftime('%Y', {dt}) = '{y2}') - SUM(strftime('%Y', {dt}) = '{y2 - 1}') FROM {C}", **H)
    yield T("percent_share", [f"What percentage of {cp} have {cat_w} '{c}'? Round to 1 decimal.",
                              f"Share of {c} {cp} among all {cp}, as a percentage rounded to one decimal?"],
            f"SELECT ROUND(100.0 * SUM({cat} = '{c}') / COUNT(*), 1) FROM {C}", **H)
    if len(cats) >= 2:
        a, b = rng.sample(cats, 2)
        yield T("pivot_counts", [f"For each {grp_w}, count the {cp} with {cat_w} '{a}' and those with '{b}', as two columns ({a} first).",
                                 f"Per {ps} {grp_w}: number of {a} {cp} and number of {b} {cp}."],
                f"SELECT p.{pg}, SUM(c.{cat} = '{a}'), SUM(c.{cat} = '{b}') FROM {P} p JOIN {C} c ON c.{fk} = p.id GROUP BY p.{pg}", **H)
    yield T("distinct_lookup_having", [f"Which {pp} have used at least {k} different {lp}? List names.",
                                       f"Names of {pp} whose {cp} span {k} or more distinct {lp}."],
            f"SELECT p.{pn} FROM {P} p JOIN {C} c ON c.{fk} = p.id GROUP BY p.id HAVING COUNT(DISTINCT c.{lfk}) >= {k}", **H)
    yield T("lookup_unused_in_year", [f"Which {lp} had no {cp} in {y}? List names.", f"{lp.capitalize()} never involved in a {y} {cs}."],
            f"SELECT {ln} FROM {L} WHERE id NOT IN (SELECT {lfk} FROM {C} WHERE strftime('%Y', {dt}) = '{y}')", **H)
    yield T("running_total", [f"For each month of {y} (as 'YYYY-MM') that has {cp}, show the month, its total {amt_w} and the running total so far, in month order, both rounded to 2 decimals.",
                              f"Monthly {amt_w} in {y} with a cumulative sum: month ('YYYY-MM'), month total, running total, both rounded to 2 decimals, chronological."],
            f"SELECT m, ROUND(s, 2), ROUND(SUM(s) OVER (ORDER BY m), 2) FROM "
            f"(SELECT strftime('%Y-%m', {dt}) AS m, SUM({amt}) AS s FROM {C} WHERE strftime('%Y', {dt}) = '{y}' GROUP BY m) ORDER BY m",
            True, key=0, **H)
    yield T("span_days", [f"How many days passed between the first and the last {cs} of {who2}?",
                          f"Number of days from {who2}'s earliest {cs} to their latest one?"],
            f"SELECT CAST(julianday(MAX(c.{dt})) - julianday(MIN(c.{dt})) AS INTEGER) FROM {C} c JOIN {P} p ON p.id = c.{fk} "
            f"WHERE p.{pn} = '{who2}'", **H)
    yield T("group_avg_above_overall", [f"Which {grp_w} values have an average {cs} {amt_w} above the overall average? Group {cp} by their {ps}'s {grp_w}.",
                                        f"List the {ps} {grp_w}s whose {cp} average more {amt_w} than all {cp} do."],
            f"SELECT p.{pg} FROM {P} p JOIN {C} c ON c.{fk} = p.id GROUP BY p.{pg} HAVING AVG(c.{amt}) > (SELECT AVG({amt}) FROM {C})", **H)
    yield T("latest_for_name", [f"What was the {amt_w} of {who}'s most recent {cs}?", f"For {who}, give the {amt_w} of their latest {cs}."],
            f"SELECT c.{amt} FROM {C} c JOIN {P} p ON p.id = c.{fk} WHERE p.{pn} = '{who}' ORDER BY c.{dt} DESC LIMIT 1",
            check=lambda rows, _s=f"SELECT c.{dt} FROM {C} c JOIN {P} p ON p.id = c.{fk} WHERE p.{pn} = '{who}' ORDER BY c.{dt} DESC LIMIT 2": len(set(_vals(con, _s))) == len(_vals(con, _s)), **H)
    yield T("lookup_attr_by_group", [f"Average {lnum.replace('_', ' ')} of the {lp} used in {cp} by {g} {pp}, counting each {cs} once? Round to 2 decimals.",
                                     f"Over all {cp} by {pp} with {grp_w} '{g}', what is the mean {ls} {lnum.replace('_', ' ')}? Round to 2 decimals."],
            f"SELECT ROUND(AVG(l.{lnum}), 2) FROM {C} c JOIN {P} p ON p.id = c.{fk} JOIN {L} l ON l.id = c.{lfk} WHERE p.{pg} = '{g}'", **H)


def _well_posed(con, t):
    """Reject empty or huge results, and LIMIT / argmax / ORDER BY questions whose answer depends on tie-breaking."""
    sql = t["sql"]
    ok, rows = run_sql(con, sql)
    if not ok or not rows or len(rows) > 30 or all(v is None for v in rows[0]):
        return False
    if t["check"] is not None and not t["check"](rows):
        return False
    if "LIMIT" in sql and "OFFSET" not in sql:
        ok_all, all_rows = run_sql(con, sql.rsplit("LIMIT", 1)[0])
        n = len(rows)
        if not ok_all or len(all_rows) <= n:
            return len(all_rows) == n
        # the boundary row must differ from the next one in its sort key (last column or the ordered value)
        q = sql.upper()
        if "ORDER BY COUNT(*)" in q or "ORDER BY SUM(" in q:
            key_sql = sql.rsplit("LIMIT", 1)[0].replace(" FROM ", f", {_order_expr(sql)} AS __k FROM ", 1)
            ok_k, krows = run_sql(con, key_sql)
            return ok_k and krows[n - 1][-1] != krows[n][-1]
        return all_rows[n - 1][-1] != all_rows[n][-1]
    if t["ordered"]:  # a fully ordered answer must have no ties in its sort column
        keys = [r[t["key"]] for r in rows]
        return len(set(keys)) == len(keys)
    return True


def _order_expr(sql):
    return sql.split("ORDER BY", 1)[1].split("DESC")[0].strip()


def make_items(domain: str, seed: int, per_db: int = 8, heldout_templates: bool = True):
    """Return a list of items for one fresh database: dicts with schema, question, gold sql, ordered flag,
    template name and tier. heldout_templates=False drops the HELDOUT_TEMPLATES query types (training)."""
    con, ddl, d = build_db(domain, seed)
    rng = random.Random(f"q:{domain}:{seed}")
    cands = [t for t in _templates(con, d, rng)
             if (heldout_templates or t["name"] not in HELDOUT_TEMPLATES) and _well_posed(con, t)]
    rng.shuffle(cands)
    return [dict(domain=domain, db_seed=seed, schema=ddl, question=t["question"], sql=t["sql"], ordered=t["ordered"],
                 template=t["name"], tier=t["tier"]) for t in cands[:per_db]]
