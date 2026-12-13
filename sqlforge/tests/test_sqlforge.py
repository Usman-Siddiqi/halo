"""CPU-only checks: run with `python sqlforge/tests/test_sqlforge.py`."""
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from sqlforge.eval import main as eval_main  # noqa: E402
from sqlforge.execute import extract_sql, lenient_same_result, run_sql, same_result  # noqa: E402
from sqlforge.generate import build_db, make_items  # noqa: E402
from sqlforge.prompt import user_message  # noqa: E402
from sqlforge.splits import eval_items, train_items  # noqa: E402


def test_deterministic():
    assert make_items("retail", 7) == make_items("retail", 7)
    assert make_items("retail", 7) != make_items("retail", 8)


def test_gold_scores_one():
    s = eval_main(["--backend", "gold", "--seed", "1", "--dbs-per-domain", "3"])
    assert s["execution_accuracy"] == 1.0 and s["n"] > 150


def test_no_eval_prompt_in_train():
    norm = lambda x: re.sub(r"\s+", " ", x).strip().lower()  # noqa: E731
    train = {norm(user_message(t["schema"], t["question"])) for t in train_items(40)}
    for seed in range(3):
        ev = eval_items(seed, "all", 5)
        assert not [e for e in ev if norm(user_message(e["schema"], e["question"])) in train]


def test_comparison_and_extraction():
    assert same_result([(1, "a"), (2, "b")], [(2, "b"), (1, "a")], ordered=False)
    assert not same_result([(1, "a"), (2, "b")], [(2, "b"), (1, "a")], ordered=True)
    assert same_result([(3.0,)], [(3,)], ordered=False)
    assert extract_sql("Sure:\n```sql\nSELECT 1;\n```") == "SELECT 1;"


def test_read_only():
    con = build_db("retail", 0)[0]
    assert run_sql(con, "DROP TABLE customers")[0] is False
    assert run_sql(con, "SELECT 1; DROP TABLE customers")[0] is False
    assert run_sql(con, "SELECT COUNT(*) FROM customers")[0] is True


def test_lenient_allows_extra_columns_only():
    gold = [("a",), ("b",)]
    assert not same_result([("a", 3), ("b", 1)], gold, ordered=False)
    assert lenient_same_result([("a", 3), ("b", 1)], gold, ordered=False)
    assert lenient_same_result([(3, "a"), (1, "b")], gold, ordered=False)
    assert not lenient_same_result([("a", 3), ("c", 1)], gold, ordered=False)
    assert not lenient_same_result([("a",)], [("a", 1)], ordered=False)


def test_every_template_is_reachable_and_both_tiers_are_scored():
    from sqlforge.domains import DOMAINS
    from sqlforge.generate import _templates
    names = {t["name"] for t in _templates(build_db("retail", 0)[0], DOMAINS["retail"], __import__("random").Random(0))}
    items = eval_items(0, "all", 10)
    assert {it["template"] for it in items} == names
    tiers = {it["tier"] for it in items}
    assert tiers == {"core", "hard"}
    s = eval_main(["--backend", "gold", "--seed", "0", "--dbs-per-domain", "2"])
    assert s["core_accuracy"] == 1.0 and s["hard_accuracy"] == 1.0 and s["lenient_accuracy"] == 1.0


def test_heldout_templates_never_in_train():
    from sqlforge.generate import HELDOUT_TEMPLATES
    assert not {t["template"] for t in train_items(20)} & HELDOUT_TEMPLATES
    assert {e["template"] for e in eval_items(0, "all", 10)} >= HELDOUT_TEMPLATES


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
