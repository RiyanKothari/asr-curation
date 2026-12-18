import numpy as np

from curate.review import decisions, keep
from curate.selftest import promote_threshold


class FakeRun:
    def __init__(self, d):
        self.d = d

    def path(self, name):
        return self.d / name


def test_promotion_line_is_where_held_out_precision_reaches_the_target():
    rng = np.random.default_rng(0)
    p = rng.uniform(0, 1, 2000)
    y = (rng.uniform(0, 1, 2000) < p).astype(int)          # calibrated by construction: P(good | p) = p
    pr = promote_threshold(p, y, target=0.9, min_n=30)
    assert pr and pr["precision_cv"] >= 0.9 and 0.75 <= pr["threshold"] <= 0.85
    assert promote_threshold(p, np.zeros_like(y), target=0.5) is None   # no line reaches it: nothing is promoted


def test_decisions_are_kept_and_newest_wins(tmp_path):
    r = FakeRun(tmp_path)
    keep(r, {"a": {"decision": "accept", "text": "x"}, "b": {"decision": "reject"}, "c": {"decision": "skip"}})
    keep(r, {"a": {"decision": "reject"}})
    d = decisions(r)
    assert set(d) == {"a", "b"} and d["a"]["decision"] == "reject" and "at" in d["b"]
