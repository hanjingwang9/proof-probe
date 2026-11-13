import numpy as np

from proofprobe.report import _score_summary, added_lines, text_features, wilson


def test_wilson_known_value():
    # Textbook value for 5/10: 0.2366 to 0.7634
    assert wilson(5, 10) == [0.2366, 0.7634]


def test_wilson_edges():
    assert wilson(0, 0) is None
    lo, hi = wilson(0, 20)
    assert lo == 0 and 0 < hi < 0.2


def test_bootstrap_on_perfect_and_random_scores():
    rng = np.random.default_rng(0)
    groups = np.repeat([f"p{i}" for i in range(20)], 10)
    y = rng.integers(0, 2, 200)

    perfect = _score_summary(y, y + 0.0, groups)
    assert perfect["auroc"] == 1.0 and perfect["ci_95"] == [1.0, 1.0]

    noise = _score_summary(y, rng.normal(size=200), groups)
    lo, hi = noise["ci_95"]
    assert lo < 0.5 < hi


def test_added_lines_and_counts():
    original = "method M()\n{\n  while x\n  {\n  }\n}"
    program = "method M()\n{\n  while x\n    invariant 0 <= i\n    invariant i <= n\n  {\n  }\n}"
    assert added_lines(original, program) == ["invariant 0 <= i", "invariant i <= n"]
    feats, text = text_features(original, program, n_tokens=30)
    assert "invariant i <= n" in text
    assert feats[4] == np.log1p(2)  # first keyword count is "invariant"
