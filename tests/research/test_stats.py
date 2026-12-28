"""Statistics tests against hand-computed values."""
import pytest

from src.research.stats import (
    aurc,
    auroc,
    bootstrap_ci,
    brier,
    ece,
    holm,
    mcnemar_exact,
    selective_accuracy,
    wilson_ci,
)


def test_ece_overconfident_bin():
    assert ece([0.9, 0.9, 0.9, 0.9], [1, 1, 1, 0], bins=15) == pytest.approx(0.15)


def test_ece_perfectly_calibrated_is_zero():
    assert ece([1.0, 1.0, 0.0, 0.0], [1, 1, 0, 0], bins=15) == pytest.approx(0.0)


def test_brier():
    assert brier([1.0, 0.0], [1, 0]) == pytest.approx(0.0)
    assert brier([0.5, 0.5], [1, 0]) == pytest.approx(0.25)


def test_auroc_perfect_reversed_and_ties():
    assert auroc([0.9, 0.8, 0.3, 0.2], [1, 1, 0, 0]) == pytest.approx(1.0)
    assert auroc([0.2, 0.3, 0.8, 0.9], [1, 1, 0, 0]) == pytest.approx(0.0)
    assert auroc([0.5, 0.5, 0.5, 0.5], [1, 1, 0, 0]) == pytest.approx(0.5)


def test_auroc_single_class_is_nan():
    import math
    assert math.isnan(auroc([0.5, 0.6], [1, 1]))


def test_mcnemar_exact():
    assert mcnemar_exact(10, 0) == pytest.approx(2 * 0.5 ** 10)
    assert mcnemar_exact(5, 5) == pytest.approx(1.0)
    assert mcnemar_exact(0, 0) == pytest.approx(1.0)


def test_wilson_known_value():
    lo, hi = wilson_ci(5, 10)
    assert lo == pytest.approx(0.2366, abs=1e-3)
    assert hi == pytest.approx(0.7634, abs=1e-3)


def test_bootstrap_ci_deterministic_and_brackets_mean():
    vals = [1, 0, 1, 1, 0, 1, 1, 1, 0, 1]
    a = bootstrap_ci(vals, n_boot=2000, seed=7)
    b = bootstrap_ci(vals, n_boot=2000, seed=7)
    assert a == b
    assert a[0] <= 0.7 <= a[1]
    assert bootstrap_ci([1, 1, 1], n_boot=100, seed=0) == (1.0, 1.0)


def test_holm_adjustment():
    assert holm([0.01, 0.04, 0.03]) == pytest.approx([0.03, 0.06, 0.06])


def test_selective_accuracy_and_aurc():
    conf, cor = [0.9, 0.8, 0.7, 0.1], [1, 1, 0, 0]
    assert selective_accuracy(conf, cor, coverage=0.5) == pytest.approx(1.0)
    assert selective_accuracy(conf, cor, coverage=1.0) == pytest.approx(0.5)
    assert aurc(conf, cor) == pytest.approx((0 + 0 + 1 / 3 + 0.5) / 4)
