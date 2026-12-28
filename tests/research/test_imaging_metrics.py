import pytest

from src.research.imaging import abstain_band_metrics, sens_spec, youden_threshold


def test_sens_spec_hand_computed():
    scores = [0.9, 0.8, 0.4, 0.3, 0.2, 0.1]
    labels = [1, 1, 1, 0, 0, 0]
    r = sens_spec(scores, labels, thr=0.5)
    assert (r["tp"], r["fn"], r["tn"], r["fp"]) == (2, 1, 3, 0)
    assert r["sensitivity"] == pytest.approx(2 / 3)
    assert r["specificity"] == pytest.approx(1.0)
    assert r["sens_ci"][0] < 2 / 3 < r["sens_ci"][1]


def test_youden_threshold_separates_clean_data():
    scores = [0.9, 0.8, 0.7, 0.3, 0.2, 0.1]
    labels = [1, 1, 1, 0, 0, 0]
    thr = youden_threshold(scores, labels)
    assert 0.3 < thr <= 0.7


def test_abstain_band_never_decides_inside_band_and_reports_coverage():
    scores = [0.95, 0.55, 0.45, 0.05]
    labels = [1, 1, 0, 0]
    r = abstain_band_metrics(scores, labels, thr=0.5, band=0.1)
    assert r["coverage"] == pytest.approx(0.5)  # 0.55 and 0.45 fall inside [0.4, 0.6] and are deferred
    assert r["accuracy_decided"] == pytest.approx(1.0)
    assert r["deferred"] == 2
