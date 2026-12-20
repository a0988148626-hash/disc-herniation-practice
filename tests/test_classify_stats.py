import numpy as np
import pytest

from scripts.classify import (
    _delong_manual_p,
    bootstrap_auc_ci,
    clinical_metrics_line,
    delong_p_value,
    holm_bonferroni,
    sens_spec,
)


def test_sens_spec_basic():
    y_true = np.array([1, 1, 1, 0, 0, 0])
    y_pred = np.array([1, 1, 0, 0, 0, 1])
    sens, spec, ppv, (tn, fp, fn, tp) = sens_spec(y_true, y_pred)
    assert sens == pytest.approx(2 / 3)
    assert spec == pytest.approx(2 / 3)
    assert (tn, fp, fn, tp) == (2, 1, 1, 2)


def test_clinical_metrics_line_contains_expected_fields():
    line = clinical_metrics_line(sens=0.8, spec=0.9, cm=(90, 10, 20, 80))
    assert "NPV=" in line
    assert "LR+=" in line
    assert "LR-=" in line


def test_holm_bonferroni_is_monotone_and_at_least_as_large_as_raw():
    pvals = [0.001, 0.01, 0.02, 0.04, 0.5]
    adjusted = holm_bonferroni(pvals)
    assert all(a >= p for a, p in zip(adjusted, pvals))
    order = np.argsort(pvals)
    sorted_adjusted = np.array(adjusted)[order]
    assert all(sorted_adjusted[i] <= sorted_adjusted[i + 1] for i in range(len(sorted_adjusted) - 1))


def test_holm_bonferroni_known_values():
    adjusted = holm_bonferroni([0.01, 0.2, 0.3])
    assert adjusted[0] == pytest.approx(0.03)


def test_delong_manual_p_identical_predictions_is_degenerate_nan():
    # 兩個模型的預測分數完全一樣時，AUC 差異恆為 0、共變異數也跟著退化為 0
    # （var<=0），_delong_manual_p() 誠實回傳 NaN（不是假裝算出一個 p=1.0），
    # 跟函式開頭文件說的「var<=0 時回傳 NaN」行為一致——這是刻意的設計，不是 bug。
    rng = np.random.default_rng(0)
    y_true = np.array([0, 0, 0, 1, 1, 1] * 5)
    prob = rng.uniform(size=y_true.size)
    p = _delong_manual_p(y_true, prob, prob.copy())
    assert np.isnan(p)


def test_delong_manual_p_detects_large_auc_gap():
    # A 完全分不開兩類（AUC=0.5），B 完美分開（AUC=1.0）：差異應該非常顯著。
    rng = np.random.default_rng(1)
    n = 60
    y_true = np.array([0] * (n // 2) + [1] * (n // 2))
    prob_a = rng.uniform(size=n)  # 跟 label 無關，AUC ~ 0.5
    prob_b = y_true.astype(float) + rng.uniform(0, 0.01, size=n)  # 幾乎完美分開
    p = _delong_manual_p(y_true, prob_a, prob_b)
    assert p < 0.01


def test_delong_p_value_matches_manual_fallback_on_toy_data():
    # 不管 MLstatkit 有沒有裝，delong_p_value() 跟手刻版本在同一組資料上應該給出
    # 數量級一致的 p 值（都是對同一個統計量的不同實作，不應該南轅北轍）。
    rng = np.random.default_rng(2)
    n = 80
    y_true = np.array([0] * (n // 2) + [1] * (n // 2))
    prob_a = rng.uniform(size=n)
    prob_b = np.clip(y_true.astype(float) * 0.6 + rng.uniform(0, 0.4, size=n), 0, 1)

    p_public = delong_p_value(y_true, prob_a, prob_b)
    p_manual = _delong_manual_p(y_true, prob_a, prob_b)
    assert p_public == pytest.approx(p_manual, abs=0.05)


def test_bootstrap_auc_ci_brackets_point_estimate():
    rng = np.random.default_rng(3)
    n_patients = 30
    groups = np.repeat(np.arange(n_patients), 4)  # 每個病患 4 筆列
    y_true = (rng.uniform(size=groups.size) < 0.5).astype(int)
    # 分數跟 label 正相關，製造一個有意義（非 0.5）的 AUC。
    y_prob = y_true * 0.5 + rng.uniform(size=groups.size) * 0.5

    from sklearn.metrics import roc_auc_score

    point = roc_auc_score(y_true, y_prob)
    lo, hi, n_valid = bootstrap_auc_ci(y_true, y_prob, groups, n_boot=500, seed=0)
    assert n_valid > 400  # 大多數重抽樣都該是有效的（兩類都有抽到）
    assert lo <= point <= hi
