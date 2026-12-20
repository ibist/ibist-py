import numpy as np
import pytest

from ibist import (ConfInterval, roc_auc, roc_auc_ci, roc_auc_test, roc_curve,
                   roc_curve_test)


def test_roc_curve_and_region_area_with_tied_coordinate_steps():
    roc = roc_curve([1, 1, 0, 0], [3, 1, 2, 0], event=1)
    assert roc.auc == pytest.approx(0.75)
    assert "AUC: 0.750" in str(roc)
    assert roc_auc(roc) == pytest.approx(0.75)
    assert roc_auc(roc, tpr_lim=(0.5, 1)) == pytest.approx(0.25)


def test_roc_direction_and_validation():
    high = roc_curve([1, 1, 0, 0], [3, 1, 2, 0], event=1,
                     direction="higher")
    low = roc_curve([1, 1, 0, 0], [0, 2, 1, 3], event=1,
                    direction="lower")
    assert high.auc == pytest.approx(low.auc)
    with pytest.raises(ValueError, match="exactly two"):
        roc_curve([0, 1, 2], [1, 2, 3], event=1)
    with pytest.raises(ValueError, match="increasing"):
        roc_auc(high, fpr_lim=(0.5, 0.5))


def test_roc_auc_delong_interval_matches_proc_reference():
    response = [1] * 6 + [0] * 7
    predictor = [9, 8, 8, 6, 4, 2, 8, 7, 6, 4, 3, 2, 1]
    roc = roc_curve(response, predictor, event=1, direction="higher")
    interval = roc_auc_ci(roc)
    assert isinstance(interval, ConfInterval)
    assert interval.estimate == pytest.approx(0.702380952380952, abs=1e-14)
    assert interval.conf_int[0] == pytest.approx(
        [0.398694437262027, 1], rel=1e-12)
    both = roc_auc_ci(roc, method=("delong", "bootstrap"),
                      n_resamples=99, seed=17)
    assert both.methods == ("delong", "bootstrap")


def test_roc_auc_bootstrap_and_restricted_interval():
    roc = roc_curve([1, 1, 0, 0], [3, 1, 2, 0], event=1)
    full = roc_auc_ci(roc, method="bootstrap", n_resamples=499, seed=29)
    assert full.estimate == pytest.approx(0.75)
    assert 0 <= full.conf_int[0, 0] <= full.conf_int[0, 1] <= 1
    response = [1] * 6 + [0] * 7
    predictor = [9, 8, 8, 6, 4, 2, 8, 7, 6, 4, 3, 2, 1]
    reference_roc = roc_curve(response, predictor, event=1,
                              direction="higher")
    restricted = roc_auc_ci(reference_roc, fpr_lim=(0, 0.5),
                            method="bootstrap", n_resamples=499, seed=29)
    assert 0 <= restricted.conf_int[0, 0] <= restricted.conf_int[0, 1] <= 1
    np.testing.assert_allclose(restricted.conf_int[0],
                               [0.0787202380952381, 0.430059523809524],
                               atol=0.02, rtol=0)
    assert roc_auc_ci(roc, side="lower").conf_int[0, 1] == 1
    assert roc_auc_ci(roc, alternative="less").conf_int[0, 0] == 0
    with pytest.raises(ValueError, match="full AUC"):
        roc_auc_ci(roc, method="delong", tpr_lim=(0.2, 1))


def test_roc_auc_bootstrap_is_close_to_proc_reference():
    response = [1] * 6 + [0] * 7
    predictor = [9, 8, 8, 6, 4, 2, 8, 7, 6, 4, 3, 2, 1]
    roc = roc_curve(response, predictor, event=1, direction="higher")
    interval = roc_auc_ci(roc, method="bootstrap", n_resamples=2000,
                          seed=29)
    # pROC 1.19.1, ci.auc(method="bootstrap", boot.n=2000,
    # boot.stratified=TRUE, seed=29). RNG streams differ by language.
    np.testing.assert_allclose(interval.conf_int[0],
                               [0.380952380952381, 0.952380952380952],
                               atol=0.02, rtol=0)


def test_roc_comparisons_handle_identical_curves():
    roc = roc_curve([1, 1, 0, 0], [3, 1, 2, 0], event=1)
    area_test = roc_auc_test(roc, roc)
    assert area_test.estimate == pytest.approx(0)
    assert area_test.p_value == pytest.approx(1)
    shape_test = roc_curve_test(roc, roc, n_resamples=99, seed=12)
    assert shape_test.statistic == pytest.approx(0)
    assert shape_test.p_value == pytest.approx(1)
    assert roc_curve_test(roc, roc, n_resamples=99,
                          seed=12) == shape_test
    area_boot = roc_auc_test(roc, roc, fpr_lim=(0, 0.5), method="bootstrap",
                             n_resamples=99, seed=13)
    assert area_boot.p_value == pytest.approx(1)
    assert area_boot.conf_int == pytest.approx((0, 0))


@pytest.mark.parametrize("statistic", ["ks", "l1", "l2"])
def test_restricted_curve_comparison_distance_statistics(statistic):
    response = [1, 1, 0, 0]
    first = roc_curve(response, [3, 1, 2, 0], event=1)
    second = roc_curve(response, [2, 0, 3, 1], event=1)
    result = roc_curve_test(first, second, fpr_lim=(0, 0.75),
                            tpr_lim=(0.25, 1), statistic=statistic,
                            n_resamples=99, seed=29)
    assert result.statistic >= 0
    assert 0.01 <= result.p_value <= 1


def test_roc_tests_keep_one_sided_alternative():
    response = [1, 1, 0, 0]
    good = roc_curve(response, [3, 1, 2, 0], event=1)
    poor = roc_curve(response, [1, 0, 3, 2], event=1, direction="higher")
    result = roc_auc_test(good, poor, alternative="greater")
    areas = dict(result.estimates)
    assert areas["Area 1"] > areas["Area 2"]
    assert result.p_value > 0
    assert np.isinf(result.conf_int[1])
    boot = roc_auc_test(good, poor, method="bootstrap", n_resamples=99,
                        seed=17)
    assert boot.p_value < 1
