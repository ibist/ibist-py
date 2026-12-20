import numpy as np
import pytest

from ibist import roc_auc, roc_auc_test, roc_curve, roc_curve_test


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
