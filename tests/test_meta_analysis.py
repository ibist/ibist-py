import numpy as np
import pandas as pd
import pytest

from ibist import MetaAnalysisResult, meta


def test_book_mesh_example_matches_common_effect_references():
    biologic_n = np.array([66, 33, 82, 127])
    biologic_events = np.array([9, 10, 32, 26])
    synthetic_n = np.array([61, 37, 83, 126])
    synthetic_events = np.array([5, 5, 18, 7])
    yi = np.log(biologic_events * (synthetic_n - synthetic_events) /
                ((biologic_n - biologic_events) * synthetic_events))
    vi = (1 / biologic_events + 1 / (biologic_n - biologic_events)
          + 1 / synthetic_events + 1 / (synthetic_n - synthetic_events))
    result = meta(yi, vi, tau_method="dersimonian-laird")
    assert result.q_statistic == pytest.approx(1.8855, abs=5e-5)
    assert result.q_p_value == pytest.approx(0.5965, abs=5e-5)
    assert result.tau2 == 0
    assert result.i2 == 0
    assert result.h2 == 1
    assert result.prediction_interval is not None


def test_tau_estimators_match_metafor_reference_calculations():
    yi = [-1, -0.4, 0.5, 1.8, 2.1]
    vi = [0.12, 0.08, 0.2, 0.15, 0.09]
    methods = ("dersimonian-laird", "hedges", "hunter-schmidt",
               "sidik-jonkman", "ml", "reml", "paule-mandel")
    reference_tau2 = [1.89398564295, 1.687, 1.45420828431, 1.68623911227,
                      1.35726858436, 1.72055278666, 1.7040756597]
    reference_estimate = [0.597717183659, 0.59745596855, 0.59708025672,
                          0.597454898031, 0.596888950301, 0.597502296318,
                          0.597479758305]
    reference_i2 = [94.153725370939, 93.483165189310, 92.517995149373,
                    93.480416290394, 92.026221279187, 93.602120269242,
                    93.544251294251]
    reference_h2 = [17.104909766454, 15.344872611465, 13.365401653224,
                    15.338402642589, 12.541105478508, 15.630178154061,
                    15.490070099995]
    for method, tau2, estimate, i2, h2 in zip(
            methods, reference_tau2, reference_estimate,
            reference_i2, reference_h2):
        result = meta(yi, vi, tau_method=method)
        assert result.tau2 == pytest.approx(tau2, abs=5e-6)
        assert result.estimate == pytest.approx(estimate, abs=5e-6)
        assert result.i2 == pytest.approx(i2, abs=1e-5)
        assert result.h2 == pytest.approx(h2, abs=3e-5)


def test_paule_mandel_solves_the_q_equation_for_positive_heterogeneity():
    yi = [-1, -0.4, 0.5, 1.8, 2.1]
    vi = [0.12, 0.08, 0.2, 0.15, 0.09]
    result = meta(yi, vi, tau_method="paule-mandel")
    weights = 1 / (np.asarray(vi) + result.tau2)
    mean = np.average(yi, weights=weights)
    q = np.sum(weights * (np.asarray(yi) - mean) ** 2)
    assert q == pytest.approx(len(yi) - 1, abs=1e-9)


def test_common_effect_weights_intervals_and_result_views():
    yi = [0.2, 0.5, -0.1]
    vi = [0.04, 0.09, 0.16]
    result = meta(yi, vi, model="common")
    weights = 1 / np.asarray(vi)
    estimate = np.average(yi, weights=weights)
    assert isinstance(result, MetaAnalysisResult)
    assert result.estimate == pytest.approx(estimate)
    assert result.k == 3
    assert result.std_error == pytest.approx(np.sqrt(1 / weights.sum()))
    assert result.tau_method is None
    assert result.prediction_interval is None
    assert isinstance(result.to_frame(), pd.DataFrame)
    assert result.to_frame().columns.tolist() == ["yi", "vi", "weight"]
    assert "Inverse-variance meta-analysis" in result.summary()


@pytest.mark.parametrize("yi, vi", [
    ([1], [0.1]),
    ([1, 2], [0.1]),
    ([1, np.nan], [0.1, 0.2]),
    ([1, 2], [0, 0.2]),
    ([[1, 2]], [[0.1, 0.2]]),
    ([True, False], [0.1, 0.2]),
])
def test_invalid_study_inputs_are_rejected(yi, vi):
    with pytest.raises(ValueError):
        meta(yi, vi)


def test_invalid_model_settings_are_rejected():
    with pytest.raises(ValueError, match="model"):
        meta([1, 2], [0.1, 0.2], model="fixed")
    with pytest.raises(ValueError, match="tau_method"):
        meta([1, 2], [0.1, 0.2], tau_method="DL")
    with pytest.raises(ValueError, match="conf_level"):
        meta([1, 2], [0.1, 0.2], conf_level=1)


def test_two_study_random_effect_fit_has_no_prediction_interval():
    result = meta([0.1, 0.5], [0.1, 0.2])
    assert result.prediction_interval is None
