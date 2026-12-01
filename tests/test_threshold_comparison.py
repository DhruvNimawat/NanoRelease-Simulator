"""Tests for descriptive threshold consistency (not predictive calibration)."""
import numpy as np
import pandas as pd

from simulator.engine import (
    compare_model_threshold_with_observed_bracket,
    evidence_passport,
    fit_models,
    screen_early_observations,
)
from simulator.reporting import export_payload, offline_html_report, to_json
from simulator.engine import calculate_forecast


def test_model_crossing_inside_observed_sample_bracket():
    observed={"status":"interval","lower_h":2.0,"upper_h":4.0}
    x=compare_model_threshold_with_observed_bracket(observed,3.0)
    assert x["status"]=="inside_bracket"
    assert x["distance_to_bracket_h"]==0.0


def test_model_crossing_outside_observed_bracket():
    observed={"status":"interval","lower_h":2.0,"upper_h":4.0}
    x=compare_model_threshold_with_observed_bracket(observed,6.32)
    assert x["status"]=="outside_bracket"
    assert np.isclose(x["distance_to_bracket_h"],2.32)
    assert "outside" in x["message"]


def test_censored_or_invalid_bracket_not_comparable():
    assert compare_model_threshold_with_observed_bracket(
        {"status":"right_censored","lower_h":None,"upper_h":None},6.0
    )["status"]=="not_comparable"
    assert compare_model_threshold_with_observed_bracket(
        {"status":"interval","lower_h":4.0,"upper_h":2.0},6.0
    )["status"]=="not_comparable"
    assert compare_model_threshold_with_observed_bracket(
        {"status":"interval","lower_h":2.0,"upper_h":4.0},float("nan")
    )["status"]=="not_comparable"


def test_threshold_comparison_in_json_and_offline_report():
    early=pd.DataFrame({"time_h":[0,1,2,3,4,6,8,10],
                        "release_percent":[0,15,37,48,55,65,72,80]})
    screened=screen_early_observations(early)
    assert not screened.fatal
    fits=fit_models(screened.clean)
    passport=evidence_passport(screened.clean,fits,"weibull",50,20,screened.monotone)
    comparison=compare_model_threshold_with_observed_bracket(
        passport["observed"],passport["estimated_threshold_h"])
    assert comparison["status"] in ("inside_bracket","outside_bracket")
    passport["model_observation_comparison"]=comparison
    payload=export_payload(screened.clean,fits,passport,"weibull",50,20,"test")
    assert "model_observation_comparison" in to_json(payload)
    forecast=calculate_forecast(fits,np.linspace(0,20,41))
    report=offline_html_report(payload,screened.clean,fits,forecast)
    assert "Model–observation threshold comparison" in report
    assert comparison["message"] in report
