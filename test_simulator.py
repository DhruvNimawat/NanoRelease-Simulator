import json
import numpy as np
import pandas as pd
import pytest

from simulator.trace3_core import MODELS, predict, sphere_shape, threshold_time
from simulator.engine import (
    MODEL_LABELS, screen_early_observations, fit_models, within_prefix_cv,
    calculate_forecast, scenario_sensitivity, observed_threshold_status,
    evidence_passport, historical_replay_profile, eligible_replay_profiles,
    replay_metrics,
)

def example():
    t=np.array([0,.5,1,2,4,6,8,12,16,24,36],float)
    y=100*predict("weibull",t,[10,1.2])
    return pd.DataFrame({"time_h":t,"release_percent":y})

def test_three_models_exact():
    assert MODELS==("first_order","weibull","sphere")

def test_weibull_first_order_nesting():
    t=np.linspace(0,100,60)
    assert np.allclose(predict("weibull",t,[18,1]),predict("first_order",t,[18]))

def test_spherical_zero_monotone_bounded():
    t=np.r_[0,np.geomspace(.001,200,200)]
    y=np.asarray(sphere_shape(t/20))
    assert y[0]==0
    assert np.all(np.diff(y)>-1e-10)
    assert np.min(y)>=0 and np.max(y)<=1

def test_threshold_math():
    t50=threshold_time("first_order",[10.],.5)
    assert t50==pytest.approx(10*np.log(2))
    t50w=threshold_time("weibull",[10.,1.],.5)
    assert t50w==pytest.approx(t50)

def test_screen_accepts_valid_and_preserves_ordering():
    x=example().sample(frac=1,random_state=5)
    r=screen_early_observations(x)
    assert not r.fatal
    assert r.monotone
    assert r.clean.time_h.is_monotonic_increasing

def test_screen_duplicate_time_fails():
    x=example()
    x.loc[4,"time_h"]=x.loc[3,"time_h"]
    assert screen_early_observations(x).fatal

def test_screen_fraction_not_silently_scaled():
    x=example()
    x.release_percent/=100
    # Fractions within 0..100 are intrinsically ambiguous: accepted as percent,
    # but will be flagged for low observed span, never auto-multiplied.
    r=screen_early_observations(x)
    assert not r.fatal
    assert r.clean.release_percent.max()<1
    assert any("fewer than 15" in s for s in r.cautions)

def test_screen_negative_bad_and_missing():
    x=example()
    x.loc[3,"time_h"]=-3
    assert screen_early_observations(x).fatal
    x=example();x.loc[1,"release_percent"]=101
    assert screen_early_observations(x).fatal
    x=example();x.loc[0,"time_h"]=np.nan
    assert screen_early_observations(x).fatal

def test_monotone_drop_warns_without_fixing():
    x=example()
    x.loc[8,"release_percent"]=x.loc[7,"release_percent"]-3
    r=screen_early_observations(x)
    assert not r.fatal
    assert not r.monotone
    assert r.clean.release_percent.iloc[8]==pytest.approx(x.release_percent.iloc[8])

def test_fit_three_and_t50():
    x=example()
    ff=fit_models(x)
    assert set(ff.model)==set(MODELS)
    assert ff.status.eq("success").all()
    assert ff.loc[ff.model.eq("weibull"),"train_rmse_pp"].iloc[0]<.05
    assert np.all(np.isfinite(ff.t50_h))

def test_forecasts_are_percent_and_bounded():
    ff=fit_models(example())
    fc=calculate_forecast(ff,np.linspace(0,72,200))
    assert set(["time_h","first_order_pct","weibull_pct","sphere_pct"]).issubset(fc)
    for m in MODELS:
        assert fc[m+"_pct"].between(0,100).all()

def test_scenarios_are_not_degenerate():
    arr=scenario_sensitivity("weibull",(10.,1.2),np.linspace(0,60,30),.1)
    assert np.all(arr.scenario_low_pct<=arr.base_pct+1e-9)
    assert np.all(arr.scenario_high_pct>=arr.base_pct-1e-9)
    assert arr.scenario_high_pct.max()>arr.scenario_low_pct.max()

def test_threshold_bracketing_and_censor():
    x=example()
    a=observed_threshold_status(x,50,True)
    assert a["status"]=="interval"
    assert a["lower_h"] <= a["upper_h"]
    b=observed_threshold_status(x.iloc[:6],90,True)
    assert b["status"]=="right_censored"

def test_passport_avoids_future_leakage():
    x=example()
    early=x.iloc[:8]
    fitted=fit_models(early)
    p1=evidence_passport(early,fitted,"weibull",70,60,True)
    # Future rows are immaterial: pass same prefix, different future "truth"
    changed=x.copy();changed.loc[8:,"release_percent"]=0
    p2=evidence_passport(changed.iloc[:8],fit_models(changed.iloc[:8]),"weibull",70,60,True)
    assert p1==p2

def test_passport_abstains_with_few_points():
    x=example().iloc[:6]
    fitted=fit_models(x)
    p=evidence_passport(x,fitted,"weibull",95 if False else 90,70,True)
    assert p["decision"]=="insufficient_evidence"

def test_no_false_calibration_claim_in_passport():
    p=evidence_passport(example(),fit_models(example()),"weibull",90,80,True)
    assert "Not calibrated" in p["heuristic"]

def test_export_json_html_are_valid():
    from simulator.reporting import export_payload, to_json, offline_html_report
    x=example(); f=fit_models(x);fc=calculate_forecast(f,np.linspace(0,60,70))
    passport=evidence_passport(x,f,"weibull",50,60,True)
    payload=export_payload(x,f,passport,"weibull",50,60,"test sample")
    serialized=to_json(payload)
    assert json.loads(serialized)["evidence_passport"]["decision"]==passport["decision"]
    report=offline_html_report(payload,x,f,fc)
    assert "time_h" in serialized and "Plotly" in report and "Research Forecast Record" in report
    assert "<html" in report.lower()


def test_historical_replay_real_unified_data():
    from pathlib import Path
    root=Path(__file__).resolve().parents[1]
    obs=pd.read_csv(root/"data/unified_release_observations_with_flags.csv")
    meta=pd.read_csv(root/"data/unified_profile_metadata.csv")
    assert (meta.global_profile_id.nunique(),len(obs))==(372,4884)
    candidates=eligible_replay_profiles(obs)
    assert "A_22" in candidates
    early,hold=historical_replay_profile(obs,"A_22",.7)
    assert len(early)>=6 and len(hold)>=2
    assert early.time_h.max()<hold.time_h.min()
    f=fit_models(early)
    assert f.status.eq("success").all()
    er=replay_metrics(f,hold)
    assert len(er)==3 and np.isfinite(er.future_rmse_pp).all()

