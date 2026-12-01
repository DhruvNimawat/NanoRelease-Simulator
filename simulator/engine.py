"""Evidence-aware, educational release-forecasting engine.

Uses the three established equations from the uploaded TRACE-3 code, with
the same time-scale parameterisation (hours) and release fraction [0,1].

No clinical or formulation-design claims are supported by these functions.
"""
from __future__ import annotations
import itertools
from dataclasses import dataclass
from typing import Optional
import numpy as np
import pandas as pd
from .trace3_core import MODELS, predict, fit, threshold_time, threshold_evidence

MODEL_LABELS = {
    "first_order": "First-order",
    "weibull": "Weibull",
    "sphere": "Ideal spherical diffusion",
}
MODEL_COLORS = {"first_order": "#3366CC", "weibull": "#0C8A7A", "sphere": "#D98434"}
MIN_OBSERVATIONS = 6

@dataclass
class Screening:
    clean: pd.DataFrame
    fatal: list[str]
    cautions: list[str]
    monotone: bool

def screen_early_observations(df: pd.DataFrame) -> Screening:
    """Preserve supplied observations. Reject invalid/duplicate records before fitting.

    This function does not silently smooth, deduplicate, or rescale the data.
    """
    if not {"time_h", "release_percent"}.issubset(df.columns):
        return Screening(pd.DataFrame(columns=["time_h","release_percent"]),
                         ["CSV must contain time_h and release_percent."], [], False)
    out = df[["time_h", "release_percent"]].copy()
    fatals, cautions = [], []
    try:
        out["time_h"] = pd.to_numeric(out["time_h"], errors="raise")
        out["release_percent"] = pd.to_numeric(out["release_percent"], errors="raise")
    except (ValueError, TypeError):
        fatals.append("Time and release columns must contain numeric values.")
        return Screening(out, fatals, cautions, False)
    if out.isna().any().any() or not np.isfinite(out.to_numpy(float)).all():
        fatals.append("Missing, infinite, or NaN values are not permitted.")
    if (out["time_h"] < 0).any():
        fatals.append("Negative times were detected; verify your time units and source.")
    if not out["release_percent"].between(0,100).all():
        fatals.append("Release must be a percentage between 0 and 100 (fractions are not auto-converted).")
    if out["time_h"].duplicated().any():
        fatals.append("Repeated time coordinates detected. Resolve their interpretation before fitting.")
    if len(out) < MIN_OBSERVATIONS:
        fatals.append(f"At least {MIN_OBSERVATIONS} distinct observations are needed to compare all three models.")
    if not fatals:
        out = out.sort_values("time_h", kind="stable").reset_index(drop=True)
    else:
        return Screening(out, fatals, cautions, False)
    dy = np.diff(out["release_percent"].to_numpy(float))
    mono = bool(np.all(dy >= -1e-8))
    if not mono:
        cautions.append("Recorded cumulative release decreases at some times. No values were changed; observed threshold classification is unavailable.")
    if float(out["time_h"].iloc[0]) > 0:
        cautions.append("No time-zero observation. The models assume F(0)=0, but an instantaneous early burst is not directly identified.")
    if float(out["release_percent"].iloc[-1]) < 90.0:
        cautions.append("The supplied observations do not demonstrate complete release. All three models assume an eventual 100% asymptote.")
    if out["release_percent"].max()-out["release_percent"].min() < 15:
        cautions.append("Release changes by fewer than 15 percentage points over the observed segment; parameters may be poorly identified.")
    return Screening(out, fatals, cautions, mono)

def fit_models(early: pd.DataFrame) -> pd.DataFrame:
    """Fit exactly three model families to the same observed prefix."""
    t = early["time_h"].to_numpy(float)
    y = early["release_percent"].to_numpy(float)/100.0
    recs=[]
    for model in MODELS:
        ff=fit(model,t,y)
        if ff.status=="success":
            yhat=np.asarray(predict(model,t,ff.params),float)*100
            sse=float(np.sum((early.release_percent.to_numpy(float)-yhat)**2))
            denom=float(np.sum((early.release_percent.to_numpy(float)-float(early.release_percent.mean()))**2))
            r2=(1-sse/denom) if denom>0 else np.nan
            train_cv=within_prefix_cv(model,early)
            recs.append({
                "model":model, "model_name":MODEL_LABELS[model],
                "status":ff.status, "parameters":tuple(ff.params),
                "train_rmse_pp":ff.rmse_pp, "train_mae_pp":ff.mae_pp,
                "train_r2":r2, "inner_cv_rmse_pp":train_cv,
                "t20_h":threshold_time(model,ff.params,.2),
                "t50_h":threshold_time(model,ff.params,.5),
                "t80_h":threshold_time(model,ff.params,.8),
                "error":""
            })
        else:
            recs.append({"model":model, "model_name":MODEL_LABELS[model],
                         "status":ff.status, "parameters":tuple(),
                         "train_rmse_pp":np.nan, "train_mae_pp":np.nan,
                         "train_r2":np.nan, "inner_cv_rmse_pp":np.nan,
                         "t20_h":np.nan,"t50_h":np.nan,"t80_h":np.nan,
                         "error":ff.message})
    return pd.DataFrame(recs)

def within_prefix_cv(model: str, early: pd.DataFrame) -> float:
    """A two-point chronological diagnostic entirely inside available early data.

    NOT an externally validated error or an uncertainty calibration result.
    """
    n=len(early)
    if n < 8:
        return float("nan")
    nval=2
    train=early.iloc[:-nval]
    valid=early.iloc[-nval:]
    res=fit(model,train.time_h.to_numpy(float),
            train.release_percent.to_numpy(float)/100.0)
    if res.status!="success":return float("nan")
    pred=np.asarray(predict(model,valid.time_h.to_numpy(float),res.params))*100
    return float(np.sqrt(np.mean((pred-valid.release_percent.to_numpy(float))**2)))

def calculate_forecast(fits: pd.DataFrame, times_h: np.ndarray) -> pd.DataFrame:
    t=np.asarray(times_h,float)
    if not np.all(np.isfinite(t)) or np.any(t<0):
        raise ValueError("Forecast time grid must be finite and non-negative.")
    df=pd.DataFrame({"time_h":t})
    for row in fits.itertuples(index=False):
        if row.status=="success":
            df[row.model+"_pct"]=100*np.asarray(predict(row.model,t,row.parameters),float)
    return df

def scenario_sensitivity(model: str, params: tuple, times_h: np.ndarray,
                         relative_change: float=.10) -> pd.DataFrame:
    """Parameter +/-10% scenarios. NOT a statistical confidence/prediction interval."""
    t=np.asarray(times_h,float)
    if relative_change <= 0 or relative_change >= 1:
        raise ValueError("relative_change must be in (0,1)")
    vals=[]
    for multipliers in itertools.product((1-relative_change,1+relative_change),repeat=len(params)):
        pp=[float(x*m) for x,m in zip(params,multipliers)]
        vals.append(np.asarray(predict(model,t,pp),float)*100.0)
    mat=np.stack(vals)
    base=np.asarray(predict(model,t,params),float)*100
    return pd.DataFrame({"time_h":t,"base_pct":base,"scenario_low_pct":np.min(mat,axis=0),
                         "scenario_high_pct":np.max(mat,axis=0)})

def observed_threshold_status(early: pd.DataFrame, threshold_pct: float, monotone: bool) -> dict:
    if not monotone:
        return {"status":"invalid_nonmonotone","lower_h":None,"upper_h":None,
                "description":"A decreasing observed curve prevents a single monotone crossing classification."}
    t=early.time_h.to_numpy(float)
    y=early.release_percent.to_numpy(float)/100.0
    ev=threshold_evidence(t,y,threshold_pct/100)
    stat=ev["status"]
    if stat=="interval":
        label=f"Bracketed by observed times [{ev['lower_h']:.3g}, {ev['upper_h']:.3g}] h."
    elif stat=="left_censored":
        label=f"Already at/above threshold by the first recorded time ({t[0]:.3g} h)."
    elif stat=="right_censored":
        label=f"Not reached by the last measured time ({t[-1]:.3g} h)."
    else:
        label="Insufficient data for a monotone observed crossing."
    return {"status":stat,
            "lower_h":None if not np.isfinite(ev.get("lower_h",np.nan)) else float(ev["lower_h"]),
            "upper_h":None if not np.isfinite(ev.get("upper_h",np.nan)) else float(ev["upper_h"]),
            "sampled_exact":bool(ev.get("sampled_exact",False)),
            "description":label}

def compare_model_threshold_with_observed_bracket(observed: dict, model_time_h: float | None) -> dict:
    """Descriptive consistency check; NOT a calibrated reliability test.

    A monotone observed crossing can be bracketed by adjacent sample times.
    This compares the model-derived crossing with that sampling bracket, not
    with a known exact crossing time. Censored cases are not scored this way.
    """
    result={"status":"not_comparable", "distance_to_bracket_h":None,
            "message":"No observed interval bracket is available for this comparison."}
    if not isinstance(observed,dict) or observed.get("status")!="interval":
        return result
    try:
        low=float(observed["lower_h"])
        high=float(observed["upper_h"])
        estimated=float(model_time_h)
    except (TypeError,ValueError,KeyError):
        return result
    if not all(np.isfinite(x) for x in (low,high,estimated)) or low>high:
        return result
    if low<=estimated<=high:
        return {"status":"inside_bracket", "distance_to_bracket_h":0.0,
                "message":f"Model crossing at {estimated:.2f} h falls inside the sampled [{low:.3g}, {high:.3g}] h bracket; this is not proof of predictive accuracy."}
    distance=low-estimated if estimated<low else estimated-high
    return {"status":"outside_bracket", "distance_to_bracket_h":float(distance),
            "message":f"Model crossing at {estimated:.2f} h falls outside the sampled [{low:.3g}, {high:.3g}] h bracket. The fitted model does not reproduce the observed threshold interval."}

def evidence_passport(early: pd.DataFrame, fits: pd.DataFrame, primary: str,
                      threshold_pct: float, end_h: float, monotone: bool) -> dict:
    """Transparent, unvalidated early-evidence issuance heuristic.

    It uses only the supplied early prefix and requested forecast horizon.
    It is NOT the M18 study-calibrated research classifier.
    """
    status=observed_threshold_status(early,threshold_pct,monotone)
    primary_row=fits[fits.model==primary]
    if primary_row.empty or primary_row.iloc[0].status!="success":
        return {"decision":"insufficient_evidence","reason":"Selected model could not be fitted.",
                "observed":status,"estimated_threshold_h":None,"inner_cv_rmse_pp":None,
                "heuristic":"No reliability guarantee"}
    row=primary_row.iloc[0]
    tlast=float(early.time_h.iloc[-1])
    pred_time=float(threshold_time(primary,row.parameters,threshold_pct/100))
    cv=float(row.inner_cv_rmse_pp) if np.isfinite(row.inner_cv_rmse_pp) else None
    base={"observed":status,"estimated_threshold_h":pred_time,
          "inner_cv_rmse_pp":cv,
          "heuristic":"Exploratory rule: ≥8 measurements; no decreasing steps; within-prefix RMSE ≤10 pp; model crossing within forecast horizon and ≤2× last observed time. Not calibrated or validated for new profiles."}
    if not monotone:
        return {**base,"decision":"insufficient_evidence","reason":"Observed cumulative-release measurements decrease."}
    if status["status"]=="interval":
        return {**base,"decision":"threshold_observed_bracketed",
                "reason":"Early observations already bracket the crossing; this is not a new future threshold forecast."}
    if status["status"]=="left_censored":
        return {**base,"decision":"threshold_left_censored",
                "reason":"The threshold was reached by the first observation; crossing time is not precisely known."}
    if status["status"]!="right_censored":
        return {**base,"decision":"insufficient_evidence","reason":"Observed crossing status is invalid."}
    if cv is None:
        return {**base,"decision":"insufficient_evidence","reason":"Fewer than eight observations; within-prefix error diagnostic unavailable."}
    if cv>10:
        return {**base,"decision":"insufficient_evidence","reason":f"Within-prefix validation error ({cv:.1f} pp) exceeds exploratory 10 pp screen."}
    if end_h<=tlast or pred_time>end_h:
        return {**base,"decision":"outside_forecast_window",
                "reason":"The selected model does not place the threshold within the requested future window."}
    if pred_time<=tlast or pred_time >2*max(tlast,1e-9):
        return {**base,"decision":"insufficient_evidence","reason":"The threshold extrapolation is inconsistent with or too far beyond the measured time range."}
    if float(early.release_percent.max()-early.release_percent.min())<15:
        return {**base,"decision":"insufficient_evidence","reason":"Too little change observed to support this future-threshold extrapolation."}
    return {**base,"decision":"exploratory_future_estimate",
            "reason":"A conditional exploratory model estimate is shown; it is NOT a statistically calibrated or clinically validated threshold prediction."}

def historical_replay_profile(obs: pd.DataFrame, pid: str, train_fraction: float=.70) -> tuple[pd.DataFrame,pd.DataFrame]:
    """Retrospective demonstration; observations held out chronologically.

    Replay screening on full records is retrospective and must not be labelled
    as a prospective prediction evaluation.
    """
    g=obs.loc[obs.global_profile_id.eq(pid)].copy()
    g=g.sort_values("time_h",kind="stable")
    if g.empty:
        raise ValueError("Unknown profile ID")
    if g.any_point_quality_flag.any():
        raise ValueError("The selected profile has source-quality flags. Choose an unflagged replay profile.")
    g=g[np.isfinite(g.time_h)&np.isfinite(g.release_percent)]
    g=g[g.time_h.ge(0)&g.release_percent.between(0,100)]
    if g.time_h.duplicated().any():
        raise ValueError("The profile has duplicate times and requires manual source review.")
    g=g.sort_values("time_h").reset_index(drop=True)
    if not (.50<=train_fraction<=.85):
        raise ValueError("Training fraction must be between 0.50 and 0.85")
    n_train=max(6,int(np.floor(len(g)*train_fraction)))
    if n_train>=len(g)-1:
        raise ValueError("Need at least two withheld points for replay")
    return (g.iloc[:n_train][["time_h","release_percent"]].copy(),
            g.iloc[n_train:][["time_h","release_percent"]].copy())

def eligible_replay_profiles(obs: pd.DataFrame) -> list[str]:
    # This list is selected retrospectively by whole-curve quality and number of points.
    df=obs.groupby("global_profile_id").agg(
        n=("time_h","size"),
        flagged=("any_point_quality_flag","any"),
        distinct=("time_h","nunique"),
        valid_time=("time_h",lambda x: bool(np.isfinite(x).all() and (x>=0).all())),
        valid_release=("release_percent",lambda x: bool(np.isfinite(x).all() and x.between(0,100).all())),
    )
    valid=df[(~df.flagged)&(df.n>=10)&(df.distinct==df.n)&df.valid_time&df.valid_release]
    return valid.index.to_list()

def replay_metrics(fits: pd.DataFrame, withheld: pd.DataFrame) -> pd.DataFrame:
    rows=[]
    for rr in fits.itertuples(index=False):
        if rr.status!="success":continue
        yp=100*np.asarray(predict(rr.model,withheld.time_h.to_numpy(float),rr.parameters))
        err=yp-withheld.release_percent.to_numpy(float)
        rows.append({"model":rr.model,"model_name":rr.model_name,
                     "future_rmse_pp":float(np.sqrt(np.mean(err**2))),
                     "future_mae_pp":float(np.mean(np.abs(err))),
                     "n_future":len(withheld)})
    return pd.DataFrame(rows)

