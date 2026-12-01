"""NanoReleaseLab V2 — reproducible chronological research evaluation.

All model fitting uses prefix observations only. Later rows are used *only* for
retrospective measurement of forecast error, not model fitting or issuance.

This module is intentionally separate from the interactive forecasting engine.
The historical reference library is exploratory; it does not establish the
coverage of predictions for independent new studies.
"""
from __future__ import annotations

import math
import re
from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd

from .trace3_core import MODELS, predict, threshold_time
from .engine import fit_models, screen_early_observations, observed_threshold_status


@dataclass(frozen=True)
class ReplayPolicy:
    train_fraction: float = 0.70
    min_early_points: int = 8
    min_release_span_pp: float = 15.0
    min_transition_points: int = 3
    min_future_points: int = 2
    reject_nonmonotone_prefix: bool = True

    def __post_init__(self):
        if not 0.50 <= self.train_fraction <= 0.85:
            raise ValueError("train_fraction must be in [0.50, 0.85]")
        if self.min_early_points < 8 or self.min_future_points < 2:
            raise ValueError("Use at least eight early points and two future points")


def _truthy(series: pd.Series) -> pd.Series:
    """CSV booleans can arrive as Python booleans, integers or strings."""
    if pd.api.types.is_bool_dtype(series):
        return series.fillna(False).astype(bool)
    return series.astype(str).str.lower().str.strip().isin(("true", "1", "yes"))


def provisional_study_group(row: pd.Series | dict) -> str:
    """Source-aware grouping for research audit, NOT verified A/B linkage.

    A: Heredia original reference tag, B: first integer in 'Reference XX ...',
    C: original source DOI (or PAPER:n). A/B study mappings remain incomplete.
    """
    cohort = str(row.get("cohort", "unknown"))
    doi = row.get("study_doi")
    study = row.get("source_study_ref")
    if isinstance(doi, str) and doi.strip():
        return f"{cohort}|doi:{doi.strip().lower()}"
    if cohort == "B" and isinstance(study, str):
        match = re.search(r"Reference\s*(\d+)", study, re.I)
        if match:
            return f"B|reference:{int(match.group(1))}"
    if isinstance(study, str) and study.strip():
        return f"{cohort}|study:{study.strip()}"
    return f"{cohort}|unlinked:{row.get('global_profile_id','unknown')}"


def prefix_screen(profile: pd.DataFrame, policy: ReplayPolicy) -> dict:
    """Classify eligibility WITHOUT consulting later release measurements.

    Profile rows are sorted by observation time to emulate chronological
    collection. An administrative cutoff by observation count is assumed.
    Future measurements are not examined until after eligibility is recorded.
    """
    if not {"time_h", "release_percent"}.issubset(profile.columns):
        raise ValueError("Required columns: time_h and release_percent")
    sorted_rows = profile.sort_values("time_h", kind="stable").reset_index(drop=True)
    n = len(sorted_rows)
    n_early = max(policy.min_early_points, int(math.floor(n * policy.train_fraction)))
    if n_early >= n - policy.min_future_points + 1:
        return {"eligible": False, "reason": "insufficient_future_rows", "early": sorted_rows.iloc[:0],
                "future": sorted_rows.iloc[:0], "n_early": n_early}
    early_raw = sorted_rows.iloc[:n_early].copy()
    future_raw = sorted_rows.iloc[n_early:].copy()
    screen = screen_early_observations(early_raw)
    reasons = list(screen.fatal)
    if "any_point_quality_flag" in early_raw and _truthy(early_raw["any_point_quality_flag"]).any():
        reasons.append("prefix_quality_flags")
    if policy.reject_nonmonotone_prefix and not screen.monotone:
        reasons.append("prefix_nonmonotone")
    if not reasons:
        vals = screen.clean.release_percent.to_numpy(float)
        span = float(vals.max() - vals.min())
        transition_count = int(np.sum((vals >= 10) & (vals <= 90)))
        if span < policy.min_release_span_pp:
            reasons.append("insufficient_prefix_release_span")
        if transition_count < policy.min_transition_points:
            reasons.append("insufficient_prefix_transition_points")
    return {"eligible": not bool(reasons), "reason": "; ".join(reasons) or "eligible",
            "early": screen.clean if not reasons else early_raw,
            "future": future_raw, "n_early": n_early}


def _future_truth(future: pd.DataFrame) -> pd.DataFrame:
    """Post-cutoff evaluation policy: use source rows without source flags.

    IMPORTANT: this is a retrospective *scoring* filter, never an issuance
    criterion. Excluded future rows are reported in the benchmark summary.
    """
    good = (np.isfinite(pd.to_numeric(future.time_h, errors="coerce"))
            & np.isfinite(pd.to_numeric(future.release_percent, errors="coerce"))
            & future.time_h.ge(0) & future.release_percent.between(0, 100))
    if "any_point_quality_flag" in future:
        good &= ~_truthy(future["any_point_quality_flag"])
    return future.loc[good].copy()


def run_research_backtest(observations: pd.DataFrame,
                          metadata: pd.DataFrame,
                          policy: ReplayPolicy = ReplayPolicy(),
                          max_profiles: int | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return per-model held-future scores and an auditable eligibility log.

    Full-record exclusions are not used to decide fitting eligibility. Future
    rows are touched after prefix fitting, for retrospective scoring only.
    A profile may be prefix-eligible but not evaluable because its later truth
    has fewer than two source-valid observations.
    """
    ids = sorted(observations.global_profile_id.dropna().astype(str).unique())
    if max_profiles is not None:
        ids = ids[:int(max_profiles)]  # deterministic quick-run mode, explicitly labeled
    meta_index = metadata.drop_duplicates("global_profile_id").set_index("global_profile_id")
    rows, audit = [], []
    for pid in ids:
        raw = observations.loc[observations.global_profile_id.eq(pid)].copy()
        screening = prefix_screen(raw, policy)
        mrow = meta_index.loc[pid] if pid in meta_index.index else {}
        group = provisional_study_group(mrow)
        cohort = str(mrow.get("cohort", str(pid).split("_")[0]))
        fact = {"global_profile_id": pid, "cohort": cohort, "provisional_study_group": group,
                "n_raw": len(raw), "n_prefix": screening["n_early"],
                "n_future_raw": len(screening["future"]), "prefix_eligible": screening["eligible"],
                "reason": screening["reason"], "n_future_valid_truth": 0,
                "evaluated": False}
        if not screening["eligible"]:
            audit.append(fact)
            continue
        early = screening["early"]
        fits = fit_models(early)
        # At this point every parameter is estimated using early rows only.
        truth = _future_truth(screening["future"])
        fact["n_future_valid_truth"] = len(truth)
        if len(truth) < policy.min_future_points:
            fact["reason"] = "prefix_eligible_but_unscorable_future_truth"
            audit.append(fact)
            continue
        future_t = truth.time_h.to_numpy(float)
        future_y = truth.release_percent.to_numpy(float)
        nsuccess = 0
        for fitrow in fits.itertuples(index=False):
            if fitrow.status != "success":
                continue
            pred = 100 * np.asarray(predict(fitrow.model, future_t, fitrow.parameters), float)
            resid = pred - future_y
            rows.append({
                "global_profile_id": pid, "cohort": cohort, "provisional_study_group": group,
                "model": fitrow.model, "n_prefix": len(early), "n_future_scored": len(truth),
                "prefix_last_h": float(early.time_h.iloc[-1]),
                "withheld_rmse_pp": float(np.sqrt(np.mean(resid**2))),
                "withheld_mae_pp": float(np.mean(np.abs(resid))),
                "max_future_absolute_error_pp": float(np.max(np.abs(resid))),
                "prefix_cv_rmse_pp": float(fitrow.inner_cv_rmse_pp),
                "t50_h_model": float(fitrow.t50_h),
                "future_rows_excluded_for_scoring": len(screening["future"]) - len(truth),
            })
            nsuccess += 1
        fact["evaluated"] = (nsuccess == len(MODELS))
        fact["reason"] = "scored" if fact["evaluated"] else "model_fitting_failed"
        audit.append(fact)
    return pd.DataFrame(rows), pd.DataFrame(audit)


def order_statistic_margin(group_errors: np.ndarray, coverage: float = .80) -> float:
    """Conservative finite-group 1-sided max-error quantile.

    This is a *descriptive* historical error margin. Source groups may be
    imperfect; these are not guaranteed conformal prediction intervals.
    """
    vals = np.sort(np.asarray(group_errors, float))
    vals = vals[np.isfinite(vals)]
    if not len(vals) or not 0 < coverage < 1:
        raise ValueError("Nonempty calibration errors and coverage in (0,1) required")
    k = min(len(vals), int(math.ceil((len(vals) + 1) * coverage)))
    return float(vals[k-1])


def group_error_table(backtest: pd.DataFrame) -> pd.DataFrame:
    """Group maximum over ALL scored future time points and profiles in group."""
    if backtest.empty:
        return pd.DataFrame(columns=["model", "provisional_study_group", "group_max_error_pp", "n_profiles"])
    return backtest.groupby(["model", "provisional_study_group"], as_index=False).agg(
        group_max_error_pp=("max_future_absolute_error_pp", "max"),
        n_profiles=("global_profile_id", "nunique"))


def leave_group_out_envelope(backtest: pd.DataFrame, coverage: float = .80) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Cross-fitted group maxima: each group's margin excludes that group.

    This is a reproducible *retrospective* coverage experiment, not external
    new-study validation or a guarantee for user-supplied observations.
    """
    gt = group_error_table(backtest)
    results=[]
    for model, dat in gt.groupby("model"):
        for r in dat.itertuples(index=False):
            others = dat.loc[dat.provisional_study_group.ne(r.provisional_study_group),"group_max_error_pp"]
            if len(others)<5:
                continue
            margin=order_statistic_margin(others.to_numpy(float), coverage)
            results.append({"model":model,"provisional_study_group":r.provisional_study_group,
                            "group_max_error_pp":float(r.group_max_error_pp),
                            "calibrated_margin_pp":margin,"entire_group_covered":bool(r.group_max_error_pp<=margin),
                            "n_calibration_groups":len(others),"n_profiles":int(r.n_profiles)})
    re=pd.DataFrame(results)
    if re.empty:
        return re,pd.DataFrame()
    summary=re.groupby("model",as_index=False).agg(
        groups=("provisional_study_group","nunique"),
        complete_group_coverage=("entire_group_covered","mean"),
        mean_full_width_pp=("calibrated_margin_pp",lambda a:float(2*np.mean(a))),
        median_margin_pp=("calibrated_margin_pp","median"))
    return re,summary


def historical_margin(backtest: pd.DataFrame, model: str, target_coverage: float = .80) -> dict:
    """Reference margin from historical source groups; not a live guarantee."""
    g=group_error_table(backtest)
    g=g[g.model.eq(model)]
    if len(g) < 6:
        return {"available":False,"reason":"Fewer than six provisional study groups"}
    margin=order_statistic_margin(g.group_max_error_pp.to_numpy(float),target_coverage)
    return {"available":True,"margin_pp":margin,"study_groups":len(g),
            "target_coverage":target_coverage,"label":"Historical group-max error envelope; not a validated prediction interval"}


def evidence_with_error_envelope(early: pd.DataFrame, fits: pd.DataFrame, model: str,
                                 threshold_pct: float, end_h: float,
                                 historical_margin_pp: float | None) -> dict:
    """Issue/abstain with a *historical descriptive* release-error envelope.

    Lower/upper threshold windows are calculated using a constant +/- margin
    around the model curve. This is NOT a statistical confidence interval for
    threshold time and DOES NOT correspond to the M18 validated research rule.
    """
    if not 0 < threshold_pct < 100:
        raise ValueError("threshold_pct must be between 0 and 100")
    early = early.sort_values("time_h",kind="stable")
    y=early.release_percent.to_numpy(float)
    monotone = bool(np.all(np.diff(y)>=-1e-8))
    ev=observed_threshold_status(early,threshold_pct,monotone)
    base={"observed_threshold_status":ev["status"],"decision":"insufficient_evidence",
          "threshold_window_h":None,"reason":"","historical_margin_pp":historical_margin_pp,
          "label":"Illustrative historical-error envelope (NOT a confidence interval or guarantee)"}
    if ev["status"]=="interval":
        return {**base,"decision":"already_observed_bracketed","threshold_window_h":[ev["lower_h"],ev["upper_h"]],
                "reason":"Observed early points already bracket the threshold; this is not a future forecast."}
    if ev["status"]=="left_censored":
        return {**base,"decision":"already_left_censored","reason":"Crossing occurred at/before the first observation."}
    if ev["status"]!="right_censored":
        return {**base,"reason":"Observed measurements are nonmonotone or otherwise invalid."}
    rr=fits.loc[fits.model.eq(model)&fits.status.eq("success")]
    if rr.empty:
        return {**base,"reason":"No successful fitted model available."}
    if historical_margin_pp is None or not np.isfinite(historical_margin_pp):
        return {**base,"reason":"No historical reference error calibration available."}
    margin=float(historical_margin_pp)
    if margin < 0 or margin >= min(threshold_pct,100-threshold_pct):
        return {**base,"reason":"Historical error margin too large relative to threshold."}
    params=rr.iloc[0].parameters
    observed_last_t=float(early.time_h.max())
    ptime=threshold_time(model,params,threshold_pct/100)
    earliest=threshold_time(model,params,(threshold_pct-margin)/100)
    latest=threshold_time(model,params,(threshold_pct+margin)/100)
    if ptime<=observed_last_t or latest>end_h or earliest>end_h:
        return {**base,"reason":"Envelope does not justify a threshold crossing within the requested future horizon.",
                "model_t_h":ptime,"threshold_window_h":[max(observed_last_t,earliest),latest]}
    if len(early)<8 or float(y.max()-y.min())<15:
        return {**base,"reason":"Too few/informative early points for this experimental rule."}
    lo=max(observed_last_t,earliest)
    return {**base,"decision":"exploratory_future_window","model_t_h":ptime,
            "threshold_window_h":[lo,latest],"reason":"Both edges of a descriptive historical-error threshold window lie inside the requested forecast horizon. Not a calibrated threshold interval."}


def eligible_prefix_replay_profiles(observations: pd.DataFrame, fraction: float = .70) -> list[str]:
    """Only the assigned historical prefix decides inclusion (not future flags).

    The cutoff *position* is retrospectively assigned as a fraction of the
    complete profile; that is part of the historical replay experiment.
    """
    policy=ReplayPolicy(train_fraction=fraction)
    out=[]
    for pid, g in observations.groupby("global_profile_id",sort=True):
        if prefix_screen(g,policy)["eligible"]:
            out.append(str(pid))
    return out


def replay_prefix_only(observations: pd.DataFrame, pid: str,
                       fraction: float=.70) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Historical display: model fits use early data; later rows scored post-hoc."""
    g=observations.loc[observations.global_profile_id.eq(pid)].copy()
    if g.empty:
        raise ValueError("Unknown profile ID")
    scr=prefix_screen(g,ReplayPolicy(train_fraction=fraction))
    if not scr["eligible"]:
        raise ValueError(f"Early prefix is not eligible: {scr['reason']}")
    withheld=_future_truth(scr["future"])
    diagnostics={"n_future_raw":int(len(scr["future"])),
                 "n_future_scored":int(len(withheld)),
                 "n_future_excluded":int(len(scr["future"])-len(withheld)),
                 "note":"Full-profile length determines retrospective cutoff position; early-prefix quality alone determines eligibility. Later source flags affect only the scoring display."}
    return scr["early"],withheld,diagnostics

