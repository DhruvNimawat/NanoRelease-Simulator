"""NanoRelease V3: predeclared fixed-count early observations and study-aware audit.

A prediction uses *exactly* the first K observed timepoints. K and all screening
rules are selected before inspecting future measured release values. Full-record
sizes may be used after fitting solely to score later values. Calibration is
performed on distinct source-DOI groups, not on the held-out study itself.

Important: the source dataset is historical; this is an internal research audit,
NOT an independent prospective, experimental or clinical validation.
"""
from __future__ import annotations
from dataclasses import dataclass
from typing import Optional
import hashlib
import math
import numpy as np
import pandas as pd
from .trace3_core import MODELS, predict, threshold_time
from .engine import screen_early_observations, fit_models, observed_threshold_status
from .evaluation import order_statistic_margin


@dataclass(frozen=True)
class FixedCountProtocol:
    k_early: int = 8
    min_span_pp: float = 15.0
    min_transition_count: int = 2
    min_future_points: int = 2
    require_monotone: bool = True

    def __post_init__(self):
        if self.k_early < 8: raise ValueError('Choose at least 8 observed timepoints')
        if self.min_span_pp < 0 or self.min_span_pp > 100: raise ValueError('Bad span')
        if self.min_transition_count < 0: raise ValueError('Bad transition count')
        if self.min_future_points < 1: raise ValueError('Bad required future count')


def _flag(s: pd.Series) -> pd.Series:
    if pd.api.types.is_bool_dtype(s):
        return s.fillna(False)
    return s.fillna(False).astype(str).str.strip().str.lower().isin(['true','1','yes'])


def split_on_declared_count(profile: pd.DataFrame, protocol: FixedCountProtocol) -> dict:
    """Decision is determined from first-K rows only; no future release peeking.

    Historical observation timestamps are used for ordering, as in a real
    measured time series. The total number of historical rows is only consulted
    after prefix eligibility and fitting, to score withheld future measurements.
    """
    if not {'time_h','release_percent'}.issubset(profile.columns):
        raise ValueError('Profile needs time_h and release_percent')
    all_rows = profile.sort_values('time_h',kind='stable').reset_index(drop=True)
    prefix_raw = all_rows.iloc[:protocol.k_early].copy()
    # The post-cutoff table is emitted for scoring only.
    later_raw = all_rows.iloc[protocol.k_early:].copy()
    if len(prefix_raw) < protocol.k_early:
        return {'eligible':False,'reason':'fewer_than_K_early_points',
                'early':prefix_raw,'later':later_raw,'n_prefix':len(prefix_raw)}
    ck=screen_early_observations(prefix_raw)
    reasons=list(ck.fatal)
    if 'any_point_quality_flag' in prefix_raw.columns and _flag(prefix_raw.any_point_quality_flag).any():
        reasons.append('flagged_early_measurement')
    if protocol.require_monotone and not ck.monotone:
        reasons.append('decreasing_early_measurement')
    if not reasons:
        y=ck.clean.release_percent.to_numpy(float)
        if float(y.max()-y.min()) < protocol.min_span_pp:
            reasons.append('insufficient_early_release_span')
        if int(np.sum((y>=10)&(y<=90))) < protocol.min_transition_count:
            reasons.append('insufficient_early_transition_points')
    return {'eligible':not reasons,'reason':';'.join(reasons) if reasons else 'eligible',
            'early':ck.clean if not reasons else prefix_raw,
            'later':later_raw,'n_prefix':len(prefix_raw)}


def scoreable_later_rows(later: pd.DataFrame) -> pd.DataFrame:
    """Post-issuance research scoring filter, never a prediction eligibility rule."""
    if later.empty:return later.copy()
    t=pd.to_numeric(later.time_h, errors='coerce')
    r=pd.to_numeric(later.release_percent, errors='coerce')
    good=t.notna() & r.notna() & np.isfinite(t) & np.isfinite(r) & t.ge(0) & r.between(0,100)
    if 'any_point_quality_flag' in later:good &= ~_flag(later.any_point_quality_flag)
    return later.loc[good].copy()


def paper_key(row: pd.Series | dict) -> Optional[str]:
    """Only DOI-backed C paper groups are deemed verified in this export."""
    if str(row.get('cohort','')) != 'C': return None
    doi=row.get('study_doi')
    if not isinstance(doi,str) or not doi.strip(): return None
    return 'C|doi:'+doi.strip().lower()


def choose_model_early(fits: pd.DataFrame) -> tuple[str,str]:
    """Choose based only on early-prefix 2-point chronological CV RMSE.

    If no finite CV exists, revert to a prespecified simple baseline and flag it.
    This choice is NOT expected to outperform fixed Weibull on all datasets.
    """
    ok=fits.loc[fits.status.eq('success')].copy()
    if ok.empty:return ('none','no_model_fit')
    finite=ok.loc[np.isfinite(ok.inner_cv_rmse_pp)]
    if finite.empty:
        if 'first_order' in ok.model.to_list():return ('first_order','no_cv_fallback_first_order')
        return (str(ok.iloc[0].model),'no_cv_fallback_first_available')
    finite=finite.sort_values(['inner_cv_rmse_pp','model'],kind='stable')
    return (str(finite.iloc[0].model),'minimum_early_cv_rmse')


def run_fixed_prefix_audit(observations: pd.DataFrame, metadata: pd.DataFrame,
                           protocol: FixedCountProtocol = FixedCountProtocol(),
                           max_profiles: Optional[int]=None) -> tuple[pd.DataFrame,pd.DataFrame]:
    """Return per-model later errors and an eligibility/scoreability audit.

    Only first K timepoints determine suitability, model fitting and selection.
    Later values are deliberately inaccessible to the selection step.
    Paper group ID is assigned from metadata (no release values used).
    """
    gids=sorted(observations.global_profile_id.dropna().astype(str).unique())
    if max_profiles is not None:
        gids=gids[:int(max_profiles)]
    lookup=metadata.drop_duplicates('global_profile_id').set_index('global_profile_id')
    scores=[]; audits=[]
    for pid in gids:
        profile=observations.loc[observations.global_profile_id.eq(pid)].copy()
        sp=split_on_declared_count(profile,protocol)
        m=lookup.loc[pid] if pid in lookup.index else {}
        cohort=str(m.get('cohort',pid.split('_')[0]))
        group=paper_key(m)
        rec={'global_profile_id':pid,'cohort':cohort,'verified_source_group':group,
             'n_total_for_scoring':len(profile),'n_early':sp['n_prefix'],
             'eligible_from_prefix':bool(sp['eligible']), 'reason':sp['reason'],
             'future_rows_total':len(sp['later']), 'future_rows_scoreable':0,
             'evaluated':False,'early_choice':'none','choice_reason':'not_eligible'}
        if not sp['eligible']:
            audits.append(rec);continue
        early=sp['early']
        fits=fit_models(early)
        choice,why=choose_model_early(fits)
        rec['early_choice']=choice;rec['choice_reason']=why
        later=scoreable_later_rows(sp['later'])
        rec['future_rows_scoreable']=len(later)
        if len(later)<protocol.min_future_points:
            rec['reason']='early_eligible_no_scorable_future';audits.append(rec);continue
        t=later.time_h.to_numpy(float); truth=later.release_percent.to_numpy(float)
        n_ok=0
        for f in fits.itertuples(index=False):
            if f.status!='success':continue
            yp=np.asarray(predict(f.model,t,f.parameters),float)*100
            errs=yp-truth
            scores.append({'global_profile_id':pid,'cohort':cohort,'verified_source_group':group,
                           'model':f.model,'is_early_selected':bool(f.model==choice),
                           'early_choice':choice,'n_early':len(early),'n_future':len(later),
                           'cutoff_h':float(early.time_h.max()),
                           'early_cv_rmse_pp':float(f.inner_cv_rmse_pp),
                           'early_fit_rmse_pp':float(f.train_rmse_pp),
                           'future_rmse_pp':float(np.sqrt(np.mean(errs**2))),
                           'future_mae_pp':float(np.mean(np.abs(errs))),
                           'future_max_abs_error_pp':float(np.max(np.abs(errs))),
                           'future_rows_discarded_for_scoring':len(sp['later'])-len(later),
                           'fitted_t50_h':float(threshold_time(f.model,f.parameters,0.5))})
            n_ok+=1
        rec['evaluated']=n_ok==len(MODELS)
        rec['reason']='scored' if rec['evaluated'] else 'some_model_fits_failed'
        audits.append(rec)
    return pd.DataFrame(scores),pd.DataFrame(audits)


def leave_doi_out_calibration(scores: pd.DataFrame, coverage:float=.80) -> tuple[pd.DataFrame,pd.DataFrame]:
    """Internal C-only held-out DOI evaluation using historical max errors.

    One DOI group is omitted from the calibration scores when evaluating that
    DOI group. Profile prefix fitting within each group remains allowed.
    This is not a guarantee of external performance or evidence of causality.
    """
    if not 0<coverage<1:raise ValueError('Coverage between zero and one required')
    c=scores.loc[scores.cohort.eq('C') & scores.verified_source_group.notna()].copy()
    if c.empty:return pd.DataFrame(),pd.DataFrame()
    maximum=c.groupby(['model','verified_source_group'],as_index=False).agg(
        group_max_error_pp=('future_max_abs_error_pp','max'),
        group_n_profiles=('global_profile_id','nunique'))
    rows=[]
    for model,subset in maximum.groupby('model'):
        for target in subset.itertuples(index=False):
            calibration=subset.loc[~subset.verified_source_group.eq(target.verified_source_group)]
            if len(calibration)<2:continue
            margin=order_statistic_margin(calibration.group_max_error_pp.to_numpy(float),coverage)
            rows.append({'model':model,'left_out_group':target.verified_source_group,
                         'calibration_groups':len(calibration),'held_out_group_max_pp':float(target.group_max_error_pp),
                         'calibrated_half_width_pp':margin,
                         'all_scored_points_covered':bool(target.group_max_error_pp<=margin+1e-10),
                         'held_out_n_profiles':int(target.group_n_profiles)})
    loo=pd.DataFrame(rows)
    if loo.empty:return loo,pd.DataFrame()
    summary=loo.groupby('model',as_index=False).agg(
        held_out_groups=('left_out_group','nunique'),
        coverage=('all_scored_points_covered','mean'),
        mean_half_width_pp=('calibrated_half_width_pp','mean'),
        median_half_width_pp=('calibrated_half_width_pp','median'),
        groups_calibrating=('calibration_groups','min'))
    summary['nominal_coverage']=coverage
    return loo,summary


def calibration_margin_for_target(scores:pd.DataFrame,model:str,coverage:float=.80,
                                  excluded_group:Optional[str]=None)->dict:
    """Descriptive historical margin from verified C DOI groups only.

    For historical C replay, excludes target DOI to prevent same-paper
    calibration leakage. For uploaded new profiles, target is not in the data.
    """
    c=scores.loc[scores.cohort.eq('C') & scores.verified_source_group.notna() & scores.model.eq(model)].copy()
    if excluded_group:
        c=c.loc[~c.verified_source_group.eq(excluded_group)]
    bypaper=c.groupby('verified_source_group',as_index=False).future_max_abs_error_pp.max()
    if len(bypaper)<5:
        return {'available':False,'reason':'Fewer than five verified C source DOI groups','model':model}
    return {'available':True,'model':model,'coverage_target':coverage,
            'source':'verified_C_DOI_group_max_future_error',
            'margin_pp':order_statistic_margin(bypaper.future_max_abs_error_pp.to_numpy(float),coverage),
            'source_groups':len(bypaper),'excluded_target_group':excluded_group,
            'interpretation':'Descriptive margin from older source-linked curves; no guaranteed coverage.'}


def selected_model_risk(scores:pd.DataFrame, accept_fractions=(.25,.5,.75,1.0))->pd.DataFrame:
    """Empirical risk-coverage curve sorted by *early* validation diagnostic.

    Rates are retrospective summaries on scored profiles; model selection and
    rank can be computed without future measured values.
    """
    ch=scores.loc[scores.is_early_selected].copy()
    ch=ch.loc[np.isfinite(ch.early_cv_rmse_pp)].sort_values(['early_cv_rmse_pp','global_profile_id'])
    if ch.empty:return pd.DataFrame()
    rows=[]
    for q in accept_fractions:
        if not 0<q<=1:raise ValueError('Accept fraction must lie in (0,1]')
        n=max(1,int(np.floor(len(ch)*q)))
        sub=ch.iloc[:n]
        rows.append({'fraction_accepted':float(q),'n_issued':n,
                     'rmse_pp':float(sub.future_rmse_pp.mean()),
                     'mae_pp':float(sub.future_mae_pp.mean()),
                     'selection_signal':'within_prefix_cv_rmse_pp'})
    return pd.DataFrame(rows)


def verify_fixed_source_data(obs:pd.DataFrame,meta:pd.DataFrame)->dict:
    """Integrity summary; do not silently hide source mismatches."""
    cts=meta.cohort.value_counts().to_dict()
    return {'profiles':int(meta.global_profile_id.nunique()),
            'observations':int(len(obs)),
            'cohorts':{str(k):int(v) for k,v in cts.items()},
            'unique_source_keys':int(obs.source_point_key.nunique()),
            'observations_linked_to_metadata':bool(set(obs.global_profile_id).issubset(set(meta.global_profile_id))),
            'source_c_discrepancy':'Published 271 IVR profiles versus 272 source-export IDs; unresolved'}


def doi_cluster_bootstrap_choice_minus_weibull(scores:pd.DataFrame,
                                               n_boot:int=2000,seed:int=24)->dict:
    """Paired C-only DOI-cluster bootstrap; negative favors early CV selection.

    Profiles from the same DOI are correlated; resample the paper labels, not
    rows. A confidence interval crossing zero means no established advantage.
    Only C has DOI-backed study mapping in the current export.
    """
    if n_boot<100:raise ValueError('n_boot should be at least 100')
    c=scores.loc[scores.cohort.eq('C') & scores.verified_source_group.notna()].copy()
    cv=c.loc[c.is_early_selected,['global_profile_id','verified_source_group','future_rmse_pp']].rename(columns={'future_rmse_pp':'chosen_rmse'})
    ww=c.loc[c.model.eq('weibull'),['global_profile_id','future_rmse_pp']].rename(columns={'future_rmse_pp':'weibull_rmse'})
    pairs=cv.merge(ww,on='global_profile_id',validate='one_to_one')
    if len(pairs)==0:return {'available':False,'reason':'No DOI-linked paired profiles'}
    pairs['diff']=pairs.chosen_rmse-pairs.weibull_rmse
    group_map={g:df['diff'].to_numpy(float) for g,df in pairs.groupby('verified_source_group')}
    groups=list(sorted(group_map))
    if len(groups)<5:return {'available':False,'reason':'Fewer than five DOI-linked source groups'}
    rng=np.random.default_rng(seed)
    vals=np.empty(n_boot,dtype=float)
    for k in range(n_boot):
        sampled=rng.integers(0,len(groups),size=len(groups))
        vals[k]=np.mean(np.concatenate([group_map[groups[i]] for i in sampled]))
    return {'available':True,'source':'DOI-cluster bootstrap C only',
            'n_profiles':len(pairs),'n_studies':len(groups),'n_boot':n_boot,
            'mean_difference_pp':float(pairs['diff'].mean()),
            'ci95_lower_pp':float(np.quantile(vals,.025)),
            'ci95_upper_pp':float(np.quantile(vals,.975)),
            'conclusion':'No statistically clear advantage' if np.quantile(vals,.025)<=0<=np.quantile(vals,.975) else 'Interval excludes zero; still an internal historical comparison'}

