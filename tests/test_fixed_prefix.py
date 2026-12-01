"""V3 tests for non-leaking fixed-count early evidence and grouped scoring."""
from pathlib import Path
import numpy as np
import pandas as pd
import pytest
from simulator.fixed_prefix import (
    FixedCountProtocol, split_on_declared_count, scoreable_later_rows,
    choose_model_early, run_fixed_prefix_audit, paper_key,
    leave_doi_out_calibration, calibration_margin_for_target,selected_model_risk,
    verify_fixed_source_data
)
from simulator.engine import fit_models
from simulator.trace3_core import MODELS,predict,fit

ROOT=Path(__file__).resolve().parents[1]
DATA=ROOT/'data'

@pytest.fixture(scope='module')
def archive():
    return (pd.read_csv(DATA/'unified_release_observations_with_flags.csv'),
            pd.read_csv(DATA/'unified_profile_metadata.csv'))


def fake_profile(n=11):
    t=np.arange(n,dtype=float)
    y=100*(1-np.exp(-t/7))
    return pd.DataFrame({'global_profile_id':['X_1']*n,'time_h':t,
                         'release_percent':y,'any_point_quality_flag':[False]*n})


def test_policy_rejects_invalid_early_count():
    with pytest.raises(ValueError):FixedCountProtocol(k_early=7)


def test_fixed_prefix_number_exact():
    res=split_on_declared_count(fake_profile(),FixedCountProtocol(k_early=8))
    assert len(res['early'])==8 and len(res['later'])==3


def test_prefix_eligibility_invariant_to_future_release_mutations():
    p=fake_profile()
    q=p.copy();q.loc[q.index>=8,'release_percent']=[1e4,-99,74]
    policy=FixedCountProtocol(k_early=8)
    a=split_on_declared_count(p,policy)
    b=split_on_declared_count(q,policy)
    assert a['eligible']==b['eligible']
    assert a['reason']==b['reason']
    pd.testing.assert_frame_equal(a['early'],b['early'])
    fa,fb=fit_models(a['early']),fit_models(b['early'])
    assert choose_model_early(fa)==choose_model_early(fb)
    for xa,xb in zip(fa.parameters,fb.parameters):
        assert np.allclose(xa,xb)


def test_future_flag_does_not_prevent_early_issue():
    p=fake_profile();a=split_on_declared_count(p,FixedCountProtocol())
    p.loc[10,'any_point_quality_flag']=True
    b=split_on_declared_count(p,FixedCountProtocol())
    assert a['eligible'] and b['eligible']
    assert len(scoreable_later_rows(b['later']))==2


def test_early_flag_rejects():
    p=fake_profile();p.loc[3,'any_point_quality_flag']=True
    assert not split_on_declared_count(p,FixedCountProtocol())['eligible']


def test_nonmonotone_early_rejects():
    p=fake_profile();p.loc[3,'release_percent']=-1
    assert not split_on_declared_count(p,FixedCountProtocol())['eligible']


def test_future_bad_values_excluded_only_when_scoring():
    p=fake_profile();p.loc[9,'release_percent']=200
    q=split_on_declared_count(p,FixedCountProtocol())
    assert q['eligible'] and len(scoreable_later_rows(q['later']))==2


def test_no_future_rows_can_still_be_prefix_eligible():
    p=fake_profile(8)
    q=split_on_declared_count(p,FixedCountProtocol())
    assert q['eligible'] and q['later'].empty


def test_paper_key_requires_verified_C_doi():
    assert paper_key({'cohort':'C','study_doi':'10.1234/ABC'})=='C|doi:10.1234/abc'
    assert paper_key({'cohort':'A','study_doi':'10.1234/ABC'}) is None
    assert paper_key({'cohort':'C','study_doi':np.nan}) is None


def test_archive_counts_and_integrity(archive):
    o,m=archive
    ans=verify_fixed_source_data(o,m)
    assert ans['profiles']==372 and ans['observations']==4884
    assert ans['unique_source_keys']==4884
    assert ans['cohorts']=={'C':272,'B':60,'A':40}
    assert ans['observations_linked_to_metadata']


def test_all_model_outputs_monotone_and_bounded():
    times=np.linspace(0,80,100)
    params={'first_order':(22,), 'weibull':(22,1.5),'sphere':(22,)}
    for model in MODELS:
        y=predict(model,times,params[model]);assert np.all((y>=0)&(y<=1))
        assert np.all(np.diff(y)>=-1e-12)


def test_weibull_beta_one_nesting():
    t=np.linspace(0,100,51)
    assert np.max(abs(predict('weibull',t,[13,1])-predict('first_order',t,[13])))<1e-12


def test_fitted_prediction_round_trip():
    p=fake_profile(8)
    x=fit('first_order',p.time_h.to_numpy(),p.release_percent.to_numpy()/100)
    assert x.status=='success'
    assert np.max(abs(predict('first_order',p.time_h.to_numpy(),x.params)*100-p.release_percent.to_numpy()))<.01


def test_complete_fixed_audit_and_no_absent_models(archive):
    o,m=archive
    scores,audit=run_fixed_prefix_audit(o,m,FixedCountProtocol())
    assert len(audit)==372
    assert scores.global_profile_id.nunique()==int(audit.evaluated.sum())
    assert all(scores.groupby('global_profile_id').model.nunique()==3)
    assert all(audit.loc[~audit.eligible_from_prefix,'evaluated']==False)
    assert all(audit.loc[audit.evaluated,'eligible_from_prefix'])


def test_c_paper_loo_excludes_heldout_study(archive):
    o,m=archive
    scores,_=run_fixed_prefix_audit(o,m)
    loo,summary=leave_doi_out_calibration(scores)
    assert not loo.empty
    for rr in loo.itertuples(index=False):
        bygroup=(scores.loc[scores.cohort.eq('C')&scores.model.eq(rr.model)]
                 .groupby('verified_source_group').future_max_abs_error_pp.max())
        expect=bygroup.drop(rr.left_out_group)
        assert len(expect)==rr.calibration_groups
        # independent order-statistic computation
        k=min(len(expect),int(np.ceil((len(expect)+1)*.80)))
        assert np.isclose(float(np.sort(expect.to_numpy())[k-1]),rr.calibrated_half_width_pp)
    assert summary.coverage.between(0,1).all()


def test_uploaded_margin_different_from_heldout_source(archive):
    o,m=archive
    scores,_=run_fixed_prefix_audit(o,m)
    c=scores[(scores.cohort=='C')&(scores.model=='weibull')]
    group=str(c.verified_source_group.dropna().iloc[0])
    ans=calibration_margin_for_target(scores,'weibull',excluded_group=group)
    assert ans['available'] and ans['excluded_target_group']==group
    assert ans['source_groups']<c.verified_source_group.nunique()


def test_prefix_reliability_uses_only_early_CV_as_ranking(archive):
    o,m=archive
    scores,_=run_fixed_prefix_audit(o,m)
    risk=selected_model_risk(scores)
    assert risk.n_issued.is_monotonic_increasing
    assert risk.n_issued.iloc[-1]==scores.global_profile_id.nunique()
    assert risk['selection_signal'].eq('within_prefix_cv_rmse_pp').all()


def test_future_values_affect_scores_not_model_eligibility(archive):
    o,m=archive
    baseline=run_fixed_prefix_audit(o,m,max_profiles=36)[1]
    perturbed=o.copy()
    for pid in baseline.global_profile_id.tolist():
        ids=perturbed.loc[perturbed.global_profile_id.eq(pid)].sort_values('time_h',kind='stable').index
        if len(ids)>8:perturbed.loc[ids[8:],'release_percent']=1.0
    mutated=run_fixed_prefix_audit(perturbed,m,max_profiles=36)[1]
    pd.testing.assert_series_equal(baseline.eligible_from_prefix,mutated.eligible_from_prefix)
    pd.testing.assert_series_equal(baseline.early_choice,mutated.early_choice)


def test_paper_cluster_bootstrap_deterministic(archive):
    from simulator.fixed_prefix import doi_cluster_bootstrap_choice_minus_weibull
    o,m=archive
    sc,_=run_fixed_prefix_audit(o,m)
    a=doi_cluster_bootstrap_choice_minus_weibull(sc,n_boot=150,seed=42)
    b=doi_cluster_bootstrap_choice_minus_weibull(sc,n_boot=150,seed=42)
    assert a==b
    assert a['n_studies']>=5
    assert a['ci95_lower_pp']<=a['ci95_upper_pp']

