import json
from pathlib import Path
import numpy as np
import pandas as pd
import pytest

from simulator.trace3_core import predict
from simulator.engine import fit_models
from simulator.evaluation import (
    ReplayPolicy, provisional_study_group, prefix_screen, eligible_prefix_replay_profiles,
    replay_prefix_only, run_research_backtest, order_statistic_margin,
    group_error_table, leave_group_out_envelope, historical_margin,
    evidence_with_error_envelope
)
from simulator.reporting import export_payload,to_json,offline_html_report

HERE=Path(__file__).resolve().parents[1]

@pytest.fixture(scope='module')
def research():
    m=pd.read_csv(HERE/'data/unified_profile_metadata.csv')
    o=pd.read_csv(HERE/'data/unified_release_observations_with_flags.csv')
    return m,o


def example_profile():
    t=np.arange(0,22,dtype=float)
    y=np.array(100*predict('weibull',t,(17.,1.5)))
    return pd.DataFrame({'global_profile_id':['Z1']*len(t),'time_h':t,'release_percent':y,
                         'any_point_quality_flag':[False]*len(t)})


def test_actual_data_counts(research):
    m,o=research
    assert len(m)==372 and m.global_profile_id.nunique()==372
    assert len(o)==4884 and o.global_profile_id.nunique()==372
    assert o.source_point_key.is_unique


def test_source_group_reference_reuse():
    assert provisional_study_group({'cohort':'B','source_study_ref':'Reference 16 (ISTPPLG4)'})==\
           provisional_study_group({'cohort':'B','source_study_ref':'Reference 16 (ISTPPLG6)'})
    assert provisional_study_group({'cohort':'A','source_study_ref':'[47]'}) !=\
           provisional_study_group({'cohort':'B','source_study_ref':'Reference 47'})


def test_policy_bad_range():
    with pytest.raises(ValueError):ReplayPolicy(train_fraction=.2)
    with pytest.raises(ValueError):ReplayPolicy(min_early_points=3)


def test_prefix_is_eligible():
    a=prefix_screen(example_profile(),ReplayPolicy())
    assert a['eligible'] and len(a['future'])>=2
    assert len(a['early'])>=8


def test_future_modification_does_not_change_eligibility_or_fit():
    d=example_profile()
    a=prefix_screen(d,ReplayPolicy())
    other=d.copy()
    k=a['n_early']
    other.loc[k:,'release_percent']=101
    other.loc[k:,'any_point_quality_flag']=True
    b=prefix_screen(other,ReplayPolicy())
    assert a['eligible']==b['eligible']
    assert a['early'][['time_h','release_percent']].equals(b['early'][['time_h','release_percent']])
    xa=fit_models(a['early']);xb=fit_models(b['early'])
    assert np.allclose(xa.train_rmse_pp,xb.train_rmse_pp)
    assert xa.parameters.to_list()==xb.parameters.to_list()


def test_prefix_flags_rejected():
    d=example_profile()
    d.loc[3,'any_point_quality_flag']=True
    assert not prefix_screen(d,ReplayPolicy())['eligible']


def test_future_invalid_only_affects_evaluation_truth():
    d=example_profile()
    a=prefix_screen(d,ReplayPolicy())
    later_idx=a['n_early']
    d.loc[later_idx,'any_point_quality_flag']=True
    b=prefix_screen(d,ReplayPolicy())
    assert b['eligible']
    from simulator.evaluation import _future_truth
    assert len(_future_truth(b['future']))==len(b['future'])-1


def test_group_order_statistic():
    vals=np.arange(1,11,dtype=float)
    assert order_statistic_margin(vals,.8)==9  # ceil((10+1)*.8)=9
    with pytest.raises(ValueError):order_statistic_margin([],.8)


def test_calibration_excludes_current_group():
    z=pd.DataFrame({'model':['weibull']*9,'provisional_study_group':list('ABCDEFGHI'),
                    'max_future_absolute_error_pp':[1,2,3,4,5,6,7,8,500],
                    'global_profile_id':list('ABCDEFGHI')})
    rows,summary=leave_group_out_envelope(z,.8)
    assert len(rows)==9 and len(summary)==1
    row=rows[rows.provisional_study_group=='I'].iloc[0]
    assert row.calibrated_margin_pp<500  # the group itself never calibrates its own band
    assert not row.entire_group_covered


def test_invalid_margin_abstains():
    e=example_profile().iloc[:14][['time_h','release_percent']]
    f=fit_models(e)
    d=evidence_with_error_envelope(e,f,'weibull',90,45,None)
    assert d['decision']=='insufficient_evidence'


def test_observed_threshold_not_misreported_as_future():
    e=example_profile().iloc[:20][['time_h','release_percent']]
    f=fit_models(e)
    d=evidence_with_error_envelope(e,f,'weibull',50,60,3.0)
    assert d['decision']=='already_observed_bracketed'


def test_real_prefix_replay_and_rows(research):
    m,o=research
    ids=eligible_prefix_replay_profiles(o,.70)
    assert len(ids)>50
    early,future,info=replay_prefix_only(o,ids[0],.70)
    assert len(early)>=8
    assert early.time_h.max()<future.time_h.min()
    assert info['n_future_scored']<=info['n_future_raw']


def test_small_historical_benchmark_no_crash(research):
    m,o=research
    scored,audit=run_research_backtest(o,m,ReplayPolicy(),max_profiles=50)
    assert len(audit)==50
    assert len(scored)>0
    assert scored.model.nunique()==3
    assert audit.prefix_eligible.sum()==11
    assert audit.evaluated.sum()==11


def test_real_benchmark_matches_reference_file(research):
    m,o=research
    sc,au=run_research_backtest(o,m,ReplayPolicy())
    summary=json.loads((HERE/'examples/research_summary.json').read_text())
    assert summary['profiles_total']==len(au)==372
    assert summary['prefix_eligible']==int(au.prefix_eligible.sum())==89
    assert summary['future_evaluable']==int(au.evaluated.sum())==85
    b=sc.groupby('model').withheld_rmse_pp.mean()
    for row in summary['models']:
        assert b[row['model']]==pytest.approx(row['mean_rmse_pp'],abs=1e-5)

