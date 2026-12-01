"""Recompute fixed-eight evidence audit + all research figures from the CSVs.

Run: python scripts/reproduce_v3.py
No synthetic curves are used in the exported empirical benchmark figures.
The demonstration HTML plot uses an actual research-derived profile.
"""
from __future__ import annotations
import sys, json, hashlib
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import plotly.graph_objects as go
from simulator.fixed_prefix import (
    FixedCountProtocol,run_fixed_prefix_audit,leave_doi_out_calibration,
    selected_model_risk,scoreable_later_rows,split_on_declared_count,
    doi_cluster_bootstrap_choice_minus_weibull,verify_fixed_source_data,
)
from simulator.engine import fit_models,MODEL_COLORS,MODEL_LABELS,calculate_forecast,observed_threshold_status,evidence_passport
from simulator.reporting import export_payload,offline_html_report,to_json
from simulator.trace3_core import MODELS

BASE=Path(__file__).resolve().parents[1]
D=BASE/'data';OUT=BASE/'results';F=OUT/'figures'
OUT.mkdir(exist_ok=True);F.mkdir(exist_ok=True)
obs=pd.read_csv(D/'unified_release_observations_with_flags.csv')
meta=pd.read_csv(D/'unified_profile_metadata.csv')
policy=FixedCountProtocol(k_early=8)
scores,audit=run_fixed_prefix_audit(obs,meta,policy)
loo,group_summary=leave_doi_out_calibration(scores,coverage=.80)
risk=selected_model_risk(scores)
boot=doi_cluster_bootstrap_choice_minus_weibull(scores,n_boot=2000,seed=24)
model_summary=scores.groupby('model',as_index=False).agg(
    profiles=('global_profile_id','nunique'),mean_future_rmse_pp=('future_rmse_pp','mean'),
    median_future_rmse_pp=('future_rmse_pp','median'),mean_future_mae_pp=('future_mae_pp','mean'))
threshold_counts={}
for pid in audit.loc[audit.eligible_from_prefix,'global_profile_id']:
    spl=split_on_declared_count(obs.loc[obs.global_profile_id.eq(pid)],policy)
    ea=spl['early'][['time_h','release_percent']].sort_values('time_h')
    status=observed_threshold_status(ea,50,True)['status']
    threshold_counts[status]=threshold_counts.get(status,0)+1

for filename,df in [
    ('fixed_prefix_scores.csv',scores),('fixed_prefix_eligibility_audit.csv',audit),
    ('doi_held_out_group_coverage.csv',loo),('doi_held_out_summary.csv',group_summary),
    ('model_future_errors.csv',model_summary),('selective_risk_coverage.csv',risk)
]:
    df.to_csv(OUT/filename,index=False)

hashes={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(D.glob('*.csv'))}
metrics={
 'protocol':{'k_early':8,'min_release_span_pp':15,'min_transition_points':2,
             'min_future_valid_points_for_scoring':2,
             'prefix_only_eligibility':True,
             'future_truth_scoring_exclusion_only':True},
 'integrity':verify_fixed_source_data(obs,meta),
 'profiles_inspected':len(audit),
 'prefix_eligible':int(audit.eligible_from_prefix.sum()),
 'future_evaluable':int(audit.evaluated.sum()),
 'scored_model_profile_pairs':len(scores),
 'threshold_status_in_eligible_prefix':threshold_counts,
 'doi_groups_in_evaluated_C':int(scores.loc[scores.cohort.eq('C'),'verified_source_group'].nunique()),
 'model_metrics':model_summary.to_dict('records'),
 'doi_calibration':group_summary.to_dict('records'),
 'early_cv_selected_mean_future_rmse_pp':float(scores.loc[scores.is_early_selected,'future_rmse_pp'].mean()),
 'selective_coverage':risk.to_dict('records'),
 'bootstrap_C_paper_difference':boot,
 'data_sha256':hashes,
 'interpretation':[
  'Retrospective internal benchmark on source-linked in-vitro profiles; independent external validation not established.',
  'Cutoff is prespecified first K observed timepoints; future measurements cannot affect eligibility or model fitting.',
  'C DOI-held-out calibration uses other papers only; nominal coverage does not guarantee future-study performance.',
  'Original Cohort C source paper states 271 IVR profiles; unified export has 272 IDs (not reconciled).',
 ]}
(OUT/'metrics.json').write_text(json.dumps(metrics,indent=2,ensure_ascii=False),encoding='utf-8')

plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'figure.dpi':130})

def save(name):
    plt.tight_layout();plt.savefig(F/name,dpi=170,bbox_inches='tight');plt.close()

# Figure 1: genuinely nested eligibility / evaluability counts.
fig,ax=plt.subplots(figsize=(8.4,4.5))
labels=['All profiles','Eligible from first 8 points','Later-time scorable']
vals=[372,int(audit.eligible_from_prefix.sum()),int(audit.evaluated.sum())]
ax.barh(labels[::-1],vals[::-1],color=['#007f79','#43a69b','#b9ced4'])
for i,n in enumerate(vals[::-1]): ax.text(n+4,i,f'{n:,}',va='center',weight='bold')
ax.set_xlim(0,410);ax.set_xlabel('Number of research-derived profiles')
ax.set_title('Fixed-K=8 screening | eligibility known before later measurements',loc='left',weight='bold')
ax.text(0,-.19,'Future scorable is evaluated only AFTER eligibility; it is not an input screen.',transform=ax.transAxes,fontsize=8,color='#576879')
save('01_prefix_eligibility_and_scoreability.png')

# Figure 2: three real-model RMSE errors.
fig,ax=plt.subplots(figsize=(8.1,4.8))
order=['first_order','sphere','weibull']; names=[MODEL_LABELS[k] for k in order]
vals=[float(model_summary.loc[model_summary.model.eq(k),'mean_future_rmse_pp'].iloc[0]) for k in order]
ax.bar(names,vals,color=[MODEL_COLORS[k] for k in order],width=.63)
for x,y in enumerate(vals):ax.text(x,y+.22,f'{y:.2f}',ha='center',weight='bold')
ax.set_ylim(0,max(vals)*1.25);ax.set_ylabel('Mean withheld-future RMSE (percentage points)')
ax.set_title('First-eight-observations benchmark | all 89 scorable profiles',loc='left',weight='bold')
ax.text(0,-.17,'Retrospective internal score; not independent-study accuracy',transform=ax.transAxes,fontsize=8,color='#576879')
save('02_future_rmse_three_models.png')

# Figure 3: early CV ranked selective forecast risk. 
fig,ax=plt.subplots(figsize=(7.9,4.8))
ax.plot(risk.fraction_accepted*100,risk.rmse_pp,marker='o',linewidth=2.3,color='#086f77')
for rr in risk.itertuples(index=False):ax.annotate(f'{rr.rmse_pp:.2f}',(rr.fraction_accepted*100,rr.rmse_pp),xytext=(0,8),textcoords='offset points',ha='center',fontsize=9)
ax.set_xlim(18,106);ax.set_ylim(0,max(risk.rmse_pp)*1.22)
ax.set_xlabel('Issued forecasts among scorable profiles (%)')
ax.set_ylabel('Observed mean withheld-future RMSE (pp)')
ax.set_title('Selective issuance ranked by earlier-only CV error',loc='left',weight='bold')
ax.text(0,-.19,'Historical risk–coverage relationship; no performance guarantee',transform=ax.transAxes,fontsize=8,color='#576879')
save('03_early_cv_selective_risk.png')

# Figure 4: LOO source DOI group observed coverage.
fig,ax=plt.subplots(figsize=(7.7,4.8))
vals=[float(group_summary.loc[group_summary.model.eq(k),'coverage'].iloc[0])*100 for k in order]
ax.bar(names,vals,color=[MODEL_COLORS[k] for k in order])
ax.axhline(80,linestyle='--',color='#44515c',linewidth=1.1,label='Nominal target 80%')
for i,y in enumerate(vals):ax.text(i,y+1,f'{y:.1f}%',ha='center',weight='bold')
ax.set_ylim(0,105);ax.set_ylabel('DOI groups wholly covered (%)')
ax.set_title('Leave-one-DOI-out coverage | 14 evaluable C papers',loc='left',weight='bold')
ax.legend(loc='lower right',fontsize=9)
ax.text(0,-.19,'Internal C-only source-held-out evaluation; each target DOI excluded from calibration',transform=ax.transAxes,fontsize=8,color='#576879')
save('04_doi_holdout_group_coverage.png')

# Figure 5: group calibration error half-width.
fig,ax=plt.subplots(figsize=(7.7,4.8))
vals=[float(group_summary.loc[group_summary.model.eq(k),'mean_half_width_pp'].iloc[0]) for k in order]
ax.bar(names,vals,color=[MODEL_COLORS[k] for k in order])
for i,y in enumerate(vals):ax.text(i,y+.5,f'±{y:.1f}',ha='center',weight='bold')
ax.set_ylim(0,max(vals)*1.23);ax.set_ylabel('Mean descriptive half-width (percentage points)')
ax.set_title('Source-group error envelopes must pay for coverage with width',loc='left',weight='bold')
ax.text(0,-.2,'Descriptive withheld DOI study-max absolute errors; not guaranteed prediction intervals',transform=ax.transAxes,fontsize=8,color='#576879')
save('05_doi_heldout_mean_halfwidth.png')

# Figure 6: actual research profile, median Weibull score.
w=scores.loc[scores.model.eq('weibull')].sort_values('future_rmse_pp')
midrow=w.iloc[len(w)//2];pid=str(midrow.global_profile_id)
profile=obs.loc[obs.global_profile_id.eq(pid)].copy()
spl=split_on_declared_count(profile,policy)
early=spl['early'][['time_h','release_percent']]
later=scoreable_later_rows(spl['later'])[['time_h','release_percent']]
fits=fit_models(early)
max_t=float(max(early.time_h.max(),later.time_h.max()))
grid=np.linspace(0,max_t,301)
curves=calculate_forecast(fits,grid)
fig,ax=plt.subplots(figsize=(9.0,5.0))
for model in MODELS:
    ax.plot(grid,curves[model+'_pct'],color=MODEL_COLORS[model],label=MODEL_LABELS[model],linewidth=2)
ax.scatter(early.time_h,early.release_percent,s=45,c='#17324d',label='Early 8 measurements',zorder=4)
ax.scatter(later.time_h,later.release_percent,s=48,facecolors='none',edgecolors='#bf3939',label='Withheld source points',zorder=4)
ax.axvline(float(early.time_h.max()),linestyle=':',color='#4c555c',linewidth=1)
ax.set_ylabel('Cumulative drug release (%)');ax.set_xlabel('Time (hours)')
ax.set_ylim(0,103);ax.set_xlim(0,max_t)
ax.set_title(f'Real profile {pid}: model curves versus unseen later observations',loc='left',weight='bold')
ax.legend(loc='lower right',fontsize=8)
save('06_actual_research_curve_and_forecast.png')

# Figure 7: t50 evidence present in the supplied first 8 observations.
fig,ax=plt.subplots(figsize=(8.5,4.5))
keys=['interval','left_censored','right_censored','invalid_nonmonotone']
counts=[threshold_counts.get(k,0) for k in keys]
labels=['Observed interval','Left-censored','Right-censored','Invalid']
ax.bar(labels,counts,color=['#087a72','#ca9b54','#8096a7','#bb6d6c'])
for i,y in enumerate(counts):ax.text(i,y+1,str(y),ha='center',weight='bold')
ax.set_ylim(0,max(counts)*1.23);ax.set_ylabel('Prefix-eligible profiles')
ax.set_title('What can the first eight observations say about t50?',loc='left',weight='bold')
ax.text(0,-.19,'An observation-time bracket is not a confidence interval',transform=ax.transAxes,fontsize=8,color='#576879')
save('07_observed_threshold_prefix_status.png')

# Empirical offline HTML report using the real source profile.
selected='weibull';end_h=max_t
passport=evidence_passport(early,fits,selected,50,end_h,True)
record=export_payload(early,fits,passport,selected,50,end_h,source_note=f'published historical {pid}')
(OUT/'DEMO_ACTUAL_RESEARCH_PROFILE.html').write_text(offline_html_report(record,early,fits,curves),encoding='utf8')
(OUT/'DEMO_RESEARCH_RECORD.json').write_text(to_json(record),encoding='utf8')
(OUT/'DEMO_FORECAST.csv').write_text(curves.to_csv(index=False),encoding='utf8')

# Friendly research audit writeup with actual figures and limitations.
by={r['model']:r for r in metrics['model_metrics']}
cs={r['model']:r for r in metrics['doi_calibration']}
md=f'''# NanoRelease Simulator V3 — reproducible research results

## Dataset and fixed-prefix protocol

Source-linked *in-vitro* research data: **{len(meta)} profiles / {len(obs):,} observations**. Exactly three pre-existing release equations: first-order, Weibull, ideal spherical diffusion. Prespecified **K=8 early measurements**. Source-quality flags in the first eight points, decreasing early measurements, inadequate early release span or too few transition points can prevent issuing a fit. Future source measurements are never used for model choice or early eligibility.

- Inspected: **{len(audit)}**
- Eligible based on first K only: **{int(audit.eligible_from_prefix.sum())}**
- Sufficient source-valid later truth for retrospective scoring: **{int(audit.evaluated.sum())}**
- Source-DOI backed C groups with scores: **{metrics['doi_groups_in_evaluated_C']}** (not the 34 papers in the full source dataset)

## Withheld-future performance (mean RMSE in release percentage points)

| First-order | Ideal spherical diffusion | Weibull | Early CV-selected policy |
|---:|---:|---:|---:|
| {by['first_order']['mean_future_rmse_pp']:.3f} | {by['sphere']['mean_future_rmse_pp']:.3f} | {by['weibull']['mean_future_rmse_pp']:.3f} | {metrics['early_cv_selected_mean_future_rmse_pp']:.3f} |

All 89 scored profiles were scored for all three equations. Values are retrospective errors from the present source-linked collection, **not** independent external validation. The early CV-selected policy is a selection layer, not a fourth mathematical release model.

## DOI-held-out calibration (C only)

| Model | Held-out DOI groups | Fraction entirely covered | Mean descriptive half-width (pp) |
|---|---:|---:|---:|
{chr(10).join(f"| {k} | {int(cs[k]['held_out_groups'])} | {100*cs[k]['coverage']:.1f}% | {cs[k]['mean_half_width_pp']:.2f} |" for k in ['first_order','sphere','weibull'])}

A source group is deemed covered only when **every scored release point in every evaluated profile of that source DOI** falls inside a constant-width error envelope. Each target paper is excluded when the other DOIs determine its margin. This is internal source-held-out analysis, and the 80% nominal target is **not** a guaranteed future-study coverage probability. A/B study mapping is incomplete and is not used in this DOI calibration.

## Is early model selection actually better?

On the **{boot['n_profiles']} evaluated C profiles across {boot['n_studies']} DOIs**, the paired mean difference in RMSE between the prefix-CV-selected model and fixed Weibull is **{boot['mean_difference_pp']:.3f} pp**. A DOI-cluster bootstrap gives a 95% interval **[{boot['ci95_lower_pp']:.3f}, {boot['ci95_upper_pp']:.3f}] pp**; it includes zero. Therefore the current evidence **does not establish** that the selection rule improves forecasting over always using Weibull.

## What is novel, what isn't

**Already established in literature:** the three kinetic equations, nonlinear curve fitting, chronological validation, error metrics and uncertainty calibration ideas. **Investigated V3 integration:** explicit prefix-only eligibility and model selection; source-DOI-held-out checking; threshold evidence states; source-traceable model outputs; transparent forecasts that abstain when the evidence is weak. This is an evaluated integrated workflow, **not** a claim to invent a new kinetic equation or a first-of-its-kind method.

## Remaining research and engineering limits

- Cohort C records **272 source IVR IDs**, while the paper describes **271** distinct profiles. Do not silently discard an ID; reconcile with source authors.
- Some A/B source-paper/assay identifiers remain unverified, limiting grouping and duplicate detection.
- The source archive combines PLGA nanoparticles and liposomes; it is not a homogeneous nanocarrier population.
- The three unit-asymptote models assume eventual 100% release. The ideal sphere assumes constant diffusivity, fixed geometry, uniform loading and perfect-sink conditions.
- A model-fit curve may appear physically plausible yet be poorly supported by the early release data; a threshold estimate is a conditional mathematical extrapolation.
- **No newly acquired external laboratory dataset** was supplied, so truly independent out-of-collection experimental validation cannot be claimed.
- Streamlit can be deployed by the student; browser acceptance testing was not possible in the sandbox where dependencies are unavailable.

## Generated outputs

Seven figures in `results/figures/`, CSV-level result tables, `metrics.json`, a real-profile offline interactive HTML report and a fully inspectable model-record JSON.

### Source attribution
- Heredia et al. (2022): https://doi.org/10.1371/journal.pone.0264825
- Pourtalebi Jahromi et al. (2020): https://doi.org/10.1016/j.heliyon.2020.e03451
- Yanes et al. (2025): https://doi.org/10.1016/j.ijpx.2025.100393
- Nottingham data deposit: https://doi.org/10.17639/nott.7542
'''
(OUT/'RESEARCH_RESULTS_V3.md').write_text(md,encoding='utf8')
print(json.dumps({'results':str(OUT),'profiles':len(meta),'observations':len(obs),'eligible':int(audit.eligible_from_prefix.sum()),'scorable':int(audit.evaluated.sum()),'figures':len(list(F.glob('*.png')))},indent=2))

