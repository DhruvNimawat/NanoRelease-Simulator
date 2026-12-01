"""Regenerate the NanoRelease V3 fixed-K PRJ evaluation outputs from source CSVs.

Usage (repository root):
    python scripts/build_prj1_validation.py --k 8 --output-dir outputs/prj1_k8

No synthetic profile values, external validation, or model recalibration.
Output is descriptive of the repository's historical archive.
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import sys

# Keep repository modules importable with `python scripts/build_prj1_validation.py`.
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0,str(ROOT))

import numpy as np
import pandas as pd
from simulator.fixed_prefix import (
    FixedCountProtocol, run_fixed_prefix_audit, leave_doi_out_calibration,
    selected_model_risk, verify_fixed_source_data,
    doi_cluster_bootstrap_choice_minus_weibull,
)


def native(value):
    if isinstance(value, dict):
        return {str(k): native(v) for k, v in value.items()}
    if isinstance(value, list):
        return [native(v) for v in value]
    if isinstance(value, np.generic):
        return native(value.item())
    if isinstance(value, float) and not np.isfinite(value):
        return None
    return value


def build_report(observations, metadata, k=8, bootstrap_repeats=2000):
    policy=FixedCountProtocol(k_early=k)
    scores,audit=run_fixed_prefix_audit(observations, metadata, policy)
    by_doi,doi_summary=leave_doi_out_calibration(scores,coverage=.80) if len(scores) else (pd.DataFrame(),pd.DataFrame())
    risk=selected_model_risk(scores) if len(scores) else pd.DataFrame()
    bootstrap=(doi_cluster_bootstrap_choice_minus_weibull(scores,n_boot=bootstrap_repeats,seed=24)
               if len(scores) else {"available":False,"reason":"No scorable profiles"})
    by_model=(scores.groupby("model",as_index=False).agg(
        n_profiles=("global_profile_id","nunique"),
        mean_future_rmse_pp=("future_rmse_pp","mean"),
        median_future_rmse_pp=("future_rmse_pp","median"),
        mean_future_mae_pp=("future_mae_pp","mean"),
    ) if len(scores) else pd.DataFrame())
    result={
        "protocol":"V3 fixed count, chronologically first K available measurements",
        "k_early":int(k),
        "min_future_points_for_audit":int(policy.min_future_points),
        "internal_historical_only":True,
        "independent_external_validation":False,
        "source_integrity":verify_fixed_source_data(observations,metadata),
        "n_prefix_eligible":int(audit.eligible_from_prefix.sum()),
        "n_scorable_profiles":int(audit.evaluated.sum()),
        "n_future_excluded_for_scoring":int((audit.future_rows_total-audit.future_rows_scoreable).clip(lower=0).loc[audit.eligible_from_prefix].sum()),
        "reason_counts":audit.reason.value_counts().to_dict(),
        "models":by_model.to_dict("records"),
        "doi_held_out_summary":doi_summary.to_dict("records"),
        "paired_early_choice_minus_weibull_C_DOI_bootstrap":bootstrap,
        "limitations":[
            "This is a retrospective internal evaluation; source archive informed development.",
            "Early selection uses only the first K points; later values are used for retrospective scoring.",
            "DOI-held-out calibration is restricted to verified Cohort C DOI groups.",
            "A/B verified source-study grouping remains incomplete.",
            "The reported +/-10% model-parameter scenarios are not calibrated uncertainty intervals.",
            "The Cohort C publication/import 271-versus-272 profile discrepancy is unresolved.",
            "No prospective or independent-new-study generalization claim is supported."
        ]
    }
    return native(result),scores,audit,by_doi,risk


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--k",type=int,default=8)
    p.add_argument("--bootstrap-repeats",type=int,default=2000)
    p.add_argument("--output-dir",type=Path,default=Path("outputs/prj1_k8"))
    args=p.parse_args()
    root=Path(__file__).resolve().parents[1]
    observations=pd.read_csv(root/"data/unified_release_observations_with_flags.csv")
    metadata=pd.read_csv(root/"data/unified_profile_metadata.csv")
    report,scores,audit,by_doi,risk=build_report(
        observations,metadata,args.k,args.bootstrap_repeats)
    args.output_dir.mkdir(parents=True,exist_ok=True)
    (args.output_dir/"validation_summary.json").write_text(
        json.dumps(report,indent=2,ensure_ascii=False,allow_nan=False)+"\n",encoding="utf-8")
    for filename,df in (
        ("per_model_withheld_scores.csv",scores),
        ("eligibility_audit.csv",audit),
        ("doi_held_out_calibration.csv",by_doi),
        ("selective_risk.csv",risk),
    ):
        df.to_csv(args.output_dir/filename,index=False)
    print(json.dumps(report,indent=2,ensure_ascii=False,allow_nan=False))


if __name__=="__main__":
    main()
