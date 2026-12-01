# NanoRelease Simulator — PRJ1 Evaluation and Validation Brief

**As-of date:** December 1, 2026  
**Scope:** evidence-qualified forecasting of *in-vitro* cumulative release; academic research demonstration, not a clinical predictor.

## 1. Objective / problem definition (5 marks)

**Research question:** Given only the first prespecified `K` chronological observations from a published release profile, how reliably can three established mathematical models describe later measurements, and when should the simulator avoid interpreting a model threshold as an observed or supported future event?

The project does **not** propose a new kinetic law. It investigates how model fit, threshold observability, source-quality flags, and retrospective prediction errors can be communicated and audited together.

## 2. Literature review — verified comparison (10 marks)

The review is based on the accessible published papers listed below. **These papers are not a comprehensive systematic search**; document your search terms, screened articles, and inclusion criteria before claiming comprehensiveness.

| Study (source) | Dataset / approach | What it established | Limit relative to NanoRelease's stated goal |
| --- | --- | --- | --- |
| **Pourtalebi Jahromi et al. (2020)**, [DOI 10.1016/j.heliyon.2020.e03451](https://doi.org/10.1016/j.heliyon.2020.e03451) | Compared established release equations and a quadratic polynomial over **60 PLGA release datasets**, using regression statistics, errors and AIC. | Their reported best overall fit was Weibull (reported mean AIC −36.37 for the studied data). | In-sample comparative model fitting is not the same as predeclared early-prefix later-time forecasting or evidence-qualified threshold issuance. |
| **Heredia et al. (2022)**, [DOI 10.1371/journal.pone.0264825](https://doi.org/10.1371/journal.pone.0264825) | Compared empirical/semi-empirical equations and polynomials using **40 PLGA release sets collected from 20 articles** and bootstrap analysis where data were sparse. | The hyperbolic-tangent form performed best on many of the studied sets; no universally valid release equation was established. | A best historical fitting function cannot be presumed to provide well-calibrated, future threshold forecasts across unrelated studies. |
| **Yanes et al. (2025)**, [DOI 10.1016/j.ijpx.2025.100393](https://doi.org/10.1016/j.ijpx.2025.100393) | Curated a source-linked liposome formulation / assay / release database: **271 distinct release profiles** reported in the paper. | Demonstrated the importance of consistent, reusable formulation and IVR metadata for data-driven modelling. | The NanoRelease import contains **272 Cohort C source IDs**, a discrepancy still requiring reconciliation; database curation alone does not validate a forecast method. |
| **Owida et al. (2026)**, [DOI 10.1371/journal.pone.0354293](https://doi.org/10.1371/journal.pone.0354293) | Built an interpretable machine-learning workflow for classifying liposome-release patterns and analyzing associated descriptors. | Shows that explainable, data-driven liposome release analysis already exists. | Phenotype classification/feature interpretation is not identical to comparing three fitted early-prefix equations and auditing threshold evidence for each forecast. |
| **Broader release-modelling literature** | First-order, Weibull, Higuchi, Korsmeyer–Peppas and diffusion models are already widely used. | Models have different assumptions and valid application regions; fit metrics alone are not reliable proof of later-time prediction. | NanoRelease therefore does not claim a novel physical law or that its three candidate models exhaust the literature. |

**Choice of the three implemented models.** First-order provides a simple baseline, Weibull adds a flexible shape parameter, and ideal spherical diffusion provides a geometry-motivated comparison under strong assumptions. These families were chosen to test an interpretable *forecast-and-evidence workflow*, not because prior research showed them to be the universal best three. In the spherical model, the effective timescale \(R^2/D_{eff}\) can be estimated, but radius and effective diffusivity cannot be separately identified without extra evidence. None of the models accounts explicitly for every release mechanism.

**Synthesis and research gap.** The reviewed work supports descriptive fit comparison, careful source curation and data-driven interpretation. The PRJ question is narrower and testable: *does an early-only selected equation reproduce subsequently measured release, and does its fitted crossing agree with the observed threshold bracket when one exists?* The Evidence Passport makes an abstention or "observed already" outcome explicit rather than silently treating every crossing time as a credible future prediction.

**Reading-list boundary:** The claims above summarize these individual sources; avoid asserting that no previous method has ever addressed abstention, study-level validation, or release uncertainty. Expand the review with independently verified articles, formal inclusion criteria, and comparisons to alternative model families before final submission.

## 3. Research gap (5 marks)

Common failure modes addressed by this integrated software prototype include:
1. Reporting fitted threshold times without distinguishing observed threshold intervals.
2. Evaluating models with future observations inadvertently contributing to eligibility or model selection.
3. Presenting single-profile retrospective error as a dataset-wide estimate.
4. Mixing within-profile, within-archive DOI-held-out, and independent external validation claims.
5. Omitting source provenance and warning flags from a forecast record.

**Original contribution:** an auditable integration of early-only fitting, three model comparisons, threshold evidence classification, restrained model-versus-observation consistency checks, retrospective error reporting, and reproducible outputs. These ideas are not individually new and do not establish first-in-world novelty.

## 4. Proposed and implemented methodology (5 marks)

1. **Data audit:** 372 metadata profiles and 4,884 source-linked observations across Cohorts A, B, and C; retain time, cumulative release, provenance, and quality flags.
2. **Predeclare cutoff:** choose `K=8` early timepoints as the default fixed-count protocol; eligibility depends on the first `K` only.
3. **Preprocess only as declared:** reject invalid times, out-of-range percentages, and duplicate early times; do not silently smooth or interpolate the observed values.
4. **Fit models:** first-order, Weibull and ideal spherical diffusion on the same eligible early prefix.
5. **Select model:** within-prefix two-point chronological CV RMSE. This is a limited internal diagnostic, not an independently calibrated accuracy estimate.
6. **Issue evidence:** classify threshold as observed/bracketed, censored, exploratory future estimate or insufficient evidence. When an observed bracket exists, compare the fitted threshold time against that interval as a **descriptive consistency check**.
7. **Score held-out future rows:** score only source-valid post-cutoff observations, *after* fitting and evidence issuance. Require at least two future observations for the official fixed-`K` audit.
8. **Study-aware research audit:** calculate internal DOI-held-out group-max errors on verified Cohort C groups, and a DOI-cluster bootstrap comparison of early-CV model choice versus fixed Weibull. Neither is independent external validation.
9. **Archive outputs:** downloadable JSON/CSV/HTML records, audit tables, selection diagnostics, and explicit limitations.

**Tools:** Python, NumPy, pandas, SciPy-based model fitting, Plotly, Streamlit, pytest, GitHub Actions.

## 5. Results: keep the two protocols separate

| Evidence | What the repository supports | Interpretation |
| --- | --- | --- |
| Source archive | 372 profiles; 4,884 observations | Historical, literature-linked dataset |
| Legacy **70/30** benchmark (`examples/research_summary.json`) | 89 eligible prefixes, 85 future-scorable profiles; mean later RMSE: Weibull 5.708 pp, first-order 11.464 pp, ideal sphere 11.847 pp | Historical internal split. These are **not** fixed-`K` results |
| **V3 fixed-`K=8`** | Regenerate using `scripts/build_prj1_validation.py` | Record actual eligible/scorable counts, model RMSE, DOI group coverage and paired bootstrap from generated JSON, not from the legacy benchmark |
| Deployed single-profile illustration (`A_1`) | Weibull model \(t_{50}\approx6.32\) h vs observed bracket \([2,4]\) h; only one valid withheld point | Model-observation disagreement. The one-point replay is illustrative, not a robust accuracy estimate |

**Reproducibility command (from repository root):**

```bash
python -m pip install -r requirements.txt
python scripts/build_prj1_validation.py --k 8 --output-dir outputs/prj1_k8
python -m pytest -q
```

Attach generated `validation_summary.json`, `eligibility_audit.csv`, `per_model_withheld_scores.csv`, and `doi_held_out_calibration.csv` to the evaluation evidence. Record the Git commit hash, cutoff, and source files. **Do not reuse the legacy benchmark as the new fixed-`K` numerical result.**

## 6. PRJ1 / PRJ2 roadmap

**PRJ1:** literature comparison table and verified attribution; precise research gap and measurable objective; source-quality EDA; reproduce fixed-`K=8` audit; present observed-versus-model threshold examples; save test/CI artifacts.

**PRJ2:** audit paper-to-profile mapping (especially A/B and the 271/272 Cohort C discrepancy); prespecify evaluation and calibration criteria; obtain genuinely independent studies where available and permitted; test study-level performance and appropriate uncertainty, including negative results; evaluate UX across browsers and exports.

## 7. Boundaries and open risks

- No independent prospective study or unseen external data validation has been demonstrated.
- A/B source-to-study crosswalks and Cohort C profile-count discrepancy are unresolved.
- DOI-held-out results from an archive used during development are internal evidence.
- One withheld observation yields RMSE = MAE = absolute point error; it cannot characterize the full future trajectory.
- Model time outside an observed bracket is a **consistency warning**, not a hypothesis-test p-value or calibration assessment.
- Model selection based on two late early-prefix points can be unstable; do not claim optimal selection from one example.
- Source reuse permissions and exact paper-specific extraction methods require verification before dataset redistribution.

## 8. Suggested evaluation demonstration sequence

Show research question and attribution, EDA and quality flags, default `K=8` replay, the three fitted curves, Evidence Passport bracket, and model-versus-observation warning. Then open fixed-prefix audit and show the **generated** study-aware results, explicitly separate the legacy 70/30 metrics, and finish with limitations plus the PRJ2 work plan.
