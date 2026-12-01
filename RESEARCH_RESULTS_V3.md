# NanoRelease Simulator V3 — reproducible research results

## Dataset and fixed-prefix protocol

Source-linked *in-vitro* research data: **372 profiles / 4,884 observations**. Exactly three pre-existing release equations: first-order, Weibull, ideal spherical diffusion. Prespecified **K=8 early measurements**. Source-quality flags in the first eight points, decreasing early measurements, inadequate early release span or too few transition points can prevent issuing a fit. Future source measurements are never used for model choice or early eligibility.

- Inspected: **372**
- Eligible based on first K only: **126**
- Sufficient source-valid later truth for retrospective scoring: **89**
- Source-DOI backed C groups with scores: **14** (not the 34 papers in the full source dataset)

## Withheld-future performance (mean RMSE in release percentage points)

| First-order | Ideal spherical diffusion | Weibull | Early CV-selected policy |
|---:|---:|---:|---:|
| 12.072 | 13.657 | 6.087 | 5.967 |

All 89 scored profiles were scored for all three equations. Values are retrospective errors from the present source-linked collection, **not** independent external validation. The early CV-selected policy is a selection layer, not a fourth mathematical release model.

## DOI-held-out calibration (C only)

| Model | Held-out DOI groups | Fraction entirely covered | Mean descriptive half-width (pp) |
|---|---:|---:|---:|
| first_order | 14 | 85.7% | 42.57 |
| sphere | 14 | 85.7% | 30.95 |
| weibull | 14 | 85.7% | 22.91 |

A source group is deemed covered only when **every scored release point in every evaluated profile of that source DOI** falls inside a constant-width error envelope. Each target paper is excluded when the other DOIs determine its margin. This is internal source-held-out analysis, and the 80% nominal target is **not** a guaranteed future-study coverage probability. A/B study mapping is incomplete and is not used in this DOI calibration.

## Is early model selection actually better?

On the **54 evaluated C profiles across 14 DOIs**, the paired mean difference in RMSE between the prefix-CV-selected model and fixed Weibull is **-0.109 pp**. A DOI-cluster bootstrap gives a 95% interval **[-0.605, 0.479] pp**; it includes zero. Therefore the current evidence **does not establish** that the selection rule improves forecasting over always using Weibull.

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
