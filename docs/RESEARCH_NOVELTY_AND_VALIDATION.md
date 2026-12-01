# NanoRelease V2 — Research contribution and verification boundaries

## Core question

**Can a forecast from a short early in-vitro release segment justify a future threshold statement, and what should the software communicate when it cannot?**

## Established mathematics — no invented kinetic law

- First-order: `F(t) = 1 - exp(-t/tau)`.
- Weibull: `F(t) = 1 - exp(-(t/alpha)**beta)`.
- Ideal sphere: `F(t) = 1 - (6/pi**2) sum_{n>=1} exp(-n**2*pi**2*t/tau_d)/n**2`.

All use the observed release as a fraction in `[0,1]`. Fitted time scales are in hours, the Weibull shape is dimensionless, and the sphere identifies `tau_d=R^2/D_eff` but cannot independently identify `R` and `D_eff` from the curve alone.

## What is distinctive as an integrated software investigation?

1. Original published-source time measurements, study provenance and quality flags remain inspectable.
2. Early-data sufficiency and threshold observability are evaluated separately; a good fit does not prove a future release threshold is identified.
3. Prefix-only eligibility and within-prefix model choice are distinguished from future scoring; the previous full-curve eligibility leakage problem is made explicit.
4. An experimental group-error reference band uses errors from other provisional source groups and exposes how much widening is required to cover complete source groups.
5. Evidence Passport distinguishes already-observed/interval-censored thresholds from new forecast claims and permits an abstention outcome.
6. Every forecast can be exported with measured points, numerical parameters, caveats and reproducibility metadata.

These components are **not individually novel** statistical concepts; originality is the implementation, integration and careful testing of evidence-qualified predictions in a heterogeneous nanocarrier release dataset. Do not claim first-in-world innovation.

## Why the new study-group coverage result is not proof of independent accuracy

The leave-one-group-out reference covers 42 provisional groups under the current early-prefix policy. The same archive informed development. A and B lack complete independent study crosswalks, and A/B profiles may share source studies. The observed ~80.95% group coverage is therefore **descriptive**; it does not establish 80% coverage for a new lab or a truly unseen publication.

## Audit counts and inclusion rules

- 372 unique source profiles; 4,884 observations.
- A profile's first floor(70% of all historical rows), with a minimum eight points, is designated its prefix; fewer than two later rows makes it unsuitable for scoring.
- Prefix must have valid bounded measurements, unique times, no source-quality flags, monotone values, at least a 15 percentage-point release span, and at least three transition observations in 10–90%.
- 89 profiles qualify by early-prefix checks; 85 have at least two source-valid later rows.
- The 70 later invalid/flagged rows among prefix-eligible profiles are excluded **only from retrospective scoring**, not model fitting or issued decisions.
- Mean future RMSE on those 85: first-order 11.464 pp, ideal sphere 11.847 pp, Weibull 5.708 pp. These are not directly equivalent to the older M18 65-profile benchmark.

## Future work needed before publishing claims about generalisation

- Independent studies unseen during implementation (preferably source-mapped by verified study/assay identifiers).
- Pre-registered early sampling/cutoff requirements not defined from historical full-curve length.
- Reliability calibration with a disjoint and source-verified calibration/test design.
- Actual Streamlit browser testing and deployment acceptance checks.
- Publication-versus-import 271/272 source profile reconciliation, as well as A/B candidate overlaps.

This is an academic in-vitro model-fitting tool, not clinical prediction or guidance for using medicines.
