# NanoRelease Simulator V3 — Deployment and browser acceptance

## What can be completed without an account or network?

The source code, mathematical library, source-linked CSVs, Colab notebook, offline runnable tests, research figures and standalone HTML forecast report are all included. The Colab widget can demonstrate forecasting inside a notebook. A persistent public web address requires the student's own trusted deployment account and actual browser/network testing.

## Streamlit Community Cloud (optional deployment)

1. Create a personal code repository (keep any copyrighted source data terms in mind) with `app.py`, `simulator/`, `data/`, `requirements.txt`, and `.streamlit/config.toml` at the repository root.
2. On Streamlit Community Cloud, authorize the repository and select `app.py` as the main file.
3. Launch the app and inspect deployment logs for dependency/version errors. Check that the input CSV files are available under `data/` relative to `app.py`.
4. Complete the acceptance plan below in a real browser and record screenshots/results. Do not claim browser acceptance passed just because offline Python tests passed.

## Acceptance test checklist — mark only after testing in browser

- [ ] App renders the 372-profile / 4,884-observation counts.
- [ ] Forecast Studio loads a historical early prefix, fits three equations, and shows real withheld points as separate markers.
- [ ] Switching early K changes the early-data-only fit and source-quality screen without looking at later values.
- [ ] Uploaded CSV with valid `time_h,release_percent` shows a forecast; invalid percentages and duplicate times display clear errors.
- [ ] Evidence Passport reports bracketed, censored, or insufficient evidence without claiming calibrated certainty.
- [ ] Parameter playground figures change consistently with the established equations.
- [ ] Fixed-prefix research audit produces downloadable actual-score and eligibility CSVs.
- [ ] DOI-held-out group calibration distinguishes 14 evaluable Cohort C groups and does not use the target DOI as calibration input.
- [ ] Dataset Explorer shows source flags and metadata accurately.
- [ ] HTML, JSON, CSV exports download successfully and the HTML report opens offline.
- [ ] App works acceptably in mobile and desktop layouts.
- [ ] No unsupported clinical/medical or physical formulation recommendations appear anywhere.

## Research validation still missing

An entirely independent newly acquired experimental dataset has not been supplied. Neither using a different 70/30 split nor leaving out a DOI from the same historical archive can substitute for independent new-study validation. Complete verified A/B source-article mappings and the Cohort C 271/272 discrepancy also remain open.
