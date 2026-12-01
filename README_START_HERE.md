# NanoRelease Simulator V3 — complete research prototype

**NanoReleaseLab | TRACE-3 | Three established release models + evidence-aware forecasting**

This is the completed **source-accessible, runnable research prototype**, built on the existing 372-profile / 4,884-observation unified release dataset. It contains no encoded application ZIP hidden inside the notebook; all Python implementation cells are readable.

## Quick route: Google Colab (recommended)

1. Download `notebooks/NanoRelease_Simulator_V3_COMPLETE_VISIBLE_SOURCE_Colab.ipynb` and the two CSVs in `data/`.
2. Open https://colab.research.google.com and upload the `.ipynb` file.
3. Choose **Runtime → Run all**. The notebook writes normal, readable `.py` modules from source code in its own cells; this is not a ZIP extraction step.
4. At the dataset-upload prompt, select **both** `unified_profile_metadata.csv` and `unified_release_observations_with_flags.csv`.
5. Inspect the code and plots, use the Colab in-notebook widget, and download individual CSV/PNG/HTML/JSON output files from the **Files** sidebar.
6. Optional: set `RUN_FULL_TESTS=True` in the notebook's test cell to run the full pytest suite. Standard Run all does fast scientific sanity checks automatically.

The executed example `notebooks/NanoRelease_Simulator_V3_EXECUTED_RESEARCH_DEMO.ipynb` shows saved numerical outputs and graphs from a clean local notebook-kernel run. The Colab host and ipywidgets appearance will vary. No externally accessible web server is needed for the inline demo.

## Streamlit web app — local or deployed

If you prefer a separate web application rather than the Colab widget, use Python 3.11 or newer, ideally in a clean virtual environment. On macOS/Linux:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

Visit http://localhost:8501 when the local server shows that address. **Do not type the folder path as a command:** `cd` into the extracted project folder first. On Google Colab, use the inline notebook widget; Streamlit requires separate hosting or an explicitly configured tunnel.

### Streamlit features

- **Forecast Studio:** published historical replay with a prespecified first-K cutoff, or CSV upload of early observations (`time_h,release_percent`); fitted curves and model-only threshold times; residuals and scenario sensitivity; an *exploratory* Evidence Passport; downloadable forecast CSV, research JSON, standalone HTML report.
- **Model Playground:** illustrated first-order, Weibull and ideal spherical Fickian diffusion equations with hypothetical mathematical parameter sliders and a conditional R² scaling illustration (not experimental formulation instructions).
- **Dataset Explorer:** source-linked profiles, flags, provenance and experimental curves.
- **Fixed-prefix research audit:** K=8–14 early observations; exact protocol, eligibility log, later-time errors, source-DOI-held-out coverage, early-CV risk–coverage, CSV exports.
- **Legacy 70/30 audit:** retained for comparison with previous V2/M18 benchmarks; labelled retrospective.
- **Methods & limitations:** model assumptions, published data sources, novelty framing and caveats.

## What is scientific evidence, and what is only an illustration?

- The unified dataset's 372 source-linked curves come from published release data/supplements: **not synthetic**. It includes 40 PLGA profiles from Heredia et al. (2022), 60 PLGA profiles associated with Pourtalebi Jahromi et al. (2020), and 272 liposome IDs from Yanes et al. (2025).
- The **three equations** are established mathematical models: first-order, Weibull, ideal spherical diffusion. Their 100%-asymptote and physical/geometry assumptions may not fit every source profile.
- **Actual V3 benchmark:** 372 records inspected, 126 profiles eligible from the first 8 measurements, 89 with later observations suitable for scoring. See `results/RESEARCH_RESULTS_V3.md` for source-derived statistics, including negative results.
- The exploratory Evidence Passport is **not statistically calibrated** for arbitrary uploaded profiles. Parameter perturbation bands are **not** confidence or prediction intervals.
- Historical DOI-held-out calibration uses **14 evaluable Cohort C source groups** only and remains *internal retrospective validation*, not independent future-study evidence.
- Reported **271 versus 272** C-profile source/publication discrepancy has not been resolved. A/B source-study metadata also remain incomplete.
- No patient data, clinical predictions, medication-use advice, in-vivo inference, or real-world nanoparticle formulation recommendations are supported.

## How to reproduce the V3 findings

```bash
python scripts/reproduce_v3.py
python -m pytest -q tests
python tests/smoke_ui_stub.py
python tests/smoke_v3_audit_stub.py
```

`pytest` is a **real computational test suite**, not proof that a web interface is correctly deployed. The two stub checks exercise offline interface wiring but cannot replace actual browser acceptance testing. Browser testing is not claimed, because Streamlit could not be installed in the offline evaluation environment.

## Deliverables inside this folder

| Path | What it contains |
| --- | --- |
| `notebooks/NanoRelease_Simulator_V3_COMPLETE_VISIBLE_SOURCE_Colab.ipynb` | Full directly readable Python sources and Colab demo |
| `notebooks/NanoRelease_Simulator_V3_EXECUTED_RESEARCH_DEMO.ipynb` | Executed example with source-linked numerical outputs |
| `app.py` | Full Streamlit dashboard source |
| `simulator/trace3_core.py` | Three mathematics functions, nonlinear fitting, threshold equations |
| `simulator/engine.py` | Data screening, prefix comparisons, Evidence Passport, scenarios |
| `simulator/fixed_prefix.py` | New source-DOI-held-out / prefix-only scientific evaluation |
| `simulator/evaluation.py` | Legacy V2 retrospective benchmark |
| `simulator/reporting.py` | Accessible CSV, JSON and standalone HTML exports |
| `scripts/reproduce_v3.py` | Fully reproducible source-based figures and tables |
| `data/*.csv` | Two original unified dataset tables |
| `results/` | Seven charts, computed metrics, research report, demo HTML, and audit logs |
| `tests/` | 51 automated computational tests and offline dashboard checks |
| `docs/` | Novelty, deployment, faculty demonstration and acceptance notes |

## References

- Heredia et al. (2022): https://doi.org/10.1371/journal.pone.0264825
- Pourtalebi Jahromi et al. (2020): https://doi.org/10.1016/j.heliyon.2020.e03451
- Yanes et al. (2025): https://doi.org/10.1016/j.ijpx.2025.100393
- Nottingham research data deposit: https://doi.org/10.17639/nott.7542

Before any public dataset redistribution, confirm the original articles' and deposit's reuse terms.
