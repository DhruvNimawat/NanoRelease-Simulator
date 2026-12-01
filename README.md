# NanoRelease Simulator

**An Interactive Tool for Forecasting In-Vitro Drug Release from Nanocarriers Using Early Measurements**

Research-backed, educational Python/Streamlit prototype built on the project’s source-linked unified release dataset and three established kinetic models.

## Run locally

```bash
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

For **Google Colab**, use `notebooks/NanoRelease_Simulator_V3_COMPLETE_VISIBLE_SOURCE_Colab.ipynb`. The notebook contains visible source code and is distinct from the deployed Streamlit app.

## Included functionality

- Forecast Studio: fit first-order, Weibull and ideal spherical-diffusion models from early observations.
- Historical replay and CSV upload with source-quality screening.
- Experimental Evidence Passport with observed, bracketed, censored and insufficient-evidence threshold outcomes.
- Parameter playground and source-linked dataset explorer.
- Retrospective fixed-prefix and DOI-group evaluation, CSV/JSON/HTML exports, and automated tests.

## Data

`data/unified_profile_metadata.csv`: 372 source-linked profiles.

`data/unified_release_observations_with_flags.csv`: 4,884 release observations.

The data were compiled from literature and digitised research sources; they are not 372 synthetic release curves. See `docs/RESEARCH_NOVELTY_AND_VALIDATION.md` and verify source data reuse terms before redistribution. Original instrument-level raw data are not uniformly available. The 271-versus-272 liposome-profile count discrepancy remains unresolved.

## Validation status

This project is an exploratory, non-clinical research prototype. Source-group internal evaluations are **not** external prospective validation, and estimated uncertainty bands are not guaranteed. The application was checked offline but has **not** yet been accepted through a live deployed browser test.

## Website deployment

See [`docs/GITHUB_DEPLOYMENT_GUIDE.md`](docs/GITHUB_DEPLOYMENT_GUIDE.md) for GitHub setup and Streamlit Community Cloud steps.

## Credits

Student team: Dhwani Tyagi, Dhruv Swami, Falak Rathee. Academic supervisor: Dr. Tanvi Jain, Assistant Professor.
