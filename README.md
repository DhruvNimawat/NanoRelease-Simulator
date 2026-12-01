# NanoRelease Simulator

**An Interactive Tool for Forecasting In-Vitro Drug Release from Nanocarriers Using Early Measurements**

Research-oriented Python/Streamlit project based on a 372-profile unified dataset and three established release models (first-order, Weibull and ideal spherical diffusion).

## Current repository status

This repository is being populated from the previously tested V3 project. **The full application source and research data must be committed before deploying.** See [SETUP_AND_DEPLOY.md](SETUP_AND_DEPLOY.md).

## Planned application

- Forecast Studio: fit models to early observations and forecast later timepoints.
- Historical replay and CSV upload with quality screening.
- Experimental Evidence Passport with observed, censored, bracketed and insufficient-evidence outcomes.
- Model playground, dataset explorer, and CSV/JSON/HTML research exports.
- Retrospective fixed-prefix research tests.

## Run after all source files are uploaded

```bash
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

## Scientific status

This is an exploratory, non-clinical educational simulator. Internal source-group evaluation is **not** independent external validation. In particular, estimated uncertainty bands are not statistically guaranteed. The underlying literature-derived dataset has an unresolved reported-271 versus imported-272 liposome profile discrepancy. Review original data reuse terms before publishing the dataset.

## Credits

Dhwani Tyagi, Dhruv Swami and Falak Rathee. Supervisor: Dr. Tanvi Jain, Assistant Professor.
