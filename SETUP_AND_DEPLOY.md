# Getting the NanoRelease Simulator online

## 1. Complete the project source

Download the **NanoRelease_Simulator_GitHub_Ready.zip** package provided in the project chat. Extract the archive. From its root (the folder containing `app.py`), upload the **contents** to this repository, retaining the folder names:

- `app.py`, `requirements.txt`, `.streamlit/config.toml`
- `simulator/`, `tests/`, `scripts/`
- `data/unified_profile_metadata.csv` and `data/unified_release_observations_with_flags.csv`
- `docs/`, `notebooks/`, `results/`, `examples/` (optional research exhibits)

Do not add cache folders or `.env`/secrets. The ZIP does **not** belong in the deployed application directory; GitHub needs the actual extracted files.

## 2. Validate

Run `python -m pip install -r requirements.txt`, then `python -m pytest -q tests` and `python -m streamlit run app.py`.

## 3. Publish to Streamlit Community Cloud

After confirming source and data reuse rights, go to https://share.streamlit.io/; authorize GitHub, choose the repository, branch `main`, and entrypoint `app.py`. Review deployment logs for failures.

A private repository can be used if your Streamlit Cloud account is authorized. Keeping the repository private does not necessarily mean the resulting app is private.

## 4. Acceptance testing

Use the historical-replay mode with a known profile. Confirm the user-visible graph, three fitted mathematical models, threshold evidence labels, early-prefix integrity, and downloadable results. Test invalid uploads and check source study links. Do not present the uncertainty band as a coverage guarantee.

This repository setup is not a deployed site. Do not claim the website is live before verifying its Streamlit URL.
