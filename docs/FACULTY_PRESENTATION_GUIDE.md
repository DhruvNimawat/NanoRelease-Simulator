# Dr. Tanvi Jain evaluation demonstration — NanoRelease Simulator V3

## Recommended 6-minute demonstration

1. **Problem (45 sec):** A fit on an entire drug-release curve is not necessarily a reliable early-time forecast. Show one actual research profile and its early/withheld division.
2. **Mathematical methods (60 sec):** Show the three *existing* equations in `simulator/trace3_core.py`; point out that ideal-sphere predictions depend on the parameter ratio D/R² and restrictive assumptions.
3. **Research data (45 sec):** Show 372 profiles, 4,884 points, A/B/C provenance, source flags and incomplete study mappings. State that the source-linked observations are not synthetic.
4. **Early forecasts (60 sec):** Set K=8 and run the actual first-eight-point fitting without using later measurements. Show the three model curves and withheld points.
5. **Research contribution (60 sec):** Show the Evidence Passport, fixed-prefix screening, DOI-held-out calibration and reliability/abstention plot. Explain that they are an integrated *investigated* approach, not newly invented statistical techniques or a guaranteed confidence interval.
6. **Results and limitations (90 sec):** Explain 126 eligible / 89 scorable, Weibull 6.087 pp mean future RMSE, 14 C DOI groups with 85.7% observed group coverage, and the negative bootstrap result: early-CV selection is not conclusively superior to always using Weibull. Mention that new independent experimental validation and browser deployment remain unverified.

## Which file should you show?

- Google Colab: `notebooks/NanoRelease_Simulator_V3_EXECUTED_RESEARCH_DEMO.ipynb` for already visible source-linked outputs, or `NanoRelease_Simulator_V3_COMPLETE_VISIBLE_SOURCE_Colab.ipynb` for a live Run all.
- Directly open the visible code cells for each module; they create ordinary Python `.py` files, not encoded ZIP resources.
- Without a Streamlit browser, open `results/DEMO_ACTUAL_RESEARCH_PROFILE.html` for a standalone interactive Plotly forecast.

## Avoid these claims

- “We invented the Weibull, first-order or Fickian spherical equation.”
- “Every one of the 372 curves is an independently acquired experimental measurement.”
- “The 85.7% observed DOI-group coverage guarantees 80% future-study coverage.”
- “Study-held-out within this historical archive is external validation on newly acquired research.”
- “The simulator is clinically validated or gives real-world formulation/dosing advice.”
