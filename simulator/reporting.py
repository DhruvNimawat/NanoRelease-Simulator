"""Visible-source research exports for NanoRelease Simulator V2.

Offline HTML has embedded Plotly source; downloaded JSON and CSV retain explicit
units and method warnings. No clinical or formulation-design use is supported.
"""
from __future__ import annotations
import html
import json
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from .trace3_core import MODELS
from .engine import MODEL_LABELS, MODEL_COLORS, calculate_forecast


def to_native(value):
    if isinstance(value, dict): return {str(k): to_native(v) for k,v in value.items()}
    if isinstance(value, (list, tuple)): return [to_native(x) for x in value]
    if isinstance(value, np.ndarray): return [to_native(x) for x in value.tolist()]
    if isinstance(value, (np.integer,)): return int(value)
    if isinstance(value, (np.floating,)): return float(value) if np.isfinite(value) else None
    if isinstance(value, float) and not np.isfinite(value): return None
    return value


def export_payload(early: pd.DataFrame, fits: pd.DataFrame, passport: dict,
                   selected_model: str, threshold_pct: float, horizon_h: float,
                   source_note: str, experimental_envelope: dict | None=None) -> dict:
    if selected_model not in MODELS: raise ValueError("Unknown selected model")
    if float(horizon_h) <= 0: raise ValueError("Horizon must be positive")
    columns=["model","model_name","status","parameters","train_rmse_pp","train_mae_pp",
             "train_r2","inner_cv_rmse_pp","t20_h","t50_h","t80_h"]
    fit_data=fits[[c for c in columns if c in fits.columns]].copy()
    run={"title":"NanoRelease Simulator — Research Forecast Record",
         "unit_time":"hours","unit_release":"percent of cumulative in-vitro release",
         "model_families":list(MODELS),"primary_model":selected_model,
         "threshold_pct":float(threshold_pct),"horizon_h":float(horizon_h),
         "source_note":str(source_note),"early_observations":early[["time_h","release_percent"]].to_dict("records"),
         "fitted_models":fit_data.to_dict("records"),"evidence_passport":passport,
         "experimental_envelope":experimental_envelope,
         "limitations":[
             "All three equations asymptote to 100% release under idealised assumptions.",
             "Observed threshold brackets are sampling intervals, not confidence intervals.",
             "The live Evidence Passport is an experimental heuristic, not a validated clinical decision method.",
             "Historical residual margins are descriptive and not independent-study prediction guarantees.",
             "This software is for mathematical education and research exploration only."]}
    return to_native(run)


def to_json(data: dict) -> str:
    return json.dumps(to_native(data),ensure_ascii=False,indent=2,allow_nan=False)


def offline_html_report(payload: dict, early: pd.DataFrame,
                        fits: pd.DataFrame, forecast: pd.DataFrame) -> str:
    """Produce one independently viewable HTML record containing actual charts."""
    fig=go.Figure()
    for model in MODELS:
        col=model+"_pct"
        if col in forecast:
            fig.add_scatter(x=forecast.time_h,y=forecast[col],mode="lines",
                            name=MODEL_LABELS[model],line=dict(color=MODEL_COLORS[model]))
    fig.add_scatter(x=early.time_h,y=early.release_percent,mode="markers",
                    name="Early observations",marker=dict(color="#172a43",size=8))
    fig.update_layout(xaxis_title="Time (h)",yaxis_title="Cumulative release (%)",
                      yaxis=dict(range=[0,105]),template="plotly_white",height=480)
    chart=fig.to_html(full_html=False,include_plotlyjs=True)
    cols=["model_name","train_rmse_pp","inner_cv_rmse_pp","t50_h"]
    table=fits[cols].rename(columns={"model_name":"Model","train_rmse_pp":"Early RMSE (pp)",
                                     "inner_cv_rmse_pp":"Prefix CV RMSE (pp)","t50_h":"Model t50 (h)"}).round(3)
    rows="".join("<tr>"+"".join("<td>"+html.escape(str(v))+"</td>" for v in row)+"</tr>"
                 for row in table.itertuples(index=False,name=None))
    heads="".join("<th>"+html.escape(str(h))+"</th>" for h in table.columns)
    decision=html.escape(str(payload["evidence_passport"].get("decision","unknown")))
    reason=html.escape(str(payload["evidence_passport"].get("reason","")))
    comp=payload["evidence_passport"].get("model_observation_comparison",{})
    comp_note=html.escape(str(comp.get("message",""))) if comp.get("status") in ("inside_bracket","outside_bracket") else "Not applicable: no observed threshold bracket."
    note=html.escape(str(payload.get("source_note","")))
    return f'''<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>NanoRelease — Research Forecast Record</title>
<style>body{{max-width:1080px;margin:auto;font:15px system-ui,Arial;line-height:1.55;padding:28px;color:#172a43}}
h1{{font-size:30px}}h2{{margin-top:25px}}table{{width:100%;border-collapse:collapse}}td,th{{padding:9px;border:1px solid #ccd5db;text-align:left}}
th{{background:#eaf1f3}}.notice{{padding:13px;background:#f1f4f6;border-radius:8px}}small{{color:#445465}}</style></head>
<body><h1>NanoRelease Simulator</h1><p><strong>Research Forecast Record</strong></p>
<p><b>Source:</b> {note}</p>
<p class="notice"><b>Academic use only.</b> Forecasts are conditional model extrapolations. No clinical or physical formulation recommendation.</p>
{chart}<h2>Fitted models</h2><table><thead><tr>{heads}</tr></thead><tbody>{rows}</tbody></table>
<h2>Evidence Passport</h2><p><strong>{decision}</strong>: {reason}</p>
<p><b>Model–observation threshold comparison:</b> {comp_note}</p>
<p><small>Threshold evidence, source quality and uncertainty must be interpreted separately.
The three models all assume eventual 100% release. Historical bands, if reported, are exploratory.</small></p>
<h2>Method record (JSON)</h2><pre style="white-space:pre-wrap;overflow-wrap:anywhere;background:#f7f9fa;padding:15px">{html.escape(to_json(payload))}</pre>
</body></html>'''

