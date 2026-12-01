"""NanoRelease Simulator — V3 source-linked forecasting prototype (Streamlit).

Run: streamlit run app.py

Academic computational visualization only; not a clinical, dosing, or
physical formulation-design tool.
"""
from __future__ import annotations
from pathlib import Path
import io
import json
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from simulator.trace3_core import MODELS, predict, threshold_time
from simulator.evaluation import (
    ReplayPolicy, run_research_backtest, leave_group_out_envelope,
    historical_margin, evidence_with_error_envelope,
    eligible_prefix_replay_profiles, replay_prefix_only,
)
from simulator.reporting import export_payload, offline_html_report, to_json
from simulator.fixed_prefix import (
    FixedCountProtocol, split_on_declared_count, scoreable_later_rows,
    run_fixed_prefix_audit, leave_doi_out_calibration,
    selected_model_risk, calibration_margin_for_target, paper_key,
    choose_model_early, verify_fixed_source_data,
)
from simulator.engine import (
    MODEL_LABELS, MODEL_COLORS, screen_early_observations, fit_models,
    calculate_forecast, scenario_sensitivity, evidence_passport,
    historical_replay_profile, eligible_replay_profiles, replay_metrics,
    compare_model_threshold_with_observed_bracket,
)

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"

st.set_page_config(page_title="NanoRelease Simulator", page_icon="🧪",
                   layout="wide", initial_sidebar_state="expanded")

st.markdown("""
<style>
:root {--nr-navy:#152C43;--nr-teal:#087A72;--nr-muted:#617184;}
.block-container {padding-top:1.8rem;max-width:1320px;}
h1,h2,h3 {color:#152C43;letter-spacing:-.025em;}
[data-testid="stMetric"] {border:1px solid #DFE6EC;border-radius:12px;padding:14px;background:#FAFCFD;}
.nr-kicker {font-size:.8rem;font-weight:700;color:#087A72;letter-spacing:.11em;text-transform:uppercase;}
.nr-header {font-size:2.25rem;font-weight:800;color:#152C43;line-height:1.2;margin:.15rem 0 .5rem;}
.nr-subtitle {color:#617184;font-size:1rem;line-height:1.65;margin-bottom:.8rem;}
.nr-tag {border:1px solid #d8e8e4;padding:.2rem .6rem;border-radius:1rem;font-size:.8rem;color:#087A72;}
</style>
""", unsafe_allow_html=True)

@st.cache_data(show_spinner=False)
def load_archive():
    obs=pd.read_csv(DATA_DIR/"unified_release_observations_with_flags.csv")
    meta=pd.read_csv(DATA_DIR/"unified_profile_metadata.csv")
    return obs,meta

def fmt(x, decimals=2):
    try:
        x=float(x)
        return f"{x:,.{decimals}f}" if np.isfinite(x) else "N/A"
    except (ValueError,TypeError):
        return "N/A"

def plot_release(early: pd.DataFrame, fits: pd.DataFrame, end_h: float,
                 selected: str, scenario: bool, withheld: pd.DataFrame | None=None) -> go.Figure:
    t_last=float(early.time_h.max())
    grid=np.linspace(0, max(end_h,t_last), 301)
    forecast=calculate_forecast(fits,grid)
    fig=go.Figure()
    if scenario:
        row=fits.loc[fits.model.eq(selected)]
        if not row.empty and row.iloc[0].status=="success":
            s=scenario_sensitivity(selected,row.iloc[0].parameters,grid)
            fig.add_trace(go.Scatter(x=s.time_h,y=s.scenario_low_pct,mode="lines",
                         line=dict(width=0),showlegend=False,hoverinfo="skip"))
            fig.add_trace(go.Scatter(x=s.time_h,y=s.scenario_high_pct,mode="lines",
                         fill="tonexty",fillcolor="rgba(12,138,122,.13)",
                         line=dict(width=0),name="±10% parameter scenarios",
                         hovertemplate="t=%{x:.2f}h<br>Scenario upper=%{y:.1f}%<extra></extra>"))
    for model in MODELS:
        col=model+"_pct"
        if col not in forecast:continue
        # Show fitted section and future separately. Same coefficients, no refitting.
        t1=forecast.time_h.to_numpy(float)
        yl=forecast[col].to_numpy(float)
        before=t1<=t_last
        after=t1>=t_last
        fig.add_trace(go.Scatter(x=t1[before],y=yl[before],mode="lines",
                      line=dict(color=MODEL_COLORS[model],width=2.2),
                      name=MODEL_LABELS[model]+" (fit)",legendgroup=model))
        fig.add_trace(go.Scatter(x=t1[after],y=yl[after],mode="lines",
                      line=dict(color=MODEL_COLORS[model],width=2.4,dash="dash"),
                      name=MODEL_LABELS[model]+" (forecast)",legendgroup=model,showlegend=False))
    fig.add_trace(go.Scatter(x=early.time_h,y=early.release_percent,
                             mode="markers",name="Early observations",
                             marker=dict(color="#183153",size=9,symbol="circle",
                                         line=dict(color="#fff",width=1))))
    if withheld is not None and not withheld.empty:
        fig.add_trace(go.Scatter(x=withheld.time_h,y=withheld.release_percent,
                                 mode="markers",name="Withheld research observations",
                                 marker=dict(color="#DA3A43",size=10,symbol="diamond-open",line=dict(width=2))))
    fig.add_vline(x=t_last,line_dash="dot",line_color="#66798B")
    fig.add_annotation(x=t_last,y=102,text="Early-data cutoff",showarrow=False,
                       yanchor="bottom",font=dict(size=10,color="#66798B"))
    fig.update_layout(height=510,margin=dict(l=5,r=5,t=45,b=10),
                      paper_bgcolor="white",plot_bgcolor="white",
                      xaxis_title="Time (h)",yaxis_title="Cumulative release (%)",
                      hovermode="x unified",legend=dict(orientation="h",y=-.23,x=0),
                      yaxis=dict(range=[0,106],gridcolor="#E7EDF1"),
                      xaxis=dict(range=[0,max(end_h,t_last)],gridcolor="#EFF2F4"))
    return fig

def app_intro():
    st.markdown("<div class='nr-kicker'>NanoReleaseLab / TRACE-3</div>",unsafe_allow_html=True)
    st.markdown("<div class='nr-header'>NanoRelease Simulator</div>",unsafe_allow_html=True)
    st.markdown("<div class='nr-subtitle'>Explore three established in-vitro release equations, fit "
                "early measurements, and see what the observed evidence does—and does not—"
                "support about future release. Academic prototype, not a clinical predictor.</div>",
                unsafe_allow_html=True)

obs, meta = load_archive()
app_intro()
top1,top2,top3,top4=st.columns(4)
top1.metric("Research profiles",f"{meta.global_profile_id.nunique():,}")
top2.metric("Source-linked observations",f"{len(obs):,}")
top3.metric("Kinetic models","3")
top4.metric("Profiles without quality flags",f"{int((~meta.any_flag.astype(bool)).sum()):,}")

st.sidebar.markdown("## NanoReleaseLab")
st.sidebar.caption("TRACE-3 V3 | Research simulator")
st.sidebar.caption("Academic research prototype · Models assume eventual 100% release.")
with st.sidebar.expander("Scientific assumptions and scope"):
    st.write("Predictive credibility depends on sampling, source quality and formulation assumptions. No clinical or dosing use.")
st.sidebar.markdown("**What is implemented**")
st.sidebar.markdown("✅ Three release equations  \n✅ Early-prefix fitting  \n✅ Historical replay  \n✅ Threshold evidence  \n✅ Model diagnostics  \n✅ Fixed-prefix research validation  \n✅ DOI-held-out calibration  \n✅ HTML/CSV/JSON exports")
st.sidebar.markdown("**What remains research-stage**")
st.sidebar.markdown("⚠️ Independent external-study validation  \n⚠️ Guaranteed prediction intervals  \n⚠️ Complete source mapping reconciliation")
st.sidebar.caption("No medication doses, therapeutic guidance or physical formulation instructions.")

studio, playground, explorer, validation3, validation, methods=st.tabs([
    "🔬 Forecast studio","🎛️ Model playground","📊 Dataset explorer",
    "🧪 Fixed-prefix research audit","📐 Legacy 70/30 audit","📚 Methods & limitations"
])

with studio:
    st.subheader("Forecast from early observations")
    st.caption("Historical replay uses the first K recorded timepoints, chosen before later release values are inspected. Uploaded CSVs use exactly the supplied early data.")
    input_mode=st.radio("Input data",["Published-profile replay","Upload my early observations"],
                        horizontal=True,key="nr_input_mode")
    early=None
    withheld=None
    history_pid=None
    if input_mode=="Published-profile replay":
        k_early=st.slider("Number of early measurements (predeclared)",8,14,8,1,
                          help="Exactly K earliest recorded timepoints determine fitting and eligibility. No future release values are needed.")
        policy=FixedCountProtocol(k_early=k_early)
        # A historical replay can have fewer than two later source-valid points.
        # This is a fact learned AFTER prefix fitting, not part of its eligibility.
        options=[]
        for pid,g in obs.groupby("global_profile_id"):
            if split_on_declared_count(g,policy)["eligible"]:
                options.append(str(pid))
        if not options:
            st.error("No profiles have a usable first-K prefix under this prespecified policy.")
            st.stop()
        default="A_22" if "A_22" in options else options[0]
        history_pid=st.selectbox("Select a research profile",options,index=options.index(default),
                help="Only the first K recorded observations determine eligibility; future rows are excluded from screening.")
        sp=split_on_declared_count(obs.loc[obs.global_profile_id.eq(history_pid)],policy)
        early=sp["early"][['time_h','release_percent']].copy()
        withheld=scoreable_later_rows(sp["later"])[['time_h','release_percent']].copy()
        source=meta.loc[meta.global_profile_id.eq(history_pid)].iloc[0]
        n_excluded=len(sp["later"])-len(withheld)
        st.caption(f"Source cohort: {source.cohort} · Carrier: {source.carrier_class} · "
                   f"Early observations: {len(early)} · Scoreable later observations: {len(withheld)} · "
                   f"Excluded later rows (scoring only): {n_excluded}")
        if withheld.empty:
            st.info("This source profile has no quality-valid later measurements to score. You can still inspect an early-only mathematical forecast.")
        with st.expander("Replay scope and limitations", expanded=False):
            st.warning("Historical replay remains retrospective and source-derived. The first K timepoints "
                       "determine model fitting and Evidence Passport issuance; later source rows appear "
                       "only as withheld evaluation markers. No independent-study validation is implied.")
    else:
        st.markdown("Your CSV must include `time_h` and `release_percent`; release values must be in **percent (0–100)**.")
        sample=pd.DataFrame({
            "time_h":[0,1,2,4,6,8,12,18,24],
            "release_percent":[0,7,13,23,31,39,53,67,76]
        })
        st.download_button("Download illustrative CSV template",sample.to_csv(index=False),
                           file_name="illustrative_early_measurements.csv",mime="text/csv")
        st.caption("Template values are invented for demonstrating the interface; they are not laboratory or source-study observations.")
        uploaded=st.file_uploader("Upload early-measurement CSV",type=["csv"])
        if uploaded is not None:
            try:
                early=pd.read_csv(io.BytesIO(uploaded.getvalue()))
                if len(early)>10000:
                    st.error("Maximum 10,000 rows per uploaded file.")
                    early=None
            except Exception as ex:
                st.error(f"Could not read CSV: {ex}")
                early=None
        else:
            st.info("Upload an early-observation CSV to start. You can also choose a published-profile replay above to try the simulator immediately.")

    if early is not None:
        checked=screen_early_observations(early)
        if checked.fatal:
            for message in checked.fatal:
                st.error(message)
        else:
            early=checked.clean
            if checked.cautions:
                st.caption(f"Data screening: {len(checked.cautions)} caution(s); review before interpreting the forecast.")
                with st.expander("Data-screening cautions", expanded=False):
                    for warning in checked.cautions:
                        st.warning(warning)
            fits=fit_models(early)
            if not (fits.status=="success").all():
                st.error("At least one mathematical fit failed; review data quality and the fit diagnostics.")
                st.dataframe(fits[["model_name","status","error"]],hide_index=True,use_container_width=True)
            else:
                last_h=float(early.time_h.max())
                next_h=float(withheld.time_h.max()) if withheld is not None and len(withheld)>0 else last_h*1.7
                min_end=last_h+max(.1,.02*max(last_h,1.0))
                # Restrict plot range to avoid huge extrapolation by a slider.
                min_end=max(min_end,1.01*last_h)
                max_end=max(5*max(last_h,1.0),min_end+1.0)
                end_def=float(np.clip(next_h,min_end,max_end))
                st.divider()
                c1,c2,c3=st.columns([1.1,1.1,1.2])
                with c1:
                    selection_mode=st.radio("Model selection",["Prefix-only CV","Manual"],
                                            horizontal=True,key="nr_selection_mode",
                                            help="Automatic selection uses ONLY earlier observed values, not withheld data.")
                    if selection_mode=="Prefix-only CV":
                        scores=fits.loc[fits.status.eq("success")&fits.inner_cv_rmse_pp.notna(),
                                        ["model","inner_cv_rmse_pp"]].sort_values(["inner_cv_rmse_pp","model"])
                        if len(scores):
                            selected=str(scores.iloc[0].model)
                            st.caption(f"Selected: {MODEL_LABELS[selected]} (CV RMSE {scores.iloc[0].inner_cv_rmse_pp:.2f} pp)")
                        else:
                            selected="first_order"
                            st.caption("No finite early-only CV result; first-order is the prespecified simple fallback.")
                    else:
                        selected=st.selectbox("Primary model",list(MODELS),index=1,
                            format_func=lambda m:MODEL_LABELS[m])
                with c2:
                    threshold=st.slider("Release threshold (%)",10,90,50,5)
                with c3:
                    end_h=st.number_input("Forecast horizon (hours)",min_value=min_end,
                                          max_value=max_end,value=end_def,
                                          step=max(.1,round(last_h*.1,2)))
                show_sensitivity=st.checkbox("Show ±10% parameter-change scenarios (not statistical uncertainty)",
                                             value=True)
                forecast_grid=np.linspace(0,end_h,301)
                forecast_df=calculate_forecast(fits,forecast_grid)
                fig=plot_release(early,fits,end_h,selected,show_sensitivity,withheld)
                st.plotly_chart(fig,use_container_width=True,config={"displaylogo":False})
                m1,m2,m3=st.columns(3)
                m1.metric("Last early observation",f"{fmt(last_h)} h")
                m2.metric("Early observations",str(len(early)))
                chosen=fits.loc[fits.model.eq(selected)].iloc[0]
                selected_thresh=float(chosen.t50_h) if threshold==50 else float(threshold_time(selected,chosen.parameters,threshold/100))
                m3.metric(f"Model-based t{threshold}",f"{fmt(selected_thresh)} h",
                          help="Calculated from fitted idealised equation; not an observed crossing.")
                st.caption("Model-based crossing is computed from the fitted equation, not measured directly. "
                           "The Evidence Passport below reports the separate observation-based threshold evidence.")

                st.subheader("Evidence Passport")
                passport=evidence_passport(early,fits,selected,threshold,end_h,checked.monotone)
                labels={
                    "threshold_observed_bracketed":"Observed threshold: bracketed",
                    "threshold_left_censored":"Threshold already reached before first measurement",
                    "outside_forecast_window":"Outside selected forecast window",
                    "exploratory_future_estimate":"Conditional exploratory future estimate",
                    "insufficient_evidence":"Insufficient evidence — abstain",
                }
                status=passport["decision"]
                if status in ("threshold_observed_bracketed","threshold_left_censored"):
                    st.success(labels[status])
                elif status=="exploratory_future_estimate":
                    st.info(labels[status]+" (not a reliability guarantee)")
                else:
                    st.warning(labels.get(status,status))
                st.write(passport["reason"])
                st.write("**Observed evidence:** "+passport["observed"]["description"])
                comparison=compare_model_threshold_with_observed_bracket(
                    passport["observed"],passport.get("estimated_threshold_h"))
                passport["model_observation_comparison"]=comparison
                if comparison["status"]=="outside_bracket":
                    st.warning("Model–observation disagreement: "+comparison["message"])
                elif comparison["status"]=="inside_bracket":
                    st.caption("Model–observation check: "+comparison["message"])
                if status=="threshold_observed_bracketed":
                    st.caption("A sampled value exactly equal to the threshold is still treated as bracketed by the previous and current observation times for a continuous latent release curve.")
                if passport["inner_cv_rmse_pp"] is not None:
                    st.caption(f"Within-prefix two-point diagnostic RMSE: {passport['inner_cv_rmse_pp']:.2f} percentage points. This is not a calibrated future-error estimate.")
                with st.expander("What are the Evidence Passport rules?"):
                    st.write(passport["heuristic"])
                    st.write("This app does not use the M18 study-calibrated research procedure. It does not issue statistically guaranteed confidence or prediction intervals.")

                st.subheader("Fit diagnostics and parameter estimates")
                table=fits[["model_name","train_rmse_pp","train_mae_pp",
                            "inner_cv_rmse_pp","train_r2","t20_h","t50_h","t80_h"]].copy()
                table.columns=["Model","Early RMSE (pp)","Early MAE (pp)",
                               "Within-prefix CV RMSE (pp)","Early R²",
                               "Model t20 (h)","Model t50 (h)","Model t80 (h)"]
                st.dataframe(table.round(3),hide_index=True,use_container_width=True)
                with st.expander("Show mathematical parameters"):
                    for row in fits.itertuples(index=False):
                        if row.model=="first_order":
                            ptxt=f"τ = {row.parameters[0]:.4g} h; k = {1/row.parameters[0]:.4g} h⁻¹"
                        elif row.model=="weibull":
                            ptxt=f"α = {row.parameters[0]:.4g} h; β = {row.parameters[1]:.4g}"
                        else:
                            ptxt=f"τdiff = R² / Deff = {row.parameters[0]:.4g} h (R and Deff not separately identified)"
                        st.markdown(f"**{row.model_name}:** {ptxt}")
                    st.caption("All fits are descriptive unit-asymptote curves. The same early data were used for all models.")

                with st.expander("Inspect model residuals on the available early observations"):
                    observed=early.release_percent.to_numpy(float)
                    residual_plot=go.Figure()
                    for fitrow in fits.itertuples(index=False):
                        if fitrow.status != "success": continue
                        fit_pred=100*np.asarray(predict(fitrow.model,early.time_h.to_numpy(float),fitrow.parameters))
                        residual_plot.add_trace(go.Scatter(x=early.time_h,y=fit_pred-observed,mode="markers+lines",
                            name=fitrow.model_name,line=dict(color=MODEL_COLORS[fitrow.model])))
                    residual_plot.add_hline(y=0,line_dash="dot",line_color="#66798B")
                    residual_plot.update_layout(height=310,xaxis_title="Early observation time (h)",
                        yaxis_title="Model minus observation (percentage points)",
                        margin=dict(l=5,r=5,t=20,b=10),legend=dict(orientation="h",y=-.33))
                    st.plotly_chart(residual_plot,use_container_width=True)
                    st.caption("All residuals are calculated on the data used for fitting. They are not future-prediction errors.")

                if withheld is not None and len(withheld)>0:
                    st.subheader("Retrospective replay — withheld observations")
                    replay=replay_metrics(fits,withheld)
                    replay_table=replay[["model_name","future_rmse_pp","future_mae_pp","n_future"]].copy()
                    replay_table.columns=["Model","Withheld RMSE (pp)","Withheld MAE (pp)",
                                          "Withheld measurements"]
                    st.dataframe(replay_table.round(3),hide_index=True,use_container_width=True)
                    if len(withheld)==1:
                        st.warning("Only one valid withheld measurement is available. RMSE and MAE both equal the absolute error at that one point; this cannot establish general forecast reliability.")
                    st.caption("Withheld observations are scored after fitting and Evidence Passport issuance. These are profile-specific retrospective errors, not independent external validation.")

                with st.expander("Historical-error envelope (optional research diagnostic)", expanded=False):
                    st.caption("Descriptive historical study-group error, not a guaranteed prediction interval.")
                    conservative_passport=None
                    if "nr_v3_scores" in st.session_state and len(st.session_state["nr_v3_scores"]):
                        excluded_group=paper_key(source) if history_pid else None
                        cal=calibration_margin_for_target(
                            st.session_state["nr_v3_scores"],selected,.80,
                            excluded_group=excluded_group)
                        if cal.get("available",False):
                            measured_margin=cal["margin_pp"]
                            st.caption(f"Descriptive source-DOI group-max error half-width: ±{measured_margin:.1f} pp "
                                f"from {cal['source_groups']} other C study groups. "
                                "This is NOT a guaranteed interval or validated threshold decision.")
                            with st.container():
                                st.markdown("**Historical error envelope around the selected forecast**")
                                interval_f=go.Figure()
                                ymodel=forecast_df[selected+"_pct"].to_numpy(float)
                                interval_f.add_trace(go.Scatter(x=forecast_df.time_h,
                                    y=np.maximum(0,ymodel-measured_margin),mode="lines",
                                    line=dict(width=0),showlegend=False))
                                interval_f.add_trace(go.Scatter(x=forecast_df.time_h,
                                    y=np.minimum(100,ymodel+measured_margin),mode="lines",
                                    fill="tonexty",fillcolor="rgba(8,122,114,.2)",
                                    line=dict(width=0),name="Descriptive source-error envelope"))
                                interval_f.add_trace(go.Scatter(x=forecast_df.time_h,
                                    y=ymodel,name=MODEL_LABELS[selected],line=dict(color="#087A72")))
                                interval_f.add_trace(go.Scatter(x=early.time_h,
                                    y=early.release_percent,mode="markers",name="Early data",
                                    marker=dict(color="#152C43")))
                                interval_f.update_layout(height=335,xaxis_title="Time (h)",
                                    yaxis_title="Release (%)",yaxis=dict(range=[0,105]))
                                st.plotly_chart(interval_f,use_container_width=True)
                            conservative_passport=evidence_with_error_envelope(
                                early,fits,selected,threshold,end_h,measured_margin)
                            st.write("**Exploratory envelope-based threshold status:**",
                                conservative_passport["decision"].replace("_"," ").capitalize())
                            st.caption(conservative_passport["reason"])
                        else:
                            st.warning("Not enough C source studies for a margin: "+cal["reason"])
                    else:
                        st.info("Run the **Fixed-prefix research audit** tab to enable a "
                                "source-DOI-based descriptive error envelope. No margin is used by default.")

                st.subheader("Export reproducible outputs")
                runmeta={"input_mode":input_mode,"historical_profile_id":history_pid,
                         "early_n":int(len(early)),"withheld_n":int(len(withheld)) if withheld is not None else 0,
                         "last_early_time_h":last_h,"forecast_horizon_h":end_h,
                         "primary_model":selected,"threshold_percent":threshold,
                         "research_notice":"Exploratory mathematical modelling only; no clinical or calibrated prediction claims."}
                export=export_payload(early,fits,passport,selected,threshold,end_h,
                    source_note=(history_pid or "user-supplied CSV"),
                    experimental_envelope=conservative_passport)
                row1=st.columns(3)
                with row1[0]:
                    st.download_button("Forecast CSV",forecast_df.to_csv(index=False),
                                       file_name="nanorelease_forecast.csv",mime="text/csv",
                                       use_container_width=True)
                with row1[1]:
                    st.download_button("Full research record JSON",to_json(export),
                                       file_name="nanorelease_research_record.json",mime="application/json",
                                       use_container_width=True)
                with row1[2]:
                    st.download_button("Offline HTML report",
                        offline_html_report(export,early,fits,forecast_df),
                        file_name="nanorelease_research_report.html",mime="text/html",
                        use_container_width=True)
                st.caption("The offline HTML embeds the scientific chart and full method record. "
                           "A downloaded report documents the analysis; it is not scientific certification.")


with playground:
    st.subheader("Hypothetical model playground")
    st.caption("Explore mathematical equations independently of experimental measurements. These are illustrative scenarios, not physical formulation settings or dosing predictions.")
    left,right=st.columns(2)
    with left:
        tau_first=st.slider("First-order time scale τ (hours)",1.0,120.0,22.0,1.0,key="play_tau")
        alpha_w=st.slider("Weibull time scale α (hours)",1.0,120.0,32.0,1.0,key="play_alpha")
        beta_w=st.slider("Weibull shape β",0.25,3.00,1.15,0.05,key="play_beta")
    with right:
        tau_sphere_base=st.slider("Ideal spherical diffusion time scale τd (hours)",2.0,150.0,55.0,1.0,key="play_sphere")
        radius_multiplier=st.slider("Illustrative radius ratio R/Rref (fixed Deff assumption)",0.5,3.0,1.0,0.1,key="play_radius")
        time_max=st.slider("Time-window length (hours)",12.0,240.0,120.0,6.0,key="play_horizon")
    tau_sphere=tau_sphere_base*radius_multiplier**2
    scenarios={"first_order":(tau_first,),"weibull":(alpha_w,beta_w),"sphere":(tau_sphere,)}
    timeline=np.linspace(0,time_max,321)
    pdemo=pd.DataFrame({"time_h":timeline})
    diagram=go.Figure()
    for mdl,prms in scenarios.items():
        values=100*np.asarray(predict(mdl,timeline,prms),float)
        pdemo[mdl+"_pct"]=values
        diagram.add_trace(go.Scatter(x=timeline,y=values,mode="lines",
                   line=dict(color=MODEL_COLORS[mdl],width=3),name=MODEL_LABELS[mdl]))
    diagram.update_layout(height=450,margin=dict(l=5,r=5,t=15,b=15),
                xaxis_title="Time (h)",yaxis_title="Modelled cumulative release (%)",
                yaxis=dict(range=[0,103],gridcolor="#EEF2F5"),
                legend=dict(orientation="h",y=-.23),
                paper_bgcolor="white",plot_bgcolor="white")
    st.plotly_chart(diagram,use_container_width=True)
    tcols=st.columns(3)
    for col,(model,prms) in zip(tcols,scenarios.items()):
        col.metric(MODEL_LABELS[model]+" t50",f"{threshold_time(model,prms,.5):.2f} h")
    st.info("The radius control illustrates t50 scaling with R² only under a hypothetical ideal-sphere model with unchanged Deff; it is not a validated real-world size–release relationship.")
    st.download_button("Download hypothetical model curves (CSV)",
             pdemo.to_csv(index=False),file_name="hypothetical_release_scenarios.csv",
             mime="text/csv")
    with st.expander("How the playground differs from a fitted forecast"):
        st.markdown("These curves are created from slider values alone and contain no experimental measurements. "
                    "In the Forecast Studio, parameters are inferred from the supplied early observations and evaluated with explicit screening. "
                    "Do not interpret slider changes as instructions for any real compound or carrier.")

with explorer:
    st.subheader("Unified archive & source-quality dashboard")
    st.caption("Source-linked research data are retained as supplied. Quality flags should not be interpreted as proof that the original experiments were erroneous.")
    a,b=st.columns([1,2])
    with a:
        bycohort=meta.groupby(["cohort","carrier_class"],dropna=False).size().reset_index(name="profiles")
        st.dataframe(bycohort,hide_index=True,use_container_width=True)
        st.metric("Rows carrying any quality flag",int(obs.any_point_quality_flag.sum()))
        st.metric("Profiles carrying any flag",int(meta.any_flag.astype(bool).sum()))
    with b:
        counts=obs.groupby("global_profile_id").size()
        hist=go.Figure(go.Histogram(x=counts,nbinsx=30,marker_color="#0C8A7A"))
        hist.update_layout(height=315,xaxis_title="Observations per release profile",
                          yaxis_title="Number of profiles",margin=dict(l=2,r=2,t=20,b=10))
        st.plotly_chart(hist,use_container_width=True)
    st.caption("Cohort A: 40 PLGA profiles; B: 60 PLGA profiles; C: 272 liposome profiles. Yanes et al. describe 271 distinct IVR profiles in the publication; the imported archive contains 272 source IDs (unresolved discrepancy).")
    st.subheader("Inspect an original profile")
    chosen_id=st.selectbox("Global profile ID",sorted(meta.global_profile_id.to_list()),index=0,key="explorer_pid")
    g=obs.loc[obs.global_profile_id.eq(chosen_id)].sort_values("time_h")
    source=meta.loc[meta.global_profile_id.eq(chosen_id)].iloc[0]
    st.write(f"**Carrier:** {source.carrier_class}  |  **Rows:** {len(g)}  |  **Any source flag:** {bool(source.any_flag)}")
    st.dataframe(g[["time_h","release_percent","any_point_quality_flag","source_filename","source_point_key"]],
                 hide_index=True,use_container_width=True,height=230)
    fig=go.Figure()
    good=g[~g.any_point_quality_flag]
    bad=g[g.any_point_quality_flag]
    fig.add_trace(go.Scatter(x=good.time_h,y=good.release_percent,mode="markers+lines",name="Not flagged",line_color="#087A72"))
    if len(bad):
        fig.add_trace(go.Scatter(x=bad.time_h,y=bad.release_percent,mode="markers",name="Flagged source coordinate",
                                 marker=dict(color="#CB4343",size=9,symbol="x")))
    fig.update_layout(height=350,xaxis_title="Time (h)",yaxis_title="Cumulative release (%)",
                      margin=dict(l=4,r=4,t=20,b=12))
    st.plotly_chart(fig,use_container_width=True)
    with st.expander("View source metadata"):
        safe_fields=["global_profile_id","cohort","carrier_class","source_study_ref","study_doi",
                     "source_filename","extraction_method","particle_size_nm",
                     "release_medium","n_observations"]
        st.dataframe(pd.DataFrame({"Field":safe_fields,
                      "Recorded value":[str(source.get(c,"")) for c in safe_fields]}),
                     hide_index=True,use_container_width=True)

with validation3:
    st.subheader("Fixed-prefix prospective-style audit (historical data)")
    st.write("Choose an integer number K of early measurements **before** any later values are examined. "
             "Eligibility, model parameters and the prefix CV model choice use those first K "
             "timepoints only; future values are used only for scoring. "
             "This is a historical internal benchmark, not independent external validation.")
    c1,c2=st.columns(2)
    with c1:
        k_val=st.slider("Predeclared number K",8,14,8,1,key="nr_v3_k")
    with c2:
        quick=st.checkbox("Quick demo: first 50 profile IDs only (not representative)",False,key="nr_v3_quick")
    if st.button("Run fixed-prefix audit",type="primary",key="nr_v3_run"):
        with st.spinner("Fitting mathematical models to first-K timepoints and scoring later observations..."):
            scores3,audit3=run_fixed_prefix_audit(obs,meta,FixedCountProtocol(k_early=k_val),
                                                  max_profiles=(50 if quick else None))
            group3,summary3=leave_doi_out_calibration(scores3,.80) if len(scores3) else (pd.DataFrame(),pd.DataFrame())
            risk3=selected_model_risk(scores3) if len(scores3) else pd.DataFrame()
            st.session_state['nr_v3_scores']=scores3
            st.session_state['nr_v3_audit']=audit3
            st.session_state['nr_v3_groups']=group3
            st.session_state['nr_v3_group_summary']=summary3
            st.session_state['nr_v3_risk']=risk3
            st.session_state['nr_v3_k_result']=k_val
            st.session_state['nr_v3_quick_result']=quick
        st.success("Audit computed from the source CSVs. Downloadable results appear below.")
    if 'nr_v3_audit' in st.session_state:
        aud=st.session_state['nr_v3_audit']
        sc=st.session_state['nr_v3_scores']
        groups=st.session_state['nr_v3_groups']
        summ=st.session_state['nr_v3_group_summary']
        risk=st.session_state['nr_v3_risk']
        if st.session_state.get('nr_v3_quick_result'):
            st.warning("Quick mode inspects the first 50 sorted IDs. This is NOT a dataset-wide benchmark.")
        st.caption(f"Prespecified early count K={st.session_state.get('nr_v3_k_result',8)}; all model selections are prefix-only.")
        t1,t2,t3,t4=st.columns(4)
        t1.metric("Profiles inspected",str(len(aud)))
        t2.metric("Eligible from early data",str(int(aud.eligible_from_prefix.sum())))
        t3.metric("Scorable withheld profiles",str(int(aud.evaluated.sum())))
        t4.metric("DOI-backed C groups",str(sc.loc[sc.cohort.eq('C'),'verified_source_group'].nunique() if len(sc) else 0))
        if len(sc):
            model_tbl=sc.groupby('model',as_index=False).agg(
               n_profiles=('global_profile_id','nunique'),
               mean_rmse_pp=('future_rmse_pp','mean'),
               median_rmse_pp=('future_rmse_pp','median'),
               mean_mae_pp=('future_mae_pp','mean'))
            st.markdown("#### Forecast error from withheld release measurements")
            st.dataframe(model_tbl.round(3),hide_index=True,use_container_width=True)
            fig=go.Figure()
            for m in MODELS:
                a=sc.loc[sc.model.eq(m),'future_rmse_pp']
                if len(a):
                    fig.add_trace(go.Box(y=a,name=MODEL_LABELS[m],boxpoints='outliers',
                             marker_color=MODEL_COLORS[m]))
            fig.update_layout(height=320,yaxis_title="Later-time RMSE (percentage points)",
                title="Same evaluated historical profiles across all three equations")
            st.plotly_chart(fig,use_container_width=True)
            if len(risk):
                st.markdown("#### Early-evidence selective forecasting")
                risk_fig=go.Figure()
                risk_fig.add_trace(go.Scatter(x=100*risk.fraction_accepted,y=risk.rmse_pp,
                                              mode='lines+markers',name='Mean later RMSE'))
                risk_fig.update_layout(height=310,xaxis_title="Profiles issued a forecast (%)",
                                       yaxis_title="Mean later RMSE (pp)")
                st.plotly_chart(risk_fig,use_container_width=True)
                st.caption("Ranked by within-prefix CV error. Results are descriptive on these evaluated profiles; "
                           "they do not establish calibration or guarantee benefit on an unseen study.")
            st.markdown("#### Calibration without target-paper leakage")
            if len(summ):
                st.dataframe(summ.round(3),hide_index=True,use_container_width=True)
                st.caption("For every held-out Cohort C DOI, a historical group-maximum error margin "
                           "is calculated from the **other** DOIs. Full-group coverage is checked only afterwards. "
                           "Cohorts A/B are omitted from this calibration due to incomplete verified study mapping.")
            else:
                st.info("Insufficient verified C paper groups in this selection to report DOI-held-out coverage.")
        with st.expander("Eligibility audit and all exclusion reasons"):
            st.dataframe(aud,hide_index=True,use_container_width=True,height=300)
        cols=st.columns(3)
        with cols[0]:
            st.download_button("Scores CSV",sc.to_csv(index=False),
                file_name="v3_fixed_prefix_future_scores.csv",mime="text/csv")
        with cols[1]:
            st.download_button("Eligibility audit CSV",aud.to_csv(index=False),
                file_name="v3_fixed_prefix_eligibility.csv",mime="text/csv")
        with cols[2]:
            st.download_button("DOI-held-out results CSV",groups.to_csv(index=False),
                file_name="v3_doi_held_out_calibration.csv",mime="text/csv")
    else:
        st.info("Run this fixed-prefix audit to generate research figures, downloadable tables, "
                "and descriptive source-DOI calibration for Forecast Studio.")

with validation:
    st.subheader("Legacy 70/30 historical audit — retained for comparison")
    st.write("This lab creates early/late splits from the actual source-linked profiles. "
             "Eligibility uses **early-prefix observations only**; later data are consulted "
             "after fitting, solely to score predictions.")
    st.warning("Still retrospective: the dataset and grouping labels are historical, and "
               "some source-study mappings are provisional. This is not independent-study validation.")
    vc1,vc2=st.columns([1,2])
    with vc1:
        split_fraction=st.slider("Early observations fraction",.50,.85,.70,.05,key="validation_fraction")
    with vc2:
        fast_mode=st.checkbox("Quick demonstration (first 50 IDs; not a representative sample)",value=False)
    if st.button("Run historical backtest",type="primary",key="run_historical_eval"):
        with st.spinner("Fitting three equations to eligible early prefixes and scoring later observations..."):
            params=ReplayPolicy(train_fraction=split_fraction)
            scored,audited=run_research_backtest(obs,meta,params,max_profiles=(50 if fast_mode else None))
            grp,grp_summary=leave_group_out_envelope(scored,coverage=.80) if len(scored) else (pd.DataFrame(),pd.DataFrame())
            st.session_state["nr_eval_scores"]=scored
            st.session_state["nr_eval_audit"]=audited
            st.session_state["nr_eval_group_coverage"]=grp
            st.session_state["nr_eval_group_summary"]=grp_summary
            st.session_state["nr_eval_is_quick"]=fast_mode
            st.session_state["nr_eval_train_fraction"]=split_fraction
        st.success("Research evaluation finished. All source-linked scores are available below.")
    if "nr_eval_scores" in st.session_state:
        scored=st.session_state["nr_eval_scores"]
        audited=st.session_state["nr_eval_audit"]
        grp=st.session_state["nr_eval_group_coverage"]
        gsum=st.session_state["nr_eval_group_summary"]
        if st.session_state.get("nr_eval_is_quick",False):
            st.warning("Quick demonstration uses the first 50 profile IDs. Do NOT cite these results as dataset-wide performance.")
        st.caption(f"Recorded cutoff fraction: {st.session_state.get('nr_eval_train_fraction',.70):.2f}")
        k1,k2,k3,k4=st.columns(4)
        k1.metric("Profiles inspected",len(audited))
        k2.metric("Prefix-eligible",int(audited.prefix_eligible.sum()))
        k3.metric("Evaluable future profiles",int(audited.evaluated.sum()))
        k4.metric("Future source rows excluded from scoring",
            int((audited.n_future_raw-audited.n_future_valid_truth).clip(lower=0).loc[audited.prefix_eligible].sum()))
        st.caption("Future source-quality screening is a post-cutoff **scoring** policy, not a predictor-eligibility rule.")
        if not scored.empty:
            metric_table=scored.groupby("model",as_index=False).agg(
                n_profiles=("global_profile_id","nunique"),
                mean_rmse_pp=("withheld_rmse_pp","mean"),
                median_rmse_pp=("withheld_rmse_pp","median"),
                mean_mae_pp=("withheld_mae_pp","mean"))
            st.markdown("#### Withheld-future scores")
            st.dataframe(metric_table.round(3),hide_index=True,use_container_width=True)
            errors=go.Figure()
            for m in MODELS:
                scores=scored.loc[scored.model.eq(m),"withheld_rmse_pp"]
                if len(scores):
                    errors.add_trace(go.Box(y=scores,name=MODEL_LABELS[m],marker_color=MODEL_COLORS[m],boxpoints="outliers"))
            errors.update_layout(height=370,yaxis_title="Withheld RMSE (percentage points)",
                title="Error distribution across evaluable historical profiles")
            st.plotly_chart(errors,use_container_width=True)
            st.markdown("#### Provisional source-group error calibration")
            if len(gsum):
                st.dataframe(gsum.round(3),hide_index=True,use_container_width=True)
                st.caption("Coverage asks whether a historical group's **worst later-time error** "
                    "fits within a margin derived from other groups. It is not guaranteed for a new paper.")
            else:
                st.info("Too few groups to estimate the historical group envelope.")
        with st.expander("Audit: why profiles were excluded or unscorable"):
            st.dataframe(audited[["global_profile_id","n_raw","n_prefix","prefix_eligible",
                                       "n_future_valid_truth","evaluated","reason"]],
                         use_container_width=True,height=260)
        c1,c2,c3=st.columns(3)
        with c1:
            st.download_button("Per-model scores CSV",scored.to_csv(index=False),
                file_name="nanorelease_historical_backtest.csv",mime="text/csv")
        with c2:
            st.download_button("Eligibility audit CSV",audited.to_csv(index=False),
                file_name="nanorelease_prefix_eligibility_audit.csv",mime="text/csv")
        with c3:
            st.download_button("Group coverage CSV",grp.to_csv(index=False),
                file_name="nanorelease_provisional_group_coverage.csv",mime="text/csv")
    else:
        st.info("Run the historical backtest to generate actual, non-invented evaluation tables and "
                "enable the optional historical-error envelope in Forecast Studio.")

with methods:
    st.subheader("Equations and assumptions")
    st.latex(r"F_{\mathrm{first}}(t)=100\left(1-\mathrm{e}^{-t/\tau}\right),\qquad \tau>0")
    st.latex(r"F_{\mathrm{Weibull}}(t)=100\left[1-\exp\left(-\left(\frac{t}{\alpha}\right)^\beta\right)\right], \quad \alpha,\beta>0")
    st.latex(r"F_{\mathrm{sphere}}(t)=100\left[1-\frac{6}{\pi^2}\sum_{n=1}^{\infty}\frac{\exp(-n^2\pi^2t/\tau_d)}{n^2}\right],\quad\tau_d=\frac{R^2}{D_{\mathrm{eff}}}")
    st.markdown("**Interpretation:** `τ` is the first-order time scale in hours (rate `k=1/τ`). "
                "Weibull `α` is a time scale and `β` shapes the curve. For the ideal sphere, only "
                "`τd=R²/Deff` is identifiable from the curve, unless radius is independently known.")
    st.markdown("All three models assume 100% asymptotic release. The ideal sphere also assumes homogeneous material, "
                "uniform initial loading, constant effective diffusivity, fixed geometry, and a perfect-sink boundary.")
    st.subheader("What V3 changes")
    st.markdown("**Predeclared fixed-count cutoff:** use the first K observations, not 70% of a profile's "
                "full length. **DOI-held-out internal calibration:** verified Cohort C study groups "
                "are excluded from their own error-reference calculations. **Selective risk:** early CV "
                "error ranks candidate forecasts; issued-forecast error is checked retrospectively. "
                "None of these results constitutes independently verified external-study validation.")
    st.subheader("Research integrity and implementation status")
    st.markdown("""
- **Implemented:** three deterministic release equations, nonlinear fitting to the same early points, model-specific threshold times, chronological within-prefix diagnostic, hypothetical parameter perturbations, retrospective replay, source-quality visualization, evidence-passport heuristic, and CSV/JSON exports.
- **Not a statistical prediction interval:** the ±10% shading displays parameter scenarios only.
- **Not the M18 research calibration algorithm:** this UI's abstention rule is a transparent, *unvalidated heuristic*. The earlier TRACE-3 M18 results were retrospective and should not be represented as this application's achieved accuracy.
- **Not independent validation:** replay cutoffs are assigned retrospectively. Eligibility uses prefix-only evidence; later values are used solely for retrospective scoring. No independent new-study guarantee is established.
- **Data provenance:** the archive combines 40 PLGA profiles from Heredia et al., 60 PLGA profiles associated with Pourtalebi Jahromi et al., and 272 liposome profiles from the Yanes et al. data deposit. Paper-versus-import discrepancies and incomplete study mappings remain under review.
- **Scope:** mathematical education and research demonstration only. This app is not a clinical predictor or a tool for medication dosing or real-world formulation decisions.
""")
    st.info("Outstanding research: new studies measured independently, verified A/B source mapping, "
            "and hosted Streamlit browser acceptance testing. The fixed-K DOI-held-out audit is internal only.")
    st.caption("References and attribution: Heredia et al. (2022), DOI 10.1371/journal.pone.0264825; Pourtalebi Jahromi et al. (2020), DOI 10.1016/j.heliyon.2020.e03451; Yanes et al. (2025), DOI 10.1016/j.ijpx.2025.100393; data deposit DOI 10.17639/nott.7542.")

