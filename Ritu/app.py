"""
Bristol Net-Zero 2030 Dashboard
================================

Streamlit dashboard for exploring policy scenarios for Bristol's transport
emissions to 2030. Uses the SARIMAX model trained in modeling_improved.ipynb
and feature trajectories defined in scenarios_2030.ipynb.

Run with:
    streamlit run app.py
"""

import json
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

# ---------------------------------------------------------------------------
# Page setup
# ---------------------------------------------------------------------------

st.set_page_config(
    page_title="Bristol Net-Zero 2030",
    page_icon="🌱",
    layout="wide",
)

st.title("Bristol Net-Zero 2030 — Policy Scenario Explorer")
st.caption(
    "Explore how transport-policy interventions affect Bristol's projected "
    "emissions trajectory to 2030. Built on a SARIMAX model trained on "
    "2005–2019 DESNZ local authority emissions data."
)

# ---------------------------------------------------------------------------
# Load model artifacts and historical data
# ---------------------------------------------------------------------------

APP_DIR = Path(__file__).parent
FOLDER = APP_DIR / "Final_Dataset"
ARTIFACTS = FOLDER / "model_artifacts"
TARGET_COL = "Territorial emissions (kt CO2e)"


@st.cache_resource
def load_model():
    """Load the trained SARIMAX model. Cached so it loads once per session."""
    with open(ARTIFACTS / "sarimax_fit.pkl", "rb") as f:
        return pickle.load(f)


@st.cache_data
def load_features():
    """Load the list of features the SARIMAX model was trained on."""
    with open(ARTIFACTS / "selected_features.json") as f:
        return json.load(f)


@st.cache_data
def load_master():
    """Load the master historical table."""
    df = pd.read_csv(FOLDER / "Master_Modeling_Data_Final.csv")
    return df.sort_values("Year").reset_index(drop=True)


import os, traceback

try:
    sarimax_fit = load_model()
    selected_features = load_features()
    df_master = load_master()
except Exception as e:
    st.error(f"Failed to load model artifacts: **{type(e).__name__}**: {e}")
    st.code(traceback.format_exc())
    st.write("**Diagnostic info:**")
    st.write(f"- Current working directory: `{os.getcwd()}`")
    st.write(f"- APP_DIR resolves to: `{APP_DIR}`")
    st.write(f"- FOLDER resolves to: `{FOLDER}`")
    st.write(f"- ARTIFACTS resolves to: `{ARTIFACTS}`")
    st.write(f"- Does ARTIFACTS exist? `{ARTIFACTS.exists()}`")
    if APP_DIR.exists():
        st.write(f"- Contents of APP_DIR:")
        st.write(sorted(os.listdir(APP_DIR)))
    st.stop()
# ---------------------------------------------------------------------------
# Sidebar — scenario controls
# ---------------------------------------------------------------------------

st.sidebar.header("Scenario controls")

PRESETS = {
    "Custom (use sliders)": None,
    "Business As Usual": {
        "industry_pct": 0,
        "domestic_pct": 0,
        "cycling_2030": None,  # use BAU extrapolation
        "label": "Linear extrapolation of 2015–2019 trends",
    },
    "Manchester Bee Network": {
        "industry_pct": 0,
        "domestic_pct": 0,
        "cycling_2030": 25,
        "label": "Bus franchising + active travel investment",
    },
    "ULEZ + Birmingham CAZ": {
        "industry_pct": 10,
        "domestic_pct": 0,
        "cycling_2030": 18,
        "label": "Charging zones, accelerated petrol/diesel phase-out",
    },
    "Nottingham WPL": {
        "industry_pct": 5,
        "domestic_pct": 0,
        "cycling_2030": 22,
        "label": "Workplace parking levy reducing car commuting",
    },
    "One City (ambitious)": {
        "industry_pct": 60,
        "domestic_pct": 95,
        "cycling_2030": 30,
        "label": "All targets stacked: heat pumps, ULEV, 40% vehicle-mile cut",
    },
}

preset_choice = st.sidebar.selectbox(
    "Preset scenario",
    list(PRESETS.keys()),
    index=0,
    help="Pick a preset to populate the sliders below, or 'Custom' to set them yourself.",
)

# If a preset is chosen, use its values; otherwise use sliders
preset = PRESETS[preset_choice]

st.sidebar.markdown("---")
st.sidebar.markdown("### 2030 reduction targets")
st.sidebar.caption("How much each driver falls between 2023 and 2030.")

industry_default = preset["industry_pct"] if preset else 0
domestic_default = preset["domestic_pct"] if preset else 0

industry_pct = st.sidebar.slider(
    "Industry & Business emissions reduction (%)",
    min_value=0,
    max_value=100,
    value=industry_default,
    step=5,
    help=(
        "Percentage cut to Industry, Commercial, and Public-sector emissions by 2030. "
        "One City Strategy targets ~60% via business decarbonisation."
    ),
)

domestic_pct = st.sidebar.slider(
    "Domestic emissions reduction (%)",
    min_value=0,
    max_value=100,
    value=domestic_default,
    step=5,
    help=(
        "Percentage cut to Domestic emissions by 2030. "
        "One City Strategy targets ~95% via heat pumps + heat networks."
    ),
)

st.sidebar.markdown("### Active travel")

# Cycling default: BAU = whatever 2023 had. Otherwise use preset value or slider.
last_cycling = df_master.iloc[-1].get("Cycling_Percentage", 15.0)
cycling_default = (
    preset["cycling_2030"]
    if preset and preset["cycling_2030"] is not None
    else int(last_cycling)
)

cycling_2030 = st.sidebar.slider(
    "Cycling rate by 2030 (% of population, weekly)",
    min_value=int(last_cycling),
    max_value=40,
    value=cycling_default,
    step=1,
    help=(
        "Share of population cycling at least once per week. "
        "Bristol's 2023 baseline is around 15-18%. "
        "Note: this slider only affects the forecast if cycling was selected by RFECV."
    ),
)

st.sidebar.markdown("---")
forecast_to = st.sidebar.slider(
    "Forecast horizon",
    min_value=2025,
    max_value=2035,
    value=2030,
    step=1,
)

confidence_level = st.sidebar.selectbox(
    "Prediction interval",
    options=[("80%", 0.20), ("90%", 0.10), ("95%", 0.05)],
    format_func=lambda x: x[0],
    index=0,
)
alpha = confidence_level[1]

if preset:
    st.sidebar.info(f"**{preset_choice}**: {preset['label']}")

# ---------------------------------------------------------------------------
# Build feature trajectory from sliders
# ---------------------------------------------------------------------------

def build_feature_trajectory(industry_pct, domestic_pct, cycling_2030, forecast_to):
    """Build a future feature DataFrame that the SARIMAX model can consume.

    Features not directly controlled by sliders are extrapolated linearly
    from the 2015–2019 trend (BAU). Features the slider does control are
    interpolated linearly from the 2023 value to the slider's 2030 value.
    """
    last_year = int(df_master["Year"].max())
    future_years = list(range(last_year + 1, forecast_to + 1))
    n = len(future_years)
    last = df_master.iloc[-1]

    # Linear extrapolation baseline
    trend = df_master[(df_master["Year"] >= 2015) & (df_master["Year"] <= 2019)]
    extrap = {}
    for feat in selected_features:
        if feat in trend.columns:
            slope, intercept = np.polyfit(trend["Year"].values, trend[feat].values, 1)
            extrap[feat] = intercept + slope * np.array(future_years, dtype=float)
        else:
            extrap[feat] = np.full(n, last.get(feat, 0.0))

    df_future = pd.DataFrame(extrap, index=future_years)
    df_future.index.name = "Year"

    # Apply slider overrides only for features that are actually in the model
    if "Industry_Business" in df_future.columns and industry_pct > 0:
        end_val = last["Industry_Business"] * (1 - industry_pct / 100)
        df_future["Industry_Business"] = np.linspace(
            last["Industry_Business"], end_val, n
        )

    if "Domestic" in df_future.columns and domestic_pct > 0:
        end_val = last["Domestic"] * (1 - domestic_pct / 100)
        df_future["Domestic"] = np.linspace(last["Domestic"], end_val, n)

    if "Cycling_Percentage" in df_future.columns:
        df_future["Cycling_Percentage"] = np.linspace(
            last["Cycling_Percentage"], cycling_2030, n
        )

    return df_future


df_future = build_feature_trajectory(
    industry_pct, domestic_pct, cycling_2030, forecast_to
)

# ---------------------------------------------------------------------------
# Forecast
# ---------------------------------------------------------------------------

exog = df_future[selected_features].astype(float)
fc = sarimax_fit.get_forecast(steps=len(exog), exog=exog)
mean = fc.predicted_mean
ci = fc.conf_int(alpha=alpha)

forecast_df = pd.DataFrame({
    "Year": df_future.index,
    "Mean": mean.values,
    "Lower": ci.iloc[:, 0].values,
    "Upper": ci.iloc[:, 1].values,
}).set_index("Year")

# ---------------------------------------------------------------------------
# Headline metrics
# ---------------------------------------------------------------------------

emissions_2005 = df_master[df_master["Year"] == 2005][TARGET_COL].iloc[0]
emissions_last = df_master[TARGET_COL].iloc[-1]
last_year = int(df_master["Year"].max())
end_year = forecast_to

forecast_endpoint = forecast_df.loc[end_year]
pct_vs_2005 = (1 - forecast_endpoint["Mean"] / emissions_2005) * 100
pct_vs_now = (1 - forecast_endpoint["Mean"] / emissions_last) * 100

col1, col2, col3, col4 = st.columns(4)

col1.metric(
    f"Forecast for {end_year}",
    f"{forecast_endpoint['Mean']:,.0f} kt",
    f"{pct_vs_now:+.1f}% vs {last_year}",
)

col2.metric(
    "vs 2005 baseline",
    f"{pct_vs_2005:.1f}% lower",
    f"Baseline: {emissions_2005:,.0f} kt",
)

col3.metric(
    f"{confidence_level[0]} prediction interval",
    f"{forecast_endpoint['Lower']:,.0f} – {forecast_endpoint['Upper']:,.0f}",
    f"Width: {forecast_endpoint['Upper'] - forecast_endpoint['Lower']:,.0f} kt",
)

# Net zero status
gap_to_zero = forecast_endpoint["Mean"]
if gap_to_zero <= 0:
    col4.metric("Net zero?", "✓ Achieved", f"{gap_to_zero:,.0f} kt")
else:
    col4.metric(
        "Gap to net zero",
        f"{gap_to_zero:,.0f} kt",
        "Still above zero",
        delta_color="inverse",
    )

# ---------------------------------------------------------------------------
# Main chart
# ---------------------------------------------------------------------------

st.subheader(f"Emissions trajectory to {end_year}")

fig = go.Figure()

# Historical line
fig.add_trace(go.Scatter(
    x=df_master["Year"],
    y=df_master[TARGET_COL],
    mode="lines+markers",
    name="Historical (DESNZ)",
    line=dict(color="black", width=2),
    marker=dict(size=6),
    hovertemplate="<b>%{x}</b><br>%{y:,.0f} kt CO2e<extra></extra>",
))

# Connect history → forecast visually
forecast_x = [last_year] + list(forecast_df.index)
forecast_y = [emissions_last] + list(forecast_df["Mean"])
forecast_lo = [emissions_last] + list(forecast_df["Lower"])
forecast_hi = [emissions_last] + list(forecast_df["Upper"])

# Confidence band
fig.add_trace(go.Scatter(
    x=forecast_x + forecast_x[::-1],
    y=forecast_hi + forecast_lo[::-1],
    fill="toself",
    fillcolor="rgba(142, 68, 173, 0.15)",
    line=dict(color="rgba(0,0,0,0)"),
    name=f"{confidence_level[0]} prediction interval",
    hoverinfo="skip",
    showlegend=True,
))

# Forecast mean
fig.add_trace(go.Scatter(
    x=forecast_x,
    y=forecast_y,
    mode="lines+markers",
    name=f"Forecast ({preset_choice})",
    line=dict(color="#8e44ad", width=2.5, dash="dash"),
    marker=dict(size=6),
    hovertemplate="<b>%{x}</b><br>%{y:,.0f} kt CO2e<extra></extra>",
))

# 2005 baseline reference line
fig.add_hline(
    y=emissions_2005,
    line_dash="dot",
    line_color="grey",
    annotation_text=f"2005 baseline ({emissions_2005:,.0f} kt)",
    annotation_position="top left",
)

# Net zero line
fig.add_hline(
    y=0,
    line_dash="dot",
    line_color="green",
    annotation_text="Net zero target",
    annotation_position="bottom right",
)

# Mark the target year
fig.add_vline(x=end_year, line_dash="dot", line_color="red", line_width=1)

fig.update_layout(
    height=520,
    xaxis_title="Year",
    yaxis_title="Territorial emissions (kt CO₂e)",
    hovermode="x unified",
    legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
    margin=dict(l=40, r=40, t=40, b=40),
)

st.plotly_chart(fig, use_container_width=True)

# ---------------------------------------------------------------------------
# Honest caveats panel
# ---------------------------------------------------------------------------

with st.expander("⚠️ Modelling caveats — read before drawing conclusions"):
    st.markdown(f"""
    **The model has only {len(selected_features)} features.** RFECV on the pre-COVID
    training data selected: {", ".join(f"`{f}`" for f in selected_features)}.
    Sliders that don't appear in this list (e.g. cycling rate, fuel mix) will
    *not* change the forecast — they're shown for completeness but the SARIMAX
    model isn't using them.

    **Trained on 15 annual rows** (2005–2019, with 2020–2021 held out as COVID
    shock years). At this resolution, the model genuinely can't distinguish
    fine-grained transport-policy effects.

    **Model uncertainty is wider than scenario assumption uncertainty.** In the
    base scenario set, the 80% prediction interval is ~400 kt wide while the
    range across scenarios is ~100 kt — meaning you should treat differences
    between scenarios with caution.

    **Some features in this dashboard are regional proxies**, not Bristol-only
    (e.g. Distance is South West, Bus fares are English non-metropolitan areas).

    For a more robust analysis, you'd want monthly resolution, or a panel of
    comparable UK cities to widen the training set.
    """)

# ---------------------------------------------------------------------------
# Data tables (collapsed by default)
# ---------------------------------------------------------------------------

with st.expander("📊 Show forecast values"):
    display_df = forecast_df.copy()
    display_df.columns = [
        "Mean (kt CO₂e)",
        f"Lower {confidence_level[0]}",
        f"Upper {confidence_level[0]}",
    ]
    st.dataframe(display_df.round(1), use_container_width=True)

with st.expander("🔧 Show input features used by SARIMAX"):
    st.write(f"Future feature values fed to the model:")
    st.dataframe(df_future[selected_features].round(2), use_container_width=True)

# ---------------------------------------------------------------------------
# Footer
# ---------------------------------------------------------------------------

st.markdown("---")
st.caption(
    "Data: DESNZ UK Local Authority emissions (2005–2023), DfT vehicle "
    "registrations, Active Lives cycling survey, ONS bus fare index. | "
    "Model: SARIMAX(1,1,0) with exogenous regressors selected by RFECV."
)
