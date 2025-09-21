"""
ZERA.app - Streamlit application for Zimbabwe electricity demand forecasting
- Filename: zera_app.py
- Run: streamlit run zera_app.py (inside your zim_energy conda env)

Features:
- Load demo dataset from the project folder if present OR accept CSV upload
- Clean & prepare dataset (Timestamp parsing, demand_kW numeric, province/sector)
- Interactive filters: province, sector, forecast horizon
- Forecast using Prophet (hourly) with confidence intervals
- Interactive Plotly charts with hover tooltips, heatmaps, and summary insights
- Export forecast CSV

Designed for clarity and visuals (emoji headers, clear labels, hover tips).
"""

import streamlit as st
import pandas as pd
import numpy as np
from pathlib import Path
import plotly.express as px
import plotly.graph_objects as go
from prophet import Prophet
import io
import base64
import textwrap
import os

# ---------------------------
# Helpers
# ---------------------------

st.set_page_config(page_title="ZERA — Zimbabwe Energy Forecast", layout="wide", initial_sidebar_state='expanded')

DEMO_PATH = Path(r"C:\Users\Panashe Bwerudza\Desktop\Panashe\Images\life\Globus\Projects\zim_energy_project\data\processed\zesa_report_v3.csv")

@st.cache_data
def try_load_demo(path: Path):
    """Attempt to load the processed dataset. If the path is a folder with .part files
    or not found, return None."""
    try:
        if path.exists() and path.is_file():
            return pd.read_csv(path)
        # sometimes the processed save created a folder with parts (e.g. zesa_report_v3.csv folder)
        folder = path
        if folder.exists() and folder.is_dir():
            parts = sorted(folder.glob('*.part'))
            if parts:
                df_list = [pd.read_csv(p) for p in parts]
                return pd.concat(df_list, ignore_index=True)
    except Exception as e:
        st.warning(f"Could not auto-load demo dataset: {e}")
    return None

@st.cache_data
def load_user_csv(uploaded_file):
    # uploaded_file is a BytesIO from Streamlit
    try:
        return pd.read_csv(uploaded_file)
    except Exception:
        uploaded_file.seek(0)
        return pd.read_csv(uploaded_file, encoding='latin1')

def clean_and_prepare(df: pd.DataFrame) -> pd.DataFrame:
    """Ensure standard columns, parse dates, create hour/day/month/season features."""
    df = df.copy()
    # Standardize columns (lowercase without spaces)
    df.columns = [c.strip() for c in df.columns]

    # Try to find timestamp-like column
    ts_cols = [c for c in df.columns if 'timestamp' in c.lower() or 'date' in c.lower()]
    if ts_cols:
        ts = ts_cols[0]
        try:
            df['Timestamp'] = pd.to_datetime(df[ts])
        except Exception:
            df['Timestamp'] = pd.to_datetime(df[ts], errors='coerce')
    # If no timestamp but hour exists, we'll keep hour
    if 'Timestamp' not in df.columns:
        # look for hour column
        if 'hour' not in df.columns and 'Hour' in df.columns:
            df['hour'] = df['Hour']

    # demand column
    demand_candidates = [c for c in df.columns if 'demand' in c.lower() or 'load' in c.lower()]
    if demand_candidates:
        df.rename(columns={demand_candidates[0]: 'demand_kW'}, inplace=True)
    # province/sector
    if 'province' not in df.columns:
        # try to detect
        provs = [c for c in df.columns if 'province' in c.lower()]
        if provs:
            df.rename(columns={provs[0]: 'province'}, inplace=True)
    if 'sector' not in df.columns:
        secs = [c for c in df.columns if 'sector' in c.lower()]
        if secs:
            df.rename(columns={secs[0]: 'sector'}, inplace=True)

    # Ensure demand numeric
    if 'demand_kW' in df.columns:
        df['demand_kW'] = pd.to_numeric(df['demand_kW'], errors='coerce')

    # If Timestamp exists, extract hour/day/month
    if 'Timestamp' in df.columns:
        df['hour'] = df['Timestamp'].dt.hour
        df['day'] = df['Timestamp'].dt.date
        df['day_of_week'] = df['Timestamp'].dt.dayofweek
        df['month'] = df['Timestamp'].dt.month
    else:
        # if no timestamp but hour exists, ensure hour is integer
        if 'hour' in df.columns:
            df['hour'] = pd.to_numeric(df['hour'], errors='coerce')

    # fill missing province/sector with Unknown to allow grouping
    if 'province' not in df.columns:
        df['province'] = 'Unknown'
    else:
        df['province'] = df['province'].astype(str)
    if 'sector' not in df.columns:
        df['sector'] = 'Unknown'
    else:
        df['sector'] = df['sector'].astype(str)

    # season column if missing
    if 'season' not in df.columns and 'month' in df.columns:
        # simple southern-hemisphere seasons mapping
        def month_to_season(m):
            if m in [12,1,2]:
                return 'Summer'
            if m in [3,4,5]:
                return 'Autumn'
            if m in [6,7,8]:
                return 'Winter'
            return 'Spring'
        df['season'] = df['month'].apply(lambda x: month_to_season(int(x)) if not pd.isna(x) else 'Unknown')

    return df

@st.cache_data
def aggregate_hourly(df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate to hourly total (summing across provinces/sectors) and also keep province/sector breakdowns."""
    # If Timestamp present, group by Timestamp, else by hour
    df = df.copy()
    if 'Timestamp' in df.columns:
        agg = df.groupby('Timestamp')['demand_kW'].sum().reset_index().rename(columns={'Timestamp':'ds','demand_kW':'y'})
    else:
        # assume hourly 0..23 template
        if 'hour' in df.columns:
            agg = df.groupby('hour')['demand_kW'].sum().reset_index().rename(columns={'hour':'ds','demand_kW':'y'})
            # convert ds to datetime for plotting
            agg['ds'] = pd.to_datetime('2020-01-01') + pd.to_timedelta(agg['ds'], unit='h')
        else:
            raise ValueError('No Timestamp or hour column to aggregate')
    return agg

# ---------------------------
# App UI
# ---------------------------

st.title("⚡ ZERA — Zimbabwe Electricity Demand Forecast")
st.markdown("A compact interactive forecasting dashboard for energy planners. Choose data, select province/sector, and run forecasts.")

with st.sidebar:
    st.header("Data source")
    uploaded = st.file_uploader("Upload CSV (optional)", type=['csv'], help="Upload a CSV with columns like Timestamp, demand_kW, province, sector")
    use_demo = st.button("Load demo dataset from project path")
    st.markdown("Or use the uploaded file. If neither is provided, a small demo will be created.")
    st.divider()
    st.header("Forecast settings")
    fh_hours = st.number_input("Forecast horizon (hours)", min_value=1, max_value=24*30, value=24, step=1)
    retrain_btn = st.button("Run Forecast")
    st.divider()
    st.markdown("\n---\nMade for: Ministry of Energy — Zimbabwe.\nDesigned for clarity and action: hover the charts for details.")

# ---------------------------
# Load data
# ---------------------------

data_load_state = st.text('Loading data...')
if uploaded is not None:
    raw_df = load_user_csv(uploaded)
    data_load_state.success('Loaded uploaded file')
elif use_demo:
    demo = try_load_demo(DEMO_PATH)
    if demo is None:
        st.warning('Demo dataset not found at expected path. Please upload your CSV or place the processed CSV at the demo path.')
        raw_df = pd.DataFrame()
    else:
        raw_df = demo
        data_load_state.success('Loaded demo dataset from project path')
else:
    # create a tiny demo (4 provinces x 3 sectors x 24 hours) if nothing provided
    st.info('No dataset provided — generating a small demo sample (for UI testing).')
    hours = list(range(24))
    rows = []
    provinces = ['Harare','Bulawayo','Gweru','Mutare']
    sectors = ['Residential','Industrial','Commercial']
    np.random.seed(42)
    for p in provinces:
        for s in sectors:
            base = 100 + 50 * (0 if s=='Residential' else (1 if s=='Industrial' else 0.5))
            for h in hours:
                demand = base + 30*np.sin(2*np.pi*(h/24)) + np.random.randn()*10
                rows.append({'Timestamp': pd.Timestamp('2020-01-01') + pd.Timedelta(hours=h),
                             'demand_kW': max(10, demand), 'province': p, 'sector': s})
    raw_df = pd.DataFrame(rows)
    data_load_state.success('Demo data generated')

# ---------------------------
# Preprocess
# ---------------------------
if raw_df.empty:
    st.warning('No data to show. Upload CSV or place demo file and reload.')
    st.stop()

with st.spinner('Cleaning & preparing data...'):
    df_clean = clean_and_prepare(raw_df)

# Show top of data
st.subheader('Dataset preview')
col1, col2 = st.columns([2,1])
with col1:
    st.dataframe(df_clean.head(100))
with col2:
    st.metric('Rows', len(df_clean))
    st.metric('Unique provinces', df_clean['province'].nunique())
    st.metric('Unique sectors', df_clean['sector'].nunique())

# ---------------------------
# Filters for visualisation
# ---------------------------
provs = sorted(df_clean['province'].unique())
secs = sorted(df_clean['sector'].unique())
sel_prov = st.selectbox('Select province', options=['All'] + provs, index=0)
sel_sec = st.selectbox('Select sector', options=['All'] + secs, index=0)

# Filtered df
df_vis = df_clean.copy()
if sel_prov != 'All':
    df_vis = df_vis[df_vis['province'] == sel_prov]
if sel_sec != 'All':
    df_vis = df_vis[df_vis['sector'] == sel_sec]

# ---------------------------
# Quick visualizations & insights
# ---------------------------
st.markdown('### 🔎 Overview & Insights')
col1, col2 = st.columns(2)
with col1:
    # total demand by province
    prov_summary = df_clean.groupby('province')['demand_kW'].sum().reset_index().sort_values('demand_kW', ascending=False)
    fig_prov = px.bar(prov_summary, x='province', y='demand_kW', labels={'demand_kW':'Total demand (kW)'}, title='Total demand by province')
    fig_prov.update_traces(hovertemplate='Province: %{x}<br>Total demand: %{y:.2f} kW')
    st.plotly_chart(fig_prov, use_container_width=True)
with col2:
    sector_summary = df_clean.groupby('sector')['demand_kW'].sum().reset_index().sort_values('demand_kW', ascending=False)
    fig_sec = px.pie(sector_summary, names='sector', values='demand_kW', title='Demand share by sector')
    st.plotly_chart(fig_sec, use_container_width=True)

# Peak hours
st.markdown('### ⏱️ Peak hours (average)')
ph = df_vis.groupby('hour')['demand_kW'].mean().reset_index()
if ph.empty:
    st.info('No hourly data available to compute peak hours.')
else:
    fig_ph = px.line(ph, x='hour', y='demand_kW', markers=True, title='Average demand by hour')
    fig_ph.update_traces(hovertemplate='Hour: %{x}<br>Avg demand: %{y:.2f} kW')
    st.plotly_chart(fig_ph, use_container_width=True)
    peak_hour = ph.loc[ph['demand_kW'].idxmax()]
    st.info(f"Peak hour (avg): {int(peak_hour['hour'])}:00 — {peak_hour['demand_kW']:.1f} kW")

# Seasonal heatmap (province/sector)
st.markdown('### 🌡️ Seasonal demand heatmap')
heat_df = df_clean.groupby(['province','sector','season'])['demand_kW'].mean().reset_index()
if not heat_df.empty:
    # pivot for selected province
    if sel_prov != 'All':
        hdf = heat_df[heat_df['province']==sel_prov]
    else:
        hdf = heat_df.groupby(['sector','season'])['demand_kW'].mean().reset_index()
        hdf['province'] = 'All'
    pivot = hdf.pivot_table(index='sector', columns='season', values='demand_kW')
    fig_heat = px.imshow(pivot, text_auto='.1f', title=f'Seasonal demand (kW) — {sel_prov if sel_prov!="All" else "All provinces"}')
    st.plotly_chart(fig_heat, use_container_width=True)

# ---------------------------
# Forecasting section
# ---------------------------
st.markdown('## 🔮 Forecasting')
st.write('Select province & sector on the left then click **Run Forecast** in the sidebar.')

if retrain_btn:
    with st.spinner('Preparing data for forecasting...'):
        # Prepare series for the selected province & sector
        df_fore = df_clean.copy()
        if sel_prov != 'All':
            df_fore = df_fore[df_fore['province'] == sel_prov]
        if sel_sec != 'All':
            df_fore = df_fore[df_fore['sector'] == sel_sec]

        # We want an hourly series. If we have Timestamp with many days, use that.
        if 'Timestamp' in df_fore.columns and df_fore['Timestamp'].nunique() > 1:
            ts_agg = df_fore.groupby('Timestamp')['demand_kW'].sum().reset_index().rename(columns={'Timestamp':'ds','demand_kW':'y'})
        else:
            # otherwise aggregate by hour-of-day and repeat across days to make at least 48 rows
            if 'hour' in df_fore.columns:
                hour_agg = df_fore.groupby('hour')['demand_kW'].mean().reset_index()
                # repeat 7 days
                repeats = max(2, int(np.ceil(48 / len(hour_agg))))
                rep = pd.concat([hour_agg.assign(day=i) for i in range(repeats)], ignore_index=True)
                rep['ds'] = pd.to_datetime('2020-01-01') + pd.to_timedelta(rep['day'], unit='d') + pd.to_timedelta(rep['hour'], unit='h')
                rep['y'] = rep['demand_kW']
                ts_agg = rep[['ds','y']]
            else:
                st.error('Insufficient time information to build hourly series; upload dataset with Timestamp.')
                st.stop()

    with st.spinner('Fitting Prophet model (may take a moment)...'):
        m = Prophet(daily_seasonality=True, weekly_seasonality=True, yearly_seasonality=False)
        try:
            m.fit(ts_agg.rename(columns={'ds':'ds','y':'y'}))
        except Exception as e:
            st.error(f'Prophet failed: {e}')
            st.stop()

        future = m.make_future_dataframe(periods=int(fh_hours), freq='H')
        forecast = m.predict(future)

    st.success('Forecast complete — interactive plot below')

    # Interactive forecast plot (Plotly)
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=forecast['ds'], y=forecast['yhat'], mode='lines+markers', name='Forecast', hovertemplate='Time: %{x}<br>Forecast: %{y:.2f} kW'))
    fig.add_trace(go.Scatter(x=forecast['ds'], y=forecast['yhat_upper'], mode='lines', name='Upper CI', line=dict(width=0), hoverinfo='skip'))
    fig.add_trace(go.Scatter(x=forecast['ds'], y=forecast['yhat_lower'], mode='lines', name='Lower CI', line=dict(width=0), hoverinfo='skip', fill='tonexty', fillcolor='rgba(173,216,230,0.2)'))
    fig.update_layout(title=f'Forecast — {sel_prov} | {sel_sec}', xaxis_title='Datetime', yaxis_title='Demand (kW)', hovermode='x unified', height=500)
    st.plotly_chart(fig, use_container_width=True)

    # Forecast summary stats
    fh_df = forecast[['ds','yhat','yhat_lower','yhat_upper']].tail(int(fh_hours)).reset_index(drop=True)
    st.markdown('### Forecast (next {} hours)'.format(fh_hours))
    st.dataframe(fh_df)

    # Download forecast CSV
    csv = fh_df.to_csv(index=False)
    b64 = base64.b64encode(csv.encode()).decode()
    href = f'<a href="data:file/csv;base64,{b64}" download="forecast_{sel_prov}_{sel_sec}.csv">Download forecast CSV</a>'
    st.markdown(href, unsafe_allow_html=True)

    # Simple recommendation insight
    max_pred = fh_df.loc[fh_df['yhat'].idxmax()]
    st.success(f"Highest predicted demand in the horizon: {max_pred['yhat']:.1f} kW at {max_pred['ds']}")

# ---------------------------
# Footer / small tips
# ---------------------------
st.markdown('---')
st.markdown('**Tips:** Use the upload box to bring real ZESA/utility CSVs. Forecasts shown here are illustrative — for production use, validate and retrain frequently.')

# End of file
