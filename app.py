
import os
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go

# ==================================================
# WATER ANALYZER - QUALITY INTELLIGENCE DASHBOARD
# ==================================================

st.set_page_config(
    page_title="Water Analyzer | Quality Intelligence",
    page_icon="💧",
    layout="wide",
    initial_sidebar_state="expanded"
)

# -------------------- COLOUR THEME --------------------

NAVY = "#102A43"
TEAL = "#087E8B"
MINT = "#1EB995"
AMBER = "#F4B942"
MUTED = "#627D98"

# -------------------- CUSTOM DESIGN --------------------

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700;800&display=swap');

html, body, [class*="css"] {
    font-family: 'DM Sans', sans-serif;
}

.stApp {
    background: linear-gradient(180deg, #F7FAF9, #EFF5F4);
}

.block-container {
    padding-top: 1.5rem;
    padding-bottom: 2rem;
    max-width: 1500px;
}

[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #102A43, #163F50);
}

[data-testid="stSidebar"] * {
    color: #F4FBFA !important;
}

[data-testid="stSidebar"] [data-baseweb="select"] > div,
[data-testid="stSidebar"] [data-baseweb="multi-select"] > div {
    background: white !important;
    color: #183247 !important;
}

.hero {
    background: linear-gradient(115deg, #102A43, #087E8B);
    padding: 35px;
    border-radius: 22px;
    color: white;
    margin-bottom: 25px;
    box-shadow: 0 12px 30px rgba(16,42,67,0.15);
}

.hero h1 {
    color: white !important;
    font-size: 42px;
    font-weight: 800;
    margin: 0;
}

.hero p {
    color: #D8F2EE !important;
    font-size: 16px;
    margin-top: 10px;
}

.hero-tag {
    color: #72D6C6;
    font-size: 12px;
    letter-spacing: 3px;
    font-weight: 800;
    margin-bottom: 12px;
}

h1, h2, h3, h4 {
    color: #102A43 !important;
}

[data-testid="stMetric"] {
    background: white;
    border: 1px solid #DCE9E6;
    border-left: 4px solid #087E8B;
    padding: 18px;
    border-radius: 15px;
    box-shadow: 0 4px 15px rgba(16,42,67,0.05);
}

[data-testid="stMetricLabel"] {
    color: #627D98 !important;
    font-weight: 600 !important;
}

[data-testid="stMetricValue"] {
    color: #102A43 !important;
    font-weight: 800 !important;
}

div[data-testid="stTabs"] button {
    font-weight: 700;
}

div[data-testid="stTabs"] button[aria-selected="true"] {
    color: #087E8B !important;
    border-bottom: 3px solid #087E8B !important;
}

div[data-testid="stDataFrame"] {
    border: 1px solid #DCE9E6;
    border-radius: 12px;
}

.section-note {
    color: #627D98;
    font-size: 14px;
    margin-bottom: 18px;
}

.footer {
    text-align: center;
    color: #78909C;
    padding: 20px;
    font-size: 12px;
}

.stButton button, .stDownloadButton button {
    border-radius: 10px;
    font-weight: 700;
}
</style>
""", unsafe_allow_html=True)

# -------------------- DATASET LOADING --------------------

AVAILABLE_FILES = [
    "integrity_water_quality_dataset.csv",
    "merged_water_quality_dataset.csv",
    "integrated_water_quality.csv",
    "03_selected_water_quality.csv",
    "04_imputed_water_quality.csv",
    "cleaned_raw_water_quality.csv"
]

@st.cache_data
def load_dataset(file_path):
    return pd.read_csv(file_path, low_memory=False)

existing_files = [
    file for file in AVAILABLE_FILES
    if os.path.isfile(file)
]

# -------------------- SIDEBAR --------------------

with st.sidebar:

    st.markdown("""
    <div style="padding:15px 0;">
        <div style="font-size:42px;">💧</div>
        <div style="font-size:24px;font-weight:800;">
            WATER ANALYZER
        </div>
        <div style="font-size:11px;letter-spacing:3px;color:#72D6C6 !important;">
            QUALITY INTELLIGENCE
        </div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("---")
    st.markdown("### DATA CONTROLS")

    if not existing_files:
        st.error("No supported CSV dataset found.")
        st.info("Keep your CSV files in the same folder as app.py.")
        st.stop()

    selected_file = st.selectbox(
        "Choose Dataset",
        existing_files
    )

    try:
        original_df = load_dataset(selected_file)
    except Exception as error:
        st.error(f"Dataset loading failed: {error}")
        st.stop()

    original_df.columns = (
        original_df.columns.astype(str).str.strip()
    )

    df = original_df.copy()

    station_candidates = [
        col for col in df.columns
        if "station" in col.lower()
    ]

    station_col = (
        station_candidates[0]
        if station_candidates else None
    )

    if station_col:
        stations = sorted(
            df[station_col].dropna().astype(str).unique()
        )

        selected_stations = st.multiselect(
            "Monitoring Stations",
            stations,
            default=stations
        )

        filtered_df = df[
            df[station_col].astype(str).isin(selected_stations)
        ].copy()
    else:
        filtered_df = df.copy()
        st.caption("Station column not detected.")

    st.markdown("---")
    st.caption(f"Active file: {selected_file}")
    st.caption("Python | Pandas | Streamlit | Plotly")

# -------------------- DATA PREPARATION --------------------

numeric_cols = filtered_df.select_dtypes(
    include=np.number
).columns.tolist()

numeric_cols = [
    col for col in numeric_cols
    if filtered_df[col].notna().any()
]

total_rows = len(filtered_df)
total_columns = len(filtered_df.columns)
missing_cells = int(filtered_df.isna().sum().sum())

station_count = (
    filtered_df[station_col].nunique()
    if station_col and not filtered_df.empty else 0
)

total_cells = filtered_df.size

completeness = (
    100 * (total_cells - missing_cells) / total_cells
    if total_cells else 0
)

# -------------------- MAIN HEADER --------------------

st.markdown("""
<div class="hero">
    <div class="hero-tag">
        ENVIRONMENTAL DATA • PYTHON • ANALYTICS
    </div>
    <h1>Water Analyzer</h1>
    <p>
        An interactive workspace for water-quality assessment,
        parameter exploration and environmental data insights.
    </p>
</div>
""", unsafe_allow_html=True)

st.markdown("## System Overview")
st.markdown(
    '<div class="section-note">Live summary of the selected dataset.</div>',
    unsafe_allow_html=True
)

m1, m2, m3, m4 = st.columns(4)

m1.metric("Water Samples", f"{total_rows:,}")
m2.metric("Parameters / Fields", f"{total_columns:,}")
m3.metric("Monitoring Stations", f"{station_count:,}")
m4.metric("Missing Cells", f"{missing_cells:,}")

# -------------------- NAVIGATION --------------------

tab_home, tab_parameters, tab_stations, tab_quality, tab_records, tab_wqi = st.tabs([
    "⌂ Dashboard",
    "◈ Parameter Explorer",
    "⌖ Station Insights",
    "▦ Data Quality",
    "▤ Dataset Records",
    "◎ WQI Module"
])

# ==================================================
# 1. DASHBOARD
# ==================================================

with tab_home:

    st.markdown("## Dataset Overview")
    st.markdown(
        '<div class="section-note">Explore dataset structure and completeness.</div>',
        unsafe_allow_html=True
    )

    left, right = st.columns(2)

    with left:

        st.markdown("### Dataset Profile")

        profile = pd.DataFrame({
            "Property": [
                "Selected File",
                "Total Records",
                "Total Columns",
                "Numerical Parameters",
                "Data Completeness"
            ],
            "Value": [
                selected_file,
                total_rows,
                total_columns,
                len(numeric_cols),
                f"{completeness:.2f}%"
            ]
        })

        st.dataframe(
            profile,
            use_container_width=True,
            hide_index=True
        )

    with right:

        st.markdown("### Data Completeness")

        gauge = go.Figure(
            go.Indicator(
                mode="gauge+number",
                value=completeness,
                number={"suffix": "%"},
                gauge={
                    "axis": {"range": [0, 100]},
                    "bar": {"color": TEAL},
                    "bgcolor": "#34B398",
                    "steps": [
                        {"range": [0, 50], "color": "#DA766D"},
                        {"range": [50, 80], "color": "#CD9A22"},
                        {"range": [80, 100], "color": MINT}
                    ]
                }
            )
        )

        gauge.update_layout(
            height=260,
            margin=dict(l=20, r=20, t=30, b=10)
        )

        st.plotly_chart(
            gauge,
            use_container_width=True
        )

    if station_col and not filtered_df.empty:

        st.markdown("### Samples by Monitoring Station")

        counts = (
            filtered_df[station_col]
            .astype(str)
            .value_counts()
            .head(20)
            .rename_axis("Station")
            .reset_index(name="Samples")
        )

        fig = px.bar(
            counts,
            x="Station",
            y="Samples",
            color="Samples",
            color_continuous_scale=["#B9E5DC", TEAL, NAVY],
            text="Samples"
        )

        fig.update_layout(
            height=400,
            coloraxis_showscale=False,
            xaxis_tickangle=-35
        )

        st.plotly_chart(fig, use_container_width=True)

    st.markdown("### Recent Dataset Records")

    st.dataframe(
        filtered_df.head(10),
        use_container_width=True,
        hide_index=True
    )

# ==================================================
# 2. PARAMETER EXPLORER
# ==================================================

with tab_parameters:

    st.markdown("## Parameter Explorer")
    st.markdown(
        '<div class="section-note">Study numerical water-quality indicators and their distributions.</div>',
        unsafe_allow_html=True
    )

    if numeric_cols:

        parameter = st.selectbox(
            "Select Water Quality Parameter",
            numeric_cols,
            key="main_parameter"
        )

        values = pd.to_numeric(
            filtered_df[parameter],
            errors="coerce"
        ).dropna()

        a, b, c = st.columns(3)

        a.metric("Available Readings", len(values))
        b.metric(
            "Average Value",
            f"{values.mean():.3f}" if not values.empty else "N/A"
        )
        c.metric(
            "Median Value",
            f"{values.median():.3f}" if not values.empty else "N/A"
        )

        col1, col2 = st.columns(2)

        with col1:

            st.markdown("### Value Distribution")

            fig1 = px.histogram(
                filtered_df,
                x=parameter,
                nbins=25,
                color_discrete_sequence=[TEAL]
            )

            fig1.update_layout(height=350)

            st.plotly_chart(fig1, use_container_width=True)

        with col2:

            st.markdown("### Parameter Spread")

            fig2 = px.box(
                filtered_df,
                y=parameter,
                color_discrete_sequence=[AMBER]
            )

            fig2.update_layout(height=350)

            st.plotly_chart(fig2, use_container_width=True)

        st.markdown("### Statistical Summary")

        summary = filtered_df[numeric_cols].describe().T.round(3)

        st.dataframe(
            summary,
            use_container_width=True
        )

        st.markdown("### Compare Parameters")

        selected_parameters = st.multiselect(
            "Choose parameters to compare",
            numeric_cols,
            default=numeric_cols[:min(4, len(numeric_cols))],
            max_selections=8
        )

        if selected_parameters:

            fig3 = px.box(
                filtered_df[selected_parameters],
                color_discrete_sequence=[TEAL, AMBER, "#5B8E7D"]
            )

            fig3.update_layout(height=400)

            st.plotly_chart(fig3, use_container_width=True)

    else:
        st.warning("No numerical parameters detected.")

# ==================================================
# 3. STATION INSIGHTS
# ==================================================

with tab_stations:

    st.markdown("## Station Insights")
    st.markdown(
        '<div class="section-note">Compare water-quality readings across monitoring locations.</div>',
        unsafe_allow_html=True
    )

    if station_col and numeric_cols and not filtered_df.empty:

        parameter = st.selectbox(
            "Select Parameter",
            numeric_cols,
            key="station_parameter"
        )

        station_avg = (
            filtered_df.groupby(station_col)[parameter]
            .mean()
            .dropna()
            .reset_index()
        )

        station_avg.columns = [
            "Station",
            "Average Value"
        ]

        fig4 = px.bar(
            station_avg,
            x="Station",
            y="Average Value",
            color="Average Value",
            color_continuous_scale=["#B9E5DC", TEAL, NAVY]
        )

        fig4.update_layout(
            height=420,
            coloraxis_showscale=False,
            xaxis_tickangle=-35
        )

        st.plotly_chart(fig4, use_container_width=True)

        st.markdown("### Station-wise Parameter Summary")

        station_table = (
            filtered_df.groupby(station_col)[numeric_cols]
            .mean(numeric_only=True)
            .round(3)
        )

        st.dataframe(
            station_table,
            use_container_width=True
        )

    else:
        st.info(
            "Station comparison requires station information "
            "and numerical parameters."
        )

# ==================================================
# 4. DATA QUALITY
# ==================================================

with tab_quality:

    st.markdown("## Data Quality Centre")
    st.markdown(
        '<div class="section-note">Identify incomplete fields and explore parameter relationships.</div>',
        unsafe_allow_html=True
    )

    missing = (
        filtered_df.isna().sum()
        .sort_values(ascending=False)
    )

    missing = missing[missing > 0]

    q1, q2, q3 = st.columns(3)

    q1.metric("Columns with Missing Data", len(missing))
    q2.metric("Missing Cells", missing_cells)
    q3.metric("Completeness", f"{completeness:.2f}%")

    if not missing.empty:

        missing_table = pd.DataFrame({
            "Parameter": missing.index,
            "Missing Values": missing.values,
            "Missing Percentage": (
                missing.values / len(filtered_df) * 100
                if len(filtered_df) else 0
            )
        })

        st.markdown("### Missing Value Distribution")

        fig5 = px.bar(
            missing_table.head(25).sort_values("Missing Values"),
            x="Missing Values",
            y="Parameter",
            orientation="h",
            color="Missing Percentage",
            color_continuous_scale=["#76231B", AMBER, "#C75C5C"]
        )

        fig5.update_layout(
            height=450,
            coloraxis_showscale=False
        )

        st.plotly_chart(fig5, use_container_width=True)

        st.dataframe(
            missing_table,
            use_container_width=True,
            hide_index=True
        )

    else:
        st.success("No missing values found.")

    # CORRELATION HEATMAP

    if len(numeric_cols) >= 2:

        st.markdown("### Parameter Correlation Heatmap")

        st.caption(
            "Correlation shows statistical relationships. "
            "It does not prove cause and effect."
        )

        correlation_cols = numeric_cols[:30]

        correlation = filtered_df[
            correlation_cols
        ].corr()

        fig6 = px.imshow(
            correlation,
            text_auto=".2f",
            aspect="auto",
            color_continuous_scale=[
                "#B85C5C",
                "#19AC19",
                TEAL
            ],
            zmin=-1,
            zmax=1
        )

        fig6.update_layout(height=650)

        st.plotly_chart(
            fig6,
            use_container_width=True
        )

# ==================================================
# 5. DATASET RECORDS
# ==================================================

with tab_records:

    st.markdown("## Dataset Explorer")
    st.markdown(
        '<div class="section-note">Search, inspect and download your dataset.</div>',
        unsafe_allow_html=True
    )

    search = st.text_input(
        "Search Records",
        placeholder="Enter station name or any value..."
    )

    display_df = filtered_df.copy()

    if search.strip():

        mask = display_df.astype(str).apply(
            lambda col: col.str.contains(
                search,
                case=False,
                na=False
            )
        ).any(axis=1)

        display_df = display_df[mask]

    st.caption(
        f"Showing {len(display_df)} of {len(filtered_df)} records"
    )

    st.dataframe(
        display_df,
        use_container_width=True,
        height=450,
        hide_index=True
    )

    csv_data = display_df.to_csv(
        index=False
    ).encode("utf-8")

    st.download_button(
        "⬇ Download Filtered Dataset",
        data=csv_data,
        file_name="water_analyzer_data.csv",
        mime="text/csv"
    )

# ==================================================
# 6. WATER QUALITY INDEX MODULE
# ==================================================

with tab_wqi:

    st.markdown("## Water Quality Index (WQI)")

    st.markdown(
        '<div class="section-note">Planned module for integrated water-quality assessment.</div>',
        unsafe_allow_html=True
    )

    st.warning(
        "WQI calculation is not active in the current version."
    )

    st.markdown("### Planned Calculation Process")

    st.write("""
    1. Select suitable water-quality parameters.
    2. Define the relevant reference standards.
    3. Calculate individual quality ratings.
    4. Assign and normalize parameter weights.
    5. Calculate the weighted arithmetic WQI.
    6. Validate the calculated index.
    """)

    st.info(
        "WQI scores and water-quality classifications will only "
        "be displayed after the calculation methodology and "
        "reference standards are validated."
    )

    st.markdown("### Future Development")

    st.write("""
    - Water Quality Index implementation
    - Water quality classification
    - Machine learning-based analysis
    - Historical and seasonal analysis
    - Real-time monitoring integration
    - Groundwater depletion analysis
    """)

# ==================================================
# FOOTER
# ==================================================

st.markdown("---")

st.markdown("""
<div class="footer">
    WATER ANALYZER | QUALITY INTELLIGENCE<br>
    Environmental Data Analysis • Python • Streamlit
</div>
""", unsafe_allow_html=True)
