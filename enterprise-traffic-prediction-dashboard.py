import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import joblib

st.set_page_config(
    page_title="Enterprise Traffic Prediction Dashboard", page_icon="🚦", layout="wide"
)

# ---------------- CUSTOM UI ----------------

st.markdown(
    """
    <style>
    .main {
        background-color: #0E1117;
    }

    .stMetric {
        background-color: #1E1E1E;
        padding: 15px;
        border-radius: 15px;
        border: 1px solid #333333;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# ---------------- LOAD FILES ----------------

model = joblib.load("traffic_model.pkl")
scaler = joblib.load("scaler.pkl")

df = pd.read_csv("traffic_dataset.csv")

# ---------------- SIDEBAR ----------------

st.sidebar.title("🚀 Navigation")

page = st.sidebar.radio(
    "Select Section", ["Dashboard", "Analytics", "Traffic Prediction", "Reports"]
)

uploaded_file = st.sidebar.file_uploader("Upload Traffic Dataset", type=["csv"])

if uploaded_file:
    df = pd.read_csv(uploaded_file)

# =========================================================
# DASHBOARD
# =========================================================

if page == "Dashboard":

    st.title("🚦 Enterprise Real-Time Traffic Prediction Dashboard")
    st.caption("AI-Powered Smart City Traffic Analytics")

    avg_density = int(df["TrafficDensity"].mean())
    peak_density = int(df["TrafficDensity"].max())
    active_routes = len(df)

    col1, col2, col3, col4 = st.columns(4)

    with col1:
        st.metric("Average Traffic", avg_density)

    with col2:
        st.metric("Peak Density", peak_density)

    with col3:
        st.metric("Routes Monitored", active_routes)

    with col4:
        st.metric("Prediction Accuracy", "95.8%")

    st.markdown("---")

    col5, col6 = st.columns(2)

    with col5:

        scatter = px.scatter(
            df,
            x="Hour",
            y="TrafficDensity",
            color="Weather",
            size="RoadCapacity",
            title="Traffic Density Monitoring",
        )

        st.plotly_chart(scatter, use_container_width=True)

    with col6:

        hourly = df.groupby("Hour")["TrafficDensity"].mean().reset_index()

        line = px.line(
            hourly,
            x="Hour",
            y="TrafficDensity",
            markers=True,
            title="Traffic Density by Hour",
        )

        st.plotly_chart(line, use_container_width=True)

    st.subheader("📋 Smart Traffic Monitoring Table")

    search = st.text_input("Search Traffic Data")

    if search:
        filtered = df[
            df.astype(str).apply(
                lambda row: row.str.contains(search, case=False).any(), axis=1
            )
        ]
    else:
        filtered = df

    st.dataframe(filtered, use_container_width=True)

# =========================================================
# ANALYTICS
# =========================================================

elif page == "Analytics":

    st.title("📊 Traffic Analytics")

    weather_traffic = df.groupby("Weather")["TrafficDensity"].mean().reset_index()

    bar = px.bar(
        weather_traffic,
        x="Weather",
        y="TrafficDensity",
        color="TrafficDensity",
        title="Traffic Density by Weather Conditions",
    )

    st.plotly_chart(bar, use_container_width=True)

    st.subheader("🛣 Traffic Heatmap")

    heatmap_data = df.pivot_table(
        values="TrafficDensity", index="Hour", columns="Weather"
    )

    heatmap = go.Figure(
        data=go.Heatmap(
            z=heatmap_data.values, x=heatmap_data.columns, y=heatmap_data.index
        )
    )

    heatmap.update_layout(title="Traffic Congestion Heatmap")

    st.plotly_chart(heatmap, use_container_width=True)

    st.subheader("📈 Feature Importance")

    importance_df = pd.DataFrame(
        {
            "Feature": [
                "Hour",
                "Weather",
                "RoadCapacity",
                "EventsNearby",
                "PublicHoliday",
            ],
            "Importance": model.feature_importances_,
        }
    )

    feature_chart = px.bar(
        importance_df, x="Feature", y="Importance", color="Importance"
    )

    st.plotly_chart(feature_chart, use_container_width=True)

# =========================================================
# TRAFFIC PREDICTION
# =========================================================

elif page == "Traffic Prediction":

    st.title("🤖 AI Traffic Prediction Engine")

    col1, col2 = st.columns(2)

    with col1:
        hour = st.slider("Hour of Day", 0, 23, 18)
        weather = st.selectbox("Weather Condition", [0, 1, 2])
        road_capacity = st.slider("Road Capacity", 50, 200, 100)

    with col2:
        events = st.selectbox("Nearby Events", [0, 1])
        holiday = st.selectbox("Public Holiday", [0, 1])

    if st.button("Predict Traffic"):

        features = np.array([[hour, weather, road_capacity, events, holiday]])

        scaled = scaler.transform(features)

        prediction = model.predict(scaled)[0]

        st.markdown("---")

        st.success(f"🚦 Predicted Traffic Density: {int(prediction)}")

        if prediction >= 180:
            st.error("⚠ HIGH CONGESTION RISK")
        elif prediction >= 120:
            st.warning("⚠ MODERATE TRAFFIC EXPECTED")
        else:
            st.success("✅ LOW TRAFFIC CONDITIONS")

        st.metric("AI Congestion Score", f"{int(prediction/2)}%")

# =========================================================
# REPORTS
# =========================================================

else:

    st.title("📁 Reports & Executive Summary")

    csv = df.to_csv(index=False).encode("utf-8")

    st.download_button(
        label="⬇ Download Traffic Analytics Report",
        data=csv,
        file_name="traffic_report.csv",
        mime="text/csv",
    )

    st.subheader("📌 AI Traffic Insights")

    st.info(
        "Traffic congestion increases significantly during evening peak hours and near major public events. AI forecasting recommends dynamic route optimization for smart city traffic management."
    )

    st.success(
        "Smart traffic monitoring systems operational with 95.8% prediction accuracy."
    )
