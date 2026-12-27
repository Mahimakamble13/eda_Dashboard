import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go

# ---------------- Page Config ----------------
st.set_page_config(
    page_title="Credit Card Fraud EDA",
    page_icon="💳",
    layout="wide"
)

# ---------------- Data Loading ----------------
@st.cache_data
def load_data():
    df = pd.read_csv("data/raw/creditcard.csv")
    df["Hour"] = (df["Time"] / 3600) % 24
    return df

@st.cache_data
def get_feature_correlations(df):
    return df.corr()["Class"].drop("Class").sort_values()

df = load_data()
corr = get_feature_correlations(df)

# ---------------- Sidebar Filters ----------------
st.sidebar.header("🔎 Filters")
max_amount = int(df["Amount"].max())
amount_range = st.sidebar.slider(
    "Transaction Amount ($)",
    0, max_amount,
    (0, min(2500, max_amount))
)
hour_range = st.sidebar.slider(
    "Hour of Day (0–24)",
    0.0, 24.0, (0.0, 24.0), step=1.0
)

filtered = df[
    df["Amount"].between(*amount_range) &
    df["Hour"].between(*hour_range)
]

# ---------------- Header ----------------
st.title("💳 Credit Card Fraud — EDA Dashboard")
st.caption(
    "Exploratory analysis of 284,807 transactions. "
    "Note: V1–V28 are anonymized PCA features, so insights focus on "
    "Class imbalance, Amount, Time-of-day, and feature signals."
)

# ---------------- KPI Row ----------------
total = len(filtered)
frauds = int((filtered["Class"] == 1).sum())
fraud_rate = (frauds / total * 100) if total > 0 else 0
avg_fraud_amt = filtered.loc[filtered["Class"] == 1, "Amount"].mean()
avg_normal_amt = filtered.loc[filtered["Class"] == 0, "Amount"].mean()

c1, c2, c3, c4 = st.columns(4)
c1.metric("Transactions", f"{total:,}")
c2.metric("Fraud Cases", f"{frauds:,}")
c3.metric("Fraud Rate", f"{fraud_rate:.3f}%")
c4.metric(
    "Avg Amount (Fraud vs Normal)",
    f"${avg_fraud_amt:.2f}" if pd.notna(avg_fraud_amt) else "N/A",
    delta=f"vs ${avg_normal_amt:.2f} normal" if pd.notna(avg_normal_amt) else None,
    delta_color="off"
)

st.divider()

# ---------------- Tabs ----------------
tab1, tab2, tab3, tab4 = st.tabs([
    "📊 Imbalance Overview",
    "💰 Amount Analysis",
    "🕒 Time Patterns",
    "🔬 PCA Feature Signals"
])

# ---- Tab 1: Imbalance ----
with tab1:
    col_a, col_b = st.columns([1, 1])

    with col_a:
        st.subheader("Class Distribution")
        counts = filtered["Class"].value_counts().reset_index()
        counts.columns = ["Class", "Count"]
        counts["Label"] = counts["Class"].map({0: "Normal (0)", 1: "Fraud (1)"})
        fig = px.bar(
            counts, x="Label", y="Count", color="Label",
            color_discrete_map={"Normal (0)": "#4C78A8", "Fraud (1)": "#E45756"},
            text="Count", template="plotly_dark"
        )
        fig.update_traces(textposition="outside")
        st.plotly_chart(fig, use_container_width=True)

    with col_b:
        st.subheader("Share of Transactions")
        pie = px.pie(
            counts, names="Label", values="Count", hole=0.55,
            color="Label",
            color_discrete_map={"Normal (0)": "#4C78A8", "Fraud (1)": "#E45756"},
            template="plotly_dark"
        )
        st.plotly_chart(pie, use_container_width=True)

    st.info(
        f"**Key Finding:** Fraud accounts for only **{fraud_rate:.3f}%** "
        f"({frauds:,} out of {total:,}) of filtered transactions. "
        "This extreme imbalance means accuracy alone is a misleading metric — "
        "precision, recall, and AUC-ROC matter more for modeling."
    )

# ---- Tab 2: Amount ----
with tab2:
    st.subheader("Transaction Amount Distribution by Class")
    fig = px.histogram(
        filtered, x="Amount", color="Class",
        barmode="overlay", opacity=0.7, nbins=60,
        color_discrete_map={0: "#4C78A8", 1: "#E45756"},
        labels={"Class": "Class (0=Normal, 1=Fraud)"},
        template="plotly_dark"
    )
    st.plotly_chart(fig, use_container_width=True)

    col_a, col_b = st.columns(2)
    with col_a:
        st.subheader("Amount Summary by Class")
        stats = filtered.groupby("Class")["Amount"].describe().round(2)
        st.dataframe(stats, use_container_width=True)
    with col_b:
        st.subheader("Fraud Amounts (Box Plot)")
        fig_box = px.box(
            filtered, x="Class", y="Amount", color="Class",
            color_discrete_map={0: "#4C78A8", 1: "#E45756"},
            template="plotly_dark"
        )
        st.plotly_chart(fig_box, use_container_width=True)

# ---- Tab 3: Time ----
with tab3:
    st.subheader("Transaction Density by Hour of Day — Normal vs Fraud")
    fig = px.histogram(
        filtered, x="Hour", color="Class",
        nbins=48, barmode="overlay", opacity=0.65,
        histnorm="density",
        color_discrete_map={0: "#4C78A8", 1: "#E45756"},
        labels={"Class": "Class (0=Normal, 1=Fraud)"},
        template="plotly_dark"
    )
    st.plotly_chart(fig, use_container_width=True)

    st.subheader("Fraud Count by Hour")
    fraud_hour = (
        filtered[filtered["Class"] == 1]
        .groupby(filtered["Hour"].round().astype(int))
        .size()
        .reset_index(name="Fraud Count")
        .rename(columns={"Hour": "Hour"})
    )
    fig2 = px.bar(
        fraud_hour, x="Hour", y="Fraud Count",
        color="Fraud Count", color_continuous_scale="Reds",
        template="plotly_dark"
    )
    st.plotly_chart(fig2, use_container_width=True)

# ---- Tab 4: PCA Signals ----
with tab4:
    st.subheader("Top 10 Features Correlated with Fraud (Full Dataset)")
    top_feats = corr.abs().sort_values(ascending=False).head(10).index.tolist()

    corr_df = corr.loc[top_feats].reset_index()
    corr_df.columns = ["Feature", "Correlation"]
    corr_df["Direction"] = np.where(corr_df["Correlation"] >= 0, "Positive", "Negative")

    fig = px.bar(
        corr_df, x="Correlation", y="Feature", orientation="h",
        color="Direction",
        color_discrete_map={"Positive": "#E45756", "Negative": "#4C78A8"},
        template="plotly_dark"
    )
    fig.update_layout(yaxis={"categoryorder": "total ascending"})
    st.plotly_chart(fig, use_container_width=True)

    st.subheader("Correlation Heatmap — Top Features + Class")
    heat_df = df[top_feats + ["Class"]].corr()
    fig_heat = px.imshow(
        heat_df, text_auto=".2f", aspect="auto",
        color_continuous_scale="RdBu_r", zmin=-1, zmax=1,
        template="plotly_dark"
    )
    st.plotly_chart(fig_heat, use_container_width=True)

    st.warning(
        "⚠️ V1–V28 are anonymized PCA components. Strong correlations "
        "(e.g., V14, V17, V12) indicate **predictive signal for ML models**, "
        "not direct business meaning."
    )

# ---------------- Footer / Data Preview ----------------
st.divider()
with st.expander("📄 View Raw Data Sample (first 100 rows)"):
    st.dataframe(filtered.head(100), use_container_width=True)