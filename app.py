# app.py
import streamlit as st
import pandas as pd
import plotly.express as px

st.set_page_config(page_title="Netflix EDA Dashboard", layout="wide")

@st.cache_data
def load_data():
    df = pd.read_csv("data/raw/netflix_titles.csv")
    return df

df = load_data()

# --- Sidebar filters (fast UI first) ---
st.sidebar.header("Filters")
year_range = st.sidebar.slider(
    "Release year", int(df["release_year"].min()), int(df["release_year"].max()),
    (2010, 2021)
)
content_type = st.sidebar.multiselect("Type", df["type"].unique(), default=list(df["type"].unique()))

filtered = df[
    df["release_year"].between(*year_range) & df["type"].isin(content_type)
]
# --- KPI row ---
col1, col2, col3 = st.columns(3)
col1.metric("Total Titles", f"{len(filtered):,}")
col2.metric("Movies", f"{(filtered['type']=='Movie').sum():,}")
col3.metric("TV Shows", f"{(filtered['type']=='TV Show').sum():,}")

# --- Charts ---
st.subheader("Content Added Over Time")
yearly = filtered.groupby(["release_year", "type"]).size().reset_index(name="count")
fig = px.line(yearly, x="release_year", y="count", color="type", markers=True)
st.plotly_chart(fig, use_container_width=True)

st.subheader("Top Genres")
# split the comma-separated 'listed_in' column
genres = filtered["listed_in"].str.split(", ").explode().value_counts().head(10)
st.bar_chart(genres)