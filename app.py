from pathlib import Path
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

st.set_page_config(page_title="Airbnb Stage 2 Explorer", layout="wide")

DATA_CANDIDATES = [
    Path("data/listings.csv"),
    Path("data/listings.csv.gz"),
    Path("listings.csv"),
]


@st.cache_data(show_spinner="Loading listings dataset...")
def load_data() -> pd.DataFrame:
    path = next((p for p in DATA_CANDIDATES if p.exists()), None)
    if path is None:
        raise FileNotFoundError("Could not find listings.csv in data/ or repo root.")
    df = pd.read_csv(path, low_memory=False)
    df["price_num"] = pd.to_numeric(
        df["price"].astype(str).str.replace(r"[$,]", "", regex=True),
        errors="coerce",
    )
    df["has_reviews"] = df["number_of_reviews"].fillna(0) > 0
    df["is_superhost"] = df["host_is_superhost"].map({"t": "Superhost", "f": "Standard"}).fillna("Unknown")
    return df


df = load_data()

st.title("Airbnb Listings — Interactive Stage 2 Explorer")
st.caption("Linked Plotly + Streamlit views built from the Stage 1 audit dataset.")

# --- Sidebar controls ---
st.sidebar.header("Filters")
hoods = sorted(df["neighbourhood_cleansed"].dropna().unique())
selected_hoods = st.sidebar.multiselect("Neighbourhoods", hoods, default=hoods[:6])

room_types = sorted(df["room_type"].dropna().unique())
selected_rooms = st.sidebar.multiselect("Room type", room_types, default=room_types)

superhost_filter = st.sidebar.radio("Host status", ["All", "Superhost", "Standard"], horizontal=True)

price_max_cap = int(np.nanpercentile(df["price_num"].dropna(), 99)) if df["price_num"].notna().any() else 1000
price_range = st.sidebar.slider("Nightly price (USD)", 0, max(price_max_cap, 500), (0, price_max_cap))
include_unpriced = st.sidebar.checkbox("Include listings with missing price", value=False)

max_nights_ui = st.sidebar.slider("Max minimum nights filter", 1, 365, 30)
clip_outliers = st.sidebar.checkbox("Clip extreme tails in distribution chart", value=True)

filtered = df.copy()
if selected_hoods:
    filtered = filtered[filtered["neighbourhood_cleansed"].isin(selected_hoods)]
if selected_rooms:
    filtered = filtered[filtered["room_type"].isin(selected_rooms)]
if superhost_filter != "All":
    filtered = filtered[filtered["is_superhost"] == superhost_filter]

filtered = filtered[filtered["minimum_nights"].fillna(0) <= max_nights_ui]

price_mask = filtered["price_num"].between(price_range[0], price_range[1], inclusive="both")
if include_unpriced:
    filtered = filtered[price_mask | filtered["price_num"].isna()]
else:
    filtered = filtered[price_mask]

# --- KPIs ---
c1, c2, c3, c4 = st.columns(4)
c1.metric("Filtered listings", f"{len(filtered):,}", f"of {len(df):,}")
c2.metric("Median price", f"${filtered['price_num'].median():,.0f}" if filtered["price_num"].notna().any() else "N/A")
c3.metric("Median rating", f"{filtered['review_scores_rating'].median():.2f}" if filtered["review_scores_rating"].notna().any() else "N/A")
zero_rev_pct = (1 - filtered["has_reviews"].mean()) * 100 if len(filtered) else 0.0
c4.metric("Zero-review share", f"{zero_rev_pct:.1f}%")

tab1, tab2, tab3 = st.tabs(["Stage 1 Interactive Charts", "Linked Map & Neighbourhoods", "Data & Export"])

with tab1:
    col_a, col_b = st.columns([1.05, 1.15])

    with col_a:
        st.subheader("1. Missingness Audit (Interactive)")
        scope = st.radio("Missingness scope", ["Filtered selection", "Full dataset"], horizontal=True)
        src = filtered if scope == "Filtered selection" else df
        miss_pct = (src.isna().mean() * 100)
        miss_df = (
            miss_pct[(miss_pct > 0) & (~miss_pct.index.str.startswith("price_quote"))]
            .sort_values(ascending=True)
            .tail(15)
            .reset_index()
        )
        miss_df.columns = ["column", "pct_missing"]
        fig_miss = px.bar(
            miss_df,
            x="pct_missing",
            y="column",
            orientation="h",
            labels={"pct_missing": "Missing (%)", "column": "Column"},
            title="Top 15 Partially/Fully Missing Columns",
        )
        fig_miss.update_traces(hovertemplate="%{y}: %{x:.1f}% missing<extra></extra>")
        st.plotly_chart(fig_miss, use_container_width=True)

    with col_b:
        st.subheader("2. Distribution & Outlier Check (Interactive)")
        metric = st.selectbox(
            "Numeric variable",
            ["price_num", "accommodates", "number_of_reviews", "review_scores_rating", "availability_365", "minimum_nights"],
        )
        chart_kind = st.radio("View", ["Histogram + Median", "Box Plot"], horizontal=True)
        s = filtered[metric].dropna()
        if clip_outliers and len(s) > 0:
            if metric in ("price_num", "number_of_reviews"):
                s = s[s <= s.quantile(0.99)]
            elif metric == "minimum_nights":
                s = s[s <= 30]

        if chart_kind == "Histogram + Median":
            fig_dist = px.histogram(s, nbins=30, labels={"value": metric, "count": "Listings"}, title=f"{metric} distribution")
            if len(s) > 0:
                fig_dist.add_vline(x=float(s.median()), line_dash="dash", line_color="black", annotation_text="Median")
        else:
            fig_dist = px.box(filtered, x="room_type", y=metric, points="outliers", title=f"{metric} by room type")
        st.plotly_chart(fig_dist, use_container_width=True)

with tab2:
    map_df = filtered.dropna(subset=["latitude", "longitude"]).copy()
    color_by = st.selectbox("Color map points by", ["room_type", "price_num", "review_scores_rating", "is_superhost"])

    left, right = st.columns([1.3, 1])
    with left:
        fig_map = px.scatter_map(
            map_df.head(4000),
            lat="latitude",
            lon="longitude",
            color=color_by,
            hover_name="name",
            hover_data=["neighbourhood_cleansed", "room_type", "price_num", "number_of_reviews"],
            zoom=10.5,
            height=500,
            title="Listing Locations (capped at 4,000 points for smooth browser rendering)",
        )
        st.plotly_chart(fig_map, use_container_width=True)

    with right:
        hood_summary = (
            filtered.groupby("neighbourhood_cleansed", as_index=False)
            .agg(listings=("id", "count"), median_price=("price_num", "median"))
            .sort_values("listings", ascending=False)
            .head(12)
        )
        fig_hood = px.bar(
            hood_summary,
            x="listings",
            y="neighbourhood_cleansed",
            color="median_price",
            orientation="h",
            title="Top Neighbourhoods (colored by median price)",
        )
        fig_hood.update_layout(yaxis={"categoryorder": "total ascending"}, height=500)
        st.plotly_chart(fig_hood, use_container_width=True)

with tab3:
    cols_show = ["id", "name", "neighbourhood_cleansed", "room_type", "price_num", "accommodates", "minimum_nights", "number_of_reviews", "review_scores_rating"]
    st.dataframe(filtered[cols_show].head(500), use_container_width=True)
    st.download_button(
        "Download filtered CSV",
        data=filtered[cols_show].to_csv(index=False).encode("utf-8"),
        file_name="filtered_listings.csv",
        mime="text/csv",
    )