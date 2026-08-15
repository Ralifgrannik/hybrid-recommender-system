from __future__ import annotations

import os

import requests
import streamlit as st

API_URL = os.getenv("API_URL", "http://localhost:8000")

st.set_page_config(page_title="Hybrid Recommender", page_icon="🎬", layout="wide")
st.title("🎬 Hybrid Recommender System")
st.caption("ALS + content retrieval + popularity fallback + diversity reranking")

with st.sidebar:
    user_id = st.number_input("User ID", min_value=1, value=1, step=1)
    limit = st.slider("Recommendations", min_value=3, max_value=20, value=10)
    diversity = st.slider("Diversity", min_value=0.0, max_value=0.5, value=0.15, step=0.05)
    preferred_genres = st.multiselect(
        "Cold-start genres",
        ["Action", "Adventure", "Comedy", "Crime", "Drama", "Mystery", "Romance", "Sci-Fi"],
    )
    run = st.button("Recommend", type="primary", use_container_width=True)

if run:
    try:
        response = requests.get(
            f"{API_URL}/v1/recommendations/{int(user_id)}",
            params={"limit": limit, "diversity": diversity, "genres": preferred_genres},
            timeout=10,
        )
        response.raise_for_status()
        payload = response.json()
    except requests.RequestException as error:
        st.error(f"Recommendation API is unavailable: {error}")
    else:
        left, middle, right = st.columns(3)
        left.metric("Model", payload["model_version"])
        middle.metric("Retrieval", payload["retrieval_backend"])
        right.metric("Cache", payload["cache"])
        if payload["cold_start"]:
            st.info("Unknown user: recommendations use genre preferences and popularity.")
        for rank, item in enumerate(payload["recommendations"], start=1):
            with st.container(border=True):
                title_column, score_column = st.columns([4, 1])
                title_column.subheader(f"{rank}. {item['title']}")
                title_column.caption(" · ".join(item["genres"]))
                score_column.metric("score", f"{item['score']:.3f}")
                st.caption(f"primary signal: {item['reason']}")
else:
    st.info("Choose a user and request recommendations. Try user 999 for cold start.")
