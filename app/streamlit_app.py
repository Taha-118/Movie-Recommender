"""
Streamlit front-end for the movie recommender.

Run with:  streamlit run app/streamlit_app.py
(run from the project root so the `src` package and `data/` folder resolve)

Poster rendering uses the free TMDB image API — set TMDB_API_KEY as an
environment variable to enable it (get one free at
https://www.themoviedb.org/settings/api). Without a key, a placeholder
poster is shown so the app still runs end-to-end.
"""
import os
import sys

import requests
import streamlit as st

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.content_based import ContentBasedRecommender
from src.collaborative import CollaborativeRecommender
from src.hybrid import HybridRecommender

TMDB_API_KEY = os.environ.get("TMDB_API_KEY", "")
PLACEHOLDER_POSTER = "https://placehold.co/300x450?text=No+Poster"


@st.cache_resource(show_spinner="Loading recommendation models...")
def get_models():
    content_model = ContentBasedRecommender()
    collab_model = CollaborativeRecommender()
    hybrid_model = HybridRecommender()
    return content_model, collab_model, hybrid_model


def fetch_poster(tmdb_movie_id: int) -> str:
    if not TMDB_API_KEY:
        return PLACEHOLDER_POSTER
    try:
        resp = requests.get(
            f"https://api.themoviedb.org/3/movie/{tmdb_movie_id}",
            params={"api_key": TMDB_API_KEY},
            timeout=5,
        )
        resp.raise_for_status()
        poster_path = resp.json().get("poster_path")
        if poster_path:
            return f"https://image.tmdb.org/t/p/w300{poster_path}"
    except requests.RequestException:
        pass
    return PLACEHOLDER_POSTER


def render_results(df, title_col="title", score_col=None, poster_ids=None):
    cols = st.columns(len(df))
    for i, (_, row) in enumerate(df.iterrows()):
        with cols[i]:
            poster_id = poster_ids[i] if poster_ids is not None else None
            st.image(fetch_poster(poster_id), use_container_width=True)
            st.markdown(f"**{row[title_col]}**")
            if score_col:
                st.caption(f"{score_col}: {row[score_col]}")


def main():
    st.set_page_config(page_title="Movie Recommender", page_icon="🎬", layout="wide")
    st.title("🎬 AI-Powered Movie Recommendation System")
    st.caption(
        "Hybrid engine: content-based (TF-IDF + cosine similarity) "
        "blended with collaborative filtering (SVD matrix factorization)."
    )

    content_model, collab_model, hybrid_model = get_models()
    all_titles = sorted(content_model.df["title"].tolist())

    mode = st.sidebar.radio(
        "Recommendation mode",
        ["Hybrid (recommended)", "Content-based only", "Collaborative only"],
    )
    top_n = st.sidebar.slider("Number of recommendations", 3, 15, 8)

    if mode == "Collaborative only":
        user_id = st.sidebar.selectbox("User ID", collab_model.user_ids)
        if st.button("Get recommendations"):
            recs = collab_model.recommend_for_user(
                user_id, top_n=top_n, movies_df=content_model.df
            )
            st.subheader(f"Predicted top picks for user {user_id}")
            render_results(
                recs, title_col="title", score_col="predicted_rating",
                poster_ids=recs["movieId"].tolist(),
            )
    else:
        movie_title = st.selectbox("Pick a movie you like", all_titles)
        if mode == "Hybrid (recommended)":
            user_id = st.sidebar.selectbox("User ID", collab_model.user_ids)

        if st.button("Get recommendations"):
            if mode == "Content-based only":
                recs = content_model.recommend(movie_title, top_n=top_n)
                st.subheader(f"Because you liked '{movie_title}'")
                render_results(
                    recs, title_col="title", score_col="similarity_score",
                    poster_ids=recs["id"].tolist(),
                )
            else:
                recs = hybrid_model.recommend(user_id, movie_title, top_n=top_n)
                st.subheader(
                    f"Hybrid picks for user {user_id}, seeded on '{movie_title}'"
                )
                render_results(recs, title_col="title", score_col="final_score")

    with st.expander("How this works"):
        st.markdown(
            """
- **Content-based**: TF-IDF vectorizes each movie's overview + genres +
  keywords + top cast + director into a single "tags" field, then ranks
  every other movie by cosine similarity to the selected one.
- **Collaborative**: builds a user × movie ratings matrix, mean-centers
  each user's ratings, and factorizes with truncated SVD to predict
  ratings for movies a user hasn't seen yet.
- **Hybrid**: min-max normalizes both signals and blends them
  (default 50/50), so results reflect both "movies like this one" and
  "movies *this user* tends to rate highly".
            """
        )


if __name__ == "__main__":
    main()
