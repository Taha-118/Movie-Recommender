# AI-Powered Movie Recommendation System

A hybrid movie recommender combining **content-based filtering** (TF-IDF +
cosine similarity over overview/genres/keywords/cast/director) with
**collaborative filtering** (SVD matrix factorization on user ratings),
served through a Streamlit app.

## ⚠️ Read this before you demo it

This repo ships with a **synthetic, randomly-generated dataset** in the same
column format as the real [TMDB 5000 Movie Dataset](https://www.kaggle.com/datasets/tmdb/tmdb-movie-metadata)
and a synthetic MovieLens-style `ratings.csv`, so the whole pipeline runs
out of the box for development and demos. The random data has no real
signal, so `src/evaluate.py` will report low/meaningless precision numbers
against it — **that's expected**.

To get results worth quoting:
1. Download `tmdb_5000_movies.csv` and `tmdb_5000_credits.csv` from Kaggle
   and put them in `data/`, replacing the generated ones.
2. Download (or export) a real ratings file with `userId, movieId, rating`
   columns — e.g. from [MovieLens](https://grouplens.org/datasets/movielens/) —
   into `data/ratings.csv`. Note MovieLens movieIds don't line up 1:1 with
   TMDB ids, so you'll want a mapping (MovieLens ships a `links.csv` with
   `movieId -> tmdbId`) — join on that before running the collaborative
   model.
3. Re-run `python -m src.evaluate` and use *that* number in your README/CV,
   not this placeholder.

## Architecture

```
data/                      raw + generated CSVs
src/
  preprocess.py            load, clean, merge, build the "tags" text field
  content_based.py         TF-IDF + cosine similarity
  collaborative.py         user-item matrix + truncated SVD
  hybrid.py                min-max blend of both signals
  evaluate.py               precision@K, hybrid vs. collaborative-only
app/
  streamlit_app.py         interactive UI (search, recommend, posters)
```

## Setup

```bash
python -m venv venv && source venv/bin/activate     # or venv\Scripts\activate on Windows
pip install -r requirements.txt

# generates the synthetic sample data (skip this once you drop in the real CSVs)
python data/generate_sample_data.py

streamlit run app/streamlit_app.py
```

Optional: set `TMDB_API_KEY` (free from themoviedb.org) as an environment
variable to render real poster images in the app; without it, a placeholder
image is shown.

## Running each stage individually

```bash
python -m src.preprocess       # sanity-check the merged/cleaned dataframe
python -m src.content_based    # top-N similar movies to a sample title
python -m src.collaborative    # top-N predicted movies for a sample user
python -m src.hybrid           # blended recommendations
python -m src.evaluate         # precision@K comparison
```

## How the hybrid scoring works

1. Content model returns cosine-similarity scores for the top candidates
   related to a seed movie.
2. Collaborative model returns SVD-predicted ratings for the target user
   across the whole catalogue.
3. Both signals are min-max normalized to `[0, 1]` and blended:
   `final_score = alpha * content_norm + (1 - alpha) * collab_norm`
   (`alpha=0.5` by default — tune it in `HybridRecommender(alpha=...)`).

## Possible extensions

- Swap the hand-rolled SVD for `implicit` or `LightFM` for implicit-feedback data.
- Add genre/era filters to the Streamlit sidebar.
- Cache the TF-IDF matrix and SVD factors to disk so the app doesn't
  refit on every restart.
