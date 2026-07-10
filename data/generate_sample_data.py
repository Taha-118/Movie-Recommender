"""
Generates a small, structurally-identical STAND-IN for the real TMDB 5000
dataset (same columns/format as tmdb_5000_movies.csv + tmdb_5000_credits.csv
from Kaggle: https://www.kaggle.com/datasets/tmdb/tmdb-movie-metadata).

Run this once to get something to develop/demo against. For the numbers you
actually want on your CV/README, download the real dataset from Kaggle and
drop the two CSVs into this `data/` folder with the same filenames — every
script downstream reads the same columns either way.
"""
import json
import random
import pandas as pd

random.seed(42)

GENRES = ["Action", "Adventure", "Animation", "Comedy", "Crime", "Drama",
          "Fantasy", "Horror", "Mystery", "Romance", "Science Fiction",
          "Thriller", "War", "Family"]

KEYWORDS = ["time travel", "superhero", "revenge", "heist", "dystopia",
            "artificial intelligence", "coming of age", "space", "war",
            "detective", "magic", "survival", "friendship", "betrayal"]

CAST_POOL = [f"Actor {i}" for i in range(1, 61)]
CREW_POOL = [f"Director {i}" for i in range(1, 21)]

TITLE_WORDS_A = ["Shadow", "Last", "Silent", "Broken", "Golden", "Hidden",
                  "Rising", "Dark", "Lost", "Eternal", "Crimson", "Iron"]
TITLE_WORDS_B = ["Horizon", "Kingdom", "Legacy", "Echo", "Empire", "Storm",
                  "Path", "Requiem", "Dawn", "Protocol", "Voyage", "Oath"]

N_MOVIES = 400
N_USERS = 150


def make_movies():
    rows = []
    for movie_id in range(1, N_MOVIES + 1):
        title = f"{random.choice(TITLE_WORDS_A)} {random.choice(TITLE_WORDS_B)}"
        genres = [{"id": i, "name": g} for i, g in
                  enumerate(random.sample(GENRES, k=random.randint(1, 3)))]
        keywords = [{"id": i, "name": k} for i, k in
                    enumerate(random.sample(KEYWORDS, k=random.randint(2, 4)))]
        overview = (f"A story about {keywords[0]['name']} involving "
                    f"{genres[0]['name'].lower()} elements that changes "
                    f"everything for its characters.")
        rows.append({
            "id": movie_id,
            "title": title,
            "overview": overview,
            "genres": json.dumps(genres),
            "keywords": json.dumps(keywords),
            "popularity": round(random.uniform(1, 150), 2),
            "vote_average": round(random.uniform(3, 9), 1),
            "vote_count": random.randint(10, 8000),
            "release_date": f"{random.randint(1990, 2025)}-01-01",
            "runtime": random.randint(80, 165),
        })
    return pd.DataFrame(rows)


def make_credits(movies_df):
    rows = []
    for _, m in movies_df.iterrows():
        cast = [{"name": n, "order": i} for i, n in
                enumerate(random.sample(CAST_POOL, k=5))]
        crew = [{"name": random.choice(CREW_POOL), "job": "Director"}]
        rows.append({
            "movie_id": m["id"],
            "title": m["title"],
            "cast": json.dumps(cast),
            "crew": json.dumps(crew),
        })
    return pd.DataFrame(rows)


def make_ratings():
    rows = []
    for user_id in range(1, N_USERS + 1):
        n_rated = random.randint(15, 60)
        movie_ids = random.sample(range(1, N_MOVIES + 1), k=n_rated)
        for mid in movie_ids:
            rows.append({
                "userId": user_id,
                "movieId": mid,
                "rating": random.choice([1, 2, 2.5, 3, 3.5, 4, 4.5, 5]),
            })
    return pd.DataFrame(rows)


if __name__ == "__main__":
    movies = make_movies()
    credits = make_credits(movies)
    ratings = make_ratings()

    movies.to_csv("data/tmdb_5000_movies.csv", index=False)
    credits.to_csv("data/tmdb_5000_credits.csv", index=False)
    ratings.to_csv("data/ratings.csv", index=False)

    print(f"Generated {len(movies)} movies, {len(credits)} credit rows, "
          f"{len(ratings)} ratings for {N_USERS} synthetic users.")
