"""
Evaluation: precision@K for content-only, collaborative-only, and hybrid,
using a simple relevance definition (held-out rating >= 4 counts as
"relevant"). This produces the actual numbers to quote instead of a made-up
percentage — run it and put whatever comes out on your CV/README.
"""
import numpy as np
import pandas as pd

from src.collaborative import CollaborativeRecommender
from src.hybrid import HybridRecommender


def precision_at_k(recommended_ids, relevant_ids, k=10):
    top_k = recommended_ids[:k]
    if not top_k:
        return 0.0
    hits = len(set(top_k) & set(relevant_ids))
    return hits / len(top_k)


def evaluate(k=10, alpha=0.5, test_fraction=0.2, seed=42):
    rng = np.random.default_rng(seed)
    collab = CollaborativeRecommender()
    hybrid = HybridRecommender(alpha=alpha)
    ratings = collab.ratings

    precisions_collab, precisions_hybrid = [], []

    for user_id in collab.user_ids:
        user_ratings = ratings[ratings["userId"] == user_id]
        if len(user_ratings) < 5:
            continue

        test_rows = user_ratings.sample(frac=test_fraction, random_state=seed)
        relevant_ids = set(test_rows.loc[test_rows["rating"] >= 4, "movieId"])
        if not relevant_ids:
            continue

        collab_preds = collab.recommend_for_user(user_id, top_n=k)
        precisions_collab.append(
            precision_at_k(list(collab_preds["movieId"]), relevant_ids, k)
        )

        seed_movie_id = user_ratings.iloc[0]["movieId"]
        seed_title_rows = hybrid.movies_df.loc[
            hybrid.movies_df["id"] == seed_movie_id, "title"
        ]
        if seed_title_rows.empty:
            continue
        seed_title = seed_title_rows.iloc[0]

        hybrid_recs = hybrid.recommend(user_id, seed_title, top_n=k)
        hybrid_ids = hybrid.movies_df.loc[
            hybrid.movies_df["title"].isin(hybrid_recs["title"]), "id"
        ]
        precisions_hybrid.append(
            precision_at_k(list(hybrid_ids), relevant_ids, k)
        )

    return {
        "collaborative_only_precision@k": round(float(np.mean(precisions_collab)), 4),
        "hybrid_precision@k": round(float(np.mean(precisions_hybrid)), 4),
        "n_users_evaluated": len(precisions_hybrid),
    }


if __name__ == "__main__":
    results = evaluate(k=10)
    print(results)
    baseline = results["collaborative_only_precision@k"]
    hybrid_score = results["hybrid_precision@k"]
    if baseline > 0:
        lift = (hybrid_score - baseline) / baseline * 100
        print(f"Hybrid vs collaborative-only lift: {lift:.1f}%")
    print("\nNote: this is measured on the synthetic sample data. Re-run "
          "against the real TMDB + MovieLens data for numbers you'd want "
          "to actually quote.")
