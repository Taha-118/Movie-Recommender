"""
Hybrid recommender: blends content-based similarity with collaborative
(SVD) predicted rating so recommendations reflect both "movies like this
one" and "movies this specific user tends to rate highly".

final_score = alpha * normalized_content_similarity
            + (1 - alpha) * normalized_predicted_rating
"""
import numpy as np
import pandas as pd

from src.preprocess import load_and_merge
from src.content_based import ContentBasedRecommender
from src.collaborative import CollaborativeRecommender


class HybridRecommender:
    def __init__(self, alpha: float = 0.5):
        self.alpha = alpha
        self.movies_df = load_and_merge()
        self.content_model = ContentBasedRecommender(self.movies_df)
        self.collab_model = CollaborativeRecommender()

    def recommend(self, user_id: int, seed_title: str, top_n: int = 10) -> pd.DataFrame:
        content_recs = self.content_model.recommend(seed_title, top_n=50)

        collab_recs = self.collab_model.recommend_for_user(
            user_id, top_n=len(self.collab_model.movie_ids), movies_df=self.movies_df
        )

        merged = content_recs.merge(
            collab_recs[["movieId", "predicted_rating"]],
            left_on="id", right_on="movieId", how="left",
        )
        merged["predicted_rating"] = merged["predicted_rating"].fillna(
            merged["predicted_rating"].mean()
        )

        # min-max normalize both signals onto [0, 1] before blending
        def normalize(series):
            rng = series.max() - series.min()
            return (series - series.min()) / rng if rng > 0 else series * 0

        merged["content_norm"] = normalize(merged["similarity_score"])
        merged["collab_norm"] = normalize(merged["predicted_rating"])
        merged["final_score"] = (
            self.alpha * merged["content_norm"]
            + (1 - self.alpha) * merged["collab_norm"]
        )

        merged = merged.sort_values("final_score", ascending=False).head(top_n)
        return merged[["title", "final_score", "similarity_score",
                        "predicted_rating"]].round(4)


if __name__ == "__main__":
    hybrid = HybridRecommender(alpha=0.5)
    seed = hybrid.movies_df["title"].iloc[0]
    user = hybrid.collab_model.user_ids[0]
    print(f"Hybrid recommendations for user {user}, seeded on '{seed}':\n")
    print(hybrid.recommend(user_id=user, seed_title=seed, top_n=8))
