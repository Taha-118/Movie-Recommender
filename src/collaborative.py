"""
Collaborative filtering via SVD matrix factorization on the user-item
ratings matrix (MovieLens-style ratings.csv: userId, movieId, rating).

Uses scipy's sparse SVD directly (no extra C-extension dependency like
scikit-surprise) so this installs cleanly anywhere with numpy/scipy/pandas.
"""
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from scipy.sparse.linalg import svds


class CollaborativeRecommender:
    def __init__(self, ratings_path="data/ratings.csv", n_factors: int = 20):
        self.ratings = pd.read_csv(ratings_path)
        self.n_factors = n_factors
        self._build_matrix()
        self._factorize()

    def _build_matrix(self):
        self.user_ids = sorted(self.ratings["userId"].unique())
        self.movie_ids = sorted(self.ratings["movieId"].unique())
        self._user_idx = {u: i for i, u in enumerate(self.user_ids)}
        self._movie_idx = {m: i for i, m in enumerate(self.movie_ids)}

        rows = self.ratings["userId"].map(self._user_idx)
        cols = self.ratings["movieId"].map(self._movie_idx)
        self.matrix = csr_matrix(
            (self.ratings["rating"], (rows, cols)),
            shape=(len(self.user_ids), len(self.movie_ids)),
        )

        row_sums = np.asarray(self.matrix.sum(axis=1)).flatten()
        row_counts = np.asarray((self.matrix != 0).sum(axis=1)).flatten()
        self.user_means = row_sums / np.maximum(row_counts, 1)

    def _factorize(self):
        dense = self.matrix.toarray().astype(float)
        mask = dense != 0
        # mean-center each user's ratings before factorizing
        centered = dense - self.user_means.reshape(-1, 1)
        centered[~mask] = 0

        k = min(self.n_factors, min(centered.shape) - 1)
        U, sigma, Vt = svds(centered, k=k)
        sigma = np.diag(sigma)
        self.predicted = U @ sigma @ Vt + self.user_means.reshape(-1, 1)

    def recommend_for_user(self, user_id: int, top_n: int = 10, movies_df=None):
        if user_id not in self._user_idx:
            raise ValueError(f"user_id {user_id} not found in ratings data.")

        u_idx = self._user_idx[user_id]
        predicted_scores = self.predicted[u_idx]

        already_rated = set(
            self.ratings.loc[self.ratings["userId"] == user_id, "movieId"]
        )

        candidates = [
            (self.movie_ids[i], score)
            for i, score in enumerate(predicted_scores)
            if self.movie_ids[i] not in already_rated
        ]
        candidates.sort(key=lambda x: x[1], reverse=True)
        top = candidates[:top_n]

        result = pd.DataFrame(top, columns=["movieId", "predicted_rating"])
        result["predicted_rating"] = result["predicted_rating"].round(2)

        if movies_df is not None:
            result = result.merge(
                movies_df[["id", "title"]], left_on="movieId", right_on="id", how="left"
            ).drop(columns=["id"])
        return result


if __name__ == "__main__":
    rec = CollaborativeRecommender()
    sample_user = rec.user_ids[0]
    print(f"Predictions for user {sample_user}:\n")
    print(rec.recommend_for_user(sample_user, top_n=5))
