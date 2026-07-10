"""
Content-based filtering: TF-IDF over the combined tags field (overview +
genres + keywords + cast + director), scored with cosine similarity.
"""
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from src.preprocess import load_and_merge


class ContentBasedRecommender:
    def __init__(self, df: pd.DataFrame = None):
        self.df = df if df is not None else load_and_merge()
        self.df = self.df.reset_index(drop=True)
        self.vectorizer = TfidfVectorizer(stop_words="english", max_features=10000)
        self.tfidf_matrix = self.vectorizer.fit_transform(self.df["tags"])
        self.similarity_matrix = cosine_similarity(self.tfidf_matrix)
        self._title_to_index = {
            title.lower(): idx for idx, title in enumerate(self.df["title"])
        }

    def recommend(self, title: str, top_n: int = 10) -> pd.DataFrame:
        idx = self._title_to_index.get(title.lower())
        if idx is None:
            raise ValueError(f"'{title}' not found in the dataset.")

        scores = list(enumerate(self.similarity_matrix[idx]))
        scores = sorted(scores, key=lambda x: x[1], reverse=True)
        scores = [s for s in scores if s[0] != idx][:top_n]

        result = self.df.iloc[[i for i, _ in scores]].copy()
        result["similarity_score"] = [round(score, 4) for _, score in scores]
        return result[["id", "title", "similarity_score", "vote_average", "genres_list"]]


if __name__ == "__main__":
    rec = ContentBasedRecommender()
    sample_title = rec.df["title"].iloc[0]
    print(f"Recommendations similar to: {sample_title}\n")
    print(rec.recommend(sample_title, top_n=5))
