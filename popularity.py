import pandas as pd

class popularityrecommender:
    def __init__(self, interactions: pd.DataFrame):
        self.interactions = interactions
        self.popular_items = None

    def fit(self):
        item_counts = (
            self.interactions
            .groupby("article_id")
            .size()
            .reset_index(name="count")
            .sort_values("count", ascending=False)
        )
        self.popular_items = item_counts["article_id"].tolist()

    def recommend(self, k: int = 10):
        if self.popular_items is None:
            raise RuntimeError("model has not been fitted yet")
        return self.popular_items[:k]