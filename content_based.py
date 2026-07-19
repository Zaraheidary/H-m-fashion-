import numpy as np
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity


class contentbasedrecommender:
    def __init__(
        self,
        item_features: pd.DataFrame,
        user_profiles: pd.DataFrame
    ):
        # حذف ستون‌های datetime
        item_features = item_features.select_dtypes(exclude=["datetime64[ns]"])
        user_profiles = user_profiles.select_dtypes(exclude=["datetime64[ns]"])

        # تبدیل به float (برای cosine similarity)
        self.item_features = item_features.astype(float)
        self.user_profiles = user_profiles.astype(float)

        self.item_ids = self.item_features.index.values
        self.item_matrix = self.item_features.values

    def recommend(self, user_id: str, k: int = 10):
        if user_id not in self.user_profiles.index:
            return []

        user_vector = (
            self.user_profiles
            .loc[user_id]
            .to_numpy()
            .astype(float)
            .reshape(1, -1)
        )

        similarities = cosine_similarity(
            user_vector,
            self.item_matrix
        )[0]

        top_indices = np.argsort(similarities)[::-1][:k]

        return self.item_ids[top_indices].tolist()

