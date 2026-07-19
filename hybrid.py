from collections import defaultdict

class hybridrecommender:
    def __init__(
        self,
        content_model,
        popularity_model,
        content_weight: float=0.7,
        popularity_weight: float= 0.3
    ):
        self.content_model=content_model
        self.popularity_model = popularity_model
        self.content_weight = content_weight
        self.popularity_weight = popularity_weight

    def recommend(self, user_id: str, k: int = 10):
        scores = defaultdict(float)

        content_items = self.content_model.recommend(user_id, k=k)
        popular_items = self.popularity_model.recommend(k=k)

        for rank, item in enumerate(content_items):
            scores[item] += self.content_weight * (k - rank)

        for rank, item in enumerate(popular_items):
            scores[item] += self.popularity_weight * (k - rank)

        ranked_items = sorted(
            scores.items(),
            key=lambda x: x[1],
            reverse=True
        )

        return [ item for item, _ in ranked_items[:k]]