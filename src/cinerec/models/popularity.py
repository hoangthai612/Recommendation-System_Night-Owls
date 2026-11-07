from cinerec.models.base_recommender import BaseRecommender


class PopularityRecommender(BaseRecommender):
    def _train(self, train_data):
        self._positive_counts = {}
        for interaction in train_data.interactions:
            item_id = interaction.item_id
            if item_id not in self._positive_counts:
                self._positive_counts[item_id] = 0
            if interaction.rating >= 4.0:
                self._positive_counts[item_id] += 1

    def _get_score(self, user_id, item_id):
        if item_id not in self._positive_counts:
            return float("-inf")
        return float(self._positive_counts[item_id])
