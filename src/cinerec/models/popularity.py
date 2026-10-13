from cinerec.data.dataset import InteractionDataset
from cinerec.models.base_recommender import BaseRecommender


class PopularityRecommender(BaseRecommender):
    """Member B chooses and documents a train-only popularity formula."""

    def _fit_impl(self, train_data: InteractionDataset) -> None:
        raise NotImplementedError("B: implement train-only popularity statistics")

    def _score_impl(self, user_id: int, item_id: int) -> float:
        raise NotImplementedError("B: implement popularity ranking score")

