from cinerec.data.dataset import InteractionDataset
from cinerec.exceptions import InvalidRequestError
from cinerec.models.base_recommender import BaseRecommender


class ItemKNNRecommender(BaseRecommender):
    """Member B owns sparse conversion and item similarity, trained on train only."""

    def __init__(self, *, num_neighbors: int = 20) -> None:
        super().__init__()
        if type(num_neighbors) is not int or num_neighbors <= 0:
            raise InvalidRequestError("num_neighbors must be a positive integer")
        self.num_neighbors = num_neighbors

    def _fit_impl(self, train_data: InteractionDataset) -> None:
        raise NotImplementedError("B: build train-only item similarity and neighbors")

    def _score_impl(self, user_id: int, item_id: int) -> float:
        raise NotImplementedError("B: compute an ItemKNN ranking score")

