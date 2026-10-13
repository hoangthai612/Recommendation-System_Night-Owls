from cinerec.data import InteractionDataset
from cinerec.entities import Interaction, Movie, User
from cinerec.models import BaseRecommender


def tiny_dataset() -> InteractionDataset:
    """Catalog includes registered user 3 with no training history."""
    return InteractionDataset(
        users=(User(1), User(2), User(3)),
        movies=(Movie(1, "One"), Movie(2, "Two"), Movie(3, "Three"), Movie(4, "Four")),
        interactions=(
            Interaction(1, 1, 5.0),
            Interaction(2, 2, 4.0),
            Interaction(2, 3, 4.5),
            Interaction(2, 4, 3.0),
        ),
    )


class FixedRecommender(BaseRecommender):
    """Test double for contracts only; not a real recommendation algorithm."""

    def _fit_impl(self, train_data: InteractionDataset) -> None:
        pass

    def _score_impl(self, user_id: int, item_id: int) -> float:
        return {1: 0.0, 2: 0.9, 3: 0.9, 4: float("-inf")}[item_id]

