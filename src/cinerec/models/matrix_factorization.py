"""Phase-2 MF skeleton for member B to implement.

NOT IMPLEMENTED: do not register in the CLI or use for benchmarking yet.
Keep BaseRecommender's legacy fit/score validation and hook routing.
See docs/phase2/API.md for cold-start, fold-in and revision semantics.
"""

from collections.abc import Mapping

from cinerec.models.base_recommender import BaseRecommender
from cinerec.models.profile_scorer import PreparedProfile


class MatrixFactorizationRecommender(BaseRecommender):
    """Dot-product MF with request-local user fold-in; algorithm TODO by B."""

    def __init__(
        self,
        *,
        num_factors: int = 32,
        num_epochs: int = 20,
        learning_rate: float = 0.01,
        regularization: float = 0.02,
        random_seed: int = 42,
        profile_epochs: int = 30,
        profile_learning_rate: float = 0.01,
    ) -> None:
        super().__init__()
        # TODO B: validate/store config. These defaults are not tuned results.
        raise NotImplementedError("MF skeleton: member B must implement training and scoring")

    def _train(self, train_data) -> None:
        # TODO B: reset state, map IDs, initialize factors, observed-only SGD.
        raise NotImplementedError("Implement MF training on train_data only")

    def _get_score(self, user_id: int, item_id: int) -> float:
        # TODO B: dot product; known but unsupported user/item returns -inf.
        raise NotImplementedError("Implement MF prediction")

    def prepare_profile(self, ratings: Mapping[int, float]) -> PreparedProfile:
        # TODO B: validate/copy; freeze item factors, learn only local user factor.
        # Empty/unsupported profile gives a prepared scorer returning -inf.
        raise NotImplementedError("Implement request-local fold-in, once per profile")

    def score_profile(self, ratings: Mapping[int, float], item_id: int) -> float:
        # TODO B: compatibility call; ranking callers should prepare only once.
        raise NotImplementedError("Implement profile compatibility scoring")
