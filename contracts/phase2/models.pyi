from collections.abc import Mapping
from cinerec.models.base_recommender import BaseRecommender
from cinerec.models.profile_scorer import PreparedProfile

# Reference signatures only; import runtime classes from cinerec.models.
# Existing phase-1 methods are inherited and remain unchanged.
class BaseAdditions:
    @property
    def fit_revision(self) -> int: ...

class ItemKNNAdditions:
    def item_neighbors(self, item_id: int) -> tuple[tuple[int, float], ...]: ...
    def score_profile(self, ratings: Mapping[int, float], item_id: int) -> float: ...
    def prepare_profile(self, ratings: Mapping[int, float]) -> PreparedProfile: ...

class PopularityAdditions:
    def score_profile(self, ratings: Mapping[int, float], item_id: int) -> float: ...
    def prepare_profile(self, ratings: Mapping[int, float]) -> PreparedProfile: ...

class MatrixFactorizationRecommender(BaseRecommender):
    def __init__(
        self,
        num_factors: int = 32,
        num_epochs: int = 20,
        learning_rate: float = 0.01,
        regularization: float = 0.02,
        random_seed: int = 42,
        profile_epochs: int = 30,
        profile_learning_rate: float = 0.01,
    ) -> None: ...
    def score_profile(self, ratings: Mapping[int, float], item_id: int) -> float: ...
    def prepare_profile(self, ratings: Mapping[int, float]) -> PreparedProfile: ...

# All models validate/copy profiles and keep shared train state unchanged.
# Prepared scorers capture fit_revision; refit requires preparing a new scorer.
# Empty/unsupported profile: MF and ItemKNN -> -inf; Popularity -> train counts.
# item_neighbors: immutable tuple, similarity descending, ties by item_id ascending.
# No NMF/BPR runtime registration in this implementation.
