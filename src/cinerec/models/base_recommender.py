from abc import ABC, abstractmethod
from math import isnan

from cinerec.data.dataset import InteractionDataset
from cinerec.exceptions import (
    InvalidDataError,
    ModelNotFittedError,
    UnknownItemError,
    UnknownUserError,
)


class BaseRecommender(ABC):
    """Common lifecycle and input checks; subclasses implement only the algorithm."""

    def __init__(self) -> None:
        self._training_data: InteractionDataset | None = None
        self._user_ids: frozenset[int] = frozenset()
        self._item_ids: frozenset[int] = frozenset()

    @property
    def is_fitted(self) -> bool:
        return self._training_data is not None

    @property
    def training_data(self) -> InteractionDataset:
        if self._training_data is None:
            raise ModelNotFittedError("fit must complete before training_data is available")
        return self._training_data

    def fit(self, train_data: InteractionDataset) -> None:
        if not isinstance(train_data, InteractionDataset) or not train_data.interactions:
            raise InvalidDataError("fit requires a nonempty InteractionDataset")
        self._training_data = None
        self._user_ids = frozenset()
        self._item_ids = frozenset()
        self._fit_impl(train_data)
        self._user_ids = frozenset(user.user_id for user in train_data.users)
        self._item_ids = frozenset(movie.item_id for movie in train_data.movies)
        self._training_data = train_data

    def score(self, user_id: int, item_id: int) -> float:
        _ = self.training_data
        if type(user_id) is not int or user_id not in self._user_ids:
            raise UnknownUserError(f"unknown user_id: {user_id}")
        if type(item_id) is not int or item_id not in self._item_ids:
            raise UnknownItemError(f"unknown item_id: {item_id}")
        ranking_score = self._score_impl(user_id, item_id)
        if type(ranking_score) not in (int, float) or isnan(ranking_score) or ranking_score == float("inf"):
            raise InvalidDataError("score must be numeric and cannot be NaN or +inf")
        return float(ranking_score)

    @abstractmethod
    def _fit_impl(self, train_data: InteractionDataset) -> None:
        """Build model state using train interactions only."""

    @abstractmethod
    def _score_impl(self, user_id: int, item_id: int) -> float:
        """Return a ranking score; -inf means the item is not rankable."""

