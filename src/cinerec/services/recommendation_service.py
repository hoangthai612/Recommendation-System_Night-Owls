"""Service layer: the single entry point that turns model scores into Top-K movies."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

from cinerec.data import InteractionDataset
from cinerec.entities import Movie, Recommendation
from cinerec.exceptions import InvalidRequestError, UnknownModelError, UnknownUserError
from cinerec.models import BaseRecommender

_NEGATIVE_INFINITY = float("-inf")


@dataclass(frozen = True)
class _TrainIndex:
    
    """Lookup tables built once from one train partition and then reused."""

    train_data: InteractionDataset
    user_ids: frozenset[int]
    train_supported_movies: tuple[Movie, ...]
    seen_by_user: Mapping[int, frozenset[int]]


    @classmethod
    def build(cls, train_data: InteractionDataset) -> _TrainIndex:
        
        """Scan train interactions once to find rated items and per-user seen lists."""
        
        train_item_ids: set[int] = set()
        seen_by_user: dict[int, set[int]] = {}
        
        for event in train_data.interactions:
            train_item_ids.add(event.item_id)
            seen_by_user.setdefault(event.user_id, set()).add(event.item_id)
            
        return cls(
            
            train_data = train_data,
            
            user_ids = frozenset(user.user_id for user in train_data.users),
            
            train_supported_movies = tuple(
                movie for movie in train_data.movies if movie.item_id in train_item_ids
            ),
            
            seen_by_user = {user_id: frozenset(items) for user_id, items in seen_by_user.items()},
        )


class RecommendationService:

    def __init__(self, models: Mapping[str, BaseRecommender]) -> None:
        
        
        """Register models by name.

        Args:
            models: Mapping of nonblank name -> "BaseRecommender". Models may be
                unfitted here; fitted state is checked on each request.

        Raises:
            InvalidRequestError: If "models" is not a nonempty mapping, a name is
                not nonblank text, or a value is not a "BaseRecommender".
        """
        
        
        if not isinstance(models, Mapping) or not models:
            raise InvalidRequestError("models must be a nonempty mapping of name -> BaseRecommender")
        
        for name, model in models.items():
            
            if not isinstance(name, str) or not name.strip():
                raise InvalidRequestError(f"model name must be nonempty text, got {name!r}")
            
            if not isinstance(model, BaseRecommender):
                raise InvalidRequestError(f"model {name!r} must be a BaseRecommender")
            
            
        # Copy so later changes to the caller's dict cannot alter this service (encapsulation).
        self._models: dict[str, BaseRecommender] = dict(models)
        self._index_cache: dict[str, _TrainIndex] = {}


    def recommend(self, user_id: int, top_k: int, model_name: str) -> list[Recommendation]:
        
        """Return at most Top-K unseen, train-supported movies for one user."""
        
        self._validate_request(user_id, top_k)
        
        model = self._get_model(model_name)
        
        candidates = self._candidate_movies(model_name, model, user_id)
        
        scored = self._score_candidates(model, user_id, candidates)
        
        return self._rank(scored, top_k)


    @staticmethod
    def _validate_request(user_id: int, top_k: int) -> None:
                
        """Reject bad IDs/sizes at the public boundary, before any model work."""
        
        if type(top_k) is not int or top_k <= 0:
            raise InvalidRequestError("top_k must be a positive integer")
        
        if type(user_id) is not int or user_id <= 0:
            raise InvalidRequestError("user_id must be a positive integer")


    def _get_model(self, model_name: str) -> BaseRecommender:
        
        """Look up a registered model; non-string names are simply unknown."""
        
        if not isinstance(model_name, str) or model_name not in self._models:
            raise UnknownModelError(f"unknown model: {model_name!r}")
        
        return self._models[model_name]


    def _train_index(self, model_name: str, model: BaseRecommender) -> _TrainIndex:
        
        """Return the cached index, rebuilding it when the model was refit on new data."""
        
        train_data = model.training_data  
        
        index = self._index_cache.get(model_name)
        
        # Identity check: a refit with another dataset object invalidates the cache.
        if index is None or index.train_data is not train_data:
            
            index = _TrainIndex.build(train_data)
            self._index_cache[model_name] = index
            
        return index


    def _candidate_movies(self, model_name: str, model: BaseRecommender, user_id: int) -> list[Movie]:
        
        """Apply the agreed candidate policy using the train-only seen list."""
        
        index = self._train_index(model_name, model)
        
        if user_id not in index.user_ids:
            
            raise UnknownUserError(f"unknown user_id: {user_id}")
        
        # A registered user with no train history is allowed: nothing is filtered as seen.
        seen = index.seen_by_user.get(user_id, frozenset())
        
        return [movie for movie in index.train_supported_movies if movie.item_id not in seen]


    @staticmethod
    def _score_candidates(model: BaseRecommender, user_id: int, candidates: list[Movie]) -> list[Recommendation]:
        
        """Ask the model for scores; "-inf"  means 'cannot rank', so the item is dropped."""
        
        scored: list[Recommendation] = []
        
        for movie in candidates:
            
            ranking_score = model.score(user_id, movie.item_id)
            
            if ranking_score == _NEGATIVE_INFINITY:
                continue
            scored.append(Recommendation(movie, ranking_score))
        
        return scored


    @staticmethod
    def _rank(scored: list[Recommendation], top_k: int) -> list[Recommendation]:
        
        """Sort high score first; tie-break by item_id so output is deterministic."""
        
        scored.sort(key=lambda entry: (-entry.ranking_score, entry.movie.item_id))
        
        return scored[:top_k]
