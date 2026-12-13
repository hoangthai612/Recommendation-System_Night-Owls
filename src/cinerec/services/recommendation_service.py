"""Service layer: the single entry point that turns model scores into Top-K movies."""

from __future__ import annotations

from collections.abc import Iterable, Iterator, Mapping
from dataclasses import dataclass
from heapq import nlargest
from math import isfinite

from cinerec.data import InteractionDataset
from cinerec.entities import Movie, Recommendation
from cinerec.exceptions import InvalidDataError, InvalidRequestError, UnknownModelError, UnknownUserError
from cinerec.models import BaseRecommender

_NEGATIVE_INFINITY = float("-inf")
_HYBRID_NORMALIZATIONS = ("minmax", "rank")


@dataclass(frozen=True)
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

        supported_movies = tuple(
            sorted(
                (movie for movie in train_data.movies if movie.item_id in train_item_ids),
                key=lambda movie: movie.item_id,
            )
        )

        return cls(
            train_data=train_data,
            user_ids=frozenset(user.user_id for user in train_data.users),
            train_supported_movies=supported_movies,
            seen_by_user={user_id: frozenset(items) for user_id, items in seen_by_user.items()},
        )


def _filter_unseen_movies(
    movies: tuple[Movie, ...],
    seen: frozenset[int],
    excluded_item_ids: frozenset[int],
) -> Iterator[Movie]:
    """Yield unseen, non-excluded candidate movies without allocating an intermediate list."""
    for movie in movies:
        item_id = movie.item_id
        if item_id not in seen and item_id not in excluded_item_ids:
            yield movie


class RecommendationService:
    """Coordinate model lookup, agreed candidate filtering, fallback/hybrid blending, and Top-K ranking."""

    def __init__(
        self,
        models: Mapping[str, BaseRecommender],
        *,
        default_fallback: str | None = None,
    ) -> None:
        """Register models by name with an optional default fallback model.

        Args:
            models: Mapping of nonblank name -> ``BaseRecommender``. Models may be
                unfitted here; fitted state is checked on each request.
            default_fallback: Optional registered model name used to fill remaining
                slots when a primary model returns fewer than ``top_k`` results.

        Raises:
            InvalidRequestError: If ``models`` is not a nonempty mapping, a name is
                not nonblank text, a value is not a ``BaseRecommender``, or
                ``default_fallback`` is not nonblank text.
            UnknownModelError: If ``default_fallback`` is not registered in ``models``.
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

        if default_fallback is not None:
            if not isinstance(default_fallback, str) or not default_fallback.strip():
                raise InvalidRequestError(
                    f"default_fallback must be nonempty text, got {default_fallback!r}"
                )
            if default_fallback not in self._models:
                raise UnknownModelError(f"unknown fallback model: {default_fallback!r}")
        self._default_fallback: str | None = default_fallback

    def list_models(self) -> tuple[str, ...]:
        """Return registered model names in insertion order."""
        return tuple(self._models)

    def recommend(
        self,
        user_id: int,
        top_k: int,
        model_name: str,
        *,
        fallback_model: str | None = None,
    ) -> list[Recommendation]:
        """Return at most Top-K unseen, train-supported movies for one user."""
        self._validate_request(user_id, top_k)
        model = self._get_model(model_name)

        if fallback_model is not None:
            self._get_model(fallback_model)
        effective_fallback = fallback_model if fallback_model is not None else self._default_fallback

        primary_index = self._train_index(model_name, model)
        if user_id not in primary_index.user_ids:
            raise UnknownUserError(f"unknown user_id: {user_id}")

        fallback_recommender: BaseRecommender | None = None
        if effective_fallback is not None and effective_fallback != model_name:
            fallback_recommender = self._models[effective_fallback]
            fallback_index = self._train_index(effective_fallback, fallback_recommender)
            self._ensure_same_catalog(primary_index.train_data, fallback_index.train_data)

        primary_candidates = self._iter_candidate_movies(model_name, model, user_id)
        primary_results = self._select_top_k(model, user_id, primary_candidates, top_k)

        if fallback_recommender is None or effective_fallback is None or len(primary_results) >= top_k:
            return primary_results

        remaining = top_k - len(primary_results)
        excluded_ids = frozenset(entry.movie.item_id for entry in primary_results)
        fallback_candidates = self._iter_candidate_movies(
            effective_fallback,
            fallback_recommender,
            user_id,
            excluded_item_ids=excluded_ids,
        )
        fallback_results = self._select_top_k(fallback_recommender, user_id, fallback_candidates, remaining)
        return [*primary_results, *fallback_results]

    def recommend_hybrid(
        self,
        user_id: int,
        top_k: int,
        weights: Mapping[str, float],
        *,
        normalization: str = "minmax",
    ) -> list[Recommendation]:
        """Blend normalized scores from multiple registered models for one user."""
        self._validate_request(user_id, top_k)
        if normalization not in _HYBRID_NORMALIZATIONS:
            raise InvalidRequestError(
                f"normalization must be one of {_HYBRID_NORMALIZATIONS}, got {normalization!r}"
            )
        if not isinstance(weights, Mapping) or not weights:
            raise InvalidRequestError("weights must be a nonempty mapping of model_name -> positive weight")

        resolved: list[tuple[str, BaseRecommender, float]] = []
        for name, weight in weights.items():
            model = self._get_model(name)
            if type(weight) not in (int, float) or not isfinite(weight) or weight <= 0:
                raise InvalidRequestError(
                    f"weight for model {name!r} must be a finite positive number, got {weight!r}"
                )
            resolved.append((name, model, float(weight)))

        reference_train: InteractionDataset | None = None
        for name, model, _ in resolved:
            index = self._train_index(name, model)
            if reference_train is None:
                reference_train = index.train_data
            else:
                self._ensure_same_catalog(reference_train, index.train_data)
            if user_id not in index.user_ids:
                raise UnknownUserError(f"unknown user_id: {user_id}")

        normalized_by_model: dict[str, dict[int, float]] = {}
        candidate_movies_by_id: dict[int, Movie] = {}

        for name, model, _ in resolved:
            scored_pairs: list[tuple[Movie, float]] = []
            for movie in self._iter_candidate_movies(name, model, user_id):
                ranking_score = model.score(user_id, movie.item_id)
                if ranking_score == _NEGATIVE_INFINITY:
                    continue
                scored_pairs.append((movie, ranking_score))
                candidate_movies_by_id[movie.item_id] = movie
            normalized_by_model[name] = self._normalize_scores(scored_pairs, normalization)

        if not candidate_movies_by_id:
            return []

        total_weight = sum(weight for _, _, weight in resolved)
        blended_entries = (
            (
                sum(
                    weight * normalized_by_model[name].get(item_id, 0.0)
                    for name, _, weight in resolved
                )
                / total_weight,
                -item_id,
                movie,
            )
            for item_id, movie in candidate_movies_by_id.items()
        )
        top_entries = nlargest(top_k, blended_entries)
        return [Recommendation(movie, score) for score, _, movie in top_entries]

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

    @staticmethod
    def _ensure_same_catalog(left: InteractionDataset, right: InteractionDataset) -> None:
        """Verify two models operate on the exact same user and movie catalog."""
        if left.users != right.users or left.movies != right.movies:
            raise InvalidDataError("models must share the same user and movie catalog")

    def _iter_candidate_movies(
        self,
        model_name: str,
        model: BaseRecommender,
        user_id: int,
        *,
        excluded_item_ids: frozenset[int] = frozenset(),
    ) -> Iterator[Movie]:
        """Validate user and return a lazy iterator over unseen, train-supported movies."""
        index = self._train_index(model_name, model)
        if user_id not in index.user_ids:
            raise UnknownUserError(f"unknown user_id: {user_id}")

        # A registered user with no train history is allowed: nothing is filtered as seen.
        seen = index.seen_by_user.get(user_id, frozenset())
        return _filter_unseen_movies(index.train_supported_movies, seen, excluded_item_ids)

    @staticmethod
    def _select_top_k(
        model: BaseRecommender,
        user_id: int,
        candidates: Iterable[Movie],
        top_k: int,
    ) -> list[Recommendation]:
        """Score candidates lazily, select Top-K via heapq.nlargest, and instantiate Recommendations last."""
        scored_entries = (
            (ranking_score, -movie.item_id, movie)
            for movie in candidates
            for ranking_score in (model.score(user_id, movie.item_id),)
            if ranking_score != _NEGATIVE_INFINITY
        )
        top_entries = nlargest(top_k, scored_entries)
        return [Recommendation(movie, score) for score, _, movie in top_entries]

    @staticmethod
    def _normalize_scores(
        scored_pairs: list[tuple[Movie, float]],
        normalization: str,
    ) -> dict[int, float]:
        """Normalize finite model scores to [0, 1] using min-max scaling or reciprocal rank."""
        if not scored_pairs:
            return {}

        if normalization == "minmax":
            scores = [score for _, score in scored_pairs]
            min_score = min(scores)
            max_score = max(scores)
            span = max_score - min_score
            if span == 0.0:
                return {movie.item_id: 1.0 for movie, _ in scored_pairs}
            return {movie.item_id: (score - min_score) / span for movie, score in scored_pairs}

        # Rank normalization: sort descending by score, tie-break ascending by item_id.
        ordered = sorted(scored_pairs, key=lambda entry: (-entry[1], entry[0].item_id))
        return {movie.item_id: 1.0 / (rank + 1) for rank, (movie, _) in enumerate(ordered)}
