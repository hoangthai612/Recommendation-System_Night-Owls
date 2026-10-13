from collections.abc import Mapping
from math import isinf

from cinerec.entities import Recommendation
from cinerec.exceptions import InvalidRequestError, UnknownModelError, UnknownUserError
from cinerec.models import BaseRecommender


class RecommendationService:
    """Select a fitted model, hide scores/candidates, and return unseen Top-K movies."""

    def __init__(self, models: Mapping[str, BaseRecommender]) -> None:
        if not isinstance(models, Mapping) or not models or any(
            not isinstance(name, str) or not name.strip() or not isinstance(model, BaseRecommender)
            for name, model in models.items()
        ):
            raise InvalidRequestError("models must map nonempty names to BaseRecommender objects")
        self._models = dict(models)

    def recommend(self, user_id: int, top_k: int, model_name: str) -> list[Recommendation]:
        if type(top_k) is not int or top_k <= 0:
            raise InvalidRequestError("top_k must be a positive integer")
        if type(user_id) is not int or user_id <= 0:
            raise InvalidRequestError("user_id must be a positive integer")
        try:
            model = self._models[model_name]
        except (KeyError, TypeError) as exc:
            raise UnknownModelError(f"unknown model: {model_name}") from exc
        train_data = model.training_data
        if user_id not in {user.user_id for user in train_data.users}:
            raise UnknownUserError(f"unknown user_id: {user_id}")
        train_item_ids: set[int] = set()
        seen: set[int] = set()
        for event in train_data.interactions:
            train_item_ids.add(event.item_id)
            if event.user_id == user_id:
                seen.add(event.item_id)
        ranked: list[Recommendation] = []
        for movie in train_data.movies:
            if movie.item_id not in train_item_ids or movie.item_id in seen:
                continue
            ranking_score = model.score(user_id, movie.item_id)
            if isinf(ranking_score) and ranking_score < 0:
                continue
            ranked.append(Recommendation(movie, ranking_score))
        ranked.sort(key=lambda entry: (-entry.ranking_score, entry.movie.item_id))
        return ranked[:top_k]

