from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from cinerec.entities import Recommendation
from cinerec.models.base_recommender import BaseRecommender

@dataclass(frozen=True, slots=True)
class ServedRecommendation:
    recommendation: Recommendation
    source: str

@dataclass(frozen=True, slots=True)
class ProfileRecommendationResult:
    items: tuple[ServedRecommendation, ...]
    top_k: int
    candidate_count: int
    primary_count: int
    fallback_count: int
    is_complete: bool

class RecommendationServiceAdditions:
    def recommend_from_candidates(
        self, user_id: int, top_k: int, model_name: str,
        *, candidate_item_ids: Sequence[int],
    ) -> list[Recommendation]: ...

class ProfileRecommendationService:
    def __init__(self, models: Mapping[str, BaseRecommender]) -> None: ...
    def recommend(
        self, ratings: Mapping[int, float], top_k: int, model_name: str,
        *, candidate_item_ids: Sequence[int] | None = None,
        fallback_model_name: str | None = None,
    ) -> ProfileRecommendationResult: ...
