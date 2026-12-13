from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path

from cinerec.data import InteractionDataset
from cinerec.entities import Recommendation
from cinerec.models.base_recommender import BaseRecommender

MODEL_ARTIFACT_FORMAT_VERSION: int

def compute_dataset_fingerprint(dataset: InteractionDataset) -> str: ...

@dataclass(frozen=True, slots=True)
class ModelArtifact:
    model: BaseRecommender
    model_name: str
    model_params: dict[str, int | float | str]
    random_seed: int
    split_fractions: tuple[float, float]
    trained_at_iso: str
    train_interaction_count: int
    format_version: int = MODEL_ARTIFACT_FORMAT_VERSION
    split_policy: str = "legacy-random"
    split_params: dict[str, int | float | str] = field(default_factory=dict)
    dataset_fingerprint: str = ""

    @classmethod
    def from_fitted_model(
        cls,
        *,
        model: BaseRecommender,
        model_name: str,
        model_params: dict[str, int | float | str] | None = None,
        random_seed: int = 42,
        split_fractions: tuple[float, float] = (0.1, 0.1),
        split_policy: str = "legacy-random",
        split_params: dict[str, int | float | str] | None = None,
        dataset_fingerprint: str | None = None,
    ) -> ModelArtifact: ...

def save_model_artifact(artifact: ModelArtifact, path: Path | str) -> Path: ...
def load_model_artifact(path: Path | str) -> ModelArtifact: ...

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

class RecommendationServicePhase2:
    def __init__(
        self,
        models: Mapping[str, BaseRecommender],
        *,
        default_fallback: str | None = None,
    ) -> None: ...
    def list_models(self) -> tuple[str, ...]: ...
    def recommend(
        self,
        user_id: int,
        top_k: int,
        model_name: str,
        *,
        fallback_model: str | None = None,
    ) -> list[Recommendation]: ...
    def recommend_hybrid(
        self,
        user_id: int,
        top_k: int,
        weights: Mapping[str, float],
        *,
        normalization: str = "minmax",
    ) -> list[Recommendation]: ...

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
