"""Model artifact persistence helpers for saving and loading fitted recommenders."""

from __future__ import annotations

import hashlib
import os
import pickle
import tempfile
from dataclasses import dataclass, field
from datetime import datetime, timezone
from math import isfinite
from pathlib import Path

from cinerec.data import InteractionDataset
from cinerec.exceptions import InvalidDataError, ModelNotFittedError
from cinerec.models import BaseRecommender

MODEL_ARTIFACT_FORMAT_VERSION = 1


def compute_dataset_fingerprint(dataset: InteractionDataset) -> str:
    """Compute a deterministic SHA-256 fingerprint for an InteractionDataset."""
    if not isinstance(dataset, InteractionDataset):
        raise InvalidDataError("dataset must be an InteractionDataset")

    digest = hashlib.sha256()
    user_ids = sorted(user.user_id for user in dataset.users)
    movie_ids = sorted(movie.item_id for movie in dataset.movies)
    digest.update(f"users:{len(user_ids)}:".encode("utf-8"))
    for uid in user_ids:
        digest.update(f"{uid},".encode("utf-8"))
    digest.update(f"|movies:{len(movie_ids)}:".encode("utf-8"))
    for mid in movie_ids:
        digest.update(f"{mid},".encode("utf-8"))

    events = sorted(dataset.interactions, key=lambda event: (event.user_id, event.item_id))
    digest.update(f"|interactions:{len(events)}:".encode("utf-8"))
    for event in events:
        digest.update(
            f"{event.user_id}:{event.item_id}:{event.rating}:{event.timestamp};".encode("utf-8")
        )
    return digest.hexdigest()


@dataclass(frozen=True, slots=True)
class ModelArtifact:
    """Serializable bundle containing a fitted recommender and its training provenance."""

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

    def __post_init__(self) -> None:
        if not isinstance(self.model, BaseRecommender):
            raise InvalidDataError("model must be a BaseRecommender")
        if not self.model.is_fitted:
            raise ModelNotFittedError("model must be fitted before creating a ModelArtifact")
        if not isinstance(self.model_name, str) or not self.model_name.strip():
            raise InvalidDataError("model_name must be nonempty text")
        if type(self.format_version) is not int or self.format_version != MODEL_ARTIFACT_FORMAT_VERSION:
            raise InvalidDataError(
                f"unsupported ModelArtifact format_version: {self.format_version!r}"
            )
        if type(self.random_seed) is not int:
            raise InvalidDataError("random_seed must be an integer")
        if (
            not isinstance(self.split_fractions, tuple)
            or len(self.split_fractions) != 2
            or any(
                type(frac) not in (int, float) or not isfinite(frac) or frac < 0
                for frac in self.split_fractions
            )
            or sum(self.split_fractions) >= 1
        ):
            raise InvalidDataError("split_fractions must be a 2-tuple of valid fractions summing < 1")
        if not isinstance(self.model_params, dict):
            raise InvalidDataError("model_params must be a dict")
        if not isinstance(self.split_params, dict):
            raise InvalidDataError("split_params must be a dict")
        if not isinstance(self.trained_at_iso, str) or not self.trained_at_iso.strip():
            raise InvalidDataError("trained_at_iso must be nonempty text")
        if not isinstance(self.split_policy, str) or not self.split_policy.strip():
            raise InvalidDataError("split_policy must be nonempty text")
        if not isinstance(self.dataset_fingerprint, str):
            raise InvalidDataError("dataset_fingerprint must be a string")

        expected_count = len(self.model.training_data.interactions)
        if type(self.train_interaction_count) is not int or self.train_interaction_count != expected_count:
            raise InvalidDataError(
                f"train_interaction_count ({self.train_interaction_count!r}) does not match "
                f"fitted training_data ({expected_count})"
            )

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
    ) -> ModelArtifact:
        """Build a ModelArtifact from an already-fitted recommender with current UTC timestamp."""
        if not isinstance(model, BaseRecommender):
            raise InvalidDataError("model must be a BaseRecommender")
        if not model.is_fitted:
            raise ModelNotFittedError("model must be fitted before creating a ModelArtifact")

        train_data = model.training_data
        return cls(
            model=model,
            model_name=model_name,
            model_params=dict(model_params or {}),
            random_seed=random_seed,
            split_fractions=split_fractions,
            trained_at_iso=datetime.now(timezone.utc).isoformat(),
            train_interaction_count=len(train_data.interactions),
            format_version=MODEL_ARTIFACT_FORMAT_VERSION,
            split_policy=split_policy,
            split_params=dict(split_params or {}),
            dataset_fingerprint=(
                dataset_fingerprint
                if dataset_fingerprint is not None
                else compute_dataset_fingerprint(train_data)
            ),
        )


def save_model_artifact(artifact: ModelArtifact, path: Path | str) -> Path:
    """Atomically serialize a validated ModelArtifact to disk using pickle."""
    if not isinstance(artifact, ModelArtifact):
        raise InvalidDataError("artifact must be a ModelArtifact")
    if not isinstance(artifact.model, BaseRecommender):
        raise InvalidDataError("artifact.model must be a BaseRecommender")
    if not artifact.model.is_fitted:
        raise ModelNotFittedError("cannot save an unfitted model")

    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)

    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb",
            dir=target.parent,
            prefix=f".{target.name}.",
            suffix=".tmp",
            delete=False,
        ) as tmp_file:
            tmp_path = Path(tmp_file.name)
            pickle.dump(artifact, tmp_file, protocol=pickle.HIGHEST_PROTOCOL)
            tmp_file.flush()
            os.fsync(tmp_file.fileno())
        os.replace(tmp_path, target)
    except Exception:
        if tmp_path is not None and tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise

    return target


def load_model_artifact(path: Path | str) -> ModelArtifact:
    """Load and validate a ModelArtifact created by this project.

    Security note:
        Uses ``pickle.load``; only load artifact files generated by trusted
        project workflows. Post-load validation checks schema integrity, not
        cryptographic authenticity.
    """
    source = Path(path)
    with source.open("rb") as handle:
        try:
            loaded = pickle.load(handle)
        except (pickle.UnpicklingError, EOFError, AttributeError, ImportError, ValueError, TypeError) as exc:
            raise InvalidDataError(f"corrupted or invalid model artifact at {source}: {exc}") from exc

    if not isinstance(loaded, ModelArtifact):
        raise InvalidDataError(f"expected ModelArtifact in {source}, got {type(loaded).__name__}")
    if type(loaded.format_version) is not int or loaded.format_version != MODEL_ARTIFACT_FORMAT_VERSION:
        raise InvalidDataError(
            f"unsupported ModelArtifact format_version: {loaded.format_version!r}"
        )
    if not isinstance(loaded.model, BaseRecommender):
        raise InvalidDataError("loaded artifact does not contain a BaseRecommender")
    if not loaded.model.is_fitted:
        raise InvalidDataError("loaded model artifact is not fitted")

    expected_count = len(loaded.model.training_data.interactions)
    if loaded.train_interaction_count != expected_count:
        raise InvalidDataError("loaded artifact interaction count does not match training_data")

    return loaded
