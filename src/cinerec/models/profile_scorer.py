"""Optional phase-2 typing contracts; no model algorithm is implemented here.

See docs/phase2/API.md. These Protocols are not runtime_checkable.
Do not force legacy BaseRecommender subclasses to implement them.
"""

from collections.abc import Mapping
from typing import Protocol


class PreparedProfile(Protocol):
    """Request-local scorer bound to a copied profile and model fit revision."""

    @property
    def fit_revision(self) -> int:
        """Revision captured when this profile was prepared."""
        ...

    def score(self, item_id: int) -> float:
        """Score known item; finite float or -inf, reject stale model revision."""
        ...


class ProfileScorer(Protocol):
    """Compatibility interface requested by the profile evaluation proposal."""

    def score_profile(self, ratings: Mapping[int, float], item_id: int) -> float:
        """Score from visible ratings without mutating shared model state."""
        ...


class PreparedProfileScorer(ProfileScorer, Protocol):
    """Prepare once per ranking: important for MF fold-in cost."""

    def prepare_profile(self, ratings: Mapping[int, float]) -> PreparedProfile:
        """Validate/copy ratings and prepare a request-local scorer once."""
        ...
