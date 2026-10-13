from collections.abc import Sequence
from math import isfinite

from cinerec.data.dataset import InteractionDataset
from cinerec.evaluation.metrics import RankingMetric
from cinerec.exceptions import InvalidRequestError
from cinerec.models import BaseRecommender


class Evaluator:
    """Member C implements one shared candidate policy for all benchmark models."""

    def __init__(self, *, relevance_threshold: float = 4.0) -> None:
        if type(relevance_threshold) not in (int, float) or not isfinite(relevance_threshold) or relevance_threshold <= 0:
            raise InvalidRequestError("relevance_threshold must be finite and positive")
        self.relevance_threshold = float(relevance_threshold)

    def evaluate(
        self,
        model: BaseRecommender,
        test_data: InteractionDataset,
        metrics: Sequence[RankingMetric],
        *,
        top_k: int,
    ) -> dict[str, float]:
        raise NotImplementedError("C: implement common ranking evaluation")

