from abc import ABC, abstractmethod
from collections.abc import Sequence


class RankingMetric(ABC):
    """One metric on ordered item IDs and a held-out relevant-item set."""

    @property
    @abstractmethod
    def name(self) -> str:
        """Stable result key, such as recall_at_10."""

    @abstractmethod
    def compute(self, relevant_items: frozenset[int], ranked_items: Sequence[int], top_k: int) -> float:
        """Compute [0, 1]; relevant_items must be nonempty."""


class RecallAtK(RankingMetric):
    @property
    def name(self) -> str:
        return "recall_at_k"

    def compute(self, relevant_items: frozenset[int], ranked_items: Sequence[int], top_k: int) -> float:
        if top_k <= 0:
            raise InvalidRequestError("top_k must be positive")
        if len(relevant_items) == 0:
            raise InvalidRequestError("The number of relevant items must be positive")

        top_k_set = ranked_items[:top_k]
        hits_K = []
        for item in top_k_set:
            if item in relevant_items:
                hits_K.append(item)
        res = float(len(hits_K)/len(relevant_items))
        return res


class NDCGAtK(RankingMetric):
    @property
    def name(self) -> str:
        return "ndcg_at_k"

    def compute(self, relevant_items: frozenset[int], ranked_items: Sequence[int], top_k: int) -> float:
        raise NotImplementedError("C: implement binary NDCG@K")

