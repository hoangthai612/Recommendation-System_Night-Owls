from abc import ABC, abstractmethod
from collections.abc import Sequence
from cinerec.exceptions import InvalidRequestError
import math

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
        if type(top_k) is not int or top_k <= 0:
            raise InvalidRequestError("Top K must be positive")
        if len(relevant_items) == 0:
            return 0.0
        
        relevant_items_in_K = 0
        seen = set()
        for film in ranked_items[:top_k]:
            if film in relevant_items and film not in seen:
                relevant_items_in_K += 1
                seen.add(film)
        return relevant_items_in_K / len(relevant_items)
    
class NDCGAtK(RankingMetric):
    @property
    def name(self) -> str:
        return "ndcg_at_k"

    def compute(self, relevant_items: frozenset[int], ranked_items: Sequence[int], top_k: int) -> float:
        if type(top_k) is not int or top_k <= 0:
            raise InvalidRequestError("Top K must be positive")
        if len(relevant_items) == 0:
            return 0.0
        dcg = 0.0
        min_value = min(top_k, len(ranked_items))
        seen = set()
        for idx, film in enumerate(ranked_items[:min_value], start = 1):
            if film in relevant_items and film not in seen:
                dcg += 1 / math.log2(idx + 1)
                seen.add(film)
        idcg = sum(1 / math.log2(i + 1) for i in range(1, min(top_k + 1, len(relevant_items) + 1)))
        return dcg / idcg 


class PrecisionAtK(RankingMetric):
    @property
    def name(self) -> str:
        return "precision_at_k"
    
    def compute(self, relevant_items: frozenset[int], ranked_items: Sequence[int], top_k: int) -> float:
        if type(top_k) is not int or top_k <= 0:
            raise InvalidRequestError("Top K must be positive")
        if len(relevant_items) == 0:
            return 0.0
        
        hits = len(set(ranked_items[:top_k]) & relevant_items)
        return hits / top_k
        

class MAPAtK(RankingMetric):
    @property
    def name(self) -> str:
        return "map_at_k"
    
    def compute(self, relevant_items: frozenset[int], ranked_items: Sequence[int], top_k: int) -> float:
        if type(top_k) is not int or top_k <= 0:
            raise InvalidRequestError("Top K must be positive")
        if len(relevant_items) == 0:
            return 0.0
        score = 0.0
        hits = 0
        seen = set()
        for idx, item in enumerate(ranked_items[:top_k], start = 1):
            if item in relevant_items and item not in seen:
                hits += 1
                score += hits / idx
                seen.add(item)
        return score / min(len(relevant_items), top_k)

