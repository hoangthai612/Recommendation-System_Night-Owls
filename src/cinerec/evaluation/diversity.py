from cinerec.evaluation.results import MetricResult
from collections.abc import Sequence
from typing import Mapping, Collection, Sequence
from cinerec.entities.movie_metadata import MovieMetadata
from cinerec.exceptions import InvalidDataError



def jaccard_similarity(genres_i: frozenset[str], genres_j: frozenset[str]):
    if not isinstance(genres_i, frozenset):
        raise ValueError("The genres of an item must be a frozenset")
    if not isinstance(genres_j, frozenset):
        raise ValueError("The genres of an item must be a frozenset")
    
    if not all(isinstance(item_id, str) for item_id in genres_i):
        raise ValueError("All item_id must be a string")
    
    if not all(isinstance(item_id, str) for item_id in genres_j):
        raise ValueError("All item_id must be a string")

    genre_in_i_and_j = len(genres_i & genres_j)
    genre_in_i_or_j = len(genres_i | genres_j)

    return genre_in_i_and_j / genre_in_i_or_j



class IntraListDiversityAtk:
    
    def __init__(self, metadata: Mapping[int, MovieMetadata], catalog_item_ids: Collection[int], require_full_k: bool = True):

        # require_full_k is used to decide whether computing ILD@K if ranked_items list does not have enough k items.
        # metadata is a dictionary, mapping item_id to its MovieMetaData.
        # catalog_item_ids is a collection of item_id (positive integer) in the original movie dataset.
        # MovieMetadata is shaped as: item_id: int, genres: tuple[str].

        if not isinstance(metadata, Mapping):
            raise ValueError("Metadata must be a dictionary mapping Item ID (integer) to MovieMetadata Object")
        if not isinstance(catalog_item_ids, Collection):
            raise ValueError("Catalog must be a collection of positive integer")
        if not all(item_id > 0 for item_id in catalog_item_ids):
            raise ValueError("Catalog must contain all positive integers")
        if not metadata:
            raise ValueError("Data Starvation - There is no any data about film ID and its genres")

        if len(catalog_item_ids) == 0:
            raise ValueError("There is no valid item_id in catalog")

        self._metadata = metadata
        self._catalog_item_ids = catalog_item_ids
        self._require_full_k = require_full_k

        self._genres = {item_id: frozenset(self._metadata[item_id].genres) for item_id in self._metadata}


    @property
    def name(self) -> str:
        return "ild_at_k"


    """validating inputs before computing"""
    def _validate_inputs(self, ranked_items: Sequence[int], top_k: int) -> MetricResult | None:
        if not isinstance(top_k, int) or isinstance(top_k, bool):
            raise ValueError("Top K must be a positive integer")
        if top_k <= 0:
            raise ValueError("Top K must be a positive integer")
        
        if not all(isinstance(item_id, int) and not isinstance(item_id, bool) for item_id in ranked_items):
            raise ValueError("Item ID must be a positive integer")
        if not all(item_id > 0 for item_id in ranked_items):
            raise ValueError("Item ID must be a positive integer")
        
        unique_item_id = set()
        for item_id in ranked_items:
            if item_id not in self._catalog_item_ids:
                raise InvalidDataError(f"{item_id} is not in catalog")
            if item_id not in unique_item_id:
                unique_item_id.add(item_id)
            else:
                raise ValueError(f"{item_id} appears more than one time")
            
    

    def _find_missing_genres(self, items: Sequence[int]) -> int | None:
        if not isinstance(items, Sequence):
            raise ValueError("Items must be a sequence of integer")
        for item_id in items:
            if len(self._genres[item_id]) == 0:
                return item_id 
        return None
     

    def _sum_pairwise_distances(self, items: Sequence[int]) -> int | float:
        total_diversity = 0
        for i in range(len(items) - 1):
            for j in range(i + 1, len(items)):
                jaccard_similarity_result = 1 - jaccard_similarity(self._genres[items[i]], self._genres[items[j]])
                total_diversity += jaccard_similarity_result 
        return total_diversity
    
    def _undefined_result(self, *, status: str, reason: str | None):
        if not isinstance(status, str):
            raise ValueError("Status must be a string")
        if not isinstance(reason, (str, type(None))):
            raise ValueError("Reason must be a string or a None value")
        
        return MetricResult(
            name = self.name,
            value = None,
            status = status,
            unit = "pairs",
            numerator = None,
            denominator = None,
            support_count = 0, 
            excluded_count = 0,
            reason = reason
        )
        


    def compute(self, ranked_items: Sequence[int], *, top_k: int) -> MetricResult | None:

        if (
            isinstance(ranked_items, (str, bytes, bytearray))
            or not isinstance(ranked_items, Sequence)
        ):
            raise InvalidDataError("Ranked items must be a sequence of item_id")
        ranked_items = tuple(ranked_items)
        self._validate_inputs(ranked_items, top_k)

        if top_k == 1:
            result = self._undefined_result(status = "undefined_k_too_small", reason = "ILD@K algorithm needs at least 2 films to process")
            return result


        if len(ranked_items) < top_k:
            if self._require_full_k:
                result = self._undefined_result(status = "undefined_short_list", reason = "The system recommends less than k elements")
                return result 
            else:
                
                if len(ranked_items) < 2:
                    return self._undefined_result(status = "undefined_short_list", reason = "ILD needs at least two films to process")
                

                items = ranked_items[:top_k]

                missing_genres = self._find_missing_genres(items)
                if missing_genres is not None:
                    return self._undefined_result(status = "undefined_missing_metadata", reason = f"{missing_genres} does not have genres")

                current_value = self._sum_pairwise_distances(ranked_items)
                return MetricResult(
                    name = self.name, 
                    value = current_value / (len(ranked_items) * (len(ranked_items) - 1) // 2),
                    status = "ok",
                    unit = "pairs",
                    numerator = current_value, 
                    denominator = len(ranked_items) * (len(ranked_items) - 1) // 2,
                    support_count = len(ranked_items) * (len(ranked_items) - 1) // 2,
                    excluded_count = 0,
                    reason = None 
                )
            
        items = ranked_items[:top_k]
        missing_genres = self._find_missing_genres(items)

        if missing_genres is not None:
            return self._undefined_result(status = "undefined_missing_metadata", reason = f"{missing_genres} does not have genres")
            
            

        current_value = self._sum_pairwise_distances(items)
        return MetricResult(
            name = self.name,
            value = current_value / (top_k * (top_k - 1) // 2),
            status = "ok",
            unit = "pairs",
            numerator = current_value,
            denominator = top_k * (top_k - 1) // 2,
            support_count = top_k * (top_k - 1) // 2,
            excluded_count = 0,
            reason = None
        )







        

        
        

        
    








        






