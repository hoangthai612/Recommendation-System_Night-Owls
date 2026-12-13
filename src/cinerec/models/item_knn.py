from collections.abc import Mapping
from heapq import heappush, heapreplace
from math import isfinite, sqrt

from cinerec.exceptions import (
    InvalidDataError, InvalidRequestError, ModelNotFittedError, UnknownItemError,
)
from cinerec.models.base_recommender import BaseRecommender


class ItemKNNRecommender(BaseRecommender):
    def __init__(self, *, num_neighbors=20):
        super().__init__()
        self._check_num_neighbors(num_neighbors)
        self.num_neighbors = num_neighbors

    def _check_num_neighbors(self, num_neighbors):
        if type(num_neighbors) is not int or num_neighbors <= 0:
            raise InvalidRequestError("num_neighbors phai la so nguyen duong")

    def _train(self, train_data):
        self._check_num_neighbors(self.num_neighbors)
        self._user_ratings = {}
        self._item_ratings = {}
        self._item_norms = {}
        self._neighbors = {}

        interactions = sorted(train_data.interactions, key=self._interaction_order)

        for interaction in interactions:
            user_id = interaction.user_id
            item_id = interaction.item_id

            if user_id not in self._user_ratings:
                self._user_ratings[user_id] = {}
            if item_id not in self._item_ratings:
                self._item_ratings[item_id] = {}

            self._user_ratings[user_id][item_id] = interaction.rating
            self._item_ratings[item_id][user_id] = interaction.rating

        for item_id in sorted(self._item_ratings):
            total = 0.0
            for rating in self._item_ratings[item_id].values():
                total += rating * rating

            if not isfinite(total) or total == 0:
                raise InvalidDataError("Rating qua lon hoac khong the tinh cosine")
            self._item_norms[item_id] = sqrt(total)

        self._build_neighbors()

    def _interaction_order(self, interaction):
        return interaction.user_id, interaction.item_id

    def _neighbor_order(self, neighbor):
        return -neighbor[1], neighbor[0]

    def _add_neighbor(self, heap, item_id, similarity):
        candidate = (similarity, -item_id)
        if len(heap) < self.num_neighbors:
            heappush(heap, candidate)
        elif candidate > heap[0]:
            heapreplace(heap, candidate)

    def _build_neighbors(self):
        normalized_rows = {}
        item_positions = {}
        neighbor_heaps = {}

        for item_id in self._item_ratings:
            item_positions[item_id] = []
            neighbor_heaps[item_id] = []

        for user_id, ratings in self._user_ratings.items():
            row = []
            for item_id, rating in ratings.items():
                item_positions[item_id].append((user_id, len(row)))
                row.append((item_id, rating / self._item_norms[item_id]))
            normalized_rows[user_id] = row

        for item_id in sorted(self._item_ratings):
            similarities = {}

            for user_id, position in item_positions[item_id]:
                row = normalized_rows[user_id]
                rating = row[position][1]

                for other_id, other_rating in row[position + 1:]:
                    similarities[other_id] = (
                        similarities.get(other_id, 0.0) + rating * other_rating
                    )

            for other_id, similarity in similarities.items():
                if similarity > 0:
                    similarity = min(similarity, 1.0)
                    self._add_neighbor(neighbor_heaps[item_id], other_id, similarity)
                    self._add_neighbor(neighbor_heaps[other_id], item_id, similarity)

        for item_id, heap in neighbor_heaps.items():
            neighbors = []
            for similarity, negative_id in heap:
                neighbors.append((-negative_id, similarity))
            neighbors.sort(key=self._neighbor_order)
            self._neighbors[item_id] = neighbors

    def _get_score(self, user_id, item_id):
        if user_id not in self._user_ratings:
            return float("-inf")
        return self._score_with_ratings(self._user_ratings[user_id], item_id)

    def _score_with_ratings(self, ratings, item_id):
        """Use train-selected neighbors with the supplied visible ratings only."""
        if item_id not in self._neighbors:
            return float("-inf")
        weighted_sum = 0.0
        similarity_sum = 0.0
        for neighbor_id, similarity in self._neighbors[item_id]:
            if neighbor_id in ratings:
                rating = ratings[neighbor_id]
                weighted_sum += similarity * rating
                similarity_sum += similarity
        if similarity_sum == 0:
            return float("-inf")
        if not isfinite(weighted_sum):
            raise InvalidDataError("Diem ItemKNN bi tran so")
        score = weighted_sum / similarity_sum
        if not isfinite(score):
            raise InvalidDataError("Diem ItemKNN khong huu han")
        return score

    def _check_item_id(self, item_id):
        if type(item_id) is not int or item_id not in self._item_ids:
            raise UnknownItemError("item_id khong ton tai")

    def _validate_profile(self, ratings):
        if not self.is_fitted:
            raise ModelNotFittedError("Model chua duoc fit")
        if not isinstance(ratings, Mapping):
            raise InvalidDataError("ratings phai la mapping item_id -> rating")
        copied_ratings = {}
        for item_id, rating in ratings.items():
            self._check_item_id(item_id)
            if type(rating) not in (int, float):
                raise InvalidDataError("Rating phai la so")
            try:
                rating_value = float(rating)
            except OverflowError:
                raise InvalidDataError("Rating qua lon")
            if not isfinite(rating_value) or rating_value <= 0:
                raise InvalidDataError("Rating phai duong va huu han")
            copied_ratings[item_id] = rating_value
        return copied_ratings

    def item_neighbors(self, item_id):
        """Immutable snapshot, ordered by similarity descending then ID ascending."""
        if not self.is_fitted:
            raise ModelNotFittedError("Model chua duoc fit")
        self._check_item_id(item_id)
        return tuple(self._neighbors.get(item_id, ()))

    def prepare_profile(self, ratings):
        return _PreparedItemKNNProfile(self, self._validate_profile(ratings))

    def score_profile(self, ratings, item_id):
        return self.prepare_profile(ratings).score(item_id)


class _PreparedItemKNNProfile:
    def __init__(self, model, ratings):
        self._model = model
        self._ratings = dict(ratings)
        self._fit_revision = model.fit_revision

    def _get_fit_revision(self):
        return self._fit_revision

    fit_revision = property(_get_fit_revision)

    def score(self, item_id):
        if not self._model.is_fitted:
            raise ModelNotFittedError("Model chua duoc fit")
        if self._fit_revision != self._model.fit_revision:
            raise InvalidRequestError("Model da fit lai, can prepare_profile lai")
        self._model._check_item_id(item_id)
        return self._model._score_with_ratings(self._ratings, item_id)

