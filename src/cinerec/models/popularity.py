from collections.abc import Mapping
from math import isfinite

from cinerec.exceptions import (
    InvalidDataError,
    InvalidRequestError,
    ModelNotFittedError,
    UnknownItemError,
)
from cinerec.models.base_recommender import BaseRecommender


class PopularityRecommender(BaseRecommender):
    def _train(self, train_data):
        self._positive_cnt = {}
        for interaction in train_data.interactions:
            item_id = interaction.item_id
            if item_id not in self._positive_cnt:
                self._positive_cnt[item_id] = 0
            if interaction.rating >= 4.0:
                self._positive_cnt[item_id] += 1

    def _get_score(self, user_id, item_id):
        if item_id not in self._positive_cnt:
            return float("-inf")
        return float(self._positive_cnt[item_id])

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

    def prepare_profile(self, ratings):
        # Validate the profile; popularity counts remain fixed from train.
        self._validate_profile(ratings)
        return _PreparedPopularityProfile(self)

    def score_profile(self, ratings, item_id):
        prepared_profile = self.prepare_profile(ratings)
        return prepared_profile.score(item_id)


class _PreparedPopularityProfile:
    def __init__(self, model):
        self._model = model
        self._fit_revision = model.fit_revision

    def _get_fit_revision(self):
        return self._fit_revision

    fit_revision = property(_get_fit_revision)

    def score(self, item_id):
        if not self._model.is_fitted:
            raise ModelNotFittedError("Model chua duoc fit")
        if self._model.fit_revision != self._fit_revision:
            raise InvalidRequestError("Model da fit lai, can prepare_profile lai")
        self._model._check_item_id(item_id)
        return self._model._get_score(None, item_id)
