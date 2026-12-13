from math import isnan

from cinerec.data.dataset import InteractionDataset # danh sach user, phim, luot danh gia
from cinerec.exceptions import (
    InvalidDataError, # bao loi du lieu k hop le
    ModelNotFittedError, # loi khi model chua hoc du lieu train (chua goi fit())
    UnknownItemError, # item_id khong co trong danh sach phim
    UnknownUserError, # user_id khong co trong danh sach user
)

class BaseRecommender:
    def __init__(self):
        self._training_data = None
        self._fit_revision = 0
        self._user_ids = set()
        self._item_ids = set()

    def fit(self, train_data):
        self._fit_revision += 1
        self._training_data = None
        self._user_ids = set()
        self._item_ids = set()

        if not isinstance(train_data, InteractionDataset):
            raise InvalidDataError("train_data must be an InteractionDataset")

        if len(train_data.interactions) == 0:
            raise InvalidDataError("train_data must not be empty")

        self._fit_impl(train_data)

        for user in train_data.users:
            self._user_ids.add(user.user_id)

        for movie in train_data.movies:
            self._item_ids.add(movie.item_id)

        self._training_data = train_data

    def score(self, user_id, item_id):
        if not self.is_fitted:
            raise ModelNotFittedError("Model chua duoc fit")

        if type(user_id) is not int or user_id not in self._user_ids:
            raise UnknownUserError(f"user_id khong ton tai: {user_id}")

        if type(item_id) is not int or item_id not in self._item_ids:
            raise UnknownItemError(f"item_id khong ton tai: {item_id}")

        ranking_score = self._score_impl(user_id, item_id)

        if type(ranking_score) not in (int, float):
            raise InvalidDataError("Diem phai la so")

        if isnan(ranking_score) or ranking_score == float("inf"):
            raise InvalidDataError("Diem khong duoc la NaN hoac +inf")

        return float(ranking_score)

    def _get_is_fitted(self):
        return self._training_data is not None

    def _get_training_data(self):
        if not self.is_fitted:
            raise ModelNotFittedError("Model chua duoc fit")
        return self._training_data

    def _get_fit_revision(self):
        return self._fit_revision

    fit_revision = property(_get_fit_revision)
    is_fitted = property(_get_is_fitted)
    training_data = property(_get_training_data)

    def _fit_impl(self, train_data):
        return self._train(train_data)

    def _score_impl(self, user_id, item_id):
        return self._get_score(user_id, item_id)

    def _train(self, train_data):
        raise NotImplementedError("Model con phai viet ham hoc du lieu")

    def _get_score(self, user_id, item_id):
        raise NotImplementedError("Model con phai viet ham tinh diem")
