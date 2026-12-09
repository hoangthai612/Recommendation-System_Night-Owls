"""Explicit-rating MF and request-local fold-in, implemented with Python lists.

For each observed training rating: loss = error**2 / 2 + regularization / 2
* (squared norm of user vector + squared norm of movie vector).
Regularization is applied per observed rating, using pre-update factors.
Fold-in fixes the movie vectors and penalizes only the local user vector.
Public prediction returns raw ranking scores without clipping.
See docs/phase2/MF_HANDOFF.md for the integration contract.
"""

from cinerec.models.base_recommender import BaseRecommender
from math import isfinite
import random
from collections.abc import Mapping

from cinerec.exceptions import (
    InvalidDataError,
    InvalidRequestError,
    ModelNotFittedError,
    UnknownItemError
)

class MatrixFactorizationRecommender(BaseRecommender) :
    def __init__(
        self,
        num_factors = 32,
        num_epochs = 20,
        learning_rate = 0.01,
        regularization = 0.02,
        random_seed = 42,
        profile_epochs = 30,
        profile_learning_rate = 0.01
    ) :
        BaseRecommender.__init__(self)
        self.num_factors = num_factors
        self.num_epochs = num_epochs
        self.learning_rate = learning_rate
        self.regularization = regularization
        self.random_seed = random_seed
        self.profile_epochs = profile_epochs
        self.profile_learning_rate = profile_learning_rate
        self._check_config()


    def _check_config(self) :
        if type(self.num_factors) is not int or self.num_factors <= 0 :
            raise InvalidRequestError("num_factors phai la so duong")
        if type(self.num_epochs) is not int or self.num_epochs <= 0 :
            raise InvalidRequestError("num_epochs phai la so duong")
        if type(self.profile_epochs) is not int or self.profile_epochs <= 0:
            raise InvalidRequestError("profile_epochs phai la so nguyen duong")
        if type(self.random_seed) is not int:
            raise InvalidRequestError("random_seed phai la so nguyen")

        if (
            type(self.learning_rate) not in (int, float)
            or not isfinite(self.learning_rate)
            or self.learning_rate <= 0
        ) :
            raise InvalidRequestError("learning_rate phai duong va huu han")

        if (
            type(self.profile_learning_rate) not in (int, float)
            or not isfinite(self.profile_learning_rate)
            or self.profile_learning_rate <= 0
        ):
            raise InvalidRequestError(
                "profile_learning_rate phai duong va huu han"
            )

        if (
            type(self.regularization) not in (int, float)
            or not isfinite(self.regularization)
            or self.regularization < 0
        ):
            raise InvalidRequestError(
                "regularization phai khong am va huu han"
            )

    def _train(self, train_data) :
        self._check_config()
        self._user_to_index  = {}
        self._item_to_index = {}

        # Compress
        user_ids = set()
        item_ids = set()

        for interaction in train_data.interactions :
            user_ids.add(interaction.user_id)
            item_ids.add(interaction.item_id)

        user_ids = sorted(user_ids)
        item_ids = sorted(item_ids)

        for idx in range(len(user_ids)) :
            u_id = user_ids[idx]
            self._user_to_index[u_id] = idx

        for idx in range(len(item_ids)) :
            i_id = item_ids[idx]
            self._item_to_index[i_id] = idx
        ###

        ## Init latent factors
        rng = random.Random(self.random_seed)

        self._user_latent_factors = []
        self._movie_latent_factors = []

        for user_index in range(len(self._user_to_index)):
            user_vector = []

            for factor_index in range(self.num_factors):
                user_vector.append(rng.uniform(-0.1, 0.1))

            self._user_latent_factors.append(user_vector)

        for movie_index in range(len(self._item_to_index)):
            movie_vector = []

            for factor_index in range(self.num_factors):
                movie_vector.append(rng.uniform(-0.1, 0.1))

            self._movie_latent_factors.append(movie_vector)
        ###


        training_ratings = []

        for interaction in train_data.interactions :
            user_index = self._user_to_index[interaction.user_id]
            movie_index = self._item_to_index[interaction.item_id]
            rating = interaction.rating

            training_ratings.append((user_index, movie_index, rating))


        training_ratings.sort()

        for epoch in range(self.num_epochs) :
            rng.shuffle(training_ratings)
            for user_index, movie_index, rating in training_ratings:
                predicted_rating = self._predict_by_index(user_index, movie_index)
                error = rating - predicted_rating
                if not isfinite(error):
                    raise InvalidDataError("MF bi loi so hoc khi train")

                user_vector = self._user_latent_factors[user_index]
                movie_vector = self._movie_latent_factors[movie_index]

                for factor_index in range(self.num_factors) :
                    old_user_factor = user_vector[factor_index]
                    old_movie_factor = movie_vector[factor_index]

                    new_user_factor = (
                        old_user_factor
                        + self.learning_rate * (
                            error * old_movie_factor
                            - self.regularization * old_user_factor
                        )
                    )
                    new_movie_factor = (
                        old_movie_factor
                        + self.learning_rate * (
                            error * old_user_factor
                            - self.regularization * old_movie_factor
                        )
                    )
                    if (
                        not isfinite(new_user_factor)
                        or not isfinite(new_movie_factor)
                    ):
                        raise InvalidDataError(
                            "MF bi tran so, can kiem tra learning_rate"
                        )
                    user_vector[factor_index] = new_user_factor
                    movie_vector[factor_index] = new_movie_factor

        # A final update must not leave non-finite predictions in a fitted model.
        for user_index, movie_index, rating in training_ratings:
            self._predict_by_index(user_index, movie_index)

    def _predict_by_index(self, user_index, movie_index):
        user_vector = self._user_latent_factors[user_index]
        movie_vector = self._movie_latent_factors[movie_index]

        predicted_rating = 0.0

        for factor_index in range(len(user_vector)):
            predicted_rating += user_vector[factor_index] * movie_vector[factor_index]

        if not isfinite(predicted_rating):
            raise InvalidDataError("Diem du doan MF khong huu han")

        return predicted_rating


    def _get_score(self, user_id, item_id):
        if user_id not in self._user_to_index:
            return float("-inf")

        if item_id not in self._item_to_index:
            return float("-inf")

        user_index = self._user_to_index[user_id]
        movie_index = self._item_to_index[item_id]

        return self._predict_by_index(user_index, movie_index)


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

    def _fold_in_user(self, ratings):
        self._check_config()
        copied_ratings = self._validate_profile(ratings)
        profile_ratings = []

        for item_id in sorted(copied_ratings):
            if item_id in self._item_to_index:
                movie_index = self._item_to_index[item_id]
                rating = copied_ratings[item_id]
                profile_ratings.append((movie_index, rating))

        if len(profile_ratings) == 0:
            return None

        rng = random.Random(self.random_seed)
        user_vector = []
        num_factors = len(self._movie_latent_factors[0])

        for factor_index in range(num_factors):
            user_vector.append(rng.uniform(-0.1, 0.1))

        for epoch in range(self.profile_epochs):
            rng.shuffle(profile_ratings)

            for movie_index, rating in profile_ratings:
                movie_vector = self._movie_latent_factors[movie_index]
                predicted_rating = 0.0

                for factor_index in range(num_factors):
                    predicted_rating += (
                        user_vector[factor_index] * movie_vector[factor_index]
                    )

                error = rating - predicted_rating
                if not isfinite(error):
                    raise InvalidDataError("Fold-in bi loi so hoc")

                for factor_index in range(num_factors):
                    old_user_factor = user_vector[factor_index]
                    movie_factor = movie_vector[factor_index]
                    new_user_factor = (
                        old_user_factor
                        + self.profile_learning_rate * (
                            error * movie_factor
                            - self.regularization * old_user_factor
                        )
                    )
                    if not isfinite(new_user_factor):
                        raise InvalidDataError("Fold-in bi tran so")
                    user_vector[factor_index] = new_user_factor

        return user_vector

    def prepare_profile(self, ratings):
        user_vector = self._fold_in_user(ratings)
        return _PreparedMFProfile(self, user_vector)

    def score_profile(self, ratings, item_id):
        prepared_profile = self.prepare_profile(ratings)
        return prepared_profile.score(item_id)


class _PreparedMFProfile:

    def __init__(self, model, user_vector):
        self._model = model
        self._fit_revision = model.fit_revision
        if user_vector is None:
            self._user_vector = None
        else:
            self._user_vector = tuple(user_vector)

    def _get_fit_revision(self):
        return self._fit_revision

    fit_revision = property(_get_fit_revision)

    def score(self, item_id):
        if not self._model.is_fitted:
            raise ModelNotFittedError("Model chua duoc fit")
        if self._model.fit_revision != self._fit_revision:
            raise InvalidRequestError("Model da fit lai, can prepare_profile lai")

        self._model._check_item_id(item_id)
        if self._user_vector is None:
            return float("-inf")
        if item_id not in self._model._item_to_index:
            return float("-inf")

        movie_index = self._model._item_to_index[item_id]
        movie_vector = self._model._movie_latent_factors[movie_index]
        predicted_rating = 0.0

        for factor_index in range(len(self._user_vector)):
            predicted_rating += (
                self._user_vector[factor_index] * movie_vector[factor_index]
            )

        if not isfinite(predicted_rating):
            raise InvalidDataError("Diem profile MF khong huu han")
        return float(predicted_rating)
