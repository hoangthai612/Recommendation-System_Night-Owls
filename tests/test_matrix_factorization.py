"""MF numerical checks, cold-start contracts and request-local fold-in."""
import copy
import math
import pickle
import random
import unittest

from cinerec.entities import Interaction
from cinerec.evaluation import Evaluator, RecallAtK, NDCGAtK
from cinerec.exceptions import (
    InvalidDataError, InvalidRequestError, ModelNotFittedError,
    UnknownItemError, UnknownUserError,
)
from cinerec.models import MatrixFactorizationRecommender
from cinerec.services import RecommendationService
from tests.test_models import make_data


class MatrixFactorizationTests(unittest.TestCase):
    def make_model(self, **kwargs):
        config = dict(num_factors=2, num_epochs=5, profile_epochs=10)
        config.update(kwargs)
        model = MatrixFactorizationRecommender(**config)
        model.fit(make_data())
        return model

    def single_rating_data(self):
        return make_data().with_interactions((Interaction(1, 10, 5.0),))

    def test_one_sgd_step_uses_preupdate_values(self):
        model = MatrixFactorizationRecommender(
            num_factors=2, num_epochs=1, learning_rate=0.1,
            regularization=0.02, random_seed=42,
        )
        generator = random.Random(42)
        user_vector = [generator.uniform(-0.1, 0.1) for _ in range(2)]
        movie_vector = [generator.uniform(-0.1, 0.1) for _ in range(2)]
        error = 5.0 - sum(a*b for a, b in zip(user_vector, movie_vector))
        expected_user = [p + 0.1*(error*q - 0.02*p)
                         for p, q in zip(user_vector, movie_vector)]
        expected_movie = [q + 0.1*(error*p - 0.02*q)
                          for p, q in zip(user_vector, movie_vector)]
        model.fit(self.single_rating_data())
        for got, want in zip(model._user_latent_factors[0], expected_user):
            self.assertAlmostEqual(got, want, places=14)
        for got, want in zip(model._movie_latent_factors[0], expected_movie):
            self.assertAlmostEqual(got, want, places=14)

    def test_training_learns_observed_rating(self):
        model = MatrixFactorizationRecommender(
            num_factors=2, num_epochs=200, learning_rate=0.02,
            regularization=0.0,
        )
        model.fit(self.single_rating_data())
        self.assertLess(abs(model.score(1, 10) - 5.0), 0.01)

    def test_score_equals_dot_product(self):
        model = self.make_model()
        u = model._user_to_index[1]
        i = model._item_to_index[30]
        want = sum(a*b for a, b in zip(
            model._user_latent_factors[u], model._movie_latent_factors[i]))
        self.assertEqual(model.score(1, 30), want)

    def test_same_seed_and_canonical_input_order(self):
        data = make_data()
        first = self.make_model()
        second = MatrixFactorizationRecommender(
            num_factors=2, num_epochs=5, profile_epochs=10,
        )
        second.fit(data.with_interactions(tuple(reversed(data.interactions))))
        self.assertEqual(first._user_latent_factors, second._user_latent_factors)
        self.assertEqual(first._movie_latent_factors, second._movie_latent_factors)

    def test_legacy_boundary_and_cold_entities(self):
        model = MatrixFactorizationRecommender()
        with self.assertRaises(ModelNotFittedError):
            model.score(1, 10)
        model.fit(make_data())
        self.assertEqual(model.score(4, 10), float('-inf'))
        self.assertEqual(model.score(1, 50), float('-inf'))
        for value in (True, 1.0, '1', 999, None):
            with self.subTest(user=value):
                with self.assertRaises(UnknownUserError):
                    model.score(value, 10)
        for value in (True, 10.0, '10', 999, None):
            with self.subTest(item=value):
                with self.assertRaises(UnknownItemError):
                    model.score(1, value)

    def test_invalid_configuration(self):
        for name in ('num_factors', 'num_epochs', 'profile_epochs'):
            for value in (0, -1, True, 1.5, None, '2'):
                with self.subTest(name=name, value=value):
                    with self.assertRaises(InvalidRequestError):
                        MatrixFactorizationRecommender(**{name: value})
        for name in ('learning_rate', 'profile_learning_rate'):
            for value in (0, -1, True, None, '0.1', math.nan, math.inf):
                with self.subTest(name=name, value=value):
                    with self.assertRaises(InvalidRequestError):
                        MatrixFactorizationRecommender(**{name: value})
        for value in (-1, True, None, '0.1', math.nan, math.inf):
            with self.subTest(reg=value):
                with self.assertRaises(InvalidRequestError):
                    MatrixFactorizationRecommender(regularization=value)
        for value in (True, 1.5, None, '42'):
            with self.assertRaises(InvalidRequestError):
                MatrixFactorizationRecommender(random_seed=value)

    def test_refit_resets_factors_and_catalog_support(self):
        model = self.make_model()
        model.fit(self.single_rating_data())
        reference = MatrixFactorizationRecommender(
            num_factors=2, num_epochs=5, profile_epochs=10,
        )
        reference.fit(self.single_rating_data())
        self.assertEqual(model._user_latent_factors, reference._user_latent_factors)
        self.assertEqual(model._movie_latent_factors, reference._movie_latent_factors)
        self.assertEqual(model.score(2, 10), float('-inf'))
        self.assertEqual(model.score(1, 20), float('-inf'))

    def test_failed_fit_invalidates_and_can_recover(self):
        model = self.make_model()
        model.num_factors = 0
        with self.assertRaises(InvalidRequestError):
            model.fit(make_data())
        self.assertFalse(model.is_fitted)
        with self.assertRaises(ModelNotFittedError):
            model.score(1, 10)
        model.num_factors = 2
        model.fit(make_data())
        self.assertTrue(math.isfinite(model.score(1, 30)))

    def test_divergent_training_is_not_marked_fitted(self):
        model = MatrixFactorizationRecommender(
            num_factors=2, num_epochs=2, learning_rate=1e308,
        )
        with self.assertRaises(InvalidDataError):
            model.fit(self.single_rating_data())
        self.assertFalse(model.is_fitted)

    def test_fold_in_one_step_math_and_fixed_movie_vectors(self):
        model = self.make_model(profile_epochs=1, profile_learning_rate=0.1)
        movie_index = model._item_to_index[10]
        model._movie_latent_factors[movie_index] = [0.4, 0.5]
        before = copy.deepcopy(model._movie_latent_factors)
        generator = random.Random(model.random_seed)
        old_user = [generator.uniform(-0.1, 0.1) for _ in range(2)]
        error = 5 - sum(a*b for a, b in zip(old_user, [0.4, 0.5]))
        expected = [p + 0.1*(error*q - model.regularization*p)
                    for p, q in zip(old_user, [0.4, 0.5])]
        got = model._fold_in_user({10: 5.0})
        for actual, want in zip(got, expected):
            self.assertAlmostEqual(actual, want, places=14)
        self.assertEqual(before, model._movie_latent_factors)

    def test_profile_changes_score_and_is_request_local(self):
        model = self.make_model()
        before_users = copy.deepcopy(model._user_latent_factors)
        before_movies = copy.deepcopy(model._movie_latent_factors)
        baseline = model.score(1, 30)
        high = model.prepare_profile({10: 5.0})
        high_score = high.score(10)
        low = model.prepare_profile({10: 1.0})
        self.assertGreater(high_score, low.score(10))
        self.assertEqual(high_score, high.score(10))
        self.assertEqual(before_users, model._user_latent_factors)
        self.assertEqual(before_movies, model._movie_latent_factors)
        self.assertEqual(baseline, model.score(1, 30))

    def test_profile_is_copied_and_order_deterministic(self):
        model = self.make_model()
        ratings = {10: 5.0, 20: 2.0}
        prepared = model.prepare_profile(ratings)
        original_score = prepared.score(30)
        ratings[10] = 1
        ratings.clear()
        self.assertEqual(original_score, prepared.score(30))
        reverse = model.prepare_profile({20: 2.0, 10: 5.0})
        self.assertEqual(original_score, reverse.score(30))

    def test_empty_unsupported_and_unknown_profiles(self):
        model = self.make_model()
        for ratings in ({}, {50: 5.0}):
            with self.subTest(ratings=ratings):
                prepared = model.prepare_profile(ratings)
                self.assertEqual(prepared.score(10), float('-inf'))
                self.assertEqual(prepared.score(50), float('-inf'))
                with self.assertRaises(UnknownItemError):
                    prepared.score(999)
        self.assertEqual(model.prepare_profile({10: 5}).score(50), float('-inf'))
        with self.assertRaises(UnknownItemError):
            model.prepare_profile({999: 5})

    def test_invalid_profile_inputs(self):
        model = self.make_model()
        for ratings in (None, [], [(10, 5)], {10: True}, {10: '5'},
                        {10: 0}, {10: -1}, {10: math.nan}, {10: math.inf},
                        {10: 10**1000}):
            with self.subTest(ratings=repr(ratings)[:50]):
                with self.assertRaises(InvalidDataError):
                    model.prepare_profile(ratings)
        for item_id in (True, 10.0, '10', -1, 999):
            with self.assertRaises(UnknownItemError):
                model.prepare_profile({item_id: 5})

    def test_profile_requires_fitted_model(self):
        model = MatrixFactorizationRecommender()
        with self.assertRaises(ModelNotFittedError):
            model.prepare_profile({})
        with self.assertRaises(ModelNotFittedError):
            model.score_profile({10: 5}, 30)

    def test_prepare_runs_fold_in_once_per_ranking(self):
        class CountingModel(MatrixFactorizationRecommender):
            def _fold_in_user(self, ratings):
                self.fold_in_calls += 1
                return MatrixFactorizationRecommender._fold_in_user(self, ratings)
        model = CountingModel(num_factors=2, num_epochs=3)
        model.fold_in_calls = 0
        model.fit(make_data())
        prepared = model.prepare_profile({10: 5, 20: 2})
        for item_id in (10, 20, 30, 40, 50):
            prepared.score(item_id)
        self.assertEqual(model.fold_in_calls, 1)
        self.assertEqual(prepared.score(30), model.score_profile({10: 5, 20: 2}, 30))

    def test_prepared_revision_invalidated_after_success_or_failure(self):
        model = self.make_model()
        self.assertEqual(model.fit_revision, 1)
        prepared = model.prepare_profile({10: 5})
        self.assertEqual(prepared.fit_revision, 1)
        model.fit(make_data())
        self.assertEqual(model.fit_revision, 2)
        with self.assertRaises(InvalidRequestError):
            prepared.score(30)
        prepared = model.prepare_profile({10: 5})
        with self.assertRaises(InvalidDataError):
            model.fit(None)
        self.assertEqual(model.fit_revision, 3)
        with self.assertRaises(ModelNotFittedError):
            prepared.score(30)
        with self.assertRaises(AttributeError):
            model.fit_revision = 20

    def test_divergent_fold_in_leaves_shared_model_unchanged(self):
        model = self.make_model(profile_learning_rate=1e308)
        before_users = copy.deepcopy(model._user_latent_factors)
        before_movies = copy.deepcopy(model._movie_latent_factors)
        with self.assertRaises(InvalidDataError):
            model.prepare_profile({10: 1e308})
        self.assertTrue(model.is_fitted)
        self.assertEqual(before_users, model._user_latent_factors)
        self.assertEqual(before_movies, model._movie_latent_factors)

    def test_model_pickle_roundtrip_preserves_mapping_and_scores(self):
        model = self.make_model()
        restored = pickle.loads(pickle.dumps(model))
        self.assertEqual(model.score(1, 30), restored.score(1, 30))
        self.assertEqual(model.fit_revision, restored.fit_revision)
        self.assertEqual(model.score_profile({10: 5}, 30),
                         restored.score_profile({10: 5}, 30))

    def test_legacy_service_and_evaluator_accept_mf(self):
        model = self.make_model()
        service = RecommendationService({'mf': model})
        recommendations = service.recommend(1, 10, 'mf')
        self.assertEqual({rec.movie.item_id for rec in recommendations}, {30, 40})
        self.assertTrue(all(math.isfinite(rec.ranking_score) for rec in recommendations))
        heldout = make_data().with_interactions((Interaction(1, 30, 5.0),))
        result = Evaluator().evaluate(model, heldout, [RecallAtK(), NDCGAtK()], top_k=2)
        self.assertEqual(result['recall_at_k'], 1.0)
        self.assertGreater(result['ndcg_at_k'], 0)
        self.assertLessEqual(result['ndcg_at_k'], 1)


if __name__ == '__main__':
    unittest.main()
