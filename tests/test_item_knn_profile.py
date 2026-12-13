# Test rating moi: giu nguyen neighbor da hoc, khong sua du lieu chung.
import copy
import pickle
import unittest
from math import sqrt

from cinerec.entities import Interaction
from cinerec.exceptions import (
    InvalidDataError, InvalidRequestError, ModelNotFittedError, UnknownItemError,
)
from cinerec.models import ItemKNNRecommender
from tests.test_models import make_data


class ItemKNNProfileTests(unittest.TestCase):
    def make_model(self, **kwargs):
        model = ItemKNNRecommender(**kwargs)
        model.fit(make_data())
        return model

    def test_hand_calculated_score(self):
        model = self.make_model()
        similarity_10 = 16 / sqrt(32 * 41)
        similarity_20 = 12 / sqrt(32 * 10)
        expected = (5 * similarity_10 + similarity_20) / (similarity_10 + similarity_20)
        self.assertAlmostEqual(model.score_profile({10: 5, 20: 1}, 30), expected)
        self.assertAlmostEqual(model.prepare_profile({10: 5, 20: 1}).score(30), expected)

    def test_train_profile_matches_legacy_scores(self):
        model = self.make_model()
        data = make_data()
        for user in data.users:
            ratings = {}
            for event in data.interactions:
                if event.user_id == user.user_id:
                    ratings[event.item_id] = event.rating
            prepared = model.prepare_profile(ratings)
            for movie in data.movies:
                self.assertEqual(prepared.score(movie.item_id),
                                 model.score(user.user_id, movie.item_id))

    def test_no_hidden_train_history_is_used(self):
        model = self.make_model()
        self.assertEqual(model.score_profile({10: 2}, 30), 2.0)
        self.assertEqual(model.score_profile({}, 30), float('-inf'))

    def test_empty_no_overlap_and_cold_items(self):
        model = self.make_model()
        for ratings in ({}, {40: 5}, {50: 4}):
            self.assertEqual(model.score_profile(ratings, 30), float('-inf'))
        self.assertEqual(model.score_profile({10: 5}, 50), float('-inf'))
        self.assertEqual(model.score_profile({10: 5, 50: 1}, 30), 5.0)

    def test_global_top_neighbors_not_reselected_per_profile(self):
        model = self.make_model(num_neighbors=1)
        self.assertEqual(model.item_neighbors(30)[0][0], 20)
        self.assertEqual(model.score_profile({10: 5}, 30), float('-inf'))
        self.assertEqual(model.score_profile({20: 1}, 30), 1.0)

    def test_neighbor_snapshot_is_immutable_and_ordered(self):
        model = self.make_model()
        neighbors = model.item_neighbors(30)
        self.assertIsInstance(neighbors, tuple)
        self.assertEqual(neighbors, tuple(sorted(neighbors, key=lambda item: (-item[1], item[0]))))
        with self.assertRaises(TypeError):
            neighbors[0] = (50, 1.0)
        self.assertEqual(model.item_neighbors(50), ())
        self.assertEqual(model.item_neighbors(30), neighbors)

    def test_neighbor_tie_prefers_smaller_id(self):
        data = make_data().with_interactions((
            Interaction(1, 10, 5.0), Interaction(1, 20, 5.0),
            Interaction(1, 30, 5.0),
        ))
        model = ItemKNNRecommender(num_neighbors=1)
        model.fit(data)
        self.assertEqual(model.item_neighbors(30), ((10, 1.0),))

    def test_profile_copy_independence_and_no_model_mutation(self):
        model = self.make_model()
        before = copy.deepcopy((model._neighbors, model._item_norms, model._user_ratings))
        ratings = {10: 5}
        first = model.prepare_profile(ratings)
        second = model.prepare_profile({10: 1})
        ratings[10] = 2
        ratings[999] = float('nan')
        self.assertEqual(first.score(30), 5.0)
        self.assertEqual(second.score(30), 1.0)
        self.assertEqual(before, (model._neighbors, model._item_norms, model._user_ratings))

    def test_profile_input_validation(self):
        model = self.make_model()
        for ratings in ([], None, {10: True}, {10: '5'}, {10: 0}, {10: -1},
                        {10: float('nan')}, {10: float('inf')}, {10: 10**400}):
            with self.subTest(ratings=ratings):
                self.assertRaises(InvalidDataError, model.prepare_profile, ratings)
        for ratings in ({999: 5}, {'10': 5}, {True: 5}):
            self.assertRaises(UnknownItemError, model.prepare_profile, ratings)
        for item_id in (999, '10', True):
            self.assertRaises(UnknownItemError, model.score_profile, {}, item_id)
            self.assertRaises(UnknownItemError, model.item_neighbors, item_id)

    def test_lifecycle_and_stale_revision(self):
        model = ItemKNNRecommender()
        self.assertRaises(ModelNotFittedError, model.prepare_profile, {})
        self.assertRaises(ModelNotFittedError, model.item_neighbors, 10)
        model.fit(make_data())
        old = model.prepare_profile({10: 5})
        model.fit(make_data())
        self.assertRaises(InvalidRequestError, old.score, 30)
        current = model.prepare_profile({10: 5})
        self.assertRaises(InvalidDataError, model.fit, None)
        self.assertRaises(ModelNotFittedError, current.score, 30)
        self.assertRaises(ModelNotFittedError, model.item_neighbors, 30)

    def test_refit_replaces_neighbor_graph(self):
        model = self.make_model()
        old = model.item_neighbors(30)
        model.fit(make_data().with_interactions((Interaction(1, 10, 5.0),)))
        self.assertTrue(old)
        self.assertEqual(model.item_neighbors(30), ())
        self.assertEqual(model.score_profile({10: 5}, 30), float('-inf'))

    def test_numeric_overflow_raises_instead_of_returning_infinity(self):
        model = self.make_model()
        # Ba neighbor co similarity = 1: cong ba rating 1e308 se tran so.
        events = []
        for item_id in (10, 20, 30, 40):
            events.append(Interaction(1, item_id, 5.0))
        data = make_data().with_interactions(tuple(events))
        model.fit(data)
        self.assertRaises(
            InvalidDataError, model.score_profile, {10: 1e+308, 20: 1e+308, 40: 1e+308}, 30
        )

    def test_prepared_profile_pickle_round_trip(self):
        prepared = self.make_model().prepare_profile({10: 5, 20: 1})
        restored = pickle.loads(pickle.dumps(prepared))
        self.assertEqual(restored.fit_revision, prepared.fit_revision)
        self.assertEqual(restored.score(30), prepared.score(30))


if __name__ == '__main__':
    unittest.main()
