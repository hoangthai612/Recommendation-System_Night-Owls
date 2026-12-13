import unittest

from cinerec.exceptions import (
    InvalidDataError, InvalidRequestError, ModelNotFittedError, UnknownItemError,
)
from cinerec.models import PopularityRecommender
from tests.test_models import make_data


class PopularityProfileTests(unittest.TestCase):
    def make_model(self):
        model = PopularityRecommender()
        model.fit(make_data())
        return model

    def test_profiles_do_not_change_train_counts(self):
        model = self.make_model()
        counts = dict(model._positive_cnt)
        for ratings in ({}, {10: 1}, {10: 5, 20: 2}):
            prepared = model.prepare_profile(ratings)
            for item_id in (10, 20, 30, 40, 50):
                self.assertEqual(prepared.score(item_id), model.score(1, item_id))
                self.assertEqual(model.score_profile(ratings, item_id),
                                 model.score(1, item_id))
        self.assertEqual(counts, model._positive_cnt)
        self.assertEqual(model.score_profile({}, 40), 0.0)
        self.assertEqual(model.score_profile({}, 50), float('-inf'))

    def test_invalid_profiles_and_target_items(self):
        model = self.make_model()
        for ratings in ([], None, {10: True}, {10: 0}, {10: -1},
                        {10: float('nan')}, {10: float('inf')},
                        {10: '5'}, {10: 10**400}):
            with self.subTest(ratings=ratings):
                with self.assertRaises(InvalidDataError):
                    model.prepare_profile(ratings)
        for ratings in ({999: 5}, {True: 5}, {'10': 5}):
            with self.assertRaises(UnknownItemError):
                model.prepare_profile(ratings)
        for item_id in (999, True, '10'):
            with self.assertRaises(UnknownItemError):
                model.score_profile({}, item_id)

    def test_unfitted_and_failed_refit(self):
        model = PopularityRecommender()
        with self.assertRaises(ModelNotFittedError):
            model.prepare_profile({})
        model.fit(make_data())
        prepared = model.prepare_profile({})
        with self.assertRaises(InvalidDataError):
            model.fit(None)
        with self.assertRaises(ModelNotFittedError):
            prepared.score(10)

    def test_prepared_profile_rejects_refitted_model(self):
        model = self.make_model()
        prepared = model.prepare_profile({10: 5})
        revision = prepared.fit_revision
        model.fit(make_data())
        self.assertEqual(prepared.fit_revision, revision)
        with self.assertRaises(InvalidRequestError):
            prepared.score(10)
        self.assertEqual(model.prepare_profile({}).score(10), 2.0)

    def test_caller_mutation_does_not_affect_prepared_profile(self):
        model = self.make_model()
        ratings = {10: 5}
        prepared = model.prepare_profile(ratings)
        ratings[999] = float('nan')
        self.assertEqual(prepared.score(10), 2.0)


if __name__ == '__main__':
    unittest.main()
