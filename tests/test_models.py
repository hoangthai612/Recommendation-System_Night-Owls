import unittest

from cinerec.exceptions import (
    InvalidDataError,
    InvalidRequestError,
    ModelNotFittedError,
    UnknownItemError,
    UnknownUserError,
)
from cinerec.models import ItemKNNRecommender, PopularityRecommender
from tests.sample_data import FixedRecommender, tiny_dataset


class ModelContractTests(unittest.TestCase):
    def test_lifecycle_and_id_validation(self) -> None:
        model = FixedRecommender()
        with self.assertRaises(ModelNotFittedError):
            model.score(1, 2)
        model.fit(tiny_dataset())
        self.assertTrue(model.is_fitted)
        self.assertEqual(model.score(1, 2), 0.9)
        with self.assertRaises(UnknownUserError):
            model.score(99, 2)
        with self.assertRaises(UnknownItemError):
            model.score(1, 99)

    def test_empty_train_and_bad_neighbor_count(self) -> None:
        base = tiny_dataset()
        with self.assertRaises(InvalidDataError):
            FixedRecommender().fit(base.with_interactions(()))
        with self.assertRaises(InvalidRequestError):
            ItemKNNRecommender(num_neighbors=0)

    def test_algorithm_placeholders_do_not_claim_to_work(self) -> None:
        for model in (PopularityRecommender(), ItemKNNRecommender()):
            with self.assertRaises(NotImplementedError):
                model.fit(tiny_dataset())
            self.assertFalse(model.is_fitted)

    def test_failed_refit_clears_fitted_state(self) -> None:
        class SometimesFailingRecommender(FixedRecommender):
            should_fail = False

            def _fit_impl(self, train_data) -> None:
                if self.should_fail:
                    raise RuntimeError("deliberate fit failure")

        model = SometimesFailingRecommender()
        model.fit(tiny_dataset())
        self.assertTrue(model.is_fitted)
        model.should_fail = True
        with self.assertRaisesRegex(RuntimeError, "deliberate fit failure"):
            model.fit(tiny_dataset())
        self.assertFalse(model.is_fitted)
        with self.assertRaises(ModelNotFittedError):
            model.score(1, 2)

    def test_score_rejects_nan_and_positive_infinity(self) -> None:
        class BadScoreRecommender(FixedRecommender):
            bad_score = float("nan")

            def _score_impl(self, user_id: int, item_id: int) -> float:
                return self.bad_score

        model = BadScoreRecommender()
        model.fit(tiny_dataset())
        for bad_score in (float("nan"), float("inf")):
            model.bad_score = bad_score
            with self.assertRaises(InvalidDataError):
                model.score(1, 2)

    @unittest.skip("B implements and tests Popularity and ItemKNN ranking formulas")
    def test_real_model_ranking(self) -> None:
        pass

