import unittest

from cinerec.data import DatasetSplits
from cinerec.exceptions import InvalidRequestError, ModelNotFittedError, UnknownModelError, UnknownUserError
from cinerec.services import RecommendationService
from tests.sample_data import FixedRecommender, tiny_dataset


class ServiceContractTests(unittest.TestCase):
    def setUp(self) -> None:
        self.model = FixedRecommender()
        self.service = RecommendationService({"fixed": self.model})

    def test_unseen_top_k_and_deterministic_tie(self) -> None:
        self.model.fit(tiny_dataset())
        results = self.service.recommend(1, 5, "fixed")
        self.assertEqual([entry.movie.item_id for entry in results], [2, 3])
        self.assertEqual([entry.ranking_score for entry in results], [0.9, 0.9])
        self.assertEqual(len(self.service.recommend(1, 1, "fixed")), 1)

    def test_movies_without_any_train_rating_are_not_candidates(self) -> None:
        data = tiny_dataset()
        held_out = data.with_interactions(tuple(event for event in data.interactions if event.item_id == 3))
        train = data.with_interactions(tuple(event for event in data.interactions if event.item_id != 3))
        splits = DatasetSplits(train, data.with_interactions(()), held_out)
        self.model.fit(splits.train)
        self.assertEqual(
            [entry.movie.item_id for entry in self.service.recommend(1, 5, "fixed")],
            [2],
        )

    def test_registered_cold_user_is_allowed(self) -> None:
        self.model.fit(tiny_dataset())
        self.assertEqual(
            [entry.movie.item_id for entry in self.service.recommend(3, 5, "fixed")],
            [2, 3, 1],
        )

    def test_invalid_and_unfitted_requests(self) -> None:
        with self.assertRaises(ModelNotFittedError):
            self.service.recommend(1, 2, "fixed")
        with self.assertRaises(InvalidRequestError):
            self.service.recommend(1, 0, "fixed")
        with self.assertRaises(UnknownModelError):
            self.service.recommend(1, 2, "missing")
        self.model.fit(tiny_dataset())
        with self.assertRaises(UnknownUserError):
            self.service.recommend(99, 2, "fixed")

    def test_bool_parameters_are_not_ids_or_top_k(self) -> None:
        self.model.fit(tiny_dataset())
        with self.assertRaises(InvalidRequestError):
            self.service.recommend(True, 2, "fixed")
        with self.assertRaises(InvalidRequestError):
            self.service.recommend(1, True, "fixed")

    def test_model_registry_is_validated_and_copied(self) -> None:
        registry = {"fixed": self.model}
        service = RecommendationService(registry)
        registry.clear()
        self.model.fit(tiny_dataset())
        self.assertEqual(service.recommend(1, 1, "fixed")[0].movie.item_id, 2)
        with self.assertRaises(InvalidRequestError):
            RecommendationService({1: self.model})  # type: ignore[dict-item]

