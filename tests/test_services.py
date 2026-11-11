import unittest
from dataclasses import FrozenInstanceError

from cinerec.data import DatasetSplits, InteractionDataset
from cinerec.entities import Interaction, Movie, Recommendation, User
from cinerec.exceptions import (
    InvalidDataError,
    InvalidRequestError,
    ModelNotFittedError,
    UnknownModelError,
    UnknownUserError,
)
from cinerec.services import RecommendationService
from tests.sample_data import FixedRecommender, tiny_dataset


class SpyRecommender(FixedRecommender):
    """Test double that records which item_ids the service asked it to score."""

    def __init__(self) -> None:
        super().__init__()
        self.scored_item_ids: list[int] = []

    def _score_impl(self, user_id: int, item_id: int) -> float:
        self.scored_item_ids.append(item_id)
        return super()._score_impl(user_id, item_id)


def user_saw_everything_dataset() -> InteractionDataset:
    """User 1 has rated every movie that has train interactions."""
    return InteractionDataset(
        users=(User(1), User(2)),
        movies=(Movie(1, "One"), Movie(2, "Two")),
        interactions=(Interaction(1, 1, 4.0), Interaction(1, 2, 3.0), Interaction(2, 1, 5.0)),
    )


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


class RecommendationEntityTests(unittest.TestCase):
    
    """Recommendation is an immutable, validated value object."""

    def test_recommendation_valid_values_are_stored(self) -> None:
        
        movie = Movie(7, "Seven")
        entry = Recommendation(movie, 0.5)
        
        self.assertIs(entry.movie, movie)
        self.assertEqual(entry.ranking_score, 0.5)
        self.assertEqual(Recommendation(movie, -3).ranking_score, -3)  # finite negative is fine


    def test_recommendation_invalid_score_raises_invalid_data(self) -> None:
        
        for bad_score in (float("nan"), float("inf"), float("-inf"), True, "1.0", None):
            
            with self.subTest(ranking_score = bad_score):
                with self.assertRaises(InvalidDataError):
                    Recommendation(Movie(1, "One"), bad_score)  # type: ignore[arg-type]


    def test_recommendation_non_movie_raises_invalid_data(self) -> None:
        
        for bad_movie in (1, "One", None):
            
            with self.subTest(movie = bad_movie):
                with self.assertRaises(InvalidDataError):
                    Recommendation(bad_movie, 1.0)  # type: ignore[arg-type]


    def test_recommendation_attributes_cannot_be_reassigned(self) -> None:
        
        entry = Recommendation(Movie(1, "One"), 1.0)
        
        with self.assertRaises(FrozenInstanceError):
            entry.ranking_score = 2.0  # type: ignore[misc]
        
        with self.assertRaises(FrozenInstanceError):
            entry.movie = Movie(2, "Two")  # type: ignore[misc]


class ServiceRobustnessTests(unittest.TestCase):
    """Step 5: normal, boundary and invalid cases for RecommendationService."""

    def setUp(self) -> None:
        self.model = FixedRecommender()
        self.service = RecommendationService({"fixed": self.model})

    # --- normal and boundary behaviour -------------------------------------------------

    def test_recommend_negative_infinity_item_is_skipped(self) -> None:
        self.model.fit(tiny_dataset())
        # Item 4 is a train-supported candidate for cold user 3, but FixedRecommender scores it -inf.
        item_ids = [entry.movie.item_id for entry in self.service.recommend(3, 10, "fixed")]
        self.assertNotIn(4, item_ids)

    def test_recommend_top_k_larger_than_candidates_returns_all(self) -> None:
        self.model.fit(tiny_dataset())
        self.assertEqual(len(self.service.recommend(3, 1000, "fixed")), 3)

    def test_recommend_user_who_saw_everything_returns_empty_list(self) -> None:
        self.model.fit(user_saw_everything_dataset())
        self.assertEqual(self.service.recommend(1, 5, "fixed"), [])

    def test_recommend_seen_items_are_never_scored(self) -> None:
        spy = SpyRecommender()
        spy.fit(tiny_dataset())
        RecommendationService({"spy": spy}).recommend(2, 5, "spy")
        # User 2 saw items 2, 3, 4 in train; only item 1 may be scored.
        self.assertEqual(spy.scored_item_ids, [1])

    def test_recommend_tie_break_is_item_id_ascending(self) -> None:
        self.model.fit(tiny_dataset())
        results = self.service.recommend(3, 2, "fixed")
        self.assertEqual([(entry.movie.item_id, entry.ranking_score) for entry in results], [(2, 0.9), (3, 0.9)])

    def test_recommend_result_titles_joined_from_catalog(self) -> None:
        data = tiny_dataset()
        self.model.fit(data)
        titles = {movie.item_id: movie.title for movie in data.movies}
        for entry in self.service.recommend(3, 5, "fixed"):
            self.assertEqual(entry.movie.title, titles[entry.movie.item_id])

    def test_recommend_repeated_calls_are_deterministic(self) -> None:
        self.model.fit(tiny_dataset())
        self.assertEqual(self.service.recommend(3, 5, "fixed"), self.service.recommend(3, 5, "fixed"))

    def test_recommend_mutating_result_does_not_affect_later_calls(self) -> None:
        self.model.fit(tiny_dataset())
        first = self.service.recommend(3, 5, "fixed")
        first.clear()
        self.assertEqual(len(self.service.recommend(3, 5, "fixed")), 3)

    def test_recommend_cache_invalidated_after_refit(self) -> None:
        data = tiny_dataset()
        self.model.fit(data)
        self.assertEqual([entry.movie.item_id for entry in self.service.recommend(1, 5, "fixed")], [2, 3])
        # Refit on data where item 3 has no train interaction -> it must stop being a candidate.
        self.model.fit(data.with_interactions(tuple(event for event in data.interactions if event.item_id != 3)))
        self.assertEqual([entry.movie.item_id for entry in self.service.recommend(1, 5, "fixed")], [2])

    def test_recommend_multiple_models_are_independent(self) -> None:
        fitted, unfitted = FixedRecommender(), SpyRecommender()
        service = RecommendationService({"fitted": fitted, "unfitted": unfitted})
        fitted.fit(tiny_dataset())
        self.assertEqual([entry.movie.item_id for entry in service.recommend(1, 5, "fitted")], [2, 3])
        with self.assertRaises(ModelNotFittedError):
            service.recommend(1, 5, "unfitted")

    # --- invalid requests ----------------------------------------------------------------

    def test_recommend_invalid_user_id_raises_invalid_request(self) -> None:
        self.model.fit(tiny_dataset())
        for bad_user_id in (0, -1, 1.5, "1", True, None):
            with self.subTest(user_id=bad_user_id):
                with self.assertRaises(InvalidRequestError):
                    self.service.recommend(bad_user_id, 2, "fixed")  # type: ignore[arg-type]

    def test_recommend_invalid_top_k_raises_invalid_request(self) -> None:
        self.model.fit(tiny_dataset())
        for bad_top_k in (0, -3, 2.0, "5", True, None):
            with self.subTest(top_k=bad_top_k):
                with self.assertRaises(InvalidRequestError):
                    self.service.recommend(1, bad_top_k, "fixed")  # type: ignore[arg-type]

    def test_recommend_non_string_or_unknown_model_name_raises_unknown_model(self) -> None:
        self.model.fit(tiny_dataset())
        for bad_name in (None, 5, "", "missing", "FIXED", ["fixed"]):
            with self.subTest(model_name=bad_name):
                with self.assertRaises(UnknownModelError):
                    self.service.recommend(1, 2, bad_name)  # type: ignore[arg-type]

    def test_recommend_validation_order_checks_request_before_model(self) -> None:
        # Model is unfitted AND the name is unknown, but bad top_k/user_id are reported first.
        with self.assertRaises(InvalidRequestError):
            self.service.recommend(1, 0, "missing")
        with self.assertRaises(InvalidRequestError):
            self.service.recommend(0, 2, "fixed")
        # Unknown model is reported before the fitted-state check.
        with self.assertRaises(UnknownModelError):
            self.service.recommend(1, 2, "missing")
        # Fitted-state is checked before user lookup.
        with self.assertRaises(ModelNotFittedError):
            self.service.recommend(99, 2, "fixed")

    def test_service_empty_or_bad_registry_raises_invalid_request(self) -> None:
        bad_registries = ({}, {"": self.model}, {"   ": self.model}, {"x": object()}, [("x", self.model)], None)
        for registry in bad_registries:
            with self.subTest(registry=registry):
                with self.assertRaises(InvalidRequestError):
                    RecommendationService(registry)  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
