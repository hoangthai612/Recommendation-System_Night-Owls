import random
import tempfile
import unittest
from dataclasses import FrozenInstanceError
from pathlib import Path

from cinerec.data import DatasetSplits, InteractionDataset
from cinerec.entities import Interaction, Movie, Recommendation, User
from cinerec.exceptions import (
    InvalidDataError,
    InvalidRequestError,
    ModelNotFittedError,
    UnknownModelError,
    UnknownUserError,
)
from cinerec.models import BaseRecommender, ItemKNNRecommender, PopularityRecommender
from cinerec.services import (
    MODEL_ARTIFACT_FORMAT_VERSION,
    ModelArtifact,
    RecommendationService,
    compute_dataset_fingerprint,
    load_model_artifact,
    save_model_artifact,
)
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


class _DictScoreRecommender(BaseRecommender):
    """Test helper returning caller-supplied per-(user, item) scores."""

    def __init__(self, scores: dict[tuple[int, int], float]) -> None:
        super().__init__()
        self._scores = dict(scores)

    def _train(self, train_data: InteractionDataset) -> None:
        pass

    def _get_score(self, user_id: int, item_id: int) -> float:
        return self._scores.get((user_id, item_id), float("-inf"))


class ServiceTopKEquivalenceTests(unittest.TestCase):
    """Verify heapq.nlargest Top-K selection matches full sorting across tie/edge cases."""

    def test_nlargest_matches_reference_sort_across_cutoffs(self) -> None:
        rng = random.Random(42)
        users = (User(1), User(2))
        movies = tuple(Movie(i, f"Movie {i}") for i in range(1, 51))
        interactions = (
            Interaction(1, 1, 5.0),
            Interaction(1, 2, 4.0),
            *(Interaction(2, i, 4.0) for i in range(1, 51)),
        )
        dataset = InteractionDataset(users, movies, interactions)

        score_pool = [float("-inf"), -2.5, 0.0, 1.0, 1.0, 2.5, 2.5, 4.25]
        scores = {(1, m.item_id): rng.choice(score_pool) for m in movies}
        model = _DictScoreRecommender(scores)
        model.fit(dataset)
        service = RecommendationService({"dict": model})

        expected_all = sorted(
            (
                Recommendation(m, scores[(1, m.item_id)])
                for m in movies
                if m.item_id not in {1, 2} and scores[(1, m.item_id)] != float("-inf")
            ),
            key=lambda entry: (-entry.ranking_score, entry.movie.item_id),
        )

        for top_k in (1, 2, 5, 10, 1000):
            with self.subTest(top_k=top_k):
                self.assertEqual(service.recommend(1, top_k, "dict"), expected_all[:top_k])


class ServiceFallbackAndHybridTests(unittest.TestCase):
    """Extension 3: cold-start fallback, list_models, and hybrid blending."""

    def setUp(self) -> None:
        self.users = (User(1), User(2), User(3))
        self.movies = (
            Movie(10, "Ten"),
            Movie(20, "Twenty"),
            Movie(30, "Thirty"),
            Movie(40, "Forty"),
        )
        # User 3 is a registered cold user; user 1 saw 10 & 20; 30 and 40 are unseen.
        self.dataset = InteractionDataset(
            self.users,
            self.movies,
            (
                Interaction(1, 10, 5.0),
                Interaction(1, 20, 1.0),
                Interaction(2, 10, 4.0),
                Interaction(2, 30, 4.0),
                Interaction(2, 40, 5.0),
            ),
        )

    def test_default_fallback_validation_and_list_models(self) -> None:
        pop = PopularityRecommender()
        knn = ItemKNNRecommender(num_neighbors=2)
        service = RecommendationService({"knn": knn, "pop": pop}, default_fallback="pop")
        self.assertEqual(service.list_models(), ("knn", "pop"))

        with self.assertRaises(InvalidRequestError):
            RecommendationService({"pop": pop}, default_fallback="")
        with self.assertRaises(UnknownModelError):
            RecommendationService({"pop": pop}, default_fallback="missing")

    def test_cold_user_fallback_fills_top_k_with_popularity(self) -> None:
        knn = ItemKNNRecommender(num_neighbors=2)
        pop = PopularityRecommender()
        knn.fit(self.dataset)
        pop.fit(self.dataset)

        service = RecommendationService({"knn": knn, "pop": pop})
        # Pure ItemKNN returns [] for cold user 3.
        self.assertEqual(service.recommend(3, 3, "knn"), [])

        # With fallback_model="pop", user 3 gets Top-3 popularity movies (10 has 2 hits >=4.0; 30 and 40 tie at 1).
        recs = service.recommend(3, 3, "knn", fallback_model="pop")
        self.assertEqual([r.movie.item_id for r in recs], [10, 30, 40])

    def test_partial_primary_keeps_primary_first_and_no_duplicates(self) -> None:
        primary = _DictScoreRecommender({(1, 30): 0.9})
        fallback = _DictScoreRecommender({(1, 30): 100.0, (1, 40): 10.0})
        primary.fit(self.dataset)
        fallback.fit(self.dataset)

        service = RecommendationService({"primary": primary, "fallback": fallback})
        recs = service.recommend(1, 2, "primary", fallback_model="fallback")
        # Primary item 30 must stay rank 1 even though fallback gave 30 a huge score; 40 fills slot 2.
        self.assertEqual([(r.movie.item_id, r.ranking_score) for r in recs], [(30, 0.9), (40, 10.0)])

    def test_fallback_error_cases_and_same_model_noop(self) -> None:
        pop = PopularityRecommender()
        unfitted = PopularityRecommender()
        pop.fit(self.dataset)
        service = RecommendationService({"pop": pop, "unfitted": unfitted})

        # Same model as fallback is a no-op.
        self.assertEqual(
            [r.movie.item_id for r in service.recommend(1, 2, "pop", fallback_model="pop")],
            [30, 40],
        )
        with self.assertRaises(UnknownModelError):
            service.recommend(1, 2, "pop", fallback_model="missing")
        with self.assertRaises(ModelNotFittedError):
            service.recommend(1, 2, "pop", fallback_model="unfitted")

        other_catalog = InteractionDataset(
            (User(1), User(2), User(3)),
            (Movie(10, "Ten"), Movie(20, "Twenty"), Movie(30, "Thirty"), Movie(99, "Other")),
            (Interaction(1, 10, 5.0),),
        )
        unfitted.fit(other_catalog)
        with self.assertRaises(InvalidDataError):
            service.recommend(1, 2, "pop", fallback_model="unfitted")

    def test_recommend_hybrid_minmax_and_rank_handle_scale_differences(self) -> None:
        # Model A spans [1, 3]; Model B spans [1000, 3000] (1000x larger scale).
        # For user 1, unseen train-supported items are 30 and 40.
        model_a = _DictScoreRecommender({(1, 30): 3.0, (1, 40): 1.0})
        model_b = _DictScoreRecommender({(1, 30): 1000.0, (1, 40): 3000.0})
        model_a.fit(self.dataset)
        model_b.fit(self.dataset)

        service = RecommendationService({"a": model_a, "b": model_b})
        # Equal weights: item 30 has minmax (1.0 + 0.0)/2 = 0.5, item 40 has (0.0 + 1.0)/2 = 0.5 -> tie-break item_id asc (30, 40).
        recs_eq = service.recommend_hybrid(1, 2, {"a": 0.5, "b": 0.5}, normalization="minmax")
        self.assertEqual([r.movie.item_id for r in recs_eq], [30, 40])
        self.assertAlmostEqual(recs_eq[0].ranking_score, 0.5)

        # Higher weight on b puts item 40 first under both minmax and rank normalization.
        recs_b_minmax = service.recommend_hybrid(1, 2, {"a": 0.2, "b": 0.8}, normalization="minmax")
        self.assertEqual([r.movie.item_id for r in recs_b_minmax], [40, 30])

        recs_b_rank = service.recommend_hybrid(1, 2, {"a": 0.2, "b": 0.8}, normalization="rank")
        self.assertEqual([r.movie.item_id for r in recs_b_rank], [40, 30])

    def test_recommend_hybrid_equal_scores_and_validation(self) -> None:
        model_a = _DictScoreRecommender({(1, 30): 5.0, (1, 40): 5.0})
        model_a.fit(self.dataset)
        empty_model = _DictScoreRecommender({})
        empty_model.fit(self.dataset)
        service = RecommendationService({"a": model_a, "empty": empty_model})

        recs = service.recommend_hybrid(1, 2, {"a": 1.0, "empty": 1.0}, normalization="minmax")
        self.assertEqual([r.movie.item_id for r in recs], [30, 40])
        self.assertAlmostEqual(recs[0].ranking_score, 0.5)

        self.assertEqual(service.recommend_hybrid(1, 2, {"empty": 1.0}), [])

        with self.assertRaises(InvalidRequestError):
            service.recommend_hybrid(1, 2, {}, normalization="minmax")
        with self.assertRaises(InvalidRequestError):
            service.recommend_hybrid(1, 2, {"a": 0.0})
        with self.assertRaises(InvalidRequestError):
            service.recommend_hybrid(1, 2, {"a": True})  # type: ignore[dict-item]
        with self.assertRaises(InvalidRequestError):
            service.recommend_hybrid(1, 2, {"a": 1.0}, normalization="zscore")
        with self.assertRaises(UnknownModelError):
            service.recommend_hybrid(1, 2, {"missing": 1.0})


class ModelStoreTests(unittest.TestCase):
    """Extension 1: saving and loading fitted ModelArtifacts."""

    def test_save_and_load_round_trip_preserves_recommendations_and_metadata(self) -> None:
        data = tiny_dataset()
        pop = PopularityRecommender()
        knn = ItemKNNRecommender(num_neighbors=2)
        pop.fit(data)
        knn.fit(data)

        with tempfile.TemporaryDirectory() as folder:
            for name, model, params in (
                ("popularity", pop, {}),
                ("item_knn", knn, {"num_neighbors": 2}),
            ):
                with self.subTest(model=name):
                    before = RecommendationService({name: model}).recommend(1, 5, name)
                    artifact = ModelArtifact.from_fitted_model(
                        model=model,
                        model_name=name,
                        model_params=params,
                        random_seed=42,
                    )
                    target = Path(folder) / "nested" / f"{name}.pkl"
                    save_model_artifact(artifact, target)
                    loaded = load_model_artifact(target)

                    self.assertEqual(loaded.format_version, MODEL_ARTIFACT_FORMAT_VERSION)
                    self.assertEqual(loaded.model_name, name)
                    self.assertEqual(loaded.model_params, params)
                    self.assertEqual(loaded.random_seed, 42)
                    self.assertEqual(loaded.train_interaction_count, len(data.interactions))
                    self.assertEqual(loaded.dataset_fingerprint, compute_dataset_fingerprint(data))

                    after = RecommendationService({loaded.model_name: loaded.model}).recommend(1, 5, name)
                    self.assertEqual(after, before)

    def test_save_and_load_error_cases(self) -> None:
        unfitted = PopularityRecommender()
        with self.assertRaises(ModelNotFittedError):
            ModelArtifact.from_fitted_model(model=unfitted, model_name="popularity")

        with tempfile.TemporaryDirectory() as folder:
            missing_path = Path(folder) / "does_not_exist.pkl"
            with self.assertRaises(FileNotFoundError):
                load_model_artifact(missing_path)

            corrupt_path = Path(folder) / "corrupt.pkl"
            corrupt_path.write_bytes(b"not a valid pickle")
            with self.assertRaises(InvalidDataError):
                load_model_artifact(corrupt_path)

            wrong_type_path = Path(folder) / "wrong_type.pkl"
            import pickle

            wrong_type_path.write_bytes(pickle.dumps({"not": "an artifact"}))
            with self.assertRaises(InvalidDataError):
                load_model_artifact(wrong_type_path)


if __name__ == "__main__":
    unittest.main()
