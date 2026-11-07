import unittest
from math import sqrt

from cinerec.data.dataset import InteractionDataset
from cinerec.entities import User, Movie, Interaction
from cinerec.exceptions import (
    InvalidDataError,
    InvalidRequestError,
    ModelNotFittedError,
    UnknownItemError,
    UnknownUserError,
)
from cinerec.models import BaseRecommender, PopularityRecommender, ItemKNNRecommender
from cinerec.services import RecommendationService
from tests.sample_data import FixedRecommender, tiny_dataset


def make_model_data():
    return InteractionDataset(
        users=(User(1), User(2), User(3), User(4), User(5)),
        movies=(
            Movie(10, "Phim A"),
            Movie(20, "Phim B"),
            Movie(30, "Phim C"),
            Movie(40, "Phim D"),
            Movie(50, "Phim E"),
        ),
        interactions=(
            Interaction(1, 10, 5.0),
            Interaction(1, 20, 1.0),
            Interaction(2, 10, 4.0),
            Interaction(2, 30, 4.0),
            Interaction(3, 20, 3.0),
            Interaction(3, 30, 4.0),
            Interaction(5, 40, 2.0),
        ),
    )


class ModelContractTests(unittest.TestCase):
    def test_legacy_hooks_can_fit_and_score(self):
        class LegacyRecommender(BaseRecommender):
            def _fit_impl(self, train_data):
                self.learned_data = train_data

            def _score_impl(self, user_id, item_id):
                return 2.0

        model = LegacyRecommender()
        data = tiny_dataset()
        with self.assertRaises(ModelNotFittedError):
            model.score(1, 2)
        model.fit(data)
        self.assertTrue(model.is_fitted)
        self.assertIs(model.learned_data, data)
        self.assertIs(model.training_data, data)
        self.assertEqual(model.score(1, 2), 2.0)
        with self.assertRaises(UnknownUserError):
            model.score(99, 2)
        with self.assertRaises(UnknownItemError):
            model.score(1, 99)

    def test_lifecycle_and_training_data(self):
        model = FixedRecommender()
        self.assertFalse(model.is_fitted)
        with self.assertRaises(ModelNotFittedError):
            model.score(1, 2)
        with self.assertRaises(ModelNotFittedError):
            _ = model.training_data

        train_data = tiny_dataset()
        self.assertIsNone(model.fit(train_data))
        self.assertTrue(model.is_fitted)
        self.assertIs(model.training_data, train_data)
        self.assertEqual(model.score(1, 2), 0.9)
        self.assertIsInstance(model.score(1, 2), float)

    def test_unknown_ids_for_both_models(self):
        for model in (PopularityRecommender(), ItemKNNRecommender()):
            model.fit(make_model_data())
            for user_id in (99, True, 1.0, "1", None, 0, -1):
                with self.subTest(model=type(model).__name__, user_id=user_id):
                    with self.assertRaises(UnknownUserError):
                        model.score(user_id, 10)
            for item_id in (99, True, 10.0, "10", None, 0, -1):
                with self.subTest(model=type(model).__name__, item_id=item_id):
                    with self.assertRaises(UnknownItemError):
                        model.score(1, item_id)

    def test_unfitted_real_models(self):
        for model in (PopularityRecommender(), ItemKNNRecommender()):
            with self.assertRaises(ModelNotFittedError):
                model.score(1, 10)

    def test_bad_training_data_invalidates_previous_fit(self):
        empty = tiny_dataset().with_interactions(())
        for invalid_data in (None, [], empty):
            model = PopularityRecommender()
            model.fit(tiny_dataset())
            with self.assertRaises(InvalidDataError):
                model.fit(invalid_data)
            self.assertFalse(model.is_fitted)
            with self.assertRaises(ModelNotFittedError):
                model.score(1, 1)
            with self.assertRaises(ModelNotFittedError):
                _ = model.training_data

    def test_failed_refit_and_recovery(self):
        class FailingRecommender(PopularityRecommender):
            def _train(self, train_data):
                if self.should_fail:
                    raise RuntimeError("Loi hoc du lieu")
                super()._train(train_data)

        model = FailingRecommender()
        model.should_fail = False
        model.fit(tiny_dataset())
        model.should_fail = True
        with self.assertRaises(RuntimeError):
            model.fit(tiny_dataset())
        self.assertFalse(model.is_fitted)
        with self.assertRaises(ModelNotFittedError):
            model.score(1, 1)

        model.should_fail = False
        model.fit(tiny_dataset())
        self.assertEqual(model.score(1, 1), 1.0)

    def test_score_rejects_invalid_values_and_allows_negative_infinity(self):
        class BadScoreRecommender(FixedRecommender):
            def _get_score(self, user_id, item_id):
                return self.result

        model = BadScoreRecommender()
        model.fit(tiny_dataset())
        for result in (float("nan"), float("inf"), "1", None, True):
            model.result = result
            with self.assertRaises(InvalidDataError):
                model.score(1, 1)
        model.result = float("-inf")
        self.assertEqual(model.score(1, 1), float("-inf"))
        model.result = 2
        self.assertEqual(model.score(1, 1), 2.0)

    def test_missing_algorithm_hooks_raise(self):
        model = BaseRecommender()
        with self.assertRaises(NotImplementedError):
            model.fit(tiny_dataset())
        self.assertFalse(model.is_fitted)

        class MissingScoreRecommender(BaseRecommender):
            def _train(self, train_data):
                pass

        model = MissingScoreRecommender()
        model.fit(tiny_dataset())
        with self.assertRaises(NotImplementedError):
            model.score(1, 1)

    def test_successful_refit_replaces_catalog_ids(self):
        data = InteractionDataset(
            users=(User(100),),
            movies=(Movie(200, "Phim moi"),),
            interactions=(Interaction(100, 200, 4.0),),
        )
        for model in (PopularityRecommender(), ItemKNNRecommender()):
            model.fit(make_model_data())
            model.fit(data)
            with self.assertRaises(UnknownUserError):
                model.score(1, 200)
            with self.assertRaises(UnknownItemError):
                model.score(100, 10)


class PopularityTests(unittest.TestCase):
    def test_count_positive_ratings(self):
        model = PopularityRecommender()
        model.fit(make_model_data())
        self.assertEqual(model.score(1, 10), 2.0)
        self.assertEqual(model.score(1, 20), 0.0)
        self.assertEqual(model.score(4, 10), 2.0)
        self.assertEqual(model.score(1, 50), float("-inf"))

    def test_rating_threshold_includes_four(self):
        data = make_model_data().with_interactions((
            Interaction(1, 10, 3.5),
            Interaction(2, 10, 4.0),
            Interaction(3, 10, 4.5),
            Interaction(1, 20, 0.5),
        ))
        model = PopularityRecommender()
        model.fit(data)
        self.assertEqual(model.score(1, 10), 2.0)
        self.assertEqual(model.score(1, 20), 0.0)

    def test_training_again_replaces_old_counts(self):
        data = make_model_data()
        model = PopularityRecommender()
        model.fit(data)
        self.assertEqual(model.score(1, 10), 2.0)
        new_train = data.with_interactions((Interaction(1, 20, 4.5),))
        model.fit(new_train)
        self.assertEqual(model.score(1, 10), float("-inf"))
        self.assertEqual(model.score(1, 20), 1.0)

    def test_service_ranks_unseen_movies_and_breaks_ties(self):
        model = PopularityRecommender()
        model.fit(make_model_data())
        service = RecommendationService({"popularity": model})
        results = service.recommend(1, 10, "popularity")
        self.assertEqual([entry.movie.item_id for entry in results], [30, 40])
        results = service.recommend(4, 10, "popularity")
        self.assertEqual([entry.movie.item_id for entry in results], [10, 30, 20, 40])


class ItemKNNTests(unittest.TestCase):
    def test_neighbors_match_dense_cosine_reference(self):
        vectors = {
            10: [5, 4, 0, 0, 2],
            20: [1, 0, 3, 4, 0],
            30: [0, 4, 4, 1, 0],
            40: [2, 3, 0, 5, 0],
            50: [0, 0, 0, 0, 1],
            60: [0, 0, 0, 0, 0],
        }
        interactions = []
        for item_id, ratings in vectors.items():
            for position, rating in enumerate(ratings):
                if rating > 0:
                    interactions.append(Interaction(position + 1, item_id, rating))

        data = InteractionDataset(
            users=tuple(User(user_id) for user_id in range(1, 7)),
            movies=tuple(Movie(item_id, str(item_id)) for item_id in vectors),
            interactions=tuple(reversed(interactions)),
        )

        for count in (1, 2, 20):
            model = ItemKNNRecommender(num_neighbors=count)
            model.fit(data)

            for item_id, ratings in vectors.items():
                norm = sqrt(sum(rating * rating for rating in ratings))
                if norm == 0:
                    self.assertEqual(model.score(1, item_id), float("-inf"))
                    continue

                expected = []
                for other_id, other_ratings in vectors.items():
                    other_norm = sqrt(sum(rating * rating for rating in other_ratings))
                    if other_id == item_id or other_norm == 0:
                        continue
                    dot = sum(a * b for a, b in zip(ratings, other_ratings))
                    similarity = dot / (norm * other_norm)
                    if similarity > 0:
                        expected.append((-similarity, other_id))

                expected.sort()
                expected = expected[:count]
                actual = model._neighbors[item_id]
                self.assertEqual([neighbor[0] for neighbor in actual],
                                 [neighbor[1] for neighbor in expected])
                for neighbor, reference in zip(actual, expected):
                    self.assertAlmostEqual(neighbor[1], -reference[0], places=12)

                for user_id in range(1, 7):
                    weighted_sum = 0.0
                    similarity_sum = 0.0
                    for negative_similarity, neighbor_id in expected:
                        rating = vectors[neighbor_id][user_id - 1] if user_id <= 5 else 0
                        if rating > 0:
                            weighted_sum += -negative_similarity * rating
                            similarity_sum += -negative_similarity
                    expected_score = float("-inf")
                    if similarity_sum > 0:
                        expected_score = weighted_sum / similarity_sum
                    self.assertAlmostEqual(model.score(user_id, item_id), expected_score)

    def test_top_k_ties_in_both_directions(self):
        item_ids = (10, 20, 30, 40, 50, 60)
        data = InteractionDataset(
            users=(User(1),),
            movies=tuple(Movie(item_id, str(item_id)) for item_id in item_ids),
            interactions=tuple(Interaction(1, item_id, 4.0) for item_id in item_ids),
        )
        model = ItemKNNRecommender(num_neighbors=2)
        model.fit(data)
        for item_id in item_ids:
            expected = []
            for other_id in item_ids:
                if other_id != item_id:
                    expected.append((other_id, 1.0))
            self.assertEqual(model._neighbors[item_id], expected[:2])

    def test_cosine_weighted_score_matches_hand_calculation(self):
        model = ItemKNNRecommender(num_neighbors=2)
        model.fit(make_model_data())
        similarity_to_10 = 16 / sqrt(32 * 41)
        similarity_to_20 = 12 / sqrt(32 * 10)
        expected = (similarity_to_10 * 5 + similarity_to_20 * 1)
        expected /= similarity_to_10 + similarity_to_20
        self.assertAlmostEqual(model.score(1, 30), expected)
        self.assertGreater(model.score(1, 30), 1.0)
        self.assertLess(model.score(1, 30), 5.0)

    def test_neighbor_count_changes_prediction(self):
        model = ItemKNNRecommender(num_neighbors=1)
        model.fit(make_model_data())
        self.assertAlmostEqual(model.score(1, 30), 1.0)
        model = ItemKNNRecommender(num_neighbors=100)
        model.fit(make_model_data())
        self.assertGreater(model.score(1, 30), 1.0)
        for neighbors in model._neighbors.values():
            self.assertLessEqual(len(neighbors), model.num_neighbors)

    def test_invalid_neighbor_counts(self):
        for count in (0, -1, True, 1.5, "2", None, float("inf")):
            with self.assertRaises(InvalidRequestError):
                ItemKNNRecommender(num_neighbors=count)
        model = ItemKNNRecommender()
        model.fit(make_model_data())
        model.num_neighbors = 0
        with self.assertRaises(InvalidRequestError):
            model.fit(make_model_data())
        self.assertFalse(model.is_fitted)

    def test_cold_user_cold_item_and_no_shared_history(self):
        model = ItemKNNRecommender()
        model.fit(make_model_data())
        self.assertEqual(model.score(4, 30), float("-inf"))
        self.assertEqual(model.score(1, 50), float("-inf"))
        self.assertEqual(model.score(1, 40), float("-inf"))
        self.assertEqual(model.score(5, 30), float("-inf"))

    def test_equal_similarity_uses_smaller_item_id(self):
        data = make_model_data().with_interactions((
            Interaction(1, 10, 5.0),
            Interaction(1, 20, 1.0),
            Interaction(2, 10, 5.0),
            Interaction(2, 20, 1.0),
            Interaction(2, 30, 4.0),
        ))
        model = ItemKNNRecommender(num_neighbors=1)
        model.fit(data)
        self.assertAlmostEqual(model.score(1, 30), 5.0)

    def test_interaction_order_does_not_change_scores(self):
        data = make_model_data()
        first_model = ItemKNNRecommender(num_neighbors=2)
        second_model = ItemKNNRecommender(num_neighbors=2)
        first_model.fit(data)
        second_model.fit(data.with_interactions(tuple(reversed(data.interactions))))
        for user in data.users:
            for movie in data.movies:
                self.assertEqual(
                    first_model.score(user.user_id, movie.item_id),
                    second_model.score(user.user_id, movie.item_id),
                )

    def test_refit_removes_old_similarities(self):
        data = make_model_data()
        model = ItemKNNRecommender()
        model.fit(data)
        self.assertGreater(model.score(1, 30), 0)
        model.fit(data.with_interactions((Interaction(1, 20, 4.0),)))
        self.assertEqual(model.score(1, 30), float("-inf"))
        self.assertEqual(model.score(1, 20), float("-inf"))

    def test_service_uses_itemknn_and_filters_unrankable_movies(self):
        model = ItemKNNRecommender()
        model.fit(make_model_data())
        service = RecommendationService({"itemknn": model})
        results = service.recommend(1, 5, "itemknn")
        self.assertEqual([entry.movie.item_id for entry in results], [30])
        self.assertEqual(service.recommend(4, 5, "itemknn"), [])


if __name__ == "__main__":
    unittest.main()
