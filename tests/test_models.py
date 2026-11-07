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


# tao du lieu mau de test model
def make_data():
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


class BaseTests(unittest.TestCase):
    # ham ten cu van hoc va cham diem duoc
    def test_old_names(self):
        class OldModel(BaseRecommender):
            # luu du lieu khi hoc
            def _fit_impl(self, train_data):
                self.data = train_data

            # tra diem co dinh de test
            def _score_impl(self, user_id, item_id):
                return 2.0

        model = OldModel()
        data = tiny_dataset()
        with self.assertRaises(ModelNotFittedError):
            model.score(1, 2)
        model.fit(data)
        self.assertTrue(model.is_fitted)
        self.assertIs(model.data, data)
        self.assertIs(model.training_data, data)
        self.assertEqual(model.score(1, 2), 2.0)
        with self.assertRaises(UnknownUserError):
            model.score(99, 2)
        with self.assertRaises(UnknownItemError):
            model.score(1, 99)

    # kiem tra truoc va sau khi hoc
    def test_fit(self):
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

    # bao loi khi id user hoac phim sai
    def test_bad_id(self):
        for model in (PopularityRecommender(), ItemKNNRecommender()):
            model.fit(make_data())
            for user_id in (99, True, 1.0, "1", None, 0, -1):
                with self.subTest(model=type(model).__name__, user_id=user_id):
                    with self.assertRaises(UnknownUserError):
                        model.score(user_id, 10)
            for item_id in (99, True, 10.0, "10", None, 0, -1):
                with self.subTest(model=type(model).__name__, item_id=item_id):
                    with self.assertRaises(UnknownItemError):
                        model.score(1, item_id)

    # model chua hoc thi bao loi
    def test_before_fit(self):
        for model in (PopularityRecommender(), ItemKNNRecommender()):
            with self.assertRaises(ModelNotFittedError):
                model.score(1, 10)

    # du lieu sai thi huy trang thai da hoc
    def test_bad_train(self):
        empty = tiny_dataset().with_interactions(())
        for bad_data in (None, [], empty):
            model = PopularityRecommender()
            model.fit(tiny_dataset())
            with self.assertRaises(InvalidDataError):
                model.fit(bad_data)
            self.assertFalse(model.is_fitted)
            with self.assertRaises(ModelNotFittedError):
                model.score(1, 1)
            with self.assertRaises(ModelNotFittedError):
                _ = model.training_data

    # thu hoc lai sau khi gap loi
    def test_refit_error(self):
        class FailModel(PopularityRecommender):
            # gia lap loi khi hoc du lieu
            def _train(self, train_data):
                if self.fail:
                    raise RuntimeError("Loi hoc du lieu")
                super()._train(train_data)

        model = FailModel()
        model.fail = False
        model.fit(tiny_dataset())
        model.fail = True
        with self.assertRaises(RuntimeError):
            model.fit(tiny_dataset())
        self.assertFalse(model.is_fitted)
        with self.assertRaises(ModelNotFittedError):
            model.score(1, 1)

        model.fail = False
        model.fit(tiny_dataset())
        self.assertEqual(model.score(1, 1), 1.0)

    # tu choi diem sai va cho phep -inf
    def test_bad_score(self):
        class ScoreModel(FixedRecommender):
            # tra gia tri dang duoc test
            def _get_score(self, user_id, item_id):
                return self.value

        model = ScoreModel()
        model.fit(tiny_dataset())
        for value in (float("nan"), float("inf"), "1", None, True):
            model.value = value
            with self.assertRaises(InvalidDataError):
                model.score(1, 1)
        model.value = float("-inf")
        self.assertEqual(model.score(1, 1), float("-inf"))
        model.value = 2
        self.assertEqual(model.score(1, 1), 2.0)

    # model chua viet du ham thi bao loi
    def test_missing_methods(self):
        model = BaseRecommender()
        with self.assertRaises(NotImplementedError):
            model.fit(tiny_dataset())
        self.assertFalse(model.is_fitted)

        class NoScoreModel(BaseRecommender):
            # bo qua hoc de test ham cham diem
            def _train(self, train_data):
                pass

        model = NoScoreModel()
        model.fit(tiny_dataset())
        with self.assertRaises(NotImplementedError):
            model.score(1, 1)

    # hoc lai thi thay danh sach id
    def test_new_catalog(self):
        data = InteractionDataset(
            users=(User(100),),
            movies=(Movie(200, "Phim moi"),),
            interactions=(Interaction(100, 200, 4.0),),
        )
        for model in (PopularityRecommender(), ItemKNNRecommender()):
            model.fit(make_data())
            model.fit(data)
            with self.assertRaises(UnknownUserError):
                model.score(1, 200)
            with self.assertRaises(UnknownItemError):
                model.score(100, 10)


class PopularityTests(unittest.TestCase):
    # dem rating tu 4 sao tro len
    def test_count(self):
        model = PopularityRecommender()
        model.fit(make_data())
        self.assertEqual(model.score(1, 10), 2.0)
        self.assertEqual(model.score(1, 20), 0.0)
        self.assertEqual(model.score(4, 10), 2.0)
        self.assertEqual(model.score(1, 50), float("-inf"))

    # rating 4 duoc tinh con duoi 4 thi khong
    def test_threshold(self):
        data = make_data().with_interactions((
            Interaction(1, 10, 3.5),
            Interaction(2, 10, 4.0),
            Interaction(3, 10, 4.5),
            Interaction(1, 20, 0.5),
        ))
        model = PopularityRecommender()
        model.fit(data)
        self.assertEqual(model.score(1, 10), 2.0)
        self.assertEqual(model.score(1, 20), 0.0)

    # hoc lai khong giu so dem cu
    def test_refit(self):
        data = make_data()
        model = PopularityRecommender()
        model.fit(data)
        self.assertEqual(model.score(1, 10), 2.0)
        new_data = data.with_interactions((Interaction(1, 20, 4.5),))
        model.fit(new_data)
        self.assertEqual(model.score(1, 10), float("-inf"))
        self.assertEqual(model.score(1, 20), 1.0)

    # loc phim da xem va xep diem hoa theo id
    def test_recommend(self):
        model = PopularityRecommender()
        model.fit(make_data())
        service = RecommendationService({"popularity": model})
        recs = service.recommend(1, 10, "popularity")
        self.assertEqual([entry.movie.item_id for entry in recs], [30, 40])
        recs = service.recommend(4, 10, "popularity")
        self.assertEqual([entry.movie.item_id for entry in recs], [10, 30, 20, 40])


class ItemKNNTests(unittest.TestCase):
    # doi chieu voi cosine tinh truc tiep
    def test_cosine(self):
        rows = {
            10: [5, 4, 0, 0, 2],
            20: [1, 0, 3, 4, 0],
            30: [0, 4, 4, 1, 0],
            40: [2, 3, 0, 5, 0],
            50: [0, 0, 0, 0, 1],
            60: [0, 0, 0, 0, 0],
        }
        interactions = []
        for item_id, row in rows.items():
            for pos, rating in enumerate(row):
                if rating > 0:
                    interactions.append(Interaction(pos + 1, item_id, rating))

        data = InteractionDataset(
            users=tuple(User(user_id) for user_id in range(1, 7)),
            movies=tuple(Movie(item_id, str(item_id)) for item_id in rows),
            interactions=tuple(reversed(interactions)),
        )

        for cnt in (1, 2, 20):
            model = ItemKNNRecommender(num_neighbors=cnt)
            model.fit(data)

            for item_id, row in rows.items():
                norm = sqrt(sum(rating * rating for rating in row))
                if norm == 0:
                    self.assertEqual(model.score(1, item_id), float("-inf"))
                    continue

                want = []
                for other_id, other_row in rows.items():
                    norm2 = sqrt(sum(rating * rating for rating in other_row))
                    if other_id == item_id or norm2 == 0:
                        continue
                    dot = sum(a * b for a, b in zip(row, other_row))
                    similarity = dot / (norm * norm2)
                    if similarity > 0:
                        want.append((-similarity, other_id))

                want.sort()
                want = want[:cnt]
                got = model._neighbors[item_id]
                self.assertEqual([neighbor[0] for neighbor in got],
                                 [neighbor[1] for neighbor in want])
                for neighbor, ref in zip(got, want):
                    self.assertAlmostEqual(neighbor[1], -ref[0], places=12)

                for user_id in range(1, 7):
                    total = 0.0
                    weight = 0.0
                    for negative_similarity, neighbor_id in want:
                        rating = rows[neighbor_id][user_id - 1] if user_id <= 5 else 0
                        if rating > 0:
                            total += -negative_similarity * rating
                            weight += -negative_similarity
                    want_score = float("-inf")
                    if weight > 0:
                        want_score = total / weight
                    self.assertAlmostEqual(model.score(user_id, item_id), want_score)

    # similarity bang nhau thi lay id nho
    def test_tie_topk(self):
        item_ids = (10, 20, 30, 40, 50, 60)
        data = InteractionDataset(
            users=(User(1),),
            movies=tuple(Movie(item_id, str(item_id)) for item_id in item_ids),
            interactions=tuple(Interaction(1, item_id, 4.0) for item_id in item_ids),
        )
        model = ItemKNNRecommender(num_neighbors=2)
        model.fit(data)
        for item_id in item_ids:
            want = []
            for other_id in item_ids:
                if other_id != item_id:
                    want.append((other_id, 1.0))
            self.assertEqual(model._neighbors[item_id], want[:2])

    # so diem voi vi du tinh tay
    def test_score(self):
        model = ItemKNNRecommender(num_neighbors=2)
        model.fit(make_data())
        similarity10 = 16 / sqrt(32 * 41)
        similarity20 = 12 / sqrt(32 * 10)
        want = (similarity10 * 5 + similarity20 * 1)
        want /= similarity10 + similarity20
        self.assertAlmostEqual(model.score(1, 30), want)
        self.assertGreater(model.score(1, 30), 1.0)
        self.assertLess(model.score(1, 30), 5.0)

    # doi neighbor thi diem thay doi
    def test_neighbors(self):
        model = ItemKNNRecommender(num_neighbors=1)
        model.fit(make_data())
        self.assertAlmostEqual(model.score(1, 30), 1.0)
        model = ItemKNNRecommender(num_neighbors=100)
        model.fit(make_data())
        self.assertGreater(model.score(1, 30), 1.0)
        for neighbors in model._neighbors.values():
            self.assertLessEqual(len(neighbors), model.num_neighbors)

    # neighbor phai la so nguyen duong
    def test_bad_neighbors(self):
        for cnt in (0, -1, True, 1.5, "2", None, float("inf")):
            with self.assertRaises(InvalidRequestError):
                ItemKNNRecommender(num_neighbors=cnt)
        model = ItemKNNRecommender()
        model.fit(make_data())
        model.num_neighbors = 0
        with self.assertRaises(InvalidRequestError):
            model.fit(make_data())
        self.assertFalse(model.is_fitted)

    # khong du lich su thi tra -inf
    def test_cold_start(self):
        model = ItemKNNRecommender()
        model.fit(make_data())
        self.assertEqual(model.score(4, 30), float("-inf"))
        self.assertEqual(model.score(1, 50), float("-inf"))
        self.assertEqual(model.score(1, 40), float("-inf"))
        self.assertEqual(model.score(5, 30), float("-inf"))

    # giu id nho khi lay mot lang gieng
    def test_tie_id(self):
        data = make_data().with_interactions((
            Interaction(1, 10, 5.0),
            Interaction(1, 20, 1.0),
            Interaction(2, 10, 5.0),
            Interaction(2, 20, 1.0),
            Interaction(2, 30, 4.0),
        ))
        model = ItemKNNRecommender(num_neighbors=1)
        model.fit(data)
        self.assertAlmostEqual(model.score(1, 30), 5.0)

    # dao thu tu rating khong lam doi diem
    def test_order(self):
        data = make_data()
        first = ItemKNNRecommender(num_neighbors=2)
        second = ItemKNNRecommender(num_neighbors=2)
        first.fit(data)
        second.fit(data.with_interactions(tuple(reversed(data.interactions))))
        for user in data.users:
            for movie in data.movies:
                self.assertEqual(
                    first.score(user.user_id, movie.item_id),
                    second.score(user.user_id, movie.item_id),
                )

    # hoc lai khong dung similarity cu
    def test_refit(self):
        data = make_data()
        model = ItemKNNRecommender()
        model.fit(data)
        self.assertGreater(model.score(1, 30), 0)
        model.fit(data.with_interactions((Interaction(1, 20, 4.0),)))
        self.assertEqual(model.score(1, 30), float("-inf"))
        self.assertEqual(model.score(1, 20), float("-inf"))

    # bo phim khong cham diem duoc
    def test_recommend(self):
        model = ItemKNNRecommender()
        model.fit(make_data())
        service = RecommendationService({"itemknn": model})
        recs = service.recommend(1, 5, "itemknn")
        self.assertEqual([entry.movie.item_id for entry in recs], [30])
        self.assertEqual(service.recommend(4, 5, "itemknn"), [])


if __name__ == "__main__":
    unittest.main()
