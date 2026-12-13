import math
import pickle
import random
import tempfile
import unittest
from dataclasses import FrozenInstanceError
from inspect import signature
from pathlib import Path

from cinerec.data import (
    BaseMovieLensRepository, DataRepository, DataSplitter, DatasetSplits, GlobalTemporalSplitter,
    InteractionDataset, MovieLens1MRepository, MovieLensRepository, RatioSplitter, SplitterFactory,
    StratifiedSplitter, compute_temporal_cutoffs, create_repository, split_interactions, split_interactions_by_time,
)
from cinerec.entities import Interaction, Movie, MovieMetadata, User
from cinerec.exceptions import InvalidDataError, InvalidRequestError
from tests.sample_data import tiny_dataset

real_small_dir = Path(__file__).resolve().parent.parent / "data" / "ml-latest-small"
real_1m_dir = Path(__file__).resolve().parent.parent / "data" / "ml-1m"
movies_header = "movieId,title,genres\n"
ratings_header = "userId,movieId,rating,timestamp\n"
valid_movies = movies_header + "1,Movie One,Action\n"
valid_ratings = ratings_header + "1,1,4.0,1000\n"

def _pairs(part: InteractionDataset) -> set[tuple[int, int]]:
    return {(e.user_id, e.item_id) for e in part.interactions}

def _make_dataset(num_users: int, num_movies: int) -> InteractionDataset:
    users = tuple(User(uid) for uid in range(1, num_users + 1))
    movies = tuple(Movie(mid, f"Movie {mid}") for mid in range(1, num_movies + 1))
    interactions = tuple(
        Interaction(uid, mid, 4.0)
        for uid in range(1, num_users + 1)
        for mid in range(1, num_movies + 1)
    )
    return InteractionDataset(users=users, movies=movies, interactions=interactions)

class DataContractTests(unittest.TestCase):
    def test_split_defaults_match_agreed_80_10_10_contract(self) -> None:
        params = signature(split_interactions).parameters
        vf = params["validation_fraction"].default
        tf = params["test_fraction"].default
        self.assertEqual((vf, tf, params["random_seed"].default), (0.1, 0.1, 42))
        self.assertAlmostEqual(1.0 - vf - tf, 0.8)

    def test_dataset_rejects_unknown_ids_and_duplicate_pairs(self) -> None:
        base = tiny_dataset()
        bad_inputs = (
            lambda: base.with_interactions((Interaction(99, 1, 5.0),)),
            lambda: base.with_interactions((Interaction(1, 1, 5.0), Interaction(1, 1, 4.0))),
            lambda: InteractionDataset(list(base.users), base.movies, base.interactions),  # type: ignore[arg-type]
        )
        for call in bad_inputs:
            with self.assertRaises(InvalidDataError):
                call()

    def test_entities_reject_invalid_values(self) -> None:
        for constructor in (lambda: User(True), lambda: Movie(1, " "), lambda: Interaction(1, 1, float("nan"))):
            with self.assertRaises(InvalidDataError):
                constructor()

    def test_splits_reject_overlap(self) -> None:
        base = tiny_dataset()
        with self.assertRaises(InvalidDataError):
            DatasetSplits(base, base.with_interactions(()), base)

    def test_splits_reject_different_catalog(self) -> None:
        base = tiny_dataset()
        changed_catalog = InteractionDataset(base.users, base.movies + (Movie(5, "Five"),), ())
        with self.assertRaises(InvalidDataError):
            DatasetSplits(base, base.with_interactions(()), changed_catalog)

    def test_value_objects_and_catalog_are_immutable(self) -> None:
        base = tiny_dataset()
        with self.assertRaises(FrozenInstanceError):
            base.users = ()  
        with self.assertRaises(FrozenInstanceError):
            base.movies[0].title = "Changed"

    def test_split_is_deterministic_and_disjoint(self) -> None:
        data = InteractionDataset(
            users=(User(1), User(2)),
            movies=tuple(Movie(mid, f"Movie {mid}") for mid in range(1, 12)),
            interactions=(
                tuple(Interaction(1, mid, 4.0) for mid in range(1, 12))
                + tuple(Interaction(2, mid, 3.0) for mid in range(1, 10))
            ),
        )
        splits = split_interactions(data)
        self.assertEqual(splits, split_interactions(data))
        self.assertEqual(splits, split_interactions(data.with_interactions(tuple(reversed(data.interactions)))))

        parts = (splits.train, splits.validation, splits.test)
        self.assertEqual([sum(e.user_id == 1 for e in p.interactions) for p in parts], [9, 1, 1])
        self.assertEqual([sum(e.user_id == 2 for e in p.interactions) for p in parts], [9, 0, 0])

        partition_pairs = [_pairs(p) for p in parts]
        original_pairs = _pairs(data)
        self.assertEqual(set.union(*partition_pairs), original_pairs)
        self.assertEqual(sum(map(len, partition_pairs)), len(original_pairs))

    def test_t20_duplicate_catalog_ids_raise_invalid_data(self) -> None:
        with self.assertRaises(InvalidDataError):
            InteractionDataset((User(1), User(1)), (Movie(1, "A"), Movie(2, "B")), ())
        with self.assertRaises(InvalidDataError):
            InteractionDataset((User(1),), (Movie(1, "A"), Movie(1, "B")), ())

    def test_t21_splits_reject_non_dataset_partition(self) -> None:
        base = tiny_dataset()
        with self.assertRaises(InvalidDataError):
            DatasetSplits(base, base.with_interactions(()), " ")  # type: ignore[arg-type]

    def test_t22_entity_boundary_values_raise_invalid_data(self) -> None:
        cases = (
            ("user_zero", lambda: User(0)),
            ("movie_bool", lambda: Movie(True, "Movie2")),
            ("interaction_zero_rating", lambda: Interaction(1, 1, 0.0)),
            ("interaction_negative_timestamp", lambda: Interaction(1, 1, 4.0, -3)),
            ("interaction_bool_rating", lambda: Interaction(1, 1, True)),
        )
        for name, cons in cases:
            with self.subTest(case=name):
                with self.assertRaises(InvalidDataError):
                    cons()

    def test_t23_data_repository_is_abstract(self) -> None:
        with self.assertRaises(TypeError):
            DataRepository()  # type: ignore[abstract]
        self.assertTrue(issubclass(MovieLensRepository, DataRepository))

class MovieLensLoaderTests(unittest.TestCase):
    def _load_csv(self, movies_text: str, ratings_text: str) -> InteractionDataset:
        with tempfile.TemporaryDirectory() as tmp_dir:
            dir_path = Path(tmp_dir)
            (dir_path / "movies.csv").write_text(movies_text, encoding="utf-8", newline="")
            (dir_path / "ratings.csv").write_text(ratings_text, encoding="utf-8", newline="")
            return MovieLensRepository(dir_path).load()

    def test_t1_valid_load_with_comma_title_and_half_rating(self) -> None:
        dataset = self._load_csv(
            movies_header + '1,"Movie, The (2000)",Comedy\n2,Another Movie (2001),Drama\n',
            ratings_header + "10,1,0.5,1234567890\n",
        )
        self.assertEqual(len(dataset.interactions), 1)
        event = dataset.interactions[0]
        self.assertIs(type(event.rating), float)
        self.assertIs(type(event.timestamp), int)
        self.assertEqual((event.user_id, event.item_id, event.rating, event.timestamp), (10, 1, 0.5, 1234567890))
        self.assertEqual([(m.item_id, m.title) for m in dataset.movies], [(1, "Movie, The (2000)"), (2, "Another Movie (2001)")])
        self.assertEqual([u.user_id for u in dataset.users], [10])

    def test_t2_non_ascii_utf8_title(self) -> None:
        dataset = self._load_csv(
            movies_header + "1,La Cité des enfants perdus (1995),Sci-Fi\n",
            ratings_header + "1,1,4.0,964982703\n",
        )
        self.assertEqual(dataset.movies[0].title, "La Cité des enfants perdus (1995)")

    def test_t3_missing_files_or_directory_raise_invalid_data(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            dir_path = Path(tmp_dir)
            with self.assertRaises(InvalidDataError) as ctx:
                MovieLensRepository(dir_path / "does_not_exist").load()
            self.assertIn("does_not_exist", str(ctx.exception))

            (dir_path / "movies.csv").write_text(valid_movies, encoding="utf-8", newline="")
            with self.assertRaises(InvalidDataError) as ctx:
                MovieLensRepository(dir_path).load()
            self.assertIn("ratings.csv", str(ctx.exception))

            (dir_path / "movies.csv").unlink()
            (dir_path / "ratings.csv").write_text(valid_ratings, encoding="utf-8", newline="")
            with self.assertRaises(InvalidDataError) as ctx:
                MovieLensRepository(dir_path).load()
            self.assertIn("movies.csv", str(ctx.exception))

    def test_t4_invalid_or_empty_headers_raise_invalid_data(self) -> None:
        cases = [
            ("movies_renamed_col", "id,title,genres\n1,Movie,Action\n", valid_ratings),
            ("movies_empty_file", "", valid_ratings),
            ("ratings_renamed_col", valid_movies, "userId,movieId,score,timestamp\n1,1,4.0,1000\n"),
            ("ratings_empty_file", valid_movies, ""),
        ]
        for case_name, movies_content, ratings_content in cases:
            with self.subTest(case=case_name):
                with self.assertRaises(InvalidDataError):
                    self._load_csv(movies_content, ratings_content)

    def test_t5_malformed_rows_and_invalid_types_raise_invalid_data(self) -> None:
        rating_rows = [
            ("userId_abc", "abc,1,4.0,1000\n"),
            ("userId_1_0", "1_0,1,4.0,1000\n"),
            ("movieId_1.5", "1,1.5,4.0,1000\n"),
            ("rating_negative", "1,1,-1,1000\n"),
            ("rating_nan", "1,1,nan,1000\n"),
            ("timestamp_negative", "1,1,4.0,-100\n"),
            ("missing_column", "1,1,4.0\n"),
            ("extra_column", "1,1,4.0,1000,extra\n"),
            ("empty_cell_rating", "1,1,,1000\n"),
        ]
        for case_name, row in rating_rows:
            with self.subTest(case=f"ratings_{case_name}"):
                with self.assertRaises(InvalidDataError) as ctx:
                    self._load_csv(valid_movies, ratings_header + row)
                self.assertIn("ratings.csv", str(ctx.exception))
                self.assertIn("line", str(ctx.exception).lower())

        movie_rows = [
            ("movieId_abc", "abc,Movie,Action\n"),
            ("movieId_0", "0,Movie,Action\n"),
            ("title_whitespace", '1,"   ",Action\n'),
            ("missing_column", "1,Movie\n"),
            ("extra_column", "1,Movie,Action,extra\n"),
        ]
        for case_name, row in movie_rows:
            with self.subTest(case=f"movies_{case_name}"):
                with self.assertRaises(InvalidDataError) as ctx:
                    self._load_csv(movies_header + row, valid_ratings)
                self.assertIn("movies.csv", str(ctx.exception))
                self.assertIn("line", str(ctx.exception).lower())

    def test_t6_unknown_movie_id_in_ratings_raises_invalid_data(self) -> None:
        with self.assertRaises(InvalidDataError) as ctx:
            self._load_csv(valid_movies, ratings_header + "1,999,4.0,1000\n")
        self.assertIn("999", str(ctx.exception))
        self.assertIn("ratings.csv", str(ctx.exception))

    def test_t7_duplicate_pairs_and_duplicate_movie_ids_raise_invalid_data(self) -> None:
        cases = (
            (valid_movies, valid_ratings + "1,1,5.0,2000\n", "ratings.csv"),
            (valid_movies + "1,Movie Duplicate,Action\n", valid_ratings, "movies.csv"),
        )
        for movies_csv, ratings_csv, filename in cases:
            with self.assertRaises(InvalidDataError) as ctx:
                self._load_csv(movies_csv, ratings_csv)
            self.assertIn("Duplicate", str(ctx.exception))
            self.assertIn(filename, str(ctx.exception))

    def test_t8_loads_successfully_without_tags_or_links(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            dir_path = Path(tmp_dir)
            (dir_path / "movies.csv").write_text(valid_movies, encoding="utf-8", newline="")
            (dir_path / "ratings.csv").write_text(valid_ratings, encoding="utf-8", newline="")
            (dir_path / "tags.csv").write_bytes(b"\x00\xffcorrupted garbage tags")
            (dir_path / "links.csv").write_text('malformed,unclosed"quote', encoding="utf-8")
            dataset = MovieLensRepository(dir_path).load()
            self.assertEqual((len(dataset.movies), len(dataset.users), len(dataset.interactions)), (1, 1, 1))

    @unittest.skipUnless(real_small_dir.exists(), "MovieLens ml-latest-small dataset not found in data/ml-latest-small")
    def test_t9_real_dataset_integration(self) -> None:
        dataset = MovieLensRepository(real_small_dir).load()
        self.assertEqual((len(dataset.users), len(dataset.movies), len(dataset.interactions)), (610, 9742, 100836))

        rated_item_ids = {event.item_id for event in dataset.interactions}
        self.assertEqual((len(rated_item_ids), len(dataset.movies) - len(rated_item_ids)), (9724, 18))
        self.assertEqual(max(movie.item_id for movie in dataset.movies), 193609)
        self.assertEqual({event.rating for event in dataset.interactions}, {0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0})
        self.assertTrue(all(type(event.timestamp) is int for event in dataset.interactions))

        movie_11 = next((m for m in dataset.movies if m.item_id == 11), None)
        self.assertIsNotNone(movie_11)
        self.assertEqual(movie_11.title, "American President, The (1995)")

    def test_d1_ratings_header_only_produces_empty_interactions(self) -> None:
        dataset = self._load_csv(valid_movies + "2,Movie Two,Drama\n", ratings_header)
        self.assertEqual((len(dataset.users), len(dataset.interactions), len(dataset.movies)), (0, 0, 2))

    def test_d2_rating_out_of_range_preserved(self) -> None:
        dataset = self._load_csv(valid_movies, ratings_header + "1,1,7.0,1000\n")
        self.assertEqual(len(dataset.interactions), 1)
        self.assertEqual(dataset.interactions[0].rating, 7.0)
        self.assertIs(type(dataset.interactions[0].rating), float)

    def test_d4_bom_header_and_unicode_decode_error_raise_invalid_data(self) -> None:
        bad_files = (
            (b"\xef\xbb\xbf" + valid_movies.encode("utf-8"), valid_ratings.encode("utf-8")),
            (valid_movies.encode("utf-8"), b"\xff\xfe\x00\x00ratings"),
        )
        for movies_bytes, ratings_bytes in bad_files:
            with tempfile.TemporaryDirectory() as tmp_dir:
                dir_path = Path(tmp_dir)
                (dir_path / "movies.csv").write_bytes(movies_bytes)
                (dir_path / "ratings.csv").write_bytes(ratings_bytes)
                with self.assertRaises(InvalidDataError):
                    MovieLensRepository(dir_path).load()

    def test_d5_output_ordering_is_deterministic_and_sorted(self) -> None:
        dataset = self._load_csv(
            movies_header + "3,Movie Three,Drama\n1,Movie One,Action\n2,Movie Two,Comedy\n",
            ratings_header + "2,3,4.0,2000\n1,2,5.0,1000\n2,1,3.0,2000\n1,1,4.0,1000\n",
        )
        self.assertEqual([m.item_id for m in dataset.movies], [1, 2, 3])
        self.assertEqual([u.user_id for u in dataset.users], [1, 2])
        self.assertEqual([(e.user_id, e.item_id) for e in dataset.interactions], [(1, 1), (1, 2), (2, 1), (2, 3)])

    def test_csv_field_exceeding_size_limit_raises_invalid_data(self) -> None:
        long_rating = "1" * 131073
        with self.assertRaises(InvalidDataError) as ctx:
            self._load_csv(valid_movies, f"{ratings_header}1,1,{long_rating},1000\n")
        self.assertIn("ratings.csv", str(ctx.exception))

class SplitterTests(unittest.TestCase):
    def test_t11_invalid_fractions_raise_invalid_request(self) -> None:
        base = tiny_dataset()
        for bad in (-0.1, float("nan"), True):
            with self.subTest(case=f"val_{bad}"):
                with self.assertRaises(InvalidRequestError):
                    split_interactions(base, validation_fraction=bad)
            with self.subTest(case=f"test_{bad}"):
                with self.assertRaises(InvalidRequestError):
                    split_interactions(base, test_fraction=bad)

        for vf, tf in ((0.5, 0.5), (0.6, 0.5)):
            with self.subTest(case=f"pair_{vf}_{tf}"):
                with self.assertRaises(InvalidRequestError):
                    split_interactions(base, validation_fraction=vf, test_fraction=tf)

    def test_t12_invalid_seeds_raise_invalid_request(self) -> None:
        base = tiny_dataset()
        for bad in (42.0, "42", None, True):
            with self.subTest(case=f"seed_{bad}"):
                with self.assertRaises(InvalidRequestError):
                    split_interactions(base, random_seed=bad)

    def test_t13_invalid_dataset_raises_invalid_data(self) -> None:
        empty_dataset = tiny_dataset().with_interactions(())
        for bad in (empty_dataset, "not a dataset"):
            with self.assertRaises(InvalidDataError):
                split_interactions(bad)  # type: ignore[arg-type]

    def test_t14_catalogs_are_preserved_across_all_partitions(self) -> None:
        base = tiny_dataset()
        splits = split_interactions(base)
        for part in (splits.train, splits.validation, splits.test):
            self.assertEqual(part.users, base.users)
            self.assertEqual(part.movies, base.movies)
            self.assertIn(User(3), part.users)

    def test_t15_custom_fractions(self) -> None:
        data_10 = _make_dataset(1, 10)
        for vf, tf, expected in ((0.0, 0.2, [8, 0, 2]), (0.5, 0.4, [1, 5, 4]), (0.0, 0.0, [10, 0, 0])):
            splits = split_interactions(data_10, validation_fraction=vf, test_fraction=tf)
            self.assertEqual([len(splits.train.interactions), len(splits.validation.interactions), len(splits.test.interactions)], expected)

    def test_t16_users_with_holdout_retain_at_least_one_train_interaction(self) -> None:
        data = InteractionDataset(
            users=(User(1), User(2), User(3)),
            movies=tuple(Movie(i, f"Movie {i}") for i in range(1, 25)),
            interactions=(
                tuple(Interaction(1, i, 4.0) for i in range(1, 21))
                + tuple(Interaction(2, i, 3.5) for i in range(1, 6))
                + (Interaction(3, 1, 5.0),)
            ),
        )
        splits = split_interactions(data)
        train_counts = {u.user_id: 0 for u in data.users}
        for event in splits.train.interactions:
            train_counts[event.user_id] += 1

        for part in (splits.validation, splits.test):
            for event in part.interactions:
                self.assertGreaterEqual(train_counts[event.user_id], 1)

    def test_t17_golden_single_rng_vs_per_user_rng(self) -> None:
        def _simulate(data: InteractionDataset, per_user_rng: bool = False) -> tuple[set[tuple[int, int]], ...]:
            rng = random.Random(42)
            by_user: dict[int, list[Interaction]] = {}
            for ev in data.interactions:
                by_user.setdefault(ev.user_id, []).append(ev)

            tr, va, te = [], [], []
            for uid in sorted(by_user):
                if per_user_rng:
                    rng = random.Random(42)
                events = sorted(by_user[uid], key=lambda x: x.item_id)
                rng.shuffle(events)
                n = len(events)
                nv, nt = math.floor(n * 0.1), math.floor(n * 0.1)
                va.extend((e.user_id, e.item_id) for e in events[:nv])
                te.extend((e.user_id, e.item_id) for e in events[nv : nv + nt])
                tr.extend((e.user_id, e.item_id) for e in events[nv + nt :])
            return set(tr), set(va), set(te)

        data = _make_dataset(3, 24)
        expected_contract = _simulate(data, per_user_rng=False)
        self.assertNotEqual(expected_contract, _simulate(data, per_user_rng=True))
        splits = split_interactions(data)
        self.assertEqual((_pairs(splits.train), _pairs(splits.validation), _pairs(splits.test)), expected_contract)

    def test_t18_different_seeds_produce_different_splits(self) -> None:
        data = _make_dataset(2, 25)
        original_interactions = data.interactions
        splits_42 = split_interactions(data, random_seed=42)
        splits_7 = split_interactions(data, random_seed=7)

        self.assertNotEqual((_pairs(splits_42.validation), _pairs(splits_42.test)), (_pairs(splits_7.validation), _pairs(splits_7.test)))
        self.assertEqual(data.interactions, original_interactions)

    @unittest.skipUnless(real_small_dir.exists(), "MovieLens ml-latest-small dataset not found in data/ml-latest-small")
    def test_t19_real_dataset_split_integration(self) -> None:
        dataset = MovieLensRepository(real_small_dir).load()
        splits = split_interactions(dataset)
        self.assertEqual((len(splits.train.interactions), len(splits.validation.interactions), len(splits.test.interactions)), (81200, 9818, 9818))

        train_pairs, val_pairs, test_pairs = _pairs(splits.train), _pairs(splits.validation), _pairs(splits.test)
        self.assertTrue(train_pairs.isdisjoint(val_pairs) and train_pairs.isdisjoint(test_pairs) and val_pairs.isdisjoint(test_pairs))
        self.assertEqual(train_pairs | val_pairs | test_pairs, _pairs(dataset))
        self.assertEqual({e.user_id for e in splits.train.interactions}, {e.user_id for e in dataset.interactions})

class MovieMetadataTests(unittest.TestCase):
    def test_from_raw_normalizes_and_preserves_labels(self) -> None:
        self.assertEqual(MovieMetadata.from_raw(1, " Comedy | Action | Comedy | Sci-Fi ").genres, ("Action", "Comedy", "Sci-Fi"))
        self.assertEqual(MovieMetadata.from_raw(2, "Children's|Drama").genres, ("Children's", "Drama"))
        self.assertEqual((MovieMetadata.from_raw(3, "(no genres listed)").genres, MovieMetadata.from_raw(4, "  ").genres), ((), ()))

    def test_invalid_fields_and_immutability(self) -> None:
        for call in (
            lambda: MovieMetadata(0, ("Action",)), lambda: MovieMetadata(True, ("Action",)),
            lambda: MovieMetadata(1, ["Action"]), lambda: MovieMetadata(1, ("",)),
            lambda: MovieMetadata(1, ("Comedy", "Comedy")), lambda: MovieMetadata(1, ("Drama", "Action")),
            lambda: MovieMetadata.from_raw(1, 123),
        ):
            with self.assertRaises(InvalidDataError):
                call()
        with self.assertRaises(FrozenInstanceError):
            MovieMetadata.from_raw(1, "Action").genres = ()

    def test_load_movie_metadata_without_ratings_and_real_small(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            (d / "movies.csv").write_text(movies_header + "1,Toy,Comedy|Action\n2,None,(no genres listed)\n", encoding="utf-8")
            self.assertEqual(MovieLensRepository(d).load_movie_metadata(), {1: MovieMetadata(1, ("Action", "Comedy")), 2: MovieMetadata(2, ())})
        if real_small_dir.exists():
            repo = MovieLensRepository(real_small_dir)
            meta_small, ds_small = repo.load_movie_metadata(), repo.load()
            self.assertEqual((len(meta_small), set(meta_small.keys())), (9742, {m.item_id for m in ds_small.movies}))
            self.assertTrue(any(v.genres == () for v in meta_small.values()))

class MovieLens1MAndFactoryTests(unittest.TestCase):
    def test_valid_dat_latin1_cold_movie_and_metadata_only(self) -> None:
        self.assertTrue(issubclass(MovieLens1MRepository, BaseMovieLensRepository) and issubclass(MovieLens1MRepository, DataRepository))
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            (d / "movies.dat").write_bytes("1::Toy Story::Animation|Children's\n73::Misérables, Les (1995)::Drama\n".encode("latin-1"))
            self.assertEqual(MovieLens1MRepository(d).load_movie_metadata()[73], MovieMetadata(73, ("Drama",)))
            (d / "ratings.dat").write_text("1::1::5::978300760\n", encoding="latin-1")
            ds = MovieLens1MRepository(d).load()
            self.assertEqual(([m.item_id for m in ds.movies], ds.movies[1].title), ([1, 73], "Misérables, Les (1995)"))

    def test_invalid_dat_rows_and_missing_files(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            (d / "movies.dat").write_text("1::A::Drama\n", encoding="latin-1")
            with self.assertRaises(InvalidDataError) as ctx:
                MovieLens1MRepository(d).load()
            self.assertIn("ratings.dat", str(ctx.exception))
            groups = (
                ("movies.dat", [("empty", "1::A::Drama\n\n"), ("cols", "1::A\n"), ("id", "abc::A::Drama\n"), ("dup", "1::A::Drama\n1::B::Comedy\n")]),
                ("ratings.dat", [("cols", "1::1::5\n"), ("nan", "1::1::nan::100\n"), ("ts", "1::1::5::-1\n"), ("fk", "1::99::5::100\n"), ("dup", "1::1::5::100\n1::1::4::200\n")]),
            )
            for fname, cases in groups:
                (d / "movies.dat").write_text("1::A::Drama\n", encoding="latin-1")
                (d / "ratings.dat").write_text("1::1::5::100\n", encoding="latin-1")
                for name, text in cases:
                    with self.subTest(file=fname, case=name):
                        (d / fname).write_text(text, encoding="latin-1")
                        with self.assertRaises(InvalidDataError) as ctx:
                            MovieLens1MRepository(d).load()
                        self.assertIn(fname, str(ctx.exception))
                        self.assertIn("line", str(ctx.exception).lower())

    def test_create_repository_branches(self) -> None:
        for bad_fmt in ("unknown", True, 123):
            with self.assertRaises(InvalidRequestError):
                create_repository(Path("."), dataset_format=bad_fmt)
        with self.assertRaises(InvalidRequestError):
            create_repository(123)
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            for target in (d / "missing", d):
                with self.assertRaises(OSError):
                    create_repository(target)
            (d / "movies.csv").write_text(valid_movies, encoding="utf-8")
            (d / "ratings.csv").write_text(valid_ratings, encoding="utf-8")
            self.assertIsInstance(create_repository(d), MovieLensRepository)
            (d / "movies.dat").write_text("1::A::Drama\n", encoding="latin-1")
            (d / "ratings.dat").write_text("1::1::5::100\n", encoding="latin-1")
            with self.assertRaises(InvalidDataError):
                create_repository(d)
            self.assertIsInstance(create_repository(d, dataset_format="ml-latest-small"), MovieLensRepository)
            self.assertIsInstance(create_repository(d, dataset_format="ml-1m"), MovieLens1MRepository)
            (d / "movies.csv").unlink()
            (d / "ratings.csv").unlink()
            self.assertIsInstance(create_repository(d), MovieLens1MRepository)

    @unittest.skipUnless(real_1m_dir.exists(), "MovieLens ml-1m dataset not found in data/ml-1m")
    def test_real_ml1m_integration(self) -> None:
        repo = create_repository(real_1m_dir)
        self.assertIsInstance(repo, MovieLens1MRepository)
        ds, meta = repo.load(), repo.load_movie_metadata()
        self.assertEqual((len(ds.users), len(ds.movies), len(ds.interactions)), (6040, 3883, 1000209))
        self.assertEqual((len({e.item_id for e in ds.interactions}), {e.rating for e in ds.interactions}), (3706, {1.0, 2.0, 3.0, 4.0, 5.0}))
        self.assertTrue(all(type(e.timestamp) is int for e in ds.interactions))
        self.assertIn("Misérables", next(m.title for m in ds.movies if m.item_id == 73))
        self.assertEqual((len(meta), sum(1 for v in meta.values() if not v.genres)), (3883, 0))
        self.assertIn("Children's", {g for v in meta.values() for g in v.genres})
        te, ve = compute_temporal_cutoffs(ds)
        sp = split_interactions_by_time(ds, train_end=te, validation_end=ve)
        self.assertLess(max(e.timestamp for e in sp.train.interactions), te)
        self.assertTrue(te <= min(e.timestamp for e in sp.validation.interactions) and max(e.timestamp for e in sp.validation.interactions) < ve)
        self.assertGreaterEqual(min(e.timestamp for e in sp.test.interactions), ve)

class Phase2SplitterAndPickleTests(unittest.TestCase):
    def test_ratio_splitter_behavior_and_errors(self) -> None:
        ds = InteractionDataset(
            (User(1), User(2), User(3)),
            tuple(Movie(i, f"M{i}") for i in range(1, 5)),
            tuple(Interaction(u, i, 4.0, u * 10 + i) for u in (1, 2) for i in range(1, 5)),
        )
        rs = RatioSplitter(validation_fraction=0.25, test_fraction=0.25, random_seed=7)
        self.assertEqual(rs.policy_name, "global-ratio")
        self.assertEqual(rs.params_dict(), {"validation_fraction": 0.25, "test_fraction": 0.25, "random_seed": 7})

        sp = rs.split(ds)
        self.assertEqual(sp, rs.split(ds.with_interactions(tuple(reversed(ds.interactions)))))
        self.assertEqual((len(sp.train.interactions), len(sp.validation.interactions), len(sp.test.interactions)), (4, 2, 2))
        self.assertEqual((sp.train.users, sp.train.movies), (ds.users, ds.movies))
        self.assertEqual(_pairs(sp.train) | _pairs(sp.validation) | _pairs(sp.test), _pairs(ds))

        for bad_kw in ({"validation_fraction": True}, {"validation_fraction": -0.1}, {"test_fraction": 1.0}, {"random_seed": "7"}):
            with self.assertRaises(InvalidRequestError):
                RatioSplitter(**bad_kw)
        for bad_ds in (ds.with_interactions(()), "bad"):
            with self.assertRaises(InvalidDataError):
                rs.split(bad_ds)

    def test_splitter_factory_and_errors(self) -> None:
        factory = SplitterFactory()
        cases = (
            ("legacy-random", {}, StratifiedSplitter, {"validation_fraction": 0.1, "test_fraction": 0.1, "random_seed": 42}),
            ("global-ratio", {"random_seed": 7}, RatioSplitter, {"validation_fraction": 0.1, "test_fraction": 0.1, "random_seed": 7}),
            ("global-time", {"train_end": 100, "validation_end": 200}, GlobalTemporalSplitter, {"train_end": 100, "validation_end": 200}),
        )
        for policy, kw, cls, params in cases:
            splitter = factory.create(policy, **kw)
            self.assertIsInstance(splitter, cls)
            self.assertIsInstance(splitter, DataSplitter)
            self.assertEqual((splitter.policy_name, splitter.params_dict()), (policy, params))
        for args, kw in ((("",), {}), (("   ",), {}), ((123,), {}), (("bad",), {}), (("global-time",), {}), (("legacy-random",), {"x": 1})):
            with self.assertRaises(InvalidRequestError):
                factory.create(*args, **kw)

    def test_pickle_roundtrip_for_dtos(self) -> None:
        meta = MovieMetadata.from_raw(1, "Comedy|Action")
        ds = tiny_dataset()
        for obj in (meta, ds, split_interactions(ds)):
            self.assertEqual(pickle.loads(pickle.dumps(obj, protocol=pickle.HIGHEST_PROTOCOL)), obj)
        with self.assertRaises(FrozenInstanceError):
            pickle.loads(pickle.dumps(meta, protocol=pickle.HIGHEST_PROTOCOL)).genres = ()

    def test_temporal_boundaries_ties_cold_user_and_from_quantiles(self) -> None:
        ds = InteractionDataset(
            (User(1), User(2), User(3)),
            tuple(Movie(i, f"M{i}") for i in range(1, 6)),
            (
                Interaction(1, 1, 4.0, 99),
                Interaction(1, 2, 4.0, 100),
                Interaction(2, 3, 5.0, 100),
                Interaction(2, 4, 3.0, 200),
                Interaction(3, 5, 4.0, 250),
            ),
        )
        sp = split_interactions_by_time(ds, train_end=100, validation_end=200)
        self.assertEqual(sp, split_interactions_by_time(ds.with_interactions(tuple(reversed(ds.interactions))), train_end=100, validation_end=200))
        self.assertEqual([e.item_id for e in sp.train.interactions], [1])
        self.assertEqual([e.item_id for e in sp.validation.interactions], [2, 3])
        self.assertEqual([e.item_id for e in sp.test.interactions], [4, 5])
        self.assertEqual(sp.train.users, ds.users)

        ds_q = InteractionDataset(
            (User(1), User(2)),
            tuple(Movie(i, f"M{i}") for i in range(1, 11)),
            tuple(Interaction(1 if i <= 5 else 2, i, 4.0, i * 10) for i in range(1, 11)),
        )
        self.assertEqual(compute_temporal_cutoffs(ds_q), (90, 100))
        q_splitter = GlobalTemporalSplitter.from_quantiles(ds_q)
        self.assertEqual(q_splitter.policy_name, "global-time")
        self.assertEqual(q_splitter.params_dict(), {"train_end": 90, "validation_end": 100})

    def test_temporal_and_cutoffs_errors(self) -> None:
        ds_ok = _make_dataset(1, 4)
        ds_none = InteractionDataset((User(1),), (Movie(1, "A"), Movie(2, "B")), (Interaction(1, 1, 4.0, 10), Interaction(1, 2, 4.0, None)))
        ds_ties = InteractionDataset((User(1),), tuple(Movie(i, f"M{i}") for i in range(1, 4)), tuple(Interaction(1, i, 4.0, 50) for i in range(1, 4)))
        bad_calls = (
            lambda: compute_temporal_cutoffs(ds_none),
            lambda: split_interactions_by_time(ds_none, train_end=5, validation_end=15),
            lambda: compute_temporal_cutoffs(ds_ties),
            lambda: split_interactions_by_time(ds_ties, train_end=10, validation_end=20),
        )
        for call in bad_calls:
            with self.assertRaises(InvalidDataError):
                call()
        for te, ve in ((True, 10), (-1, 10), (1.0, 10), (10, 10), (20, 10)):
            with self.assertRaises(InvalidRequestError):
                GlobalTemporalSplitter(te, ve)
        for kw in ({"train_ratio": True}, {"train_ratio": 0.0}, {"validation_ratio": -0.1}, {"train_ratio": 0.9, "validation_ratio": 0.1}):
            with self.assertRaises(InvalidRequestError):
                compute_temporal_cutoffs(ds_ok, **kw)

    @unittest.skipUnless(real_small_dir.exists(), "MovieLens ml-latest-small dataset not found in data/ml-latest-small")
    def test_temporal_integration_real_small(self) -> None:
        ds = MovieLensRepository(real_small_dir).load()
        te, ve = compute_temporal_cutoffs(ds)
        sp = split_interactions_by_time(ds, train_end=te, validation_end=ve)
        self.assertLess(max(e.timestamp for e in sp.train.interactions), te)
        self.assertTrue(te <= min(e.timestamp for e in sp.validation.interactions) and max(e.timestamp for e in sp.validation.interactions) < ve)
        self.assertGreaterEqual(min(e.timestamp for e in sp.test.interactions), ve)
        self.assertEqual(_pairs(sp.train) | _pairs(sp.validation) | _pairs(sp.test), _pairs(ds))
