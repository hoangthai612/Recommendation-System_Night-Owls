import math
import random
import tempfile
import unittest
from dataclasses import FrozenInstanceError
from inspect import signature
from pathlib import Path

from cinerec.data import DataRepository, DatasetSplits, InteractionDataset, MovieLensRepository, split_interactions
from cinerec.entities import Interaction, Movie, User
from cinerec.exceptions import InvalidDataError, InvalidRequestError
from tests.sample_data import tiny_dataset


class DataContractTests(unittest.TestCase):
    def test_split_defaults_match_agreed_80_10_10_contract(self) -> None:
        parameters = signature(split_interactions).parameters
        validation_fraction = parameters["validation_fraction"].default
        test_fraction = parameters["test_fraction"].default
        self.assertEqual(validation_fraction, 0.1)
        self.assertEqual(test_fraction, 0.1)
        self.assertAlmostEqual(1.0 - validation_fraction - test_fraction, 0.8)
        self.assertEqual(parameters["random_seed"].default, 42)

    def test_dataset_rejects_unknown_ids_and_duplicate_pairs(self) -> None:
        base = tiny_dataset()
        with self.assertRaises(InvalidDataError):
            base.with_interactions((Interaction(99, 1, 5.0),))
        with self.assertRaises(InvalidDataError):
            base.with_interactions((Interaction(1, 1, 5.0), Interaction(1, 1, 4.0)))
        with self.assertRaises(InvalidDataError):
            InteractionDataset(list(base.users), base.movies, base.interactions)  # type: ignore[arg-type]

    def test_entities_reject_invalid_values(self) -> None:
        for constructor in (
            lambda: User(True),
            lambda: Movie(1, " "),
            lambda: Interaction(1, 1, float("nan")),
        ):
            with self.assertRaises(InvalidDataError):
                constructor()

    def test_splits_reject_overlap(self) -> None:
        base = tiny_dataset()
        empty = base.with_interactions(())
        with self.assertRaises(InvalidDataError):
            DatasetSplits(base, empty, base)

    def test_splits_reject_different_catalog(self) -> None:
        base = tiny_dataset()
        changed_catalog = InteractionDataset(
            base.users,
            base.movies + (Movie(5, "Five"),),
            (),
        )
        with self.assertRaises(InvalidDataError):
            DatasetSplits(base, base.with_interactions(()), changed_catalog)

    def test_value_objects_and_catalog_are_immutable(self) -> None:
        base = tiny_dataset()
        with self.assertRaises(FrozenInstanceError):
            base.users = ()  # type: ignore[misc]
        with self.assertRaises(FrozenInstanceError):
            base.movies[0].title = "Changed"  # type: ignore[misc]

    def test_split_is_deterministic_and_disjoint(self) -> None:
        data = InteractionDataset(
            users=(User(1), User(2)),
            movies=tuple(Movie(item_id, f"Movie {item_id}") for item_id in range(1, 12)),
            interactions=(
                tuple(Interaction(1, item_id, 4.0) for item_id in range(1, 12))
                + tuple(Interaction(2, item_id, 3.0) for item_id in range(1, 10))
            ),
        )
        splits = split_interactions(data)
        self.assertEqual(splits, split_interactions(data))
        self.assertEqual(splits, split_interactions(data.with_interactions(tuple(reversed(data.interactions)))))

        def count_user(partition: InteractionDataset, user_id: int) -> int:
            return sum(event.user_id == user_id for event in partition.interactions)

        self.assertEqual([count_user(part, 1) for part in (splits.train, splits.validation, splits.test)], [9, 1, 1])
        self.assertEqual([count_user(part, 2) for part in (splits.train, splits.validation, splits.test)], [9, 0, 0])
        original_pairs = {(event.user_id, event.item_id) for event in data.interactions}
        partition_pairs = [
            {(event.user_id, event.item_id) for event in part.interactions}
            for part in (splits.train, splits.validation, splits.test)
        ]
        self.assertEqual(set.union(*partition_pairs), original_pairs)
        self.assertEqual(sum(map(len, partition_pairs)), len(original_pairs))

    def test_t20_duplicate_catalog_ids_raise_invalid_data(self) -> None:
        with self.assertRaises(InvalidDataError):
            InteractionDataset(
                users = (User(1), User(1)),
                movies = (Movie(1, "Title"), Movie(2, "Title 2")),
                interactions = (),   
            )
        
        with self.assertRaises(InvalidDataError):
            InteractionDataset(
                users = (User(1),),
                movies = (Movie(1, "Movie 1"), Movie(1, "Movie 2")),
                interactions =  (),
            )

    def test_t21_splits_reject_non_dataset_partition(self) -> None:
        base = tiny_dataset()
        empty = base.with_interactions(())
        with self.assertRaises(InvalidDataError):
            DatasetSplits(base, empty, " ")

    def test_t22_entity_boundary_values_raise_invalid_data(self) -> None:
        cases = (
            ("user_zero", lambda: User(0)),
            ("movie_zero", lambda: Movie(0, "Movie1")),
            ("movie_bool", lambda: Movie(True, "Movie2")),
            ("interaction_float_timestamp", lambda: Interaction(1, 1, 4.0, 1.6 )),
            ("interaction_zero_rating", lambda: Interaction(1, 1, 0.0)),
            ("interaction_negative_timestamp", lambda: Interaction(1, 1, 4.0, -3)),
            ("interaction_bool_rating", lambda: Interaction(1, 1, True)),
        )
        
        for casename, cons in cases:
            with self.subTest(case = casename):
                with self.assertRaises(InvalidDataError):
                    cons()

    def test_t23_data_repository_is_abstract(self) -> None:
        with self.assertRaises(TypeError):
            DataRepository() # type: ignore
        
        self.assertTrue(issubclass(MovieLensRepository, DataRepository))


class MovieLensLoaderTests(unittest.TestCase):
    def test_t1_valid_load_with_comma_title_and_half_rating(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            dir_path = Path(tmp_dir)
            (dir_path / "movies.csv").write_text(
                'movieId,title,genres\n'
                '1,"Movie, The (2000)",Comedy\n'
                '2,Another Movie (2001),Drama\n',
                encoding="utf-8",
                newline="",
            )
            (dir_path / "ratings.csv").write_text(
                "userId,movieId,rating,timestamp\n"
                "10,1,0.5,1234567890\n",
                encoding="utf-8",
                newline="",
            )
            repo = MovieLensRepository(dir_path)
            dataset = repo.load()

            # Title "Movie, The (2000)" được đọc nguyên vẹn
            self.assertEqual(dataset.movies[0].title, "Movie, The (2000)")

            # Rating 0.5 thành float 0.5; timestamp là int
            self.assertEqual(len(dataset.interactions), 1)
            event = dataset.interactions[0]
            self.assertIs(type(event.rating), float)
            self.assertEqual(event.rating, 0.5)
            self.assertIs(type(event.timestamp), int)
            self.assertEqual(event.timestamp, 1234567890)

            # Đúng ánh xạ user_id / item_id
            self.assertEqual(event.user_id, 10)
            self.assertEqual(event.item_id, 1)

            # Phim không có rating vẫn có trong movies
            self.assertEqual(len(dataset.movies), 2)
            self.assertEqual(dataset.movies[1].item_id, 2)
            self.assertEqual(dataset.movies[1].title, "Another Movie (2001)")

            # users chỉ gồm user có trong ratings
            self.assertEqual(len(dataset.users), 1)
            self.assertEqual(dataset.users[0].user_id, 10)

    def test_t2_non_ascii_utf8_title(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            dir_path = Path(tmp_dir)
            (dir_path / "movies.csv").write_text(
                "movieId,title,genres\n"
                "1,La Cité des enfants perdus (1995),Sci-Fi\n",
                encoding="utf-8",
                newline="",
            )
            (dir_path / "ratings.csv").write_text(
                "userId,movieId,rating,timestamp\n"
                "1,1,4.0,964982703\n",
                encoding="utf-8",
                newline="",
            )
            repo = MovieLensRepository(dir_path)
            dataset = repo.load()
            self.assertEqual(dataset.movies[0].title, "La Cité des enfants perdus (1995)")
            self.assertIn("Cité", dataset.movies[0].title)

    def test_t3_missing_files_or_directory_raise_invalid_data(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            dir_path = Path(tmp_dir)
            # 1. Nonexistent data directory
            nonexistent = dir_path / "does_not_exist"
            repo_nonexistent = MovieLensRepository(nonexistent)
            with self.assertRaises(InvalidDataError) as ctx:
                repo_nonexistent.load()
            self.assertIn("does_not_exist", str(ctx.exception))

            # 2. Missing ratings.csv (only movies.csv present)
            (dir_path / "movies.csv").write_text(
                "movieId,title,genres\n1,Movie,Action\n", encoding="utf-8", newline=""
            )
            repo_missing_ratings = MovieLensRepository(dir_path)
            with self.assertRaises(InvalidDataError) as ctx:
                repo_missing_ratings.load()
            self.assertIn("ratings.csv", str(ctx.exception))

            # 3. Missing movies.csv (only ratings.csv present)
            (dir_path / "movies.csv").unlink()
            (dir_path / "ratings.csv").write_text(
                "userId,movieId,rating,timestamp\n1,1,4.0,1000\n", encoding="utf-8", newline=""
            )
            repo_missing_movies = MovieLensRepository(dir_path)
            with self.assertRaises(InvalidDataError) as ctx:
                repo_missing_movies.load()
            self.assertIn("movies.csv", str(ctx.exception))

    def test_t4_invalid_or_empty_headers_raise_invalid_data(self) -> None:
        valid_movies = "movieId,title,genres\n1,Movie,Action\n"
        valid_ratings = "userId,movieId,rating,timestamp\n1,1,4.0,1000\n"

        cases = [
            ("movies_renamed_col", "id,title,genres\n1,Movie,Action\n", valid_ratings),
            ("movies_missing_col", "movieId,title\n1,Movie\n", valid_ratings),
            ("movies_empty_file", "", valid_ratings),
            ("ratings_renamed_col", valid_movies, "userId,movieId,score,timestamp\n1,1,4.0,1000\n"),
            ("ratings_missing_col", valid_movies, "userId,movieId,rating\n1,1,4.0\n"),
            ("ratings_empty_file", valid_movies, ""),
        ]

        for case_name, movies_content, ratings_content in cases:
            with self.subTest(case=case_name):
                with tempfile.TemporaryDirectory() as tmp_dir:
                    dir_path = Path(tmp_dir)
                    (dir_path / "movies.csv").write_text(movies_content, encoding="utf-8", newline="")
                    (dir_path / "ratings.csv").write_text(ratings_content, encoding="utf-8", newline="")
                    repo = MovieLensRepository(dir_path)
                    with self.assertRaises(InvalidDataError):
                        repo.load()

    def test_t5_malformed_rows_and_invalid_types_raise_invalid_data(self) -> None:
        valid_movies = "movieId,title,genres\n1,Movie One,Action\n"
        valid_ratings = "userId,movieId,rating,timestamp\n1,1,4.0,1000\n"

        rating_cases = [
            ("userId_abc", "userId,movieId,rating,timestamp\nabc,1,4.0,1000\n"),
            ("userId_1_0", "userId,movieId,rating,timestamp\n1_0,1,4.0,1000\n"),
            ("userId_arabic_digit", "userId,movieId,rating,timestamp\n\u0661,1,4.0,1000\n"),
            ("userId_quoted_newline", 'userId,movieId,rating,timestamp\n"1\n",1,4.0,1000\n'),
            ("movieId_1.5", "userId,movieId,rating,timestamp\n1,1.5,4.0,1000\n"),
            ("rating_x", "userId,movieId,rating,timestamp\n1,1,x,1000\n"),
            ("rating_4_0", "userId,movieId,rating,timestamp\n1,1,4_0,1000\n"),
            ("rating_0", "userId,movieId,rating,timestamp\n1,1,0,1000\n"),
            ("rating_negative", "userId,movieId,rating,timestamp\n1,1,-1,1000\n"),
            ("rating_nan", "userId,movieId,rating,timestamp\n1,1,nan,1000\n"),
            ("rating_inf", "userId,movieId,rating,timestamp\n1,1,inf,1000\n"),
            ("rating_neg_inf", "userId,movieId,rating,timestamp\n1,1,-inf,1000\n"),
            ("timestamp_1.5", "userId,movieId,rating,timestamp\n1,1,4.0,1.5\n"),
            ("timestamp_1_000", "userId,movieId,rating,timestamp\n1,1,4.0,1_000\n"),
            ("timestamp_fullwidth", "userId,movieId,rating,timestamp\n1,1,4.0,\uff11\uff10\n"),
            ("timestamp_empty", "userId,movieId,rating,timestamp\n1,1,4.0,\n"),
            ("timestamp_negative", "userId,movieId,rating,timestamp\n1,1,4.0,-100\n"),
            ("missing_column", "userId,movieId,rating,timestamp\n1,1,4.0\n"),
            ("extra_column", "userId,movieId,rating,timestamp\n1,1,4.0,1000,extra\n"),
            ("empty_cell_userId", "userId,movieId,rating,timestamp\n,1,4.0,1000\n"),
            ("empty_cell_rating", "userId,movieId,rating,timestamp\n1,1,,1000\n"),
        ]

        for case_name, ratings_content in rating_cases:
            with self.subTest(case=f"ratings_{case_name}"):
                with tempfile.TemporaryDirectory() as tmp_dir:
                    dir_path = Path(tmp_dir)
                    (dir_path / "movies.csv").write_text(valid_movies, encoding="utf-8", newline="")
                    (dir_path / "ratings.csv").write_text(ratings_content, encoding="utf-8", newline="")
                    repo = MovieLensRepository(dir_path)
                    with self.assertRaises(InvalidDataError) as ctx:
                        repo.load()
                    self.assertIn("ratings.csv", str(ctx.exception))
                    self.assertIn("line", str(ctx.exception).lower())

        movie_cases = [
            ("movieId_1.5", "movieId,title,genres\n1.5,Movie,Action\n"),
            ("movieId_abc", "movieId,title,genres\nabc,Movie,Action\n"),
            ("movieId_1_0", "movieId,title,genres\n1_0,Movie,Action\n"),
            ("movieId_0", "movieId,title,genres\n0,Movie,Action\n"),
            ("movieId_negative", "movieId,title,genres\n-1,Movie,Action\n"),
            ("title_empty", "movieId,title,genres\n1,\"\",Action\n"),
            ("title_whitespace", "movieId,title,genres\n1,\"   \",Action\n"),
            ("missing_column", "movieId,title,genres\n1,Movie\n"),
            ("extra_column", "movieId,title,genres\n1,Movie,Action,extra\n"),
        ]

        for case_name, movies_content in movie_cases:
            with self.subTest(case=f"movies_{case_name}"):
                with tempfile.TemporaryDirectory() as tmp_dir:
                    dir_path = Path(tmp_dir)
                    (dir_path / "movies.csv").write_text(movies_content, encoding="utf-8", newline="")
                    (dir_path / "ratings.csv").write_text(valid_ratings, encoding="utf-8", newline="")
                    repo = MovieLensRepository(dir_path)
                    with self.assertRaises(InvalidDataError) as ctx:
                        repo.load()
                    self.assertIn("movies.csv", str(ctx.exception))
                    self.assertIn("line", str(ctx.exception).lower())

    def test_t6_unknown_movie_id_in_ratings_raises_invalid_data(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            dir_path = Path(tmp_dir)
            (dir_path / "movies.csv").write_text(
                "movieId,title,genres\n1,Movie One,Action\n", encoding="utf-8", newline=""
            )
            (dir_path / "ratings.csv").write_text(
                "userId,movieId,rating,timestamp\n1,999,4.0,1000\n", encoding="utf-8", newline=""
            )
            repo = MovieLensRepository(dir_path)
            with self.assertRaises(InvalidDataError) as ctx:
                repo.load()
            self.assertIn("999", str(ctx.exception))
            self.assertIn("ratings.csv", str(ctx.exception))

    def test_t7_duplicate_pairs_and_duplicate_movie_ids_raise_invalid_data(self) -> None:
        # Duplicate (userId, movieId) in ratings.csv
        with tempfile.TemporaryDirectory() as tmp_dir:
            dir_path = Path(tmp_dir)
            (dir_path / "movies.csv").write_text(
                "movieId,title,genres\n1,Movie One,Action\n", encoding="utf-8", newline=""
            )
            (dir_path / "ratings.csv").write_text(
                "userId,movieId,rating,timestamp\n"
                "1,1,4.0,1000\n"
                "1,1,5.0,2000\n",
                encoding="utf-8",
                newline="",
            )
            repo = MovieLensRepository(dir_path)
            with self.assertRaises(InvalidDataError) as ctx:
                repo.load()
            self.assertIn("Duplicate", str(ctx.exception))
            self.assertIn("ratings.csv", str(ctx.exception))

        # Duplicate movieId in movies.csv
        with tempfile.TemporaryDirectory() as tmp_dir:
            dir_path = Path(tmp_dir)
            (dir_path / "movies.csv").write_text(
                "movieId,title,genres\n"
                "1,Movie One,Action\n"
                "1,Movie Duplicate,Action\n",
                encoding="utf-8",
                newline="",
            )
            (dir_path / "ratings.csv").write_text(
                "userId,movieId,rating,timestamp\n1,1,4.0,1000\n", encoding="utf-8", newline=""
            )
            repo = MovieLensRepository(dir_path)
            with self.assertRaises(InvalidDataError) as ctx:
                repo.load()
            self.assertIn("Duplicate", str(ctx.exception))
            self.assertIn("movies.csv", str(ctx.exception))

    def test_t8_loads_successfully_without_tags_or_links(self) -> None:
        # Case 1: Directory contains only movies.csv and ratings.csv
        with tempfile.TemporaryDirectory() as tmp_dir:
            dir_path = Path(tmp_dir)
            (dir_path / "movies.csv").write_text(
                "movieId,title,genres\n1,Movie One,Action\n", encoding="utf-8", newline=""
            )
            (dir_path / "ratings.csv").write_text(
                "userId,movieId,rating,timestamp\n1,1,4.0,1000\n", encoding="utf-8", newline=""
            )
            self.assertEqual(len(list(dir_path.iterdir())), 2)
            repo = MovieLensRepository(dir_path)
            dataset = repo.load()
            self.assertEqual(len(dataset.movies), 1)
            self.assertEqual(len(dataset.users), 1)
            self.assertEqual(len(dataset.interactions), 1)

        # Case 2: Directory also contains corrupted tags.csv and links.csv, load still succeeds
        with tempfile.TemporaryDirectory() as tmp_dir:
            dir_path = Path(tmp_dir)
            (dir_path / "movies.csv").write_text(
                "movieId,title,genres\n1,Movie One,Action\n", encoding="utf-8", newline=""
            )
            (dir_path / "ratings.csv").write_text(
                "userId,movieId,rating,timestamp\n1,1,4.0,1000\n", encoding="utf-8", newline=""
            )
            (dir_path / "tags.csv").write_bytes(b"\x00\xffcorrupted garbage tags")
            (dir_path / "links.csv").write_text('malformed,unclosed"quote', encoding="utf-8")
            repo = MovieLensRepository(dir_path)
            dataset = repo.load()
            self.assertEqual(len(dataset.movies), 1)
            self.assertEqual(len(dataset.users), 1)
            self.assertEqual(len(dataset.interactions), 1)

    @unittest.skipUnless(
        (Path(__file__).resolve().parent.parent / "data" / "ml-latest-small").exists(),
        "MovieLens ml-latest-small dataset not found in data/ml-latest-small",
    )
    def test_t9_real_dataset_integration(self) -> None:
        real_data_dir = Path(__file__).resolve().parent.parent / "data" / "ml-latest-small"
        repo = MovieLensRepository(real_data_dir)
        dataset = repo.load()

        self.assertEqual(len(dataset.users), 610)
        self.assertEqual(len(dataset.movies), 9742)
        self.assertEqual(len(dataset.interactions), 100836)

        rated_item_ids = {event.item_id for event in dataset.interactions}
        self.assertEqual(len(rated_item_ids), 9724)
        self.assertEqual(len(dataset.movies) - len(rated_item_ids), 18)

        max_movie_id = max(movie.item_id for movie in dataset.movies)
        self.assertEqual(max_movie_id, 193609)

        expected_ratings = {0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0}
        actual_ratings = {event.rating for event in dataset.interactions}
        self.assertEqual(actual_ratings, expected_ratings)

        self.assertTrue(all(type(event.timestamp) is int for event in dataset.interactions))

        movie_11 = next((m for m in dataset.movies if m.item_id == 11), None)
        self.assertIsNotNone(movie_11)
        self.assertEqual(movie_11.title, "American President, The (1995)")

    def test_d1_ratings_header_only_produces_empty_interactions(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            dir_path = Path(tmp_dir)
            (dir_path / "movies.csv").write_text(
                "movieId,title,genres\n1,Movie One,Action\n2,Movie Two,Drama\n",
                encoding="utf-8",
                newline="",
            )
            (dir_path / "ratings.csv").write_text(
                "userId,movieId,rating,timestamp\n",
                encoding="utf-8",
                newline="",
            )
            repo = MovieLensRepository(dir_path)
            dataset = repo.load()
            self.assertEqual(len(dataset.users), 0)
            self.assertEqual(len(dataset.interactions), 0)
            self.assertEqual(len(dataset.movies), 2)

    def test_d2_rating_out_of_range_preserved(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            dir_path = Path(tmp_dir)
            (dir_path / "movies.csv").write_text(
                "movieId,title,genres\n1,Movie One,Action\n", encoding="utf-8", newline=""
            )
            (dir_path / "ratings.csv").write_text(
                "userId,movieId,rating,timestamp\n1,1,7.0,1000\n", encoding="utf-8", newline=""
            )
            repo = MovieLensRepository(dir_path)
            dataset = repo.load()
            self.assertEqual(len(dataset.interactions), 1)
            event = dataset.interactions[0]
            self.assertEqual(event.rating, 7.0)
            self.assertIs(type(event.rating), float)

    def test_d4_bom_header_and_unicode_decode_error_raise_invalid_data(self) -> None:
        # BOM header in movies.csv
        with tempfile.TemporaryDirectory() as tmp_dir:
            dir_path = Path(tmp_dir)
            (dir_path / "movies.csv").write_bytes(
                b"\xef\xbb\xbfmovieId,title,genres\n1,Movie One,Action\n"
            )
            (dir_path / "ratings.csv").write_text(
                "userId,movieId,rating,timestamp\n1,1,4.0,1000\n", encoding="utf-8", newline=""
            )
            repo = MovieLensRepository(dir_path)
            with self.assertRaises(InvalidDataError):
                repo.load()

        # Non UTF-8 bytes in ratings.csv
        with tempfile.TemporaryDirectory() as tmp_dir:
            dir_path = Path(tmp_dir)
            (dir_path / "movies.csv").write_text(
                "movieId,title,genres\n1,Movie One,Action\n", encoding="utf-8", newline=""
            )
            (dir_path / "ratings.csv").write_bytes(b"\xff\xfe\x00\x00ratings")
            repo = MovieLensRepository(dir_path)
            with self.assertRaises(InvalidDataError):
                repo.load()

    def test_d5_output_ordering_is_deterministic_and_sorted(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            dir_path = Path(tmp_dir)
            (dir_path / "movies.csv").write_text(
                "movieId,title,genres\n"
                "3,Movie Three,Drama\n"
                "1,Movie One,Action\n"
                "2,Movie Two,Comedy\n",
                encoding="utf-8",
                newline="",
            )
            (dir_path / "ratings.csv").write_text(
                "userId,movieId,rating,timestamp\n"
                "2,3,4.0,2000\n"
                "1,2,5.0,1000\n"
                "2,1,3.0,2000\n"
                "1,1,4.0,1000\n",
                encoding="utf-8",
                newline="",
            )
            repo = MovieLensRepository(dir_path)
            dataset = repo.load()

            # Movies sorted by item_id ascending
            self.assertEqual([m.item_id for m in dataset.movies], [1, 2, 3])
            # Users sorted by user_id ascending
            self.assertEqual([u.user_id for u in dataset.users], [1, 2])
            # Interactions sorted by (user_id, item_id) ascending
            pairs = [(e.user_id, e.item_id) for e in dataset.interactions]
            self.assertEqual(pairs, [(1, 1), (1, 2), (2, 1), (2, 3)])

    def test_csv_field_exceeding_size_limit_raises_invalid_data(self) -> None:
        # Long field in movies.csv (> 131072 chars)
        with tempfile.TemporaryDirectory() as tmp_dir:
            dir_path = Path(tmp_dir)
            long_field = "A" * 131073
            (dir_path / "movies.csv").write_text(
                f"movieId,title,genres\n1,{long_field},Action\n", encoding="utf-8", newline=""
            )
            (dir_path / "ratings.csv").write_text(
                "userId,movieId,rating,timestamp\n1,1,4.0,1000\n", encoding="utf-8", newline=""
            )
            repo = MovieLensRepository(dir_path)
            with self.assertRaises(InvalidDataError) as ctx:
                repo.load()
            self.assertIn("movies.csv", str(ctx.exception))

        # Long field in ratings.csv (> 131072 chars)
        with tempfile.TemporaryDirectory() as tmp_dir:
            dir_path = Path(tmp_dir)
            (dir_path / "movies.csv").write_text(
                "movieId,title,genres\n1,Movie,Action\n", encoding="utf-8", newline=""
            )
            long_rating = "1" * 131073
            (dir_path / "ratings.csv").write_text(
                f"userId,movieId,rating,timestamp\n1,1,{long_rating},1000\n", encoding="utf-8", newline=""
            )
            repo = MovieLensRepository(dir_path)
            with self.assertRaises(InvalidDataError) as ctx:
                repo.load()
            self.assertIn("ratings.csv", str(ctx.exception))


class SplitterTests(unittest.TestCase):
    def test_t11_invalid_fractions_raise_invalid_request(self) -> None:
        base = tiny_dataset()
        bad_single_fractions = [-0.1, float("nan"), float("inf"), True, "0.1"]

        for bad in bad_single_fractions:
            with self.subTest(case=f"val_{bad}"):
                with self.assertRaises(InvalidRequestError):
                    split_interactions(base, validation_fraction=bad)
            with self.subTest(case=f"test_{bad}"):
                with self.assertRaises(InvalidRequestError):
                    split_interactions(base, test_fraction=bad)

        bad_pairs = [(0.5, 0.5), (0.6, 0.5), (0.7, 0.3)]
        for vf, tf in bad_pairs:
            with self.subTest(case=f"pair_{vf}_{tf}"):
                with self.assertRaises(InvalidRequestError):
                    split_interactions(base, validation_fraction=vf, test_fraction=tf)
        
    def test_t12_invalid_seeds_raise_invalid_request(self) -> None:
        base = tiny_dataset()
        bad_seeds = [42.0, "42", None, True]

        for bad in bad_seeds:
            with self.subTest(case=f"seed_{bad}"):
                with self.assertRaises(InvalidRequestError):
                    split_interactions(base, random_seed=bad)
    
    def test_t13_invalid_dataset_raises_invalid_data(self) -> None:
        base = tiny_dataset()
        empty_dataset = base.with_interactions(())

        with self.assertRaises(InvalidDataError):
            split_interactions(empty_dataset)
        with self.assertRaises(InvalidDataError):
            split_interactions("not a dataset")
    
    def test_t14_catalogs_are_preserved_across_all_partitions(self) -> None:
        base = tiny_dataset() 
        splits = split_interactions(base)
        for part in (splits.train, splits.validation, splits.test):
            self.assertEqual(part.users, base.users)
            self.assertEqual(part.movies, base.movies)
            self.assertIn(User(3), part.users)
    
    def test_t15_custom_fractions(self) -> None:
        data_10 = InteractionDataset(
            users=(User(1),),
            movies=tuple(Movie(i, f"Movie {i}") for i in range(1, 11)),
            interactions=tuple(Interaction(1, i, 4.0) for i in range(1, 11)),
        )
        # 1. (0.0, 0.2) -> train=8, val=0, test=2
        s1 = split_interactions(data_10, validation_fraction=0.0, test_fraction=0.2)
        self.assertEqual(
            [len(s1.train.interactions), len(s1.validation.interactions), len(s1.test.interactions)],
            [8, 0, 2],
        )
        
        s2 = split_interactions(data_10, validation_fraction=0.5, test_fraction=0.4)
        self.assertEqual(
            [len(s2.train.interactions), len(s2.validation.interactions), len(s2.test.interactions)],
            [1, 5, 4],
        )

        s3 = split_interactions(data_10, validation_fraction=0.0, test_fraction=0.0)
        self.assertEqual(
            [len(s3.train.interactions), len(s3.validation.interactions), len(s3.test.interactions)],
            [10, 0, 0],
        )

    def test_t16_users_with_holdout_retain_at_least_one_train_interaction(self) -> None:
        data = InteractionDataset(
            users=(User(1), User(2), User(3)),
            movies=tuple(Movie(i, f"Movie {i}") for i in range(1, 25)),
            interactions=(
                tuple(Interaction(1, i, 4.0) for i in range(1, 21))  # n=20 -> val=2, test=2, train=16
                + tuple(Interaction(2, i, 3.5) for i in range(1, 6))   
                + (Interaction(3, 1, 5.0),)                          
            ),
        )
        splits = split_interactions(data)
        train_user_counts = {u.user_id: 0 for u in data.users}
        for event in splits.train.interactions:
            train_user_counts[event.user_id] += 1

        for part in (splits.validation, splits.test):
            for event in part.interactions:
                self.assertGreaterEqual(train_user_counts[event.user_id], 1)

    def test_t17_golden_single_rng_vs_per_user_rng(self) -> None:
        def _expected_by_contract(
            data: InteractionDataset,
            vf: float = 0.1,
            tf: float = 0.1,
            seed: int = 42,
        ) -> tuple[set[tuple[int, int]], set[tuple[int, int]], set[tuple[int, int]]]:
            rng = random.Random(seed)
            by_user: dict[int, list[Interaction]] = {}

            for ev in data.interactions:
                by_user.setdefault(ev.user_id, []).append(ev)
            tr, va, te = [], [], []
            for uid in sorted(by_user.keys()):
                events = sorted(by_user[uid], key=lambda x: x.item_id)
                rng.shuffle(events)
                n = len(events)
                nv = math.floor(n * vf)
                nt = math.floor(n * tf)
                va.extend((e.user_id, e.item_id) for e in events[:nv])
                te.extend((e.user_id, e.item_id) for e in events[nv : nv + nt])
                tr.extend((e.user_id, e.item_id) for e in events[nv + nt :])

            return set(tr), set(va), set(te)

        def _expected_per_user_rng(
            data: InteractionDataset,
            vf: float = 0.1,
            tf: float = 0.1,
            seed: int = 42,
        ) -> tuple[set[tuple[int, int]], set[tuple[int, int]], set[tuple[int, int]]]:
            by_user: dict[int, list[Interaction]] = {}
            for ev in data.interactions:
                by_user.setdefault(ev.user_id, []).append(ev)
            tr, va, te = [], [], []
            for uid in sorted(by_user.keys()):
                rng = random.Random(seed)
                events = sorted(by_user[uid], key=lambda x: x.item_id)
                rng.shuffle(events)
                n = len(events)
                nv = math.floor(n * vf)
                nt = math.floor(n * tf)
                va.extend((e.user_id, e.item_id) for e in events[:nv])
                te.extend((e.user_id, e.item_id) for e in events[nv : nv + nt])
                tr.extend((e.user_id, e.item_id) for e in events[nv + nt :])

            return set(tr), set(va), set(te)

        users = tuple(User(uid) for uid in (1, 2, 3))
        movies = tuple(Movie(mid, f"Movie {mid}") for mid in range(1, 25))
        interactions = tuple(
            Interaction(uid, mid, 4.0)
            for uid in (1, 2, 3)
            for mid in range(1, 25)
        )
        data = InteractionDataset(users=users, movies=movies, interactions=interactions)

        expected_contract = _expected_by_contract(data)
        expected_per_user = _expected_per_user_rng(data)

        self.assertNotEqual(expected_contract, expected_per_user)

        splits = split_interactions(data)
        actual_train = {(e.user_id, e.item_id) for e in splits.train.interactions}
        actual_val = {(e.user_id, e.item_id) for e in splits.validation.interactions}
        actual_test = {(e.user_id, e.item_id) for e in splits.test.interactions}

        self.assertEqual((actual_train, actual_val, actual_test), expected_contract)

    def test_t18_different_seeds_produce_different_splits(self) -> None:
        users = tuple(User(uid) for uid in (1, 2))
        movies = tuple(Movie(mid, f"Movie {mid}") for mid in range(1, 26))
        interactions = tuple(
            Interaction(uid, mid, 4.0)
            for uid in (1, 2)
            for mid in range(1, 26)
        )
        self.assertGreaterEqual(len(interactions), 50)
        data = InteractionDataset(users=users, movies=movies, interactions=interactions)
        original_interactions = data.interactions

        splits_42 = split_interactions(data, random_seed=42)
        splits_7 = split_interactions(data, random_seed=7)

        val_42 = {(e.user_id, e.item_id) for e in splits_42.validation.interactions}
        val_7 = {(e.user_id, e.item_id) for e in splits_7.validation.interactions}
        test_42 = {(e.user_id, e.item_id) for e in splits_42.test.interactions}
        test_7 = {(e.user_id, e.item_id) for e in splits_7.test.interactions}

        self.assertNotEqual((val_42, test_42), (val_7, test_7))
        self.assertEqual(data.interactions, original_interactions)

    @unittest.skipUnless(
        (Path(__file__).resolve().parent.parent / "data" / "ml-latest-small").exists(),
        "MovieLens ml-latest-small dataset not found in data/ml-latest-small",
    )
    def test_t19_real_dataset_split_integration(self) -> None:
        real_data_dir = Path(__file__).resolve().parent.parent / "data" / "ml-latest-small"
        repo = MovieLensRepository(real_data_dir)
        dataset = repo.load()

        splits = split_interactions(dataset)

        self.assertEqual(len(splits.train.interactions), 81200)
        self.assertEqual(len(splits.validation.interactions), 9818)
        self.assertEqual(len(splits.test.interactions), 9818)

        train_pairs = {(e.user_id, e.item_id) for e in splits.train.interactions}
        val_pairs = {(e.user_id, e.item_id) for e in splits.validation.interactions}
        test_pairs = {(e.user_id, e.item_id) for e in splits.test.interactions}

        self.assertEqual(len(train_pairs & val_pairs), 0)
        self.assertEqual(len(train_pairs & test_pairs), 0)
        self.assertEqual(len(val_pairs & test_pairs), 0)

        all_pairs = {(e.user_id, e.item_id) for e in dataset.interactions}
        self.assertEqual(train_pairs | val_pairs | test_pairs, all_pairs)

        train_user_ids = {e.user_id for e in splits.train.interactions}
        all_user_ids = {e.user_id for e in dataset.interactions}
        self.assertEqual(train_user_ids, all_user_ids)
