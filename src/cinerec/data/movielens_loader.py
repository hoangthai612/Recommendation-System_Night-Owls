import csv
import math
import re
from pathlib import Path

from cinerec.data.dataset import InteractionDataset
from cinerec.data.repository import DataRepository
from cinerec.entities import Interaction, Movie, User
from cinerec.exceptions import InvalidDataError

_INTEGER_PATTERN = re.compile(r"[0-9]+")
_RATING_PATTERN = re.compile(r"[0-9]+(\.[0-9]+)?")


def _parse_int(
    value: str, field_name: str, file_name: str, line_num: int, *, allow_zero: bool = False
) -> int:
    if not _INTEGER_PATTERN.fullmatch(value):
        raise InvalidDataError(
            f"Invalid {field_name} '{value}' in '{file_name}' at line {line_num}: must match [0-9]+"
        )
    parsed = int(value)
    if not allow_zero and parsed <= 0:
        raise InvalidDataError(
            f"{field_name} must be a positive integer in '{file_name}' at line {line_num}: {parsed}"
        )
    return parsed


def _parse_rating(value: str, file_name: str, line_num: int) -> float:
    if not _RATING_PATTERN.fullmatch(value):
        raise InvalidDataError(
            f"Invalid rating '{value}' in '{file_name}' at line {line_num}: must match [0-9]+(\\.[0-9]+)?"
        )
    val = float(value)
    if not math.isfinite(val) or val <= 0:
        raise InvalidDataError(
            f"Rating must be a finite positive number in '{file_name}' at line {line_num}: {val}"
        )
    return val


class MovieLensRepository(DataRepository):
    """Repository for loading MovieLens datasets from a directory.

    Reads 'movies.csv' (movieId, title, genres) and 'ratings.csv'
    (userId, movieId, rating, timestamp) using UTF-8 encoding.
    Maps:
        userId -> user_id (int)
        movieId -> item_id (int)
        rating -> rating (float)
        timestamp -> timestamp (int)

    Ignores genres and unused files like tags.csv or links.csv.
    Raises InvalidDataError on missing files, malformed headers or rows,
    type conversion failures, unknown movie references, or duplicate IDs/pairs.
    """

    def __init__(self, data_dir: Path) -> None:
        self.data_dir = Path(data_dir)

    def _load_movies(self, movies_path: Path) -> dict[int, Movie]:
        if not movies_path.is_file():
            raise InvalidDataError(f"Missing required file 'movies.csv' in '{self.data_dir}'")

        expected_header = ["movieId", "title", "genres"]
        movie_catalog: dict[int, Movie] = {}

        try:
            with movies_path.open("r", encoding="utf-8", newline="") as f:
                reader = csv.DictReader(f)
                if reader.fieldnames is None or reader.fieldnames != expected_header:
                    raise InvalidDataError(
                        f"Invalid or missing header in 'movies.csv'. Expected {expected_header}, got {reader.fieldnames}"
                    )
                for row in reader:
                    line_num = reader.line_num
                    if None in row or any(v is None for v in row.values()):
                        raise InvalidDataError(
                            f"Malformed row with extra or missing columns in 'movies.csv' at line {line_num}"
                        )
                    raw_id = row["movieId"]
                    if not raw_id.strip():
                        raise InvalidDataError(f"Empty movieId in 'movies.csv' at line {line_num}")
                    item_id = _parse_int(raw_id, "movieId", "movies.csv", line_num)

                    title = row["title"]
                    if not isinstance(title, str) or not title.strip():
                        raise InvalidDataError(
                            f"Empty or whitespace title in 'movies.csv' at line {line_num}"
                        )

                    if item_id in movie_catalog:
                        raise InvalidDataError(
                            f"Duplicate movieId {item_id} in 'movies.csv' at line {line_num}"
                        )
                    movie_catalog[item_id] = Movie(item_id, title)
        except csv.Error as exc:
            raise InvalidDataError(f"CSV error reading 'movies.csv': {exc}") from exc
        except UnicodeDecodeError as exc:
            raise InvalidDataError(f"Encoding error reading 'movies.csv': {exc}") from exc
        except FileNotFoundError as exc:
            raise InvalidDataError(f"File not found 'movies.csv' in '{self.data_dir}'") from exc

        return movie_catalog

    def _load_ratings(
        self, ratings_path: Path, movie_catalog: dict[int, Movie]
    ) -> tuple[set[int], list[Interaction]]:
        if not ratings_path.is_file():
            raise InvalidDataError(f"Missing required file 'ratings.csv' in '{self.data_dir}'")

        expected_header = ["userId", "movieId", "rating", "timestamp"]
        seen_user_ids: set[int] = set()
        seen_pairs: set[tuple[int, int]] = set()
        interactions: list[Interaction] = []

        try:
            with ratings_path.open("r", encoding="utf-8", newline="") as f:
                reader = csv.DictReader(f)
                if reader.fieldnames is None or reader.fieldnames != expected_header:
                    raise InvalidDataError(
                        f"Invalid or missing header in 'ratings.csv'. Expected {expected_header}, got {reader.fieldnames}"
                    )
                for row in reader:
                    line_num = reader.line_num
                    if None in row or any(v is None for v in row.values()):
                        raise InvalidDataError(
                            f"Malformed row with extra or missing columns in 'ratings.csv' at line {line_num}"
                        )
                    raw_user_id = row["userId"]
                    raw_movie_id = row["movieId"]
                    raw_rating = row["rating"]
                    raw_timestamp = row["timestamp"]

                    if (
                        not raw_user_id.strip()
                        or not raw_movie_id.strip()
                        or not raw_rating.strip()
                        or not raw_timestamp.strip()
                    ):
                        raise InvalidDataError(f"Empty cell in 'ratings.csv' at line {line_num}")

                    user_id = _parse_int(raw_user_id, "userId", "ratings.csv", line_num)
                    item_id = _parse_int(raw_movie_id, "movieId", "ratings.csv", line_num)
                    rating = _parse_rating(raw_rating, "ratings.csv", line_num)
                    timestamp = _parse_int(
                        raw_timestamp, "timestamp", "ratings.csv", line_num, allow_zero=True
                    )

                    if item_id not in movie_catalog:
                        raise InvalidDataError(
                            f"Unknown movieId {item_id} in 'ratings.csv' at line {line_num} not found in 'movies.csv'"
                        )

                    pair = (user_id, item_id)
                    if pair in seen_pairs:
                        raise InvalidDataError(
                            f"Duplicate user/movie pair ({user_id}, {item_id}) in 'ratings.csv' at line {line_num}"
                        )
                    seen_pairs.add(pair)
                    seen_user_ids.add(user_id)
                    interactions.append(Interaction(user_id, item_id, rating, timestamp))
        except csv.Error as exc:
            raise InvalidDataError(f"CSV error reading 'ratings.csv': {exc}") from exc
        except UnicodeDecodeError as exc:
            raise InvalidDataError(f"Encoding error reading 'ratings.csv': {exc}") from exc
        except FileNotFoundError as exc:
            raise InvalidDataError(f"File not found 'ratings.csv' in '{self.data_dir}'") from exc

        return seen_user_ids, interactions

    def load(self) -> InteractionDataset:
        """Load MovieLens ratings.csv and movies.csv into an InteractionDataset.

        Reads movies.csv (movieId, title, genres) and ratings.csv (userId, movieId, rating, timestamp)
        from self.data_dir using UTF-8 encoding. Maps columns:
            userId -> user_id (int)
            movieId -> item_id (int)
            rating -> rating (float)
            timestamp -> timestamp (int)

        Raises InvalidDataError if:
            - data_dir does not exist or is not a directory.
            - ratings.csv or movies.csv is missing.
            - File headers do not match expected fieldnames or file is empty.
            - Rows have extra or missing columns, empty cells, or invalid types.
            - movieId or userId is not a positive integer.
            - rating is not a finite positive float.
            - timestamp is not a nonnegative integer.
            - An interaction references a movieId not found in movies.csv.
            - Duplicate movieIds appear in movies.csv or duplicate (userId, movieId) in ratings.csv.
            - UTF-8 decoding fails.
            - CSV formatting or field limit errors occur.

        Returns:
            InteractionDataset with sorted users, sorted movies, and sorted interactions.
        """
        if not self.data_dir.exists() or not self.data_dir.is_dir():
            raise InvalidDataError(
                f"Data directory '{self.data_dir}' does not exist or is not a directory"
            )

        movies_path = self.data_dir / "movies.csv"
        ratings_path = self.data_dir / "ratings.csv"

        movie_catalog = self._load_movies(movies_path)
        seen_user_ids, interactions_list = self._load_ratings(ratings_path, movie_catalog)

        users = tuple(User(uid) for uid in sorted(seen_user_ids))
        movies = tuple(movie_catalog[mid] for mid in sorted(movie_catalog.keys()))
        interactions = tuple(
            sorted(interactions_list, key=lambda event: (event.user_id, event.item_id))
        )

        return InteractionDataset(users=users, movies=movies, interactions=interactions)


