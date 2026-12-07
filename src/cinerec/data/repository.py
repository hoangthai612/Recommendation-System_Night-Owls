from abc import ABC, abstractmethod
from pathlib import Path
from cinerec.data.dataset import InteractionDataset
from cinerec.entities import Interaction, Movie, MovieMetadata, User
from cinerec.exceptions import InvalidDataError
import math

def _parse_int(value, field_name, file_name, line_num, *, allow_zero: bool = False) -> int:
    if not value or not value.isascii() or not value.isdigit():
        raise InvalidDataError(f"Invalid {field_name} '{value}' in '{file_name}' at line {line_num}")
    parsed = int(value)
    if not allow_zero and parsed <= 0:
        raise InvalidDataError(f"{field_name} must be a positive integer in '{file_name}' at line {line_num}: {parsed}")

    return parsed

def _parse_rating(value, file_name, line_num) -> float:
    parts = value.split(".")
    if len(parts) not in (1, 2):
        raise InvalidDataError(f"Invalid rating format in '{file_name}' at line {line_num}: {value}")
    
    for p in parts:
        if not p or not p.isascii() or not p.isdigit():
            raise InvalidDataError(f"Invalid rating format in '{file_name}' at line {line_num}: {value}")
    val = float(value)
    if not math.isfinite(val) or val <= 0:
        raise InvalidDataError(f"Rating must be a finite positive number in '{file_name}' at line {line_num}: {val}")
    
    return val

class DataRepository(ABC):
    """Source of an unsplit catalog and interaction dataset."""

    @abstractmethod
    def load(self) -> InteractionDataset:
        """Load and validate data or raise InvalidDataError."""

    @abstractmethod 
    def load_movie_metadata(self) -> dict[int, MovieMetadata]:
        """Load movie metadata""" 

class BaseMovieLensRepository(DataRepository):
    def __init__(self, data_dir: Path) -> None:
        self.data_dir = Path(data_dir)

    @property
    @abstractmethod
    def movies_filename(self) -> str:
        """return movies filename"""

    @property
    @abstractmethod
    def ratings_filename(self) -> str:
        """return ratings filename"""

    @abstractmethod
    def iter_movie_rows(self, movies_path: Path):
        """iterate movie rows"""

    @abstractmethod
    def iter_rating_rows(self, ratings_path: Path):
        """iterate rating rows"""

    def validate_data_dir(self) -> None:
        if not self.data_dir.exists() or not self.data_dir.is_dir():
            raise InvalidDataError(f"Data directory '{self.data_dir}' does not exist or is not a directory")

    def _load_movies(self):
        movies_path = self.data_dir / self.movies_filename
        if not movies_path.is_file():
            raise InvalidDataError(f"Missing required file '{self.movies_filename}' in '{self.data_dir}'")

        movie_catalog = {}
        metadata_by_id = {}
        for line_num, raw_id, title, raw_genres in self.iter_movie_rows(movies_path):
            if not raw_id.strip():
                raise InvalidDataError(f"Empty movieId in '{self.movies_filename}' at line {line_num}")

            item_id = _parse_int(raw_id, "movieId", self.movies_filename, line_num)
            if not isinstance(title, str) or not title.strip():
                raise InvalidDataError(f"Empty or whitespace title in '{self.movies_filename}' at line {line_num}")

            if item_id in movie_catalog:
                raise InvalidDataError(f"Duplicate movieId {item_id} in '{self.movies_filename}' at line {line_num}")

            movie_catalog[item_id] = Movie(item_id, title)
            metadata_by_id[item_id] = MovieMetadata.from_raw(item_id, raw_genres)

        return movie_catalog, metadata_by_id

    def _load_ratings(self, movie_catalog):
        ratings_path = self.data_dir / self.ratings_filename
        if not ratings_path.is_file():
            raise InvalidDataError(f"Missing required file '{self.ratings_filename}' in '{self.data_dir}'")

        seen_user_ids = set()
        seen_pairs = set()
        interactions = []
        for line_num, raw_uid, raw_mid, raw_rating, raw_ts in self.iter_rating_rows(ratings_path):
            if not raw_uid.strip() or not raw_mid.strip() or not raw_rating.strip() or not raw_ts.strip():
                raise InvalidDataError(f"Empty cell in '{self.ratings_filename}' at line {line_num}")

            user_id = _parse_int(raw_uid, "userId", self.ratings_filename, line_num)
            item_id = _parse_int(raw_mid, "movieId", self.ratings_filename, line_num)
            rating = _parse_rating(raw_rating, self.ratings_filename, line_num)
            timestamp = _parse_int(raw_ts, "timestamp", self.ratings_filename, line_num, allow_zero=True)
            if item_id not in movie_catalog:
                raise InvalidDataError(f"Unknown movieId {item_id} in '{self.ratings_filename}' at line {line_num} not found in '{self.movies_filename}'")

            pair = (user_id, item_id)
            if pair in seen_pairs:
                raise InvalidDataError(f"Duplicate user/movie pair ({user_id}, {item_id}) in '{self.ratings_filename}' at line {line_num}")
            seen_pairs.add(pair)
            seen_user_ids.add(user_id)
            interactions.append(Interaction(user_id, item_id, rating, timestamp))

        return seen_user_ids, interactions

    def load(self) -> InteractionDataset:
        self.validate_data_dir()
        movie_catalog, _ = self._load_movies()

        seen_user_ids, interactions_list = self._load_ratings(movie_catalog)
        users = tuple(User(uid) for uid in sorted(seen_user_ids))
        movies = tuple(movie_catalog[mid] for mid in sorted(movie_catalog.keys()))
        interactions = tuple(sorted(interactions_list, key = lambda event: (event.user_id, event.item_id)))

        return InteractionDataset(users=users, movies=movies, interactions=interactions)

    def load_movie_metadata(self) -> dict[int, MovieMetadata]:
        self.validate_data_dir()
        _, metadata_by_id = self._load_movies()
        return metadata_by_id