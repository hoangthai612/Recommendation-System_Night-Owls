import csv
from pathlib import Path
from cinerec.data.repository import BaseMovieLensRepository
from cinerec.exceptions import InvalidDataError

class MovieLensRepository(BaseMovieLensRepository):
    @property
    def movies_filename(self) -> str:
        return "movies.csv"

    @property
    def ratings_filename(self) -> str:
        return "ratings.csv"

    def iter_movie_rows(self, movies_path):
        expected_header = ["movieId", "title", "genres"]
        rows = []
        try:
            with movies_path.open("r", encoding="utf-8", newline="") as f:
                reader = csv.DictReader(f)
                if reader.fieldnames is None or reader.fieldnames != expected_header:
                    raise InvalidDataError(f"Invalid header in 'movies.csv'. Expected {expected_header}")
                    
                for row in reader:
                    line_num = reader.line_num
                    if None in row or any(v is None for v in row.values()):
                        raise InvalidDataError(f"Row with extra or missing columns in 'movies.csv' at line {line_num}")
                    rows.append((line_num, row["movieId"], row["title"], row["genres"]))
        except csv.Error as exc:
            raise InvalidDataError(f"CSV error reading 'movies.csv': {exc}") from exc
        except UnicodeDecodeError as exc:
            raise InvalidDataError(f"Encoding error reading 'movies.csv': {exc}") from exc

        return rows

    def iter_rating_rows(self, ratings_path):
        expected_header = ["userId", "movieId", "rating", "timestamp"]
        rows = []
        try:
            with ratings_path.open("r", encoding="utf-8", newline="") as f:
                reader = csv.DictReader(f)
                if reader.fieldnames is None or reader.fieldnames != expected_header:
                    raise InvalidDataError(f"Invalid header in 'ratings.csv'. Expected {expected_header}")
                    
                for row in reader:
                    line_num = reader.line_num
                    if None in row or any(v is None for v in row.values()):
                        raise InvalidDataError(f"Row with extra or missing columns in 'ratings.csv' at line {line_num}")
                    rows.append((line_num, row["userId"], row["movieId"], 
                                 row["rating"], row["timestamp"]))

        except csv.Error as exc:
            raise InvalidDataError(f"CSV error reading 'ratings.csv': {exc}") from exc
        except UnicodeDecodeError as exc:
            raise InvalidDataError(f"Encoding error reading 'ratings.csv': {exc}") from exc

        return rows




