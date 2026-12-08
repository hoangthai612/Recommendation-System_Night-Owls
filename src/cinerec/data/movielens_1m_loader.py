from pathlib import Path
from cinerec.data.repository import BaseMovieLensRepository
from cinerec.exceptions import InvalidDataError

class MovieLens1MRepository(BaseMovieLensRepository):
    @property
    def movies_filename(self) -> str:
        return "movies.dat"

    @property
    def ratings_filename(self) -> str:
        return "ratings.dat"

    def iter_movie_rows(self, movies_path):
        rows = []
        try:
            with movies_path.open("r", encoding="latin-1") as f:
                for line_num, line in enumerate(f, start=1):
                    if not line.strip("\r\n"):
                        raise InvalidDataError(f"Empty line in 'movies.dat' at line {line_num}")
                    parts = line.strip("\r\n").split("::")
                    if len(parts) != 3:
                        raise InvalidDataError(f"Wrong row with {len(parts)} columns in 'movies.dat' at line {line_num}")
                    rows.append((line_num, parts[0], parts[1], parts[2]))
        except UnicodeDecodeError as exc:
            raise InvalidDataError(f"Encoding error reading 'movies.dat': {exc}") from exc

        return rows

    def iter_rating_rows(self, ratings_path):
        rows = []
        try:
            with ratings_path.open("r", encoding="latin-1") as f:
                for line_num, line in enumerate(f, start=1):
                    if not line.strip("\r\n"):
                        raise InvalidDataError(f"Empty line in 'ratings.dat' at line {line_num}")
                    parts = line.strip("\r\n").split("::")
                    if len(parts) != 4:
                        raise InvalidDataError(f"Wrong row with {len(parts)} columns in 'ratings.dat' at line {line_num}")
                    rows.append((line_num, parts[0], parts[1], parts[2], parts[3]))
        except UnicodeDecodeError as exc:
            raise InvalidDataError(f"Encoding error reading 'ratings.dat': {exc}") from exc
            
        return rows