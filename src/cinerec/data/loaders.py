from pathlib import Path

from cinerec.data.movielens_1m_loader import MovieLens1MRepository
from cinerec.data.movielens_loader import MovieLensRepository
from cinerec.data.repository import DataRepository
from cinerec.exceptions import InvalidDataError, InvalidRequestError


def create_repository(data_dir: Path, *, dataset_format: str = "auto") -> DataRepository:
    if type(dataset_format) is not str or dataset_format not in ("auto", "ml-latest-small", "ml-1m"):
        raise InvalidRequestError(f"Unsupported dataset_format '{dataset_format}'")

    try:
        path = Path(data_dir)
    except TypeError as exc:
        raise InvalidRequestError(f"data_dir must be a valid path, got {type(data_dir).__name__}") from exc

    if dataset_format == "ml-latest-small":
        return MovieLensRepository(path)
    if dataset_format == "ml-1m":
        return MovieLens1MRepository(path)

    if not path.exists() or not path.is_dir():
        raise FileNotFoundError(f"Data directory '{path}' does not exist or is not a directory")

    has_csv = (path / "movies.csv").is_file() and (path / "ratings.csv").is_file()
    has_dat = (path / "movies.dat").is_file() and (path / "ratings.dat").is_file()

    if has_csv and has_dat:
        raise InvalidDataError(f"Dataset directory '{path}'has both CSV and DAT files")
    if has_csv:
        return MovieLensRepository(path)
    if has_dat:
        return MovieLens1MRepository(path)

    raise FileNotFoundError(f"Missing required MovieLens files in '{path}'")
