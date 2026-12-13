from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path
from cinerec.data.dataset import DatasetSplits, InteractionDataset
from cinerec.data.repository import DataRepository

@dataclass(frozen=True, slots=True)
class MovieMetadata:
    item_id: int
    genres: tuple[str, ...]

    @classmethod
    def from_raw(cls, item_id: int, raw_genres: str) -> "MovieMetadata": ...

class RepositoryMetadataAdditions:
    def load_movie_metadata(self) -> dict[int, MovieMetadata]: ...

class BaseMovieLensRepository(DataRepository, ABC):
    data_dir: Path
    def __init__(self, data_dir: Path) -> None: ...
    @property
    @abstractmethod
    def movies_filename(self) -> str: ...
    @property
    @abstractmethod
    def ratings_filename(self) -> str: ...
    @abstractmethod
    def iter_movie_rows(self, movies_path: Path) -> list[tuple[int, str, str, str]]: ...
    @abstractmethod
    def iter_rating_rows(self, ratings_path: Path) -> list[tuple[int, str, str, str, str]]: ...
    def validate_data_dir(self) -> None: ...
    def load(self) -> InteractionDataset: ...
    def load_movie_metadata(self) -> dict[int, MovieMetadata]: ...

class MovieLensRepository(BaseMovieLensRepository): ...

class MovieLens1MRepository(BaseMovieLensRepository): ...

def create_repository(data_dir: Path, *, dataset_format: str = "auto") -> DataRepository: ...

class DataSplitter(ABC):
    @property
    @abstractmethod
    def policy_name(self) -> str: ...
    @abstractmethod
    def params_dict(self) -> dict[str, int | float | str]: ...
    @abstractmethod
    def split(self, dataset: InteractionDataset) -> DatasetSplits: ...

class StratifiedSplitter(DataSplitter):
    def __init__(
        self,
        validation_fraction: float = 0.1,
        test_fraction: float = 0.1,
        random_seed: int = 42,
    ) -> None: ...

class RatioSplitter(DataSplitter):
    def __init__(
        self,
        validation_fraction: float = 0.1,
        test_fraction: float = 0.1,
        random_seed: int = 42,
    ) -> None: ...

class GlobalTemporalSplitter(DataSplitter):
    def __init__(self, train_end: int, validation_end: int) -> None: ...
    @classmethod
    def from_quantiles(
        cls,
        dataset: InteractionDataset,
        *,
        train_ratio: float = 0.8,
        validation_ratio: float = 0.1,
    ) -> "GlobalTemporalSplitter": ...

class SplitterFactory:
    def __init__(self) -> None: ...
    def create(self, policy_name: str, **kwargs: object) -> DataSplitter: ...

def split_interactions_by_time(
    dataset: InteractionDataset, *, train_end: int, validation_end: int,
) -> DatasetSplits: ...

def compute_temporal_cutoffs(
    dataset: InteractionDataset, *, train_ratio: float = 0.8, validation_ratio: float = 0.1,
) -> tuple[int, int]: ...
