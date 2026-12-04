from pathlib import Path
from dataclasses import dataclass
from cinerec.data.dataset import InteractionDataset, DatasetSplits
from cinerec.data.repository import DataRepository

@dataclass(frozen=True, slots=True)
class MovieMetadata:
    item_id: int
    genres: tuple[str, ...]

def create_repository(data_dir: Path, *, dataset_format: str = "auto") -> DataRepository: ...

class RepositoryMetadataAdditions:
    def load_movie_metadata(self) -> dict[int, MovieMetadata]: ...

def split_interactions_by_time(
    dataset: InteractionDataset, *, train_end: int, validation_end: int,
) -> DatasetSplits: ...

def compute_temporal_cutoffs(
    dataset: InteractionDataset, *, train_ratio: float = 0.8, validation_ratio: float = 0.1,
) -> tuple[int, int]: ...
