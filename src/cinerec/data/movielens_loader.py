from pathlib import Path

from cinerec.data.dataset import InteractionDataset
from cinerec.data.repository import DataRepository


class MovieLensRepository(DataRepository):
    """Member A loads MovieLens CSV ratings.csv and movies.csv from data_dir."""

    def __init__(self, data_dir: Path) -> None:
        self.data_dir = Path(data_dir)

    def load(self) -> InteractionDataset:
        raise NotImplementedError("A: implement MovieLens CSV loading")

