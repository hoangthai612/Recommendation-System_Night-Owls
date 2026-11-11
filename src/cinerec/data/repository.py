from abc import ABC, abstractmethod

from cinerec.data.dataset import InteractionDataset


class DataRepository(ABC):
    """Source of an unsplit catalog and interaction dataset."""

    @abstractmethod
    def load(self) -> InteractionDataset:
        """Load and validate data or raise InvalidDataError."""

