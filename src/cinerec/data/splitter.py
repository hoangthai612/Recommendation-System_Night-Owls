import math
import random
from cinerec.data.dataset import DatasetSplits, InteractionDataset
from cinerec.entities import Interaction
from cinerec.exceptions import InvalidDataError, InvalidRequestError
from abc import ABC, abstractmethod

def _validate_fractions(validation_fraction: float, test_fraction: float) -> None:
    for name, frac in (("validation_fraction", validation_fraction), ("test_fraction", test_fraction)):
        if type(frac) not in (int, float):
            raise InvalidRequestError(f"{name} must be a float or int, got {type(frac).__name__} is {frac!r}")
        if frac < 0.0 or not math.isfinite(frac) :
            raise InvalidRequestError(f"{name} must be a non-negative finite number, got {frac!r}")

    if validation_fraction + test_fraction >= 1.0:
        raise InvalidRequestError("Sum of validation_fraction and test_fraction must be < 1.0")

def _validate_seed(random_seed: int) -> None:
    if type(random_seed) is not int:
        raise InvalidRequestError(f"random_seed must be int, got {type(random_seed).__name__} is {random_seed!r}")

def _validate_dataset(dataset: InteractionDataset) -> None:
    if not isinstance(dataset, InteractionDataset):
        raise InvalidDataError(f"dataset must be InteractionDataset object, got {type(dataset).__name__}")
        
    if not dataset.interactions:
        raise InvalidDataError("dataset.interactions must not be empty")

class DataSplitter(ABC):
    @property
    @abstractmethod
    def policy_name(self) -> str:
        """Return policy name."""

    @abstractmethod
    def params_dict(self) -> dict[str, int | float | str]:
        """Return parameters of the splitter."""

    @abstractmethod
    def split(self, dataset: InteractionDataset) -> DatasetSplits:
        """Split dataset into train/validation/test."""

class StratifiedSplitter(DataSplitter):
    def __init__(self, validation_fraction: float = 0.1, 
                test_fraction: float = 0.1, random_seed: int = 42) -> None:
        _validate_fractions(validation_fraction, test_fraction)
        _validate_seed(random_seed)
        self._validation_fraction = validation_fraction
        self._test_fraction = test_fraction
        self._random_seed = random_seed

    @property
    def policy_name(self) -> str:
        return "legacy-random"

    def params_dict(self) -> dict[str, int | float | str]:
        return {
            "validation_fraction": self._validation_fraction,
            "test_fraction": self._test_fraction,
            "random_seed": self._random_seed,
        }

    def split(self, dataset: InteractionDataset) -> DatasetSplits:
        _validate_dataset(dataset)

        rng = random.Random(self._random_seed)
        interactions_by_user: dict[int, list[Interaction]] = {}
        for event in dataset.interactions:
            interactions_by_user.setdefault(event.user_id, []).append(event)

        train_events: list[Interaction] = []
        val_events: list[Interaction] = []
        test_events: list[Interaction] = []

        for user_id in sorted(interactions_by_user.keys()):
            user_interactions = sorted(interactions_by_user[user_id], key=lambda e: e.item_id)
            rng.shuffle(user_interactions)

            n = len(user_interactions)
            n_val = math.floor(n * self._validation_fraction)
            n_test = math.floor(n * self._test_fraction)
            val_slice = user_interactions[:n_val]
            test_slice = user_interactions[n_val : n_val + n_test]
            train_slice = user_interactions[n_val + n_test :]

            if not train_slice:
                raise InvalidDataError(
                    f"User {user_id} has {n} interactions but 0 train interactions remaining after holdout split"
                )

            val_events.extend(val_slice)
            test_events.extend(test_slice)
            train_events.extend(train_slice)

        train_partition = dataset.with_interactions(
            tuple(sorted(train_events, key=lambda e: (e.user_id, e.item_id)))
        )
        val_partition = dataset.with_interactions(
            tuple(sorted(val_events, key=lambda e: (e.user_id, e.item_id)))
        )
        test_partition = dataset.with_interactions(
            tuple(sorted(test_events, key=lambda e: (e.user_id, e.item_id)))
        )

        return DatasetSplits(train=train_partition, validation=val_partition, test=test_partition)

def split_interactions(dataset: InteractionDataset, *, validation_fraction: float = 0.1, 
                        test_fraction: float = 0.1, random_seed: int = 42, ) -> DatasetSplits:

    return StratifiedSplitter(validation_fraction = validation_fraction, 
                            test_fraction = test_fraction, random_seed = random_seed).split(dataset)

class RatioSplitter(DataSplitter):
    def __init__(self, validation_fraction: float = 0.1, test_fraction: float = 0.1, random_seed: int = 42) -> None:
        _validate_fractions(validation_fraction, test_fraction)
        _validate_seed(random_seed)
        self._validation_fraction = validation_fraction
        self._test_fraction = test_fraction
        self._random_seed = random_seed

    @property
    def policy_name(self) -> str:
        return "global-ratio"

    def params_dict(self) -> dict[str, int | float | str]:
        return {
            "validation_fraction": self._validation_fraction,
            "test_fraction": self._test_fraction,
            "random_seed": self._random_seed,
        }

    def split(self, dataset: InteractionDataset) -> DatasetSplits:
        _validate_dataset(dataset)
        events = sorted(dataset.interactions, key = lambda e: (e.user_id, e.item_id))

        rng = random.Random(self._random_seed)
        rng.shuffle(events)
        n = len(events)
        n_val = math.floor(n * self._validation_fraction)
        n_test = math.floor(n * self._test_fraction)

        val_slice = events[:n_val]
        test_slice = events[n_val : n_val + n_test]
        train_slice = events[n_val + n_test :]

        if not train_slice:
            raise InvalidDataError("Global ratio split leaves 0 training interactions")

        train_partition = dataset.with_interactions(
            tuple(sorted(train_slice, key=lambda e: (e.user_id, e.item_id)))
        )
        val_partition = dataset.with_interactions(
            tuple(sorted(val_slice, key=lambda e: (e.user_id, e.item_id)))
        )
        test_partition = dataset.with_interactions(
            tuple(sorted(test_slice, key=lambda e: (e.user_id, e.item_id)))
        )

        return DatasetSplits(train=train_partition, validation=val_partition, test=test_partition)

def compute_temporal_cutoffs(dataset, *, train_ratio: float = 0.8, 
                            validation_ratio: float = 0.1) -> tuple[int, int]:
    if type(train_ratio) not in (int, float) or not math.isfinite(train_ratio):
        raise InvalidRequestError("train_ratio must be float")
    if type(validation_ratio) not in (int, float) or not math.isfinite(validation_ratio):
        raise InvalidRequestError("validation_ratio must be float")
    if train_ratio <= 0 or validation_ratio < 0 or train_ratio + validation_ratio >= 1.0:
        raise InvalidRequestError("train_ratio must > 0, validation_ratio must >= 0, sum of both must be < 1.0")

    _validate_dataset(dataset)
    timestamps = []
    for event in dataset.interactions:
        if event.timestamp is None:
            raise InvalidDataError("All interactions must have non-None timestamps") 
        timestamps.append(event.timestamp)

    timestamps.sort()
    n = len(timestamps)
    train_idx = math.floor(n * train_ratio)
    val_idx = math.floor(n * (train_ratio + validation_ratio))
    train_end, validation_end = timestamps[train_idx], timestamps[val_idx]

    if train_end >= validation_end or timestamps[0] >= train_end:
        raise InvalidDataError("Can't cutoff for temporal split")
    
    return (train_end, validation_end)

class GlobalTemporalSplitter(DataSplitter):
    def __init__(self, train_end: int, validation_end: int) -> None:
        if type(train_end) is not int or train_end < 0 or \
            type(validation_end) is not int or validation_end < 0:
            raise InvalidRequestError("Cutoff must be non-negative integer")

        if train_end >= validation_end:
            raise InvalidRequestError("train_end must be less than validation_end")

        self._train_end = train_end
        self._validation_end = validation_end

    @property
    def policy_name(self) -> str:
        return "global-time"

    def params_dict(self) -> dict[str, int | float | str]:
        return {
            "train_end": self._train_end,
            "validation_end": self._validation_end,
        }

    @classmethod
    def from_quantiles(cls, dataset, *, train_ratio: float = 0.8, validation_ratio: float = 0.1) -> "GlobalTemporalSplitter":
        train_end, validation_end = compute_temporal_cutoffs(dataset, train_ratio = train_ratio, validation_ratio = validation_ratio)
        return cls(train_end, validation_end)

    def split(self, dataset: InteractionDataset) -> DatasetSplits:
        _validate_dataset(dataset)
        train_events, val_events, test_events = [], [], []

        for event in dataset.interactions:
            if event.timestamp is None:
                raise InvalidDataError("All interactions must have non-None timestamps")
            
            if event.timestamp < self._train_end:
                train_events.append(event)
            elif event.timestamp < self._validation_end:
                val_events.append(event)
            else:
                test_events.append(event)
        if not train_events:
            raise InvalidDataError("Splitter leaves 0 training interactions")
        
        train_partition = dataset.with_interactions(
            tuple(sorted(train_events, key=lambda e: (e.user_id, e.item_id)))
        )
        val_partition = dataset.with_interactions(
            tuple(sorted(val_events, key=lambda e: (e.user_id, e.item_id)))
        )
        test_partition = dataset.with_interactions(
            tuple(sorted(test_events, key=lambda e: (e.user_id, e.item_id)))
        )

        return DatasetSplits(train=train_partition, validation=val_partition, test=test_partition)

def split_interactions_by_time(dataset, *, train_end, validation_end) -> DatasetSplits:
    return GlobalTemporalSplitter(train_end = train_end, validation_end = validation_end).split(dataset)


    







    
        
    

    
    

                



    
