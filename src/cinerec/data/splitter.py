import math
import random

from cinerec.data.dataset import DatasetSplits, InteractionDataset
from cinerec.entities import Interaction
from cinerec.exceptions import InvalidDataError, InvalidRequestError


def _validate_fractions(validation_fraction: float, test_fraction: float) -> None:
    for name, frac in (("validation_fraction", validation_fraction), ("test_fraction", test_fraction)):
        if type(frac) not in (int, float):
            raise InvalidRequestError(
                f"{name} must be a float or int, got {type(frac).__name__} is {frac!r}"
            )

        if frac < 0.0 or not math.isfinite(frac) :
            raise InvalidRequestError(
                f"{name} must be a non-negative finite number, got {frac!r}"
            )

    if validation_fraction + test_fraction >= 1.0:
        raise InvalidRequestError(
            f"Sum of validation_fraction and test_fraction must be < 1.0"
        )


def _validate_seed(random_seed: int) -> None:
    if type(random_seed) is not int:
        raise InvalidRequestError(
            f"random_seed must be int, got {type(random_seed).__name__} is {random_seed!r}"
        )

def _validate_dataset(dataset: InteractionDataset) -> None:
    if not isinstance(dataset, InteractionDataset):
        raise InvalidDataError(f"dataset must be InteractionDataset object, got {type(dataset).__name__}")
    
    if not dataset.interactions:
        raise InvalidDataError("dataset.interactions must not be empty")

def split_interactions(
    dataset: InteractionDataset,
    *,
    validation_fraction: float = 0.1,
    test_fraction: float = 0.1,
    random_seed: int = 42,
) -> DatasetSplits:
    """Split dataset interactions into deterministic train, validation, and test partitions.

    Splits per-user with agreed 80/10/10 default fractions and random_seed=42.
    First calls validation hooks (_validate_fractions, _validate_seed, _validate_dataset).

    Algorithm:
        1. Initialize a single random.Random(random_seed) RNG before the loop.
        2. Group interactions by user_id, iterating user_ids in ascending order.
        3. For each user, sort interactions by item_id ascending, then shuffle with rng.shuffle().
        4. Calculate sizes using math.floor:
           n_val = math.floor(n * validation_fraction)
           n_test = math.floor(n * test_fraction)
        5. Slice interactions:
           validation = user_events[:n_val]
           test = user_events[n_val : n_val + n_test]
           train = user_events[n_val + n_test :]
        6. Defensive check: if a user has interactions but train is empty,
           raises InvalidDataError (each user with interactions must retain >= 1 train interaction).
        7. Sort interactions in each partition by (user_id, item_id) ascending,
           preserving the original catalog (users and movies) including cold users/items,
           and return DatasetSplits(train, validation, test).

    Users with few interactions (e.g., n < 10 with 0.1 fraction) will have 0 validation/test
    interactions; ratings are not transferred between users to compensate.
    Input dataset is not modified; timestamp and rating values are not used for partitioning.

    Raises:
        InvalidRequestError: If fractions or random_seed are invalid.
        InvalidDataError: If dataset is invalid/empty or any user has 0 train interactions.
    """
    _validate_fractions(validation_fraction, test_fraction)
    _validate_seed(random_seed)
    _validate_dataset(dataset)

    # 1. Single RNG initialized before loop
    rng = random.Random(random_seed)

    # 2. Group interactions by user_id
    interactions_by_user: dict[int, list[Interaction]] = {}
    for event in dataset.interactions:
        interactions_by_user.setdefault(event.user_id, []).append(event)

    train_events: list[Interaction] = []
    val_events: list[Interaction] = []
    test_events: list[Interaction] = []

    # 2. Iterate user_ids in ascending order
    for user_id in sorted(interactions_by_user.keys()):
        # 3. Sort by item_id, then shuffle
        user_interactions = sorted(interactions_by_user[user_id], key=lambda e: e.item_id)
        rng.shuffle(user_interactions)

        # 4. Compute split counts using math.floor
        n = len(user_interactions)
        n_val = math.floor(n * validation_fraction)
        n_test = math.floor(n * test_fraction)

        # 5. Slice
        val_slice = user_interactions[:n_val]
        test_slice = user_interactions[n_val : n_val + n_test]
        train_slice = user_interactions[n_val + n_test :]

        # 6. Defensive check: train >= 1
        if not train_slice:
            raise InvalidDataError(
                f"User {user_id} has {n} interactions but 0 train interactions remaining after holdout split"
            )

        val_events.extend(val_slice)
        test_events.extend(test_slice)
        train_events.extend(train_slice)

    # 7. Sort by (user_id, item_id) ascending and wrap with dataset.with_interactions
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
