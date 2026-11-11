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
    """Split dataset per user into train/validation/test (default 80/10/10, seed=42).
    Uses math.floor for validation and test counts; remaining items go to train.
    """
    _validate_fractions(validation_fraction, test_fraction)
    _validate_seed(random_seed)
    _validate_dataset(dataset)

    rng = random.Random(random_seed)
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
        n_val = math.floor(n * validation_fraction)
        n_test = math.floor(n * test_fraction)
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
