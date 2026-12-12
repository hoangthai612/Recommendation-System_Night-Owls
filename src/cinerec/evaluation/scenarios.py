"""Create reproducible profile conditions without changing the reference train.

Only profile sparsity is supported here. Build a background model separately,
without the target users' interactions; use its supported items as
``allowed_profile_item_ids``. Keep the same evaluation plan across conditions.
"""

from __future__ import annotations

from collections.abc import Collection, Sequence
from dataclasses import dataclass
import random

from cinerec.data import InteractionDataset
from cinerec.exceptions import InvalidDataError, InvalidRequestError


@dataclass(frozen=True, slots=True)
class ProfileHistoryCounts:
    user_id: int
    initial_history_size: int
    usable_history_size: int
    visible_history_size: int


@dataclass(frozen=True, slots=True)
class ProfileCondition:
    """One history size, with immutable ratings and counts for each user.

    ``requested_history_size=None`` means all usable past ratings. Original
    history counts include unsupported items; visible profiles never do.
    """

    condition_name: str
    requested_history_size: int | None
    mask_seed: int
    profiles: tuple[tuple[int, tuple[tuple[int, float], ...]], ...]
    history_counts: tuple[ProfileHistoryCounts, ...]

    def profiles_by_user(self) -> dict[int, dict[int, float]]:
        """Return fresh dictionaries suitable for a profile scorer."""
        return {user_id: dict(ratings) for user_id, ratings in self.profiles}


def _validate_ids(values: Collection[int], name: str) -> tuple[int, ...]:
    if not isinstance(values, Collection) or isinstance(values, (str, bytes)):
        raise InvalidRequestError(f"{name} must be a collection of positive integer IDs")
    ids = tuple(values)
    if any(type(value) is not int or value <= 0 for value in ids):
        raise InvalidRequestError(f"{name} must contain positive integers, excluding bool")
    if len(ids) != len(set(ids)):
        raise InvalidRequestError(f"{name} must not contain duplicate IDs")
    return ids


def make_profile_conditions(
    reference_train: InteractionDataset,
    *,
    user_ids: Sequence[int],
    allowed_profile_item_ids: Collection[int],
    history_sizes: Sequence[int | None] = (0, 1, 5, None),
    random_seed: int = 42,
) -> tuple[ProfileCondition, ...]:
    """Take nested prefixes of a seeded shuffle of each user's usable history.

    The seed is local to each user: changing user order or adding another user
    does not change an existing user's profile. A requested size that exceeds
    any user's usable history is an error; it is never silently clamped.
    This function only reads train interactions, never held-out labels.
    """
    if not isinstance(reference_train, InteractionDataset):
        raise InvalidDataError("reference_train must be an InteractionDataset")
    if not isinstance(user_ids, Sequence):
        raise InvalidRequestError("user_ids must be a sequence")
    selected_ids = _validate_ids(user_ids, "user_ids")
    if not selected_ids:
        raise InvalidRequestError("user_ids must not be empty")
    allowed = frozenset(_validate_ids(allowed_profile_item_ids, "allowed_profile_item_ids"))
    if type(random_seed) is not int or random_seed < 0:
        raise InvalidRequestError("random_seed must be a non-negative integer, excluding bool")
    if not isinstance(history_sizes, Sequence) or isinstance(history_sizes, (str, bytes)):
        raise InvalidRequestError("history_sizes must be a non-empty sequence")
    sizes = tuple(history_sizes)
    if not sizes or any(size is not None and (type(size) is not int or size < 0) for size in sizes):
        raise InvalidRequestError("history_sizes must contain non-negative integers or None for full")
    if len(sizes) != len(set(sizes)):
        raise InvalidRequestError("history_sizes must not contain duplicates")

    catalog_users = {user.user_id for user in reference_train.users}
    catalog_items = {movie.item_id for movie in reference_train.movies}
    if not set(selected_ids).issubset(catalog_users):
        raise InvalidDataError("user_ids contains an unknown catalog user")
    if not allowed.issubset(catalog_items):
        raise InvalidDataError("allowed_profile_item_ids contains an unknown catalog item")

    original_counts = dict.fromkeys(selected_ids, 0)
    usable: dict[int, list[tuple[int, float]]] = {user_id: [] for user_id in selected_ids}
    for event in reference_train.interactions:
        if event.user_id in original_counts:
            original_counts[event.user_id] += 1
            if event.item_id in allowed:
                usable[event.user_id].append((event.item_id, float(event.rating)))

    maximum_size = max((size for size in sizes if size is not None), default=0)
    for user_id, ratings in usable.items():
        if len(ratings) < maximum_size:
            raise InvalidDataError(
                f"User {user_id} has {len(ratings)} usable ratings; history_{maximum_size} requires more"
            )
        ratings.sort(key=lambda entry: entry[0])
        random.Random(f"{random_seed}:{user_id}").shuffle(ratings)

    conditions = []
    for size in sizes:
        profiles = []
        counts = []
        for user_id in selected_ids:
            ratings = usable[user_id]
            visible = ratings if size is None else ratings[:size]
            profiles.append((user_id, tuple(visible)))
            counts.append(ProfileHistoryCounts(
                user_id, original_counts[user_id], len(ratings), len(visible),
            ))
        conditions.append(ProfileCondition(
            condition_name="history_full" if size is None else f"history_{size}",
            requested_history_size=size,
            mask_seed=random_seed,
            profiles=tuple(profiles),
            history_counts=tuple(counts),
        ))
    return tuple(conditions)
