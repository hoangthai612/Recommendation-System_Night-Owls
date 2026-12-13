from dataclasses import dataclass

from cinerec.entities import Interaction, Movie, User
from cinerec.exceptions import InvalidDataError


@dataclass(frozen=True, slots=True)
class InteractionDataset:
    """One interaction partition plus the shared, rating-free user/movie catalog."""

    users: tuple[User, ...]
    movies: tuple[Movie, ...]
    interactions: tuple[Interaction, ...]

    def __post_init__(self) -> None:
        if any(type(part) is not tuple for part in (self.users, self.movies, self.interactions)):
            raise InvalidDataError("users, movies, and interactions must be tuples")
        if not all(isinstance(user, User) for user in self.users):
            raise InvalidDataError("users must contain User objects")
        if not all(isinstance(movie, Movie) for movie in self.movies):
            raise InvalidDataError("movies must contain Movie objects")

        user_ids = {user.user_id for user in self.users}
        item_ids = {movie.item_id for movie in self.movies}
        if len(user_ids) != len(self.users) or len(item_ids) != len(self.movies):
            raise InvalidDataError("catalog IDs must be unique")

        seen_pairs = set()
        for event in self.interactions:
            if not isinstance(event, Interaction):
                raise InvalidDataError("interactions must contain Interaction objects")
            if event.user_id not in user_ids or event.item_id not in item_ids:
                raise InvalidDataError("interaction references an unknown catalog ID")
            
            pair = (event.user_id, event.item_id)
            if pair in seen_pairs:
                raise InvalidDataError("each user/movie pair may occur only once")
            seen_pairs.add(pair)


    def with_interactions(self, interactions: tuple[Interaction, ...]) -> "InteractionDataset":
        """Create a partition with the same catalog and a different interaction set."""
        return InteractionDataset(self.users, self.movies, interactions)


@dataclass(frozen=True, slots=True)
class DatasetSplits:
    """Three disjoint interaction partitions sharing the same user/movie catalog.

    Holds train, validation, and test InteractionDataset partitions.
    All partitions must share identical users and movies catalog instances.
    Interaction pairs (user_id, item_id) are strictly disjoint across partitions
    to prevent data leakage.

    Leakage conventions:
        - train: model training only (model.fit).
        - validation: hyperparameter tuning and model configuration selection.
        - test: final evaluation holdout labels only (never used for training or scoring).
    """

    train: InteractionDataset
    validation: InteractionDataset
    test: InteractionDataset

    def __post_init__(self) -> None:
        partitions = (self.train, self.validation, self.test)
        if not all(isinstance(part, InteractionDataset) for part in partitions):
            raise InvalidDataError("all partitions must be InteractionDataset objects")
        if any(part.users != self.train.users or part.movies != self.train.movies for part in partitions):
            raise InvalidDataError("partitions must share the same catalog")
        seen: set[tuple[int, int]] = set()
        for part in partitions:
            pairs = {(event.user_id, event.item_id) for event in part.interactions}
            if seen.intersection(pairs):
                raise InvalidDataError("interaction pairs overlap between partitions")
            seen.update(pairs)

