import unittest
from dataclasses import FrozenInstanceError
from inspect import signature

from cinerec.data import DatasetSplits, InteractionDataset, split_interactions
from cinerec.entities import Interaction, Movie, User
from cinerec.exceptions import InvalidDataError
from tests.sample_data import tiny_dataset


class DataContractTests(unittest.TestCase):
    def test_split_defaults_match_agreed_80_10_10_contract(self) -> None:
        parameters = signature(split_interactions).parameters
        validation_fraction = parameters["validation_fraction"].default
        test_fraction = parameters["test_fraction"].default
        self.assertEqual(validation_fraction, 0.1)
        self.assertEqual(test_fraction, 0.1)
        self.assertAlmostEqual(1.0 - validation_fraction - test_fraction, 0.8)
        self.assertEqual(parameters["random_seed"].default, 42)

    def test_dataset_rejects_unknown_ids_and_duplicate_pairs(self) -> None:
        base = tiny_dataset()
        with self.assertRaises(InvalidDataError):
            base.with_interactions((Interaction(99, 1, 5.0),))
        with self.assertRaises(InvalidDataError):
            base.with_interactions((Interaction(1, 1, 5.0), Interaction(1, 1, 4.0)))
        with self.assertRaises(InvalidDataError):
            InteractionDataset(list(base.users), base.movies, base.interactions)  # type: ignore[arg-type]

    def test_entities_reject_invalid_values(self) -> None:
        for constructor in (
            lambda: User(True),
            lambda: Movie(1, " "),
            lambda: Interaction(1, 1, float("nan")),
        ):
            with self.assertRaises(InvalidDataError):
                constructor()

    def test_splits_reject_overlap(self) -> None:
        base = tiny_dataset()
        empty = base.with_interactions(())
        with self.assertRaises(InvalidDataError):
            DatasetSplits(base, empty, base)

    def test_splits_reject_different_catalog(self) -> None:
        base = tiny_dataset()
        changed_catalog = InteractionDataset(
            base.users,
            base.movies + (Movie(5, "Five"),),
            (),
        )
        with self.assertRaises(InvalidDataError):
            DatasetSplits(base, base.with_interactions(()), changed_catalog)

    def test_value_objects_and_catalog_are_immutable(self) -> None:
        base = tiny_dataset()
        with self.assertRaises(FrozenInstanceError):
            base.users = ()  # type: ignore[misc]
        with self.assertRaises(FrozenInstanceError):
            base.movies[0].title = "Changed"  # type: ignore[misc]

    @unittest.skip("A removes this skip after implementing the locked per-user split")
    def test_split_is_deterministic_and_disjoint(self) -> None:
        data = InteractionDataset(
            users=(User(1), User(2)),
            movies=tuple(Movie(item_id, f"Movie {item_id}") for item_id in range(1, 12)),
            interactions=(
                tuple(Interaction(1, item_id, 4.0) for item_id in range(1, 12))
                + tuple(Interaction(2, item_id, 3.0) for item_id in range(1, 10))
            ),
        )
        splits = split_interactions(data)
        self.assertEqual(splits, split_interactions(data))
        self.assertEqual(splits, split_interactions(data.with_interactions(tuple(reversed(data.interactions)))))

        def count_user(partition: InteractionDataset, user_id: int) -> int:
            return sum(event.user_id == user_id for event in partition.interactions)

        self.assertEqual([count_user(part, 1) for part in (splits.train, splits.validation, splits.test)], [9, 1, 1])
        self.assertEqual([count_user(part, 2) for part in (splits.train, splits.validation, splits.test)], [9, 0, 0])
        original_pairs = {(event.user_id, event.item_id) for event in data.interactions}
        partition_pairs = [
            {(event.user_id, event.item_id) for event in part.interactions}
            for part in (splits.train, splits.validation, splits.test)
        ]
        self.assertEqual(set.union(*partition_pairs), original_pairs)
        self.assertEqual(sum(map(len, partition_pairs)), len(original_pairs))

