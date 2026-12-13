"""Public behavior of genre Jaccard similarity and list-level ILD@K."""

from importlib import import_module
import unittest

from cinerec.exceptions import InvalidDataError
from tests.evaluation_support import genre_metadata_dependency


class GenreDiversityTestCase(unittest.TestCase):
    def setUp(self):
        metadata_context = genre_metadata_dependency()
        metadata_type = metadata_context.__enter__()
        self.addCleanup(metadata_context.__exit__, None, None, None)
        self.diversity = import_module("cinerec.evaluation.diversity")
        self.metadata = {
            1: metadata_type(item_id=1, genres=("Action",)),
            2: metadata_type(item_id=2, genres=("Action", "Comedy")),
            3: metadata_type(item_id=3, genres=("Comedy",)),
            4: metadata_type(item_id=4, genres=()),
            6: metadata_type(item_id=6, genres=("Action",)),
        }
        # Movie 5 exists in the catalog but has no metadata record.
        self.catalog = frozenset(range(1, 7))

    def metric(self, require_full_k=True):
        return self.diversity.IntraListDiversityAtk(
            self.metadata, self.catalog, require_full_k=require_full_k,
        )

    def assert_undefined(self, result, status):
        self.assertEqual(result.name, "ild_at_k")
        self.assertEqual(result.status, status)
        self.assertIsNone(result.value)
        self.assertIsNone(result.numerator)
        self.assertIsNone(result.denominator)
        self.assertEqual(result.unit, "pairs")
        self.assertEqual(result.support_count, 0)
        self.assertEqual(result.excluded_count, 0)
        self.assertTrue(result.reason and result.reason.strip())


class JaccardSimilarityTests(GenreDiversityTestCase):
    def test_known_similarities_and_symmetry(self):
        cases = (
            (("Action",), ("Action",), 1.0),
            (("Action",), ("Comedy",), 0.0),
            (("Action",), ("Action", "Comedy"), 0.5),
            (("Action", "Comedy"), ("Comedy", "Drama"), 1 / 3),
            ((), ("Comedy",), 0.0),
        )
        for first, second, expected in cases:
            with self.subTest(first=first, second=second):
                a, b = frozenset(first), frozenset(second)
                self.assertAlmostEqual(self.diversity.jaccard_similarity(a, b), expected)
                self.assertAlmostEqual(self.diversity.jaccard_similarity(b, a), expected)

    def test_rejects_wrong_container_or_non_string_genres_on_either_side(self):
        valid = frozenset({"Action"})
        for invalid in (None, {"Action"}, ["Action"], "Action", frozenset({1})):
            for first, second in ((invalid, valid), (valid, invalid)):
                with self.subTest(first=first, second=second), self.assertRaises(ValueError):
                    self.diversity.jaccard_similarity(first, second)


class IntraListDiversityTests(GenreDiversityTestCase):
    def test_three_movies_average_all_three_pair_distances(self):
        # Distances are 1/2, 1, 1/2: total 2 over 3 pairs.
        result = self.metric().compute([1, 2, 3], top_k=3)
        self.assertEqual(result.name, "ild_at_k")
        self.assertEqual(result.status, "ok")
        self.assertAlmostEqual(result.value, 2 / 3)
        self.assertAlmostEqual(result.numerator, 2.0)
        self.assertEqual(result.denominator, 3)
        self.assertEqual(result.support_count, 3)
        self.assertEqual(result.unit, "pairs")
        self.assertEqual(result.excluded_count, 0)
        self.assertIsNone(result.reason)

    def test_identical_and_disjoint_genres_give_zero_and_one(self):
        for items, expected in (((1, 6), 0.0), ((1, 3), 1.0)):
            with self.subTest(items=items):
                result = self.metric().compute(items, top_k=2)
                self.assertEqual(result.value, expected)
                self.assertEqual(result.denominator, 1)

    def test_list_tuple_and_range_are_supported(self):
        for items in ([1, 2, 3], (1, 2, 3), range(1, 4)):
            with self.subTest(container=type(items).__name__):
                self.assertAlmostEqual(self.metric().compute(items, top_k=3).value, 2 / 3)

    def test_only_top_k_genres_contribute_in_both_policies(self):
        for strict in (True, False):
            for items in ((1, 2, 3), (1, 2, 4), (1, 2, 5)):
                with self.subTest(strict=strict, items=items):
                    result = self.metric(strict).compute(items, top_k=2)
                    self.assertEqual(result.value, 0.5)
                    self.assertEqual(result.numerator, 0.5)
                    self.assertEqual(result.support_count, 1)

    def test_strict_policy_rejects_lists_shorter_than_k(self):
        for items in ((), (1,), (1, 2), (1, 4)):
            with self.subTest(items=items):
                self.assert_undefined(
                    self.metric().compute(items, top_k=3), "undefined_short_list",
                )

    def test_available_pairs_policy_uses_actual_pair_count(self):
        result = self.metric(False).compute([1, 2, 3], top_k=5)
        self.assertAlmostEqual(result.value, 2 / 3)
        self.assertEqual(result.numerator, 2.0)
        self.assertEqual(result.denominator, 3)
        self.assertEqual(result.support_count, 3)

    def test_available_pairs_policy_still_requires_two_items(self):
        for items in ((), (1,)):
            with self.subTest(items=items):
                self.assert_undefined(
                    self.metric(False).compute(items, top_k=3), "undefined_short_list",
                )

    def test_k_one_is_undefined_before_length_or_metadata_checks(self):
        for strict in (True, False):
            for items in ((), (1,), (4,)):
                with self.subTest(strict=strict, items=items):
                    self.assert_undefined(
                        self.metric(strict).compute(items, top_k=1), "undefined_k_too_small",
                    )

    def test_one_missing_genre_or_metadata_record_invalidates_whole_list(self):
        for strict, k in ((True, 2), (False, 2), (False, 3)):
            for items in ((1, 4), (1, 5), (4, 5)):
                with self.subTest(strict=strict, k=k, items=items):
                    self.assert_undefined(
                        self.metric(strict).compute(items, top_k=k),
                        "undefined_missing_metadata",
                    )

    def test_invalid_k_is_rejected(self):
        for k in (0, -1, True, 2.0, "2", None):
            with self.subTest(k=k), self.assertRaises(ValueError):
                self.metric().compute([1, 2], top_k=k)

    def test_invalid_ranked_item_types_are_rejected(self):
        for item in (True, 1.0, 0, -1, "1", None):
            with self.subTest(item=item), self.assertRaises(ValueError):
                self.metric().compute([item, 2], top_k=2)

    def test_unknown_items_are_rejected_even_after_k_or_in_undefined_lists(self):
        for items, k in (((1, 99), 2), ((1, 2, 99), 2), ((99,), 1), ((99,), 3)):
            with self.subTest(items=items, k=k), self.assertRaises(InvalidDataError):
                self.metric().compute(items, top_k=k)

    def test_duplicates_are_rejected_even_after_top_k(self):
        for items in ((1, 1), (1, 2, 1)):
            with self.subTest(items=items), self.assertRaises(ValueError):
                self.metric().compute(items, top_k=2)

    def test_ranked_items_must_be_an_ordered_sequence(self):
        for items in (None, {1, 2}, {1: 2}, iter([1, 2]), "", b"", bytearray()):
            with self.subTest(container=type(items).__name__), self.assertRaises(InvalidDataError):
                self.metric().compute(items, top_k=2)


if __name__ == "__main__":
    unittest.main()
