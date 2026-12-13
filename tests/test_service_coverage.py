"""Coverage counts users who receive K items among users with >= K candidates."""

from dataclasses import replace
import unittest

from cinerec.evaluation.protocols import EvaluationPlan, UserEvaluationSpec
from cinerec.evaluation.results import MetricResult, UserEvaluationResult
from cinerec.evaluation.service_coverage import ServiceCoverageAtK


class ServiceCoverageTests(unittest.TestCase):
    def make_plan(self, exclusions=None, **changes):
        if exclusions is None:
            exclusions = {1: frozenset({10, 40})}
        universe = (10, 20, 30, 40)
        specs = tuple(
            UserEvaluationSpec(
                user_id=user_id, excluded_item_ids=frozenset(excluded),
                candidate_count=len(set(universe) - set(excluded)),
                initial_history_size=len(excluded), usable_history_size=len(excluded),
                quality_eligible=False,
                service_eligible=len(set(universe) - set(excluded)) >= 2,
            )
            for user_id, excluded in exclusions.items()
        )
        values = dict(
            protocol_version="coverage_v1",
            metric_definition_versions=(("service_coverage_at_k", "v1"),),
            top_k=2, relevance_threshold=4.0,
            requested_user_ids=tuple(exclusions), quality_user_ids=(),
            service_user_ids=tuple(spec.user_id for spec in specs if spec.service_eligible),
            universe_item_ids=universe, users=specs,
        )
        values.update(changes)
        return EvaluationPlan(**values)

    def make_row(self, plan, user_id, items, **changes):
        spec = next(spec for spec in plan.users if spec.user_id == user_id)
        values = dict(
            user_id=user_id,
            initial_history_size=spec.initial_history_size,
            usable_history_size=spec.usable_history_size,
            visible_history_size=spec.usable_history_size,
            candidate_count=spec.candidate_count,
            returned_item_ids=tuple(items), returned_count=len(items),
            service_eligible=spec.service_eligible,
            service_success=(len(items) == plan.top_k) if spec.service_eligible else None,
            quality_eligible=False, quality_scores=(),
            ild=MetricResult(
                "ild_at_k", None, "undefined_missing_metadata", "pairs",
                None, None, 0, 0, "No metadata needed for coverage tests",
            ),
            primary_count=len(items), fallback_count=0,
        )
        values.update(changes)
        return UserEvaluationResult(**values)

    def test_exactly_k_candidates_is_eligible_and_can_succeed(self):
        plan = self.make_plan()
        result = ServiceCoverageAtK().compute([self.make_row(plan, 1, (20, 30))], plan=plan)
        self.assertEqual(result.name, "service_coverage_at_k")
        self.assertEqual(result.status, "ok")
        self.assertEqual(result.value, 1.0)
        self.assertEqual(result.unit, "users")
        self.assertEqual(result.numerator, 1)
        self.assertEqual(result.denominator, 1)
        self.assertEqual(result.support_count, 1)
        self.assertEqual(result.excluded_count, 0)
        self.assertIsNone(result.reason)

    def test_eligible_user_returning_less_than_k_counts_as_failure(self):
        plan = self.make_plan()
        for items in ((), (20,)):
            with self.subTest(items=items):
                result = ServiceCoverageAtK().compute([self.make_row(plan, 1, items)], plan=plan)
                self.assertEqual(result.value, 0.0)
                self.assertEqual(result.numerator, 0)
                self.assertEqual(result.denominator, 1)
                self.assertEqual(result.support_count, 1)
                self.assertEqual(result.excluded_count, 0)

    def test_mixed_cohort_excludes_only_users_with_insufficient_candidates(self):
        plan = self.make_plan({1: {10, 40}, 2: {10}, 3: {10, 20, 40}})
        rows = (
            self.make_row(plan, 1, (20, 30)),
            self.make_row(plan, 2, (20,)),
            self.make_row(plan, 3, (30,)),
        )
        result = ServiceCoverageAtK().compute(rows, plan=plan)
        self.assertEqual(result.value, 0.5)
        self.assertEqual(result.numerator, 1)
        self.assertEqual(result.denominator, 2)
        self.assertEqual(result.support_count, 2)
        self.assertEqual(result.excluded_count, 1)
        self.assertEqual(ServiceCoverageAtK().compute(rows[::-1], plan=plan), result)

    def test_no_eligible_users_returns_undefined_instead_of_zero(self):
        plan = self.make_plan({1: {10, 20, 40}, 2: {10, 20, 30, 40}})
        rows = (self.make_row(plan, 1, (30,)), self.make_row(plan, 2, ()))
        result = ServiceCoverageAtK().compute(rows, plan=plan)
        self.assertEqual(result.status, "undefined_empty_cohort")
        self.assertIsNone(result.value)
        self.assertIsNone(result.numerator)
        self.assertIsNone(result.denominator)
        self.assertEqual(result.support_count, 0)
        self.assertEqual(result.excluded_count, 2)
        self.assertTrue(result.reason)

    def test_fallback_items_count_towards_success(self):
        plan = self.make_plan()
        row = self.make_row(plan, 1, (20, 30), primary_count=0, fallback_count=2)
        self.assertEqual(ServiceCoverageAtK().compute([row], plan=plan).value, 1.0)

    def test_registered_user_with_no_history_can_be_eligible(self):
        plan = self.make_plan({1: set()})
        row = self.make_row(plan, 1, (10, 20))
        self.assertEqual(ServiceCoverageAtK().compute([row], plan=plan).value, 1.0)

    def test_rejects_empty_or_non_result_rows_and_invalid_plan(self):
        plan = self.make_plan()
        for rows in ([], [object()]):
            with self.subTest(rows=rows), self.assertRaises(ValueError):
                ServiceCoverageAtK().compute(rows, plan=plan)
        with self.assertRaises(ValueError):
            ServiceCoverageAtK().compute([self.make_row(plan, 1, (20,))], plan=None)

    def test_results_must_cover_requested_users_exactly_once(self):
        plan = self.make_plan({1: {10, 40}, 2: {10}})
        one = self.make_row(plan, 1, (20, 30))
        two = self.make_row(plan, 2, (20, 30))
        for rows in ((one,), (one, one), (one, replace(two, user_id=99))):
            with self.subTest(users=tuple(row.user_id for row in rows)), self.assertRaises(ValueError):
                ServiceCoverageAtK().compute(rows, plan=plan)

    def test_rejects_excluded_unknown_and_excess_returned_items(self):
        plan = self.make_plan({1: {10}})
        for items in ((10, 20), (20, 99), (20, 30, 40)):
            with self.subTest(items=items), self.assertRaises(ValueError):
                ServiceCoverageAtK().compute([self.make_row(plan, 1, items)], plan=plan)

    def test_ineligible_rows_are_still_validated(self):
        plan = self.make_plan({1: {10, 20, 40}})
        with self.assertRaises(ValueError):
            ServiceCoverageAtK().compute([self.make_row(plan, 1, (99,))], plan=plan)

    def test_row_candidate_count_and_service_flags_must_match_plan(self):
        plan = self.make_plan()
        invalid_rows = (
            self.make_row(plan, 1, (20,), candidate_count=1,
                          service_eligible=False, service_success=None),
            self.make_row(plan, 1, (20, 30), service_eligible=False, service_success=None),
            self.make_row(plan, 1, (20, 30), service_success=False),
            self.make_row(plan, 1, (20,), service_success=True),
        )
        for row in invalid_rows:
            with self.subTest(row=row), self.assertRaises(ValueError):
                ServiceCoverageAtK().compute([row], plan=plan)

    def test_plan_candidate_count_and_service_cohort_must_be_consistent(self):
        plan = self.make_plan()
        row = self.make_row(plan, 1, (20, 30))
        plans = (
            replace(plan, users=(replace(plan.users[0], candidate_count=3),)),
            replace(plan, users=(replace(plan.users[0], service_eligible=False),)),
            replace(plan, service_user_ids=()),
        )
        for invalid_plan in plans:
            with self.subTest(plan=invalid_plan), self.assertRaises(ValueError):
                ServiceCoverageAtK().compute([row], plan=invalid_plan)


if __name__ == "__main__":
    unittest.main()
