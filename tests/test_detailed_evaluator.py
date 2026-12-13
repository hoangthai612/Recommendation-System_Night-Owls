"""Public-contract tests for fixed-cohort evaluation on a tiny catalog.

No real dataset or model training algorithm is needed. Scores are controlled by
an explicit model double; the evaluator, metrics and report DTOs remain real.
"""

from dataclasses import replace
import math
import unittest

from cinerec.data import InteractionDataset
from cinerec.entities import Interaction, Movie, User
from cinerec.evaluation.detail_evaluator import DetailedEvaluator
from cinerec.evaluation.metrics import (
    MAPAtK, NDCGAtK, PrecisionAtK, RankingMetric, RecallAtK,
)
from cinerec.evaluation.protocols import (
    EvaluationPlan, EvaluationTargets, UserEvaluationSpec,
)
from cinerec.evaluation.results import EvaluationRunContext, EvaluationRunReport
from cinerec.exceptions import InvalidRequestError, ModelNotFittedError
from cinerec.models import BaseRecommender
from tests.evaluation_support import genre_metadata_dependency


class ScoredModel(BaseRecommender):
    """Known scores plus a record of the public scoring requests."""

    def __init__(self, scores=None):
        super().__init__()
        self.scores = dict(scores or {})
        self.scored_pairs = []
        self.fit_count = 0

    def _train(self, train_data):
        self.fit_count += 1

    def _get_score(self, user_id, item_id):
        self.scored_pairs.append((user_id, item_id))
        return self.scores.get((user_id, item_id), float("-inf"))


class UnvalidatedScoreModel(ScoredModel):
    """Exercise the evaluator's boundary even if a model breaks score()."""

    def score(self, user_id, item_id):
        return self._get_score(user_id, item_id)


class ProbeMetric(RankingMetric):
    def __init__(self, name="probe_at_k", value=0.5):
        self._name = name
        self.value = value
        self.calls = []

    @property
    def name(self):
        return self._name

    def compute(self, relevant_items, ranked_items, top_k):
        self.calls.append((relevant_items, tuple(ranked_items), top_k))
        return self.value


def fixture(top_k=2, requested=(1, 2, 3)):
    """User 2 lacks K candidates; user 3 has no history or positive labels."""
    train = InteractionDataset(
        users=tuple(User(user_id) for user_id in (1, 2, 3, 4)),
        movies=tuple(Movie(item_id, f"Movie {item_id}")
                     for item_id in (10, 20, 30, 40, 50, 60)),
        interactions=(Interaction(1, 10, 5.0),)
        + tuple(Interaction(2, item_id, 4.0) for item_id in (20, 30, 40, 50))
        + tuple(Interaction(4, item_id, 4.5) for item_id in (10, 20, 30, 40, 50)),
    )
    specs = {
        1: UserEvaluationSpec(1, frozenset({10}), 4, 1, 1, True, 4 >= top_k),
        2: UserEvaluationSpec(2, frozenset({20, 30, 40, 50}), 1, 4, 4, True, 1 >= top_k),
        3: UserEvaluationSpec(3, frozenset(), 5, 0, 0, False, 5 >= top_k),
    }
    plan = EvaluationPlan(
        protocol_version="fixed_cohort_test_v1",
        metric_definition_versions=(
            ("ild_at_k", "jaccard_strict_full_k_v1"),
            ("map_at_k", "binary_v1"), ("ndcg_at_k", "binary_v1"),
            ("precision_at_k", "binary_v1"), ("recall_at_k", "binary_v1"),
        ),
        top_k=top_k, relevance_threshold=4.0,
        requested_user_ids=requested,
        quality_user_ids=tuple(user_id for user_id in requested if specs[user_id].quality_eligible),
        service_user_ids=tuple(user_id for user_id in requested if specs[user_id].service_eligible),
        universe_item_ids=(10, 20, 30, 40, 50),
        users=tuple(specs[user_id] for user_id in requested),
    )
    positives = {1: frozenset({30}), 2: frozenset({10}), 3: frozenset()}
    heldout = {1: frozenset({20, 30}), 2: frozenset({10}), 3: frozenset({20})}
    targets = EvaluationTargets(
        positives_by_user=tuple((user_id, positives[user_id]) for user_id in requested),
        heldout_item_ids_by_user=tuple((user_id, heldout[user_id]) for user_id in requested),
    )
    # Items 10 and 60 have tempting scores but are excluded/outside the universe.
    model = ScoredModel({(1, 10): 100.0, (1, 60): 200.0,
                         (1, 20): 0.8, (1, 30): 0.8, (1, 50): 0.1})
    model.fit(train)
    return train, model, plan, targets


class DetailedEvaluatorTests(unittest.TestCase):
    def setUp(self):
        self.train, self.model, self.plan, self.targets = fixture()
        self.metrics = (RecallAtK(), NDCGAtK(), PrecisionAtK(), MAPAtK())
        self.context = EvaluationRunContext(
            "evaluation_test", self.plan.protocol_version, "full_history",
            "scored_test_model", 42, 42, None,
        )
        self.evaluator = DetailedEvaluator()

    def evaluate(self, **changes):
        options = dict(model=self.model, plan=self.plan, targets=self.targets,
                       metrics=self.metrics, context=self.context)
        options.update(changes)
        return self.evaluator.evaluate(**options)

    @staticmethod
    def rows(report):
        return {row.user_id: row for row in report.user_results}

    @staticmethod
    def aggregates(report):
        return {result.name: result for result in report.aggregates}

    def test_report_keeps_all_requested_users_and_averages_only_quality_cohort(self):
        report = self.evaluate()
        self.assertIsInstance(report, EvaluationRunReport)
        self.assertEqual(report.requested_user_ids, (1, 2, 3))
        self.assertEqual(report.quality_user_ids, (1, 2))
        self.assertEqual(report.service_user_ids, (1, 3))
        rows = self.rows(report)
        self.assertEqual(set(rows), {1, 2, 3})
        self.assertEqual(rows[1].returned_item_ids, (20, 30))
        self.assertEqual(rows[2].returned_item_ids, ())
        self.assertEqual(rows[3].quality_scores, ())
        self.assertIsNone(rows[2].service_success)
        self.assertFalse(rows[3].service_success)
        expected = {"recall_at_k": 0.5, "precision_at_k": 0.25,
                    "map_at_k": 0.25, "ndcg_at_k": 1 / math.log2(3) / 2}
        for name, value in expected.items():
            with self.subTest(metric=name):
                result = self.aggregates(report)[name]
                self.assertAlmostEqual(result.value, value)
                self.assertEqual((result.support_count, result.excluded_count), (2, 1))

    def test_service_population_includes_unscorable_and_zero_history_users(self):
        report = self.evaluate()
        coverage = self.aggregates(report)["service_coverage_at_k"]
        self.assertEqual((coverage.value, coverage.numerator, coverage.denominator), (0.5, 1, 2))
        self.assertEqual((coverage.support_count, coverage.excluded_count), (2, 1))
        counts = dict(report.population_counts)
        expected = {"requested_users": 3, "quality_eligible_users": 2,
                    "service_eligible_users": 2, "zero_history_users": 1,
                    "no_eligible_positive_users": 1, "insufficient_candidate_users": 1,
                    "served_full_k_users": 1, "fallback_users": 0}
        for name, value in expected.items():
            self.assertEqual(counts[name], value, name)

    def test_only_fixed_plan_candidates_are_scored_without_refitting(self):
        self.evaluate()
        expected = {(1, item_id) for item_id in (20, 30, 40, 50)}
        expected |= {(2, 10)}
        expected |= {(3, item_id) for item_id in (10, 20, 30, 40, 50)}
        self.assertEqual(set(self.model.scored_pairs), expected)
        self.assertEqual(len(self.model.scored_pairs), len(expected))
        self.assertEqual(self.model.fit_count, 1)
        self.assertIs(self.model.training_data, self.train)

    def test_changing_heldout_positive_labels_changes_quality_but_not_ranking(self):
        original = self.evaluate()
        targets = replace(self.targets, positives_by_user=(
            (1, frozenset({20})), (2, frozenset({10})), (3, frozenset()),
        ))
        changed = self.evaluate(targets=targets)
        self.assertEqual([row.returned_item_ids for row in original.user_results],
                         [row.returned_item_ids for row in changed.user_results])
        self.assertNotEqual(self.aggregates(original)["ndcg_at_k"].value,
                            self.aggregates(changed)["ndcg_at_k"].value)

    def test_hidden_history_does_not_remove_user_or_original_exclusions(self):
        current_train = self.train.with_interactions(tuple(
            event for event in self.train.interactions if event.user_id != 1
        ))
        model = ScoredModel(self.model.scores)
        model.fit(current_train)
        row = self.rows(self.evaluate(model=model))[1]
        self.assertEqual((row.initial_history_size, row.usable_history_size,
                          row.visible_history_size), (1, 1, 0))
        self.assertEqual(row.returned_item_ids, (20, 30))
        self.assertNotIn((1, 10), model.scored_pairs)

    def test_all_unscorable_users_remain_in_fixed_quality_and_service_denominators(self):
        model = ScoredModel()
        model.fit(self.train)
        report = self.evaluate(model=model)
        self.assertEqual(set(self.rows(report)), {1, 2, 3})
        aggregates = self.aggregates(report)
        self.assertEqual(aggregates["recall_at_k"].value, 0.0)
        self.assertEqual(aggregates["recall_at_k"].support_count, 2)
        self.assertEqual(aggregates["service_coverage_at_k"].value, 0.0)
        self.assertEqual(aggregates["service_coverage_at_k"].support_count, 2)

    def test_fallback_fills_only_remaining_candidates_after_primary_results(self):
        primary = ScoredModel({(1, 30): 0.1})
        fallback = ScoredModel({(1, 20): 1000.0, (1, 30): 9999.0,
                                (1, 40): 900.0, (1, 50): 800.0})
        primary.fit(self.train)
        fallback.fit(self.train)
        report = self.evaluate(model=primary, fallback_model=fallback)
        row = self.rows(report)[1]
        self.assertEqual(row.returned_item_ids, (30, 20))
        self.assertEqual((row.primary_count, row.fallback_count), (1, 1))
        self.assertEqual(set(item_id for user_id, item_id in fallback.scored_pairs if user_id == 1),
                         {20, 40, 50})
        self.assertEqual(dict(report.population_counts)["fallback_users"], 1)

    def test_fallback_accepts_same_training_observations_in_a_different_order(self):
        fallback = ScoredModel({(1, 40): 1.0})
        fallback.fit(self.train.with_interactions(tuple(reversed(self.train.interactions))))
        report = self.evaluate(fallback_model=fallback)
        self.assertEqual(self.rows(report)[1].returned_item_ids, (20, 30))

    def test_primary_and_fallback_ties_both_use_item_id_without_merging_score_scales(self):
        _, _, plan, targets = fixture(top_k=3, requested=(1,))
        primary = ScoredModel({(1, 20): 0.5, (1, 30): 0.5})
        fallback = ScoredModel({(1, 40): 1000.0, (1, 50): 1000.0})
        primary.fit(self.train)
        fallback.fit(self.train)
        report = self.evaluate(model=primary, plan=plan, targets=targets,
                               fallback_model=fallback)
        row = self.rows(report)[1]
        self.assertEqual(row.returned_item_ids, (20, 30, 40))
        self.assertEqual((row.primary_count, row.fallback_count), (2, 1))

    def test_fallback_rejects_different_training_observations_or_catalog(self):
        changed_catalog = replace(self.train, users=self.train.users + (User(99),))
        changed_events = self.train.with_interactions(self.train.interactions[:-1])
        for training_data in (changed_catalog, changed_events):
            with self.subTest(training_data=training_data):
                fallback = ScoredModel()
                fallback.fit(training_data)
                with self.assertRaises(InvalidRequestError):
                    self.evaluate(fallback_model=fallback)

    def test_unfitted_primary_and_fallback_models_are_rejected(self):
        with self.assertRaises(ModelNotFittedError):
            self.evaluate(model=ScoredModel())
        with self.assertRaises(ModelNotFittedError):
            self.evaluate(fallback_model=ScoredModel())

    def test_training_leakage_checks_negative_heldout_items_too_before_scoring(self):
        leaked_train = self.train.with_interactions(
            self.train.interactions + (Interaction(1, 20, 2.0),)
        )
        model = ScoredModel(self.model.scores)
        model.fit(leaked_train)
        with self.assertRaises(InvalidRequestError):
            self.evaluate(model=model)
        self.assertEqual(model.scored_pairs, [])

    def test_original_exclusions_cannot_overlap_negative_heldout_items(self):
        spec = replace(self.plan.users[0], excluded_item_ids=frozenset({10, 20}),
                       candidate_count=3)
        plan = replace(self.plan, users=(spec,) + self.plan.users[1:])
        with self.assertRaises(ValueError):
            self.evaluate(plan=plan)
        self.assertEqual(self.model.scored_pairs, [])

    def test_targets_must_cover_every_requested_user(self):
        targets = EvaluationTargets(self.targets.positives_by_user[:-1],
                                    self.targets.heldout_item_ids_by_user[:-1])
        with self.assertRaises(ValueError):
            self.evaluate(targets=targets)

    def test_unknown_plan_users_universe_or_heldout_movies_are_rejected(self):
        unknown_spec = replace(self.plan.users[0], user_id=999)
        unknown_user_plan = replace(
            self.plan, requested_user_ids=(999, 2, 3), quality_user_ids=(999, 2),
            service_user_ids=(999, 3), users=(unknown_spec,) + self.plan.users[1:],
        )
        with self.assertRaises(InvalidRequestError):
            self.evaluate(plan=unknown_user_plan)
        with self.assertRaises(InvalidRequestError):
            self.evaluate(plan=replace(self.plan, universe_item_ids=(10, 20, 999)))
        unknown_targets = replace(self.targets, heldout_item_ids_by_user=(
            (1, frozenset({20, 30})), (2, frozenset({10})), (3, frozenset({999})),
        ))
        with self.assertRaises(InvalidRequestError):
            self.evaluate(targets=unknown_targets)

    def test_positive_targets_must_belong_to_fixed_candidates(self):
        targets = replace(self.targets,
                          positives_by_user=((1, frozenset({60})),) + self.targets.positives_by_user[1:],
                          heldout_item_ids_by_user=((1, frozenset({60})),) + self.targets.heldout_item_ids_by_user[1:])
        with self.assertRaises(ValueError):
            self.evaluate(targets=targets)

    def test_plan_candidate_counts_and_eligibility_must_agree_with_candidates_and_labels(self):
        bad_specs = (
            replace(self.plan.users[0], candidate_count=3),
            replace(self.plan.users[0], quality_eligible=False),
            replace(self.plan.users[0], service_eligible=False),
        )
        for spec in bad_specs:
            with self.subTest(spec=spec), self.assertRaises(ValueError):
                self.evaluate(plan=replace(self.plan, users=(spec,) + self.plan.users[1:]))

    def test_no_positive_users_yields_undefined_quality_without_dropping_service_rows(self):
        _, model, plan, targets = fixture(requested=(3,))
        report = self.evaluate(model=model, plan=plan, targets=targets)
        result = self.aggregates(report)["recall_at_k"]
        self.assertEqual(result.status, "undefined_empty_cohort")
        self.assertIsNone(result.value)
        self.assertEqual((result.support_count, result.excluded_count), (0, 1))
        self.assertEqual(self.aggregates(report)["service_coverage_at_k"].value, 0.0)
        self.assertEqual(len(report.user_results), 1)

    def test_no_service_eligible_users_produces_undefined_coverage(self):
        _, model, plan, targets = fixture(top_k=6)
        report = self.evaluate(model=model, plan=plan, targets=targets)
        result = self.aggregates(report)["service_coverage_at_k"]
        self.assertEqual(result.status, "undefined_empty_cohort")
        self.assertIsNone(result.value)
        self.assertEqual((result.support_count, result.excluded_count), (0, 3))

    def test_missing_metadata_preserves_per_user_status_precedence(self):
        for metadata in (None, {}):
            with self.subTest(metadata=metadata):
                report = self.evaluate(metadata=metadata)
                rows = self.rows(report)
                self.assertEqual(rows[1].ild.status, "undefined_missing_metadata")
                self.assertEqual(rows[2].ild.status, "undefined_short_list")
                self.assertEqual(rows[3].ild.status, "undefined_short_list")
                result = self.aggregates(report)["ild_at_k"]
                self.assertEqual(result.status, "undefined_no_comparable_users")
                self.assertIsNone(result.value)
                self.assertEqual((result.support_count, result.excluded_count), (0, 3))

    def test_k_one_reports_undefined_ild_before_missing_metadata(self):
        _, model, plan, targets = fixture(top_k=1)
        report = self.evaluate(model=model, plan=plan, targets=targets)
        self.assertTrue(all(row.ild.status == "undefined_k_too_small"
                            for row in report.user_results))

    def test_ild_uses_genres_and_macro_averages_only_defined_user_lists(self):
        _, model, plan, targets = fixture(top_k=3)
        definitions = dict(plan.metric_definition_versions)
        definitions["ild_at_k"] = "jaccard_available_pairs_v1"
        plan = replace(plan, metric_definition_versions=tuple(sorted(definitions.items())))
        model.scores.pop((1, 50))
        model.scores.update({(3, 10): 3.0, (3, 40): 2.0, (3, 50): 1.0})
        with genre_metadata_dependency() as MovieMetadata:
            metadata = {item_id: MovieMetadata(item_id, ("Action",))
                        for item_id in (10, 20, 30, 40, 50, 60)}
            metadata[30] = MovieMetadata(30, ("Comedy",))
            report = self.evaluate(model=model, plan=plan, targets=targets,
                                   metadata=metadata, ild_require_full_k=False)
        rows = self.rows(report)
        self.assertEqual(rows[1].ild.value, 1.0)
        self.assertEqual(rows[1].ild.unit, "pairs")
        self.assertEqual(rows[1].ild.support_count, 1)
        self.assertEqual(rows[3].ild.value, 0.0)
        self.assertEqual(rows[3].ild.support_count, 3)
        aggregate = self.aggregates(report)["ild_at_k"]
        # Equal weight per user: (1 + 0) / 2, rather than pooling four pairs.
        self.assertEqual(aggregate.value, 0.5)
        self.assertEqual(aggregate.unit, "users")
        self.assertEqual((aggregate.support_count, aggregate.excluded_count), (2, 1))
        self.assertEqual(dict(report.population_counts)["ild_defined_users"], 2)

    def test_missing_genres_does_not_turn_valid_service_results_into_failures(self):
        with genre_metadata_dependency() as MovieMetadata:
            metadata = {20: MovieMetadata(20, ("Action",)), 30: MovieMetadata(30, ())}
            report = self.evaluate(metadata=metadata)
        row = self.rows(report)[1]
        self.assertTrue(row.service_success)
        self.assertEqual(row.ild.status, "undefined_missing_metadata")
        self.assertEqual(self.aggregates(report)["service_coverage_at_k"].value, 0.5)

    def test_metadata_keys_and_catalog_membership_are_validated(self):
        with genre_metadata_dependency() as MovieMetadata:
            for metadata in ({20: MovieMetadata(30, ("Action",))},
                             {999: MovieMetadata(999, ("Action",))}):
                with self.subTest(metadata=metadata), self.assertRaises(InvalidRequestError):
                    self.evaluate(metadata=metadata)

    def test_ild_policy_must_match_plan_version(self):
        with self.assertRaises(InvalidRequestError):
            self.evaluate(ild_require_full_k=False)
        definitions = dict(self.plan.metric_definition_versions)
        definitions["ild_at_k"] = "jaccard_available_pairs_v1"
        plan = replace(self.plan, metric_definition_versions=tuple(sorted(definitions.items())))
        report = self.evaluate(plan=plan, ild_require_full_k=False)
        self.assertEqual(len(report.user_results), 3)

    def test_available_pairs_policy_handles_short_lists_using_actual_pair_count(self):
        _, model, plan, targets = fixture(top_k=3)
        definitions = dict(plan.metric_definition_versions)
        definitions["ild_at_k"] = "jaccard_available_pairs_v1"
        plan = replace(plan, metric_definition_versions=tuple(sorted(definitions.items())))
        # Exactly two finite candidates: strict K=3 would leave this list undefined.
        model.scores.pop((1, 50))
        with genre_metadata_dependency() as MovieMetadata:
            report = self.evaluate(model=model, plan=plan, targets=targets,
                                   metadata={20: MovieMetadata(20, ("Action",)),
                                             30: MovieMetadata(30, ("Comedy",))},
                                   ild_require_full_k=False)
        result = self.rows(report)[1].ild
        self.assertEqual((result.value, result.denominator, result.support_count), (1.0, 1, 1))

    def test_empty_invalid_duplicate_and_reserved_ranking_metrics_are_rejected(self):
        cases = ((), None, (object(),), (RecallAtK(), RecallAtK()),
                 (ProbeMetric("ild_at_k"),), (ProbeMetric("service_coverage_at_k"),))
        for metrics in cases:
            with self.subTest(metrics=metrics), self.assertRaises(InvalidRequestError):
                self.evaluate(metrics=metrics)

    def test_requested_ranking_metric_needs_a_plan_definition(self):
        definitions = tuple(entry for entry in self.plan.metric_definition_versions
                            if entry[0] != "ndcg_at_k")
        with self.assertRaises(InvalidRequestError):
            self.evaluate(plan=replace(self.plan, metric_definition_versions=definitions))

    def test_metrics_receive_only_eligible_labels_and_returned_ranking(self):
        metric = ProbeMetric()
        definitions = self.plan.metric_definition_versions + ((metric.name, "test_v1"),)
        report = self.evaluate(plan=replace(self.plan, metric_definition_versions=definitions),
                               metrics=(metric,))
        self.assertEqual(metric.calls, [
            (frozenset({30}), (20, 30), 2), (frozenset({10}), (), 2),
        ])
        self.assertEqual(self.aggregates(report)[metric.name].value, 0.5)

    def test_invalid_metric_scores_are_rejected(self):
        for value in (float("nan"), float("inf"), -0.01, 1.01, True, "0.5"):
            with self.subTest(value=value), self.assertRaises(InvalidRequestError):
                metric = ProbeMetric(value=value)
                definitions = self.plan.metric_definition_versions + ((metric.name, "test_v1"),)
                self.evaluate(plan=replace(self.plan, metric_definition_versions=definitions),
                              metrics=(metric,))

    def test_invalid_model_scores_are_rejected_at_evaluation_boundary(self):
        for value in (float("nan"), float("inf"), True, "0.5"):
            with self.subTest(value=value), self.assertRaises(InvalidRequestError):
                model = UnvalidatedScoreModel({(1, 20): value})
                model.fit(self.train)
                self.evaluate(model=model)


if __name__ == "__main__":
    unittest.main()
