from __future__ import annotations
from cinerec.evaluation.protocols import EvaluationPlan, EvaluationTargets, UserEvaluationSpec
from cinerec.models import BaseRecommender
from cinerec.evaluation.metrics import RankingMetric
from collections.abc import Mapping, Sequence
from math import fsum, isfinite
from typing import TYPE_CHECKING
from cinerec.evaluation.results import (
    EvaluationRunContext, EvaluationRunReport, MetricResult, UserEvaluationResult,
)
from cinerec.exceptions import InvalidRequestError, ModelNotFittedError
from cinerec.evaluation.service_coverage import ServiceCoverageAtK

if TYPE_CHECKING:
    from cinerec.entities.movie_metadata import MovieMetadata
    from cinerec.evaluation.diversity import IntraListDiversityAtk


class DetailedEvaluator:
    """Evaluate every requested user against the candidates fixed by the plan.

    Ranking uses public model.score(), since the legacy recommendation service
    chooses its own candidates. Fallback fills missing slots after primary items;
    scores from the two models are never compared with each other.

    ILD versions are jaccard_strict_full_k_v1 (the default) and
    jaccard_available_pairs_v1 (analysis of lists with at least two items).
    """

    def evaluate(
        self,
        model: BaseRecommender,
        plan: EvaluationPlan,
        targets: EvaluationTargets,
        metrics: Sequence[RankingMetric],
        *,
        context: EvaluationRunContext,
        metadata: Mapping[int, MovieMetadata] | None = None,
        fallback_model: BaseRecommender | None = None,
        ild_require_full_k: bool = True
    ) -> EvaluationRunReport:
        
        # model
        if not isinstance(model, BaseRecommender):
            raise InvalidRequestError("Model must be a BaseRecommender object")
        if not model.is_fitted:
            raise ModelNotFittedError("Model must be fitted before being evaluated")
        
        if not isinstance(plan, EvaluationPlan):
            raise ValueError("Plan must be an EvaluationPlan object")
        if not isinstance(targets, EvaluationTargets):
            raise ValueError("Targets must be an EvaluationTargets object")
        
        # catalog users
        catalog_user_ids = frozenset(
            user.user_id for user in model.training_data.users
        )

        # catalog items
        catalog_item_ids = frozenset(
            movie.item_id for movie in model.training_data.movies
        )
        
        if not set(plan.requested_user_ids).issubset(catalog_user_ids):
            raise InvalidRequestError("Plan contains unknown users")
        
        if not set(plan.universe_item_ids).issubset(catalog_item_ids):
            raise InvalidRequestError("Plan contains unknown movies")
        
        all_requested_user_ids = set(plan.requested_user_ids)
        positives_users = {user_id for user_id, _ in targets.positives_by_user}
        heldout_users = {user_id for user_id, _ in targets.heldout_item_ids_by_user}

        if positives_users != all_requested_user_ids:
            raise ValueError("Positive targets must cover all requested users")
        if heldout_users != all_requested_user_ids:
            raise ValueError("Heldout targets must cover all requested_user_ids")
        
        positives_by_users = {user_id: positive_items for user_id, positive_items in targets.positives_by_user}
        heldout_by_users = {user_id: heldout_items for user_id, heldout_items in targets.heldout_item_ids_by_user}

        visible_history_by_user: dict[int, int] = {}
        for event in model.training_data.interactions:
            visible_history_by_user[event.user_id] = (
                visible_history_by_user.get(event.user_id, 0) + 1
            )
            heldout_items = heldout_by_users.get(event.user_id, frozenset())

            if event.item_id in heldout_items:
                raise InvalidRequestError("Training data contains heldout pair - Data leakage")

        for user_spec in plan.users:
            if not user_spec.excluded_item_ids.issubset(catalog_item_ids):
                raise InvalidRequestError(
                    f'Excluded items for user {user_spec.user_id} contain unknown movies'
                )
            if not heldout_by_users[user_spec.user_id].issubset(catalog_item_ids):
                raise InvalidRequestError(
                    f'Heldout items for user {user_spec.user_id} contain unknown movies'
                )
            candidates = frozenset(plan.universe_item_ids) - user_spec.excluded_item_ids
            if not all(positive in candidates for positive in positives_by_users[user_spec.user_id]):
                raise ValueError("Not all positive items in candidates")
        
            if len(heldout_by_users[user_spec.user_id] & user_spec.excluded_item_ids) > 0:
                raise ValueError("Data leakage from test data to train data")

            if user_spec.candidate_count != len(candidates):
                raise ValueError("Candidate count of user spec must equal to the length of candidates")
            
            if user_spec.quality_eligible != (len(positives_by_users[user_spec.user_id]) >= 1):
                raise ValueError("Quality eligible is not valid")
            
            if user_spec.service_eligible != (len(candidates) >= plan.top_k):
                raise ValueError("Service eligible is not valid")
        
        all_quality_user_ids = set(plan.quality_user_ids)
        all_service_user_ids = set(plan.service_user_ids)

        for user_spec in plan.users:
            if user_spec.quality_eligible:
                if user_spec.user_id not in all_quality_user_ids:
                    raise ValueError("User ID is not valid")
                
            else:
                if user_spec.user_id in all_quality_user_ids:
                    raise ValueError("User ID is not valid")
        
        for user_spec in plan.users:
            if user_spec.service_eligible:
                if user_spec.user_id not in all_service_user_ids:
                    raise ValueError("User ID is not valid")
            else:
                if user_spec.user_id in all_service_user_ids:
                    raise ValueError("User ID is not valid")
        


        # Kiem tra Metrics.
        if not isinstance(metrics, Sequence):
            raise InvalidRequestError("Metrics must be a Sequence of RankingMetric")
        if len(metrics) == 0:
            raise InvalidRequestError("Metrics list is empty")
        if not all(isinstance(metric, RankingMetric) for metric in metrics):
            raise InvalidRequestError("Metrics are not valid")
        
        metrics = tuple(metrics)
        all_metric_names = [metric.name for metric in metrics]
        if not all(isinstance(name, str) and name.strip() for name in all_metric_names):
            raise InvalidRequestError('Metric names must be non-empty strings')
        if {'ild_at_k', 'service_coverage_at_k'} & set(all_metric_names):
            raise InvalidRequestError('Ranking metrics must not use diversity or coverage names')
        if len(all_metric_names) != len(set(all_metric_names)):
            raise InvalidRequestError("Duplicate metric name")
        

        # Context checking.
        if not isinstance(context, EvaluationRunContext):
            raise ValueError("Context is not valid")
        
        if metadata is not None:
            if not isinstance(metadata, Mapping):
                raise ValueError("Metadata is not valid")
            metadata = dict(metadata)
            if metadata:
                from cinerec.entities.movie_metadata import MovieMetadata
            
            for item_id in metadata:
                if not isinstance(item_id, int) or isinstance(item_id, bool):
                    raise ValueError("Item ID must be a positive integer")
                if item_id <= 0:
                    raise ValueError("Item ID must be a positive integer")
                
                movie_metadata = metadata[item_id]
                if not isinstance(movie_metadata, MovieMetadata):
                    raise ValueError("Moviemetadata is not valid")
                if movie_metadata.item_id != item_id:
                    raise InvalidRequestError("Metadata key must match movie item ID")
                if item_id not in catalog_item_ids:
                    raise InvalidRequestError(f"Metadata contains unknown movie {item_id}")
                
        # Fallback model.
        if fallback_model is not None:
            if not isinstance(fallback_model, BaseRecommender):
                raise InvalidRequestError("Fallback model is not valid")
            if not fallback_model.is_fitted:
                raise ModelNotFittedError("Fallback model has not been fitted")
            self._validate_fallback_data(model, fallback_model)
            
        

        

        if not isinstance(ild_require_full_k, bool):
            raise ValueError("ild_require_full_k must be a boolean value")
        self._validate_metric_definitions(plan, all_metric_names, ild_require_full_k)

        ild_metric = None
        if metadata is not None and len(metadata) > 0:
            from cinerec.evaluation.diversity import IntraListDiversityAtk

            ild_metric = IntraListDiversityAtk(
                metadata = metadata,
                catalog_item_ids = catalog_item_ids,
                require_full_k = ild_require_full_k 
            )

        
        user_results: list[UserEvaluationResult] = []
        for user_spec in plan.users:
            user_id = user_spec.user_id
            candidates = (frozenset(plan.universe_item_ids) - frozenset(user_spec.excluded_item_ids))
            user_results.append(self._evaluate_user(
                model=model,
                user_spec=user_spec,
                candidates=candidates,
                relevant_items=positives_by_users[user_id],
                metrics=metrics,
                top_k=plan.top_k,
                visible_history_size=visible_history_by_user.get(user_id, 0),
                ild_metric=ild_metric,
                ild_require_full_k=ild_require_full_k,
                fallback_model=fallback_model,
            ))

        return self._build_report(tuple(user_results), plan, context, all_metric_names)

    @staticmethod
    def _validate_fallback_data(
        model: BaseRecommender, fallback_model: BaseRecommender,
    ) -> None:
        """Both models must receive the same catalog and training observations."""
        primary_data = model.training_data
        fallback_data = fallback_model.training_data
        if (fallback_data.users != primary_data.users
                or fallback_data.movies != primary_data.movies):
            raise InvalidRequestError("Fallback catalog must match the primary catalog")

        primary_events = frozenset(primary_data.interactions)
        fallback_events = frozenset(fallback_data.interactions)
        if fallback_events != primary_events:
            raise InvalidRequestError("Fallback must be fitted on the same training data")

    @staticmethod
    def _validate_metric_definitions(
        plan: EvaluationPlan, metric_names: Sequence[str], require_full_k: bool,
    ) -> None:
        definitions = dict(plan.metric_definition_versions)
        for name in metric_names:
            if name not in definitions:
                raise InvalidRequestError(f"Plan has no definition for metric {name}")

        ild_version = (
            "jaccard_strict_full_k_v1" if require_full_k
            else "jaccard_available_pairs_v1"
        )
        if definitions.get("ild_at_k") != ild_version:
            raise InvalidRequestError(
                f"Plan must declare ild_at_k={ild_version} for this ILD policy"
            )

    @staticmethod
    def _rank_candidates(
        model: BaseRecommender,
        user_id: int,
        candidates: frozenset[int],
        top_k: int,
    ) -> tuple[int, ...]:
        """Rank only the supplied candidates; -inf means the item is unscorable."""
        scored_items: list[tuple[int, float]] = []
        for item_id in sorted(candidates):
            score = model.score(user_id, item_id)
            if type(score) not in (int, float):
                raise InvalidRequestError("Model scores must be numbers, excluding bool")
            if score == float("-inf"):
                continue
            if not isfinite(score):
                raise InvalidRequestError("Model scores must be finite or -inf")
            scored_items.append((item_id, score))

        scored_items.sort(key=lambda entry: (-entry[1], entry[0]))
        return tuple(item_id for item_id, _ in scored_items[:top_k])

    def _evaluate_user(
        self,
        *,
        model: BaseRecommender,
        user_spec: UserEvaluationSpec,
        candidates: frozenset[int],
        relevant_items: frozenset[int],
        metrics: Sequence[RankingMetric],
        top_k: int,
        visible_history_size: int,
        ild_metric: IntraListDiversityAtk | None,
        ild_require_full_k: bool,
        fallback_model: BaseRecommender | None,
    ) -> UserEvaluationResult:
        ranked_items = self._rank_candidates(model, user_spec.user_id, candidates, top_k)
        primary_count = len(ranked_items)
        fallback_count = 0

        if fallback_model is not None and primary_count < top_k:
            remaining_candidates = candidates - frozenset(ranked_items)
            fallback_items = self._rank_candidates(
                fallback_model, user_spec.user_id, remaining_candidates,
                top_k - primary_count,
            )
            ranked_items += fallback_items
            fallback_count = len(fallback_items)

        quality_scores: list[tuple[str, float]] = []
        if user_spec.quality_eligible:
            for metric in metrics:
                score = metric.compute(relevant_items, ranked_items, top_k)
                if (type(score) not in (int, float)
                        or not isfinite(score) or not 0.0 <= score <= 1.0):
                    raise InvalidRequestError(
                        f"Metric {metric.name} must return a finite score in [0, 1]"
                    )
                quality_scores.append((metric.name, float(score)))

        returned_count = len(ranked_items)
        return UserEvaluationResult(
            user_id=user_spec.user_id,
            initial_history_size=user_spec.initial_history_size,
            usable_history_size=user_spec.usable_history_size,
            visible_history_size=visible_history_size,
            candidate_count=user_spec.candidate_count,
            returned_item_ids=ranked_items,
            returned_count=returned_count,
            service_eligible=user_spec.service_eligible,
            service_success=(returned_count == top_k if user_spec.service_eligible else None),
            quality_eligible=user_spec.quality_eligible,
            quality_scores=tuple(quality_scores),
            ild=self._compute_ild(ranked_items, top_k, ild_metric, ild_require_full_k),
            primary_count=primary_count,
            fallback_count=fallback_count,
        )

    @staticmethod
    def _compute_ild(
        ranked_items: tuple[int, ...],
        top_k: int,
        ild_metric: IntraListDiversityAtk | None,
        require_full_k: bool,
    ) -> MetricResult:
        if ild_metric is not None:
            return ild_metric.compute(ranked_items, top_k=top_k)

        # With no metadata, keep the same undefined-status precedence as ILD.
        if top_k < 2:
            status, reason = "undefined_k_too_small", "ILD needs K >= 2"
        elif (require_full_k and len(ranked_items) < top_k) or len(ranked_items) < 2:
            status, reason = "undefined_short_list", "Not enough returned items for ILD"
        else:
            status, reason = "undefined_missing_metadata", "No genre metadata was supplied"
        return MetricResult(
            name="ild_at_k", value=None, status=status, unit="pairs",
            numerator=None, denominator=None, support_count=0, excluded_count=0,
            reason=reason,
        )

    @staticmethod
    def _mean_result(
        name: str,
        values: Sequence[float],
        requested_count: int,
        *,
        undefined_status: str,
        undefined_reason: str,
    ) -> MetricResult:
        """Macro mean: each included user contributes exactly one value."""
        support_count = len(values)
        total = fsum(values) if support_count else None
        return MetricResult(
            name=name,
            value=total / support_count if support_count else None,
            status="ok" if support_count else undefined_status,
            unit="users",
            numerator=total,
            denominator=support_count if support_count else None,
            support_count=support_count,
            excluded_count=requested_count - support_count,
            reason=None if support_count else undefined_reason,
        )

    def _build_report(
        self,
        user_results: tuple[UserEvaluationResult, ...],
        plan: EvaluationPlan,
        context: EvaluationRunContext,
        metric_names: Sequence[str],
    ) -> EvaluationRunReport:
        requested_count = len(plan.requested_user_ids)
        quality_totals = {name: [] for name in metric_names}
        for row in user_results:
            if row.quality_eligible:
                for name, score in row.quality_scores:
                    quality_totals[name].append(score)

        aggregates = [self._mean_result(
            name, quality_totals[name], requested_count,
            undefined_status="undefined_empty_cohort",
            undefined_reason="No requested users have eligible positive items",
        ) for name in metric_names]
        aggregates.append(ServiceCoverageAtK().compute(user_results, plan=plan))
        aggregates.append(self._mean_result(
            "ild_at_k",
            [row.ild.value for row in user_results if row.ild.status == "ok"],
            requested_count,
            undefined_status="undefined_no_comparable_users",
            undefined_reason="No requested users have a defined ILD value",
        ))

        population_counts = (
            ("requested_users", requested_count),
            ("quality_eligible_users", len(plan.quality_user_ids)),
            ("service_eligible_users", len(plan.service_user_ids)),
            ("zero_history_users", sum(row.visible_history_size == 0 for row in user_results)),
            ("no_eligible_positive_users", sum(not row.quality_eligible for row in user_results)),
            ("insufficient_candidate_users", sum(not row.service_eligible for row in user_results)),
            ("served_full_k_users", sum(row.returned_count == plan.top_k for row in user_results)),
            ("fallback_users", sum(row.fallback_count > 0 for row in user_results)),
            ("ild_defined_users", sum(row.ild.status == "ok" for row in user_results)),
            ("short_list_users", sum(row.ild.status == "undefined_short_list" for row in user_results)),
            ("missing_metadata_users", sum(row.ild.status == "undefined_missing_metadata" for row in user_results)),
            ("k_too_small_users", sum(row.ild.status == "undefined_k_too_small" for row in user_results)),
        )
        return EvaluationRunReport(
            schema_version="cinerec.phase2.report.v1",
            context=context,
            top_k=plan.top_k,
            relevance_threshold=plan.relevance_threshold,
            requested_user_ids=plan.requested_user_ids,
            quality_user_ids=plan.quality_user_ids,
            service_user_ids=plan.service_user_ids,
            user_results=user_results,
            aggregates=tuple(aggregates),
            population_counts=population_counts,
        )
