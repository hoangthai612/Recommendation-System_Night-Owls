from dataclasses import dataclass
import math
from collections.abc import Mapping
from types import MappingProxyType
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from cinerec.evaluation.protocols import EvaluationPlan

@dataclass(frozen = True, slots = True)
class MetricResult:
    name: str
    value: float | None
    status: str
    unit: str       # Users or Pairs
    numerator: float | int | None
    denominator: float | int | None
    support_count: int
    excluded_count: int
    reason: str | None


    
    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or len(self.name.strip()) == 0:
            raise ValueError("name must be a non-empty string")

        if not isinstance(self.value, (float, type(None))) or (isinstance(self.value, float) and not math.isfinite(self.value)):
            raise ValueError("value must be a finite float or a None value")

        if not isinstance(self.status, str) or len(self.status.strip()) == 0:
            raise ValueError("status must be a non-empty string")

        if self.status == "ok" and self.value is None:
            raise ValueError("if status is ok, the value must be a detailed finite float")

        if not isinstance(self.unit, str) or len(self.unit.strip()) == 0:
            raise ValueError("unit must be a non-empty string")

        if self.numerator is not None:
            if (
                isinstance(self.numerator, bool)
                or not isinstance(self.numerator, (int, float))
                or not math.isfinite(self.numerator)
                or self.numerator < 0
            ):
                raise ValueError("numerator phải là số hữu hạn không âm hoặc None")

        if self.denominator is not None:
            if (
                isinstance(self.denominator, bool)
                or not isinstance(self.denominator, (int, float))
                or not math.isfinite(self.denominator)
                or self.denominator <= 0
            ):
                raise ValueError("denominator phải là số hữu hạn dương hoặc None")
        

        if not isinstance(self.support_count, int) or isinstance(self.support_count, bool) or self.support_count < 0:
            raise ValueError("support count must be a finite and non-negative integer")

        if not isinstance(self.excluded_count, int) or isinstance(self.excluded_count, bool) or self.excluded_count < 0:
            raise ValueError("excluded count must be a finite and non-negative integer")

        if self.reason is not None and (not isinstance(self.reason, (str, type(None))) or len(self.reason.strip()) <= 0):
            raise ValueError("reason must be a non-empty string or a None value")        




@dataclass(frozen = True, slots = True)
class UserEvaluationResult:
    user_id: int

    initial_history_size: int
    usable_history_size: int
    visible_history_size: int 

    candidate_count: int    # users conditionally valid
    returned_item_ids: tuple[int, ...]
    returned_count: int

    service_eligible: bool
    service_success: bool | None

    quality_eligible: bool
    quality_scores: tuple[tuple[str, int | float], ...]

    ild: MetricResult
    primary_count: int
    fallback_count: int


    def __post_init__(self) -> None:
        if not isinstance(self.user_id, int) or isinstance(self.user_id, bool) or self.user_id <= 0:
            raise ValueError("user_id must be a positive integer")

        for field_name in (
            "initial_history_size",
            "usable_history_size",
            "visible_history_size",
            "candidate_count",
            "returned_count",
            "primary_count",
            "fallback_count",
        ):
            value = getattr(self, field_name)
            if not isinstance(value, int) or isinstance(value, bool) or value < 0:
                raise ValueError(f"{field_name} must be a non-negative integer")

        if not isinstance(self.returned_item_ids, tuple):
            raise ValueError("returned_item_ids must be a tuple of positive integers")
        if not all(
            isinstance(item_id, int) and not isinstance(item_id, bool) and item_id > 0
            for item_id in self.returned_item_ids
        ):
            raise ValueError("returned_item_ids must contain only positive integer IDs")
        if len(set(self.returned_item_ids)) != len(self.returned_item_ids):
            raise ValueError("returned_item_ids must not contain duplicate IDs")

        if self.returned_count != len(self.returned_item_ids):
            raise ValueError("returned_count must match len(returned_item_ids)")
        if self.primary_count + self.fallback_count != self.returned_count:
            raise ValueError("primary_count + fallback_count must match returned_count")
        if self.returned_count > self.candidate_count:
            raise ValueError("returned_count must not exceed candidate_count")

        if not isinstance(self.service_eligible, bool):
            raise ValueError("service_eligible must be a boolean")
        if self.service_eligible:
            if not isinstance(self.service_success, bool):
                raise ValueError("service_success must be a boolean for eligible users")
        elif self.service_success is not None:
            raise ValueError("service_success must be None for ineligible users")

        if not isinstance(self.quality_eligible, bool):
            raise ValueError("quality_eligible must be a boolean")
        if not isinstance(self.quality_scores, tuple):
            raise ValueError("quality_scores must be a tuple of metric-name/score pairs")

        metric_names = set()
        for entry in self.quality_scores:
            if not isinstance(entry, tuple) or len(entry) != 2:
                raise ValueError("each quality_scores entry must be a tuple of length 2")
            metric_name, score = entry
            if not isinstance(metric_name, str) or not metric_name.strip():
                raise ValueError("quality metric names must be non-empty strings")
            if metric_name in metric_names:
                raise ValueError("quality_scores must not contain duplicate metric names")
            metric_names.add(metric_name)
            if (
                not isinstance(score, (int, float))
                or isinstance(score, bool)
                or (isinstance(score, float) and not math.isfinite(score))
            ):
                raise ValueError("quality scores must be finite numbers, excluding bool")

        if not self.quality_eligible and self.quality_scores:
            raise ValueError("quality_scores must be empty for quality-ineligible users")
        if not isinstance(self.ild, MetricResult):
            raise ValueError("ild must be a MetricResult")
        

@dataclass(frozen = True, slots = True)
class EvaluationRunContext:
    run_id: str
    protocol_name: str 
    condition_name: str 
    model_name: str 
    mask_seed: int | None
    training_seed: int | None
    feedback_budget: int | None

    
    def __post_init__(self) -> None:
        
        # run_id 
        if not isinstance(self.run_id, str) or len(self.run_id.strip()) == 0:
            raise ValueError(f"{self.run_id} must be a non-empty string")

        # protocol_name
        if not isinstance(self.protocol_name, str) or len(self.protocol_name.strip()) == 0:
            raise ValueError(f"{self.protocol_name} must be a non-empty string")
        
        # condition_name
        if not isinstance(self.condition_name, str) or len(self.condition_name.strip()) == 0:
            raise ValueError(f"{self.condition_name} must be a non-empty string")

        # model_name
        if not isinstance(self.model_name, str) or len(self.model_name.strip()) == 0:
            raise ValueError(f"{self.model_name} must be a non-empty string")
        
        # mask_seed
        if not isinstance(self.mask_seed, (int, type(None))) or isinstance(self.mask_seed, bool):
            raise ValueError(f"Mask seed must be a non-negative integer")
        if self.mask_seed:
            if self.mask_seed < 0:
                raise ValueError(f"Mask seed must be a non-negative integer")
        
        # training seed
        if not isinstance(self.training_seed, (int, type(None))) or isinstance(self.training_seed, bool):
            raise ValueError(f"Training seed must be a non-negative integer")
        if self.training_seed:
            if self.training_seed < 0:
                raise ValueError(f"Training seed must be a non-negative integer")
            

        # feedback budget
        if not isinstance(self.feedback_budget, (int, type(None))) or isinstance(self.feedback_budget, bool):
            raise ValueError(f"Feedback budget must be a non-negative integer")
        if self.feedback_budget:
            if self.feedback_budget < 0:
                raise ValueError(f"Feedback budget must be a non-negative integer")
            

        
@dataclass(frozen = True, slots = True)
class EvaluationRunReport:
    schema_version: str
    context: EvaluationRunContext
    top_k: int
    relevance_threshold: float | int
    requested_user_ids: tuple[int, ...]
    quality_user_ids: tuple[int, ...]
    service_user_ids: tuple[int, ...]
    user_results: tuple[UserEvaluationResult, ...]
    aggregates: tuple[MetricResult, ...]
    population_counts: tuple[tuple[str, int], ...]


    def __post_init__(self):

        # schema version
        if not isinstance(self.schema_version, str):
            raise ValueError("Schema version must be a non-empty string")
        if len(self.schema_version.strip()) == 0:
            raise ValueError("Schema version must be a non-empty string")
        

        # context
        if not isinstance(self.context, EvaluationRunContext):
            raise ValueError("Context is not valid")
        
        # top_k
        if not isinstance(self.top_k, int) or isinstance(self.top_k, bool):
            raise ValueError("Top K must be a positive integer")
        if self.top_k <= 0:
            raise ValueError("Top K must be a positive integer")
        
        # relevance_threshold
        if not isinstance(self.relevance_threshold, (float, int)) or isinstance(self.relevance_threshold, bool):
            raise ValueError("Relevance threshold must be a finite non-negative float or integer")
        if self.relevance_threshold < 0 or (
            isinstance(self.relevance_threshold, float) and not math.isfinite(self.relevance_threshold)
        ):
            raise ValueError("Relevance threshold must be a finite non-negative float or integer")
        
        
        # requested_user_ids
        if not isinstance(self.requested_user_ids, tuple):
            raise ValueError("requested_user_ids must be a tuple")
        
        if not all(isinstance(user_id, int) and not isinstance(user_id, bool) for user_id in self.requested_user_ids):
            raise ValueError("User ID must be a positive integer")
        if not all(user_id > 0 for user_id in self.requested_user_ids):
            raise ValueError("User ID must be a positive integer")
        if len(self.requested_user_ids) != len(set(self.requested_user_ids)):
            raise ValueError("User IDs duplicate")
        
        requested_users = set(self.requested_user_ids)

        

        # quality_user_ids
        if not isinstance(self.quality_user_ids, tuple):
            raise ValueError("quality_user_ids must be a tuple")
        
        if not all(isinstance(user_id, int) and not isinstance(user_id, bool) for user_id in self.quality_user_ids):
            raise ValueError("User ID must be a positive integer")
        if not all(user_id > 0 for user_id in self.quality_user_ids):
            raise ValueError("User ID must be a positive integer")
        if len(self.quality_user_ids) != len(set(self.quality_user_ids)):
            raise ValueError("User IDS duplicate")
        
        if not set(self.quality_user_ids).issubset(requested_users):
            raise ValueError("Quality user ids not valid")
        

        # service_user_ids
        if not isinstance(self.service_user_ids, tuple):
            raise ValueError("service_user_ids must be a tuple")
        
        if not all(isinstance(user_id, int) and not isinstance(user_id, bool) for user_id in self.service_user_ids):
            raise ValueError("User ID must be a positive integer")
        if not all(user_id > 0 for user_id in self.service_user_ids):
            raise ValueError("User ID must be a positive integer")
        if len(self.service_user_ids) != len(set(self.service_user_ids)):
            raise ValueError("User IDs duplicate")
        
        if not set(self.service_user_ids).issubset(requested_users):
            raise ValueError("Service user ids not valid")


        # user_results
        if not isinstance(self.user_results, tuple):
            raise ValueError("User results must be a tuple of UserEvaluationResult")
        if not all(isinstance(user_result, UserEvaluationResult) for user_result in self.user_results):
            raise ValueError("User results are not valid")
        
        row_ids = [row.user_id for row in self.user_results]
        if len(row_ids) != len(set(row_ids)):
            raise ValueError("Row ids are not valid")
        if set(row_ids) != requested_users:
            raise ValueError("Row IDs must cover exactly the requested users")

        quality_users = {row.user_id for row in self.user_results if row.quality_eligible}
        if set(self.quality_user_ids) != quality_users:
            raise ValueError("quality_user_ids must match quality-eligible result rows")
        service_users = {row.user_id for row in self.user_results if row.service_eligible}
        if set(self.service_user_ids) != service_users:
            raise ValueError("service_user_ids must match service-eligible result rows")

        for row in self.user_results:
            if row.returned_count > self.top_k:
                raise ValueError("returned_count must not exceed report top_k")
            eligible = row.candidate_count >= self.top_k
            if row.service_eligible != eligible:
                raise ValueError("service_eligible must match candidate_count >= report top_k")
            expected_success = row.returned_count == self.top_k if eligible else None
            if row.service_success is not expected_success:
                raise ValueError("service_success must match whether an eligible user received top_k items")


        # aggregates
        if not isinstance(self.aggregates, tuple):
            raise ValueError("Aggregates must be a tuple of MetricResult")
        if not all(isinstance(result, MetricResult) for result in self.aggregates):
            raise ValueError("Aggregates not valid")
        metric_names = [result.name for result in self.aggregates]
        if len(metric_names) != len(set(metric_names)):
            raise ValueError("Aggregates must not contain duplicate metric names")
        


        # population_counts
        if not isinstance(self.population_counts, tuple):
            raise ValueError("Population counts must be a tuple")
        if not all(isinstance(population_count, tuple) for population_count in self.population_counts):
            raise ValueError("Population counts not valid")
        
        population_names = set()
        expected_counts = {
            "requested_users": len(self.requested_user_ids),
            "quality_eligible_users": len(self.quality_user_ids),
            "service_eligible_users": len(self.service_user_ids),
        }
        for population_count in self.population_counts:
            if len(population_count) != 2:
                raise ValueError("Population counts not valid")
            state_user, counted_users = population_count

            if not isinstance(state_user, str) or len(state_user.strip()) == 0:
                raise ValueError("State user must be a non-empty user")
            if not isinstance(counted_users, int) or isinstance(counted_users, bool):
                raise ValueError("Counted users must be non-negative integers")
            if counted_users < 0:
                raise ValueError("Counted users must be non-negative integers")
            if state_user in population_names:
                raise ValueError("Population counts must not contain duplicate names")
            population_names.add(state_user)
            if state_user in expected_counts and counted_users != expected_counts[state_user]:
                raise ValueError(f"{state_user} must match the number of users in its report cohort")
        
            
        
        

        

        






def _freeze_manifest(value: object, ancestors: frozenset[int] = frozenset()) -> object:
    """Copy JSON-compatible configuration so callers cannot change a report."""
    if value is None or type(value) in (str, bool, int):
        return value
    if type(value) is float:
        if not math.isfinite(value):
            raise ValueError("manifest must not contain NaN or infinity")
        return value
    if isinstance(value, (Mapping, list, tuple)):
        if id(value) in ancestors:
            raise ValueError("manifest must not contain circular references")
        ancestors = ancestors | {id(value)}
        if isinstance(value, Mapping):
            if any(not isinstance(key, str) for key in value):
                raise ValueError("manifest keys must be strings")
            return MappingProxyType({
                key: _freeze_manifest(item, ancestors) for key, item in value.items()
            })
        return tuple(_freeze_manifest(item, ancestors) for item in value)
    raise ValueError("manifest must contain only JSON-compatible values")


@dataclass(frozen=True, slots=True)
class ExperimentReport:
    """A configuration, a fixed plan and its run reports; no retention fields."""

    schema_version: str
    manifest: Mapping[str, object]
    plan: "EvaluationPlan"
    runs: tuple[EvaluationRunReport, ...]

    def __post_init__(self) -> None:
        from cinerec.evaluation.protocols import EvaluationPlan

        if not isinstance(self.schema_version, str) or not self.schema_version.strip():
            raise ValueError("schema_version must be a non-empty string")
        if not isinstance(self.manifest, Mapping):
            raise ValueError("manifest must be a mapping of configuration names to JSON values")
        if not isinstance(self.plan, EvaluationPlan):
            raise ValueError("plan must be an EvaluationPlan")
        if not isinstance(self.runs, tuple) or not self.runs:
            raise ValueError("runs must be a non-empty tuple of EvaluationRunReport objects")
        if not all(isinstance(run, EvaluationRunReport) for run in self.runs):
            raise ValueError("runs must contain only EvaluationRunReport objects")
        run_ids = [run.context.run_id for run in self.runs]
        if len(run_ids) != len(set(run_ids)):
            raise ValueError("experiment run IDs must be unique")

        specs = {spec.user_id: spec for spec in self.plan.users}
        universe = frozenset(self.plan.universe_item_ids)
        for run in self.runs:
            if run.top_k != self.plan.top_k or run.relevance_threshold != self.plan.relevance_threshold:
                raise ValueError("all runs must use the plan's top_k and relevance_threshold")
            for field_name in ("requested_user_ids", "quality_user_ids", "service_user_ids"):
                if set(getattr(run, field_name)) != set(getattr(self.plan, field_name)):
                    raise ValueError(f"run {field_name} must match the fixed plan")
            for row in run.user_results:
                spec = specs[row.user_id]
                candidates = universe - spec.excluded_item_ids
                if row.candidate_count != spec.candidate_count or len(candidates) != spec.candidate_count:
                    raise ValueError("run candidate counts must match the plan")
                if not set(row.returned_item_ids).issubset(candidates):
                    raise ValueError("returned items must belong to the plan's candidates")
                if (row.initial_history_size, row.usable_history_size) != (
                    spec.initial_history_size, spec.usable_history_size,
                ):
                    raise ValueError("original and usable history counts must match the plan")
                if row.visible_history_size > row.usable_history_size:
                    raise ValueError("visible history must not exceed usable history")

        object.__setattr__(self, "manifest", _freeze_manifest(self.manifest))
        
