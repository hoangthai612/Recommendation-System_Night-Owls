from dataclasses import dataclass
import math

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
        
        
