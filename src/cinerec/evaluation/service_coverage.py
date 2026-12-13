from __future__ import annotations
from typing import Sequence, List
from cinerec.evaluation.results import UserEvaluationResult, MetricResult
from cinerec.evaluation.protocols import EvaluationPlan


class ServiceCoverageAtK:

    @property
    def name(self) -> str:
        return "service_coverage_at_k"
    
    def compute(self, user_results: Sequence[UserEvaluationResult], *, plan: EvaluationPlan) -> MetricResult:
        
        if len(user_results) == 0:
            raise ValueError("User data is empty")
        if not all(isinstance(user_evaluation_result, UserEvaluationResult) for user_evaluation_result in user_results):
            raise ValueError("User evaluation result is not valid")
        
        if not isinstance(plan, EvaluationPlan):
            raise ValueError(f"Plan must be an EvaluationPlan")
        
        top_k: int = plan.top_k
        if not isinstance(top_k, int) or isinstance(top_k, bool):
            raise ValueError("Top K must be a positive integer")
        if top_k <= 0:
            raise ValueError("Top K must be positive")  

        user_ids = [row.user_id for row in user_results]
        if len(user_ids) != len(set(user_ids)):
            raise ValueError("User results contains duplicating user_id")
        
        if len(user_ids) != len(plan.requested_user_ids):
            raise ValueError("Results must contain all user ids in the plan")
        if set(user_ids) != set(plan.requested_user_ids):
            raise ValueError("User ID of user_results must be completely equal to users in requested_user_ids")
        

        spec_by_user = {}   # Mapping user_id: plan.users (user_spec)
        for user_spec in plan.users:
            if user_spec.user_id not in spec_by_user:
                spec_by_user[user_spec.user_id] = user_spec
        universe_items = set(plan.universe_item_ids)

        service_ids = set(plan.service_user_ids)
        valid_users = []

        for user_result in user_results:
            spec = spec_by_user[user_result.user_id]
            allowed_items = universe_items - spec.excluded_item_ids 

            if len(allowed_items) != spec.candidate_count or user_result.candidate_count != spec.candidate_count:
                raise ValueError("Candidates of the user is not valid")

            if user_result.returned_count > top_k:
                raise ValueError("Returned count exceeds top K")
            
            if not set(user_result.returned_item_ids).issubset(allowed_items):
                raise ValueError("Returned movies are not valid")
            
            eligible = spec.candidate_count >= top_k 
            if spec.service_eligible != eligible or user_result.service_eligible != eligible or (user_result.user_id in service_ids) != eligible:
                raise ValueError("Service eligibility does not match the plan")
            
            expected_success = (
                user_result.returned_count == top_k if eligible else None
            )

            if user_result.service_success is not expected_success:
                raise ValueError("Service success does not match the returned count")
            if eligible:
                valid_users.append(user_result)

        eligible_count = len(valid_users)
        if eligible_count == 0:
            return MetricResult(
                name = self.name, 
                value = None, 
                status = "undefined_empty_cohort",
                unit = "users",
                numerator = None,
                denominator = None,
                support_count = 0,
                excluded_count = len(user_results),
                reason = "No users have at least K candidates"
            )
        
        success_count = 0
        for user_result in valid_users:
            if user_result.returned_count == top_k:
                success_count += 1
        
        return MetricResult(
            name = self.name, 
            value = success_count / eligible_count,
            status = "ok",
            unit = "users",
            numerator = success_count,
            denominator = eligible_count,
            support_count = eligible_count,
            excluded_count = len(user_results) - eligible_count,
            reason = None
        )
