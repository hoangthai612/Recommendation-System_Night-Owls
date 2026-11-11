from collections.abc import Sequence
from math import isfinite

from cinerec.data.dataset import InteractionDataset
from cinerec.evaluation.metrics import RankingMetric
from cinerec.exceptions import (InvalidRequestError, ModelNotFittedError, InvalidDataError)
from cinerec.models import BaseRecommender
from cinerec.services.recommendation_service import RecommendationService


class Evaluator:
    """Member C implements one shared candidate policy for all benchmark models."""

    def __init__(self, *, relevance_threshold: float = 4.0) -> None:
        if type(relevance_threshold) not in (int, float) or not isfinite(relevance_threshold) or relevance_threshold <= 0:
            raise InvalidRequestError("relevance_threshold must be finite and positive")
        self.relevance_threshold = float(relevance_threshold)

    def evaluate(
        self,
        model: BaseRecommender,
        test_data: InteractionDataset,
        metrics: Sequence[RankingMetric],
        *,
        top_k: int,
    ) -> dict[str, float]:
        
        if type(top_k) is not int or top_k <= 0:
            raise InvalidRequestError("Top K must be a positive integer")
        if not model.is_fitted:
            raise ModelNotFittedError("Model has not been fitted")
        if len(metrics) == 0:
            raise InvalidRequestError("Metrics length must be positive")
        
        metrics_names =[metric.name for metric in metrics]
        if len(set(metrics_names)) != len(metrics_names):
            raise InvalidRequestError("Duplicate in metric names")
        
        training_dataset = model.training_data
        if test_data.users != training_dataset.users or test_data.movies != training_dataset.movies:
            raise InvalidDataError("Training catalog must match test catalog")
        
        train_film_id = {event.item_id for event in training_dataset.interactions}

        # Training Data
        train_seen = {}
        for event in training_dataset.interactions:
            if event.user_id not in train_seen:
                train_seen[event.user_id] = {event.item_id}
            else:
                train_seen[event.user_id].add(event.item_id)
        
        # Test Data
        test_user_event = {}
        for event in test_data.interactions:
            if event.user_id not in test_user_event:
                test_user_event[event.user_id] = [event]
            else:
                test_user_event[event.user_id].append(event)
        

        model_name = model.__class__.__name__ 
        service = RecommendationService({model_name: model})
        metrics_total_scores = {metric.name: 0.0 for metric in metrics}
        valid_user_counts = 0

        for user in train_seen:
            user_events = test_user_event.get(user, [])
            if not user_events:
                continue

            recommendations = service.recommend(user, top_k, model_name)
            movie_id_recommendations = [recommendation.movie.item_id for recommendation in recommendations]

            relevant_items = frozenset(
                event.item_id for event in user_events if event.rating >= self.relevance_threshold
                and event.item_id in train_film_id
                and event.item_id not in train_seen[user]
            )

            if len(relevant_items) == 0:
                continue

            valid_user_counts += 1

            for metric in metrics:
                score = metric.compute(relevant_items, movie_id_recommendations, top_k)
                metrics_total_scores[metric.name] += score


        if valid_user_counts == 0:
            raise InvalidRequestError("No users with relevant test items")
        
        return {the_metric_name: metrics_total_scores[the_metric_name] / valid_user_counts for the_metric_name in metrics_total_scores}
