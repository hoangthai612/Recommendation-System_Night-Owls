from collections.abc import Sequence
from cinerec.data import DatasetSplits
from cinerec.models import BaseRecommender
from cinerec.evaluation.metrics import RankingMetric
from cinerec.evaluation.results import EvaluationRunContext, ExperimentReport
from cinerec.evaluation.protocols import build_evaluation_plan
from cinerec.evaluation.detailed_evaluator import DetailedEvaluator


class EvaluationRunner:
    def run(
        self,
        model: BaseRecommender,
        splits: DatasetSplits,
        metrics: Sequence[RankingMetric],
        *,
        context: EvaluationRunContext,
        metadata = None,
        top_k: int = 10,
        relevance_threshold: float | int = 4.0,
    ) -> ExperimentReport:  

        

        model.fit(splits.train)
        metric_definition_versions = {
            metric.name: "v1"
            for metric in metrics
        }

        metric_definition_versions.update({
            "service_coverage_at_k": "v1",
            "ild_at_k": "jaccard_strict_full_k_v1"
        })

        plan, target = build_evaluation_plan(
            reference_train = splits.train,
            test_data = splits.test,
            protocol_version = context.protocol_name,
            metric_definition_versions = metric_definition_versions,
            top_k = top_k,
            relevance_threshold = relevance_threshold
        )

        # Evaluation
        evaluator = DetailedEvaluator()
        run_report = evaluator.evaluate(
            model = model,
            plan = plan,
            targets = target,
            metrics = metrics, 
            context = context, 
            metadata = metadata,
            ild_require_full_k = True
        )

        


        # Experiment Report
        experiment_report = ExperimentReport(
            schema_version = "cinerec.phase2.experiment.v1",
            manifest = {
                "model_name": context.model_name,
                "protocol_name": context.protocol_name,
                "top_k": top_k,
                "relevance_threshold": relevance_threshold
            },
            plan = plan,
            runs = (run_report, )
        )

        return experiment_report
