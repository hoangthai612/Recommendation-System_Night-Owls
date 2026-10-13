import unittest

from cinerec.evaluation import Evaluator, NDCGAtK, RecallAtK
from cinerec.exceptions import InvalidRequestError


class EvaluationContractTests(unittest.TestCase):
    def test_metric_names_are_stable(self) -> None:
        self.assertEqual(RecallAtK().name, "recall_at_k")
        self.assertEqual(NDCGAtK().name, "ndcg_at_k")

    def test_evaluator_rejects_invalid_threshold(self) -> None:
        with self.assertRaises(InvalidRequestError):
            Evaluator(relevance_threshold=float("nan"))

    def test_metric_placeholders_do_not_claim_to_work(self) -> None:
        for metric in (RecallAtK(), NDCGAtK()):
            with self.assertRaises(NotImplementedError):
                metric.compute(frozenset({2}), [2], 1)

    @unittest.skip("C implements metric examples with hand-calculated expected values")
    def test_recall_and_ndcg_examples(self) -> None:
        pass

    @unittest.skip("C implements Evaluator and test-vs-train leakage checks")
    def test_evaluator_uses_only_held_out_labels(self) -> None:
        pass

