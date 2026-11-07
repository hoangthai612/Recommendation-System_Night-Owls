import unittest
import math
from cinerec.evaluation import Evaluator, NDCGAtK, RecallAtK, PrecisionAtK, MapAtK
from cinerec.exceptions import InvalidRequestError, ModelNotFittedError
from tests.sample_data import tiny_dataset, FixedRecommender
from cinerec.data import InteractionDataset
from cinerec.entities import Interaction
class EvaluationContractTests(unittest.TestCase):
    def test_metric_names_are_stable(self) -> None:
        self.assertEqual(RecallAtK().name, "recall_at_k")
        self.assertEqual(NDCGAtK().name, "ndcg_at_k")

    def test_evaluator_rejects_invalid_threshold(self) -> None:
        with self.assertRaises(InvalidRequestError):
            Evaluator(relevance_threshold=float("nan"))
            
    
    def test_recall_and_ndcg_examples(self) -> None:
        recall = RecallAtK()
        ndcg = NDCGAtK()
        relevant = frozenset({10, 20})
        ranked = [10, 30, 20, 40, 50]

        # test with top_k = 1
        self.assertAlmostEqual(recall.compute(relevant, ranked, top_k = 1), 0.5, places = 2)
        self.assertAlmostEqual(ndcg.compute(relevant, ranked, top_k = 1), 1.0, places = 3)

        # test with top_k = 2
        self.assertAlmostEqual(recall.compute(relevant, ranked, top_k = 2), 0.5, places = 2)
        idcgk_2 = 1 / math.log2(2) + 1 / math.log2(3)
        self.assertAlmostEqual(ndcg.compute(relevant, ranked, top_k = 2), 1 / idcgk_2, places = 5)

        # test with top_k = 3
        self.assertAlmostEqual(recall.compute(relevant, ranked, top_k = 3), 1.0, places = 2)
        idcgk_3 = 1.5 / (1.0 + 1 / math.log2(3))
        self.assertAlmostEqual(ndcg.compute(relevant, ranked, top_k = 3), idcgk_3, places = 5)

        with self.assertRaises(InvalidRequestError):
            recall.compute(relevant, ranked, top_k = 0)
        with self.assertRaises(InvalidRequestError):
            ndcg.compute(relevant, ranked, top_k = -1)

            

    def test_precision_and_ndcg_examples(self) -> None:
        precision = PrecisionAtK()
        map = MapAtK() 
        relevant = frozenset({10, 20})
        ranked = [10, 30, 20, 40, 50]

        # test with top_k = 1
        self.assertAlmostEqual(precision.compute(relevant, ranked, top_k = 1), 1.0, places = 2)
        self.assertAlmostEqual(map.compute(relevant, ranked, top_k = 1), 1.0)

        # test with top_k = 2
        self.assertAlmostEqual(precision.compute(relevant, ranked, top_k = 2), 0.5, places = 2)
        self.assertAlmostEqual(map.compute(relevant, ranked, top_k = 2), 0.5, places = 2)

        # test with top_k = 3
        self.assertAlmostEqual(precision.compute(relevant, ranked, top_k = 3), 2 / 3, places = 5)
        self.assertAlmostEqual(map.compute(relevant, ranked, top_k = 3), 5 / 6, places = 5)

        with self.assertRaises(InvalidRequestError):
            precision.compute(relevant, ranked, top_k = 0)
        
        with self.assertRaises(InvalidRequestError):
            map.compute(relevant, ranked, top_k = -1)
        

    
    def test_evaluator_uses_only_held_out_labels(self) -> None:
        
        base_dataset = tiny_dataset()
        train_data = base_dataset.with_interactions((
            Interaction(1, 1, 5.0),
            Interaction(2, 2, 4.7),
            Interaction(2, 3, 4.5),
            Interaction(3, 2, 4.55),
            Interaction(1, 2, 4.21)
        ))

        test_data = base_dataset.with_interactions((
            Interaction(1, 1, 4.2),
            Interaction(2, 3, 4.1),
            Interaction(2, 1, 3.0),
            Interaction(3, 2, 4.95),
            Interaction(1, 3, 4.75)
        ))
        
        
        model = FixedRecommender()
        evaluator = Evaluator(relevance_threshold = 4.0)
        metrics = [RecallAtK(), NDCGAtK(), PrecisionAtK()]

        with self.assertRaises(ModelNotFittedError):
            evaluator.evaluate(model, test_data, metrics, top_k = 2)

        model.fit(train_data)
        with self.assertRaises(InvalidRequestError):
            evaluator.evaluate(model, test_data, metrics, top_k = 0)
        
        scores = evaluator.evaluate(model, test_data, metrics, top_k=2)
        self.assertAlmostEqual(scores["recall_at_k"], 1.0)
        self.assertAlmostEqual(scores["ndcg_at_k"], 1.0)


