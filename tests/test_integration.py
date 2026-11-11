import io
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import main
from benchmarks import cornac_benchmark
from cinerec.data import DatasetSplits
from cinerec.entities import Interaction
from cinerec.evaluation import MAPAtK, MapAtK, NDCGAtK, PrecisionAtK, RecallAtK
from cinerec.exceptions import InvalidRequestError, ModelNotFittedError
from tests.sample_data import tiny_dataset


class MetricIntegrationTests(unittest.TestCase):
    def test_metric_exports_and_alias(self):
        self.assertIs(MapAtK, MAPAtK)
        self.assertEqual(PrecisionAtK().name, "precision_at_k")
        self.assertEqual(MAPAtK().name, "map_at_k")

    def test_metrics_reject_non_integer_top_k(self):
        for metric in (RecallAtK(), NDCGAtK(), PrecisionAtK(), MAPAtK()):
            for top_k in (True, 1.5, "2", None, 0, -1):
                with self.subTest(metric=metric.name, top_k=top_k):
                    with self.assertRaises(InvalidRequestError):
                        metric.compute(frozenset({10}), [10], top_k)

    def test_map_does_not_count_duplicate_hits(self):
        score = MAPAtK().compute(frozenset({10, 20}), [10, 10, 20], 3)
        self.assertAlmostEqual(score, 5 / 6)
        self.assertLessEqual(score, 1.0)


class CliIntegrationTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.data_dir = Path(folder.name)
        (self.data_dir / "movies.csv").write_text(
            "movieId,title,genres\n1,Phim A,Drama\n2,Phim B,Drama\n3,Phim C,Drama\n",
            encoding="utf-8",
        )
        (self.data_dir / "ratings.csv").write_text(
            "userId,movieId,rating,timestamp\n"
            "1,1,5,1\n1,2,4,2\n2,2,4,3\n2,3,5,4\n",
            encoding="utf-8",
        )

    def test_both_models_run_from_csv_to_recommendations(self):
        for model_name in ("popularity", "item_knn"):
            output = io.StringIO()
            with redirect_stdout(output):
                exit_code = main.run([
                    "--data-dir", str(self.data_dir), "--user-id", "1",
                    "--top-k", "1", "--model", model_name,
                ])
            self.assertEqual(exit_code, 0)
            self.assertIn("Phim C", output.getvalue())
            self.assertNotIn("Phim A", output.getvalue())
            self.assertNotIn("Phim B", output.getvalue())

    def test_unknown_user_is_a_reported_cli_error(self):
        error_output = io.StringIO()
        with redirect_stderr(error_output):
            exit_code = main.run([
                "--data-dir", str(self.data_dir), "--user-id", "999",
            ])
        self.assertEqual(exit_code, 1)
        self.assertIn("UnknownUserError", error_output.getvalue())


class FakeCornacDatasetFactory:
    def from_uir(self, events, seed):
        users = sorted({event[0] for event in events})
        items = sorted({event[1] for event in events})
        return SimpleNamespace(
            uid_map={value: index for index, value in enumerate(users)},
            iid_map={value: index for index, value in enumerate(items)},
        )


class FakeCornacModel:
    seed = 42

    def __init__(self):
        self.calls = []
        self.offset = 0

    def fit(self, train_set):
        self.train_set = train_set

    def score(self, user_index):
        self.calls.append(user_index)
        return [1 + self.offset, 2 + self.offset, 3 + self.offset, 4 + self.offset]


class BenchmarkIntegrationTests(unittest.TestCase):
    def test_population_counts_keep_cold_users_and_cold_items_separate(self):
        data = tiny_dataset()
        train = data.with_interactions((Interaction(1, 1, 5.0), Interaction(2, 2, 4.0)))
        test = data.with_interactions((
            Interaction(1, 2, 4.0),
            Interaction(3, 1, 5.0),
            Interaction(2, 3, 5.0),
            Interaction(1, 4, 2.0),
        ))
        splits = DatasetSplits(train, data.with_interactions(()), test)
        counts = cornac_benchmark.evaluation_counts(splits, 4.0)
        self.assertEqual(counts["test_users"], 3)
        self.assertEqual(counts["test_users_without_train_history"], 1)
        self.assertEqual(counts["test_users_without_eligible_positives"], 1)
        self.assertEqual(counts["evaluated_users"], 1)
        self.assertEqual(counts["eligible_positive_pairs"], 1)
        self.assertEqual(counts["positive_pairs_excluded_cold_items"], 1)

    def make_adapter(self, engine):
        with patch.object(cornac_benchmark, "cornac", object()):
            return cornac_benchmark.CornacRecommenderAdapter(engine)

    def test_adapter_scores_and_caches_without_using_test_data(self):
        engine = FakeCornacModel()
        adapter = self.make_adapter(engine)
        with self.assertRaises(ModelNotFittedError):
            adapter.score(1, 1)
        with patch.object(cornac_benchmark, "CornacDataset", FakeCornacDatasetFactory()):
            adapter.fit(tiny_dataset())
            self.assertEqual(adapter.score(1, 1), 1.0)
            self.assertEqual(adapter.score(1, 2), 2.0)
            self.assertEqual(engine.calls, [0])
            self.assertEqual(adapter.score(2, 3), 3.0)
            self.assertEqual(engine.calls, [0, 1])
            self.assertEqual(adapter.score(3, 1), float("-inf"))
            engine.offset = 10
            adapter.fit(tiny_dataset())
            self.assertEqual(adapter.score(1, 1), 11.0)
            self.assertEqual(engine.calls, [0, 1, 0])

    def test_adapter_does_not_hide_engine_errors(self):
        engine = FakeCornacModel()
        adapter = self.make_adapter(engine)
        with patch.object(cornac_benchmark, "CornacDataset", FakeCornacDatasetFactory()):
            adapter.fit(tiny_dataset())
        with patch.object(engine, "score", side_effect=RuntimeError("Loi engine")):
            with self.assertRaisesRegex(RuntimeError, "Loi engine"):
                adapter.score(1, 1)

    def test_real_data_error_never_falls_back_to_mock(self):
        output = io.StringIO()
        error_output = io.StringIO()
        with tempfile.TemporaryDirectory() as folder:
            with patch("sys.argv", ["cornac_benchmark.py", "--data-dir", folder]):
                with redirect_stdout(output), redirect_stderr(error_output):
                    with self.assertRaises(SystemExit) as error:
                        cornac_benchmark.main()
        self.assertEqual(error.exception.code, 2)
        self.assertNotIn("mock data", output.getvalue())
        self.assertIn("dataset that", error_output.getvalue())
