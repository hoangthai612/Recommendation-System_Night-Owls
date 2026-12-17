import csv
import io
import json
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


class CliPhase2WorkflowTests(unittest.TestCase):
    """End-to-end CLI tests for fit, recommend (--load-model/--format/--fallback), evaluate, tune, compare."""

    def setUp(self) -> None:
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.data_dir = self.root / "ml_small"
        self.data_dir.mkdir()

        movie_lines = ["movieId,title,genres"]
        for mid in range(1, 13):
            # Include a comma in one title to test CSV escaping as well.
            title = f"Movie, Part {mid}" if mid == 1 else f"Movie {mid}"
            movie_lines.append(f'{mid},"{title}",Drama')
        (self.data_dir / "movies.csv").write_text("\n".join(movie_lines) + "\n", encoding="utf-8")

        # 3 users x 10 ratings each -> 8 train, 1 validation, 1 test per user (seed=42).
        # User 4 has 1 rating -> stays in train only (cold/sparse in knn if no overlap).
        rating_lines = ["userId,movieId,rating,timestamp"]
        ts = 1000
        for uid in (1, 2, 3):
            for mid in range(1, 11):
                rating = 5.0 if mid % 2 == 0 else 4.5
                rating_lines.append(f"{uid},{mid},{rating},{ts}")
                ts += 1
        rating_lines.append(f"4,12,5.0,{ts}")
        (self.data_dir / "ratings.csv").write_text("\n".join(rating_lines) + "\n", encoding="utf-8")

    def test_fit_then_recommend_with_load_model_works_with_or_without_data_dir(self) -> None:
        model_path = self.root / "artifacts" / "knn.pkl"

        fit_out = io.StringIO()
        with redirect_stdout(fit_out):
            code = main.run([
                "fit", "--data-dir", str(self.data_dir),
                "--model", "item_knn", "--num-neighbors", "2",
                "--save-model", str(model_path),
            ])
        self.assertEqual(code, 0)
        self.assertTrue(model_path.exists())

        # Without --data-dir
        rec_out_1 = io.StringIO()
        with redirect_stdout(rec_out_1):
            code = main.run([
                "recommend", "--load-model", str(model_path),
                "--user-id", "1", "--top-k", "3",
            ])
        self.assertEqual(code, 0)
        self.assertIn("model: item_knn", rec_out_1.getvalue())

        # With both --load-model and --data-dir -> still succeeds (ignores --data-dir)
        rec_out_2 = io.StringIO()
        rec_err_2 = io.StringIO()
        with redirect_stdout(rec_out_2), redirect_stderr(rec_err_2):
            code = main.run([
                "recommend", "--load-model", str(model_path),
                "--data-dir", str(self.data_dir),
                "--user-id", "1", "--top-k", "3",
            ])
        self.assertEqual(code, 0)
        self.assertEqual(rec_out_2.getvalue(), rec_out_1.getvalue())
        self.assertIn("ignoring --data-dir", rec_err_2.getvalue())

        # Mismatched --model against loaded artifact -> reported error
        err_mismatch = io.StringIO()
        with redirect_stderr(err_mismatch):
            code = main.run([
                "recommend", "--load-model", str(model_path),
                "--model", "popularity", "--user-id", "1",
            ])
        self.assertEqual(code, 1)
        self.assertIn("InvalidRequestError", err_mismatch.getvalue())

    def test_recommend_json_csv_and_fallback(self) -> None:
        json_out = io.StringIO()
        with redirect_stdout(json_out):
            code = main.run([
                "recommend", "--data-dir", str(self.data_dir),
                "--user-ids", "1", "4", "--top-k", "3",
                "--model", "item_knn", "--num-neighbors", "2",
                "--fallback-model", "popularity", "--format", "json",
            ])
        self.assertEqual(code, 0)
        payload = json.loads(json_out.getvalue())
        self.assertEqual(payload["model"], "item_knn")
        self.assertEqual(payload["fallback_model"], "popularity")
        self.assertEqual(len(payload["results"]), 2)
        # User 4 only rated movie 12 (no neighbors), so fallback popularity fills 3 items.
        self.assertEqual(len(payload["results"][1]["recommendations"]), 3)

        csv_out = io.StringIO()
        with redirect_stdout(csv_out):
            code = main.run([
                "recommend", "--data-dir", str(self.data_dir),
                "--user-id", "2", "--top-k", "3",
                "--model", "popularity", "--format", "csv",
            ])
        self.assertEqual(code, 0)
        rows = list(csv.DictReader(io.StringIO(csv_out.getvalue())))
        self.assertGreaterEqual(len(rows), 1)
        self.assertEqual(list(rows[0].keys()), ["rank", "item_id", "title", "ranking_score"])

    def test_evaluate_tune_and_compare_subcommands(self) -> None:
        eval_json = self.root / "eval.json"
        eval_out = io.StringIO()
        with redirect_stdout(eval_out):
            code = main.run([
                "evaluate", "--data-dir", str(self.data_dir),
                "--model", "popularity", "--split", "validation",
                "--top-k", "3", "--format", "json", "--output", str(eval_json),
            ])
        self.assertEqual(code, 0)
        self.assertTrue(eval_json.exists())
        eval_payload = json.loads(eval_out.getvalue())
        self.assertEqual(eval_payload["split"], "validation")
        self.assertIn("ndcg_at_k", eval_payload["metrics"])

        tune_out = io.StringIO()
        with redirect_stdout(tune_out):
            code = main.run([
                "tune", "--data-dir", str(self.data_dir),
                "--neighbors-grid", "1", "2", "--top-k", "3",
                "--metric", "ndcg_at_k", "--eval-test", "--format", "json",
            ])
        self.assertEqual(code, 0)
        tune_payload = json.loads(tune_out.getvalue())
        self.assertIn(tune_payload["best_num_neighbors"], (1, 2))
        self.assertEqual(len(tune_payload["validation_results"]), 2)
        self.assertIsNotNone(tune_payload["test_result"])

        cmp_metrics_out = io.StringIO()
        with redirect_stdout(cmp_metrics_out):
            code = main.run([
                "compare", "--data-dir", str(self.data_dir),
                "--models", "popularity", "item_knn", "--num-neighbors", "2",
                "--top-k", "3", "--split", "validation", "--format", "json",
            ])
        self.assertEqual(code, 0)
        cmp_payload = json.loads(cmp_metrics_out.getvalue())
        self.assertEqual([r["model"] for r in cmp_payload["results"]], ["popularity", "item_knn"])

        cmp_user_out = io.StringIO()
        with redirect_stdout(cmp_user_out):
            code = main.run([
                "compare", "--data-dir", str(self.data_dir),
                "--models", "popularity", "item_knn", "--num-neighbors", "2",
                "--top-k", "3", "--user-id", "1",
            ])
        self.assertEqual(code, 0)
        self.assertIn("[popularity]", cmp_user_out.getvalue())
        self.assertIn("[item_knn]", cmp_user_out.getvalue())

    def test_mf_cli_fit_load_recommend_evaluate_compare_and_bad_config(self) -> None:
        mf_path = self.root / "artifacts" / "mf.pkl"

        fit_out = io.StringIO()
        with redirect_stdout(fit_out):
            code = main.run([
                "fit", "--data-dir", str(self.data_dir),
                "--model", "mf", "--num-factors", "4", "--num-epochs", "5",
                "--learning-rate", "0.02", "--regularization", "0.01",
                "--save-model", str(mf_path),
            ])
        self.assertEqual(code, 0)
        self.assertTrue(mf_path.exists())
        self.assertIn("Saved model 'mf'", fit_out.getvalue())

        rec_load_out = io.StringIO()
        with redirect_stdout(rec_load_out):
            code = main.run([
                "recommend", "--load-model", str(mf_path),
                "--user-id", "1", "--top-k", "3", "--format", "json",
            ])
        self.assertEqual(code, 0)
        rec_payload = json.loads(rec_load_out.getvalue())
        self.assertEqual(rec_payload["model"], "mf")
        self.assertGreaterEqual(len(rec_payload["recommendations"]), 1)

        rec_fb_out = io.StringIO()
        with redirect_stdout(rec_fb_out):
            code = main.run([
                "recommend", "--data-dir", str(self.data_dir),
                "--model", "mf", "--num-factors", "4", "--num-epochs", "5",
                "--fallback-model", "popularity", "--user-id", "4", "--top-k", "3", "--format", "json",
            ])
        self.assertEqual(code, 0)
        fb_payload = json.loads(rec_fb_out.getvalue())
        self.assertEqual(fb_payload["model"], "mf")
        self.assertEqual(fb_payload["fallback_model"], "popularity")
        self.assertEqual(len(fb_payload["recommendations"]), 3)

        eval_out = io.StringIO()
        with redirect_stdout(eval_out):
            code = main.run([
                "evaluate", "--data-dir", str(self.data_dir),
                "--model", "mf", "--num-factors", "4", "--num-epochs", "5",
                "--split", "validation", "--top-k", "3", "--format", "json",
            ])
        self.assertEqual(code, 0)
        eval_payload = json.loads(eval_out.getvalue())
        self.assertEqual(eval_payload["model"], "mf")
        self.assertEqual(eval_payload["model_params"]["num_factors"], 4)
        self.assertIn("recall_at_k", eval_payload["metrics"])

        cmp_out = io.StringIO()
        with redirect_stdout(cmp_out):
            code = main.run([
                "compare", "--data-dir", str(self.data_dir),
                "--models", "popularity", "item_knn", "mf",
                "--num-neighbors", "2", "--num-factors", "4", "--num-epochs", "5",
                "--split", "validation", "--top-k", "3", "--format", "json",
            ])
        self.assertEqual(code, 0)
        cmp_payload = json.loads(cmp_out.getvalue())
        self.assertEqual([r["model"] for r in cmp_payload["results"]], ["popularity", "item_knn", "mf"])

        err_out = io.StringIO()
        with redirect_stderr(err_out):
            code = main.run([
                "evaluate", "--data-dir", str(self.data_dir),
                "--model", "mf", "--num-factors", "0",
            ])
        self.assertEqual(code, 1)
        self.assertIn("InvalidRequestError", err_out.getvalue())
