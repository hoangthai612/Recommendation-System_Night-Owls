"""Thin command-line interface: fit -> recommend -> evaluate -> tune -> compare.

The CLI handles I/O only: it parses arguments, wires the layers together,
prints results and turns CineRec errors into messages and exit codes. All
algorithm, candidate and ranking logic lives in the ``cinerec`` package.

Examples:
    python main.py --data-dir data/ml-latest-small --user-id 1 --top-k 10 --model popularity
    python main.py fit --data-dir data/ml-latest-small --model item_knn --num-neighbors 20 --save-model experiments/knn.pkl
    python main.py recommend --load-model experiments/knn.pkl --user-ids 1 2 --top-k 10 --format json
    python main.py tune --data-dir data/ml-latest-small --neighbors-grid 5 10 20 50 --eval-test
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import sys
import time
from collections.abc import Sequence
from pathlib import Path

from cinerec.data import MovieLensRepository, split_interactions
from cinerec.entities import Recommendation
from cinerec.evaluation import Evaluator, MAPAtK, NDCGAtK, PrecisionAtK, RankingMetric, RecallAtK
from cinerec.exceptions import CineRecError, InvalidRequestError
from cinerec.models import (
    BaseRecommender,
    ItemKNNRecommender,
    MatrixFactorizationRecommender,
    PopularityRecommender,
)
from cinerec.services import (
    ModelArtifact,
    RecommendationService,
    load_model_artifact,
    save_model_artifact,
)

POPULARITY = "popularity"
ITEM_KNN = "item_knn"
MF = "mf"
MODEL_NAMES = (POPULARITY, ITEM_KNN, MF)
SUBCOMMANDS = ("fit", "recommend", "evaluate", "tune", "compare")
OUTPUT_FORMATS = ("table", "json", "csv")
EVAL_FORMATS = ("table", "json")
SPLIT_CHOICES = ("validation", "test")
METRIC_CHOICES = ("recall_at_k", "ndcg_at_k", "precision_at_k", "map_at_k")

EXIT_OK = 0
EXIT_ERROR = 1  # argparse itself exits with 2 for usage errors


def _default_metrics() -> tuple[RankingMetric, ...]:
    return (RecallAtK(), NDCGAtK(), PrecisionAtK(), MAPAtK())


def _add_mf_args(parser: argparse.ArgumentParser) -> None:
    """Register optional Matrix Factorization hyperparameters on CLI subcommands."""
    parser.add_argument("--num-factors", type=int, default=32, help="MF latent factors (default: 32)")
    parser.add_argument("--num-epochs", type=int, default=20, help="MF SGD epochs (default: 20)")
    parser.add_argument("--learning-rate", type=float, default=0.01, help="MF learning rate (default: 0.01)")
    parser.add_argument("--regularization", type=float, default=0.02, help="MF L2 regularization (default: 0.02)")


def build_parser() -> argparse.ArgumentParser:
    """Define the command-line subcommands and options (kept separate so tests can inspect it)."""
    parser = argparse.ArgumentParser(
        prog="cinerec",
        description="CineRec CLI for fitting, recommending, evaluating, tuning, and comparing models.",
    )
    subparsers = parser.add_subparsers(dest="command")

    # --- fit ------------------------------------------------------------------
    fit_parser = subparsers.add_parser("fit", help="fit a model on train split and save artifact")
    fit_parser.add_argument("--data-dir", type=Path, required=True, help="folder containing ratings.csv and movies.csv")
    fit_parser.add_argument("--model", choices=MODEL_NAMES, default=POPULARITY, help="recommender to fit (default: popularity)")
    fit_parser.add_argument("--num-neighbors", type=int, default=20, help="ItemKNN neighbours (default: 20)")
    _add_mf_args(fit_parser)
    fit_parser.add_argument("--seed", type=int, default=42, help="split random seed (default: 42)")
    fit_parser.add_argument("--save-model", type=Path, required=True, help="output path for fitted ModelArtifact")

    # --- recommend ------------------------------------------------------------
    rec_parser = subparsers.add_parser("recommend", help="generate Top-K recommendations for user(s)")
    rec_parser.add_argument("--data-dir", type=Path, default=None, help="folder containing ratings.csv and movies.csv")
    rec_parser.add_argument("--load-model", type=Path, default=None, help="load a previously saved ModelArtifact")
    rec_parser.add_argument("--save-model", type=Path, default=None, help="save newly fitted model as ModelArtifact")
    rec_parser.add_argument("--user-id", type=int, default=None, help="single MovieLens userId")
    rec_parser.add_argument("--user-ids", type=int, nargs="+", default=None, help="multiple MovieLens userIds")
    rec_parser.add_argument("--top-k", type=int, default=10, help="number of results (default: 10)")
    rec_parser.add_argument("--model", choices=MODEL_NAMES, default=None, help="recommender to use (default: popularity or artifact model)")
    rec_parser.add_argument("--num-neighbors", type=int, default=20, help="ItemKNN neighbours, not the result count (default: 20)")
    _add_mf_args(rec_parser)
    rec_parser.add_argument("--seed", type=int, default=42, help="split random seed (default: 42)")
    rec_parser.add_argument("--fallback-model", choices=MODEL_NAMES, default=None, help="optional fallback recommender when primary yields < top_k")
    rec_parser.add_argument("--fallback-load-model", type=Path, default=None, help="optional saved ModelArtifact for fallback")
    rec_parser.add_argument("--format", choices=OUTPUT_FORMATS, default="table", help="output format (default: table)")

    # --- evaluate -------------------------------------------------------------
    eval_parser = subparsers.add_parser("evaluate", help="evaluate one model on validation or test split")
    eval_parser.add_argument("--data-dir", type=Path, required=True, help="folder containing ratings.csv and movies.csv")
    eval_parser.add_argument("--model", choices=MODEL_NAMES, default=POPULARITY, help="recommender to evaluate (default: popularity)")
    eval_parser.add_argument("--num-neighbors", type=int, default=20, help="ItemKNN neighbours (default: 20)")
    _add_mf_args(eval_parser)
    eval_parser.add_argument("--top-k", type=int, default=10, help="ranking cutoff K (default: 10)")
    eval_parser.add_argument("--seed", type=int, default=42, help="split random seed (default: 42)")
    eval_parser.add_argument("--split", choices=SPLIT_CHOICES, default="validation", help="evaluation partition (default: validation)")
    eval_parser.add_argument("--threshold", type=float, default=4.0, help="relevance rating threshold (default: 4.0)")
    eval_parser.add_argument("--format", choices=EVAL_FORMATS, default="table", help="output format (default: table)")
    eval_parser.add_argument("--output", type=Path, default=None, help="optional JSON output file path")

    # --- tune -----------------------------------------------------------------
    tune_parser = subparsers.add_parser("tune", help="tune ItemKNN num_neighbors strictly on validation split")
    tune_parser.add_argument("--data-dir", type=Path, required=True, help="folder containing ratings.csv and movies.csv")
    tune_parser.add_argument("--neighbors-grid", type=int, nargs="+", default=[5, 10, 20, 50, 100], help="candidate num_neighbors values")
    tune_parser.add_argument("--metric", choices=METRIC_CHOICES, default="ndcg_at_k", help="validation selection metric (default: ndcg_at_k)")
    tune_parser.add_argument("--top-k", type=int, default=10, help="ranking cutoff K (default: 10)")
    tune_parser.add_argument("--seed", type=int, default=42, help="split random seed (default: 42)")
    tune_parser.add_argument("--threshold", type=float, default=4.0, help="relevance rating threshold (default: 4.0)")
    tune_parser.add_argument("--eval-test", action="store_true", help="also evaluate best validation config once on test split")
    tune_parser.add_argument("--format", choices=EVAL_FORMATS, default="table", help="output format (default: table)")
    tune_parser.add_argument("--output", type=Path, default=None, help="optional JSON output file path")

    # --- compare --------------------------------------------------------------
    cmp_parser = subparsers.add_parser("compare", help="compare models on Top-K recommendations or evaluation metrics")
    cmp_parser.add_argument("--data-dir", type=Path, required=True, help="folder containing ratings.csv and movies.csv")
    cmp_parser.add_argument("--models", nargs="+", choices=MODEL_NAMES, default=[POPULARITY, ITEM_KNN, MF], help="models to compare")
    cmp_parser.add_argument("--num-neighbors", type=int, default=20, help="ItemKNN neighbours (default: 20)")
    _add_mf_args(cmp_parser)
    cmp_parser.add_argument("--top-k", type=int, default=10, help="ranking cutoff K (default: 10)")
    cmp_parser.add_argument("--seed", type=int, default=42, help="split random seed (default: 42)")
    cmp_parser.add_argument("--split", choices=SPLIT_CHOICES, default="validation", help="evaluation partition when --user-id is omitted")
    cmp_parser.add_argument("--threshold", type=float, default=4.0, help="relevance rating threshold (default: 4.0)")
    cmp_parser.add_argument("--user-id", type=int, default=None, help="if set, compare Top-K recommendations for this user")
    cmp_parser.add_argument("--format", choices=EVAL_FORMATS, default="table", help="output format (default: table)")
    cmp_parser.add_argument("--output", type=Path, default=None, help="optional JSON output file path")

    return parser


def build_models(
    num_neighbors: int,
    *,
    num_factors: int = 32,
    num_epochs: int = 20,
    learning_rate: float = 0.01,
    regularization: float = 0.02,
    random_seed: int = 42,
) -> dict[str, BaseRecommender]:
    """Create the model registry; the service sees every entry only as a BaseRecommender."""
    return {
        POPULARITY: PopularityRecommender(),
        ITEM_KNN: ItemKNNRecommender(num_neighbors=num_neighbors),
        MF: MatrixFactorizationRecommender(
            num_factors=num_factors,
            num_epochs=num_epochs,
            learning_rate=learning_rate,
            regularization=regularization,
            random_seed=random_seed,
        ),
    }


def _build_models_from_args(args: argparse.Namespace) -> dict[str, BaseRecommender]:
    return build_models(
        args.num_neighbors,
        num_factors=args.num_factors,
        num_epochs=args.num_epochs,
        learning_rate=args.learning_rate,
        regularization=args.regularization,
        random_seed=args.seed,
    )


def _model_params_for(
    model_name: str,
    num_neighbors: int,
    *,
    num_factors: int = 32,
    num_epochs: int = 20,
    learning_rate: float = 0.01,
    regularization: float = 0.02,
    random_seed: int = 42,
) -> dict[str, int | float | str]:
    if model_name == ITEM_KNN:
        return {"num_neighbors": num_neighbors}
    if model_name == MF:
        return {
            "num_factors": num_factors,
            "num_epochs": num_epochs,
            "learning_rate": learning_rate,
            "regularization": regularization,
            "random_seed": random_seed,
        }
    return {}


def _model_params_from_args(model_name: str, args: argparse.Namespace) -> dict[str, int | float | str]:
    return _model_params_for(
        model_name,
        args.num_neighbors,
        num_factors=args.num_factors,
        num_epochs=args.num_epochs,
        learning_rate=args.learning_rate,
        regularization=args.regularization,
        random_seed=args.seed,
    )


def format_recommendations(recommendations: Sequence[Recommendation], *, fmt: str = "table") -> str:
    """Render recommendations in 'table', 'json', or 'csv' format."""
    if fmt == "json":
        payload = [
            {
                "rank": rank,
                "item_id": entry.movie.item_id,
                "title": entry.movie.title,
                "ranking_score": entry.ranking_score,
            }
            for rank, entry in enumerate(recommendations, start=1)
        ]
        return json.dumps(payload, ensure_ascii=False, indent=2)

    if fmt == "csv":
        buffer = io.StringIO()
        writer = csv.writer(buffer, lineterminator="\n")
        writer.writerow(["rank", "item_id", "title", "ranking_score"])
        for rank, entry in enumerate(recommendations, start=1):
            writer.writerow([rank, entry.movie.item_id, entry.movie.title, f"{entry.ranking_score:.6f}"])
        return buffer.getvalue().rstrip("\n")

    if fmt != "table":
        raise InvalidRequestError(f"unsupported format: {fmt!r}")

    if not recommendations:
        return "No recommendations: no unseen candidate movies could be ranked."

    title_width = max(len("title"), *(len(entry.movie.title) for entry in recommendations))
    lines = [f"{'rank':>4} | {'item_id':>7} | {'title':<{title_width}} | {'score':>10}"]
    for rank, entry in enumerate(recommendations, start=1):
        lines.append(
            f"{rank:>4} | {entry.movie.item_id:>7} | {entry.movie.title:<{title_width}} | "
            f"{entry.ranking_score:>10.4f}"
        )
    return "\n".join(lines)


def _write_json_output(path: Path | None, payload: dict[str, object]) -> None:
    if path is None:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def _resolve_user_ids(user_id: int | None, user_ids: Sequence[int] | None) -> list[int]:
    if user_id is None and not user_ids:
        raise InvalidRequestError("at least one of --user-id or --user-ids must be provided")
    ordered: list[int] = []
    seen: set[int] = set()
    for uid in ([user_id] if user_id is not None else []) + list(user_ids or []):
        if uid not in seen:
            seen.add(uid)
            ordered.append(uid)
    return ordered


def _run_fit(args: argparse.Namespace) -> int:
    dataset = MovieLensRepository(args.data_dir).load()
    splits = split_interactions(dataset, random_seed=args.seed)
    models = _build_models_from_args(args)
    model = models[args.model]

    start = time.perf_counter()
    model.fit(splits.train)
    fit_time = time.perf_counter() - start

    artifact = ModelArtifact.from_fitted_model(
        model=model,
        model_name=args.model,
        model_params=_model_params_from_args(args.model, args),
        random_seed=args.seed,
        split_fractions=(0.1, 0.1),
        split_policy="legacy-random",
        split_params={"validation_fraction": 0.1, "test_fraction": 0.1, "random_seed": args.seed},
    )
    saved_path = save_model_artifact(artifact, args.save_model)
    print(
        f"Saved model {args.model!r} to {saved_path} "
        f"(train_interactions={artifact.train_interaction_count}, fit_time={fit_time:.3f}s)"
    )
    return EXIT_OK


def _run_recommend(args: argparse.Namespace) -> int:
    user_ids = _resolve_user_ids(args.user_id, args.user_ids)
    registry: dict[str, BaseRecommender] = {}
    fallback_name: str | None = args.fallback_model

    if args.load_model is not None:
        if args.data_dir is not None:
            print(
                f"note: --load-model is set; ignoring --data-dir {args.data_dir}",
                file=sys.stderr,
            )
        artifact = load_model_artifact(args.load_model)
        if args.model is not None and args.model != artifact.model_name:
            raise InvalidRequestError(
                f"requested model {args.model!r} does not match loaded artifact model {artifact.model_name!r}"
            )
        model_name = artifact.model_name
        registry[model_name] = artifact.model

        if args.fallback_load_model is not None:
            fb_artifact = load_model_artifact(args.fallback_load_model)
            if args.fallback_model is not None and args.fallback_model != fb_artifact.model_name:
                raise InvalidRequestError(
                    f"requested fallback model {args.fallback_model!r} does not match "
                    f"loaded fallback artifact {fb_artifact.model_name!r}"
                )
            fallback_name = fb_artifact.model_name
            if fallback_name != model_name:
                registry[fallback_name] = fb_artifact.model
        elif fallback_name is not None and fallback_name != model_name:
            raise InvalidRequestError(
                "provide --fallback-load-model when combining --load-model with a fallback model"
            )
    else:
        if args.data_dir is None:
            raise InvalidRequestError("either --data-dir or --load-model must be provided")
        model_name = args.model or POPULARITY
        dataset = MovieLensRepository(args.data_dir).load()
        splits = split_interactions(dataset, random_seed=args.seed)
        models = _build_models_from_args(args)
        models[model_name].fit(splits.train)
        registry[model_name] = models[model_name]

        if args.save_model is not None:
            artifact = ModelArtifact.from_fitted_model(
                model=models[model_name],
                model_name=model_name,
                model_params=_model_params_from_args(model_name, args),
                random_seed=args.seed,
                split_fractions=(0.1, 0.1),
                split_policy="legacy-random",
                split_params={"validation_fraction": 0.1, "test_fraction": 0.1, "random_seed": args.seed},
            )
            save_model_artifact(artifact, args.save_model)

        if args.fallback_load_model is not None:
            fb_artifact = load_model_artifact(args.fallback_load_model)
            if args.fallback_model is not None and args.fallback_model != fb_artifact.model_name:
                raise InvalidRequestError(
                    f"requested fallback model {args.fallback_model!r} does not match "
                    f"loaded fallback artifact {fb_artifact.model_name!r}"
                )
            fallback_name = fb_artifact.model_name
            if fallback_name != model_name:
                registry[fallback_name] = fb_artifact.model
        elif fallback_name is not None and fallback_name != model_name:
            models[fallback_name].fit(splits.train)
            registry[fallback_name] = models[fallback_name]

    service = RecommendationService(registry)
    per_user = {
        uid: service.recommend(uid, args.top_k, model_name, fallback_model=fallback_name)
        for uid in user_ids
    }

    if args.format == "json":
        if len(user_ids) == 1:
            uid = user_ids[0]
            payload = {
                "user_id": uid,
                "model": model_name,
                "fallback_model": fallback_name,
                "top_k": args.top_k,
                "recommendations": json.loads(format_recommendations(per_user[uid], fmt="json")),
            }
        else:
            payload = {
                "model": model_name,
                "fallback_model": fallback_name,
                "top_k": args.top_k,
                "results": [
                    {
                        "user_id": uid,
                        "recommendations": json.loads(format_recommendations(per_user[uid], fmt="json")),
                    }
                    for uid in user_ids
                ],
            }
        print(json.dumps(payload, ensure_ascii=False, indent=2))
        return EXIT_OK

    if args.format == "csv":
        if len(user_ids) == 1:
            print(format_recommendations(per_user[user_ids[0]], fmt="csv"))
        else:
            buffer = io.StringIO()
            writer = csv.writer(buffer, lineterminator="\n")
            writer.writerow(["user_id", "rank", "item_id", "title", "ranking_score"])
            for uid in user_ids:
                for rank, entry in enumerate(per_user[uid], start=1):
                    writer.writerow(
                        [uid, rank, entry.movie.item_id, entry.movie.title, f"{entry.ranking_score:.6f}"]
                    )
            print(buffer.getvalue().rstrip("\n"))
        return EXIT_OK

    for idx, uid in enumerate(user_ids):
        if idx > 0:
            print()
        print(f"Top-{args.top_k} recommendations for user {uid} (model: {model_name})")
        print(format_recommendations(per_user[uid], fmt="table"))
    return EXIT_OK


def _format_metric_table(rows: Sequence[dict[str, object]], metric_names: Sequence[str], label_col: str) -> str:
    headers = [label_col, *metric_names, "fit_time_s", "eval_time_s"]
    str_rows = []
    for row in rows:
        str_rows.append([
            str(row[label_col]),
            *(f"{float(row[m]):.6f}" for m in metric_names),
            f"{float(row['fit_time_s']):.3f}",
            f"{float(row['eval_time_s']):.3f}",
        ])
    widths = [max(len(h), *(len(r[i]) for r in str_rows)) for i, h in enumerate(headers)]
    lines = [" | ".join(f"{h:<{widths[i]}}" for i, h in enumerate(headers))]
    for r in str_rows:
        lines.append(" | ".join(f"{r[i]:<{widths[i]}}" for i in range(len(headers))))
    return "\n".join(lines)


def _run_evaluate(args: argparse.Namespace) -> int:
    dataset = MovieLensRepository(args.data_dir).load()
    splits = split_interactions(dataset, random_seed=args.seed)
    models = _build_models_from_args(args)
    model = models[args.model]

    t0 = time.perf_counter()
    model.fit(splits.train)
    fit_time = time.perf_counter() - t0

    target_split = splits.validation if args.split == "validation" else splits.test
    metrics = _default_metrics()
    evaluator = Evaluator(relevance_threshold=args.threshold)

    t1 = time.perf_counter()
    scores = evaluator.evaluate(model, target_split, metrics, top_k=args.top_k)
    eval_time = time.perf_counter() - t1

    payload: dict[str, object] = {
        "model": args.model,
        "model_params": _model_params_from_args(args.model, args),
        "split": args.split,
        "seed": args.seed,
        "top_k": args.top_k,
        "threshold": args.threshold,
        "fit_time_s": round(fit_time, 4),
        "eval_time_s": round(eval_time, 4),
        "metrics": scores,
    }
    _write_json_output(args.output, payload)

    if args.format == "json":
        print(json.dumps(payload, ensure_ascii=False, indent=2))
    else:
        row = {"model": args.model, **scores, "fit_time_s": fit_time, "eval_time_s": eval_time}
        print(f"Evaluation on {args.split} split (top_k={args.top_k}, threshold={args.threshold})")
        print(_format_metric_table([row], [m.name for m in metrics], "model"))
    return EXIT_OK


def _run_tune(args: argparse.Namespace) -> int:
    if not args.neighbors_grid:
        raise InvalidRequestError("--neighbors-grid must contain at least one value")
    for k in args.neighbors_grid:
        if type(k) is not int or k <= 0:
            raise InvalidRequestError(f"neighbors-grid values must be positive integers, got {k!r}")

    dataset = MovieLensRepository(args.data_dir).load()
    splits = split_interactions(dataset, random_seed=args.seed)
    metrics = _default_metrics()
    evaluator = Evaluator(relevance_threshold=args.threshold)

    results: list[dict[str, object]] = []
    for num_neighbors in args.neighbors_grid:
        model = ItemKNNRecommender(num_neighbors=num_neighbors)
        t0 = time.perf_counter()
        model.fit(splits.train)
        fit_time = time.perf_counter() - t0

        t1 = time.perf_counter()
        scores = evaluator.evaluate(model, splits.validation, metrics, top_k=args.top_k)
        eval_time = time.perf_counter() - t1
        results.append({
            "num_neighbors": num_neighbors,
            **scores,
            "fit_time_s": fit_time,
            "eval_time_s": eval_time,
        })

    # Maximize target validation metric; tie-break by smaller num_neighbors.
    best_row = min(results, key=lambda r: (-float(r[args.metric]), int(r["num_neighbors"])))
    best_k = int(best_row["num_neighbors"])

    test_report: dict[str, object] | None = None
    if args.eval_test:
        best_model = ItemKNNRecommender(num_neighbors=best_k)
        t0 = time.perf_counter()
        best_model.fit(splits.train)
        fit_time = time.perf_counter() - t0
        t1 = time.perf_counter()
        test_scores = evaluator.evaluate(best_model, splits.test, metrics, top_k=args.top_k)
        eval_time = time.perf_counter() - t1
        test_report = {
            "num_neighbors": best_k,
            "metrics": test_scores,
            "fit_time_s": round(fit_time, 4),
            "eval_time_s": round(eval_time, 4),
        }

    payload: dict[str, object] = {
        "model": ITEM_KNN,
        "selection_metric": args.metric,
        "top_k": args.top_k,
        "seed": args.seed,
        "threshold": args.threshold,
        "best_num_neighbors": best_k,
        "validation_results": results,
        "test_result": test_report,
    }
    _write_json_output(args.output, payload)

    if args.format == "json":
        print(json.dumps(payload, ensure_ascii=False, indent=2))
    else:
        print(f"Validation tuning for ItemKNN (metric={args.metric}, top_k={args.top_k})")
        print(_format_metric_table(results, [m.name for m in metrics], "num_neighbors"))
        print(f"Best num_neighbors on validation: {best_k} ({args.metric}={float(best_row[args.metric]):.6f})")
        if test_report is not None:
            test_row = {
                "num_neighbors": best_k,
                **test_report["metrics"],  # type: ignore[dict-item]
                "fit_time_s": test_report["fit_time_s"],
                "eval_time_s": test_report["eval_time_s"],
            }
            print("\nFinal test evaluation for best config:")
            print(_format_metric_table([test_row], [m.name for m in metrics], "num_neighbors"))
    return EXIT_OK


def _run_compare(args: argparse.Namespace) -> int:
    selected_models: list[str] = []
    for name in args.models:
        if name not in selected_models:
            selected_models.append(name)

    dataset = MovieLensRepository(args.data_dir).load()
    splits = split_interactions(dataset, random_seed=args.seed)
    registry = _build_models_from_args(args)

    if args.user_id is not None:
        for name in selected_models:
            registry[name].fit(splits.train)
        service = RecommendationService({name: registry[name] for name in selected_models})
        recs_by_model = {
            name: service.recommend(args.user_id, args.top_k, name) for name in selected_models
        }
        payload: dict[str, object] = {
            "user_id": args.user_id,
            "top_k": args.top_k,
            "models": {
                name: json.loads(format_recommendations(recs_by_model[name], fmt="json"))
                for name in selected_models
            },
        }
        _write_json_output(args.output, payload)
        if args.format == "json":
            print(json.dumps(payload, ensure_ascii=False, indent=2))
        else:
            for idx, name in enumerate(selected_models):
                if idx > 0:
                    print()
                print(f"[{name}] Top-{args.top_k} for user {args.user_id}")
                print(format_recommendations(recs_by_model[name], fmt="table"))
        return EXIT_OK

    target_split = splits.validation if args.split == "validation" else splits.test
    metrics = _default_metrics()
    evaluator = Evaluator(relevance_threshold=args.threshold)
    rows: list[dict[str, object]] = []

    for name in selected_models:
        model = registry[name]
        t0 = time.perf_counter()
        model.fit(splits.train)
        fit_time = time.perf_counter() - t0
        t1 = time.perf_counter()
        scores = evaluator.evaluate(model, target_split, metrics, top_k=args.top_k)
        eval_time = time.perf_counter() - t1
        rows.append({"model": name, **scores, "fit_time_s": fit_time, "eval_time_s": eval_time})

    payload = {
        "split": args.split,
        "top_k": args.top_k,
        "seed": args.seed,
        "threshold": args.threshold,
        "results": rows,
    }
    _write_json_output(args.output, payload)

    if args.format == "json":
        print(json.dumps(payload, ensure_ascii=False, indent=2))
    else:
        print(f"Model comparison on {args.split} split (top_k={args.top_k}, threshold={args.threshold})")
        print(_format_metric_table(rows, [m.name for m in metrics], "model"))
    return EXIT_OK


def _normalize_argv(argv: list[str] | None) -> list[str] | None:
    """Route legacy CLI invocations without a subcommand to 'recommend'."""
    raw = list(sys.argv[1:] if argv is None else argv)
    if not raw:
        return raw
    if raw[0] in (*SUBCOMMANDS, "-h", "--help"):
        return raw
    return ["recommend", *raw]


def run(argv: list[str] | None = None) -> int:
    """Run the CLI and return an exit code (separate from ``main`` so it is testable)."""
    args = build_parser().parse_args(_normalize_argv(argv))
    if args.command is None:
        build_parser().print_help(sys.stderr)
        return EXIT_ERROR

    try:
        if args.command == "fit":
            return _run_fit(args)
        if args.command == "recommend":
            return _run_recommend(args)
        if args.command == "evaluate":
            return _run_evaluate(args)
        if args.command == "tune":
            return _run_tune(args)
        if args.command == "compare":
            return _run_compare(args)
        raise InvalidRequestError(f"unknown command: {args.command!r}")
    except (CineRecError, OSError) as error:
        print(f"error ({type(error).__name__}): {error}", file=sys.stderr)
        return EXIT_ERROR


def main() -> None:
    """Console entry point."""
    raise SystemExit(run())


if __name__ == "__main__":
    main()
