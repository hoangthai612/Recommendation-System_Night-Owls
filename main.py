"""Thin command-line interface: load -> split -> fit -> recommend -> print.

The CLI handles I/O only: it parses arguments, wires the layers together,
prints results and turns CineRec errors into messages and exit codes. All
algorithm, candidate and ranking logic lives in the ``cinerec`` package.

Example:
    python main.py --data-dir data/ml-latest-small --user-id 1 --top-k 10 --model popularity
    python main.py --data-dir data/ml-latest-small --user-id 1 --model item_knn --num-neighbors 20
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path

from cinerec.data import MovieLensRepository, split_interactions
from cinerec.entities import Recommendation
from cinerec.exceptions import CineRecError
from cinerec.models import BaseRecommender, ItemKNNRecommender, PopularityRecommender
from cinerec.services import RecommendationService

POPULARITY = "popularity"
ITEM_KNN = "item_knn"
MODEL_NAMES = (POPULARITY, ITEM_KNN)

EXIT_OK = 0
EXIT_ERROR = 1  # argparse itself exits with 2 for usage errors


def build_parser() -> argparse.ArgumentParser:
    """Define the command-line options (kept separate so tests can inspect it)."""
    parser = argparse.ArgumentParser(
        prog="cinerec",
        description="Top-K movie recommendations on MovieLens ml-latest-small.",
    )
    parser.add_argument("--data-dir", type=Path, required=True,
                        help="folder containing ratings.csv and movies.csv")
    parser.add_argument("--user-id", type=int, required=True, help="MovieLens userId")
    parser.add_argument("--top-k", type=int, default=10, help="number of results (default: 10)")
    parser.add_argument("--model", choices=MODEL_NAMES, default=POPULARITY,
                        help="recommender to use (default: popularity)")
    parser.add_argument("--num-neighbors", type=int, default=20,
                        help="ItemKNN neighbours, not the result count (default: 20)")
    parser.add_argument("--seed", type=int, default=42, help="split random seed (default: 42)")
    return parser


def build_models(num_neighbors: int) -> dict[str, BaseRecommender]:
    
    """Create the model registry; the service sees every entry only as a BaseRecommender."""
    
    return {
        POPULARITY: PopularityRecommender(),
        ITEM_KNN: ItemKNNRecommender(num_neighbors=num_neighbors),
    }


def format_recommendations(recommendations: Sequence[Recommendation]) -> str:
    
    """Render a 'rank | item_id | title | score' table, or a message for an empty list."""
    
    if not recommendations:
        return "No recommendations: this user has already seen every candidate movie."
    
    title_width = max(len("title"), *(len(entry.movie.title) for entry in recommendations))
    lines = [f"{'rank':>4} | {'item_id':>7} | {'title':<{title_width}} | {'score':>10}"]
    
    for rank, entry in enumerate(recommendations, start=1):
        lines.append(
            f"{rank:>4} | {entry.movie.item_id:>7} | {entry.movie.title:<{title_width}} | "
            f"{entry.ranking_score:>10.4f}"
        )
    
    return "\n".join(lines)


def run(argv: list[str] | None = None) -> int:
    """Run the CLI and return an exit code (separate from "main" so it is testable).

    Only expected application errors ("CineRecError") and file-system errors
    ("OSError") become friendly messages. 
    """
    args = build_parser().parse_args(argv)
    try:
        dataset = MovieLensRepository(args.data_dir).load()
        splits = split_interactions(dataset, random_seed=args.seed)
        models = build_models(args.num_neighbors)
        
        # Fit only the requested model
        models[args.model].fit(splits.train)
        service = RecommendationService(models)
        recommendations = service.recommend(args.user_id, args.top_k, args.model)
    except (CineRecError, OSError) as error:
        print(f"error ({type(error).__name__}): {error}", file=sys.stderr)
        return EXIT_ERROR
    print(f"Top-{args.top_k} recommendations for user {args.user_id} (model: {args.model})")
    print(format_recommendations(recommendations))
    return EXIT_OK


def main() -> None:
    """Console entry point."""
    raise SystemExit(run())


if __name__ == "__main__":
    main()
