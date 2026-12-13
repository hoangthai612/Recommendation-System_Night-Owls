import argparse
from pathlib import Path
import sys 

SRC_DIR = Path(__file__).resolve().parents[1] / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from cinerec.data import create_repository, split_interactions
from cinerec.models import BaseRecommender, PopularityRecommender, ItemKNNRecommender, MatrixFactorizationRecommender
from cinerec.evaluation.metrics import RecallAtK, NDCGAtK, PrecisionAtK, MAPAtK
from cinerec.evaluation.results import EvaluationRunContext
from cinerec.evaluation.runner import EvaluationRunner
from cinerec.evaluation.serialization import save_experiment_report


def build_model(model_name: str, *, random_seed: int) -> BaseRecommender:
    if model_name == "popularity":
        return PopularityRecommender()
    if model_name == "item_knn":
        return ItemKNNRecommender()
    if model_name == "mf":
        return MatrixFactorizationRecommender(random_seed = random_seed)
    
    raise ValueError("Model Unknown")



def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description = "Run benchmark Cinerec phase 2"
    )


    parser.add_argument("--data-dir", type = Path, required = True)
    parser.add_argument(
        "--model",
        choices = ("popularity", "item_knn", "mf"),
        default = "popularity"
    )


    parser.add_argument("--top-k", type = int, default = 10)
    parser.add_argument("--threshold", type = float, default = 4.0)
    parser.add_argument("--seed", type = int, default = 42)

    parser.add_argument(
        "--output",
        type = Path,
        default = Path("experiments/phase2_report.json")
    )

    return parser

def main():
    parser = build_parser()
    args = parser.parse_args()

    respiratory = create_repository(
        args.data_dir,
        dataset_format = "auto"
    )

    dataset = respiratory.load()
    metadata = respiratory.load_movie_metadata()

    # split ratings into train, validate, test
    splits = split_interactions(
        dataset, 
        validation_fraction = 0.1, 
        test_fraction = 0.1,
        random_seed = args.seed
    )

    model = build_model(args.model, random_seed = args.seed)

    # Metrics ranking 
    metrics = (
        RecallAtK(),
        NDCGAtK(),
        PrecisionAtK(),
        MAPAtK()
    )


    # Context identifying running stage
    context = EvaluationRunContext(
        run_id = f"{args.model}-k{args.top_k}-seed{args.seed}",
        protocol_name = "legacy_random_holdout_v1",
        condition_name = "full_train_history",
        model_name = args.model,
        mask_seed = None,
        training_seed = args.seed if args.model == "mf" else None,
        feedback_budget = None
    )

    runner = EvaluationRunner()

    experiment_report = runner.run(
        model = model, 
        splits = splits,
        metrics = metrics,
        context = context, 
        metadata = metadata,
        top_k = args.top_k,
        relevance_threshold = args.threshold
    )

    save_experiment_report(experiment_report, args.output)
    print(f"Saved report at {args.output}")

if __name__ == "__main__":
    main()
    
