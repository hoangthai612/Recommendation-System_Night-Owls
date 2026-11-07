from __future__ import annotations
import argparse
import json
import sys
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

if sys.platform == "win32":
    try:
        sys.stdout.reconfigure(encoding="utf-8")
        sys.stderr.reconfigure(encoding="utf-8")
    except AttributeError:
        pass

CURRENT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = CURRENT_DIR.parent
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

try:
    import cornac
    from cornac.data import Dataset as CornacDataset
except ImportError:
    cornac = None
    CornacDataset = None

from cinerec.data.dataset import DatasetSplits, InteractionDataset
from cinerec.evaluation import Evaluator, MAPAtK, NDCGAtK, PrecisionAtK, RankingMetric, RecallAtK
from cinerec.exceptions import CineRecError
from cinerec.models.base_recommender import BaseRecommender


class CornacRecommenderAdapter(BaseRecommender):

    def __init__(self, cornac_model: Any) -> None:
        super().__init__()
        if cornac is None:
            raise ImportError(
                "Chưa cài đặt thư viện 'cornac'. Vui lòng chạy: pip install cornac"
            )
        self.cornac_model = cornac_model
        self._cornac_train_set: CornacDataset | None = None
        self._cached_user_idx = None
        self._cached_scores = None

    def _fit_impl(self, train_data: InteractionDataset) -> None:
        self._cached_user_idx = None
        self._cached_scores = None
        uir_tuples = [
            (event.user_id, event.item_id, float(event.rating))
            for event in train_data.interactions
        ]
        seed = getattr(self.cornac_model, "seed", None)
        if seed is None:
            seed = 42
        self._cornac_train_set = CornacDataset.from_uir(uir_tuples, seed=seed)
        self.cornac_model.fit(self._cornac_train_set)

    def _score_impl(self, user_id: int, item_id: int) -> float:
        if self._cornac_train_set is None:
            return float("-inf")

        uid_map = self._cornac_train_set.uid_map
        iid_map = self._cornac_train_set.iid_map

        if user_id not in uid_map or item_id not in iid_map:
            return float("-inf")

        user_idx = uid_map[user_id]
        item_idx = iid_map[item_id]

        if self._cached_user_idx != user_idx:
            self._cached_scores = self.cornac_model.score(user_idx)
            self._cached_user_idx = user_idx

        return float(self._cached_scores[item_idx])


def create_mock_splits() -> DatasetSplits:
    from cinerec.entities import Interaction, Movie, User

    users = tuple(User(i) for i in range(1, 6))
    movies = tuple(Movie(i, f"Movie {i}") for i in range(1, 6))

    # Train: các user xem phim khác nhau, không xem hết toàn bộ danh mục
    # User 1 xem {1, 2, 3}; User 2 xem {2, 3, 4}; User 3 xem {3, 4, 5}; ...
    train_events = (
        Interaction(1, 1, 5.0),
        Interaction(1, 2, 4.0),
        Interaction(1, 3, 3.5),
        Interaction(2, 2, 4.5),
        Interaction(2, 3, 4.0),
        Interaction(2, 4, 5.0),
        Interaction(3, 3, 5.0),
        Interaction(3, 4, 3.0),
        Interaction(3, 5, 4.5),
        Interaction(4, 4, 4.0),
        Interaction(4, 5, 4.5),
        Interaction(4, 1, 5.0),
        Interaction(5, 5, 5.0),
        Interaction(5, 1, 4.0),
        Interaction(5, 2, 4.5),
    )

    # Test: Phim chưa xem ở train nhưng có xuất hiện trong hệ thống train
    # Cặp (user_id, item_id) hoàn toàn không trùng với train_events
    test_events = (
        Interaction(1, 4, 4.5),
        Interaction(2, 1, 4.5),
        Interaction(3, 1, 4.0),
        Interaction(4, 2, 4.5),
        Interaction(5, 3, 4.5),
    )

    train_ds = InteractionDataset(users, movies, train_events)
    test_ds = InteractionDataset(users, movies, test_events)
    val_ds = InteractionDataset(users, movies, ())

    return DatasetSplits(train=train_ds, validation=val_ds, test=test_ds)


def evaluation_counts(splits, threshold):
    train_seen = {}
    train_items = set()
    for event in splits.train.interactions:
        train_seen.setdefault(event.user_id, set()).add(event.item_id)
        train_items.add(event.item_id)

    test_users = set()
    eligible_users = set()
    cold_positive_pairs = 0
    eligible_positive_pairs = 0
    for event in splits.test.interactions:
        test_users.add(event.user_id)
        if event.rating < threshold:
            continue
        if event.item_id not in train_items:
            cold_positive_pairs += 1
            continue
        if event.user_id in train_seen and event.item_id not in train_seen[event.user_id]:
            eligible_users.add(event.user_id)
            eligible_positive_pairs += 1

    cold_users = test_users - set(train_seen)
    return {
        "test_users": len(test_users),
        "test_users_without_train_history": len(cold_users),
        "test_users_without_eligible_positives": len(test_users - cold_users - eligible_users),
        "evaluated_users": len(eligible_users),
        "eligible_positive_pairs": eligible_positive_pairs,
        "positive_pairs_excluded_cold_items": cold_positive_pairs,
        "train_supported_items": len(train_items),
    }


def run_benchmark(
    splits: DatasetSplits,
    top_k_list: Sequence[int] = (5, 10),
    relevance_threshold: float = 4.0,
    include_dummy: bool = False,
) -> list[dict]:
    print("=" * 75)
    print("           CINEREC BENCHMARK: THUẬT TOÁN TỰ VIẾT vs CORNAC")
    print("=" * 75)
    print(f"- Số tương tác Train: {len(splits.train.interactions)}")
    print(f"- Số tương tác Test:  {len(splits.test.interactions)}")
    print(f"- Ngưỡng đánh giá (Relevance Threshold): >= {relevance_threshold}")
    print("-" * 75)

    models: dict[str, BaseRecommender] = {}

    # Nếu chạy mock hoặc chưa có model, thêm một Dummy Recommender để kiểm tra giao diện bảng
    if include_dummy:
        from tests.sample_data import FixedRecommender

        models["Mock Baseline (Fixed)"] = FixedRecommender()

    try:
        from cinerec.models import ItemKNNRecommender, PopularityRecommender

        models["Custom Popularity"] = PopularityRecommender()
        models["Custom ItemKNN (k=20)"] = ItemKNNRecommender(num_neighbors=20)
    except (ImportError, NotImplementedError) as err:
        print(f"[!] Mô hình tự viết chưa sẵn sàng ({err}), tiếp tục với Cornac.")

    # Nạp mô hình Cornac qua Adapter
    if cornac is not None:
        models["Cornac MostPop"] = CornacRecommenderAdapter(cornac.models.MostPop())
        models["Cornac ItemKNN (k=20)"] = CornacRecommenderAdapter(
            cornac.models.ItemKNN(
                k=20, similarity="cosine", mean_centered=False,
                weighting=None, amplify=1.0, num_threads=1, verbose=False, seed=42,
            )
        )
        models["Cornac MF"] = CornacRecommenderAdapter(
            cornac.models.MF(k=10, max_iter=20, learning_rate=0.01,
                             num_threads=1, verbose=False, seed=42)
        )
    else:
        print("[!] Không tìm thấy thư viện Cornac. Chỉ chạy các mô hình nội bộ.")

    if not models:
        print("[-] Không có mô hình nào sẵn sàng.")
        return []

    evaluator = Evaluator(relevance_threshold=relevance_threshold)
    metrics: list[RankingMetric] = [RecallAtK(), NDCGAtK(), PrecisionAtK(), MAPAtK()]

    results: list[dict] = []
    for name, model in models.items():
        print(f"\n[*] Đang chạy: {name}...")

        t_start = time.perf_counter()
        model.fit(splits.train)
        fit_time = time.perf_counter() - t_start

        for k in top_k_list:
            t_eval_start = time.perf_counter()
            scores = evaluator.evaluate(model, splits.test, metrics, top_k=k)
            eval_time = time.perf_counter() - t_eval_start
            results.append(
                {
                    "Model": name,
                    "Top-K": k,
                    "Recall@K": scores["recall_at_k"],
                    "NDCG@K": scores["ndcg_at_k"],
                    "Precision@K": scores["precision_at_k"],
                    "MAP@K": scores["map_at_k"],
                    "Fit (s)": fit_time,
                    "Eval (s)": eval_time,
                }
            )

    if not results:
        print("\n[-] Không có kết quả nào được ghi nhận.")
        return []

    print("\n" + "=" * 80)
    print(
        f"{'MÔ HÌNH':<25} | {'TOP-K':<6} | {'RECALL@K':<10} | {'NDCG@K':<10} | {'PREC@K':<10} | {'MAP@K':<10} | {'FIT(s)':<8} | {'EVAL(s)':<8}"
    )
    print("-" * 80)
    for r in results:
        print(
            f"{r['Model']:<25} | {r['Top-K']:<6} | "
            f"{r['Recall@K']:<10.4f} | {r['NDCG@K']:<10.4f} | "
            f"{r['Precision@K']:<10.4f} | {r['MAP@K']:<10.4f} | "
            f"{r['Fit (s)']:<8.3f} | {r['Eval (s)']:<8.3f}"
        )
    print("=" * 80)
    return results





def main() -> None:
    parser = argparse.ArgumentParser(description="CineRec Cornac Benchmark")
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=None,
        help="Đường dẫn thư mục ml-latest-small chứa ratings.csv và movies.csv",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        nargs="+",
        default=[5, 10, 20],
        help="Danh sách K cần đánh giá (mặc định: 5 10 20)",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=4.0,
        help="Ngưỡng rating coi là relevant (mặc định: 4.0)",
    )
    parser.add_argument(
        "--mock",
        action="store_true",
        help="Chạy trên dữ liệu giả lập",
    )
    parser.add_argument("--output", type=Path, default=None,
                        help="Ghi ket qua va cau hinh ra file JSON")

    args = parser.parse_args()

    include_dummy = False
    if args.mock or args.data_dir is None:
        print("[i] Đang sử dụng dữ liệu giả lập (mock data)...")
        splits = create_mock_splits()
    else:
        try:
            from cinerec.data import MovieLensRepository, split_interactions

            print(f"[i] Đang tải dữ liệu từ {args.data_dir}...")
            repo = MovieLensRepository(args.data_dir)
            dataset = repo.load()
            splits = split_interactions(dataset, random_seed=42)
        except (CineRecError, OSError, ImportError, NotImplementedError) as err:
            parser.error(f"Khong the tai/chia dataset that: {err}")

    results = run_benchmark(
        splits,
        top_k_list=args.top_k,
        relevance_threshold=args.threshold,
        include_dummy=include_dummy,
    )
    if args.output is not None:
        report = {
            "data_dir": str(args.data_dir) if args.data_dir is not None else None,
            "mock": args.mock or args.data_dir is None,
            "seed": 42,
            "top_k": args.top_k,
            "threshold": args.threshold,
            "python": sys.version.split()[0],
            "cornac": getattr(cornac, "__version__", None),
            "train_interactions": len(splits.train.interactions),
            "validation_interactions": len(splits.validation.interactions),
            "test_interactions": len(splits.test.interactions),
            "population": evaluation_counts(splits, args.threshold),
            "model_notes": {
                "Custom Popularity": "Dem rating train >= 4.0",
                "Cornac MostPop": "Dem tat ca interaction train, khac cong thuc Custom Popularity",
                "Custom ItemKNN": "Cosine rating goc, top 20 lang gieng toan cuc; thieu thong tin tra -inf",
                "Cornac ItemKNN": "Cosine, k=20, mean_centered=False, weighting=None, amplify=1.0; dung cach score cua Cornac",
                "Cornac MF": "k=10, max_iter=20, learning_rate=0.01, seed=42; chi la doi chung Cornac",
            },
            "configuration_selection": "Cau hinh co dinh de kiem tra tich hop, chua tune tren validation",
            "results": results,
        }
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2,
                                         allow_nan=False), encoding="utf-8")


if __name__ == "__main__":
    main()
