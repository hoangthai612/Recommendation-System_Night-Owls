from __future__ import annotations
import argparse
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
from cinerec.evaluation import Evaluator, NDCGAtK, RankingMetric, RecallAtK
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

    def _fit_impl(self, train_data: InteractionDataset) -> None:
        uir_tuples = [
            (event.user_id, event.item_id, float(event.rating))
            for event in train_data.interactions
        ]
        seed = getattr(self.cornac_model, "seed", 42)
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

        try:
            val = self.cornac_model.score(user_idx, item_idx)
            return float(val)
        except Exception:
            try:
                val = self.cornac_model.rate(user_idx, item_idx)
                return float(val)
            except Exception:
                return float("-inf")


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


def run_benchmark(
    splits: DatasetSplits,
    top_k_list: Sequence[int] = (5, 10),
    relevance_threshold: float = 4.0,
    include_dummy: bool = False,
) -> None:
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
            cornac.models.ItemKNN(k=20, similarity="cosine", verbose=False)
        )
        models["Cornac MF"] = CornacRecommenderAdapter(
            cornac.models.MF(k=10, max_iter=20, learning_rate=0.01, verbose=False, seed=42)
        )
    else:
        print("[!] Không tìm thấy thư viện Cornac. Chỉ chạy các mô hình nội bộ.")

    if not models:
        print("[-] Không có mô hình nào sẵn sàng.")
        return

    evaluator = Evaluator(relevance_threshold=relevance_threshold)
    metrics: list[RankingMetric] = [RecallAtK(), NDCGAtK()]

    results: list[dict] = []
    for name, model in models.items():
        print(f"\n[*] Đang chạy: {name}...")

        t_start = time.perf_counter()
        try:
            model.fit(splits.train)
            fit_time = time.perf_counter() - t_start
        except NotImplementedError:
            print(f"    -> Bỏ qua {name} vì chưa hoàn thiện _fit_impl.")
            continue
        except Exception as e:
            print(f"    -> Lỗi fit {name}: {e}")
            continue

        for k in top_k_list:
            t_eval_start = time.perf_counter()
            try:
                scores = evaluator.evaluate(model, splits.test, metrics, top_k=k)
                eval_time = time.perf_counter() - t_eval_start
                results.append(
                    {
                        "Model": name,
                        "Top-K": k,
                        "Recall@K": scores.get("recall_at_k", 0.0),
                        "NDCG@K": scores.get("ndcg_at_k", 0.0),
                        "Fit (s)": fit_time,
                        "Eval (s)": eval_time,
                    }
                )
            except Exception as e:
                print(f"    -> Lỗi evaluate Top-{k} cho {name}: {e}")

    if not results:
        print("\n[-] Không có kết quả nào được ghi nhận.")
        return

    print("\n" + "=" * 80)
    print(
        f"{'MÔ HÌNH':<25} | {'TOP-K':<6} | {'RECALL@K':<10} | {'NDCG@K':<10} | {'FIT(s)':<8} | {'EVAL(s)':<8}"
    )
    print("-" * 80)
    for r in results:
        print(
            f"{r['Model']:<25} | {r['Top-K']:<6} | "
            f"{r['Recall@K']:<10.4f} | {r['NDCG@K']:<10.4f} | "
            f"{r['Fit (s)']:<8.3f} | {r['Eval (s)']:<8.3f}"
        )
    print("=" * 80)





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

    args = parser.parse_args()

    include_dummy = False
    if args.mock or args.data_dir is None:
        print("[i] Đang sử dụng dữ liệu giả lập (mock data)...")
        splits = create_mock_splits()
        include_dummy = True
    else:
        try:
            from cinerec.data import MovieLensRepository, split_interactions

            print(f"[i] Đang tải dữ liệu từ {args.data_dir}...")
            repo = MovieLensRepository(args.data_dir)
            dataset = repo.load()
            splits = split_interactions(dataset, random_seed=42)
        except (ImportError, NotImplementedError) as err:
            print(f"[!] Loader/Splitter chưa hoàn thành ({err}). Tự động chuyển sang dữ liệu mock.")
            splits = create_mock_splits()
            include_dummy = True

    run_benchmark(
        splits,
        top_k_list=args.top_k,
        relevance_threshold=args.threshold,
        include_dummy=include_dummy,
    )


if __name__ == "__main__":
    main()
