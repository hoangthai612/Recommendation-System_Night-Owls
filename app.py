"""Local Streamlit demo. Run: python -m streamlit run app.py"""
from pathlib import Path
import sys
from time import perf_counter
from math import isfinite

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

import streamlit as st

from cinerec.data import create_repository, split_interactions
from cinerec.exceptions import CineRecError
from cinerec.models import (
    ItemKNNRecommender, MatrixFactorizationRecommender, PopularityRecommender,
)
from cinerec.services import RecommendationService

st.set_page_config(page_title="CineRec", page_icon="🎬", layout="wide")


def dataset_signature(folder):
    repository = create_repository(Path(folder))
    paths = [Path(folder) / name for name in
             (repository.movies_filename, repository.ratings_filename)]
    return tuple((str(path), path.stat().st_mtime_ns, path.stat().st_size)
                 for path in paths)


@st.cache_resource(show_spinner=False)
def load_data(folder, signature, seed):
    dataset = create_repository(Path(folder)).load()
    return dataset, split_interactions(dataset, random_seed=seed)


@st.cache_resource(show_spinner=False)
def fit_model(folder, signature, seed, name, neighbors, factors, epochs):
    _, splits = load_data(folder, signature, seed)
    if name == "Popularity":
        model = PopularityRecommender()
    elif name == "ItemKNN":
        model = ItemKNNRecommender(num_neighbors=neighbors)
    else:
        model = MatrixFactorizationRecommender(
            num_factors=factors, num_epochs=epochs, random_seed=seed,
        )
    started = perf_counter()
    model.fit(splits.train)
    return model, perf_counter() - started


def recommendation_rows(recommendations):
    return [{"Hạng": rank, "ID phim": entry.movie.item_id,
             "Tên phim": entry.movie.title, "Điểm xếp hạng": entry.ranking_score}
            for rank, entry in enumerate(recommendations, 1)]


def show_results(rows):
    if not rows:
        st.info("Chưa đủ thông tin để gợi ý phim phù hợp.")
    else:
        st.dataframe(rows, hide_index=True, width="stretch")
        st.caption("Xếp theo điểm giảm dần; bằng điểm thì ưu tiên ID phim nhỏ hơn.")


def rank_profile(model, ratings, supported, movies, count):
    prepared = model.prepare_profile(ratings)
    scored = []
    for item_id in sorted(supported - ratings.keys()):
        score = prepared.score(item_id)
        if isfinite(score):
            scored.append((item_id, score))
    scored.sort(key=lambda item: (-item[1], item[0]))
    return [{"Hạng": rank, "ID phim": item, "Tên phim": movies[item].title,
             "Điểm xếp hạng": score}
            for rank, (item, score) in enumerate(scored[:count], 1)]


def main():
    st.markdown("# 🎬 CineRec")
    st.write("Khám phá phim qua sở thích của bạn")

    with st.sidebar:
        st.header("Thiết lập demo")
        dataset_name = st.selectbox("Dataset", ["MovieLens 1M", "MovieLens small"])
        if dataset_name == "MovieLens 1M":
            candidates = [ROOT / "data" / "ml-1m", Path("E:/ml-1m"),
                          Path("E:/ml-1m/ml-1m")]
            default_folder = next((path for path in candidates
                if (path / "ratings.dat").is_file()), candidates[0])
        else:
            default_folder = ROOT / "data" / "ml-latest-small"
        folder = st.text_input("Thư mục MovieLens (CSV hoặc DAT)",
                               str(default_folder), key=f"folder_{dataset_name}")
        name = st.selectbox("Mô hình", ["Popularity", "ItemKNN", "MF"])
        seed = st.number_input("Random seed", min_value=0, value=42, step=1)
        neighbors, factors, epochs = 20, 16, 20
        if name == "ItemKNN":
            neighbors = st.number_input("Số neighbor mỗi phim", 1, 200, 20)
        if name == "MF":
            factors = st.number_input("Số latent factors", 1, 128, 16)
            epochs = st.number_input("Số epoch", 1, 200, 20)
            st.caption("Cấu hình demo; chưa phải kết quả đã tối ưu.")
        activate = st.button("Nạp dữ liệu & train", type="primary")
        min_history = st.number_input("Hỏi thêm khi lịch sử ít hơn", 1, 1000, 20,
            help="Số rating để nhắc người dùng đánh giá thêm. Không phải ngưỡng bảo đảm chất lượng.")
        st.caption("Chỉ train trên tập train. Validation và test được giữ riêng.")

    try:
        signature = dataset_signature(folder)
    except (OSError, CineRecError) as error:
        st.error(f"Không đọc được dataset: {error}")
        return
    config = (folder, signature, seed, name, neighbors, factors, epochs)
    if activate:
        try:
            with st.spinner(f"Đang nạp dữ liệu và train {name}…"):
                model, seconds = fit_model(*config)
            st.session_state.active_config = config
            st.session_state.pop("profile_result", None)
        except (CineRecError, OSError, ValueError) as error:
            st.error(f"Không thể chuẩn bị model: {error}")
            return
    if st.session_state.get("active_config") != config:
        st.info("Chọn mô hình rồi bấm **Nạp dữ liệu & train** để bắt đầu.")
        return

    model, seconds = fit_model(*config)
    dataset, splits = load_data(folder, signature, seed)
    movies = {movie.item_id: movie for movie in dataset.movies}
    supported = {event.item_id for event in splits.train.interactions}
    history_by_user = {}
    positive_counts = {}
    for event in splits.train.interactions:
        history_by_user.setdefault(event.user_id, []).append(event)
        positive_counts.setdefault(event.item_id, 0)
        if event.rating >= 4:
            positive_counts[event.item_id] += 1
    extra_by_user = st.session_state.setdefault("extra_by_user", {})

    columns = st.columns(4)
    for column, title, value in zip(columns,
            ["Người dùng", "Phim", "Rating trong train", "Thời gian train"],
            [f"{len(dataset.users):,}", f"{len(movies):,}",
             f"{len(splits.train.interactions):,}", f"{seconds:.2f} s"]):
        column.metric(title, value)

    recommend_tab, history_tab, catalog_tab, profile_tab = st.tabs(
        ["✨ Gợi ý cho user", "⭐ Lịch sử rating", "🎞️ Danh mục phim", "👤 Sở thích mới"])

    with recommend_tab:
        left, right = st.columns([2, 1])
        user_id = left.selectbox("User ID", [user.user_id for user in dataset.users])
        top_k = right.slider("Số phim gợi ý", 1, 30, 10)
        user_key = (folder, signature, seed, user_id)
        base_ratings = {event.item_id: event.rating
                        for event in history_by_user.get(user_id, [])}
        extras = extra_by_user.get(user_key, {})
        combined_ratings = dict(base_ratings)
        combined_ratings.update(extras)
        st.caption(f"{name} · User {user_id}: {len(base_ratings)} rating trong train, "
                   f"{len(extras)} rating bổ sung trong phiên.")
        if len(combined_ratings) < min_history:
            st.warning(f"Mới có {len(combined_ratings)} rating. Bạn có thể chấm thêm phim "
                       "ở tab Sở thích mới để hệ thống hiểu sở thích hơn.")
        if extras and callable(getattr(model, "prepare_profile", None)):
            show_results(rank_profile(model, combined_ratings, supported, movies, top_k))
            st.success("Gợi ý đã dùng cả lịch sử cũ và rating bạn vừa bổ sung.")
        else:
            recommendations = RecommendationService({name: model}).recommend(user_id, top_k, name)
            show_results(recommendation_rows(recommendations))
            if extras:
                st.info("Model này chưa hỗ trợ rating bổ sung; kết quả vẫn dùng lịch sử train.")
        if name == "Popularity":
            st.caption("Điểm là số lượt chấm từ 4 sao trong train; không phải số sao dự đoán.")
        elif name == "MF":
            st.caption("Điểm xếp hạng MF không có giới hạn 0–5. Ví dụ 5,82 là điểm model, không phải 5,82 sao.")
        else:
            st.caption("Điểm ItemKNN là trung bình có trọng số từ rating; dữ liệu này có thang 0,5–5 sao.")
        st.caption("Đã loại phim user chấm trong train và phim không có rating trong train.")

    with history_tab:
        st.subheader(f"User {user_id} đã chấm gì?")
        events = sorted(history_by_user.get(user_id, []), key=lambda e: (-e.rating, e.item_id))
        st.dataframe([{"ID phim": e.item_id, "Tên phim": movies[e.item_id].title,
                       "Rating thật": e.rating} for e in events],
                     hide_index=True, width="stretch")
        st.caption("Chỉ hiển thị lịch sử trong train; không dùng rating validation/test để gợi ý.")

    with catalog_tab:
        search = st.text_input("Tìm tên phim")
        catalog = [{"ID phim": movie.item_id, "Tên phim": movie.title,
                    "Có rating trong train": movie.item_id in supported}
                   for movie in dataset.movies if search.casefold() in movie.title.casefold()]
        st.write(f"{len(catalog):,} phim")
        st.dataframe(catalog, hide_index=True, width="stretch")

    with profile_tab:
        st.subheader("Đánh giá thêm để gợi ý sát sở thích hơn")
        mode = st.radio("Bạn muốn", [f"Bổ sung cho user {user_id}", "Tạo sở thích riêng"],
                        horizontal=True)
        supplement = mode != "Tạo sở thích riêng"
        st.caption("Rating chỉ lưu trong phiên trình duyệt này; không sửa dữ liệu train hay model chung.")
        if not callable(getattr(model, "prepare_profile", None)):
            st.info("Model này chưa có API profile.")
            return
        history = base_ratings if supplement else {}
        saved = extras if supplement else {}
        choices = sorted(supported - history.keys())
        suggested = sorted((item for item in choices if item not in saved),
                           key=lambda item: (-positive_counts[item], item))[:5]
        if supplement:
            st.write(f"User {user_id} đang có {len(combined_ratings)} rating. "
                     f"Mức nhắc đánh giá thêm hiện tại: {min_history}.")
        st.write("Bạn đã xem phim nào dưới đây? Chỉ chọn phim đã xem, có thể bỏ qua tất cả.")
        suggested_chosen = st.multiselect("Một vài phim để bắt đầu", suggested,
            format_func=lambda item: f"{item} · {movies[item].title}",
            key=f"questions_{user_id}_{supplement}")
        chosen = st.multiselect("Tìm thêm phim bạn đã xem", choices,
            default=sorted(saved),
            format_func=lambda item: f"{item} · {movies[item].title}",
            key=f"movies_{user_id}_{supplement}")
        chosen = sorted(set(chosen) | set(suggested_chosen))
        with st.form("new_profile"):
            ratings = {}
            for item_id in chosen:
                ratings[item_id] = st.slider(movies[item_id].title, 0.5, 5.0,
                                             float(saved.get(item_id, 4.0)), 0.5,
                                             key=f"rating_{user_id}_{supplement}_{item_id}")
            count = st.slider("Số phim muốn nhận", 1, 30, 10, key="profile_k")
            submitted = st.form_submit_button("Gợi ý theo rating mới", type="primary")
        new_ratings = dict(saved)
        new_ratings.update(ratings)
        full_profile = dict(history)
        full_profile.update(new_ratings)
        profile_key = (user_key, supplement, tuple(sorted(full_profile.items())), count)
        if submitted:
            if name in ("MF", "ItemKNN") and not full_profile:
                st.warning("Hãy chấm ít nhất một phim để model có thông tin về sở thích của bạn.")
                st.session_state.pop("profile_result", None)
            else:
                with st.spinner("Đang tính gợi ý…"):
                    st.session_state.profile_result = rank_profile(
                        model, full_profile, supported, movies, count)
                    st.session_state.profile_result_key = profile_key
                    if supplement:
                        extra_by_user[user_key] = dict(new_ratings)
                        st.rerun()
        if ("profile_result" in st.session_state
                and st.session_state.get("profile_result_key") == profile_key):
            show_results(st.session_state.profile_result)
        if name == "MF":
            st.caption("Fold-in học vector user tạm một lần; giữ nguyên vector phim và model chung.")
            st.caption("Điểm xếp hạng có thể vượt 5; không phải số sao hiển thị cho phim.")
        elif name == "ItemKNN":
            st.caption("Dùng rating mới với các neighbor đã học từ train; không tính lại độ giống giữa phim.")
        else:
            st.caption("Popularity không cá nhân hóa. Rating chỉ dùng để loại phim đã chấm khỏi kết quả.")


if __name__ == "__main__":
    main()
