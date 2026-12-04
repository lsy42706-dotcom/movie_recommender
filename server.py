import re
from pathlib import Path
from unicodedata import normalize

import pandas as pd
import torch
from fastapi import FastAPI, Query
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

import sqlite3
from contextlib import closing, contextmanager
from functools import lru_cache
from pickle import UnpicklingError

from fastapi import HTTPException
from pydantic import BaseModel, Field
from inspect_data import rank_itemcf
from semantic_search import SemanticSearchUnavailable, search_semantic

PLOT_RERANK_WEIGHT = 0.05

app = FastAPI(title="电影搜索与推荐")
app.mount("/static", StaticFiles(directory=Path(__file__).with_name("static")), name="static")


@app.get("/health")
def health():
    return {"status": "ok"}
data_dir = Path(__file__).resolve().parent / "datasets" / "ml-latest-small"
movies = pd.read_csv(data_dir / "movies.csv")
movies_by_id = movies.set_index("movieId", drop=False)
movie_titles = movies_by_id["title"].to_dict()
vectorizer = TfidfVectorizer()
title_matrix = vectorizer.fit_transform(movies["title"].fillna(""))
HAN = re.compile(r"[\u3400-\u9fff\U00020000-\U000323af]")


def split_alias_query(query):
    normalized = normalize("NFKC", query).strip().casefold()
    match = re.fullmatch(r"(.+?)\s*\(([0-9]{4})年?\)", normalized)
    name, year = match.groups() if match else (normalized, None)
    return "".join(char for char in name if char.isalnum()), year


def load_movie_aliases(*paths):
    index = {}
    for path in paths:
        if not path.is_file():
            continue
        aliases = pd.read_csv(path, encoding="utf-8-sig", dtype={"movieId": int, "alias": str}, keep_default_na=False)
        for movie_id, alias in aliases[["movieId", "alias"]].itertuples(index=False, name=None):
            name, _ = split_alias_query(alias)
            if not name or movie_id not in movie_titles:
                raise ValueError(f"电影别名表包含无效的编号或别名（movieId {movie_id}）。")
            index.setdefault(name, {}).setdefault(movie_id, alias)
    return index


movie_aliases = load_movie_aliases(
    Path(__file__).with_name("movie_aliases.csv"),
    Path(__file__).with_name("movie_aliases_wikidata.csv"),
)


def one_title_edit(query, alias):
    """允许替换、增删一个字，或颠倒两个相邻字符。"""
    if abs(len(query) - len(alias)) > 1:
        return False
    if len(query) == len(alias):
        differences = [index for index, (left, right) in enumerate(zip(query, alias)) if left != right]
        if len(differences) == 1:
            return True
        if len(differences) == 2:
            first, second = differences
            return second == first + 1 and query[first:second + 1] == alias[first:second + 1][::-1]
        return False

    shorter, longer = sorted((query, alias), key=len)
    index = next((i for i, (left, right) in enumerate(zip(shorter, longer)) if left != right), len(shorter))
    return shorter[index:] == longer[index + 1:]


def search_title_aliases(name, year):
    entries = movie_aliases.items() if HAN.search(name) else [(name, movie_aliases.get(name, {}))]
    best_matches = {}
    for candidate, aliases in entries:
        if candidate == name:
            priority, match_type, similarity = 0, "alias", 1.0
        elif name in candidate:
            priority = 1 if candidate.startswith(name) else 2
            match_type, similarity = "alias_partial", len(name) / len(candidate)
        elif len(name) >= 3 and one_title_edit(name, candidate):
            priority = 3
            match_type, similarity = "alias_fuzzy", 1 - 1 / max(len(name), len(candidate))
        else:
            continue

        for movie_id, alias in aliases.items():
            if year and not movie_titles[movie_id].endswith(f"({year})"):
                continue
            # 同一部电影可能有多个地区译名，只保留匹配最好的一个。
            key = (priority, -similarity, movie_id, alias)
            previous = best_matches.get(movie_id)
            if previous is None or key < previous[0]:
                best_matches[movie_id] = (key, match_type, similarity, alias)

    selected_ids = sorted(best_matches, key=lambda movie_id: best_matches[movie_id][0])[:10]
    results = movies_by_id.loc[selected_ids].to_dict(orient="records")
    for item in results:
        _, match_type, similarity, alias = best_matches[item["movieId"]]
        item.update(match_type=match_type, similarity=similarity, matched_alias=alias)
    return results


def search_tfidf(q):
    query = q.strip()
    if not query:
        return {"items": []}

    query_vector = vectorizer.transform([query])
    scores = cosine_similarity(query_vector, title_matrix).ravel()
    matched = scores > 0

    results = movies.loc[matched].assign(similarity=scores[matched])
    top10 = results.sort_values("similarity", ascending=False, kind="stable").head(10)
    return {"items": top10.to_dict(orient="records")}


@app.get("/movies")
def search_movies(q: str):
    name, year = split_alias_query(q)
    if not name:
        return {"items": []}
    if HAN.search(name) or name in movie_aliases:
        return {"items": search_title_aliases(name, year)}
    return search_tfidf(q)


@app.get("/movies/semantic")
def search_movie_plots(q: str = Query(max_length=2000), rerank: bool = False):
    try:
        return search_semantic(q, rerank_weight=PLOT_RERANK_WEIGHT if rerank else 0.0)
    except SemanticSearchUnavailable as error:
        raise HTTPException(status_code=503, detail=str(error)) from error

# 服务启动时读取中文剧情表，用 movieId 作为查找键。
plots_by_movie_id = (
    pd.read_csv(
        Path(__file__).with_name("movie_plot_summaries_zh.csv"),
        encoding="utf-8-sig",
        keep_default_na=False,
    )
    .set_index("movieId", verify_integrity=True)
    .to_dict(orient="index")
)

# 复用已有的中文别名表，按电影编号收集译名。
chinese_titles_by_movie_id = {}
for aliases in movie_aliases.values():
    for movie_id, alias in aliases.items():
        if HAN.search(alias):
            chinese_titles_by_movie_id.setdefault(movie_id, []).append(alias)


@app.get("/movies/{movie_id}/details")
def get_movie_details(movie_id: int):
    if movie_id not in movie_titles:
        raise HTTPException(status_code=404, detail="找不到这部电影。")

    title = movie_titles[movie_id]
    year_match = re.search(r"\s*\(([0-9]{4})\)$", title)
    plot = plots_by_movie_id.get(movie_id, {})

    return {
        "movieId": movie_id,
        "original_title": title[:year_match.start()] if year_match else title,
        "year": int(year_match.group(1)) if year_match else None,
        "genres": movies_by_id.loc[movie_id, "genres"],
        "chinese_titles": chinese_titles_by_movie_id.get(movie_id, []),
        "plot_zh": plot.get("plot") or None,
        "source_url": plot.get("source_url") or None,
    }

@app.get("/", include_in_schema=False)
def home():
    return FileResponse(Path(__file__).with_name("index.html"))
# 沿用离线实验的时间分界点，只用训练期的高分记录。
ratings = pd.read_csv(data_dir / "ratings.csv")
timestamps = ratings["timestamp"].sort_values()
val_start = timestamps.iloc[int(len(timestamps) * 0.70)]
training_high = ratings.loc[
    ratings["timestamp"].lt(val_start) & ratings["rating"].ge(4.0)
]

# 按高分次数降序排列。次数相同时，电影编号较小的排在前面。
popular_movies = (
    training_high.groupby("movieId")
    .size()
    .reset_index(name="high_rating_count")
    .merge(movies, on="movieId", validate="one_to_one")
    .sort_values(["high_rating_count", "movieId"], ascending=[False, True])
)


@app.get("/recommendations/popular")
def recommend_popular():
    return {"items": popular_movies.head(10).to_dict(orient="records")}
ratings_db_path = Path(__file__).with_name("local_ratings.sqlite3")


class RatingInput(BaseModel):
    movie_id: int = Field(gt=0)
    rating: float = Field(ge=0.5, le=5.0, multiple_of=0.5)


@contextmanager
def open_ratings_db():
    # 首次使用时建表。请求结束时提交事务并关闭连接。
    with closing(sqlite3.connect(ratings_db_path)) as db, db:
        db.execute("""
            CREATE TABLE IF NOT EXISTS local_ratings (
                movie_id INTEGER PRIMARY KEY,
                rating REAL NOT NULL
            )
        """)
        yield db


@app.post("/ratings")
def save_rating(payload: RatingInput):
    if not movies["movieId"].eq(payload.movie_id).any():
        raise HTTPException(status_code=404, detail="电影不存在")

    # 同一部电影有评分时，更新原来的分数。
    with open_ratings_db() as db:
        db.execute("""
            INSERT INTO local_ratings (movie_id, rating) VALUES (?, ?)
            ON CONFLICT(movie_id) DO UPDATE SET rating = excluded.rating
        """, (payload.movie_id, payload.rating))
    return payload


@app.get("/ratings")
def list_ratings():
    with open_ratings_db() as db:
        rows = db.execute(
            "SELECT movie_id, rating FROM local_ratings ORDER BY movie_id"
        ).fetchall()
    return {
        "items": [
            {"movie_id": mid, "title": movie_titles.get(mid, f"电影 #{mid}"), "rating": score}
            for mid, score in rows
        ]
    }
# 每部电影对应训练期给它打过高分的用户集合。
movie_users = training_high.groupby("movieId")["userId"].agg(set)


def unseen_popular_movies(seen_ids):
    popular = popular_movies.loc[~popular_movies["movieId"].isin(seen_ids)].head(10)
    return popular.to_dict(orient="records")


@app.get("/recommendations/personal")
def recommend_personal():
    saved = list_ratings()["items"]
    seen_ids = {item["movie_id"] for item in saved}
    liked_ids = {
        item["movie_id"] for item in saved if item["rating"] >= 4.0
    }

    candidate_ids = set(movie_users.index) - seen_ids
    seed_ids = sorted(liked_ids.intersection(movie_users.index))

    if seed_ids:
        seed_user_sets = [movie_users.loc[mid] for mid in seed_ids]
        ranked = rank_itemcf(
            movie_users, seed_user_sets, candidate_ids, min_common_users=3
        )

        if not ranked.empty:
            items = ranked.merge(movies, on="movieId", validate="one_to_one")
            return {"method": "itemcf", "items": items.to_dict(orient="records")}

    return {"method": "popular", "items": unseen_popular_movies(seen_ids)}


def latest_lightgcn_report():
    runs = Path(__file__).with_name("outputs") / "lightgcn"
    return max(
        runs.glob("*/recommendation_comparison.json"),
        key=lambda path: path.parent.name,
        default=None,
    )


@app.get("/experiments/lightgcn")
def lightgcn_comparison():
    """读取最近一次完整训练导出的验证榜单。"""
    report_path = latest_lightgcn_report()
    if report_path is None:
        raise HTTPException(status_code=404, detail="请先运行 LightGCN 训练，生成算法对比数据。")
    return FileResponse(report_path, media_type="application/json", headers={"Cache-Control": "no-store"})


@lru_cache(maxsize=1)
def load_graph_movie_vectors(model_path):
    """读取本机训练产物，缓存电影编号和向量的对应关系。"""
    checkpoint = torch.load(model_path, map_location="cpu", weights_only=True)
    movie_ids = checkpoint["movie_ids"]
    vectors = checkpoint["movie_vectors"]
    movie_rows = {movie_id: row for row, movie_id in enumerate(movie_ids)}
    if (
        not isinstance(vectors, torch.Tensor)
        or vectors.ndim != 2
        or vectors.shape[0] != len(movie_ids)
        or len(movie_rows) != len(movie_ids)
        or not torch.isfinite(vectors).all()
    ):
        raise ValueError("LightGCN 的电影编号与向量表不匹配。")
    return movie_ids, movie_rows, vectors

def fuse_candidate_rankings(itemcf_ids, graph_ids, *, top_k=10):
    scores = {}

    for ranked_ids in (itemcf_ids, graph_ids):
        for rank, movie_id in enumerate(dict.fromkeys(ranked_ids), start=1):
            # 同一部电影来自两路时，两份名次分相加。
            scores[movie_id] = scores.get(movie_id, 0.0) + 1 / (60 + rank)

    ranked = pd.DataFrame(
        list(scores.items()),
        columns=["movieId", "fusion_score"],
    )
    return ranked.sort_values(
        ["fusion_score", "movieId"], ascending=[False, True]
    ).head(top_k)
def rank_graph_candidates(movie_ids, vectors, seed_rows, seen_ids, *, top_k=10):
    # 用用户打过高分的电影向量取平均，表示他的偏好。
    profile_vector = vectors[seed_rows].mean(dim=0)
    scores = pd.DataFrame({
        "movieId": movie_ids,
        "graph_score": (vectors @ profile_vector).tolist(),
    })

    return (
        scores.loc[~scores["movieId"].isin(seen_ids)]
        .merge(movies, on="movieId", validate="one_to_one")
        .sort_values(["graph_score", "movieId"], ascending=[False, True])
        .head(top_k)
    )

@app.get("/recommendations/graph")
def recommend_graph():
    """用本机评分和已训练的电影向量推断新用户偏好。"""
    saved = list_ratings()["items"]
    seen_ids = {item["movie_id"] for item in saved}
    liked_ids = [item["movie_id"] for item in saved if item["rating"] >= 4.0]

    report_path = latest_lightgcn_report() if liked_ids else None
    if report_path is not None:
        model_path = report_path.with_name("lightgcn.pt")
        if model_path.is_file():
            try:
                movie_ids, movie_rows, vectors = load_graph_movie_vectors(model_path)
            except (OSError, RuntimeError, TypeError, ValueError, KeyError, UnpicklingError) as error:
                raise HTTPException(status_code=503, detail="图模型权重读取失败。") from error

            seed_rows = [movie_rows[movie_id] for movie_id in liked_ids if movie_id in movie_rows]
            if seed_rows:
                ranked = rank_graph_candidates(
                    movie_ids, vectors, seed_rows, seen_ids
                )
                return {
                    "method": "lightgcn",
                    "seed_count": len(seed_rows),
                    "items": ranked.to_dict(orient="records"),
                }
            

    return {"method": "popular", "seed_count": 0, "items": unseen_popular_movies(seen_ids)}
    
@app.get("/recommendations/hybrid")
def recommend_hybrid():
    saved = list_ratings()["items"]
    seen_ids = {item["movie_id"] for item in saved}
    liked_ids = [item["movie_id"] for item in saved if item["rating"] >= 4.0]

    # ItemCF 用高分电影找候选，排除所有已评分电影。
    seed_sets = [movie_users.loc[mid] for mid in liked_ids if mid in movie_users.index]
    itemcf_ids = []
    if seed_sets:
        itemcf = rank_itemcf(
            movie_users, seed_sets, set(movie_users.index) - seen_ids,
            min_common_users=3, top_k=30,
        )
        itemcf_ids = itemcf["movieId"].tolist()

    # LightGCN 用同一批高分电影查找向量。
    graph_ids = []
    report = latest_lightgcn_report() if liked_ids else None
    if report is not None:
        model_path = report.with_name("lightgcn.pt")
        try:
            movie_ids, movie_rows, vectors = load_graph_movie_vectors(model_path)
        except (OSError, RuntimeError, TypeError, ValueError, KeyError, UnpicklingError):
            pass  # 图模型暂不可用时，仍可用 ItemCF 候选。
        else:
            seed_rows = [movie_rows[mid] for mid in liked_ids if mid in movie_rows]
            if seed_rows:
                graph = rank_graph_candidates(
                    movie_ids, vectors, seed_rows, seen_ids, top_k=30
                )
                graph_ids = graph["movieId"].tolist()

    ranked = fuse_candidate_rankings(itemcf_ids, graph_ids)
    items = ranked.merge(movies, on="movieId", validate="one_to_one").to_dict(
        orient="records"
    )

    # 个性化候选不足 10 部时，用未评分的热门电影补齐。
    if len(items) < 10:
        excluded = seen_ids | {item["movieId"] for item in items}
        fillers = unseen_popular_movies(excluded)[:10 - len(items)]
        items.extend({**item, "fusion_score": None} for item in fillers)

    return {
        "method": "hybrid" if not ranked.empty else "popular",
        "items": items,
    }
