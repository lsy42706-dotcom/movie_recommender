"""核验 MovieLens 快照及重建后的电影服务。"""

import argparse
from hashlib import file_digest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch


DATA_DIR = Path(__file__).resolve().parent / "datasets" / "ml-latest-small"
DATA_SHA256 = {
    "movies.csv": "5a5f32dd9bb3797b8e728a1b98958789d2b13f294a69fdfbc5727f8a9611aa07",
    "ratings.csv": "aa289ca83157595d0df6aea1be6a4ded676ddc4385472e8313a8ed9805352646",
    "tags.csv": "92a9f8bb7916dceef6151209845788c3643f794dfa79d1feaec7121b5960399d",
}


def verify_dataset():
    for name, expected in DATA_SHA256.items():
        path = DATA_DIR / name
        if not path.is_file():
            raise SystemExit(f"缺少 {path}，请按 README 解压 MovieLens 数据。")
        with path.open("rb") as source:
            actual = file_digest(source, "sha256").hexdigest()
        if actual != expected:
            raise SystemExit(f"{name} 的 SHA-256 与复现版本不同，请核对数据来源和版本。\n实际 {actual}\n预期 {expected}")
    print("数据校验通过，movies.csv、ratings.csv 和 tags.csv 与复现快照一致。")


def verify_service():
    from fastapi.testclient import TestClient

    import server

    def request_json(response):
        assert response.status_code == 200, f"{response.request.url.path} 返回 {response.status_code}\n{response.text}"
        return response.json()

    # 验收使用临时 SQLite，可以在原项目或复现副本里执行。
    with TemporaryDirectory(prefix="movie-ratings-") as temp_dir, patch.object(
        server, "ratings_db_path", Path(temp_dir) / "ratings.sqlite3",
    ), TestClient(server.app) as client:
        assert request_json(client.get("/health"))["status"] == "ok"
        page = client.get("/")
        assert page.status_code == 200 and 'id="plot-rerank"' in page.text
        for asset in ("cinema.css", "cinema-hero.png"):
            assert client.get(f"/static/{asset}").status_code == 200, f"缺少页面资源 {asset}"
        title_items = request_json(client.get("/movies", params={"q": "泰坦尼克号"}))["items"]
        assert title_items[0]["movieId"] == 1721, "中文片名匹配失败"
        details = request_json(client.get("/movies/1721/details"))
        assert details["plot_zh"].strip(), "泰坦尼克号详情没有中文剧情"

        query = {"q": "出舱作业的人被轨道碎片冲散，得借别的飞行器返回地面"}
        original = request_json(client.get("/movies/semantic", params=query))["items"]
        reranked = request_json(client.get("/movies/semantic", params={**query, "rerank": True}))["items"]
        original_ids = [item["movieId"] for item in original]
        reranked_ids = [item["movieId"] for item in reranked]
        assert len(original_ids) == len(reranked_ids) == len(set(original_ids)) == 10
        assert set(original_ids) == set(reranked_ids), "重排改变了候选集合"
        assert (original_ids[0], reranked_ids[0]) == (150, 104841), "剧情重排示例与记录不符"

        assert request_json(client.get("/ratings"))["items"] == []
        cold_start = request_json(client.get("/recommendations/graph"))
        assert cold_start["method"] == "popular" and cold_start["items"], "冷启动热门推荐失败"
        rating = {"movie_id": 1, "rating": 4.5}
        assert request_json(client.post("/ratings", json=rating)) == rating
        saved = request_json(client.get("/ratings"))["items"]
        assert len(saved) == 1 and saved[0]["rating"] == 4.5 and saved[0]["movie_id"] == 1

        for endpoint, method in (("personal", "itemcf"), ("graph", "lightgcn"), ("hybrid", "hybrid")):
            result = request_json(client.get(f"/recommendations/{endpoint}"))
            movie_ids = [item["movieId"] for item in result["items"]]
            assert result["method"] == method, f"推荐接口 {endpoint} 未使用预期算法"
            assert 0 < len(movie_ids) <= 10 and len(set(movie_ids)) == len(movie_ids) and 1 not in movie_ids
        assert request_json(client.get("/experiments/lightgcn"))["users"], "算法对比报告为空"

    print("服务验收通过，首页、中文片名、剧情重排、评分、冷启动和三种推荐均可用。")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-only", action="store_true", help="只核验三份 MovieLens 数据")
    args = parser.parse_args()
    verify_dataset()
    if not args.data_only:
        verify_service()


if __name__ == "__main__":
    main()
