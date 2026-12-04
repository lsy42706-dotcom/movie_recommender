"""用本机 E5 编码电影目录和查询，按余弦相似度检索。"""

import argparse
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4

import pandas as pd
import torch
from torch.nn import functional as F

from plot_rerank import rerank_plot_results


PROJECT_DIR = Path(__file__).resolve().parent
DATA_DIR = PROJECT_DIR / "datasets" / "ml-latest-small"
MODEL_ID = "intfloat/multilingual-e5-small"
MODEL_REVISION = "614241f622f53c4eeff9890bdc4f31cfecc418b3"
MODEL_DIR = PROJECT_DIR / "models" / "multilingual-e5-small"
MODEL_FILES = (
    "config.json",
    "model.safetensors",
    "tokenizer.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
    "sentencepiece.bpe.model",
    "README.md",
)
INDEX_DIR = PROJECT_DIR / "outputs" / "semantic_search"
EXPERIMENT_INDEX_DIR = PROJECT_DIR / "outputs" / "semantic_search_experiments"
MAX_LENGTH = 192
TOP_K = 10


class SemanticSearchUnavailable(RuntimeError):
    """缺少本机模型或索引，或索引与当前编码配置不一致。"""


def read_texts(path, column, limit=None):
    entries = pd.read_csv(path, dtype={column: str}, keep_default_na=False)
    entries[column] = entries[column].str.strip()
    entries = entries.loc[entries[column].ne("")].drop_duplicates(["movieId", column])
    if limit is not None:
        entries = entries.groupby("movieId", sort=False).head(limit)
    return entries.groupby("movieId", sort=False)[column].agg(" | ".join).to_dict()


def build_documents(extra_plots=None):
    movies = pd.read_csv(DATA_DIR / "movies.csv", keep_default_na=False).sort_values("movieId")
    tags = read_texts(DATA_DIR / "tags.csv", "tag", limit=12)
    aliases = read_texts(PROJECT_DIR / "movie_aliases.csv", "alias")
    plots = read_texts(PROJECT_DIR / "movie_plot_summaries.csv", "plot")
    additions = read_texts(extra_plots, "plot") if extra_plots is not None else {}
    unknown_ids = (plots.keys() | additions.keys()) - set(movies["movieId"])
    if unknown_ids:
        raise ValueError(f"剧情表使用了目录中不存在的编号 {sorted(unknown_ids)}。")

    documents = []
    for movie in movies.itertuples(index=False):
        movie_id = movie.movieId
        plot = "\n".join(text for text in (plots.get(movie_id), additions.get(movie_id)) if text)
        fields = [
            ("Title", movie.title),
            ("Also known as", aliases.get(movie_id)),
            ("Plot", plot),
            ("Genres", movie.genres.replace("|", ", ") if movie.genres != "(no genres listed)" else ""),
            ("Tags", tags.get(movie_id)),
        ]
        documents.append({
            "movieId": movie_id,
            "title": movie.title,
            "genres": movie.genres,
            "has_plot": bool(plot),
            "document": "\n".join(f"{label}: {value}" for label, value in fields if value),
        })
    return pd.DataFrame(documents)


def build_fragment_documents(path, movies):
    fragments = pd.read_csv(path, dtype={"movieId": "int64", "fragment": str}, keep_default_na=False)
    if not {"movieId", "fragment"}.issubset(fragments.columns):
        raise ValueError("剧情片段表需要 movieId 和 fragment 两列。")
    fragments["fragment"] = fragments["fragment"].str.strip()
    if fragments.empty or fragments["fragment"].eq("").any():
        raise ValueError("剧情片段表至少需要一条记录，各片段均需填写正文。")
    unknown_ids = set(fragments["movieId"]) - set(movies["movieId"])
    if unknown_ids:
        raise ValueError(f"剧情片段表包含目录中不存在的编号 {sorted(unknown_ids)}。")
    fragments = fragments.drop_duplicates(["movieId", "fragment"])
    fragments = fragments.merge(movies[["movieId", "title", "genres"]], on="movieId", validate="many_to_one")
    fragments["document"] = [
        f"Title: {row.title}\nPlot: {row.fragment}\nGenres: {row.genres.replace('|', ', ')}"
        for row in fragments.itertuples(index=False)
    ]
    return fragments


class E5Encoder:
    def __init__(self, device):
        if any(not (MODEL_DIR / name).is_file() for name in MODEL_FILES):
            raise SemanticSearchUnavailable("缺少本机 E5 模型，请先运行 semantic_search.py --download。")
        from transformers import AutoModel, AutoTokenizer

        self.tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR, local_files_only=True, trust_remote_code=False)
        self.model = AutoModel.from_pretrained(
            MODEL_DIR, local_files_only=True, trust_remote_code=False, use_safetensors=True,
        ).to(device).eval()
        self.device = device

    @torch.inference_mode()
    def encode(self, texts, prefix):
        batch = self.tokenizer(
            [f"{prefix}: {text}" for text in texts],
            padding=True, truncation=True, max_length=MAX_LENGTH, return_tensors="pt",
        ).to(self.device)
        states = self.model(**batch).last_hidden_state
        # 平均池化只计真实 token。归一化后，向量点积就是余弦相似度。
        mask = batch["attention_mask"].unsqueeze(-1)
        pooled = (states * mask).sum(dim=1) / mask.sum(dim=1).clamp_min(1)
        return F.normalize(pooled, dim=1).cpu()


def build_index(device, *, index_dir=INDEX_DIR, extra_plots=None, plot_fragments=None):
    documents = build_documents(extra_plots)
    fragments = build_fragment_documents(plot_fragments, documents) if plot_fragments is not None else None
    texts = documents["document"].tolist()
    encoder = E5Encoder(device)
    batch_size = 64 if device == "cuda" else 32
    batches = []
    for start in range(0, len(texts), batch_size):
        batches.append(encoder.encode(texts[start:start + batch_size], "passage"))
        if start % (batch_size * 32) == 0:
            print(f"已编码 {min(start + batch_size, len(texts)):,}/{len(texts):,} 部电影", flush=True)

    vectors = torch.cat(batches)
    index_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    run = index_dir / f"index-{stamp}-{uuid4().hex[:8]}"
    # 文本和向量一起提交，查询端只读取已完成的目录。
    with TemporaryDirectory(prefix=".pending-", dir=index_dir) as folder:
        staging = Path(folder) / "results"
        staging.mkdir()
        documents.to_csv(staging / "documents.csv", index=False, encoding="utf-8-sig")
        index_config = {
            "model_revision": MODEL_REVISION,
            "max_length": MAX_LENGTH,
        }
        torch.save({
            **index_config,
            "movie_ids": documents["movieId"].tolist(),
            "vectors": vectors,
        }, staging / "index.pt")
        if fragments is not None:
            fragment_texts = fragments["document"].tolist()
            fragment_vectors = torch.cat([
                encoder.encode(fragment_texts[start:start + batch_size], "passage")
                for start in range(0, len(fragment_texts), batch_size)
            ])
            torch.save({
                **index_config,
                "movie_ids": fragments["movieId"].tolist(),
                "vectors": fragment_vectors,
            }, staging / "fragment_index.pt")
            fragments.to_csv(staging / "plot_fragments.csv", index=False, encoding="utf-8-sig")
        staging.rename(run)

    print(f"索引向量 {tuple(vectors.shape)} | 含剧情摘要 {documents['has_plot'].sum()} 部 | {device}")
    if fragments is not None:
        print(f"剧情片段向量 {tuple(fragment_vectors.shape)} | 覆盖 {fragments['movieId'].nunique()} 部电影")
    print(f"索引目录 {run}")


@lru_cache(maxsize=2)
def load_index(run):
    if not (run / "index.pt").is_file() or not (run / "documents.csv").is_file():
        raise SemanticSearchUnavailable(f"索引目录缺少 index.pt 或 documents.csv（{run}）。")
    index = torch.load(run / "index.pt", map_location="cpu", weights_only=True)
    if index["model_revision"] != MODEL_REVISION or index["max_length"] != MAX_LENGTH:
        raise SemanticSearchUnavailable("E5 编码配置已变更，请重新生成检索索引。")
    documents = pd.read_csv(run / "documents.csv", keep_default_na=False)
    vectors = index["vectors"]
    if index["movie_ids"] != documents["movieId"].tolist() or vectors.shape != (len(documents), 384):
        raise SemanticSearchUnavailable("索引向量与电影目录不一致，请重新生成检索索引。")
    return documents[["movieId", "title", "genres"]], vectors


@lru_cache(maxsize=2)
def load_fragment_index(run):
    path = run / "fragment_index.pt"
    if not path.is_file():
        return None
    index = torch.load(path, map_location="cpu", weights_only=True)
    if index["model_revision"] != MODEL_REVISION or index["max_length"] != MAX_LENGTH:
        raise SemanticSearchUnavailable("剧情片段的 E5 编码配置已变更，请重新生成检索索引。")
    movies, vectors = load_index(run)
    positions = pd.Index(movies["movieId"]).get_indexer(index["movie_ids"])
    fragment_vectors = index["vectors"]
    if (
        len(positions) == 0 or (positions < 0).any()
        or fragment_vectors.shape != (len(positions), vectors.shape[1])
        or fragment_vectors.dtype != vectors.dtype or not torch.isfinite(fragment_vectors).all()
    ):
        raise SemanticSearchUnavailable("剧情片段的向量与电影目录不一致，请重新生成检索索引。")
    return torch.as_tensor(positions, dtype=torch.long), fragment_vectors


@lru_cache(maxsize=1)
def query_encoder():
    # 网页每次只编码一条查询，使用 CPU 即可。
    return E5Encoder("cpu")


def search_semantic(q, *, index_run=None, rerank_weight=0.0):
    query = q.strip()
    if not query:
        return {"items": []}
    if index_run is None:
        latest = max(INDEX_DIR.glob("index-*/index.pt"), default=None)
        if latest is None:
            raise SemanticSearchUnavailable("缺少剧情索引，请先运行 semantic_search.py。")
        index_run = latest.parent
    movies, vectors = load_index(index_run)
    query_vector = query_encoder().encode([query], "query")[0]
    scores = vectors @ query_vector
    fragment_index = load_fragment_index(index_run)
    if fragment_index is not None:
        positions, fragment_vectors = fragment_index
        # 一部电影可以有多个片段，最终只按最匹配的一段计分并返回一次。
        scores.scatter_reduce_(0, positions, fragment_vectors @ query_vector, reduce="amax")
    ranking = torch.argsort(scores, descending=True, stable=True)[:TOP_K]
    matches = movies.iloc[ranking.tolist()].assign(similarity=scores[ranking].tolist(), match_type="semantic")
    items = matches.to_dict(orient="records")
    if rerank_weight:
        items = rerank_plot_results(query, items, index_run, rerank_weight)
    return {"items": items}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--download", action="store_true", help="从 Hugging Face 下载固定版本的 E5 模型")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--extra-plots", type=Path, help="追加剧情摘要的 CSV，包含 movieId 和 plot 两列")
    parser.add_argument("--plot-fragments", type=Path, help="独立编码剧情片段的 CSV，包含 movieId 和 fragment 两列")
    parser.add_argument("--index-dir", type=Path, help="索引输出根目录")
    args = parser.parse_args()
    if args.download:
        from huggingface_hub import snapshot_download

        snapshot_download(
            MODEL_ID, revision=MODEL_REVISION, allow_patterns=MODEL_FILES, local_dir=MODEL_DIR, token=False,
        )

    cuda_available = torch.cuda.is_available()
    if args.device == "cuda" and not cuda_available:
        parser.error("当前 Python 环境的 CUDA 不可用，可改用 --device cpu。")
    device = ("cuda" if cuda_available else "cpu") if args.device == "auto" else args.device
    try:
        index_dir = args.index_dir or (EXPERIMENT_INDEX_DIR if args.extra_plots or args.plot_fragments else INDEX_DIR)
        build_index(device, index_dir=index_dir, extra_plots=args.extra_plots, plot_fragments=args.plot_fragments)
    except (SemanticSearchUnavailable, ValueError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
