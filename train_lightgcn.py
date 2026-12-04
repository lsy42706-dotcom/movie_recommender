"""LightGCN 层数实验。使用 MovieLens 的全局时间切分进行离线评估。"""

import argparse
import json
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F

from inspect_data import DATA_DIR, rank_itemcf


TOP_K = 10
HIGH_RATING = 4.0
DEPTHS = (0, 1, 2, 3)
LEARNING_RATE = 0.003
REGULARIZATION = 0.0001


@dataclass(frozen=True)
class RankingCase:
    user_id: int
    user_row: int
    candidate_rows: np.ndarray
    relevant_ids: frozenset[int]


@dataclass
class SelectedEpoch:
    epoch: int
    validation: dict
    embeddings: np.ndarray
    initial_weights: torch.Tensor


class LightGCN(nn.Module):
    def __init__(self, adjacency, embedding_dim, depth):
        super().__init__()
        self.register_buffer("adjacency", adjacency, persistent=False)
        self.embeddings = nn.Embedding(adjacency.shape[0], embedding_dim)
        nn.init.normal_(self.embeddings.weight, std=0.1)
        self.depth = depth

    def forward(self):
        # 图传播使用对称归一化的邻接矩阵。最终向量平均第 0 层到第 K 层。
        layer = self.embeddings.weight
        combined = layer
        for _ in range(self.depth):
            layer = torch.sparse.mm(self.adjacency, layer)
            combined = combined + layer
        return combined / (self.depth + 1)


def split_ratings(ratings):
    ratings = ratings.sort_values("timestamp", kind="stable")
    times = ratings["timestamp"]
    # 用全局时间分界点，保证同一时刻的记录处于同一数据集。
    validation_start = int(times.iloc[int(len(ratings) * 0.70)])
    test_start = int(times.iloc[int(len(ratings) * 0.85)])
    train = ratings.loc[times < validation_start]
    validation = ratings.loc[times.ge(validation_start) & times.lt(test_start)]
    test = ratings.loc[times >= test_start]
    return train, validation, test, validation_start, test_start


def build_adjacency(high_ratings, user_row_by_id, movie_row_by_id):
    user_count = len(user_row_by_id)
    node_count = user_count + len(movie_row_by_id)
    user_rows = torch.tensor(high_ratings["userId"].map(user_row_by_id).to_numpy(), dtype=torch.long)
    movie_rows = torch.tensor(high_ratings["movieId"].map(movie_row_by_id).to_numpy(), dtype=torch.long)

    # 同一张节点表先放用户，再放电影。每条评分关系添加两个相反方向。
    movie_nodes = movie_rows + user_count
    sources = torch.cat((user_rows, movie_nodes))
    destinations = torch.cat((movie_nodes, user_rows))
    inverse_sqrt_degree = torch.bincount(sources, minlength=node_count).float().rsqrt()
    weights = inverse_sqrt_degree[sources] * inverse_sqrt_degree[destinations]
    indices = torch.stack((sources, destinations))
    return torch.sparse_coo_tensor(
        indices, weights, (node_count, node_count), check_invariants=True
    ).coalesce()


def sampling_groups(high_ratings, seen_by_user, user_row_by_id, movie_row_by_id, movie_ids):
    groups = []
    for user_id, likes in high_ratings.groupby("userId", sort=True):
        negative_rows = np.flatnonzero(~np.isin(movie_ids, list(seen_by_user[user_id])))
        if negative_rows.size:
            positive_rows = likes["movieId"].map(movie_row_by_id).to_numpy()
            groups.append((user_row_by_id[user_id], positive_rows, negative_rows))
    if not groups:
        raise ValueError("训练数据中没有可采样的正负电影对。")
    return groups


def sample_triplets(groups, rng):
    # 每条高分记录配一部训练期没评过的电影作为采样负例。
    triples = []
    for user_row, positives, negative_pool in groups:
        negatives = rng.choice(negative_pool, size=len(positives), replace=True)
        triples.append(np.column_stack((np.full(len(positives), user_row), positives, negatives)))
    batch_rows = np.concatenate(triples)
    rng.shuffle(batch_rows)
    return batch_rows


def ranking_cases(ratings, seen_by_user, user_row_by_id, movie_ids):
    catalog = set(movie_ids.tolist())
    high_ratings = ratings.loc[ratings["rating"] >= HIGH_RATING]
    cases = []
    for user_id, future_likes in high_ratings.groupby("userId", sort=True):
        if user_id not in user_row_by_id:
            continue
        seen = seen_by_user[user_id]
        relevant = (set(future_likes["movieId"]) & catalog) - seen
        if relevant:
            candidates = np.flatnonzero(~np.isin(movie_ids, list(seen)))
            cases.append(RankingCase(int(user_id), user_row_by_id[user_id], candidates, frozenset(relevant)))
    return cases


def baseline_rankings(cases, high_ratings, movie_ids):
    movie_users = high_ratings.groupby("movieId")["userId"].agg(set)
    popular_ids = sorted(movie_users.index, key=lambda movie_id: (-len(movie_users[movie_id]), movie_id))
    latest_likes = high_ratings.sort_values("timestamp", ascending=False, kind="stable")
    seed_ids_by_user = latest_likes.groupby("userId").head(5).groupby("userId")["movieId"].agg(list)
    rankings = {"热门榜": {}, "ItemCF 门槛 1": {}, "ItemCF 门槛 3": {}}

    for case in cases:
        candidates = set(movie_ids[case.candidate_rows].tolist())
        rankings["热门榜"][case.user_id] = [mid for mid in popular_ids if mid in candidates][:TOP_K]
        seed_sets = [movie_users[mid] for mid in seed_ids_by_user[case.user_id]]
        for threshold in (1, 3):
            ranked = rank_itemcf(movie_users, seed_sets, candidates, threshold)
            rankings[f"ItemCF 门槛 {threshold}"][case.user_id] = ranked["movieId"].to_list()
    return rankings


def embedding_rankings(cases, vectors, user_count, movie_ids):
    if not cases:
        return {}
    users = vectors[[case.user_row for case in cases]]
    movies = vectors[user_count:]
    scores = users @ movies.T
    rankings = {}
    for case, scores_for_user in zip(cases, scores):
        # 候选按 movieId 升序排列，稳定排序让同分电影按编号排序。
        order = np.argsort(-scores_for_user[case.candidate_rows], kind="stable")[:TOP_K]
        rankings[case.user_id] = movie_ids[case.candidate_rows[order]].tolist()
    return rankings


def ranking_metrics(cases, rankings):
    if not cases:
        return {"users": 0, "recall_at_10": None, "ndcg_at_10": None}
    discounts = 1 / np.log2(np.arange(2, TOP_K + 2))
    recalls = []
    ndcgs = []
    for case in cases:
        recommendations = rankings[case.user_id][:TOP_K]
        hits = np.array([mid in case.relevant_ids for mid in recommendations], dtype=float)
        recalls.append(float(hits.sum() / len(case.relevant_ids)))
        gain = hits @ discounts[:len(hits)]
        ideal_gain = discounts[:min(TOP_K, len(case.relevant_ids))].sum()
        ndcgs.append(float(gain / ideal_gain))
    return {
        "users": len(cases),
        "recall_at_10": float(np.mean(recalls)),
        "ndcg_at_10": float(np.mean(ndcgs)),
    }


def train_epoch(model, optimizer, batches, user_count, batch_size):
    model.train()
    total_loss = 0.0
    for batch in batches.split(batch_size):
        users, positives, negatives = batch.unbind(dim=1)
        positives = positives + user_count
        negatives = negatives + user_count
        vectors = model()
        difference = (vectors[users] * (vectors[positives] - vectors[negatives])).sum(dim=1)

        # BPR 鼓励高分电影排在采样电影前，正则化只作用于第 0 层向量。
        bpr_loss = F.softplus(-difference).mean()
        initial = model.embeddings.weight
        squared_norm = (
            initial[users].square().sum()
            + initial[positives].square().sum()
            + initial[negatives].square().sum()
        )
        loss = bpr_loss + REGULARIZATION * squared_norm / (2 * len(batch))
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        total_loss += bpr_loss.item() * len(batch)
    return total_loss / len(batches)


def train_depth(depth, adjacency, groups, validation, user_count, movie_ids, args, device):
    # 重置初始化与采样种子，使各层数共享相同的第 0 层初值和训练样本顺序。
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    model = LightGCN(adjacency, args.embedding_dim, depth).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    name = model_name(depth)
    history = []
    best = None

    for epoch in range(1, args.epochs + 1):
        batches = torch.as_tensor(sample_triplets(groups, rng), device=device)
        bpr_loss = train_epoch(model, optimizer, batches, user_count, args.batch_size)
        if not np.isfinite(bpr_loss):
            raise ValueError(f"{name} 在第 {epoch} 轮产生了非有限损失。")

        model.eval()
        with torch.no_grad():
            embeddings = model().cpu().numpy()
        rankings = embedding_rankings(validation, embeddings, user_count, movie_ids)
        metrics = ranking_metrics(validation, rankings)
        history.append({"model": name, "depth": depth, "epoch": epoch, "bpr_loss": bpr_loss, **metrics})
        if best is None or metric_key(metrics) > metric_key(best.validation):
            best = SelectedEpoch(
                epoch, metrics, embeddings.copy(), model.embeddings.weight.detach().cpu().clone()
            )
        print(
            f"{name} | epoch {epoch:02d}/{args.epochs} | BPR {bpr_loss:.4f}"
            f" | val Recall@10 {metrics['recall_at_10']:.2%} | val NDCG@10 {metrics['ndcg_at_10']:.4f}",
            flush=True,
        )
    return best, history


def model_name(depth):
    return "矩阵分解 BPR（0 层）" if depth == 0 else f"LightGCN（{depth} 层）"


def metric_key(metrics):
    return metrics["ndcg_at_10"], metrics["recall_at_10"]


def labeled_ranking(case, movie_ids, movie_titles):
    return [
        {
            "rank": rank,
            "movieId": int(movie_id),
            "title": movie_titles.get(movie_id, f"电影 #{movie_id}"),
            "validation_hit": movie_id in case.relevant_ids,
        }
        for rank, movie_id in enumerate(movie_ids, start=1)
    ]


def sample_recommendations(cases, rankings, movie_titles):
    return pd.DataFrame([
        {"userId": case.user_id, **row}
        for case in cases
        for row in labeled_ranking(case, rankings[case.user_id], movie_titles)
    ])


def comparison_payload(cases, itemcf_rankings, graph_rankings, movie_titles, depth):
    """导出同一批验证用户的两份榜单，供首页直接展示。"""
    return {
        "lightgcn_depth": depth,
        "users": [
            {
                "userId": case.user_id,
                "relevant_count": len(case.relevant_ids),
                "itemcf": labeled_ranking(case, itemcf_rankings[case.user_id], movie_titles),
                "lightgcn": labeled_ranking(case, graph_rankings[case.user_id], movie_titles),
            }
            for case in cases
        ],
    }


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=12, help="每个层数的训练轮数")
    parser.add_argument("--batch-size", type=int, default=2048, help="每批采样三元组数")
    parser.add_argument("--embedding-dim", type=int, default=32, help="用户和电影的向量维度")
    parser.add_argument("--seed", type=int, default=42, help="初始化与采样种子")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--output-dir", type=Path, default=Path(__file__).parent / "outputs" / "lightgcn")
    args = parser.parse_args()
    if min(args.epochs, args.batch_size, args.embedding_dim) < 1 or args.seed < 0:
        parser.error("训练轮数、批量大小和向量维度必须是正数，种子必须非负。")
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("当前环境无法使用 CUDA，请改用 --device cpu。")
    return args


def main():
    args = parse_args()
    device = torch.device(
        ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
    )
    # 图规模较小，限制 CPU 线程数可避免大量线程调度开销。
    torch.set_num_threads(min(4, torch.get_num_threads()))
    ratings = pd.read_csv(DATA_DIR / "ratings.csv")
    movies = pd.read_csv(DATA_DIR / "movies.csv")
    train, validation, test, validation_start, test_start = split_ratings(ratings)
    high_ratings = train.loc[train["rating"] >= HIGH_RATING].drop_duplicates(["userId", "movieId"])
    user_ids = sorted(int(uid) for uid in high_ratings["userId"].unique())
    movie_ids = np.sort(high_ratings["movieId"].unique())
    user_row_by_id = {uid: row for row, uid in enumerate(user_ids)}
    movie_row_by_id = {int(mid): row for row, mid in enumerate(movie_ids)}
    seen_by_user = train.groupby("userId")["movieId"].agg(set).to_dict()
    user_count = len(user_ids)

    validation_cases = ranking_cases(validation, seen_by_user, user_row_by_id, movie_ids)
    if not validation_cases:
        raise SystemExit("验证集里没有同时拥有训练高分历史和可推荐目标的用户。")
    test_cases = ranking_cases(test, seen_by_user, user_row_by_id, movie_ids)
    adjacency = build_adjacency(high_ratings, user_row_by_id, movie_row_by_id)
    groups = sampling_groups(high_ratings, seen_by_user, user_row_by_id, movie_row_by_id, movie_ids)
    print(
        f"设备 {device}｜训练 {len(train)} 条｜高分图 {user_count} 用户 × {len(movie_ids)} 部电影"
        f"｜{len(high_ratings)} 条关系｜验证 {len(validation_cases)} 人｜测试 {len(test_cases)} 人",
        flush=True,
    )

    validation_baselines = baseline_rankings(validation_cases, high_ratings, movie_ids)
    validation_rows = [
        {"model": name, "depth": None, "epoch": None, **ranking_metrics(validation_cases, ranks)}
        for name, ranks in validation_baselines.items()
    ]
    selected = {}
    history = []
    for depth in DEPTHS:
        best, depth_history = train_depth(
            depth, adjacency, groups, validation_cases, user_count, movie_ids, args, device
        )
        selected[depth] = best
        history.extend(depth_history)
        validation_rows.append(
            {"model": model_name(depth), "depth": depth, "epoch": best.epoch, **best.validation}
        )

    # 用验证数据完成选模，然后统一评估测试集。各层数的测试分数不参与选模。
    chosen_depth = max(DEPTHS[1:], key=lambda depth: metric_key(selected[depth].validation))
    chosen = selected[chosen_depth]
    test_rows = [
        {"model": name, "depth": None, "epoch": None, **ranking_metrics(test_cases, ranks)}
        for name, ranks in baseline_rankings(test_cases, high_ratings, movie_ids).items()
    ]
    for depth, best in selected.items():
        ranks = embedding_rankings(test_cases, best.embeddings, user_count, movie_ids)
        test_rows.append(
            {"model": model_name(depth), "depth": depth, "epoch": best.epoch, **ranking_metrics(test_cases, ranks)}
        )

    validation_report = pd.DataFrame(validation_rows).sort_values("ndcg_at_10", ascending=False)
    test_report = pd.DataFrame(test_rows).sort_values("ndcg_at_10", ascending=False, na_position="last")
    movie_titles = movies.set_index("movieId")["title"].to_dict()
    graph_rankings = embedding_rankings(validation_cases, chosen.embeddings, user_count, movie_ids)
    examples = sample_recommendations(validation_cases, graph_rankings, movie_titles)
    comparison = comparison_payload(
        validation_cases,
        validation_baselines["ItemCF 门槛 3"],
        graph_rankings,
        movie_titles,
        chosen_depth,
    )
    metadata = {
        "seed": args.seed,
        "epochs": args.epochs,
        "embedding_dim": args.embedding_dim,
        "batch_size": args.batch_size,
        "learning_rate": LEARNING_RATE,
        "regularization": REGULARIZATION,
        "device": str(device),
        "high_rating": HIGH_RATING,
        "validation_start": pd.to_datetime(validation_start, unit="s", utc=True).isoformat(),
        "test_start": pd.to_datetime(test_start, unit="s", utc=True).isoformat(),
        "split_ratings": {"train": len(train), "validation": len(validation), "test": len(test)},
        "train_graph": {"users": user_count, "movies": len(movie_ids), "edges": len(high_ratings)},
        "selected_lightgcn": {"depth": chosen_depth, "epoch": chosen.epoch, **chosen.validation},
    }

    # 独立的运行目录使多次实验能并存。全部文件写完后再发布目录。
    output_root = args.output_dir.resolve()
    output_root.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    run_dir = output_root / f"{stamp}-{uuid4().hex[:8]}"
    with TemporaryDirectory(prefix=".pending-", dir=output_root) as temporary:
        staging = Path(temporary) / "results"
        staging.mkdir()
        validation_report.to_csv(staging / "validation_summary.csv", index=False, encoding="utf-8-sig")
        test_report.to_csv(staging / "test_summary.csv", index=False, encoding="utf-8-sig")
        pd.DataFrame(history).to_csv(staging / "training_history.csv", index=False, encoding="utf-8-sig")
        examples.to_csv(staging / "recommendation_samples.csv", index=False, encoding="utf-8-sig")
        (staging / "recommendation_comparison.json").write_text(
            json.dumps(comparison, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        (staging / "experiment.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")
        torch.save(
            {
                "user_ids": user_ids,
                "movie_ids": movie_ids.tolist(),
                "user_vectors": torch.from_numpy(chosen.embeddings[:user_count]),
                "movie_vectors": torch.from_numpy(chosen.embeddings[user_count:]),
                "initial_weights": chosen.initial_weights,
                "metadata": metadata,
            },
            staging / "lightgcn.pt",
        )
        staging.rename(run_dir)

    print("\n验证集对照")
    print(validation_report[["model", "users", "recall_at_10", "ndcg_at_10"]].round(4).to_string(index=False))
    print("\n测试集对照")
    print(test_report[["model", "users", "recall_at_10", "ndcg_at_10"]].round(4).to_string(index=False))
    print(f"按验证 NDCG@10 选出的图模型为 {chosen_depth} 层，第 {chosen.epoch} 轮。")
    print(f"实验结果目录 {run_dir}")


if __name__ == "__main__":
    main()
