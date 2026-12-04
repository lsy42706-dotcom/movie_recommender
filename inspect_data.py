"""MovieLens 实验入口，覆盖数据检查、推荐基线和矩阵分解训练。"""

from math import isfinite, sqrt
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

DATA_DIR = Path(__file__).resolve().parent / "datasets" / "ml-latest-small"


def item_similarity(users_a, users_b, min_common_users=1):
    """按两部电影的高分用户集合计算余弦相似度。"""
    shared_count = len(users_a & users_b)
    if shared_count == 0 or shared_count < min_common_users:
        return 0.0
    return shared_count / sqrt(len(users_a) * len(users_b))


def rank_itemcf(movie_users, seed_user_sets, candidate_ids, min_common_users, *, top_k=10):
    """累加候选电影与高分历史电影的相似度，取分数最高的十部。"""
    scored = []
    for movie_id in candidate_ids:
        users = movie_users.loc[movie_id]
        score = sum(
            item_similarity(users, seed_users, min_common_users)
            for seed_users in seed_user_sets
        )
        if score > 0:
            scored.append((movie_id, score))

    scores = pd.DataFrame(scored, columns=["movieId", "itemcf_score"])
    return scores.sort_values(
        ["itemcf_score", "movieId"], ascending=[False, True]
    ).head(top_k)

def make_embedding_tables(user_count, movie_count, embedding_dim, init_std):
    """按固定种子重新创建两张向量表，供各个训练配置独立使用。"""
    torch.manual_seed(42)
    user_embeddings = nn.Embedding(user_count, embedding_dim)
    movie_embeddings = nn.Embedding(movie_count, embedding_dim)
    nn.init.normal_(user_embeddings.weight, mean=0.0, std=init_std)
    nn.init.normal_(movie_embeddings.weight, mean=0.0, std=init_std)
    return user_embeddings, movie_embeddings


def main():
    # 数据读取与片名匹配
    movies_path = DATA_DIR / "movies.csv"
    ratings_path = DATA_DIR / "ratings.csv"
    for path in (movies_path, ratings_path):
        if not path.is_file():
            raise SystemExit(f"找不到 {path}。请按项目 README 解压 MovieLens Small。")

    movies = pd.read_csv(movies_path)
    ratings = pd.read_csv(ratings_path)

    print(f"电影表 {len(movies):,} 行")
    print(f"评分表 {len(ratings):,} 行")
    print("电影表字段", movies.columns.tolist())
    print("评分表前 5 行")
    print(ratings.head().to_string(index=False))
    movie_id = ratings.loc[1, "movieId"]
    movie = movies.loc[movies["movieId"].eq(movie_id), ["movieId", "title"]]
    print(movie.to_string(index=False))
    ratings_with_titles = ratings.merge(
        movies[["movieId", "title"]],
        on="movieId",
        how="left",
        validate="many_to_one",
    )
    print(ratings_with_titles[["userId", "title", "rating"]].head().to_string(index=False))
    print("合并后评分数", len(ratings_with_titles))
    print("未找到片名的评分数", ratings_with_titles["title"].isna().sum())
    # 时间切分。用两个时间分界点，让相同时刻的评分进入同一组。
    ratings_with_titles["rated_at"] = pd.to_datetime(
        ratings_with_titles["timestamp"], unit="s", utc=True
    )
    columns = ["userId", "title", "rating", "rated_at"]
    print(ratings_with_titles[columns].head().to_string(index=False))
    ratings_sorted = ratings_with_titles.sort_values(
        "rated_at", kind="stable", ignore_index=True
    )
    print("按时间排序后的前 5 条评分")
    print(ratings_sorted[columns].head().to_string(index=False))
    print("是否按时间升序", ratings_sorted["rated_at"].is_monotonic_increasing)
    total = len(ratings_sorted)
    times = ratings_sorted["rated_at"]

    val_start = times.iloc[int(total * 0.70)]
    test_start = times.iloc[int(total * 0.85)]

    # 时间分位切分：按 70% 和 85% 两个分位点,依次得到训练、验证和测试集。
    train = ratings_sorted.loc[times < val_start]
    validation = ratings_sorted.loc[(times >= val_start) & (times < test_start)]
    test = ratings_sorted.loc[times >= test_start]

    print("训练集", len(train))
    print("验证集", len(validation))
    print("测试集", len(test))
    # 用户重叠与数据质量检查：测试期新用户、缺失值、重复评分和星级范围。
    train_users = set(train["userId"])
    test_users = set(test["userId"])

    known_users = test_users & train_users
    new_users = test_users - train_users

    print("测试用户总数", len(test_users))
    print("有训练评分历史的测试用户", len(known_users))
    print("首次出现在测试集的用户", len(new_users))
    print("评分表各列缺失数")
    print(ratings.isna().sum().to_string())

    duplicates = ratings.duplicated(subset=["userId", "movieId"])
    print("重复评分数", duplicates.sum())

    valid_stars = ratings["rating"].between(0.5, 5.0)
    print("无效星级数", (~valid_stars).sum())
    # 热门榜。按训练期收到 4 星及以上评分的次数排序。
    high_ratings = train.loc[train["rating"] >= 4.0]
    popular_movies = (
        high_ratings.groupby(["movieId", "title"])
        .size()
        .reset_index(name="high_rating_count")
        .sort_values(["high_rating_count", "movieId"], ascending=[False, True])
    )

    print("训练集高分次数前 10 名")
    print(popular_movies[["title", "high_rating_count"]].head(10).to_string(index=False))
    # 为 1 号用户生成热门榜推荐，并剔除其已评过的电影。
    user_id = 1
    rated_movie_ids = set(train.loc[train["userId"].eq(user_id), "movieId"])

    recommendations = popular_movies.loc[
        ~popular_movies["movieId"].isin(rated_movie_ids)
    ].head(10)

    print(f"{user_id} 号用户的热门推荐")
    print(recommendations[["title", "high_rating_count"]].to_string(index=False))
    overlap = set(recommendations["movieId"]) & rated_movie_ids
    print("推荐中已评分的电影数", len(overlap))
    assert len(overlap) == 0
    # 保存推荐结果到 outputs 目录，utf-8-sig 编码便于 Excel 直接读取中文片名。
    output_dir = Path(__file__).resolve().parent / "outputs"
    output_dir.mkdir(exist_ok=True)
    recommendations.to_csv(
        output_dir / "popular_recommendations_user_1.csv",
        index=False,
        encoding="utf-8-sig",
    )
    # ItemCF 相似度示例：比较给 Toy Story 与 Toy Story 2 打高分的用户集合。
    toy_story_users = set(
        high_ratings.loc[high_ratings["movieId"].eq(1), "userId"]
    )
    toy_story_2_users = set(
        high_ratings.loc[high_ratings["movieId"].eq(3114), "userId"]
    )
    common_users = toy_story_users & toy_story_2_users

    print("给 Toy Story 打高分的用户数", len(toy_story_users))
    print("给 Toy Story 2 打高分的用户数", len(toy_story_2_users))
    print("两部都打高分的用户数", len(common_users))
    user_count_product = len(toy_story_users) * len(toy_story_2_users)
    similarity = len(common_users) / sqrt(user_count_product)
    print(f"两部电影的 ItemCF 相似度 {similarity:.4f}")
    # ItemCF。每个电影编号对应给它打过高分的用户集合。
    movie_users = high_ratings.groupby("movieId")["userId"].apply(set)
    similar_rows = []

    for movie_id, users in movie_users.drop(index=1).items():
        shared_count = len(toy_story_users & users)
        if shared_count > 0:
            score = shared_count / sqrt(len(toy_story_users) * len(users))
            similar_rows.append((movie_id, shared_count, score))

    similar = pd.DataFrame(
        similar_rows, columns=["movieId", "common_users", "similarity"]
    )
    similar = similar.merge(movies[["movieId", "title"]], on="movieId")
    similar = similar.sort_values(
        ["similarity", "movieId"], ascending=[False, True]
    )
    print(similar[["title", "common_users", "similarity"]].head(10).to_string(index=False))
    itemcf_recommendations = similar.loc[
        ~similar["movieId"].isin(rated_movie_ids)
    ].head(10)

    print("1 号用户的 ItemCF 推荐（以 Toy Story 为起点）")
    print(itemcf_recommendations[["title", "similarity"]].to_string(index=False))
    # 多电影 ItemCF 种子：取该用户最近打高分的 5 部电影作为相似度起点。
    seed_movies = (
        high_ratings.loc[high_ratings["userId"].eq(user_id)]
        .sort_values("rated_at", ascending=False, kind="stable")
        .head(5)
    )

    print(f"{user_id} 号用户最近打高分的电影")
    print(seed_movies[["movieId", "title", "rating", "rated_at"]].to_string(index=False))
    seed_user_sets = [
        movie_users.loc[seed_id] for seed_id in seed_movies["movieId"]
    ]
    min_common_users = 3
    scored_movies = []

    for movie_id, users in movie_users.items():
        if movie_id in rated_movie_ids:
            continue

        score = sum(
            item_similarity(users, seed_users, min_common_users)
            for seed_users in seed_user_sets
        )
        if score > 0:
            scored_movies.append((movie_id, score))

    itemcf_top10 = (
        pd.DataFrame(scored_movies, columns=["movieId", "itemcf_score"])
        .sort_values(["itemcf_score", "movieId"], ascending=[False, True])
        .head(10)
        .merge(movies[["movieId", "title"]], on="movieId", how="left")
    )

    print(f"{user_id} 号用户的多电影 ItemCF 推荐")
    print(itemcf_top10[["title", "itemcf_score"]].to_string(index=False))
    top_movie = itemcf_top10.iloc[0]
    top_users = movie_users.loc[top_movie["movieId"]]
    print(f"\n《{top_movie['title']}》的得分明细")
    # 逐部种子电影回查第一名推荐的分值来源：共同高分人数与相似度贡献。
    for seed in seed_movies.itertuples(index=False):
        seed_users = movie_users.loc[seed.movieId]
        shared_count = len(top_users & seed_users)
        contribution = item_similarity(top_users, seed_users, min_common_users)
        print(f"{seed.title}  共同高分用户 {shared_count}  相似度 {contribution:.6f}")
        adjusted_score = sum(
        item_similarity(top_users, seed_users, min_common_users=3)
        for seed_users in seed_user_sets
    )
    print(f"共同高分至少 3 人时的总分 {adjusted_score:.6f}")
    # 验证目标。把用户在验证期给过高分的候选电影作为命中目标。
    validation_high_ratings = validation.loc[validation["rating"] >= 4.0]
    training_fans = set(high_ratings["userId"])
    validation_fans = set(validation_high_ratings["userId"])
    evaluation_users = sorted(training_fans & validation_fans)

    print("训练和验证都有高分记录的用户数", len(evaluation_users))
    print("前 5 个用户编号", evaluation_users[:5])
    eval_user_id = evaluation_users[0]
    past_ratings = train.loc[train["userId"].eq(eval_user_id)]
    past_movie_ids = set(past_ratings["movieId"])
    candidate_ids = set(movie_users.index) - past_movie_ids

    future_liked_ids = set(
        validation_high_ratings.loc[
            validation_high_ratings["userId"].eq(eval_user_id), "movieId"
        ]
    )
    relevant_ids = future_liked_ids & candidate_ids

    print("验证用户", eval_user_id)
    print("验证期打高分的电影数", len(future_liked_ids))
    print("其中在候选范围内的电影数", len(relevant_ids))
    eval_seed_ids = (
        high_ratings.loc[high_ratings["userId"].eq(eval_user_id)]
        .sort_values("rated_at", ascending=False, kind="stable")
        .head(5)["movieId"]
    )
    eval_seed_user_sets = [movie_users.loc[movie_id] for movie_id in eval_seed_ids]

    # 先演示单个用户的评估：比较共同高分门槛 1 与 3 下的 Recall@10。
    for minimum in (1, 3):
        top10 = rank_itemcf(movie_users, eval_seed_user_sets, candidate_ids, minimum)
        hits = set(top10["movieId"]) & relevant_ids
        recall = len(hits) / len(relevant_ids)

        print(
            f"门槛 {minimum}｜推荐 {len(top10)} 部｜"
            f"命中 {len(hits)} 部｜Recall@10 {recall:.2%}"
        )
        comparison_rows = []

    # Recall@10 对照。热门榜和两种 ItemCF 共用每位用户的候选和命中目标。
    for check_user in evaluation_users:
        seen_ids = set(train.loc[train["userId"].eq(check_user), "movieId"])
        user_candidates = set(movie_users.index) - seen_ids
        user_targets = set(
            validation_high_ratings.loc[
                validation_high_ratings["userId"].eq(check_user), "movieId"
            ]
        ) & user_candidates

        if not user_targets:
            continue

        seed_ids = (
            high_ratings.loc[high_ratings["userId"].eq(check_user)]
            .sort_values("rated_at", ascending=False, kind="stable")
            .head(5)["movieId"]
        )
        seed_sets = [movie_users.loc[movie_id] for movie_id in seed_ids]

        methods = {
            "热门榜": popular_movies.loc[
                popular_movies["movieId"].isin(user_candidates), "movieId"
            ].head(10),
            "ItemCF 门槛 1": rank_itemcf(movie_users, seed_sets, user_candidates, 1)["movieId"],
            "ItemCF 门槛 3": rank_itemcf(movie_users, seed_sets, user_candidates, 3)["movieId"],
        }

        for method, ids in methods.items():
            hits = len(set(ids) & user_targets)
            comparison_rows.append(
                (check_user, method, len(ids), hits / len(user_targets))
            )

    # 汇总全部评估用户的结果：按方法统计平均清单长度与平均 Recall@10。
    scores = pd.DataFrame(
        comparison_rows,
        columns=["userId", "method", "list_size", "recall_at_10"],
    )
    summary = scores.groupby("method", sort=False).agg(
        users=("userId", "nunique"),
        avg_list_size=("list_size", "mean"),
        mean_recall_at_10=("recall_at_10", "mean"),
    ).sort_values("mean_recall_at_10", ascending=False)

    summary.to_csv(output_dir / "validation_model_comparison.csv", encoding="utf-8-sig")
    print("\n验证集推荐方法对照")
    print(summary.round(4).to_string())
    # 编号映射。原始编号在列表中的位置就是向量表的行号。
    user_ids = sorted(train["userId"].unique())
    movie_ids = sorted(train["movieId"].unique())

    user_to_index = {uid: i for i, uid in enumerate(user_ids)}
    movie_to_index = {mid: i for i, mid in enumerate(movie_ids)}

    print("用户向量表行数", len(user_to_index))
    print("电影向量表行数", len(movie_to_index))
    print("1 号用户的向量行号", user_to_index[1])
    # 单条评分与批量预测演示
    embedding_dim = 32
    user_embeddings, movie_embeddings = make_embedding_tables(
        len(user_to_index), len(movie_to_index), embedding_dim, init_std=1.0
    )

    print("用户向量表形状", tuple(user_embeddings.weight.shape))
    print("电影向量表形状", tuple(movie_embeddings.weight.shape))

    # 用 1 号用户和 1 号电影构建两条向量，演示单条评分的前向预测。
    user_index = torch.tensor(user_to_index[1], dtype=torch.long)
    user_vector = user_embeddings(user_index)
    print("1 号用户向量形状", tuple(user_vector.shape))
    movie_index = torch.tensor(movie_to_index[1], dtype=torch.long)
    movie_vector = movie_embeddings(movie_index)

    predicted_rating = torch.dot(user_vector, movie_vector)
    print("预测值形状", tuple(predicted_rating.shape))
    print("训练前的预测评分", predicted_rating.item())
    actual_rating = train.loc[
        train["userId"].eq(1) & train["movieId"].eq(1), "rating"
    ].iloc[0]

    target_rating = torch.tensor(actual_rating, dtype=torch.float32)
    loss = nn.MSELoss()(predicted_rating, target_rating)

    print("真实评分", target_rating.item())
    print("单条评分的损失", loss.item())
    # 反向传播后检查两条向量是否都拿到梯度，且只有涉及的电影行有梯度。
    loss.backward()

    user_grad = user_embeddings.weight.grad[user_index]
    movie_grad = movie_embeddings.weight.grad[movie_index]

    print("用户向量的梯度形状", tuple(user_grad.shape))
    print("电影向量的梯度形状", tuple(movie_grad.shape))
    movie_grads = movie_embeddings.weight.grad
    rows_with_gradient = (movie_grads != 0).any(dim=1)

    print("有非零梯度的电影行数", rows_with_gradient.sum().item())
    print("有非零梯度的电影行号", rows_with_gradient.nonzero(as_tuple=True)[0].tolist())
    # 用 SGD 沿梯度更新一次，对比更新前后损失是否下降。
    optimizer = torch.optim.SGD(
        [user_embeddings.weight, movie_embeddings.weight],
        lr=0.001,
    )
    loss_before = loss.item()
    optimizer.step()

    with torch.no_grad():
        updated_prediction = torch.dot(
            user_embeddings(user_index), movie_embeddings(movie_index)
        )
        loss_after = nn.MSELoss()(updated_prediction, target_rating).item()

    print(f"更新前损失 {loss_before:.6f}")
    print(f"更新后损失 {loss_after:.6f}")
    # 批量前向演示：4 条评分一次预测，验证向量化与逐条点积结果一致。
    batch = train.head(4)
    batch_user_indices = torch.tensor(
        batch["userId"].map(user_to_index).tolist(), dtype=torch.long
    )
    batch_movie_indices = torch.tensor(
        batch["movieId"].map(movie_to_index).tolist(), dtype=torch.long
    )
    batch_targets = torch.tensor(batch["rating"].tolist(), dtype=torch.float32)

    batch_user_vectors = user_embeddings(batch_user_indices)
    batch_movie_vectors = movie_embeddings(batch_movie_indices)
    batch_predictions = (batch_user_vectors * batch_movie_vectors).sum(dim=1)

    print("批量用户向量形状", tuple(batch_user_vectors.shape))
    print("批量预测形状", tuple(batch_predictions.shape))    
    optimizer.zero_grad()
    batch_loss = nn.MSELoss()(batch_predictions, batch_targets)
    batch_loss.backward()
    optimizer.step()

    print("这批评分的平均平方误差", batch_loss.item())
    # 批量训练数据。每条评分包含用户行号、电影行号和真实星级。
    train_user_indices = torch.tensor(
        train["userId"].map(user_to_index).to_numpy(), dtype=torch.long
    )
    train_movie_indices = torch.tensor(
        train["movieId"].map(movie_to_index).to_numpy(), dtype=torch.long
    )
    train_targets = torch.tensor(train["rating"].to_numpy(), dtype=torch.float32)

    train_dataset = TensorDataset(train_user_indices, train_movie_indices, train_targets)
    shuffle_generator = torch.Generator()
    train_loader = DataLoader(
        train_dataset, batch_size=256, shuffle=True, generator=shuffle_generator
    )

    print("训练评分数", len(train_dataset))
    print("一个 epoch 有多少批", len(train_loader))

    # 评分验证。用户和电影都需要在训练期建立过向量行号。
    known_validation = validation.loc[
        validation["userId"].isin(user_to_index.keys())
        & validation["movieId"].isin(movie_to_index.keys())
    ]
    val_users = torch.tensor(
        known_validation["userId"].map(user_to_index).to_numpy(), dtype=torch.long
    )
    val_movies = torch.tensor(
        known_validation["movieId"].map(movie_to_index).to_numpy(), dtype=torch.long
    )
    val_targets = torch.tensor(
        known_validation["rating"].to_numpy(), dtype=torch.float32
    )

    loss_fn = nn.MSELoss()
    print("可预测的验证评分数", len(known_validation), "/", len(validation))
    # 均值基线：不学任何特征，始终预测训练期平均评分，作为对照下限。
    train_mean_rating = float(train["rating"].mean())
    mean_predictions = torch.full_like(val_targets, train_mean_rating)
    mean_val_mse = loss_fn(mean_predictions, val_targets).item()

    # 矩阵分解对照。每组重新创建权重和优化器，并复用同一训练顺序。
    # 四组配置交叉验证优化器、初始化尺度和评分基准对验证 MSE 的影响。
    validation_rows = []
    best_checkpoint = None
    for optimizer_class, init_std, base_rating in (
        (torch.optim.SGD, 1.0, 0.0),
        (torch.optim.SGD, 0.05, 0.0),
        (torch.optim.SGD, 0.05, train_mean_rating),
        (torch.optim.Adam, 0.05, train_mean_rating),
    ):
        user_embeddings, movie_embeddings = make_embedding_tables(
            len(user_to_index), len(movie_to_index), embedding_dim, init_std
        )
        optimizer = optimizer_class(
            [user_embeddings.weight, movie_embeddings.weight], lr=0.001
        )
        optimizer_name = optimizer_class.__name__
        shuffle_generator.manual_seed(42)
        print(
            f"\n优化器 {optimizer_name}｜初始化标准差 {init_std}｜"
            f"评分基准 {base_rating:.4f}｜随机种子 42"
        )

        for epoch in range(1, 6):
            squared_error_sum = 0.0
            sample_count = 0

            for user_indices, movie_indices, targets in train_loader:
                optimizer.zero_grad()
                users = user_embeddings(user_indices)
                movies_batch = movie_embeddings(movie_indices)
                # 每条预测等于评分基准加上用户向量与电影向量的点积。
                predictions = base_rating + (users * movies_batch).sum(dim=1)
                loss = loss_fn(predictions, targets)
                loss.backward()
                optimizer.step()

                batch_size = targets.numel()
                # 用实际批大小还原平方误差总和，最后按总评分数求平均。
                squared_error_sum += loss.item() * batch_size
                sample_count += batch_size

            epoch_mse = squared_error_sum / sample_count
            print(f"第 {epoch} 轮｜评分数 {sample_count}｜训练 MSE {epoch_mse:.4f}")

        with torch.no_grad():
            val_predictions = base_rating + (
                user_embeddings(val_users) * movie_embeddings(val_movies)
            ).sum(dim=1)
            val_mse = loss_fn(val_predictions, val_targets).item()
        validation_rows.append((optimizer_name, init_std, base_rating, val_mse))

        # 选模与模型快照。保留验证 MSE 最低的权重和它对应的编号顺序。
        if isfinite(val_mse) and (
            best_checkpoint is None or val_mse < best_checkpoint["val_mse"]
        ):
            best_checkpoint = {
                "user_weights": user_embeddings.weight.detach().cpu().clone(),
                "movie_weights": movie_embeddings.weight.detach().cpu().clone(),
                "user_ids": [int(uid) for uid in user_ids],
                "movie_ids": [int(mid) for mid in movie_ids],
                "base_rating": base_rating,
                "optimizer": optimizer_name,
                "init_std": init_std,
                "val_mse": val_mse,
            }

    print("\n矩阵分解验证对照")
    comparison = pd.DataFrame(
        validation_rows, columns=["优化器", "初始化标准差", "评分基准", "验证 MSE"]
    )
    print(comparison.round(4).to_string(index=False))
    print(f"训练集平均评分 {train_mean_rating:.4f}")
    print(f"均值基线的验证 MSE {mean_val_mse:.4f}")

    # 保存权重。完整写出临时文件后再替换正式文件，避免中断留下不完整的权重。
    if best_checkpoint is None:
        raise RuntimeError("没有得到有效的验证 MSE，无法保存模型。")
    checkpoint_path = output_dir / "matrix_factorization.pt"
    with TemporaryDirectory(prefix="mf-checkpoint-", dir=output_dir) as temp_dir:
        staged_path = Path(temp_dir) / checkpoint_path.name
        torch.save(best_checkpoint, staged_path)
        staged_path.replace(checkpoint_path)

    print("已保存模型", checkpoint_path)
    print(
        f"入选优化器 {best_checkpoint['optimizer']}｜"
        f"验证 MSE {best_checkpoint['val_mse']:.4f}"
    )


if __name__ == "__main__":
    main()