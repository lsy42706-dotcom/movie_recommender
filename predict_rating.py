from pathlib import Path
import pandas as pd
import torch

# 从脚本所在目录定位已保存的权重，可以从其他目录运行这个脚本。
checkpoint_path = Path(__file__).resolve().parent / "outputs" / "matrix_factorization.pt"
checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)

user_id = 21
movie_id = 44

# MovieLens 的原始编号对应权重表中的行号。
user_row = checkpoint["user_ids"].index(user_id)
movie_row = checkpoint["movie_ids"].index(movie_id)

# 训练时使用的评分公式为全局评分基准加上用户向量与电影向量的点积。
user_vector = checkpoint["user_weights"][user_row]
movie_vector = checkpoint["movie_weights"][movie_row]
prediction = checkpoint["base_rating"] + torch.dot(user_vector, movie_vector).item()

print(f"用户 {user_id} 对电影 {movie_id} 的预测评分为 {prediction:.4f} 星")
data_dir = Path(__file__).resolve().parent / "datasets" / "ml-latest-small"
ratings = pd.read_csv(data_dir / "ratings.csv").sort_values("timestamp", kind="stable")
movies = pd.read_csv(data_dir / "movies.csv")

# 沿用训练时的时间分界点。
val_start = ratings["timestamp"].iloc[int(len(ratings) * 0.70)]
train = ratings.loc[ratings["timestamp"] < val_start]

# 每一行电影向量与同一个用户向量做点积，再加上评分基准。
scores = checkpoint["base_rating"] + checkpoint["movie_weights"] @ user_vector
scored_movies = pd.DataFrame({
    "movieId": checkpoint["movie_ids"],
    "predicted_rating": scores.numpy(),
})

# 沿用热门榜和 ItemCF 的候选范围，并排除该用户在训练期评过的电影。
candidate_ids = train.loc[train["rating"].ge(4.0), "movieId"]
seen_ids = train.loc[train["userId"].eq(user_id), "movieId"]
eligible = scored_movies["movieId"].isin(candidate_ids) & ~scored_movies["movieId"].isin(seen_ids)

top10 = (
    scored_movies.loc[eligible]
    .sort_values(["predicted_rating", "movieId"], ascending=[False, True])
    .head(10)
    .merge(movies[["movieId", "title"]], on="movieId", validate="one_to_one")
)

print("候选电影数", eligible.sum())
print(top10.round(4).to_string(index=False))
# 取验证期的评分记录。
test_start = ratings["timestamp"].iloc[int(len(ratings) * 0.85)]
validation = ratings.loc[
    ratings["timestamp"].ge(val_start) & ratings["timestamp"].lt(test_start)
]

# 该用户在验证期打过高分、且属于候选范围的电影才计入目标。
validation_high = validation.loc[
    validation["userId"].eq(user_id) & validation["rating"].ge(4.0),
    "movieId",
]
target_ids = set(validation_high) & set(scored_movies.loc[eligible, "movieId"])

# 在推荐列表里找出命中的电影。
hits = top10.loc[top10["movieId"].isin(target_ids)]
print("可推荐的验证目标数", len(target_ids))
print("命中电影数", len(hits))
if target_ids:
    print(f"Recall@10 {len(hits) / len(target_ids):.2%}")
else:
    print("该用户没有可推荐的验证目标")
print(hits[["movieId", "title"]].to_string(index=False))
# 选出训练期和验证期都打过高分的用户，沿用前面的对照范围。
train_high = train.loc[train["rating"].ge(4.0)]
val_high = validation.loc[validation["rating"].ge(4.0)]
evaluation_users = sorted(set(train_high["userId"]) & set(val_high["userId"]))
catalog_ids = set(candidate_ids)

recalls = []
list_sizes = []

for uid in evaluation_users:
    # 从候选范围中去掉这位用户在训练期评过的电影。
    seen = set(train.loc[train["userId"].eq(uid), "movieId"])
    candidates = catalog_ids - seen
    targets = set(val_high.loc[val_high["userId"].eq(uid), "movieId"]) & candidates
    if not targets:
        continue

    # 用当前用户的向量给候选电影打分，再取分数最高的 10 部。
    row = checkpoint["user_ids"].index(uid)
    vector = checkpoint["user_weights"][row]
    scores = checkpoint["base_rating"] + checkpoint["movie_weights"] @ vector
    by_movie = pd.Series(scores.numpy(), index=checkpoint["movie_ids"])
    recommended = by_movie.loc[sorted(candidates)].nlargest(10).index

    recalls.append(len(set(recommended) & targets) / len(targets))
    list_sizes.append(len(recommended))

# 读入已有的热门榜和 ItemCF 结果，加入矩阵分解这一行。
comparison = pd.read_csv(checkpoint_path.parent / "validation_model_comparison.csv")
comparison.loc[len(comparison)] = {
    "method": "矩阵分解",
    "users": len(recalls),
    "avg_list_size": sum(list_sizes) / len(list_sizes),
    "mean_recall_at_10": sum(recalls) / len(recalls),
}
comparison = comparison.sort_values("mean_recall_at_10", ascending=False)
print(comparison.to_string(
    index=False,
    formatters={"mean_recall_at_10": "{:.2%}".format},
))
# 热门榜只用训练期的 4 星及以上评分来排序。
popular_order = (
    train_high.groupby("movieId")
    .size()
    .reset_index(name="high_count")
    .sort_values(["high_count", "movieId"], ascending=[False, True])
)["movieId"]

train_history = train.groupby("userId")["movieId"].agg(set).to_dict()
test = ratings.loc[ratings["timestamp"].ge(test_start)]

test_rows = []
for uid, history in test.groupby("userId"):
    seen = train_history.get(uid, set())
    group = "有训练历史" if uid in train_history else "无训练历史"

    # 测试期的高分记录用来检查命中，只统计候选范围内的目标。
    test_high_ids = set(history.loc[history["rating"].ge(4.0), "movieId"])
    targets = test_high_ids & (catalog_ids - seen)

    recall = None
    if targets:
        recommended = popular_order.loc[~popular_order.isin(seen)].head(10)
        recall = len(set(recommended) & targets) / len(targets)

    test_rows.append((group, recall))

test_summary = (
    pd.DataFrame(test_rows, columns=["group", "recall_at_10"])
    .groupby("group")
    .agg(
        total_users=("recall_at_10", "size"),
        evaluated_users=("recall_at_10", "count"),
        mean_recall_at_10=("recall_at_10", "mean"),
    )
)
print("热门榜测试集分组结果")
print(test_summary.to_string(
    formatters={"mean_recall_at_10": "{:.2%}".format},
))
# 排除 15 号用户在训练期评过的电影，再从第 1 名开始编号。
example_user = 15
example_seen = train_history[example_user]
ordered_ids = popular_order.loc[~popular_order.isin(example_seen)]
rank_by_movie = {mid: rank for rank, mid in enumerate(ordered_ids, start=1)}

# 取该用户在测试期打过高分的电影，并查出它们的热门榜排名。
audit = test.loc[
    test["userId"].eq(example_user) & test["rating"].ge(4.0),
    ["movieId", "rating"],
].merge(movies[["movieId", "title"]], on="movieId", validate="one_to_one")

audit["rank"] = audit["movieId"].map(rank_by_movie).astype("Int64")
audit["status"] = "候选排名超过 10"
audit.loc[audit["rank"].isna(), "status"] = "未进入候选"
audit.loc[audit["rank"].le(10), "status"] = "命中 Top 10"

print(audit["status"].value_counts().to_string())
examples = audit.sort_values(["rank", "movieId"]).groupby("status", sort=False).head(2)
print(examples[["title", "rating", "rank", "status"]].to_string(index=False))