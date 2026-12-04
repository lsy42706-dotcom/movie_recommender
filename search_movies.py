from pathlib import Path
from sklearn.metrics.pairwise import cosine_similarity
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer

data_dir = Path(__file__).resolve().parent / "datasets" / "ml-latest-small"
movies = pd.read_csv(data_dir / "movies.csv")
vectorizer = TfidfVectorizer()
title_matrix = vectorizer.fit_transform(movies["title"].fillna(""))

print("片名向量矩阵形状", title_matrix.shape)
keyword = input("请输入电影名关键词：").strip()
if not keyword:
    raise SystemExit("请输入至少一个关键词。")
query_vector = vectorizer.transform([keyword])
print("查询向量形状", query_vector.shape)
print("查询中命中词表的词数", query_vector.nnz)
movies["similarity"] = cosine_similarity(query_vector, title_matrix).ravel()
matches = movies["similarity"] > 0
genre = input("请输入电影类型，直接回车可跳过：").strip().lower()

if genre:
    genre_lists = movies["genres"].fillna("").str.lower().str.split("|", regex=False)
    genre_matches = genre_lists.map(lambda categories: genre in categories)
    matches = matches & genre_matches
results = movies.loc[matches, ["movieId", "title", "genres", "similarity"]]
results = results.sort_values("similarity", ascending=False, kind="stable")

print(results.head(10).to_string(index=False))
