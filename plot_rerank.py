"""用中文字符 TF-IDF 为 E5 召回的剧情候选重排。"""

import re
from collections import defaultdict
from functools import lru_cache
from unicodedata import normalize

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer


HAN_WORDS = re.compile(r"[\u3400-\u9fff\U00020000-\U000323af]+")


def chinese_ngrams(text):
    # 标点或其他字符断开后再切片，避免把相邻句子拼成一个词组。
    for span in HAN_WORDS.findall(normalize("NFKC", text)):
        for length in (2, 3):
            for start in range(len(span) - length + 1):
                yield span[start:start + length]


def extract_plot(document):
    # 现有索引把摘要夹在 Plot 和后续字段之间，双语摘要可能跨行。
    _, _, plot = document.partition("\nPlot: ")
    return re.split(r"\n(?:Genres|Tags): ", plot, maxsplit=1)[0]


@lru_cache(maxsize=2)
def load_plot_tfidf(index_run):
    documents = pd.read_csv(index_run / "documents.csv", usecols=["movieId", "document"], keep_default_na=False)
    passages = [(row.movieId, extract_plot(row.document)) for row in documents.itertuples(index=False)]
    fragment_path = index_run / "plot_fragments.csv"
    if fragment_path.is_file():
        fragments = pd.read_csv(fragment_path, usecols=["movieId", "fragment"], keep_default_na=False)
        passages.extend(fragments[["movieId", "fragment"]].itertuples(index=False, name=None))

    texts = []
    rows_by_movie = defaultdict(list)
    for movie_id, text in passages:
        if next(chinese_ngrams(text), None) is not None:
            rows_by_movie[movie_id].append(len(texts))
            texts.append(text)
    if not texts:
        return None

    # 整个索引共用词表及 IDF，避免受单次召回的候选组合影响。
    vectorizer = TfidfVectorizer(analyzer=chinese_ngrams)
    return vectorizer, vectorizer.fit_transform(texts), rows_by_movie


def plot_keyword_scores(query, movie_ids, index_run):
    if next(chinese_ngrams(query), None) is None:
        return {}
    index = load_plot_tfidf(index_run)
    if index is None:
        return {}

    vectorizer, matrix, rows_by_movie = index
    query_vector = vectorizer.transform([query])
    if query_vector.nnz == 0:
        return {}

    candidate_rows = [(movie_id, row) for movie_id in movie_ids for row in rows_by_movie.get(movie_id, ())]
    if not candidate_rows:
        return {}
    scores = (matrix[[row for _, row in candidate_rows]] @ query_vector.T).toarray().ravel()
    best_scores = {}
    for (movie_id, _), score in zip(candidate_rows, scores):
        best_scores[movie_id] = max(best_scores.get(movie_id, 0.0), float(score))
    return best_scores


def rerank_plot_results(query, items, index_run, weight):
    keyword_scores = plot_keyword_scores(query, [item["movieId"] for item in items], index_run)
    # sorted 保留同分电影的 E5 顺序。结果里的 similarity 仍是 E5 相似度。
    return sorted(
        items,
        key=lambda item: item["similarity"] + weight * keyword_scores.get(item["movieId"], 0.0),
        reverse=True,
    )
