"""用固定的人工标注查询评估搜索，并比较语义索引或重排策略。"""

import argparse
import json
from dataclasses import dataclass
from datetime import datetime, timezone
from functools import partial
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from uuid import uuid4

import pandas as pd

from plot_rerank import chinese_ngrams, rerank_plot_results
from server import movies, search_movies, search_tfidf
from semantic_search import SemanticSearchUnavailable, search_semantic


PROJECT_DIR = Path(__file__).resolve().parent
TOP_K = 10
CASE_COLUMNS = ["query", "query_type", "relevant_movie_ids"]


@dataclass(frozen=True)
class SearchCase:
    query: str
    query_type: str
    relevant_ids: frozenset[int]


def read_cases(path, known_movie_ids):
    frame = pd.read_csv(path, dtype=str, keep_default_na=False, encoding="utf-8-sig")
    missing = [name for name in CASE_COLUMNS if name not in frame]
    if missing:
        raise ValueError(f"评估表缺少列 {', '.join(missing)}。")
    if frame.empty:
        raise ValueError("评估表至少需要一条查询。")

    cases = []
    queries_seen = set()
    for row_number, values in enumerate(frame[CASE_COLUMNS].itertuples(index=False, name=None), start=2):
        query, query_type, movie_ids = (value.strip() for value in values)
        if not query or not query_type or query in queries_seen:
            raise ValueError(f"第 {row_number} 行的查询或类型为空，或查询已出现。")
        try:
            relevant_ids = frozenset(int(value.strip()) for value in movie_ids.split("|"))
        except ValueError as error:
            raise ValueError(f"第 {row_number} 行的电影编号应为整数，多个编号用 | 分隔。") from error
        unknown_ids = relevant_ids - known_movie_ids
        if unknown_ids:
            raise ValueError(f"第 {row_number} 行包含电影目录中没有的编号 {sorted(unknown_ids)}。")

        cases.append(SearchCase(query, query_type, relevant_ids))
        queries_seen.add(query)
    return cases


def case_result(case, items):
    items = items[:TOP_K]
    retrieved_ids = [int(item["movieId"]) for item in items]
    target_rank = next(
        (rank for rank, movie_id in enumerate(retrieved_ids, 1) if movie_id in case.relevant_ids),
        None,
    )
    return {
        "query": case.query,
        "query_type": case.query_type,
        "relevant_movie_ids": "|".join(str(movie_id) for movie_id in sorted(case.relevant_ids)),
        "hit_at_10": target_rank is not None,
        "target_rank": target_rank,
        "result_count": len(items),
        "top_result_title": items[0]["title"] if items else "",
        "returned_movie_ids": "|".join(map(str, retrieved_ids)),
    }


def result_frame(rows):
    details = pd.DataFrame(rows)
    details["target_rank"] = details["target_rank"].astype("Int64")
    return details


def evaluate_cases(cases, search):
    return result_frame([case_result(case, search(case.query)["items"]) for case in cases])


def evaluate_reranking(cases, index_run, weight):
    # 先加载模型和词表，计时只统计预热后的查询。每条查询只做一次 E5 召回。
    warmup = next((case for case in cases if next(chinese_ngrams(case.query), None) is not None), cases[0])
    warmup_items = search_semantic(warmup.query, index_run=index_run)["items"]
    rerank_plot_results(warmup.query, warmup_items, index_run, weight)
    baseline, candidate, timings = [], [], []
    for case in cases:
        start = perf_counter()
        items = search_semantic(case.query, index_run=index_run)["items"]
        recalled_at = perf_counter()
        reranked = rerank_plot_results(case.query, items, index_run, weight)
        reranked_at = perf_counter()
        baseline.append(case_result(case, items))
        candidate.append(case_result(case, reranked))
        timings.append({
            "baseline_ms": (recalled_at - start) * 1000,
            "candidate_ms": (reranked_at - start) * 1000,
            "rerank_ms": (reranked_at - recalled_at) * 1000,
        })
    return result_frame(baseline), result_frame(candidate), pd.DataFrame(timings)


def summarize(details):
    summary = (
        details.groupby("query_type", sort=False, as_index=False)
        .agg(queries=("hit_at_10", "size"), hits=("hit_at_10", "sum"))
    )
    summary.loc[len(summary)] = ["全部", len(details), int(details["hit_at_10"].sum())]
    summary["hit_rate_at_10"] = summary["hits"] / summary["queries"]
    return summary


def compare_rankings(baseline, candidate):
    comparison = baseline[CASE_COLUMNS].copy()
    for name, results in (("baseline", baseline), ("candidate", candidate)):
        comparison[f"{name}_rank"] = results["target_rank"]
        comparison[f"{name}_top_title"] = results["top_result_title"]
        comparison[f"{name}_hit_at_1"] = results["target_rank"].eq(1).fillna(False)
        comparison[f"{name}_hit_at_10"] = results["hit_at_10"]
        reciprocal_rank = 1 / results["target_rank"].astype(float)
        comparison[f"{name}_reciprocal_rank"] = reciprocal_rank.fillna(0)

    # 未进入前 10 统一按第 11 位处理，只比较可见的排名变化。
    rank_change = comparison["baseline_rank"].fillna(TOP_K + 1) - comparison["candidate_rank"].fillna(TOP_K + 1)
    comparison["improved"] = rank_change.gt(0)
    comparison["worsened"] = rank_change.lt(0)
    totals = ["baseline_hit_at_1", "candidate_hit_at_1", "baseline_hit_at_10", "candidate_hit_at_10", "improved", "worsened"]
    grouped = comparison.groupby("query_type", sort=False)
    summary = grouped[totals].sum().astype(int)
    summary.insert(0, "queries", grouped.size())
    total = {"query_type": "全部", "queries": len(comparison), **comparison[totals].sum().astype(int).to_dict()}
    for name in ("baseline", "candidate"):
        column = f"{name}_reciprocal_rank"
        summary[f"{name}_mrr_at_10"] = grouped[column].mean()
        total[f"{name}_mrr_at_10"] = comparison[column].mean()
    return comparison, pd.concat([summary.reset_index(), pd.DataFrame([total])], ignore_index=True)


def main():
    methods = {"tfidf": search_tfidf, "alias": search_movies, "semantic": search_semantic}
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cases", type=Path, default=PROJECT_DIR / "search_eval_cases.csv")
    parser.add_argument("--output-dir", type=Path, default=PROJECT_DIR / "outputs" / "search_eval")
    parser.add_argument("--method", choices=methods, default="tfidf")
    parser.add_argument("--index-run", type=Path, help="指定包含 index.pt 和 documents.csv 的单次语义索引目录")
    comparison_options = parser.add_mutually_exclusive_group()
    comparison_options.add_argument("--compare-index-run", type=Path, help="使用相同查询与 --index-run 指定的基线对照")
    comparison_options.add_argument("--rerank-weight", type=float, help="比较同一索引的 E5 原榜和中文 TF-IDF 重排榜")
    parser.add_argument("--fail-on-regression", action="store_true", help="保存对照报告后，若有查询名次下滑，返回非零退出状态")
    args = parser.parse_args()
    reranking = args.rerank_weight is not None
    comparing = args.compare_index_run is not None or reranking
    if comparing and (args.method != "semantic" or args.index_run is None):
        parser.error("对照实验需要同时指定 --method semantic 和基线 --index-run。")
    if reranking and not (0 <= args.rerank_weight <= 1):
        parser.error("--rerank-weight 需要介于 0 和 1 之间。")
    if args.fail_on_regression and not comparing:
        parser.error("--fail-on-regression 需要同时指定 --compare-index-run 或 --rerank-weight。")
    if args.index_run is not None:
        if args.method != "semantic":
            parser.error("--index-run 仅适用于 --method semantic。")
        methods["semantic"] = partial(search_semantic, index_run=args.index_run.resolve())

    cases = read_cases(args.cases, set(movies["movieId"]))
    try:
        if reranking:
            candidate_run = args.index_run.resolve()
            details, candidate, timings = evaluate_reranking(cases, candidate_run, args.rerank_weight)
        else:
            details = evaluate_cases(cases, methods[args.method])
            if comparing:
                candidate_run = args.compare_index_run.resolve()
                candidate = evaluate_cases(cases, partial(search_semantic, index_run=candidate_run))
    except SemanticSearchUnavailable as error:
        parser.exit(1, f"{error}\n")
    summary = summarize(details)
    if comparing:
        comparison, comparison_summary = compare_rankings(details, candidate)
    if reranking:
        comparison = pd.concat([comparison, timings], axis=1)
        latency = timings.quantile([0.5, 0.95]).rename(index={0.5: "p50", 0.95: "p95"})
        latency.index.name = "percentile"

    output_root = args.output_dir.resolve()
    output_root.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    run = output_root / f"{args.method}-{stamp}-{uuid4().hex[:8]}"
    with TemporaryDirectory(prefix=".pending-", dir=output_root) as folder:
        staging = Path(folder) / "results"
        staging.mkdir()
        details.to_csv(staging / f"{args.method}_details.csv", index=False, encoding="utf-8-sig")
        summary.to_csv(staging / f"{args.method}_summary.csv", index=False, encoding="utf-8-sig")
        if comparing:
            candidate.to_csv(staging / "semantic_candidate_details.csv", index=False, encoding="utf-8-sig")
            comparison.to_csv(staging / "semantic_comparison.csv", index=False, encoding="utf-8-sig")
            comparison_summary.to_csv(staging / "semantic_comparison_summary.csv", index=False, encoding="utf-8-sig")
            metadata = {
                "cases": str(args.cases.resolve()),
                "baseline_index_run": str(args.index_run.resolve()),
                "candidate_index_run": str(candidate_run),
            }
            if reranking:
                latency.to_csv(staging / "semantic_latency.csv", encoding="utf-8-sig")
                metadata["rerank_weight"] = args.rerank_weight
            (staging / "comparison_config.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        staging.rename(run)

    if not comparing:
        print(summary.to_string(index=False, formatters={"hit_rate_at_10": "{:.2%}".format}))
    else:
        print(comparison_summary.to_string(index=False))
    if reranking:
        print(latency.round(3).to_string())
    print(f"评估结果目录 {run}")
    if args.fail_on_regression and comparison["worsened"].any():
        parser.exit(1, f"检测到 {comparison['worsened'].sum()} 条查询名次下滑。\n")


if __name__ == "__main__":
    main()
