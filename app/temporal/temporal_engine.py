from app.graph.graph_retriever import graph_search
from app.vector.vector_retriever import vector_search
from app.fusion.rrf_fusion import reciprocal_rank_fusion

QUARTER_MAP = {
    "q4 2025": "Q4 2025",
    "q1 2026": "Q1 2026",
    "q2 2026": "Q2 2026",
    "last quarter": "Q1 2026",
    "past 6 months": None,
}


def parse_time_expression(query: str) -> str | None:
    q = query.lower()
    for phrase, quarter in QUARTER_MAP.items():
        if phrase in q:
            return quarter
    return None


def temporal_compare(query: str, quarter_a: str, quarter_b: str) -> dict:
    def fetch(quarter):
        graph_results = graph_search(query, quarter_filter=quarter, top_k=5)
        vector_results = vector_search(query, quarter_filter=quarter, top_k=5)
        return reciprocal_rank_fusion(graph_results, vector_results)

    results_a = fetch(quarter_a)
    results_b = fetch(quarter_b)

    sentiments_a = [item["sentiment"] for item in results_a if item.get("sentiment")]
    sentiments_b = [item["sentiment"] for item in results_b if item.get("sentiment")]

    return {
        "query": query,
        "period_a": {
            "quarter": quarter_a,
            "results": results_a,
            "sentiment_distribution": _count(sentiments_a),
        },
        "period_b": {
            "quarter": quarter_b,
            "results": results_b,
            "sentiment_distribution": _count(sentiments_b),
        },
    }


def _count(items: list[str]) -> dict:
    counts = {}
    for item in items:
        counts[item] = counts.get(item, 0) + 1
    return counts
