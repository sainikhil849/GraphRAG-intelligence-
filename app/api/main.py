from fastapi import FastAPI, Query
from typing import Optional
from app.graph.graph_retriever import graph_search, get_last_graph_latency
from app.vector.vector_retriever import vector_search, get_last_vector_latency
from app.fusion.rrf_fusion import reciprocal_rank_fusion
from app.temporal.temporal_engine import parse_time_expression, temporal_compare
from app.llm.answer_generator import generate_answer, get_last_answer_latency

app = FastAPI(title="GraphRAG Reddit Intelligence")


@app.get("/health")
def health_check() -> dict:
    return {"status": "ok"}


@app.get("/search")
def search(
    query: str = Query(..., description="User question to search."),
    quarter: Optional[str] = Query(None, description="Optional quarter filter, e.g. Q4 2025."),
    source: Optional[str] = Query(None, description="Optional source filter: reddit or external."),
) -> dict:
    graph_results = graph_search(query, quarter_filter=quarter, source_filter=source, top_k=5)
    vector_results = vector_search(query, quarter_filter=quarter, source_filter=source, top_k=5)
    fused_results = reciprocal_rank_fusion(graph_results, vector_results)
    answer = generate_answer(query, fused_results)

    return {
        "query": query,
        "quarter_filter": quarter,
        "source_filter": source,
        "graph_results": graph_results,
        "vector_results": vector_results,
        "fused_results": fused_results,
        "answer": answer,
        "latencies": {
            "graph_search_seconds": get_last_graph_latency(),
            "vector_search_seconds": get_last_vector_latency(),
            "answer_generation_seconds": get_last_answer_latency(),
        },
    }


@app.get("/metrics")
def metrics() -> dict:
    return {
        "graph_search_seconds": get_last_graph_latency(),
        "vector_search_seconds": get_last_vector_latency(),
        "answer_generation_seconds": get_last_answer_latency(),
    }


@app.get("/temporal")
def temporal(
    query: str = Query(..., description="Temporal query."),
    period_a: str = Query(..., description="First quarter, e.g. Q4 2025."),
    period_b: str = Query(..., description="Second quarter, e.g. Q1 2026."),
) -> dict:
    comparison = temporal_compare(query, period_a, period_b)
    answer = generate_answer(query, comparison["period_a"]["results"] + comparison["period_b"]["results"], temporal_context=comparison)

    return {
        "query": query,
        "comparison": comparison,
        "answer": answer,
    }
