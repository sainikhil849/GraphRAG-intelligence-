from app.graph.graph_retriever import graph_search
from app.vector.vector_retriever import vector_search
from app.fusion.rrf_fusion import reciprocal_rank_fusion
from app.temporal.temporal_engine import temporal_compare
from app.llm.answer_generator import generate_answer


def print_results(title: str, results: list[dict]) -> None:
    print(f"\n--- {title} ---")
    for idx, item in enumerate(results[:5], start=1):
        print(
            f"{idx}. [{item.get('source','')}] "
            f"{item.get('author','unknown')} | r/{item.get('subreddit','')} | "
            f"{item.get('quarter','')} | score={item.get('score', 0):.3f}\n"
            f"    {item.get('text','')[:200]}"
        )


def run_demo(query: str, label: str, source: str | None = None, quarter_a: str = None, quarter_b: str = None):
    print("\n" + "=" * 80)
    print(f"QUERY TYPE: {label}")
    print(f"QUERY: {query}")
    if source:
        print(f"SOURCE FILTER: {source}")
    print("=" * 80)

    graph_results = graph_search(query, source_filter=source, top_k=5)
    vector_results = vector_search(query, source_filter=source, top_k=5)
    fused_results = reciprocal_rank_fusion(graph_results, vector_results)

    print_results("Graph Results", graph_results)
    print_results("Vector Results", vector_results)
    print_results("Fused Results (RRF)", fused_results)

    temporal_context = None
    if quarter_a and quarter_b:
        temporal_context = temporal_compare(query, quarter_a, quarter_b)
        print(f"\n--- Temporal Comparison: {quarter_a} vs {quarter_b} ---")
        print(f"  {quarter_a}: {temporal_context['period_a']['sentiment_distribution']}")
        print(f"  {quarter_b}: {temporal_context['period_b']['sentiment_distribution']}")

    print("\n--- Final Answer ---")
    answer = generate_answer(query, fused_results, temporal_context)
    print(answer)


if __name__ == "__main__":
    run_demo("What are the most common concerns about RAG systems?", "VECTOR-DOMINANT")
    run_demo("Which authors discuss AI regulation most frequently?", "GRAPH-DOMINANT")
    run_demo(
        "Who are the influential voices discussing open-source LLMs and what are they saying?",
        "HYBRID",
    )
    run_demo(
        "What are the most relevant recent web articles about RAG innovation?",
        "EXTERNAL",
        source="external",
    )
    run_demo(
        "How has sentiment around RAG systems changed over the last 6 months?",
        "TEMPORAL",
        quarter_a="Q4 2025",
        quarter_b="Q1 2026",
    )
