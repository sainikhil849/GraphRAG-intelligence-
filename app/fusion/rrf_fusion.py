def reciprocal_rank_fusion(graph_results: list[dict], vector_results: list[dict], k: int = 60) -> list[dict]:
    scores = {}
    docs = {}

    for rank, result in enumerate(graph_results, start=1):
        doc_id = result["id"]
        scores[doc_id] = scores.get(doc_id, 0.0) + 1.0 / (k + rank)
        docs[doc_id] = result

    for rank, result in enumerate(vector_results, start=1):
        doc_id = result["id"]
        scores[doc_id] = scores.get(doc_id, 0.0) + 1.0 / (k + rank)
        docs.setdefault(doc_id, result)

    fused = sorted(
        [{**doc, "rrf_score": scores[doc_id]} for doc_id, doc in docs.items()],
        key=lambda item: item["rrf_score"],
        reverse=True,
    )
    return fused
