import json
import os
import re
import sys
import time
from pathlib import Path
from urllib.parse import urlparse

import requests

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.graph.graph_retriever import graph_search
from app.vector.vector_retriever import vector_search
from app.fusion.rrf_fusion import reciprocal_rank_fusion
from app.llm.answer_generator import generate_answer

QUERIES = [
    "What is GraphRAG?",
    "How does GraphRAG improve RAG?",
    "What are the key benefits of GraphRAG?",
    "Compare GraphRAG with standard RAG",
    "What companies use GraphRAG?",
    "What are the main limitations of GraphRAG?",
    "How does Microsoft implement GraphRAG?",
    "What is the relation between GraphRAG and knowledge graphs?",
    "How does GraphRAG handle retrieval accuracy?",
    "What are the technical components of GraphRAG?",
    "What does the GraphRAG documentation say about indexing?",
    "How is GraphRAG different from vector search?",
    "What evidence supports GraphRAG for enterprise use?",
    "What risks are associated with GraphRAG?",
    "What is the role of entities in GraphRAG?",
    "How does GraphRAG work with LLMs?",
    "What is the GraphRAG architecture?",
    "How does GraphRAG use graph traversal?",
    "What are the main papers or articles about GraphRAG?",
    "What are the tradeoffs of GraphRAG?",
    "How can GraphRAG be deployed?",
    "What is the future of GraphRAG?",
    "How should GraphRAG be evaluated?",
    "What are common GraphRAG use cases?",
    "What makes GraphRAG useful for complex questions?",
]


def _is_probably_hallucinated(answer: str, fused_results: list[dict]) -> bool:
    if not answer or not fused_results:
        return True
    evidence_titles = {str(r.get("title") or "").lower() for r in fused_results if r.get("title")}
    lowered = answer.lower()
    for title in evidence_titles:
        if title and title in lowered:
            return False
    return "i don't know" in lowered or "cannot determine" in lowered or len(lowered.split()) < 10


def _check_url(url: str | None) -> bool:
    if not url:
        return False
    try:
        parsed = urlparse(str(url))
        return bool(parsed.scheme and parsed.netloc)
    except Exception:
        return False


def _preview_ok(item: dict) -> bool:
    title = str(item.get("title") or "").strip()
    preview = str(item.get("preview") or item.get("text") or "").strip()
    preview = re.sub(r"\s+", " ", preview)
    if not preview:
        return False
    if preview.lower() == title.lower():
        return False
    if preview.lower().startswith(("http://", "https://")):
        return False
    return len(preview) >= 24


def validate_query(query: str) -> dict:
    graph_results = graph_search(query, top_k=5)
    vector_results = vector_search(query, top_k=5)
    fused_results = reciprocal_rank_fusion(graph_results, vector_results)
    answer = generate_answer(query, fused_results)

    issues = []
    if not graph_results:
        issues.append("graph retrieval empty")
    if not vector_results:
        issues.append("vector retrieval empty")
    if not fused_results:
        issues.append("rrf fusion empty")
    if not answer or len(str(answer).split()) < 12:
        issues.append("incomplete answer")
    if _is_probably_hallucinated(answer, fused_results):
        issues.append("hallucinated answer")

    for item in graph_results + vector_results + fused_results:
        title = str(item.get("title") or "").strip()
        preview = str(item.get("preview") or item.get("text") or "").strip()
        preview = re.sub(r"\s+", " ", preview)
        if not title or title.lower() in {"untitled document", "untitled"}:
            issues.append("empty title")
            break
        if title.lower().startswith(("http://", "https://")):
            issues.append("URL as title")
            break
        if not preview:
            issues.append("empty preview")
            break
        if preview.lower() == title.lower():
            issues.append("duplicated preview")
            break
        if not _check_url(item.get("url")):
            issues.append("broken URL")
            break
        if not item.get("metadata") and not item.get("sentiment") and not item.get("confidence"):
            issues.append("missing metadata")
            break
        if not item.get("sentiment"):
            issues.append("missing sentiment")
            break
        if item.get("confidence") in {None, ""}:
            issues.append("missing confidence")
            break

    return {
        "query": query,
        "issues": issues,
        "graph_count": len(graph_results),
        "vector_count": len(vector_results),
        "fused_count": len(fused_results),
        "answer_len": len(str(answer).split()),
    }


def run_validation() -> list[dict]:
    results = []
    for query in QUERIES:
        results.append(validate_query(query))
        print(f"{query} -> {results[-1]['issues'] or 'PASS'}")
    return results


if __name__ == "__main__":
    results = run_validation()
    failures = [r for r in results if r["issues"]]
    print("\nSUMMARY")
    print(f"total_queries={len(results)}")
    print(f"passing={len(results) - len(failures)}")
    print(f"failing={len(failures)}")
    for r in failures[:10]:
        print(r["query"], r["issues"])
