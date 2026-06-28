import json
import os
import time
from pathlib import Path
from urllib.parse import ParseResult, urlparse, urlunparse

from app.graph.graph_builder import build_graph
from app.ingestion.dynamic_acquisition import acquire_external_content
from app.ingestion.entity_extractor import enrich_item
from app.vector.vector_store import build_vector_index, get_collection

CURRENT_DATA_PATH = Path("data/enriched_data.json")
BACKUP_DATA_PATH = Path("data/enriched_data.backup-preserved-88.json")
EXPANDED_DATA_PATH = Path("data/enriched_data.expanded.json")
FINAL_DATA_PATH = Path("data/enriched_data.json")

QUERIES = [
    "GraphRAG architecture and hybrid retrieval",
    "retrieval augmented generation production practices",
    "knowledge graph augmented retrieval systems",
    "RAG evaluation metrics and retrieval accuracy",
    "open source LLM retrieval systems",
    "graph augmented retrieval examples",
    "hybrid retrieval systems with knowledge graphs",
    "external web document retrieval for RAG",
    "knowledge graph and vector retrieval integration",
    "web document retrieval strategies for RAG",
    "enterprise hybrid retrieval architectures",
    "graph-assisted retrieval augmented generation use cases",
    "retrieval augmented generation with external articles",
    "graph and vector search best practices",
]
BATCH_LIMIT = 40
MIN_FINAL_DOCUMENTS = 100


def normalize_url(url: str) -> str:
    if not url:
        return ""

    parsed = urlparse(url.strip())
    scheme = parsed.scheme.lower() if parsed.scheme else "https"
    netloc = parsed.netloc.lower().rstrip("/")
    path = parsed.path.rstrip("/")
    if not path:
        path = "/"

    normalized = ParseResult(
        scheme=scheme,
        netloc=netloc,
        path=path,
        params="",
        query=parsed.query,
        fragment="",
    )
    return urlunparse(normalized)


def preserve_current_dataset() -> list[dict]:
    if not CURRENT_DATA_PATH.exists():
        raise FileNotFoundError(f"Current dataset not found at {CURRENT_DATA_PATH}")

    with CURRENT_DATA_PATH.open("r", encoding="utf-8") as handle:
        current_data = json.load(handle)

    current_count = len(current_data)
    backup_count = None
    if BACKUP_DATA_PATH.exists():
        try:
            with BACKUP_DATA_PATH.open("r", encoding="utf-8") as handle:
                backup_count = len(json.load(handle))
        except Exception:
            backup_count = None

    if not BACKUP_DATA_PATH.exists() or backup_count != current_count:
        BACKUP_DATA_PATH.parent.mkdir(parents=True, exist_ok=True)
        BACKUP_DATA_PATH.write_text(json.dumps(current_data, indent=2), encoding="utf-8")
        print(f"Created/updated backup of existing dataset at {BACKUP_DATA_PATH}")
    else:
        print(f"Backup already exists at {BACKUP_DATA_PATH} and matches current dataset")

    return current_data


def build_preserved_url_index(items: list[dict]) -> set[str]:
    seen_urls = set()
    for item in items:
        url = normalize_url(item.get("url", ""))
        if url:
            seen_urls.add(url)
        else:
            title = item.get("title", "").strip().lower()
            if title:
                seen_urls.add(f"title:{title}")
    return seen_urls


def should_keep_item(item: dict) -> bool:
    body = item.get("body", "") or ""
    title = item.get("title", "") or ""
    if not body.strip() or len(body.strip()) < 80:
        return False
    if not title.strip():
        return False
    return True


def collect_new_documents(existing_urls: set[str]) -> list[dict]:
    new_documents = []
    seen_urls = set(existing_urls)

    for idx, query in enumerate(QUERIES, start=1):
        print(f"\n=== QUERY {idx}/{len(QUERIES)}: {query!r} ===")
        raw_articles, _ = acquire_external_content(query=query, limit=BATCH_LIMIT)
        print(f"  Retrieved {len(raw_articles)} candidate external articles")

        for raw_item in raw_articles:
            url = normalize_url(raw_item.get("url", ""))
            title = (raw_item.get("title", "") or "").strip()
            if not should_keep_item(raw_item):
                print(f"  Skipping candidate missing title/body or too short: {url if url else title}")
                continue

            dedupe_key = url if url else f"title:{title.lower()}"
            if not dedupe_key or dedupe_key in seen_urls:
                print(f"  Skipping duplicate candidate: {url if url else title}")
                continue

            enriched = enrich_item(raw_item)
            if not should_keep_item(enriched):
                print(f"  Skipping after enrichment, body/title insufficient: {url if url else title}")
                continue

            new_documents.append(enriched)
            seen_urls.add(dedupe_key)
            print(f"  Accepted document: {url}")

            if len(new_documents) + len(existing_urls) >= MIN_FINAL_DOCUMENTS:
                print("  Reached target document volume.")
                return new_documents

        time.sleep(1.0)

    return new_documents


def save_final_dataset(existing: list[dict], additions: list[dict]) -> list[dict]:
    final_items = existing + additions
    EXPANDED_DATA_PATH.parent.mkdir(parents=True, exist_ok=True)
    EXPANDED_DATA_PATH.write_text(json.dumps(final_items, indent=2), encoding="utf-8")
    FINAL_DATA_PATH.write_text(json.dumps(final_items, indent=2), encoding="utf-8")
    print(f"Final enriched dataset written to {FINAL_DATA_PATH}")
    return final_items


def print_metrics(graph, collection, final_items):
    document_count = len(final_items)
    graph_nodes = graph.number_of_nodes()
    graph_edges = graph.number_of_edges()
    embedding_count = collection.count()
    topic_count = sum(1 for _, data in graph.nodes(data=True) if data.get("node_type") == "topic")

    print("\n=== FINAL METRICS ===")
    print(f"document_count: {document_count}")
    print(f"graph_nodes: {graph_nodes}")
    print(f"graph_edges: {graph_edges}")
    print(f"embedding_count: {embedding_count}")
    print(f"topic_count: {topic_count}")


if __name__ == "__main__":
    print("Loading current dataset and preserving it before expansion...")
    current_docs = preserve_current_dataset()
    existing_url_keys = build_preserved_url_index(current_docs)

    print(f"Current dataset count: {len(current_docs)}")
    print(f"Preserved unique URL/title keys: {len(existing_url_keys)}")

    new_docs = collect_new_documents(existing_url_keys)
    print(f"Collected {len(new_docs)} new unique external documents")

    final_items = save_final_dataset(current_docs, new_docs)

    print("\nRebuilding graph from final dataset...")
    graph = build_graph(final_items)

    print("Rebuilding vector index from final dataset...")
    build_vector_index(final_items)

    collection = get_collection()
    print_metrics(graph, collection, final_items)

    if len(final_items) < MIN_FINAL_DOCUMENTS:
        raise SystemExit(
            f"Final dataset contains only {len(final_items)} documents; target is {MIN_FINAL_DOCUMENTS}."
        )
