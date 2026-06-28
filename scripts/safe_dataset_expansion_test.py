import json
import time
from pathlib import Path
from urllib.parse import ParseResult, urlparse, urlunparse

from app.ingestion.dynamic_acquisition import acquire_external_content
from app.ingestion.entity_extractor import enrich_item
from app.vector.vector_store import build_vector_index, get_collection
from app.graph.graph_builder import build_graph

CURRENT_DATA_PATH = Path("data/enriched_data.json")
BACKUP_DATA_PATH = Path("data/enriched_data.backup-preserved-53.json")
EXPANDED_DATA_PATH = Path("data/enriched_data.expanded.test.json")
FINAL_DATA_PATH = Path("data/enriched_data.test.json")

QUERIES = [
    "GraphRAG architecture and hybrid retrieval",
    "knowledge graph augmented retrieval systems",
]
BATCH_LIMIT = 5
TARGET_NEW_DOCS = 5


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

    current_data = json.loads(CURRENT_DATA_PATH.read_text(encoding="utf-8"))
    if not BACKUP_DATA_PATH.exists():
        BACKUP_DATA_PATH.parent.mkdir(parents=True, exist_ok=True)
        BACKUP_DATA_PATH.write_text(json.dumps(current_data, indent=2), encoding="utf-8")
        print(f"Created backup of existing dataset at {BACKUP_DATA_PATH}")
    else:
        print(f"Backup already exists at {BACKUP_DATA_PATH}")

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
    start_time = time.time()

    for idx, query in enumerate(QUERIES, start=1):
        print(f"\n=== QUERY {idx}/{len(QUERIES)}: {query!r} ===")
        raw_articles, _ = acquire_external_content(query=query, limit=BATCH_LIMIT)
        print(f"  Retrieved {len(raw_articles)} candidate external articles")

        for raw_item in raw_articles:
            url = normalize_url(raw_item.get("url", ""))
            title = (raw_item.get("title", "") or "").strip()
            candidate_key = url if url else f"title:{title.lower()}"

            print(f"  Candidate: {candidate_key}")
            if not should_keep_item(raw_item):
                print("    Skipping: missing title/body or too short")
                continue

            if not candidate_key or candidate_key in seen_urls:
                print("    Skipping: duplicate key")
                continue

            enriched = enrich_item(raw_item)
            if not should_keep_item(enriched):
                print("    Skipping after enrichment: insufficient body/title")
                continue

            new_documents.append(enriched)
            seen_urls.add(candidate_key)
            print(f"    Accepted document: {candidate_key}")
            print(f"    Total new docs so far: {len(new_documents)}")

            if len(new_documents) >= TARGET_NEW_DOCS:
                print("    Reached target new document count.")
                print(f"    Elapsed: {time.time() - start_time:.1f}s")
                return new_documents

        time.sleep(1.0)

    print(f"Completed queries with {len(new_documents)} new docs")
    print(f"Elapsed: {time.time() - start_time:.1f}s")
    return new_documents


def save_final_dataset(existing: list[dict], additions: list[dict]) -> list[dict]:
    final_items = existing + additions
    EXPANDED_DATA_PATH.parent.mkdir(parents=True, exist_ok=True)
    EXPANDED_DATA_PATH.write_text(json.dumps(final_items, indent=2), encoding="utf-8")
    FINAL_DATA_PATH.write_text(json.dumps(final_items, indent=2), encoding="utf-8")
    print(f"Saved test dataset copy to {FINAL_DATA_PATH}")
    return final_items


if __name__ == "__main__":
    print("Starting safe_dataset_expansion_test.py")
    current_docs = preserve_current_dataset()
    existing_url_keys = build_preserved_url_index(current_docs)

    print(f"Current dataset count: {len(current_docs)}")
    print(f"Preserved unique URL/title keys: {len(existing_url_keys)}")

    new_docs = collect_new_documents(existing_url_keys)
    print(f"Collected {len(new_docs)} new unique external documents")

    final_items = save_final_dataset(current_docs, new_docs)
    print("Test mode complete. No graph or embedding rebuild performed.")
