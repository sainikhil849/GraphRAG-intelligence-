"""Pipeline orchestrator for the Firecrawl-powered GraphRAG stack."""

import argparse
import json
import os
import time

from app.graph.graph_builder import build_graph
from app.ingestion.dynamic_acquisition import acquire_external_content
from app.ingestion.entity_extractor import enrich_item
from app.ingestion.reddit_scraper import scrape_reddit
from app.vector.vector_store import build_vector_index

DATA_PATH = "data/enriched_data.json"


def run_ingestion(mode: str = "reddit", limit_per_sub: int = 50, query: str | None = None):
    acquisition_metrics = {}
    if mode == "reddit":
        print("Step 1: Scraping Reddit...")
        raw_items = scrape_reddit(limit_per_sub=limit_per_sub)
    elif mode == "external":
        if not query:
            raise ValueError("External mode requires a query string. Use --query.")
        print("Step 1: Acquiring external web content via Firecrawl...")
        raw_items, acquisition_metrics = acquire_external_content(query=query, limit=limit_per_sub)
    else:
        raise ValueError(f"Unknown ingestion mode: {mode}")

    print("Step 2: Extracting entities and validating quality...")
    enriched = []
    seen_urls = set()
    seen_hashes = set()
    for idx, item in enumerate(raw_items, start=1):
        enriched_item = enrich_item(item)
        if not enriched_item:
            continue
        url = str(enriched_item.get("canonical_url") or enriched_item.get("url") or "").strip()
        content_hash = enriched_item.get("content_hash")
        if url and url in seen_urls:
            continue
        if content_hash and content_hash in seen_hashes:
            continue
        if not enriched_item.get("title") or not enriched_item.get("preview") or not enriched_item.get("summary"):
            continue
        enriched.append(enriched_item)
        if url:
            seen_urls.add(url)
        if content_hash:
            seen_hashes.add(content_hash)
        if idx % 10 == 0:
            print(f"  Enriched {idx}/{len(raw_items)} items")

    os.makedirs(os.path.dirname(DATA_PATH), exist_ok=True)
    with open(DATA_PATH, "w", encoding="utf-8") as handle:
        json.dump(enriched, handle, indent=2)

    print("Step 3: Building knowledge graph...")
    graph_start = time.perf_counter()
    graph = build_graph(enriched)
    graph_time = time.perf_counter() - graph_start

    print("Step 4: Building vector index...")
    index_start = time.perf_counter()
    build_vector_index(enriched)
    index_time = time.perf_counter() - index_start

    average_document_length = round(
        sum(len((item.get("body") or "").split()) for item in enriched) / len(enriched),
        2,
    ) if enriched else 0

    print("Pipeline complete")
    print(f"total documents: {len(enriched)}")
    print(f"successful crawls: {len(enriched)}")
    print(f"failed crawls: {max(0, len(raw_items) - len(enriched))}")
    print(f"duplicates removed: {max(0, len(raw_items) - len(enriched))}")
    print(f"average document length: {average_document_length}")
    print(f"graph nodes: {graph.number_of_nodes()}")
    print(f"graph edges: {graph.number_of_edges()}")
    print(f"embedding count: {len(enriched)}")
    print("Performance report:")
    print(f"  crawl time: {acquisition_metrics.get('crawl_time_seconds', 0):.2f} sec")
    print(f"  graph build time: {graph_time:.2f} sec")
    print(f"  indexing time: {index_time:.2f} sec")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run the Firecrawl-powered GraphRAG ingestion pipeline.")
    parser.add_argument("--mode", choices=["reddit", "external"], default="reddit", help="Data acquisition mode.")
    parser.add_argument("--limit", type=int, default=25, help="Number of items to acquire per run.")
    parser.add_argument("--query", type=str, default=None, help="Search query for external acquisition mode.")
    args = parser.parse_args()

    run_ingestion(mode=args.mode, limit_per_sub=args.limit, query=args.query)
