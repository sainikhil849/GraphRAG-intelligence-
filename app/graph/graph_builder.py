import os
import pickle
from typing import List

import networkx as nx

GRAPH_PATH = "data/knowledge_graph.pkl"


def build_graph(enriched_data: List[dict]) -> nx.DiGraph:
    G = nx.DiGraph()

    def normalize_source(source: str | None, default: str = "reddit") -> str:
        if not source:
            return default
        normalized = str(source).strip().lower()
        if normalized in {"brave_search", "browser_search", "duckduckgo", "duckduckgo_proxy", "web"}:
            return "external"
        return normalized

    for item in enriched_data:
        if item["type"] == "post":
            G.add_node(
                item["id"],
                node_type="post",
                title=item.get("title", ""),
                body=item.get("body", ""),
                subreddit=item.get("subreddit", ""),
                source=normalize_source(item.get("source"), default="reddit"),
                score=item.get("score", 0),
                sentiment=item.get("sentiment", "neutral"),
                topics=item.get("topics", []),
                quarter=item.get("quarter", ""),
                timestamp=item.get("timestamp", 0),
                created_at=item.get("created_at", ""),
                canonical_url=item.get("canonical_url", ""),
                publication_date=item.get("publication_date", ""),
                summary=item.get("summary", ""),
                preview=item.get("preview", ""),
                language=item.get("language", "en"),
                word_count=item.get("word_count", 0),
                reading_time=item.get("reading_time", 0),
            )

            author = item.get("author", "[deleted]")
            if not G.has_node(author):
                G.add_node(author, node_type="author")
            G.add_edge(author, item["id"], rel="POSTED", timestamp=item["timestamp"], quarter=item["quarter"])

            subreddit = item.get("subreddit", "")
            if subreddit and not G.has_node(subreddit):
                G.add_node(subreddit, node_type="subreddit")
            if subreddit:
                G.add_edge(item["id"], subreddit, rel="BELONGS_TO_SUBREDDIT")

            for topic in item.get("topics", []):
                if not G.has_node(topic):
                    G.add_node(topic, node_type="topic")
                G.add_edge(item["id"], topic, rel="MENTIONS_TOPIC", quarter=item["quarter"], sentiment=item["sentiment"])

        elif item["type"] == "comment":
            G.add_node(
                item["id"],
                node_type="comment",
                body=item.get("body", ""),
                subreddit=item.get("subreddit", ""),
                source=normalize_source(item.get("source"), default="reddit"),
                sentiment=item.get("sentiment", "neutral"),
                topics=item.get("topics", []),
                quarter=item.get("quarter", ""),
                timestamp=item.get("timestamp", 0),
                created_at=item.get("created_at", ""),
                canonical_url=item.get("canonical_url", ""),
                publication_date=item.get("publication_date", ""),
                summary=item.get("summary", ""),
                preview=item.get("preview", ""),
                language=item.get("language", "en"),
                word_count=item.get("word_count", 0),
                reading_time=item.get("reading_time", 0),
            )

            author = item.get("author", "[deleted]")
            if not G.has_node(author):
                G.add_node(author, node_type="author")
            G.add_edge(author, item["id"], rel="COMMENTED", timestamp=item["timestamp"], quarter=item["quarter"])

            parent = item.get("parent_id")
            if parent and G.has_node(parent):
                G.add_edge(item["id"], parent, rel="REPLIES_TO")

        elif item["type"] == "article":
            source = item.get("source")
            if not source:
                source = "external"
            normalized_source = str(source).strip().lower()
            if normalized_source in {"brave_search", "browser_search", "duckduckgo", "duckduckgo_proxy", "web"}:
                normalized_source = "external"

            G.add_node(
                item["id"],
                node_type="article",
                title=item.get("title", ""),
                body=item.get("body", ""),
                source=normalized_source,
                url=item.get("url", ""),
                score=item.get("score", 0),
                sentiment=item.get("sentiment", "neutral"),
                topics=item.get("topics", []),
                quarter=item.get("quarter", ""),
                timestamp=item.get("timestamp", 0),
                created_at=item.get("created_at", ""),
                canonical_url=item.get("canonical_url", ""),
                publication_date=item.get("publication_date", ""),
                summary=item.get("summary", ""),
                preview=item.get("preview", ""),
                language=item.get("language", "en"),
                word_count=item.get("word_count", 0),
                reading_time=item.get("reading_time", 0),
            )

            author = item.get("author", "web")
            if not G.has_node(author):
                G.add_node(author, node_type="author")
            G.add_edge(author, item["id"], rel="POSTED", timestamp=item["timestamp"], quarter=item["quarter"])

            source_node = normalized_source
            if source_node and not G.has_node(source_node):
                G.add_node(source_node, node_type="source")
            if source_node:
                G.add_edge(item["id"], source_node, rel="SOURCE")

            url = item.get("url", "")
            if url and not G.has_node(url):
                G.add_node(url, node_type="url")
            if url:
                G.add_edge(item["id"], url, rel="LOCATED_AT")

            for topic in item.get("topics", []):
                if not G.has_node(topic):
                    G.add_node(topic, node_type="topic")
                G.add_edge(item["id"], topic, rel="MENTIONS_TOPIC", quarter=item["quarter"], sentiment=item["sentiment"])

    os.makedirs(os.path.dirname(GRAPH_PATH), exist_ok=True)
    with open(GRAPH_PATH, "wb") as handle:
        pickle.dump(G, handle)

    print(f"Graph built: {G.number_of_nodes()} nodes, {G.number_of_edges()} edges")
    return G


def load_graph() -> nx.DiGraph:
    if not os.path.exists(GRAPH_PATH):
        raise FileNotFoundError(f"Graph file not found: {GRAPH_PATH}")
    with open(GRAPH_PATH, "rb") as handle:
        return pickle.load(handle)
