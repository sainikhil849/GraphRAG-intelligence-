import os
import re
import time
from urllib.parse import urlparse

from app.graph.graph_builder import load_graph


EXTERNAL_SOURCE_ALIASES = {"external", "brave_search", "browser_search", "duckduckgo", "duckduckgo_proxy", "web"}
GRAPH_FILE = "data/knowledge_graph.pkl"
_graph_search_cache: dict[tuple[str, str, str, int, float], tuple[list[dict], float]] = {}
_last_graph_latency: float = 0.0


def _get_graph_mtime() -> float:
    try:
        return os.path.getmtime(GRAPH_FILE)
    except OSError:
        return 0.0


def get_last_graph_latency() -> float:
    return _last_graph_latency


def _extract_heading(text: str) -> str | None:
    for line in str(text).splitlines():
        line = line.strip()
        if line.startswith("#"):
            return line.lstrip("# ").strip()
    return None


def _extract_first_sentence(text: str) -> str | None:
    text = " ".join(str(text).split())
    if not text:
        return None
    sentences = re.split(r'(?<=[.!?])\s+', text)
    for sentence in sentences:
        cleaned = sentence.strip()
        if len(cleaned) >= 20:
            return cleaned
    return text[:70].strip() if text else None


def _looks_like_url(value: str | None) -> bool:
    if not value:
        return False
    parsed = urlparse(str(value).strip())
    return bool(parsed.scheme and parsed.netloc)


def _clean_preview(text: str | None) -> str:
    text = " ".join(str(text or "").split())
    if not text:
        return ""
    noise_tokens = [
        "home", "menu", "pricing", "sign in", "subscribe", "contact", "sitemap",
        "open menu", "skip to content", "cookie policy", "privacy policy", "terms of use",
    ]
    lines = []
    for line in re.split(r"[\r\n]+", text):
        candidate = line.strip()
        if not candidate:
            continue
        lower = candidate.lower()
        if any(token in lower for token in noise_tokens):
            continue
        if len(lower) < 15 and any(token in lower for token in ["home", "menu", "contact", "subscribe"]):
            continue
        if lower.startswith(("search", "sign in", "log in", "skip to content")):
            continue
        lines.append(candidate)
    cleaned = " ".join(lines)
    return cleaned[:300].rstrip(".,;:/") + "..." if len(cleaned) > 300 else cleaned


def _derive_title(title: str | None, url: str | None, text: str | None, fallback: str | None = None) -> str:
    title = str(title or "").strip()
    if title and not _looks_like_url(title) and title.lower() not in {"untitled document", "untitled"}:
        return title
    if url and not _looks_like_url(title):
        parsed = urlparse(url)
        if parsed.path and parsed.path != "/":
            candidate = parsed.path.rstrip("/").split("/")[-1].replace("-", " ").replace("_", " ").strip()
            if candidate:
                return candidate.title()
    heading = _extract_heading(text or "")
    if heading:
        return heading
    sentence = _extract_first_sentence(text or "")
    if sentence:
        return sentence
    if fallback:
        return fallback
    return "Document"


def _derive_preview(title: str | None, url: str | None, text: str | None, summary: str | None = None, preview: str | None = None) -> str:
    candidates = [preview, summary, text]
    title_value = str(title or "").strip()
    for candidate in candidates:
        cleaned = _clean_preview(candidate)
        if cleaned and cleaned.lower() != title_value.lower():
            return cleaned
    if url and not _looks_like_url(title_value):
        return f"Source link: {url}"
    return "Retrieved evidence from the indexed document."


def _derive_confidence(value: object) -> str:
    if isinstance(value, (int, float)):
        if value >= 0.75:
            return "High"
        if value >= 0.4:
            return "Medium"
        return "Low"
    if isinstance(value, str) and value.strip():
        return value.strip()
    return "Medium"


def _derive_metadata(data: dict) -> dict:
    metadata = {
        "title": _derive_title(data.get("title"), data.get("url"), data.get("body"), data.get("summary")),
        "url": data.get("url") or data.get("canonical_url") or "",
        "source": _normalize_source(data.get("source", "graph")),
        "sentiment": data.get("sentiment") or "neutral",
        "confidence": _derive_confidence(data.get("confidence") or data.get("sentiment_confidence") or data.get("retrieval_confidence")),
        "quarter": data.get("quarter", ""),
        "author": data.get("author", ""),
        "subreddit": data.get("subreddit", ""),
        "topics": data.get("topics", []),
    }
    if isinstance(data.get("metadata"), dict):
        metadata.update(data.get("metadata"))
    return metadata


def _normalize_source(source: str | None) -> str:
    if not source:
        return "unknown"
    normalized = str(source).strip().lower()
    if normalized in EXTERNAL_SOURCE_ALIASES:
        return "external"
    return normalized


def _source_filter_matches(source_filter: str | None, node_source: str | None) -> bool:
    if not source_filter:
        return True
    if node_source is None:
        return False
    normalized = source_filter.strip().lower()
    if normalized == "all":
        return True
    if normalized == "external":
        return _normalize_source(node_source) == "external"
    if normalized == "reddit":
        return _normalize_source(node_source) == "reddit"
    return _normalize_source(node_source) == normalized


def graph_search(query: str, quarter_filter: str = None, source_filter: str | None = None, top_k: int = 10) -> list[dict]:
    global _last_graph_latency
    start_time = time.perf_counter()
    graph_mtime = _get_graph_mtime()
    cache_key = (query, quarter_filter or "", source_filter or "", top_k, graph_mtime)
    cached = _graph_search_cache.get(cache_key)
    if cached is not None:
        _last_graph_latency = cached[1]
        return cached[0]

    G = load_graph()
    query_lower = query.lower()
    results = []

    for node_id, data in G.nodes(data=True):
        text = " ".join(
            [
                str(data.get("title", "")),
                str(data.get("body", "")),
                " ".join(data.get("topics", [])),
            ]
        ).lower()
        score = 0

        for word in query_lower.split():
            if word in text:
                score += 1

        for topic in data.get("topics", []):
            if any(word in topic.lower() for word in query_lower.split()):
                score += 3

        if score == 0:
            continue

        if quarter_filter and data.get("quarter") != quarter_filter:
            continue
        if not _source_filter_matches(source_filter, data.get("source")):
            continue

        display_title = _derive_title(data.get("title", ""), data.get("url", ""), data.get("body", ""), data.get("summary"))
        preview = _derive_preview(display_title, data.get("url", ""), data.get("body", ""), data.get("summary"), data.get("preview"))
        text_value = data.get("body") or data.get("summary") or data.get("title") or ""
        metadata = _derive_metadata(data)
        metadata["title"] = display_title
        results.append(
            {
                "id": f"graph_{node_id}",
                "node_id": node_id,
                "title": display_title,
                "url": data.get("url") or data.get("canonical_url") or "",
                "text": text_value,
                "preview": preview,
                "author": None,
                "subreddit": data.get("subreddit", ""),
                "sentiment": data.get("sentiment") or "neutral",
                "quarter": data.get("quarter", ""),
                "topics": data.get("topics", []),
                "score": float(score),
                "source": _normalize_source(data.get("source", "graph")),
                "confidence": _derive_confidence(data.get("confidence") or data.get("sentiment_confidence") or data.get("retrieval_confidence")),
                "metadata": metadata,
            }
        )

    for result in results:
        node_id = result["node_id"]
        for predecessor in G.predecessors(node_id):
            if G.nodes[predecessor].get("node_type") == "author":
                result["author"] = predecessor
                break

    results.sort(key=lambda item: item["score"], reverse=True)
    final_results = results[:top_k]
    elapsed = time.perf_counter() - start_time
    _graph_search_cache[cache_key] = (final_results, elapsed)
    _last_graph_latency = elapsed
    return final_results


def get_author_topics(author: str) -> dict:
    G = load_graph()
    topic_counts = {}
    if not G.has_node(author):
        return topic_counts

    for _, post_id, edge_data in G.out_edges(author, data=True):
        if edge_data.get("rel") in ("POSTED", "COMMENTED"):
            for _, topic, topic_edge in G.out_edges(post_id, data=True):
                if topic_edge.get("rel") == "MENTIONS_TOPIC":
                    topic_counts[topic] = topic_counts.get(topic, 0) + 1

    return topic_counts
