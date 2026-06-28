import re
import time
from urllib.parse import urlparse

from app.vector.vector_store import get_collection


EXTERNAL_SOURCE_ALIASES = {"external", "brave_search", "browser_search", "duckduckgo", "duckduckgo_proxy", "web"}
_vector_search_cache: dict[tuple[str, str, str, int, int], tuple[list[dict], float]] = {}
_last_vector_latency: float = 0.0


def get_last_vector_latency() -> float:
    return _last_vector_latency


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
        normalized = value.strip().lower()
        if normalized in {"high", "medium", "low"}:
            return normalized.capitalize()
        return value.strip()
    return "Medium"


def _strip_markdown(text: object) -> str:
    value = str(text or "")
    value = re.sub(r"!\[([^\]]*)\]\([^)]+\)", r"\1", value)
    value = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", value)
    value = re.sub(r"`([^`]*)`", r"\1", value)
    value = re.sub(r"^#{1,6}\s*", "", value, flags=re.MULTILINE)
    value = re.sub(r"[*_~]+", "", value)
    value = re.sub(r"\\([nrt])", " ", value)
    value = re.sub(r"<[^>]+>", " ", value)
    value = re.sub(r"\s+", " ", value)
    return value.strip()


def _normalize_title_value(title: object, url: object, text: object, fallback: object = None) -> str:
    for candidate in [title, url, text, fallback]:
        cleaned = _strip_markdown(candidate)
        if not cleaned:
            continue
        if _looks_like_url(cleaned):
            continue
        cleaned = re.sub(r"^(?:https?://)?(?:www\.)?[^/]+", "", cleaned, flags=re.IGNORECASE)
        cleaned = cleaned.replace("_", " ").replace("-", " ").replace("|", " ").replace("•", " ")
        cleaned = re.sub(r"\s+", " ", cleaned).strip(" .,-:/")
        if not cleaned:
            continue
        lowered = cleaned.lower()
        if lowered in {"untitled document", "untitled", "document", "home", "menu", "pricing", "sign in", "subscribe", "contact", "sitemap", "search", "login", "privacy policy", "terms of use"}:
            continue
        return cleaned
    return "Document"


def _derive_publication_date(metadata: dict) -> str:
    for field in ["publication_date", "published_at", "date", "published"]:
        value = metadata.get(field)
        if value:
            return str(value).strip()
    return "Unknown"


def _derive_quarter(publication_date: str, fallback: str | None = None) -> str:
    value = str(publication_date or "").strip()
    if not value:
        value = str(fallback or "").strip()
    if not value:
        return "Unknown"
    if value.isdigit():
        return "Unknown"
    match = re.search(r"(\d{4})[-/\.](\d{1,2})[-/\.](\d{1,2})", value)
    if match:
        year = int(match.group(1))
        month = int(match.group(2))
        quarter = ((month - 1) // 3) + 1
        return f"Q{quarter} {year}"
    return value


def _normalize_sentiment(value: object) -> str:
    if isinstance(value, str):
        normalized = value.strip().lower()
        if normalized in {"positive", "pos"}:
            return "Positive"
        if normalized in {"negative", "neg"}:
            return "Negative"
        if normalized in {"mixed", "mix"}:
            return "Mixed"
        if normalized in {"neutral", "neut", "unknown", "none", "n/a"}:
            return "Neutral"
    return "Neutral"


def _normalize_metadata(metadata: object) -> dict:
    if isinstance(metadata, dict):
        return metadata
    if metadata is None:
        print("Vector retrieval received metadata=None; using empty defaults.")
        return {}
    if hasattr(metadata, "to_dict") and callable(metadata.to_dict):
        try:
            normalized = metadata.to_dict()
            if isinstance(normalized, dict):
                return normalized
        except Exception:
            pass
    if hasattr(metadata, "__dict__"):
        normalized = getattr(metadata, "__dict__", {})
        if isinstance(normalized, dict):
            return normalized
    print(f"Vector retrieval received non-dict metadata={type(metadata).__name__}: {metadata!r}")
    return {}


def _build_source_filter(source_filter: str | None) -> dict | None:
    if not source_filter:
        return None

    normalized = source_filter.strip().lower()
    if normalized == "all":
        return None
    if normalized == "external":
        return {"$in": list(EXTERNAL_SOURCE_ALIASES)}
    if normalized == "reddit":
        return {"$eq": "reddit"}
    if normalized in EXTERNAL_SOURCE_ALIASES:
        return {"$in": list(EXTERNAL_SOURCE_ALIASES)}
    return {"$eq": source_filter}


def vector_search(query: str, quarter_filter: str = None, source_filter: str | None = None, top_k: int = 10) -> list[dict]:
    global _last_vector_latency
    start_time = time.perf_counter()
    try:
        collection = get_collection()
    except Exception as exc:
        print(f"Vector retrieval fallback triggered: {exc}")
        return []

    collection_state = collection.count() if hasattr(collection, "count") else 0
    cache_key = (query, quarter_filter or "", source_filter or "", top_k, collection_state)
    cached = _vector_search_cache.get(cache_key)
    if cached is not None:
        _last_vector_latency = cached[1]
        return cached[0]

    where = {}
    if quarter_filter:
        where["quarter"] = {"$eq": quarter_filter}
    if source_filter:
        source_clause = _build_source_filter(source_filter)
        if source_clause:
            where["source"] = source_clause
    if not where:
        where = None

    try:
        results = collection.query(
            query_texts=[query],
            n_results=top_k,
            where=where,
            include=["documents", "metadatas", "distances"],
        )
    except Exception as exc:
        print(f"Vector retrieval fallback triggered: {exc}")
        return []

    output = []
    documents = results.get("documents", [[]])[0]
    metadatas = results.get("metadatas", [[]])[0]
    distances = results.get("distances", [[]])[0]

    for doc, metadata, dist in zip(documents, metadatas, distances):
        metadata = _normalize_metadata(metadata)

        source_value = metadata.get("source", "vector")
        source_normalized = str(source_value).strip().lower()
        if source_normalized in {"brave_search", "browser_search", "duckduckgo", "duckduckgo_proxy", "web"}:
            source_normalized = "external"

        publication_date = _derive_publication_date(metadata)
        quarter = _derive_quarter(publication_date, metadata.get("quarter"))
        sentiment = _normalize_sentiment(metadata.get("sentiment", "neutral"))
        confidence = _derive_confidence(metadata.get("retrieval_confidence") or metadata.get("confidence"))
        title = _derive_title(metadata.get("title", ""), metadata.get("url", ""), doc, metadata.get("summary", ""))
        preview = _derive_preview(title, metadata.get("url", ""), doc, metadata.get("summary", ""), metadata.get("preview", ""))
        topic_value = metadata.get("topic", "") or metadata.get("topics", "") or ""
        topics = [item.strip() for item in str(topic_value).split(",") if item.strip()]
        metadata_payload = {
            "title": title,
            "url": metadata.get("url", "") or metadata.get("canonical_url", ""),
            "canonical_url": metadata.get("canonical_url", ""),
            "publication_date": publication_date,
            "source": source_normalized,
            "sentiment": sentiment,
            "confidence": confidence,
            "quarter": quarter,
            "topic": metadata.get("topic", "Unknown") or "Unknown",
            "author": metadata.get("author", "") or "Unknown",
            "subreddit": metadata.get("subreddit", "") or "Unknown",
            "topics": topics,
            "summary": metadata.get("summary", "") or "",
            "preview": preview,
        }
        output.append(
            {
                "id": f"vector_{hash(doc)}",
                "text": doc,
                "title": title,
                "preview": preview,
                "url": metadata.get("url", "") or metadata.get("canonical_url", ""),
                "publication_date": publication_date,
                "author": metadata.get("author", "") or "Unknown",
                "subreddit": metadata.get("subreddit", "") or "Unknown",
                "sentiment": sentiment,
                "quarter": quarter,
                "topic": metadata.get("topic", "Unknown") or "Unknown",
                "topics": topics,
                "score": float(1 - dist) if dist is not None else 0.0,
                "source": source_normalized,
                "confidence": confidence,
                "metadata": metadata_payload,
            }
        )

    elapsed = time.perf_counter() - start_time
    _vector_search_cache[cache_key] = (output, elapsed)
    _last_vector_latency = elapsed
    return output
