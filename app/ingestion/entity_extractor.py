import hashlib
import json
import os
import re
from datetime import datetime, timezone
from urllib.parse import urlparse

import ollama
import requests
from dotenv import load_dotenv

load_dotenv()

OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
OLLAMA_LLM_MODEL = os.getenv("OLLAMA_LLM_MODEL", "llama3:latest")

SYSTEM_PROMPT = """You are an entity and metadata extractor.
Given a Reddit post, comment, web article, or document, extract:
- topics: list of 1-3 main topics (for example ["RAG", "open-source LLMs", "AI safety"])
- sentiment: one of "positive", "negative", "neutral", "mixed"
- key_entities: list of named entities like model names, companies, tools
- summary: a concise 1-sentence summary of the document
- sentiment_confidence: a number from 0.0 to 1.0
- reason: a short explanation for the sentiment label
Respond ONLY with valid JSON, no explanation, no markdown.
{"topics": [...], "sentiment": "...", "key_entities": [...], "summary": "...", "sentiment_confidence": 0.0, "reason": "..."}"""


def _normalize_sentiment(value: str | None) -> str:
    if not value:
        return "neutral"
    normalized = str(value).strip().lower()
    if normalized in {"positive", "negative", "neutral", "mixed"}:
        return normalized
    if normalized.startswith("pos"):
        return "positive"
    if normalized.startswith("neg"):
        return "negative"
    return "neutral"


def _heuristic_sentiment(text: str) -> dict:
    lower = text.lower()
    positive_words = ["benefit", "improve", "better", "promising", "effective", "advance", "growth", "adoption", "success", "excellent", "powerful", "innovative", "leading"]
    negative_words = ["risk", "fail", "concern", "issue", "problem", "limit", "poor", "danger", "degrade", "challenge", "vulnerable", "weakness", "flaw"]
    mixed_words = ["however", "although", "but", "contrast", "tradeoff", "versus"]
    
    pos_count = sum(lower.count(word) for word in positive_words)
    neg_count = sum(lower.count(word) for word in negative_words)
    mixed_count = sum(lower.count(word) for word in mixed_words)
    word_count = len(lower.split())
    
    if word_count < 10:
        return {"sentiment": "neutral", "sentiment_confidence": 0.4, "reason": "Text too short for sentiment analysis"}
    if mixed_count > 0:
        return {"sentiment": "mixed", "sentiment_confidence": 0.7, "reason": "Text discusses multiple perspectives"}
    if neg_count > pos_count * 1.3:
        confidence = min(0.85, 0.55 + (neg_count * 0.08))
        return {"sentiment": "negative", "sentiment_confidence": confidence, "reason": f"Negative language dominates ({neg_count} indicators)"}
    if pos_count > neg_count * 1.3:
        confidence = min(0.85, 0.55 + (pos_count * 0.08))
        return {"sentiment": "positive", "sentiment_confidence": confidence, "reason": f"Positive language dominates ({pos_count} indicators)"}
    return {"sentiment": "neutral", "sentiment_confidence": 0.6, "reason": "Balanced sentiment in text"}


def ensure_model(model_name: str) -> None:
    try:
        response = requests.get(f"{OLLAMA_BASE_URL}/api/tags", timeout=10)
        response.raise_for_status()
        models = response.json().get("models", [])
        available = {model.get("name") for model in models if model.get("name")}
        normalized_names = {model_name, f"{model_name}:latest"}
        if available.intersection(normalized_names):
            return
        print(f"Pulling missing Ollama model: {model_name}")
        pull_response = requests.post(f"{OLLAMA_BASE_URL}/api/pull", json={"name": model_name}, timeout=600)
        pull_response.raise_for_status()
    except Exception as exc:
        raise RuntimeError(f"Unable to verify or pull Ollama model {model_name}: {exc}") from exc


def extract_entities(text: str) -> dict:
    if not text or len(text.strip()) < 20:
        return {"topics": [], "sentiment": "neutral", "key_entities": [], "summary": "", "sentiment_confidence": 0.5, "reason": "Insufficient content"}

    ensure_model(OLLAMA_LLM_MODEL)
    try:
        client = ollama.Client(host=OLLAMA_BASE_URL)
        response = client.chat(
            model=OLLAMA_LLM_MODEL,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": text[:1200]},
            ],
        )
        raw = response["message"]["content"].strip()
        raw = re.sub(r"```json|```", "", raw).strip()
        payload = json.loads(raw)
        return {
            "topics": payload.get("topics") or [],
            "sentiment": _normalize_sentiment(payload.get("sentiment")),
            "key_entities": payload.get("key_entities") or [],
            "summary": payload.get("summary") or "",
            "sentiment_confidence": float(payload.get("sentiment_confidence", 0.5) or 0.5),
            "reason": payload.get("reason") or "",
        }
    except Exception as exc:
        print(f"Entity extraction fallback triggered: {exc}")
        fallback = _heuristic_sentiment(text)
        return {
            "topics": [],
            "sentiment": fallback["sentiment"],
            "key_entities": [],
            "summary": text[:220].strip(),
            "sentiment_confidence": fallback["sentiment_confidence"],
            "reason": fallback["reason"],
        }


def _derive_title(item: dict) -> str:
    candidates = []
    if isinstance(item.get("metadata"), dict):
        meta = item["metadata"]
        for key in ["title", "og_title", "og:title"]:
            if meta.get(key):
                candidates.append(str(meta[key]).strip())
    if item.get("title"):
        candidates.append(str(item["title"]).strip())
    if item.get("headline"):
        candidates.append(str(item["headline"]).strip())
    body = str(item.get("body") or "").strip()
    if body:
        h1 = re.search(r"^#+\s+(.+?)$", body, re.MULTILINE)
        if h1:
            candidates.append(h1.group(1).strip())
        sentences = re.split(r"[.!?]+", body)
        for s in sentences:
            s = s.strip()
            if 15 < len(s) < 200:
                candidates.append(s)
                break
    if item.get("url"):
        parsed = urlparse(str(item["url"]))
        if parsed.path and parsed.path != "/":
            slug = parsed.path.rstrip("/").split("/")[-1].replace("-", " ").replace("_", " ").strip()
            if 3 < len(slug) < 200:
                candidates.append(slug.title())
    for candidate in candidates:
        if not candidate:
            continue
        cleaned = str(candidate).strip()
        if any(x in cleaned.lower() for x in ["http", "www.", "cookie", "privacy", "login", "untitled"]):
            continue
        cleaned = re.sub(r"^[#\-*~`]+\s*", "", cleaned)
        cleaned = re.sub(r"\s+", " ", cleaned)
        if 3 < len(cleaned) < 200:
            return cleaned[:150].strip()
    return "Untitled Document"


def _derive_body(item: dict) -> str:
    for field in ["body", "content", "markdown", "text", "article_body", "clean_text"]:
        value = item.get(field)
        if value:
            text = str(value).strip()
            if len(text) > 30:
                return text
    return ""


def _derive_preview(item: dict, body: str, title: str) -> str:
    """Generate 250-500 character meaningful preview from content."""
    candidates = []
    if item.get("summary"):
        s = str(item["summary"]).strip()
        if 40 < len(s) < 500:
            candidates.append(s)
    if isinstance(item.get("metadata"), dict):
        desc = item["metadata"].get("description") or item["metadata"].get("og_description")
        if desc:
            desc = str(desc).strip()
            if 40 < len(desc) < 500:
                candidates.append(desc)
    if body:
        cleaned = re.sub(r"(home|menu|subscribe|contact|search|sign in|privacy|cookie|terms)", "", body, flags=re.IGNORECASE)
        cleaned = re.sub(r"\s+", " ", cleaned).strip()
        if len(cleaned) > 40:
            candidates.append(cleaned)
    for candidate in candidates:
        if not candidate:
            continue
        if title and candidate.lower().startswith(title.lower()[:20]):
            candidate = candidate[len(title):].strip()
        if 40 <= len(candidate) <= 600:
            if len(candidate) > 500:
                candidate = candidate[:500].rsplit(" ", 1)[0].rstrip(".,;:!?")
            return candidate + ("..." if len(body) > len(candidate) else "")
    if body:
        fallback = body[:280].rstrip(".,;:!?")
        return fallback + "..."
    return "No preview available."


def enrich_item(item: dict) -> dict | None:
    title = _derive_title(item) or str(item.get("title") or "").strip()
    body = _derive_body(item)
    text = f"{title} {body}".strip()
    if not title and not body:
        return None
    if len(text) < 30:
        return None

    extracted = extract_entities(text)
    source = item.get("source") or ("external" if item.get("type") == "article" else "reddit")
    source_type = item.get("source_type") or ("external" if str(source).lower() in {"external", "web", "brave_search", "browser_search", "duckduckgo", "duckduckgo_proxy"} else "reddit")
    url = item.get("url") or item.get("canonical_url") or ""
    canonical_url = item.get("canonical_url") or url or ""
    author = item.get("author") or item.get("metadata", {}).get("author") if isinstance(item.get("metadata"), dict) else item.get("author") or "unknown"
    author = str(author or "unknown")

    publication_date = item.get("publication_date") or item.get("published_at") or item.get("date") or item.get("created_at") or item.get("published_time")
    dt = None
    parsed_date_str = ""
    
    if isinstance(publication_date, str) and publication_date:
        try:
            dt = datetime.fromisoformat(publication_date.replace("Z", "+00:00"))
            parsed_date_str = dt.strftime("%Y-%m-%d")
        except Exception:
            dt = None
    
    if dt is None and item.get("timestamp"):
        try:
            ts = float(item["timestamp"]) if isinstance(item["timestamp"], (int, float, str)) else 0
            if ts > 0:
                dt = datetime.fromtimestamp(ts, tz=timezone.utc)
                parsed_date_str = dt.strftime("%Y-%m-%d")
        except Exception:
            dt = None
    
    if not parsed_date_str:
        parsed_date_str = "Unknown"
    
    if dt is None:
        year = item.get("year") or datetime.now(timezone.utc).year
        quarter = item.get("quarter") or f"Q{((datetime.now(timezone.utc).month - 1) // 3) + 1} {datetime.now(timezone.utc).year}"
    else:
        year = dt.year
        quarter = f"Q{((dt.month - 1) // 3) + 1} {dt.year}"

    preview_text = _derive_preview(item, body, title)
    if not preview_text or preview_text == "No preview available.":
        preview_text = (body[:280] if body else text[:280]).strip()
        if preview_text:
            preview_text = preview_text.rstrip(" .,;:/") + ("..." if len(body) > 280 else "")

    summary = str(extracted.get("summary") or item.get("summary") or "").strip()
    if not summary or len(summary) < 20:
        summary = preview_text[:300].rstrip(" .,;:/")

    content_hash = hashlib.sha256(text.encode("utf-8")).hexdigest()
    word_count = len(re.findall(r"\w+", body or text))
    reading_time = max(1, round(word_count / 200))
    sentiment_confidence = float(extracted.get("sentiment_confidence", 0.5) or 0.5)
    retrieval_confidence = "high" if sentiment_confidence >= 0.7 else "medium"

    item.update(
        {
            "title": title or "Untitled Document",
            "body": body,
            "summary": summary,
            "preview": preview_text,
            "url": url,
            "canonical_url": canonical_url,
            "source": str(source).strip() or "external",
            "source_type": str(source_type).strip() or "external",
            "author": author if author != "unknown" else "Unknown",
            "publication_date": parsed_date_str,
            "quarter": str(item.get("quarter") or quarter),
            "year": int(item.get("year") or year),
            "topics": extracted.get("topics") or item.get("topics") or [],
            "entities": extracted.get("key_entities") or item.get("key_entities") or [],
            "key_entities": extracted.get("key_entities") or item.get("key_entities") or [],
            "sentiment": extracted.get("sentiment") or item.get("sentiment") or "neutral",
            "sentiment_confidence": sentiment_confidence,
            "reason": extracted.get("reason") or "",
            "word_count": word_count,
            "reading_time": reading_time,
            "language": item.get("language") or "en",
            "document_id": item.get("document_id") or f"doc_{content_hash[:12]}",
            "content_hash": content_hash,
            "retrieval_confidence": retrieval_confidence,
            "confidence": sentiment_confidence,
        }
    )
    return item
