"""Fast enrichment: Add preview, publication_date, and heuristic sentiment to dataset."""

import json
import os
import re
from datetime import datetime, timezone
from urllib.parse import urlparse

# Import just the fast heuristic functions (no Ollama)
import hashlib

def _derive_title(item: dict) -> str:
    """Extract meaningful title from multiple sources."""
    candidates = []
    
    # Check metadata fields
    if isinstance(item.get("metadata"), dict):
        meta = item["metadata"]
        for key in ["title", "og_title", "og:title"]:
            if meta.get(key):
                candidates.append(str(meta[key]).strip())
    
    if item.get("title"):
        candidates.append(str(item["title"]).strip())
    if item.get("headline"):
        candidates.append(str(item["headline"]).strip())
    
    # Extract from body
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
    
    # Extract from URL slug
    if item.get("url"):
        parsed = urlparse(str(item["url"]))
        if parsed.path and parsed.path != "/":
            slug = parsed.path.rstrip("/").split("/")[-1].replace("-", " ").replace("_", " ").strip()
            if 3 < len(slug) < 200:
                candidates.append(slug.title())
    
    # Filter and pick best candidate
    boilerplate = {"http", "www", "cookie", "privacy", "login", "untitled", "page", "document", "article"}
    for candidate in candidates:
        if not candidate:
            continue
        candidate_lower = candidate.lower()
        if any(word in candidate_lower for word in boilerplate):
            continue
        # Remove markdown
        clean = re.sub(r"[`*_\[\](){}]", "", candidate)
        if 3 <= len(clean) <= 200:
            return clean
    
    return "Untitled Document"

def _derive_body(item: dict) -> str:
    """Extract meaningful body content."""
    candidates = [
        item.get("body"),
        item.get("content"),
        item.get("markdown"),
        item.get("text"),
        item.get("article_body"),
        item.get("clean_text"),
    ]
    
    for candidate in candidates:
        if candidate:
            text = str(candidate).strip()
            if len(text) >= 30:
                return text
    
    return ""

def _derive_preview(item: dict, body: str, title: str) -> str:
    """Generate 250-500 character meaningful preview."""
    candidates = []
    
    # Try summary
    if item.get("summary"):
        s = str(item["summary"]).strip()
        if 40 < len(s) < 500:
            candidates.append(s)
    
    # Try description
    if isinstance(item.get("metadata"), dict):
        desc = item["metadata"].get("description") or item["metadata"].get("og_description")
        if desc:
            desc = str(desc).strip()
            if 40 < len(desc) < 500:
                candidates.append(desc)
    
    # Try body
    if body:
        cleaned = re.sub(r"(home|menu|subscribe|contact|search|sign in|privacy|cookie|terms)", "", body, flags=re.IGNORECASE)
        cleaned = re.sub(r"\s+", " ", cleaned).strip()
        if len(cleaned) > 40:
            candidates.append(cleaned)
    
    # Pick best candidate
    for candidate in candidates:
        if not candidate:
            continue
        if title and candidate.lower().startswith(title.lower()[:20]):
            candidate = candidate[len(title):].strip()
        
        if 40 <= len(candidate) <= 600:
            if len(candidate) > 500:
                candidate = candidate[:500].rsplit(" ", 1)[0].rstrip(".,;:!?")
            suffix = "..." if len(body) > len(candidate) else ""
            return candidate + suffix
    
    # Fallback
    if body:
        fallback = body[:280].rstrip(".,;:!?")
        return fallback + "..."
    
    return "No preview available."

def _heuristic_sentiment(text: str) -> dict:
    """Fast sentiment analysis without Ollama."""
    lower = text.lower()
    
    positive_words = ["benefit", "improve", "better", "promising", "effective", "advance", "growth", 
                     "adoption", "success", "excellent", "powerful", "innovative", "leading", "strong",
                     "efficient", "reliable", "robust", "scalable", "superior", "enhanced", "optimized", "remarkable"]
    
    negative_words = ["risk", "fail", "concern", "issue", "problem", "limit", "poor", "danger", "degrade", 
                     "challenge", "vulnerable", "weakness", "flaw", "failure", "deficit", "loss", "bad"]
    
    mixed_words = ["however", "although", "but", "contrast", "tradeoff", "versus", "trade-off"]
    
    pos_count = sum(lower.count(word) for word in positive_words)
    neg_count = sum(lower.count(word) for word in negative_words)
    mixed_count = sum(lower.count(word) for word in mixed_words)
    word_count = len(lower.split())
    
    if word_count < 10:
        return {"sentiment": "neutral", "sentiment_confidence": 0.4, "reason": "Text too short"}
    
    if mixed_count > 0:
        return {"sentiment": "mixed", "sentiment_confidence": 0.7, "reason": "Multiple perspectives"}
    
    if neg_count > pos_count * 1.3:
        confidence = min(0.85, 0.55 + (neg_count * 0.08))
        return {"sentiment": "negative", "sentiment_confidence": confidence, "reason": f"Negative indicators: {neg_count}"}
    
    if pos_count > neg_count * 1.3:
        confidence = min(0.85, 0.55 + (pos_count * 0.08))
        return {"sentiment": "positive", "sentiment_confidence": confidence, "reason": f"Positive indicators: {pos_count}"}
    
    return {"sentiment": "neutral", "sentiment_confidence": 0.6, "reason": "Balanced sentiment"}

def _parse_publication_date(item: dict) -> str:
    """Extract publication date with fallback to 'Unknown'."""
    date_fields = ["publication_date", "published_at", "date", "created_at", "published_time"]
    
    for field in date_fields:
        val = item.get(field)
        if val:
            try:
                date_str = str(val).strip()
                if date_str.lower() in {"none", "null", "unknown", ""}:
                    continue
                
                # Try ISO format
                if "T" in date_str:
                    dt = datetime.fromisoformat(date_str.replace("Z", "+00:00"))
                    return dt.strftime("%Y-%m-%d")
                
                # Try YYYY-MM-DD
                if re.match(r"\d{4}-\d{2}-\d{2}", date_str):
                    return date_str[:10]
                
                # Try MM/DD/YYYY
                if re.match(r"\d{1,2}/\d{1,2}/\d{4}", date_str):
                    return datetime.strptime(date_str, "%m/%d/%Y").strftime("%Y-%m-%d")
                
            except Exception:
                continue
    
    return "Unknown"

# Main processing
input_file = "data/enriched_data.expanded.json"
output_file = "data/enriched_data.expanded.json"

if not os.path.exists(input_file):
    print(f"❌ File not found: {input_file}")
    exit(1)

print(f"Loading {len([1 for _ in open(input_file)])} documents...")
with open(input_file, 'r', encoding='utf-8') as f:
    raw_items = json.load(f)

print(f"Fast enriching {len(raw_items)} documents...")
enriched = []
seen_urls = set()
duplicates = 0

for idx, item in enumerate(raw_items, start=1):
    # Extract fields
    title = _derive_title(item)
    body = _derive_body(item)
    preview = _derive_preview(item, body, title)
    sentiment_data = _heuristic_sentiment(body or "")
    pub_date = _parse_publication_date(item)
    
    # Create enriched item
    enriched_item = dict(item)
    enriched_item["title"] = title
    enriched_item["body"] = body
    enriched_item["preview"] = preview
    enriched_item["sentiment"] = sentiment_data["sentiment"]
    enriched_item["sentiment_confidence"] = sentiment_data["sentiment_confidence"]
    enriched_item["publication_date"] = pub_date
    
    # Deduplication
    url = str(enriched_item.get("url") or "").strip()
    if url and url in seen_urls:
        duplicates += 1
        continue
    if url:
        seen_urls.add(url)
    
    enriched.append(enriched_item)
    
    if idx % 10 == 0:
        print(f"  ✓ {len(enriched)} enriched (dup: {duplicates})")

# Save
os.makedirs(os.path.dirname(output_file), exist_ok=True)
with open(output_file, 'w', encoding='utf-8') as f:
    json.dump(enriched, f, indent=2, ensure_ascii=False)

print(f"\n✅ ENRICHMENT COMPLETE")
print(f"Total documents: {len(enriched)}")
print(f"Duplicates removed: {duplicates}")

# Verify
if enriched:
    doc = enriched[0]
    print(f"\n✓ Sample document verification:")
    print(f"  Title: {doc.get('title', 'MISSING')[:60]}")
    print(f"  Preview len: {len(doc.get('preview', ''))}")
    print(f"  Publication date: {doc.get('publication_date', 'MISSING')}")
    print(f"  Sentiment: {doc.get('sentiment', 'MISSING')}")
    print(f"  Confidence: {doc.get('sentiment_confidence', 'MISSING')}")
