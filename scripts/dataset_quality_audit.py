import json
import re
from pathlib import Path
from collections import Counter

DATA_PATH = Path("data/enriched_data.json")
assert DATA_PATH.exists(), "data/enriched_data.json not found"

data = json.loads(DATA_PATH.read_text(encoding="utf-8"))
report = []

for item in data:
    url = item.get("url", "").strip()
    title = item.get("title", "").strip()
    body = item.get("body", "").strip()
    text_len = len(body)
    has_nav = bool(re.search(r"\b(home|about|contact|privacy|cookie|terms|sign in|log in|register|subscribe|menu|search)\b", body, re.I))
    has_welcome = bool(re.search(r"\b(welcome|get started|welcome to|thank you for visiting|starting with)\b", body, re.I))
    is_github_home = "github.com" in url.lower() or "github pages" in title.lower()
    is_generic = False
    if text_len < 600 and any(kw in title.lower() for kw in ["welcome", "home", "getting started", "index", "docs", "article", "tutorial"]):
        is_generic = True
    if text_len < 300:
        is_generic = True
    if len(title) < 10 and text_len < 400:
        is_generic = True

    report.append(
        {
            "url": url,
            "title": title,
            "type": item.get("type", "unknown"),
            "source": item.get("source", "unknown"),
            "quarter": item.get("quarter", "unknown"),
            "score": item.get("score", 0),
            "text_len": text_len,
            "blank_title": not bool(title),
            "missing_url": not bool(url),
            "duplicate_url": False,
            "has_nav": has_nav,
            "has_welcome": has_welcome,
            "is_github_home": is_github_home,
            "is_generic": is_generic,
        }
    )

# mark duplicates and URL duplicates
seen = {}
for item in report:
    key = (item["url"], item["title"])
    if key in seen:
        item["duplicate_title_url"] = True
        seen[key]["duplicate_title_url"] = True
    else:
        item["duplicate_title_url"] = False
        seen[key] = item

url_counts = Counter(item["url"] for item in report if item["url"])
for item in report:
    item["duplicate_url"] = url_counts[item["url"]] > 1 if item["url"] else False

quality_report = {
    "summary": {
        "original_count": len(data),
        "blank_titles": sum(1 for item in report if item["blank_title"]),
        "missing_urls": sum(1 for item in report if item["missing_url"]),
        "duplicate_urls": sum(1 for item in report if item["duplicate_url"]),
        "duplicate_title_url": sum(1 for item in report if item["duplicate_title_url"]),
        "generic_pages": sum(1 for item in report if item["is_generic"]),
        "github_pages": sum(1 for item in report if item["is_github_home"]),
        "navigation_pages": sum(1 for item in report if item["has_nav"]),
        "welcome_pages": sum(1 for item in report if item["has_welcome"]),
    },
    "items": report,
}

Path("quality_report.json").write_text(json.dumps(quality_report, indent=2), encoding="utf-8")
print("quality_report.json created")
print(json.dumps(quality_report["summary"], indent=2))
