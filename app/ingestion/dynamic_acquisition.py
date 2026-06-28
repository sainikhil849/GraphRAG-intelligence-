import hashlib
import json
import logging
import os
import random
import re
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, quote, unquote, urlparse

import requests
from bs4 import BeautifulSoup
from dotenv import load_dotenv
from firecrawl import FirecrawlApp

load_dotenv()

BRAVE_SEARCH_API_URL = os.getenv("BRAVE_SEARCH_API_URL", "https://api.search.brave.com/res/v1/web/search")
BRAVE_SEARCH_API_KEY = os.getenv("BRAVE_SEARCH_API_KEY")
CRAWL4AI_API_URL = os.getenv("CRAWL4AI_API_URL", "https://crawl4.ai/api/v1/crawl")
CRAWL4AI_API_KEY = os.getenv("CRAWL4AI_API_KEY")
FIRECRAWL_API_BASE_URL = os.getenv("FIRECRAWL_API_BASE_URL") or os.getenv("FIRECRAWL_BASE_URL") or "https://api.firecrawl.dev"
FIRECRAWL_API_URL = os.getenv("FIRECRAWL_API_URL") or f"{FIRECRAWL_API_BASE_URL.rstrip('/')}/v1/scrape"
FIRECRAWL_API_KEY = os.getenv("FIRECRAWL_API_KEY")

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger("firecrawl")

_FC_CLIENT = None


def get_firecrawl_client() -> FirecrawlApp | None:
    global _FC_CLIENT
    if _FC_CLIENT is not None:
        return _FC_CLIENT
    if not _is_valid_firecrawl_key(FIRECRAWL_API_KEY):
        logger.warning("Firecrawl API key is missing or invalid; skipping client initialization")
        return None
    try:
        _FC_CLIENT = FirecrawlApp(api_key=FIRECRAWL_API_KEY, api_url=FIRECRAWL_API_BASE_URL, timeout=60, max_retries=3, backoff_factor=1.0)
        logger.info("Firecrawl client initialized successfully")
        return _FC_CLIENT
    except Exception as exc:
        logger.exception("Firecrawl client initialization failed: %s", exc)
        return None


def get_quarter(dt: datetime) -> str:
    q = (dt.month - 1) // 3 + 1
    return f"Q{q} {dt.year}"


def ts_to_meta(unix_ts: float) -> dict:
    dt = datetime.fromtimestamp(unix_ts, tz=timezone.utc)
    return {
        "timestamp": int(unix_ts),
        "created_at": dt.isoformat(),
        "year": dt.year,
        "month": dt.month,
        "quarter": get_quarter(dt),
    }


def normalize_text(html: str) -> str:
    soup = BeautifulSoup(html, "html.parser")
    for tag in soup(["script", "style", "noscript"]):
        tag.decompose()
    text = soup.get_text(separator=" ", strip=True)
    return re.sub(r"\s+", " ", text)


def extract_html_title(html: str, url: str | None = None) -> str | None:
    if not html:
        return None
    match = re.search(r"<title[^>]*>(.*?)</title>", html, flags=re.IGNORECASE | re.DOTALL)
    if match:
        title = re.sub(r"\s+", " ", match.group(1)).strip()
        if title:
            return title
    if url:
        parsed = urlparse(url)
        if parsed.path and parsed.path.strip("/"):
            return parsed.path.rstrip("/").split("/")[-1].replace("-", " ").replace("_", " ").title()
    return None


BROWSER_SEARCH_URL = os.getenv("BROWSER_SEARCH_URL", "https://search.brave.com/search")
SEARCH_PROXY_URL = os.getenv("SEARCH_PROXY_URL", "https://r.jina.ai/http://")
FIRECRAWL_CACHE_TTL_SECONDS = int(os.getenv("FIRECRAWL_CACHE_TTL_SECONDS", "86400"))
FIRECRAWL_CACHE_WORKERS = int(os.getenv("FIRECRAWL_CACHE_WORKERS", "6"))
CACHE_DIR = Path("data/cache")
SEARCH_CACHE_PATH = CACHE_DIR / "firecrawl_search_cache.json"
SCRAPE_CACHE_PATH = CACHE_DIR / "firecrawl_scrape_cache.json"

SESSION = requests.Session()
SESSION.headers.update(
    {
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0.0.0 Safari/537.36",
        "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,image/avif,image/webp,*/*;q=0.8",
        "Accept-Language": "en-US,en;q=0.9",
    }
)


def build_proxy_target_url(url: str) -> str:
    if url.startswith("http://"):
        target = url[len("http://") :]
    elif url.startswith("https://"):
        target = url[len("https://") :]
    else:
        target = url
    return f"{SEARCH_PROXY_URL}{target}"


def resolve_redirect_url(url: str) -> str:
    parsed = urlparse(url)
    if parsed.netloc.endswith("duckduckgo.com") and parsed.path.startswith("/l/"):
        query = parse_qs(parsed.query).get("uddg")
        if query:
            return unquote(query[0])
    return url


def proxy_fetch(url: str) -> str | None:
    proxy_url = build_proxy_target_url(url)
    headers = {
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0.0.0 Safari/537.36",
        "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,image/avif,image/webp,*/*;q=0.8",
        "Accept-Language": "en-US,en;q=0.9",
        "Referer": "https://duckduckgo.com/",
    }
    try:
        response = requests.get(proxy_url, headers=headers, timeout=20)
        if response.status_code != 200:
            return None
        return response.text
    except Exception:
        return None


def parse_markdown_search_results(markdown_text: str, num_results: int = 10) -> list[dict]:
    results = []
    seen = set()
    for title, url in re.findall(r"\[([^\]]+)\]\((https?://[^)]+)\)", markdown_text):
        if len(results) >= num_results:
            break

        url = resolve_redirect_url(url.strip())
        if not url.startswith("http") or url in seen:
            continue

        title = title.strip() or url
        results.append({"title": title, "url": url, "score": 0.0})
        seen.add(url)

    return results


def duckduckgo_proxy_search(query: str, num_results: int = 10) -> list[dict]:
    proxy_target = build_proxy_target_url(f"https://lite.duckduckgo.com/lite/?q={quote(query)}")
    markdown = proxy_fetch(proxy_target)
    if not markdown:
        return []

    return parse_markdown_search_results(markdown, num_results=num_results)


def brave_search(query: str, num_results: int = 10) -> list[dict]:
    if not BRAVE_SEARCH_API_KEY:
        return browser_search(query, num_results=num_results)

    headers = {"Accept": "application/json", "X-API-Key": BRAVE_SEARCH_API_KEY}
    params = {"q": query, "source": "web", "size": num_results}

    try:
        response = requests.get(BRAVE_SEARCH_API_URL, params=params, headers=headers, timeout=20)
        response.raise_for_status()
        payload = response.json()
        hits = payload.get("data") or payload.get("organic", []) or payload.get("organic_hits", [])

        results = []
        for hit in hits[:num_results]:
            url = hit.get("url") or hit.get("link") or hit.get("uri")
            title = hit.get("title") or hit.get("snippet") or hit.get("description") or query
            score = float(hit.get("score", 0)) if hit.get("score") is not None else 0.0
            if url:
                results.append({"title": title, "url": url, "score": score})

        if results:
            return results
    except Exception:
        pass

    return browser_search(query, num_results=num_results)


def browser_search(query: str, num_results: int = 10) -> list[dict]:
    headers = {
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0.0.0 Safari/537.36",
        "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,image/avif,image/webp,*/*;q=0.8",
        "Accept-Language": "en-US,en;q=0.9",
        "Referer": "https://search.brave.com/",
    }
    params = {"q": query}

    try:
        with requests.Session() as session:
            session.headers.update(headers)
            response = session.get(BROWSER_SEARCH_URL, params=params, timeout=20)

        if response.status_code == 429:
            return duckduckgo_proxy_search(query, num_results=num_results)
        response.raise_for_status()

        soup = BeautifulSoup(response.text, "html.parser")
        results = []
        seen = set()

        for wrapper in soup.select("div.result-wrapper, div.result-content, article, div.search-result, div.card"):
            if len(results) >= num_results:
                break

            link = wrapper.find("a", href=True)
            if not link:
                continue

            url = link["href"].strip()
            if not url.startswith("http") or url in seen:
                continue

            title = link.get_text(" ", strip=True) or url
            if not title or title.lower().startswith("https://search.brave.com"):
                continue

            results.append({"title": title, "url": url, "score": 0.0})
            seen.add(url)

        if results:
            return results
    except Exception:
        pass

    return duckduckgo_proxy_search(query, num_results=num_results)


def duckduckgo_search(query: str, num_results: int = 10) -> list[dict]:
    headers = {
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0.0.0 Safari/537.36",
        "Accept-Language": "en-US,en;q=0.9",
    }
    data = {"q": query}

    try:
        response = requests.post("https://html.duckduckgo.com/html/", data=data, headers=headers, timeout=20)
        response.raise_for_status()
        soup = BeautifulSoup(response.text, "html.parser")
        results = []
        seen = set()

        for result in soup.select("a.result__a"):
            if len(results) >= num_results:
                break

            url = result.get("href")
            if not url or not url.startswith("http") or url in seen:
                continue

            title = result.get_text(" ", strip=True) or url
            results.append({"title": title, "url": url, "score": 0.0})
            seen.add(url)

        return results
    except Exception:
        return duckduckgo_proxy_search(query, num_results=num_results)


def _is_valid_firecrawl_key(value: str | None) -> bool:
    if not value:
        return False

    stripped = value.strip()
    if not stripped:
        return False

    placeholder_values = {
        "your_firecrawl_api_key_here",
        "your_api_key_here",
        "your_key_here",
        "changeme",
        "placeholder",
    }
    return stripped.lower() not in placeholder_values


def _sleep_with_backoff(attempt: int, base_delay: float = 1.0) -> None:
    delay = min(base_delay * (2 ** (attempt - 1)), 10.0)
    delay += random.uniform(0, 0.5)
    time.sleep(delay)


def _read_cache(path: Path) -> dict:
    if not path.exists():
        return {}
    try:
        with path.open("r", encoding="utf-8") as handle:
            return json.load(handle)
    except Exception:
        return {}


def _write_cache(path: Path, data: dict) -> None:
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        temp_path = path.with_suffix(path.suffix + ".tmp")
        with temp_path.open("w", encoding="utf-8") as handle:
            json.dump(data, handle, ensure_ascii=False, indent=2)
        temp_path.replace(path)
    except Exception:
        pass


def _is_cache_valid(entry: dict) -> bool:
    if not isinstance(entry, dict):
        return False
    ts = entry.get("ts")
    if not isinstance(ts, (int, float)):
        return False
    return time.time() - ts <= FIRECRAWL_CACHE_TTL_SECONDS


def _load_search_cache() -> dict:
    return _read_cache(SEARCH_CACHE_PATH)


def _save_search_cache(cache: dict) -> None:
    _write_cache(SEARCH_CACHE_PATH, cache)


def _load_scrape_cache() -> dict:
    return _read_cache(SCRAPE_CACHE_PATH)


def _save_scrape_cache(cache: dict) -> None:
    _write_cache(SCRAPE_CACHE_PATH, cache)


def _cache_search_query(query: str, results: list[dict[str, Any]]) -> None:
    cache = _load_search_cache()
    cache[query] = {"ts": time.time(), "results": results}
    _save_search_cache(cache)


def _get_cached_search(query: str) -> list[dict[str, Any]] | None:
    cache = _load_search_cache()
    entry = cache.get(query)
    if _is_cache_valid(entry):
        return entry.get("results")
    return None


def _cache_scrape_url(url: str, result: dict[str, Any]) -> None:
    cache = _load_scrape_cache()
    cache[url] = {"ts": time.time(), "result": result}
    _save_scrape_cache(cache)


def _get_cached_scrape(url: str) -> dict[str, Any] | None:
    cache = _load_scrape_cache()
    entry = cache.get(url)
    if _is_cache_valid(entry):
        return entry.get("result")
    return None


def firecrawl_search(query: str, limit: int = 5) -> list[dict[str, Any]]:
    cached = _get_cached_search(query)
    if cached is not None:
        logger.info("Firecrawl search cache hit for query=%s", query)
        return cached

    client = get_firecrawl_client()
    if not client:
        return []

    logger.info("Firecrawl search request started for query=%s limit=%s", query, limit)
    for attempt in range(1, 4):
        try:
            response = client.search(query=query, limit=limit)
            logger.info("Firecrawl search request completed for query=%s attempt=%s", query, attempt)
            items: list[dict[str, Any]] = []
            if hasattr(response, "web") and response.web:
                for item in response.web:
                    items.append({"title": getattr(item, "title", ""), "url": getattr(item, "url", ""), "description": getattr(item, "description", ""), "category": getattr(item, "category", None)})
            elif isinstance(response, dict):
                items = response.get("data", []) or response.get("results", [])

            if items:
                _cache_search_query(query, items)
                return items
            logger.warning("Firecrawl search returned no results for query=%s", query)
            return []
        except requests.exceptions.HTTPError as exc:
            status_code = exc.response.status_code if exc.response is not None else None
            if status_code == 429:
                logger.warning("Firecrawl search rate limit hit for query=%s attempt=%s", query, attempt)
            else:
                logger.warning("Firecrawl search HTTP error for query=%s attempt=%s status=%s", query, attempt, status_code)
            if attempt < 3:
                _sleep_with_backoff(attempt)
                continue
            return []
        except requests.exceptions.RequestException as exc:
            logger.warning("Firecrawl search network failure for query=%s attempt=%s error=%s", query, attempt, exc)
            if attempt < 3:
                _sleep_with_backoff(attempt)
                continue
            return []
        except Exception as exc:
            logger.exception("Firecrawl search unexpected failure for query=%s attempt=%s: %s", query, attempt, exc)
            if attempt < 3:
                _sleep_with_backoff(attempt)
                continue
            return []

    return []


def firecrawl_extract(url: str) -> dict | None:
    cached = _get_cached_scrape(url)
    if cached is not None:
        logger.info("Firecrawl scrape cache hit for url=%s", url)
        return cached

    client = get_firecrawl_client()
    if not client:
        return None

    logger.info("Firecrawl scrape request started for url=%s", url)
    for attempt in range(1, 4):
        try:
            response = client.scrape_url(url, formats=["markdown", "html"], only_main_content=True, wait_for=2000)
            logger.info("Firecrawl scrape request completed for url=%s attempt=%s", url, attempt)

            if hasattr(response, "markdown") and getattr(response, "markdown"):
                markdown = getattr(response, "markdown")
                metadata = getattr(response, "metadata", None)
                metadata_dict = metadata.model_dump() if hasattr(metadata, "model_dump") else {}
                title = metadata_dict.get("title") or metadata_dict.get("og_title") or None
                result = {
                    "title": title,
                    "markdown": markdown,
                    "text": markdown,
                    "metadata": metadata_dict,
                    "canonical_url": metadata_dict.get("canonical") or metadata_dict.get("og_url") or metadata_dict.get("url") or url,
                    "author": metadata_dict.get("author"),
                    "publication_date": metadata_dict.get("published_time") or metadata_dict.get("published_time") or metadata_dict.get("date"),
                    "summary": metadata_dict.get("description") or metadata_dict.get("og_description"),
                    "tags": metadata_dict.get("keywords") or [],
                    "language": metadata_dict.get("language") or "en",
                }
                _cache_scrape_url(url, result)
                return result

            if isinstance(response, dict):
                data = response.get("data") if isinstance(response.get("data"), dict) else response
                if isinstance(data, dict):
                    markdown = data.get("markdown") or data.get("content") or data.get("text")
                    metadata = data.get("metadata") or {}
                    title = data.get("title") or (metadata or {}).get("title")
                    return {
                        "title": title,
                        "markdown": markdown,
                        "text": markdown,
                        "metadata": metadata,
                        "canonical_url": data.get("canonicalUrl") or metadata.get("canonicalUrl") or metadata.get("canonical_url") or url,
                        "author": metadata.get("author") or data.get("author"),
                        "publication_date": metadata.get("published_at") or metadata.get("date") or metadata.get("publication_date"),
                        "summary": metadata.get("description") or metadata.get("summary") or data.get("summary"),
                        "tags": metadata.get("tags") or data.get("tags") or [],
                        "language": metadata.get("language") or data.get("language") or "en",
                    }

            logger.warning("Firecrawl scrape returned no parseable data for url=%s", url)
            return None
        except requests.exceptions.HTTPError as exc:
            status_code = exc.response.status_code if exc.response is not None else None
            if status_code == 429:
                logger.warning("Firecrawl scrape rate limit hit for url=%s attempt=%s", url, attempt)
            else:
                logger.warning("Firecrawl scrape HTTP error for url=%s attempt=%s status=%s", url, attempt, status_code)
            if attempt < 3:
                _sleep_with_backoff(attempt)
                continue
            return None
        except requests.exceptions.RequestException as exc:
            logger.warning("Firecrawl scrape network failure for url=%s attempt=%s error=%s", url, attempt, exc)
            if attempt < 3:
                _sleep_with_backoff(attempt)
                continue
            return None
        except Exception as exc:
            logger.exception("Firecrawl scrape unexpected failure for url=%s attempt=%s: %s", url, attempt, exc)
            if attempt < 3:
                _sleep_with_backoff(attempt)
                continue
            return None

    return None


def crawl4ai_extract(url: str) -> str | None:
    if not CRAWL4AI_API_KEY:
        return None

    headers = {"Authorization": f"Bearer {CRAWL4AI_API_KEY}", "Content-Type": "application/json"}
    payload = {"url": url, "render": False}

    try:
        response = requests.post(CRAWL4AI_API_URL, json=payload, headers=headers, timeout=30)
        response.raise_for_status()
        data = response.json()
        if isinstance(data, dict):
            return data.get("content") or data.get("text") or data.get("body")
        return None
    except Exception:
        return None


def crawl_url(url: str) -> tuple[str | None, str | None, dict | None]:
    firecrawl_data = firecrawl_extract(url)
    if firecrawl_data and firecrawl_data.get("text"):
        return firecrawl_data.get("text"), firecrawl_data.get("title"), firecrawl_data

    content = crawl4ai_extract(url)
    if content:
        return normalize_text(content), None, None

    try:
        response = requests.get(url, timeout=20)
        response.raise_for_status()
        page_text = normalize_text(response.text)
        page_title = extract_html_title(response.text, url)
        return page_text, page_title, None
    except Exception:
        return None, None, None


def _is_good_candidate(url: str, title: str | None, body: str | None, metadata: dict | None = None) -> tuple[bool, str | None]:
    if not url or not url.startswith("http"):
        return False, "invalid_url"

    parsed = urlparse(url)
    lower_path = parsed.path.lower()
    lower_netloc = parsed.netloc.lower()

    if any(token in lower_path for token in ["/login", "/signin", "/signup", "/register", "/account"]):
        return False, "login_page"
    if any(token in lower_path for token in ["/cookie", "/privacy", "/terms", "/about", "/contact"]):
        return False, "navigation_or_policy"
    if any(token in lower_netloc for token in ["cookie", "privacy", "terms"]):
        return False, "cookie_or_policy"
    if any(token in lower_path for token in ["/404", "/error", "/not-found"]) or any(token in lower_path for token in ["404", "not-found"]):
        return False, "not_found"

    if title and any(token in title.lower() for token in ["login", "sign in", "sign up", "register", "cookie", "privacy policy"]):
        return False, "login_or_cookie_page"

    if not body or len(re.sub(r"\s+", " ", body).strip()) < 80:
        return False, "too_little_text"

    if len(re.sub(r"\s+", " ", body).split()) < 40:
        return False, "too_little_text"

    return True, None


def _semantic_key(text: str) -> str:
    normalized = re.sub(r"\s+", " ", text.lower()).strip()
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()


def _is_semantically_duplicate(candidate_text: str, seen_texts: list[str]) -> bool:
    normalized = re.sub(r"\s+", " ", candidate_text.lower()).strip()
    if not normalized:
        return False
    tokens = set(normalized.split())
    if not tokens:
        return False

    for seen_text in seen_texts:
        if not seen_text:
            continue
        seen_norm = re.sub(r"\s+", " ", seen_text.lower()).strip()
        seen_tokens = set(seen_norm.split())
        if not seen_tokens:
            continue
        overlap = len(tokens & seen_tokens) / max(1, min(len(tokens), len(seen_tokens)))
        if overlap >= 0.8:
            return True
        if SequenceMatcher(None, normalized, seen_norm).ratio() >= 0.9:
            return True
    return False


def collect_firecrawl_documents(query: str, limit: int = 10) -> tuple[list[dict], dict[str, Any]]:
    results: list[dict] = []
    seen_urls: set[str] = set()
    seen_semantic_texts: list[str] = []
    successful_crawls = 0
    failed_crawls = 0
    duplicates_removed = 0

    # Expanded search query variations
    search_queries = [
        query,
        f"{query} article",
        f"{query} guide",
        f"{query} overview",
        f"{query} tutorial",
        f"{query} documentation",
        f"{query} how to",
        f"{query} best practices",
        f"{query} implementation",
        f"{query} site:github.com",
        f"{query} site:arxiv.org",
        f"{query} site:medium.com",
        f"{query} site:dev.to",
        f"{query} whitepaper",
        f"{query} benchmark",
        f"{query} comparison",
        f"{query} case study",
    ]
    candidate_urls: list[dict] = []

    # Collect candidate URLs from all search queries
    for search_query in search_queries:
        if len(results) >= limit:
            break
        search_hits = firecrawl_search(search_query, limit=max(5, limit // 2))
        for hit in search_hits:
            url = (hit.get("url") or "").strip()
            if not url or url in seen_urls:
                continue
            seen_urls.add(url)
            candidate_urls.append({"url": url, "title": hit.get("title") or "", "description": hit.get("description") or ""})

    def process_hit(hit: dict, idx: int) -> tuple[dict | None, str | None]:
        url = hit["url"]
        title = (hit.get("title") or "").strip()
        logger.info("Acquiring content from: %s", url)

        body, page_title, firecrawl_data = crawl_url(url)
        if not body:
            return None, f"unable to extract body text"

        if not title:
            title = page_title or ""
        if not title:
            parsed = urlparse(url)
            if parsed.path and parsed.path.strip("/"):
                title = parsed.path.rstrip("/").split("/")[-1].replace("-", " ").replace("_", " ").title()
            else:
                title = parsed.netloc or url

        is_good, reason = _is_good_candidate(url, title, body, firecrawl_data)
        if not is_good:
            return None, reason

        candidate_text = f"{title}\n{body[:2000]}"
        if _is_semantically_duplicate(candidate_text, seen_semantic_texts):
            return None, "semantic duplicate"

        timestamp = time.time()
        meta = ts_to_meta(timestamp)
        return (
            {
                "type": "article",
                "id": f"article_{idx}_{abs(hash(url))}",
                "title": title,
                "body": body,
                "author": firecrawl_data.get("author") if firecrawl_data else "web",
                "subreddit": "tech",
                "source": "firecrawl",
                "source_type": "external",
                "url": url,
                "canonical_url": (firecrawl_data or {}).get("canonical_url") or url,
                "publication_date": (firecrawl_data or {}).get("publication_date"),
                "summary": (firecrawl_data or {}).get("summary"),
                "language": (firecrawl_data or {}).get("language") or "en",
                "tags": (firecrawl_data or {}).get("tags") or [],
                "score": 1.0,
                **meta,
            },
            None,
        )

    start_crawl = time.perf_counter()
    with ThreadPoolExecutor(max_workers=min(10, FIRECRAWL_CACHE_WORKERS)) as executor:
        futures = {executor.submit(process_hit, hit, idx): hit for idx, hit in enumerate(candidate_urls, start=1)}
        for future in as_completed(futures):
            result, reason = future.result()
            if reason:
                failed_crawls += 1
                logger.debug("Skipped %s: %s", futures[future]["url"], reason)
                continue
            if not result:
                failed_crawls += 1
                continue

            candidate_text = f"{result['title']}\n{result['body'][:2000]}"
            if _is_semantically_duplicate(candidate_text, seen_semantic_texts):
                duplicates_removed += 1
                logger.debug("Skipped %s: semantic duplicate", result["url"])
                continue

            seen_semantic_texts.append(candidate_text)
            results.append(result)
            successful_crawls += 1
            if len(results) >= limit:
                break
    crawl_duration = time.perf_counter() - start_crawl
    metrics = {
        "total_documents": len(results),
        "successful_crawls": successful_crawls,
        "failed_crawls": failed_crawls,
        "duplicates_removed": duplicates_removed,
        "average_document_length": round(sum(len(re.sub(r"\s+", " ", item.get("body", "") or "").split()) for item in results) / len(results), 2) if results else 0,
        "crawl_time_seconds": round(crawl_duration, 2),
    }
    print(f"Acquired {len(results)} external content documents")
    print(f"Successful crawls: {successful_crawls}")
    print(f"Failed crawls: {failed_crawls}")
    print(f"Duplicates removed: {duplicates_removed}")
    return results, metrics


def acquire_external_content(query: str, limit: int = 10) -> tuple[list[dict], dict[str, Any]]:
    return collect_firecrawl_documents(query=query, limit=limit)
