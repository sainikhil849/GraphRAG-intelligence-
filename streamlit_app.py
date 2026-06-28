import json
import time
from pathlib import Path

import streamlit as st
from app.graph.graph_builder import load_graph
from app.graph.graph_retriever import graph_search
from app.vector.vector_retriever import vector_search
from app.vector.vector_store import get_collection
from app.fusion.rrf_fusion import reciprocal_rank_fusion
from app.temporal.temporal_engine import temporal_compare
from app.llm.answer_generator import generate_answer

st.set_page_config(page_title="GraphRAG Reddit Intelligence", layout="wide")
st.title("GraphRAG Reddit Intelligence")
st.caption("Hybrid graph + vector retrieval with temporal reasoning")


def _extract_heading(text: str) -> str | None:
    for line in str(text).splitlines():
        line = line.strip()
        if line.startswith("#"):
            return line.lstrip("# ").strip()
    return None


def _extract_html_title(text: str) -> str | None:
    import re

    match = re.search(r'<title>(.*?)</title>', str(text), re.IGNORECASE | re.DOTALL)
    if match:
        title = match.group(1).strip()
        return title if title else None
    return None


def _extract_first_sentence(text: str) -> str | None:
    import re

    text = " ".join(str(text).split())
    if not text:
        return None
    sentences = re.split(r'(?<=[.!?])\s+', text)
    for sentence in sentences:
        cleaned = sentence.strip()
        if len(cleaned) >= 20:
            return cleaned
    return text[:70].strip() if text else None


def _is_raw_url(text: str) -> bool:
    import re

    if not text:
        return False
    if text.startswith(("http://", "https://")):
        return True
    if re.match(r'^[\w-]+\.[a-z]{2,3}(/|$)', text):
        return True
    return False


def _normalize_generated_title(title: str) -> str:
    import re

    normalized = title.strip()
    normalized = normalized.replace("_", " ").replace("-", " ").replace("|", " ").replace("•", " ")
    normalized = re.sub(r'\s+', " ", normalized)
    normalized = re.sub(r'^(?:https?://)?(?:www\.)?[^/]+', "", normalized, flags=re.IGNORECASE)
    normalized = re.sub(r'›', " ", normalized)
    normalized = re.sub(r'\s*[:\-–—]\s*', " ", normalized)
    normalized = re.sub(r'^(?:home|welcome|blog|insight|article)\b', "", normalized, flags=re.IGNORECASE).strip()
    normalized = re.sub(r'^(\d{4}([\-/\. ]\d{1,2})+)', "", normalized).strip()
    normalized = re.sub(r'\s+', " ", normalized)
    if len(normalized) > 120 and " " in normalized:
        normalized = " ".join(normalized.split(" ")[-8:])
    normalized = normalized.strip(" .,-:;\\/\n")
    return normalized.title() if normalized else normalized


def _derive_title(title: str | None, headline: str | None, url: str | None, text: str | None, metadata: dict | None = None) -> str:
    candidates = []
    if title:
        candidates.append(title)
    if headline:
        candidates.append(headline)
    if metadata:
        metadata_title = metadata.get("title")
        if metadata_title:
            candidates.append(metadata_title)
    html_title = _extract_html_title(text or "")
    if html_title:
        candidates.append(html_title)
    heading = _extract_heading(text or "")
    if heading:
        candidates.append(heading)
    sentence = _extract_first_sentence(text or "")
    if sentence:
        candidates.append(sentence)

    for candidate in candidates:
        candidate = str(candidate or "").strip()
        if not candidate or _is_raw_url(candidate):
            continue
        candidate = _normalize_generated_title(candidate)
        if candidate and len(candidate) > 3:
            return candidate

    if url:
        from urllib.parse import urlparse

        parsed = urlparse(url)
        if parsed.path and parsed.path != "/":
            candidate = parsed.path.rstrip("/").split("/")[-1].replace("-", " ").replace("_", " ")
            candidate = _normalize_generated_title(candidate)
            if candidate and len(candidate) > 3:
                return candidate
    return "Untitled Document"


def _clean_preview(text: str) -> str:
    import re

    text = " ".join(str(text or "").split())
    if not text:
        return ""

    noise_tokens = [
        "home", "menu", "pricing", "sign in", "subscribe", "contact", "sitemap",
        "open menu", "skip to content", "cookie policy", "privacy policy", "terms of use",
    ]
    lines = []
    for line in re.split(r'[\r\n]+', text):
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
    return cleaned[:350].rstrip(".,;:/") + "..." if len(cleaned) > 350 else cleaned


def _select_preview_text(item: dict) -> str:
    if not isinstance(item, dict):
        return ""

    priority_fields = ["chunk", "summary", "content", "extracted_text", "text"]
    for field in priority_fields:
        value = item.get(field)
        if value is None:
            continue
        if isinstance(value, list):
            value = " ".join(str(v) for v in value)
        elif isinstance(value, dict):
            value = " ".join(str(v) for v in value.values())
        value = str(value).strip()
        if len(value) < 30:
            continue
        preview = _clean_preview(value)
        if len(preview) >= 30:
            return preview
    return ""


def _make_preview(item: dict, title: str, limit: int = 350) -> str:
    text = _select_preview_text(item)
    if not text:
        text = _clean_preview(str(item.get("text", "")))
    if title and title.lower() in text.lower():
        text = text.replace(title, "", 1).strip()
    if len(text) <= limit:
        return text
    preview = text[:limit].rstrip()
    if not preview.endswith("..."):
        preview = preview.rstrip(".,;:/") + "..."
    return preview


def _confidence_label(rrf_score: float, max_score: float) -> str:
    if max_score <= 0:
        return "Low"
    ratio = rrf_score / max_score
    if ratio >= 0.75:
        return "High"
    if ratio >= 0.4:
        return "Medium"
    return "Low"


def load_dataset() -> list[dict]:
    path = Path("data/enriched_data.json")
    if not path.exists():
        return []
    return json.loads(path.read_text(encoding="utf-8"))


def get_dataset_stats(dataset: list[dict]) -> dict:
    source_counts = {"external": 0, "reddit": 0, "other": 0}
    topic_set = set()
    for item in dataset:
        source = str(item.get("source", "")).strip().lower()
        if source == "external":
            source_counts["external"] += 1
        elif source == "reddit":
            source_counts["reddit"] += 1
        else:
            source_counts["other"] += 1
        for topic in item.get("topics", []):
            topic_set.add(topic)

    graph = load_graph() if Path("data/knowledge_graph.pkl").exists() else None
    embedding_count = get_collection().count() if get_collection() else 0
    return {
        "documents": len(dataset),
        "graph_nodes": graph.number_of_nodes() if graph is not None else 0,
        "graph_edges": graph.number_of_edges() if graph is not None else 0,
        "embeddings": embedding_count,
        "topics": len(topic_set),
        "source_distribution": source_counts,
    }


dataset = load_dataset()
stats = get_dataset_stats(dataset)

st.markdown(
    "### Dataset Overview"
)
col_a, col_b, col_c, col_d = st.columns(4)
col_a.metric("Documents", stats["documents"])
col_b.metric("Graph Nodes", stats["graph_nodes"])
col_c.metric("Graph Edges", stats["graph_edges"])
col_d.metric("Embeddings", stats["embeddings"])

st.markdown(
    f"**Topics:** {stats['topics']}  \\"
    f"**External docs:** {stats['source_distribution']['external']}  \\"
    f"**Reddit docs:** {stats['source_distribution']['reddit']}  \\"
    f"**Other docs:** {stats['source_distribution']['other']}"
)

st.markdown(
    "---\n"
    "**Architecture:** Firecrawl Search → Firecrawl Scrape → Metadata Extraction → Entity Extraction → Knowledge Graph → Vector Embeddings → Graph Retrieval + Vector Retrieval → Reciprocal Rank Fusion → Evidence Ranking → LLM Answer → Streamlit UI"
)

query = st.text_input("Ask a question:", "How has sentiment around RAG changed over time?")
quarter_filter = st.selectbox("Time filter (optional):", ["None", "Q4 2025", "Q1 2026", "Q2 2026"])
compare_mode = st.checkbox("Temporal comparison mode (Q4 2025 vs Q1 2026)")
source_mode = st.selectbox("Acquisition mode:", ["all", "reddit", "external"], index=0)
external_query = None
if source_mode == "external":
    external_query = st.text_input("External acquisition query:", "latest RAG system analysis")
debug_mode = st.checkbox("Show debug info", value=False)

if st.button("Search"):
    qf = None if quarter_filter == "None" else quarter_filter
    active_query = external_query if source_mode == "external" and external_query else query

    with st.spinner("Running hybrid retrieval..."):
        start_time = time.perf_counter()
        gs_start = time.perf_counter()
        graph_results = graph_search(active_query, quarter_filter=qf, source_filter=source_mode, top_k=5)
        gs_time = time.perf_counter() - gs_start

        vs_start = time.perf_counter()
        vector_results = vector_search(active_query, quarter_filter=qf, source_filter=source_mode, top_k=5)
        vs_time = time.perf_counter() - vs_start

        if not graph_results and not vector_results:
            st.warning("No Reddit documents currently loaded. Showing available content instead.")
            graph_results = graph_search(active_query, quarter_filter=qf, source_filter="all", top_k=5)
            vector_results = vector_search(active_query, quarter_filter=qf, source_filter="all", top_k=5)

        if not graph_results and not vector_results and qf:
            graph_results = graph_search(active_query, quarter_filter=None, source_filter=source_mode, top_k=5)
            vector_results = vector_search(active_query, quarter_filter=None, source_filter=source_mode, top_k=5)

    temporal_context = None
    if compare_mode:
        temporal_context = temporal_compare(active_query, "Q4 2025", "Q1 2026")

    fuse_start = time.perf_counter()
    fused_results = reciprocal_rank_fusion(graph_results, vector_results)
    fuse_time = time.perf_counter() - fuse_start

    max_score = max((r.get("rrf_score", 0.0) for r in fused_results), default=0.0)
    for result in fused_results:
        result["confidence"] = _confidence_label(result.get("rrf_score", 0.0), max_score)

    answer_start = time.perf_counter()
    answer = generate_answer(active_query, fused_results, temporal_context)
    answer_time = time.perf_counter() - answer_start
    total_time = time.perf_counter() - start_time
    col_t1, col_t2, col_t3, col_t4 = st.columns(4)
    col_t1.metric("Graph latency", f"{gs_time:.2f} sec")
    col_t2.metric("Vector latency", f"{vs_time:.2f} sec")
    col_t3.metric("Answer latency", f"{answer_time:.2f} sec")
    col_t4.metric("Total", f"{total_time:.2f} sec")

    st.subheader("Answer")
    st.write(answer)

    col1, col2, col3 = st.columns(3)

    def _format_result_card(result: dict, title: str) -> str:
        """Format complete result card with all metadata fields."""
        preview = _make_preview(result, title)
        url = result.get("url", "")
        from urllib.parse import urlparse
        domain = urlparse(url).netloc if url else "Unknown"
        metadata = result.get("metadata") if isinstance(result.get("metadata"), dict) else {}
        author = str(metadata.get("author") or result.get("author") or "Unknown").strip() or "Unknown"
        if author.lower() == "unknown":
            author = "Unknown"
        pub_date = str(metadata.get("publication_date") or result.get("publication_date") or "Unknown").strip() or "Unknown"
        quarter = str(metadata.get("quarter") or result.get("quarter") or "Unknown").strip() or "Unknown"
        topic = ", ".join([str(item).strip() for item in (metadata.get("topics") or result.get("topics") or []) if str(item).strip()]) or str(metadata.get("topic") or result.get("topic") or "Unknown").strip() or "Unknown"
        source = str(metadata.get("source") or result.get("source") or "Unknown").strip() or "Unknown"
        sentiment = str(metadata.get("sentiment") or result.get("sentiment") or "Neutral").strip() or "Neutral"
        confidence = str(metadata.get("confidence") or result.get("confidence") or "Medium").strip() or "Medium"
        retrieved_by = result.get("retrieved_by", "Hybrid")
        similarity = f"{result.get('rrf_score', 0):.2f}" if result.get("rrf_score") else "N/A"
        
        card = (
            f"**{title}**\n\n"
            f"🔗 **URL:** [{domain}]({url})\n"
            f"👤 **Author:** {author}\n"
            f"📅 **Published:** {pub_date}\n"
            f"📊 **Quarter:** {quarter}\n"
            f"🏷️ **Topic:** {topic}\n"
            f"📌 **Source:** {source}\n"
            f"😊 **Sentiment:** {sentiment}\n"
            f"⭐ **Confidence:** {confidence}\n"
            f"🔍 **Retrieved By:** {retrieved_by}\n"
            f"📈 **Similarity:** {similarity}\n\n"
            f"📝 **Preview:**\n{preview or 'No preview available.'}"
        )
        return card

    with col1:
        st.subheader("Graph results")
        for idx, r in enumerate(graph_results[:3], start=1):
            title = _derive_title(r.get("title"), r.get("headline"), r.get("url"), r.get("text"), r.get("metadata"))
            r["retrieved_by"] = "Graph"
            st.markdown(_format_result_card(r, title))
            st.divider()

    with col2:
        st.subheader("Vector results")
        for idx, r in enumerate(vector_results[:3], start=1):
            title = _derive_title(r.get("title"), r.get("headline"), r.get("url"), r.get("text"), r.get("metadata"))
            r["retrieved_by"] = "Vector"
            st.markdown(_format_result_card(r, title))
            st.divider()

    with col3:
        st.subheader("Fused results")
        for idx, r in enumerate(fused_results[:3], start=1):
            title = _derive_title(r.get("title"), r.get("headline"), r.get("url"), r.get("text"), r.get("metadata"))
            r["retrieved_by"] = "Hybrid RRF"
            st.markdown(_format_result_card(r, title))
            st.divider()
