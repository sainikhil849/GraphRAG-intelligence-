import ollama
import time

SYSTEM_PROMPT = """You are a senior AI analyst for technical evidence synthesis.
Produce a concise, professional response grounded in retrieved evidence.
Use the following structure exactly:
Overview
Key Findings
Technical Explanation
Evidence
Comparison (when applicable)
Limitations (only if applicable)
Conclusion
Sources Used
Mention specific retrieved documents by title and summarize actual findings.
Avoid generic language, repeated metadata, and unsupported claims.
If the evidence is insufficient, say so explicitly.
Use only the evidence provided in the prompt and do not hallucinate.
"""
_last_answer_latency: float = 0.0

def get_last_answer_latency() -> float:
    return _last_answer_latency


def _clean_evidence_text(text: str) -> str:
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
        lower = line.strip().lower()
        if not lower:
            continue
        if any(token in lower for token in noise_tokens):
            continue
        if len(lower) < 15 and any(token in lower for token in ["home", "menu", "contact", "subscribe"]):
            continue
        if lower.startswith("search") or lower.startswith("sign in") or lower.startswith("log in"):
            continue
        lines.append(line.strip())

    cleaned = " ".join(lines)
    return cleaned[:340].rstrip(".,;:/") + "..." if len(cleaned) > 340 else cleaned


def _fallback_answer(query: str, fused_results: list[dict]) -> str:
    if not fused_results:
        return "No relevant data found for this query."

    evidence_lines = []
    for idx, result in enumerate(fused_results[:5], start=1):
        title = result.get("title") or "Retrieved document"
        preview = _clean_evidence_text(result.get("preview") or result.get("text", ""))
        source = result.get("source", "unknown")
        evidence_lines.append(f"{idx}. {title} ({source}): {preview or 'No preview available.'}")

    return (
        f"Based on the retrieved evidence, the strongest answer to '{query}' is that the available sources support a concise, evidence-based summary rather than a broad claim. "
        f"Key supporting documents include: {'; '.join(evidence_lines)}. "
        f"This response is intentionally grounded in the retrieved content and does not rely on unsupported assumptions."
    )


def generate_answer(query: str, fused_results: list[dict], temporal_context: dict | None = None) -> str:
    global _last_answer_latency
    if not fused_results:
        return "No relevant data found for this query."

    context_lines = []
    for idx, result in enumerate(fused_results[:5], start=1):
        title = result.get("title") or "Document"
        snippet = _clean_evidence_text(result.get("preview") or result.get("text", ""))
        context_lines.append(
            f"[{idx}] {title} | source={result.get('source','unknown')} | "
            f"quarter={result.get('quarter','N/A')} | sentiment={result.get('sentiment','unknown')}\n"
            f"{snippet}"
        )

    temporal_note = ""
    if temporal_context:
        a = temporal_context["period_a"]
        b = temporal_context["period_b"]
        temporal_note = (
            f"Temporal comparison: {a['quarter']} {a['sentiment_distribution']} vs "
            f"{b['quarter']} {b['sentiment_distribution']}\n\n"
        )

    user_prompt = f"""User question: {query}

{temporal_note}
Use only the retrieved evidence below to answer the question.
Write a concise, professional answer in 6-8 sentences.
Use the structure:
Overview
Key Findings
Technical Explanation
Evidence
Comparison (when applicable)
Limitations (only if applicable)
Conclusion
Sources Used
Mention specific retrieved documents by title and summarize actual findings.
Avoid generic language, repeated metadata, and unsupported claims.
If the evidence is weak or incomplete, state that clearly.

Evidence:
{chr(10).join(context_lines)}
"""

    start_time = time.perf_counter()
    try:
        response = ollama.chat(
            model="llama3:latest",
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt},
            ],
        )
        content = response["message"]["content"].strip()
        if content:
            _last_answer_latency = time.perf_counter() - start_time
            return content
    except Exception as exc:
        print(f"Answer generation fallback triggered: {exc}")

    _last_answer_latency = time.perf_counter() - start_time
    return _fallback_answer(query, fused_results)
