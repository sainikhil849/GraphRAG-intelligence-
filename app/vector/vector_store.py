import os

import chromadb
import requests
from chromadb.utils import embedding_functions
from dotenv import load_dotenv

load_dotenv()

OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
OLLAMA_EMBED_MODEL = os.getenv("OLLAMA_EMBED_MODEL", "nomic-embed-text")
CHROMA_PATH = os.getenv("CHROMA_PERSIST_DIR", "data/chroma_db")
COLLECTION_NAME = os.getenv("CHROMA_COLLECTION_NAME", "reddit_posts")


def ensure_embedding_model(model_name: str) -> bool:
    try:
        response = requests.get(f"{OLLAMA_BASE_URL}/api/tags", timeout=10)
        response.raise_for_status()
        models = response.json().get("models", [])
        available = {model.get("name") for model in models if model.get("name")}
        normalized_names = {model_name, f"{model_name}:latest"}
        if available.intersection(normalized_names):
            return True
        print(f"Pulling missing Ollama embedding model: {model_name}")
        pull_response = requests.post(f"{OLLAMA_BASE_URL}/api/pull", json={"name": model_name}, timeout=600)
        pull_response.raise_for_status()
        return True
    except Exception as exc:
        print(f"Unable to verify or pull Ollama embedding model {model_name}: {exc}")
        return False


def get_collection():
    os.makedirs(CHROMA_PATH, exist_ok=True)
    if not ensure_embedding_model(OLLAMA_EMBED_MODEL):
        print("Ollama embedding model unavailable. Returning None collection.")
        return None

    try:
        client = chromadb.PersistentClient(path=CHROMA_PATH)
        ef = embedding_functions.OllamaEmbeddingFunction(
            url=f"{OLLAMA_BASE_URL}/api/embeddings",
            model_name=OLLAMA_EMBED_MODEL,
        )
        return client.get_or_create_collection(
            name=COLLECTION_NAME,
            embedding_function=ef,
            metadata={"hnsw:space": "cosine"},
        )
    except Exception as exc:
        print(f"Unable to initialize Chroma collection: {exc}")
        return None


def build_vector_index(enriched_data: list[dict]):
    collection = get_collection()
    if collection is None:
        print("Vector index unavailable: Ollama offline. Skipping vector indexing.")
        return

    documents = []
    metadatas = []
    ids = []

    for item in enriched_data:
        title = str(item.get("title", "") or "").strip()
        summary = str(item.get("summary", "") or "").strip()
        preview = str(item.get("preview", "") or "").strip()
        body = str(item.get("body", "") or "").strip()
        text = " ".join(part for part in [title, summary, preview, body] if part)
        if len(text) < 30:
            continue

        source = item.get("source")
        if not source:
            source = "external" if item.get("type") == "article" else "reddit"
        normalized_source = str(source).strip().lower()
        if normalized_source in {"brave_search", "browser_search", "duckduckgo", "duckduckgo_proxy", "web"}:
            normalized_source = "external"

        doc_id = f"{item['type']}_{item['id']}"

        documents.append(text[:4000])
        metadatas.append(
            {
                "title": title,
                "author": str(item.get("author", "")),
                "subreddit": item.get("subreddit", ""),
                "topic": ",".join(item.get("topics", [])),
                "timestamp": str(item.get("timestamp", "")),
                "quarter": item.get("quarter", ""),
                "sentiment": item.get("sentiment", "neutral"),
                "type": item["type"],
                "source": normalized_source,
                "url": item.get("url", ""),
                "canonical_url": item.get("canonical_url", ""),
                "publication_date": item.get("publication_date", ""),
                "preview": preview,
                "summary": summary,
                "source_type": item.get("source_type", normalized_source),
                "language": item.get("language", "en"),
                "word_count": item.get("word_count", ""),
                "reading_time": item.get("reading_time", ""),
                "document_id": item.get("document_id", ""),
                "content_hash": item.get("content_hash", ""),
                "retrieval_confidence": item.get("retrieval_confidence", "medium"),
                "confidence": item.get("confidence", item.get("retrieval_confidence", "medium")),
            }
        )
        ids.append(doc_id)

    if collection.count() > 0:
        print("Clearing existing vector index...")
        metadata = collection.peek(1000)
        ids_to_delete = metadata.get("ids", [])
        if ids_to_delete:
            collection.delete(ids=ids_to_delete)

    if not documents:
        print("No documents found to index.")
        return

    batch_size = 100
    try:
        for i in range(0, len(documents), batch_size):
            collection.add(
                documents=documents[i : i + batch_size],
                metadatas=metadatas[i : i + batch_size],
                ids=ids[i : i + batch_size],
            )
            print(f"Indexed {min(i + batch_size, len(documents))}/{len(documents)} documents")
    except Exception as exc:
        raise RuntimeError(f"Vector index build failed during embedding step: {exc}") from exc

    print("Vector index built.")
