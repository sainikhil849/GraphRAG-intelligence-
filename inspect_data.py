import json, os
from collections import Counter
from app.graph.graph_builder import load_graph
from app.vector.vector_store import get_collection
from app.vector.vector_retriever import vector_search

def safe_load_graph():
    try:
        return load_graph()
    except Exception as e:
        print('GRAPH_LOAD_ERROR', e)
        return None

G = safe_load_graph()
if G is not None:
    print('GRAPH_NODES', G.number_of_nodes())
    print('GRAPH_EDGES', G.number_of_edges())
    print('GRAPH_NODE_TYPES', Counter(d.get('node_type','unknown') for _, d in G.nodes(data=True)))
path = 'data/enriched_data.json'
if os.path.exists(path):
    with open(path, 'r', encoding='utf-8') as f:
        data = json.load(f)
    print('ENRICHED_ITEMS', len(data))
    print('ENRICHED_TYPE_COUNTS', Counter(item.get('type','unknown') for item in data))
    print('ENRICHED_SOURCE_COUNTS', Counter((item.get('source') or 'MISSING').strip().lower() for item in data))
    print('TOTAL_CHUNKS', len([item for item in data if len((item.get('title','') + item.get('body','')).strip()) >= 30]))
else:
    print('NO_ENRICHED_DATA')
try:
    c = get_collection()
    print('VECTOR_COUNT', c.count())
    try:
        peek = c.peek(min(c.count(), 1000))
        metas = peek.get('metadatas', [[]])[0] if peek else []
        print('VECTOR_META_LEN', len(metas))
        if metas:
            print('VECTOR_SOURCE_COUNTS', Counter(md.get('source','') for md in metas))
            print('VECTOR_TYPE_COUNTS', Counter(md.get('type','') for md in metas))
    except Exception as e:
        print('VECTOR_PEEK_ERROR', e)
except Exception as e:
    print('VECTOR_COLLECTION_ERROR', e)
queries = [
    'What are common concerns about RAG systems?',
    'Which users frequently discuss AI regulation?',
    'Who are influential voices discussing open-source LLMs?',
    'How has sentiment around RAG changed over time?',
    'Recent innovations in GraphRAG',
]
for q in queries:
    g = vector_search(q, source_filter=None, top_k=5)
    print('QUERY_COUNT', q, len(g))
