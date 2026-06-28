from app.graph.graph_retriever import graph_search
from app.vector.vector_retriever import vector_search
from app.fusion.rrf_fusion import reciprocal_rank_fusion

queries = [
    'What are common concerns about RAG systems?',
    'Recent innovations in GraphRAG',
]
for q in queries:
    for src in [None, 'reddit', 'external']:
        g = graph_search(q, source_filter=src, top_k=5)
        v = vector_search(q, source_filter=src, top_k=5)
        fused = reciprocal_rank_fusion(g, v)
        print(f'QUERY={q!r} SOURCE={src!r} GRAPH={len(g)} VECTOR={len(v)} FUSED={len(fused)}')
        if v:
            print('  vector sources', {r['source'] for r in v})
        if g:
            print('  graph sources', {r['source'] for r in g})
