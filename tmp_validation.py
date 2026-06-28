from app.graph.graph_retriever import graph_search
from app.vector.vector_retriever import vector_search
from app.fusion.rrf_fusion import reciprocal_rank_fusion
from streamlit_app import _derive_title, _make_preview
from app.llm.answer_generator import generate_answer

queries = [
    'What is GraphRAG?',
    'Compare GraphRAG vs traditional RAG',
    'What are recent GraphRAG innovations?',
    'What are hybrid retrieval architectures?',
    'What trends exist in retrieval augmented generation?'
]

print('VALIDATION START')
for q in queries:
    gr = graph_search(q, quarter_filter=None, source_filter='all', top_k=5)
    vr = vector_search(q, quarter_filter=None, source_filter='all', top_k=5)
    fused = reciprocal_rank_fusion(gr, vr)
    print('--- QUERY:', q)
    print('graph', len(gr), 'vector', len(vr), 'fused', len(fused))
    for name, results in [('graph', gr), ('vector', vr), ('fused', fused)]:
        print('  ', name)
        for idx, r in enumerate(results[:3], start=1):
            title = _derive_title(r.get('title'), r.get('url'), r.get('text'))
            preview = _make_preview(r.get('text',''), title)
            print(f"    {idx}: title={title!r} len={len(title)} preview_len={len(preview)}")
            if title == '' or title.startswith('http'):
                print('      BAD TITLE')
            if len(preview) > 400:
                print('      PREVIEW TOO LONG', len(preview))
    ans = generate_answer(q, fused, None)
    sentences = [s for s in ans.split('.') if s.strip()]
    print('  ANSWER SENTENCES', len(sentences), 'ANSWER:', ans.replace('\n', ' '))
