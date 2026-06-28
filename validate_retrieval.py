from app.graph.graph_retriever import graph_search
from app.vector.vector_retriever import vector_search
from app.fusion.rrf_fusion import reciprocal_rank_fusion
from app.llm.answer_generator import generate_answer

queries = [
    'What are recent GraphRAG innovations?',
    'Compare GraphRAG vs traditional RAG.',
    'How does hybrid retrieval work?',
    'What are common RAG evaluation metrics?',
    'What trends exist in production RAG systems?',
]

for q in queries:
    graph_results = graph_search(q, source_filter='all', top_k=5)
    vector_results = vector_search(q, source_filter='all', top_k=5)
    fused_results = reciprocal_rank_fusion(graph_results, vector_results)
    answer = generate_answer(q, fused_results)
    print('---')
    print('QUERY:', q)
    print('GRAPH_COUNT', len(graph_results))
    print('VECTOR_COUNT', len(vector_results))
    print('FUSED_COUNT', len(fused_results))
    print('ANSWER:', answer.replace('\n', ' '))
