import json
import subprocess
import sys
from pathlib import Path

queries = [
    'GraphRAG architecture and hybrid retrieval',
    'retrieval augmented generation production practices',
    'knowledge graph augmented retrieval systems',
    'RAG evaluation metrics and retrieval accuracy',
    'open source LLM retrieval systems',
]

results = []
for idx, q in enumerate(queries, start=1):
    print(f'\n--- RUNNING BATCH {idx} ---')
    cmd = [r'.\\.venv\\Scripts\\python.exe', 'pipeline.py', '--mode', 'external', '--limit', '100', '--query', q]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        print('ERROR running batch', idx)
        print(proc.stdout)
        print(proc.stderr)
        sys.exit(1)
    batch_path = Path(f'batch{idx}.json')
    data_path = Path('data/enriched_data.json')
    if not data_path.exists():
        print('ERROR: data/enriched_data.json missing after batch', idx)
        sys.exit(1)
    batch_path.write_text(data_path.read_text(encoding='utf-8'), encoding='utf-8')
    data = json.loads(batch_path.read_text(encoding='utf-8'))
    results.append((idx, q, len(data)))
    print(f'BATCH {idx} COMPLETE: {len(data)} documents saved to {batch_path}')

print('\n--- BATCH SUMMARY ---')
for idx, q, count in results:
    print(f'BATCH{idx}: query={q!r} documents={count}')
