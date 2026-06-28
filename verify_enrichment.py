"""Verify enriched dataset quality."""

import json

with open('data/enriched_data.expanded.json', 'r', encoding='utf-8') as f:
    docs = json.load(f)

print(f'Total: {len(docs)} documents enriched\n')

# Check first 3 documents
for i in range(min(3, len(docs))):
    doc = docs[i]
    print(f'{i+1}. Title: {doc.get("title", "MISSING")[:50]}...')
    print(f'   Preview: {len(doc.get("preview", ""))} chars')
    print(f'   Date: {doc.get("publication_date", "MISSING")}')
    print(f'   Sentiment: {doc.get("sentiment", "MISSING")} (conf: {doc.get("sentiment_confidence", "?"):.2f})')
    print()

# Check quality metrics
titles_with_content = sum(1 for d in docs if d.get('title') and d.get('title') != 'Untitled Document')
previews_populated = sum(1 for d in docs if d.get('preview') and len(d.get('preview', '')) >= 40)
dates_set = sum(1 for d in docs if d.get('publication_date') and d.get('publication_date') != 'Unknown')
sentiment_set = sum(1 for d in docs if d.get('sentiment'))

print('Quality Metrics:')
print(f'  ✓ Titles with content: {titles_with_content}/{len(docs)}')
print(f'  ✓ Previews populated (40+ chars): {previews_populated}/{len(docs)}')
print(f'  ✓ Publication dates (not Unknown): {dates_set}/{len(docs)}')
print(f'  ✓ Sentiment assigned: {sentiment_set}/{len(docs)}')
