import json
data = json.load(open('data/enriched_data.expanded.json'))
print(f'Total documents: {len(data)}')
print(f'\nFirst 3 documents:')
for i, doc in enumerate(data[:3]):
    print(f"{i+1}. {doc.get('title', 'NO TITLE')[:60]}")
    print(f"   Date: {doc.get('publication_date', 'Unknown')}")
    print(f"   Preview: {doc.get('preview', 'NONE')[:60]}...")
    print()
