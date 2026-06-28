"""Enrich existing dataset with new improvements (preview, dates, sentiment)."""

import json
import os
from app.ingestion.entity_extractor import enrich_item

# Load existing raw documents
input_file = "data/enriched_data.expanded.json"
output_file = "data/enriched_data.expanded.json"

if not os.path.exists(input_file):
    print(f"❌ Input file not found: {input_file}")
    exit(1)

print(f"Loading {input_file}...")
with open(input_file, 'r', encoding='utf-8') as f:
    raw_items = json.load(f)

print(f"Enriching {len(raw_items)} documents with improvements...")
enriched = []
seen_urls = set()
duplicates = 0

for idx, item in enumerate(raw_items, start=1):
    # Enrich item with new functions (title, preview, date, sentiment)
    enriched_item = enrich_item(item)
    
    if not enriched_item:
        continue
    
    # Deduplication
    url = str(enriched_item.get("canonical_url") or enriched_item.get("url") or "").strip()
    if url and url in seen_urls:
        duplicates += 1
        continue
    
    if url:
        seen_urls.add(url)
    
    enriched.append(enriched_item)
    
    if idx % 10 == 0:
        print(f"  ✓ Enriched {len(enriched)}/{idx} items (duplicates: {duplicates})")

# Save enriched data
os.makedirs(os.path.dirname(output_file), exist_ok=True)
with open(output_file, 'w', encoding='utf-8') as f:
    json.dump(enriched, f, indent=2, ensure_ascii=False)

print(f"\n✅ ENRICHMENT COMPLETE")
print(f"Total documents enriched: {len(enriched)}")
print(f"Duplicates removed: {duplicates}")
print(f"Output file: {output_file}")

# Verify first document has all improvements
if enriched:
    doc = enriched[0]
    print(f"\nFirst document verification:")
    print(f"  ✓ Title: {doc.get('title', 'MISSING')[:60]}")
    print(f"  ✓ Preview length: {len(doc.get('preview', ''))}")
    print(f"  ✓ Publication date: {doc.get('publication_date', 'MISSING')}")
    print(f"  ✓ Sentiment: {doc.get('sentiment', 'MISSING')}")
    print(f"  ✓ Confidence: {doc.get('sentiment_confidence', 'MISSING')}")
