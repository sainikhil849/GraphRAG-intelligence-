import json
from pathlib import Path

batch_files = [Path(f"batch{i}.json") for i in range(1, 6)]
seen = set()
unique = []
duplicates = 0

for batch_file in batch_files:
    if not batch_file.exists():
        raise FileNotFoundError(f"Missing batch file: {batch_file}")
    with batch_file.open("r", encoding="utf-8") as f:
        items = json.load(f)
    for item in items:
        key = (item.get("url", "").strip(), item.get("title", "").strip())
        if not key[0] and not key[1]:
            key = (item.get("id"),)
        if key in seen:
            duplicates += 1
            continue
        seen.add(key)
        unique.append(item)

output_path = Path("data") / "enriched_data.json"
output_path.parent.mkdir(parents=True, exist_ok=True)
with output_path.open("w", encoding="utf-8") as f:
    json.dump(unique, f, indent=2)

print(f"TOTAL_DOCUMENTS_READ", sum(len(json.load(open(batch_file, 'r', encoding='utf-8'))) for batch_file in batch_files))
print(f"DUPLICATES_REMOVED", duplicates)
print(f"FINAL_UNIQUE_DOCUMENT_COUNT", len(unique))
