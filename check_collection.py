import typesense, os

client = typesense.Client({
    "nodes": [{"host": "localhost", "port": "8108", "protocol": "http"}],
    "api_key": os.getenv("TYPESENSE_API_KEY"),
    "connection_timeout_seconds": 10,
})

COLLECTION = "faqs"  # ganti sesuai collection yang mau dicek
page, total = 1, 0
while True:
    result = client.collections[COLLECTION].documents.search({
        "q": "*", "query_by": "prompt", "page": page,
        "include_fields": "id,prompt,vector",
    })
    for hit in result["hits"]:
        doc = hit["document"]
        vec = doc.get("vector", [])
        total += 1
        print(f"[{total}] {doc['prompt']} vector({len(vec)}): {vec[:5]}...")
    if total >= result["found"]:
        break
    page += 1

print(f"\nTotal data yang di-embedding: {total}")