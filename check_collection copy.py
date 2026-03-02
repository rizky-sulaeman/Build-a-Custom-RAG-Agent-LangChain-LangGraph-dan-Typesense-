import typesense, os

client = typesense.Client({
    "nodes": [{"host": "localhost", "port": "8108", "protocol": "http"}],
    "api_key": os.getenv("TYPESENSE_API_KEY"),
    "connection_timeout_seconds": 10,
})

COLLECTION = "hospitals"

# 1. List collections
print("SEMUA COLLECTION:")
for c in client.collections.retrieve():
    print(f"  {c['name']} -> {c.get('num_documents', '?')} dokumen")
