#!/usr/bin/env python3
"""
Diagnose retriever issues
"""
import os
from pathlib import Path
from agent.rag.retrieval import TFIDFRetriever

print("="*60)
print("RETRIEVER DIAGNOSTICS")
print("="*60)

# Check docs directory
docs_dir = Path("docs")
print(f"\n1. Checking docs directory: {docs_dir.absolute()}")
print(f"   Exists: {docs_dir.exists()}")

if docs_dir.exists():
    md_files = list(docs_dir.glob("*.md"))
    print(f"   Markdown files found: {len(md_files)}")
    for f in md_files:
        size = f.stat().st_size
        print(f"     - {f.name} ({size} bytes)")
        
        # Show first 100 chars
        with open(f, 'r', encoding='utf-8') as file:
            content = file.read()
            print(f"       Preview: {content[:100]}...")
else:
    print("   ERROR: docs/ directory not found!")
    exit(1)

# Initialize retriever
print("\n2. Initializing retriever...")
try:
    retriever = TFIDFRetriever("docs")
    print(f"   ✓ Retriever initialized")
    print(f"   Documents loaded: {len(retriever.documents)}")
    
    if len(retriever.documents) == 0:
        print("   ERROR: No documents loaded!")
        print("   Possible causes:")
        print("     - Files are empty")
        print("     - Chunking logic failed")
        print("     - Wrong directory path")
        exit(1)
    
    print("\n   Document chunks:")
    for i, doc in enumerate(retriever.documents[:10], 1):
        print(f"     {i}. {doc.chunk_id}")
        print(f"        Source: {doc.source}")
        print(f"        Length: {len(doc.content)} chars")
        print(f"        Preview: {doc.content[:80]}...")
        print()

except Exception as e:
    print(f"   ERROR: {e}")
    import traceback
    traceback.print_exc()
    exit(1)

# Test search
print("\n3. Testing search...")
test_queries = [
    "beverages return policy",
    "Summer 1997",
    "AOV formula",
]

for query in test_queries:
    print(f"\n   Query: '{query}'")
    results = retriever.search(query, top_k=3)
    
    if results:
        print(f"   Found {len(results)} results:")
        for doc, score in results:
            print(f"     - {doc.chunk_id} (score: {score:.3f})")
    else:
        print(f"   No results found!")

print("\n" + "="*60)
print("DIAGNOSIS COMPLETE")
print("="*60)