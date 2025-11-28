import os
from pathlib import Path
from typing import List, Dict, Tuple
import re
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np


class Document:
    """Represents a document chunk."""
    
    def __init__(self, chunk_id: str, content: str, source: str, metadata: Dict = None):
        self.chunk_id = chunk_id
        self.content = content
        self.source = source
        self.metadata = metadata or {}
    
    def __repr__(self):
        return f"Document(id={self.chunk_id}, source={self.source})"


class TFIDFRetriever:
    """Simple TF-IDF based retriever for document search."""
    
    def __init__(self, docs_dir: str = "docs"):
        self.docs_dir = Path(docs_dir)
        self.documents: List[Document] = []
        self.vectorizer = None
        self.doc_vectors = None
        
        self._load_and_chunk_documents()
        self._build_index()
    
    def _load_and_chunk_documents(self):
        """Load all markdown files and split into chunks."""
        for filepath in self.docs_dir.glob("*.md"):
            with open(filepath, 'r', encoding='utf-8') as f:
                content = f.read()
            
            # Split by paragraphs (simple chunking strategy)
            chunks = self._chunk_text(content)
            
            for idx, chunk in enumerate(chunks):
                if chunk.strip():  # Skip empty chunks
                    chunk_id = f"{filepath.stem}::chunk{idx}"
                    doc = Document(
                        chunk_id=chunk_id,
                        content=chunk.strip(),
                        source=filepath.name
                    )
                    self.documents.append(doc)
    
    def _chunk_text(self, text: str, max_chunk_size: int = 500) -> List[str]:
        """
        Split text into chunks by paragraphs or sections.
        Keeps headers with their content.
        """
        # Split by double newlines (paragraphs)
        paragraphs = re.split(r'\n\s*\n', text)
        
        chunks = []
        current_chunk = ""
        
        for para in paragraphs:
            para = para.strip()
            if not para:
                continue
            
            # If adding this paragraph exceeds max size, start new chunk
            if len(current_chunk) + len(para) > max_chunk_size and current_chunk:
                chunks.append(current_chunk)
                current_chunk = para
            else:
                if current_chunk:
                    current_chunk += "\n\n" + para
                else:
                    current_chunk = para
        
        if current_chunk:
            chunks.append(current_chunk)
        
        return chunks
    
    def _build_index(self):
        """Build TF-IDF index from documents."""
        if not self.documents:
            return
        
        corpus = [doc.content for doc in self.documents]
        
        self.vectorizer = TfidfVectorizer(
            lowercase=True,
            stop_words='english',
            ngram_range=(1, 2),
            max_features=1000
        )
        
        self.doc_vectors = self.vectorizer.fit_transform(corpus)
    
    def search(self, query: str, top_k: int = 3) -> List[Tuple[Document, float]]:
        """
        Search documents using TF-IDF similarity.
        
        Returns:
            List of (Document, score) tuples, sorted by score descending
        """
        if not self.documents or self.vectorizer is None:
            return []
        
        # Vectorize query
        query_vector = self.vectorizer.transform([query])
        
        # Compute similarities
        similarities = cosine_similarity(query_vector, self.doc_vectors).flatten()
        
        # Get top-k indices
        top_indices = np.argsort(similarities)[-top_k:][::-1]
        
        # Return documents with scores
        results = [
            (self.documents[idx], float(similarities[idx]))
            for idx in top_indices
            if similarities[idx] > 0  # Only return if there's some similarity
        ]
        
        return results
    
    def get_document_by_id(self, chunk_id: str) -> Document:
        """Retrieve a specific document by its chunk ID."""
        for doc in self.documents:
            if doc.chunk_id == chunk_id:
                return doc
        return None