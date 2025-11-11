from langchain.text_splitter import RecursiveCharacterTextSplitter
from typing import List, Dict, Any

class EnhancedRecursiveSplitter:
    def __init__(self, chunk_size: int = 1000, chunk_overlap: int = 200):
        self.splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            length_function=len,
            separators=["\n\n", "\n", ". ", " ", ""]
        )
    
    def split_text(self, text: str) -> List[str]:
        """Split text using recursive character splitting"""
        return self.splitter.split_text(text)
    
    def split_documents(self, documents: List[Dict]) -> List[Dict]:
        """Split multiple documents with metadata preservation"""
        chunks = []
        for doc in documents:
            text_chunks = self.split_text(doc['content'])
            for i, chunk in enumerate(text_chunks):
                chunk_doc = {
                    'content': chunk,
                    'metadata': doc['metadata'].copy(),
                    'chunk_id': f"{doc['metadata'].get('doc_id', 'unknown')}_chunk_{i}",
                    'chunk_index': i,
                    'total_chunks': len(text_chunks)
                }
                chunks.append(chunk_doc)
        return chunks