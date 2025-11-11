import chromadb
from chromadb.config import Settings
from typing import List, Dict, Any
import uuid

class VectorStore:
    def __init__(self, collection_name: str = "knowledge_base", persist_directory: str = "./vector_store"):
        self.client = chromadb.PersistentClient(path=persist_directory)
        self.collection = self.client.get_or_create_collection(
            name=collection_name,
            metadata={"hnsw:space": "cosine"}
        )
    
    def add_documents(self, documents: List[Dict], embeddings: List[List[float]]):
        """Add documents to vector store"""
        ids = [str(uuid.uuid4()) for _ in documents]
        texts = [doc['content'] for doc in documents]
        metadatas = [doc['metadata'] for doc in documents]
        
        self.collection.add(
            ids=ids,
            embeddings=embeddings,
            documents=texts,
            metadatas=metadatas
        )
    
    def search(self, query_embedding: List[float], n_results: int = 5) -> List[Dict]:
        """Search for similar documents"""
        results = self.collection.query(
            query_embeddings=[query_embedding],
            n_results=n_results
        )
        
        return [
            {
                'content': doc,
                'metadata': meta,
                'distance': dist
            }
            for doc, meta, dist in zip(
                results['documents'][0],
                results['metadatas'][0],
                results['distances'][0]
            )
        ]
    
    def get_collection_stats(self) -> Dict:
        """Get collection statistics"""
        return self.collection.count()
    