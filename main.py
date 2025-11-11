import os
import PyPDF2
from typing import List, Dict
from config import Config
from src.chunking.semantic_chunker import SemanticChunker
from src.chunking.recursive_splitter import EnhancedRecursiveSplitter
from src.embedding.transformer_embedder import TransformerEmbedder
from src.database.vector_store import VectorStore

class KnowledgeBaseProcessor:
    def __init__(self):
        self.config = Config()
        self.semantic_chunker = SemanticChunker()
        self.recursive_splitter = EnhancedRecursiveSplitter()
        self.embedder = TransformerEmbedder()
        self.vector_store = VectorStore()
    
    def extract_text_from_pdf(self, pdf_path: str) -> List[Dict]:
        """Extract text from PDF with page-level information"""
        documents = []
        
        with open(pdf_path, 'rb') as file:
            pdf_reader = PyPDF2.PdfReader(file)
            
            for page_num, page in enumerate(pdf_reader.pages):
                text = page.extract_text()
                
                if text.strip():
                    document = {
                        'content': text,
                        'metadata': {
                            'source': pdf_path,
                            'page_number': page_num + 1,
                            'type': 'pdf',
                            'total_pages': len(pdf_reader.pages)
                        }
                    }
                    documents.append(document)
        
        return documents
    
    def process_pdf(self, pdf_path: str, chunking_strategy: str = "semantic"):
        """Process PDF and add to knowledge base"""
        print(f"Processing PDF: {pdf_path}")
        
        # Extract text from PDF
        documents = self.extract_text_from_pdf(pdf_path)
        print(f"Extracted {len(documents)} pages")
        
        # Apply chunking strategy
        if chunking_strategy == "semantic":
            all_chunks = []
            for doc in documents:
                chunks = self.semantic_chunker.semantic_chunking(doc['content'])
                for i, chunk in enumerate(chunks):
                    chunk_doc = {
                        'content': chunk,
                        'metadata': doc['metadata'].copy()
                    }
                    chunk_doc['metadata']['chunk_id'] = f"page_{doc['metadata']['page_number']}_chunk_{i}"
                    all_chunks.append(chunk_doc)
        else:
            all_chunks = self.recursive_splitter.split_documents(documents)
        
        print(f"Created {len(all_chunks)} chunks")
        
        # Generate embeddings
        texts = [chunk['content'] for chunk in all_chunks]
        embeddings = self.embedder.embed_batch(texts)
        
        # Add to vector store
        self.vector_store.add_documents(all_chunks, embeddings.tolist())
        print("Successfully added to knowledge base")
    
    def query_knowledge_base(self, query: str, n_results: int = 5) -> List[Dict]:
        """Query the knowledge base"""
        query_embedding = self.embedder.embed_text(query)
        results = self.vector_store.search(query_embedding[0], n_results)
        return results

# Usage example
if __name__ == "__main__":
    processor = KnowledgeBaseProcessor()
    
    # Process a PDF file
    pdf_path = "sample.pdf"  # Replace with your PDF path
    processor.process_pdf(pdf_path, chunking_strategy="semantic")
    
    # Query the knowledge base
    query = "What is the main topic of the document?"
    results = processor.query_knowledge_base(query)
    
    print(f"Results for query: '{query}'")
    for i, result in enumerate(results):
        print(f"\n--- Result {i+1} ---")
        print(f"Content: {result['content'][:200]}...")
        print(f"Source: {result['metadata']['source']}")
        print(f"Page: {result['metadata']['page_number']}")