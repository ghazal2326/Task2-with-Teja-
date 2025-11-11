import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
from sentence_transformers import SentenceTransformer
from typing import List, Dict, Any
import torch

class SemanticChunker:
    def __init__(self, model_name: str = "sentence-transformers/all-mpnet-base-v2"):
        self.model = SentenceTransformer(model_name)
        self.similarity_threshold = 0.7
    
    def calculate_similarity(self, text1: str, text2: str) -> float:
        """Calculate semantic similarity between two texts"""
        embeddings = self.model.encode([text1, text2])
        similarity = cosine_similarity(
            [embeddings[0]], 
            [embeddings[1]]
        )[0][0]
        return similarity
    
    def semantic_chunking(self, text: str, min_chunk_size: int = 100, max_chunk_size: int = 1000) -> List[str]:
        """Split text based on semantic boundaries"""
        sentences = text.split('. ')
        chunks = []
        current_chunk = ""
        
        for i, sentence in enumerate(sentences):
            sentence = sentence.strip()
            if not sentence:
                continue
                
            if not current_chunk:
                current_chunk = sentence + ". "
                continue
            
            # Calculate similarity with previous sentence
            if len(current_chunk) > 50:  # Ensure we have enough context
                prev_sentences = '. '.join(current_chunk.split('. ')[-2:])
                similarity = self.calculate_similarity(prev_sentences, sentence)
                
                # Break chunk if similarity is low
                if similarity < self.similarity_threshold and len(current_chunk) >= min_chunk_size:
                    chunks.append(current_chunk.strip())
                    current_chunk = sentence + ". "
                else:
                    current_chunk += sentence + ". "
            else:
                current_chunk += sentence + ". "
            
            # Force break if chunk gets too large
            if len(current_chunk) >= max_chunk_size:
                chunks.append(current_chunk.strip())
                current_chunk = ""
        
        if current_chunk:
            chunks.append(current_chunk.strip())
            
        return chunks