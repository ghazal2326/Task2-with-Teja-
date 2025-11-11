import torch
from sentence_transformers import SentenceTransformer
from typing import List, Union
import numpy as np

class TransformerEmbedder:
    def __init__(self, model_name: str = "sentence-transformers/all-mpnet-base-v2"):
        self.model = SentenceTransformer(model_name)
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model.to(self.device)
    
    def embed_text(self, text: Union[str, List[str]]) -> np.ndarray:
        """Generate embeddings for text"""
        if isinstance(text, str):
            text = [text]
        
        with torch.no_grad():
            embeddings = self.model.encode(
                text, 
                convert_to_tensor=True, 
                device=self.device
            )
        
        return embeddings.cpu().numpy()
    
    def embed_batch(self, texts: List[str], batch_size: int = 32) -> np.ndarray:
        """Generate embeddings in batches"""
        all_embeddings = []
        
        for i in range(0, len(texts), batch_size):
            batch = texts[i:i + batch_size]
            batch_embeddings = self.embed_text(batch)
            all_embeddings.append(batch_embeddings)
        
        return np.vstack(all_embeddings)
    