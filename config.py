import os
from dotenv import load_dotenv

load_dotenv()

class Config:
    # Embedding Model
    EMBEDDING_MODEL = "sentence-transformers/all-mpnet-base-v2"
    DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
    
    # Chunking Settings
    CHUNK_SIZE = 1000
    CHUNK_OVERLAP = 200
    SEMANTIC_THRESHOLD = 0.7
    
    # Vector Database
    COLLECTION_NAME = "knowledge_base"
    PERSIST_DIRECTORY = "./vector_store"
    
    # PDF Processing
    MAX_PAGE_LENGTH = 5000