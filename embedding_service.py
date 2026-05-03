"""
Embedding Service
Generates embeddings for text using HuggingFace sentence-transformers.
"""

import logging
import numpy as np
from typing import List, Union
from pathlib import Path

logger = logging.getLogger(__name__)


class EmbeddingService:
    """
    Generates embeddings using sentence-transformers or OpenAI API.
    Supports caching of embeddings.
    """
    
    def __init__(self, model: str = "sentence-transformers/all-MiniLM-L6-v2", use_openai: bool = False):
        """
        Initialize Embedding Service.
        
        Args:
            model: Model name for sentence-transformers (or "openai" for OpenAI API)
            use_openai: Whether to use OpenAI API instead of sentence-transformers
        """
        self.model_name = model
        self.use_openai = use_openai
        self.model = None
        self.embedding_dim = None
        
        if use_openai:
            self._init_openai()
        else:
            self._init_sentence_transformer()
    
    def _init_sentence_transformer(self) -> None:
        """Initialize sentence-transformers model."""
        try:
            from sentence_transformers import SentenceTransformer
            
            logger.info(f"🔄 Loading embedding model: {self.model_name}")
            self.model = SentenceTransformer(self.model_name)
            self.embedding_dim = self.model.get_sentence_embedding_dimension()
            logger.info(f"✓ Model loaded. Embedding dimension: {self.embedding_dim}")
        
        except ImportError:
            logger.error(
                "✗ sentence-transformers not installed. "
                "Install with: pip install sentence-transformers"
            )
            raise
        except Exception as e:
            logger.error(f"✗ Failed to load embedding model: {e}")
            raise
    
    def _init_openai(self) -> None:
        """Initialize OpenAI embedding API."""
        try:
            import os
            api_key = os.getenv('OPENAI_API_KEY')
            
            if not api_key:
                logger.error("✗ OPENAI_API_KEY environment variable not set")
                raise ValueError("OPENAI_API_KEY not configured")
            
            logger.info("🔄 Using OpenAI Embeddings API")
            self.embedding_dim = 1536  # OpenAI text-embedding-3-small dimension
            logger.info(f"✓ OpenAI API ready. Embedding dimension: {self.embedding_dim}")
        
        except ImportError:
            logger.error(
                "✗ openai not installed. "
                "Install with: pip install openai"
            )
            raise
        except Exception as e:
            logger.error(f"✗ Failed to initialize OpenAI: {e}")
            raise
    
    def embed_text(self, text: Union[str, List[str]]) -> np.ndarray:
        """
        Generate embeddings for text.
        
        Args:
            text: Single text string or list of text strings
        
        Returns:
            NumPy array of embeddings (shape: (n, embedding_dim))
        """
        try:
            # Convert single string to list
            if isinstance(text, str):
                text = [text]
            
            if self.use_openai:
                embeddings = self._embed_openai(text)
            else:
                embeddings = self._embed_sentence_transformer(text)
            
            return np.asarray(embeddings, dtype=np.float32)
        
        except Exception as e:
            logger.error(f"✗ Embedding generation failed: {e}")
            raise
    
    def _embed_sentence_transformer(self, texts: List[str]) -> np.ndarray:
        """Generate embeddings using sentence-transformers."""
        try:
            logger.info(f"🔄 Generating embeddings for {len(texts)} texts...")
            embeddings = self.model.encode(texts, convert_to_numpy=True, show_progress_bar=True)
            logger.info(f"✓ Generated {len(embeddings)} embeddings")
            return embeddings
        except Exception as e:
            logger.error(f"✗ Sentence-transformer embedding failed: {e}")
            raise
    
    def _embed_openai(self, texts: List[str]) -> List[List[float]]:
        """Generate embeddings using OpenAI API."""
        try:
            from openai import OpenAI
            
            client = OpenAI()
            logger.info(f"🔄 Requesting embeddings from OpenAI for {len(texts)} texts...")
            
            response = client.embeddings.create(
                input=texts,
                model="text-embedding-3-small"
            )
            
            embeddings = [item.embedding for item in response.data]
            logger.info(f"✓ Received {len(embeddings)} embeddings from OpenAI")
            return embeddings
        
        except Exception as e:
            logger.error(f"✗ OpenAI embedding failed: {e}")
            raise
    
    def get_embedding_dimension(self) -> int:
        """Get the dimension of embeddings."""
        return self.embedding_dim
    
    def save_embeddings_cache(self, cache_path: str, embeddings_dict: dict) -> None:
        """Save embeddings cache to disk."""
        try:
            import pickle
            
            cache_path = Path(cache_path)
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            
            with open(cache_path, 'wb') as f:
                pickle.dump(embeddings_dict, f)
            
            logger.info(f"✓ Embeddings cache saved to: {cache_path}")
        except Exception as e:
            logger.error(f"✗ Failed to save embeddings cache: {e}")
            raise
    
    def load_embeddings_cache(self, cache_path: str) -> dict:
        """Load embeddings cache from disk."""
        try:
            import pickle
            
            cache_path = Path(cache_path)
            if not cache_path.exists():
                logger.warning(f"⚠ Cache file not found: {cache_path}")
                return {}
            
            with open(cache_path, 'rb') as f:
                embeddings_dict = pickle.load(f)
            
            logger.info(f"✓ Embeddings cache loaded: {len(embeddings_dict)} entries")
            return embeddings_dict
        except Exception as e:
            logger.error(f"✗ Failed to load embeddings cache: {e}")
            return {}
