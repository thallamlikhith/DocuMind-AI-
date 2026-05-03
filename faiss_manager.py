"""
FAISS Index Manager
Handles creation, loading, and saving of FAISS indices with robust error handling.
"""

import os
import logging
import numpy as np
import faiss
from pathlib import Path
from typing import Tuple, Optional

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


class FAISSIndexManager:
    """
    Manages FAISS index creation, loading, and persistence.
    Handles missing index scenarios gracefully.
    """
    
    def __init__(self, index_dir: str = "faiss-store", embedding_dim: int = 384):
        """
        Initialize FAISS Index Manager.
        
        Args:
            index_dir: Directory to store FAISS index files
            embedding_dim: Dimension of embeddings (default 384 for sentence-transformers)
        """
        self.index_dir = Path(index_dir)
        self.embedding_dim = embedding_dim
        self.index_path = self.index_dir / "faiss.index"
        self.metadata_path = self.index_dir / "metadata.pkl"
        self.index = None
        self.metadata = {}
        
        # Create directory if it doesn't exist
        self._ensure_index_dir_exists()
    
    def _ensure_index_dir_exists(self) -> None:
        """Create index directory if it doesn't exist."""
        try:
            self.index_dir.mkdir(parents=True, exist_ok=True)
            logger.info(f"✓ Index directory ensured: {self.index_dir}")
        except Exception as e:
            logger.error(f"✗ Failed to create index directory: {e}")
            raise
    
    def load_or_create_index(self) -> Tuple[faiss.IndexFlatL2, dict]:
        """
        Load existing FAISS index or create a new one if it doesn't exist.
        
        Returns:
            Tuple of (FAISS index, metadata dictionary)
        """
        if self.index_path.exists():
            return self._load_index()
        else:
            return self._create_new_index()
    
    def _load_index(self) -> Tuple[faiss.IndexFlatL2, dict]:
        """Load existing FAISS index from disk."""
        try:
            logger.info(f"📂 Loading FAISS index from: {self.index_path}")
            self.index = faiss.read_index(str(self.index_path))
            
            # Load metadata if exists
            if self.metadata_path.exists():
                import pickle
                with open(self.metadata_path, 'rb') as f:
                    self.metadata = pickle.load(f)
                logger.info(f"✓ Index loaded successfully. Contains {self.index.ntotal} vectors")
                logger.info(f"✓ Metadata loaded: {len(self.metadata)} documents")
            else:
                logger.warning("⚠ Index loaded but metadata not found")
            
            return self.index, self.metadata
        
        except Exception as e:
            logger.error(f"✗ Failed to load index: {e}")
            logger.info("Creating new index instead...")
            return self._create_new_index()
    
    def _create_new_index(self) -> Tuple[faiss.IndexFlatL2, dict]:
        """Create a new FAISS index."""
        try:
            logger.info(f"🆕 Creating new FAISS index (dimension: {self.embedding_dim})")
            self.index = faiss.IndexFlatL2(self.embedding_dim)
            self.metadata = {}
            
            logger.info("✓ New index created successfully")
            return self.index, self.metadata
        
        except Exception as e:
            logger.error(f"✗ Failed to create new index: {e}")
            raise
    
    def add_embeddings(self, embeddings: np.ndarray, metadata: list) -> None:
        """
        Add embeddings to the index.
        
        Args:
            embeddings: NumPy array of shape (n_samples, embedding_dim)
            metadata: List of metadata (document names, text snippets, etc.)
        """
        try:
            if embeddings.shape[1] != self.embedding_dim:
                raise ValueError(
                    f"Embedding dimension mismatch. Expected {self.embedding_dim}, "
                    f"got {embeddings.shape[1]}"
                )
            
            # Convert to float32 if necessary
            embeddings = np.asarray(embeddings, dtype=np.float32)
            
            # Get current index size
            current_size = self.index.ntotal
            
            # Add embeddings to index
            self.index.add(embeddings)
            
            # Store metadata
            for i, meta in enumerate(metadata):
                self.metadata[current_size + i] = meta
            
            logger.info(f"✓ Added {len(embeddings)} embeddings to index")
            logger.info(f"📊 Index now contains {self.index.ntotal} total vectors")
        
        except Exception as e:
            logger.error(f"✗ Failed to add embeddings: {e}")
            raise
    
    def search(self, query_embedding: np.ndarray, k: int = 5) -> Tuple[list, list]:
        """
        Search the index for similar embeddings.
        
        Args:
            query_embedding: Query embedding (1D array)
            k: Number of nearest neighbors to return
        
        Returns:
            Tuple of (distances, metadata list)
        """
        try:
            if self.index.ntotal == 0:
                logger.warning("⚠ Index is empty, no results to return")
                return [], []
            
            # Reshape query to (1, embedding_dim)
            query_embedding = np.asarray(query_embedding, dtype=np.float32).reshape(1, -1)
            
            # Search index
            distances, indices = self.index.search(query_embedding, min(k, self.index.ntotal))
            
            # Get metadata for results
            results = []
            for idx in indices[0]:
                if idx in self.metadata:
                    results.append(self.metadata[idx])
                else:
                    results.append(f"Vector {idx}")
            
            return distances[0].tolist(), results
        
        except Exception as e:
            logger.error(f"✗ Search failed: {e}")
            raise
    
    def save_index(self) -> None:
        """Save FAISS index and metadata to disk."""
        try:
            if self.index is None:
                logger.warning("⚠ No index to save")
                return
            
            # Save index
            faiss.write_index(self.index, str(self.index_path))
            logger.info(f"✓ FAISS index saved to: {self.index_path}")
            
            # Save metadata
            import pickle
            with open(self.metadata_path, 'wb') as f:
                pickle.dump(self.metadata, f)
            logger.info(f"✓ Metadata saved to: {self.metadata_path}")
        
        except Exception as e:
            logger.error(f"✗ Failed to save index: {e}")
            raise
    
    def clear_index(self) -> None:
        """Clear and reset the index."""
        try:
            self.index = faiss.IndexFlatL2(self.embedding_dim)
            self.metadata = {}
            logger.info("✓ Index cleared")
        except Exception as e:
            logger.error(f"✗ Failed to clear index: {e}")
            raise
    
    def get_index_info(self) -> dict:
        """Get information about the current index."""
        return {
            "index_path": str(self.index_path),
            "exists": self.index_path.exists(),
            "total_vectors": self.index.ntotal if self.index else 0,
            "embedding_dimension": self.embedding_dim,
            "metadata_count": len(self.metadata)
        }
