"""
Vector Space Model (VSM) Implementation

Implements TF-IDF based retrieval using the Vector Space Model:
- TF-IDF weight calculation
- Document and query vectorization
- Cosine similarity ranking
"""

import numpy as np
from collections import defaultdict
from typing import Dict, List, Tuple, Set, Optional
from pathlib import Path
import logging
import math

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class VectorSpaceModel:
    """
    Vector Space Model implementation for document retrieval.
    
    Uses TF-IDF weighting and cosine similarity for ranking.
    """
    
    def __init__(self, inverted_index=None):
        """
        Initialize the VSM model.
        
        Args:
            inverted_index: Optional pre-built InvertedIndex instance
        """
        self.inverted_index = inverted_index
        
        # Vocabulary and indexing
        self.vocabulary = []  # Sorted list of terms
        self.vocabulary_dict = {}  # term -> index mapping
        
        # TF-IDF matrices
        self.doc_vectors = None  # (num_docs x vocab_size) matrix
        self.doc_ids = []  # List of document IDs
        
        # Precomputed norms
        self.doc_norms = None  # Norm of each document vector
    
    def fit(self, documents: Dict[int, Tuple[str, str]], 
            preprocessor) -> 'VectorSpaceModel':
        """
        Build the VSM index from documents.
        
        Args:
            documents: Dictionary mapping doc_id to (title, text)
            preprocessor: TextPreprocessor instance
            
        Returns:
            Self for method chaining
        """
        logger.info("Building Vector Space Model index...")
        
        # Build inverted index first
        if self.inverted_index is None:
            from src.inverted_index import create_inverted_index
            self.inverted_index = create_inverted_index(documents, preprocessor)
        
        # Get vocabulary
        self.vocabulary = sorted(self.inverted_index.vocabulary)
        self.vocabulary_dict = {term: idx for idx, term in enumerate(self.vocabulary)}
        
        # Get document IDs
        self.doc_ids = sorted(documents.keys())
        num_docs = len(self.doc_ids)
        vocab_size = len(self.vocabulary)
        
        # Build document vectors using TF-IDF
        logger.info(f"Building TF-IDF vectors for {num_docs} documents, "
                   f"vocabulary size: {vocab_size}")
        
        self.doc_vectors = np.zeros((num_docs, vocab_size), dtype=np.float32)
        
        for doc_idx, doc_id in enumerate(self.doc_ids):
            # Get document length for normalization
            doc_length = self.inverted_index.doc_lengths.get(doc_id, 1)
            
            # Build tf-idf vector for this document
            for term, postings in self.inverted_index.index.items():
                if doc_id in postings:
                    tf = postings[doc_id]  # Term frequency
                    idf = self.inverted_index.get_inverse_document_frequency(term)
                    
                    # TF-IDF weight (using log normalization)
                    tf_idf = (1 + math.log(tf)) * idf if tf > 0 else 0
                    
                    # Store in matrix
                    term_idx = self.vocabulary_dict[term]
                    self.doc_vectors[doc_idx, term_idx] = tf_idf
        
        # Compute document norms for cosine similarity
        self.doc_norms = np.linalg.norm(self.doc_vectors, axis=1, ord=2)
        
        logger.info("Vector Space Model index built successfully")
        return self
    
    def _vectorize_query(self, query: str, preprocessor) -> np.ndarray:
        """
        Convert a query string to a TF-IDF vector.
        
        Args:
            query: Query string
            preprocessor: TextPreprocessor instance
            
        Returns:
            Query vector as numpy array
        """
        # Preprocess query
        query_tokens = preprocessor.preprocess(query)
        
        # Count term frequencies in query
        query_tf = defaultdict(int)
        for token in query_tokens:
            query_tf[token] += 1
        
        # Build query vector
        query_vector = np.zeros(len(self.vocabulary), dtype=np.float32)
        
        for term, tf in query_tf.items():
            if term in self.vocabulary_dict:
                term_idx = self.vocabulary_dict[term]
                idf = self.inverted_index.get_inverse_document_frequency(term)
                tf_idf = (1 + math.log(tf)) * idf
                query_vector[term_idx] = tf_idf
        
        return query_vector
    
    def search(self, query: str, preprocessor, top_k: int = 10) -> List[Tuple[int, float, str]]:
        """
        Search documents using cosine similarity in the vector space.
        
        Args:
            query: Search query string
            preprocessor: TextPreprocessor instance
            top_k: Number of top results to return
            
        Returns:
            List of (doc_id, score, title) tuples sorted by score descending
        """
        if self.doc_vectors is None:
            raise ValueError("Model not fitted. Call fit() first.")
        
        # Vectorize query
        query_vector = self._vectorize_query(query, preprocessor)
        
        # Compute cosine similarity
        query_norm = np.linalg.norm(query_vector, ord=2)
        
        if query_norm == 0:
            logger.warning("Query vector is zero (no matching terms in vocabulary)")
            return []
        
        # Calculate similarities: (doc_vectors . query) / (||doc|| * ||query||)
        similarities = np.dot(self.doc_vectors, query_vector) / (
            self.doc_norms * query_norm
        )
        
        # Get top-k results
        top_indices = np.argsort(similarities)[::-1][:top_k]
        
        results = []
        for idx in top_indices:
            if similarities[idx] > 0:  # Only include positive similarities
                doc_id = self.doc_ids[idx]
                score = float(similarities[idx])
                title = self.documents.get(doc_id, (f"Document_{doc_id}", ""))[0]
                results.append((doc_id, score, title))
        
        logger.info(f"VSM search for '{query}': {len(results)} results")
        return results
    
    def get_document_vector(self, doc_id: int) -> Optional[np.ndarray]:
        """
        Get the TF-IDF vector for a specific document.
        
        Args:
            doc_id: Document identifier
            
        Returns:
            Document vector or None if not found
        """
        if doc_id in self.doc_ids:
            doc_idx = self.doc_ids.index(doc_id)
            return self.doc_vectors[doc_idx]
        return None
    
    def get_similar_documents(self, doc_id: int, top_k: int = 5) -> List[Tuple[int, float]]:
        """
        Find documents similar to a given document.
        
        Args:
            doc_id: Source document ID
            top_k: Number of similar documents to find
            
        Returns:
            List of (doc_id, similarity) tuples
        """
        doc_vector = self.get_document_vector(doc_id)
        
        if doc_vector is None:
            return []
        
        # Compute cosine similarity with all documents
        doc_norm = np.linalg.norm(doc_vector)
        if doc_norm == 0:
            return []
        
        similarities = np.dot(self.doc_vectors, doc_vector) / (
            self.doc_norms * doc_norm
        )
        
        # Exclude the query document and get top-k
        results = []
        for idx, sim in enumerate(similarities):
            if self.doc_ids[idx] != doc_id and sim > 0:
                results.append((self.doc_ids[idx], float(sim)))
        
        results.sort(key=lambda x: x[1], reverse=True)
        return results[:top_k]
    
    def save(self, filepath: str, documents: Dict[int, Tuple[str, str]]):
        """
        Save the VSM model to disk.
        
        Args:
            filepath: Path to save the model
            documents: Original documents dictionary (for titles)
        """
        filepath = Path(filepath)
        filepath.parent.mkdir(parents=True, exist_ok=True)
        
        np.save(filepath.with_suffix('.npy'), self.doc_vectors)
        
        metadata = {
            'vocabulary': self.vocabulary,
            'vocabulary_dict': self.vocabulary_dict,
            'doc_ids': self.doc_ids,
            'doc_norms': self.doc_norms
        }
        
        with open(filepath.with_suffix('.metadata.pkl'), 'wb') as f:
            import pickle
            pickle.dump(metadata, f)
        
        logger.info(f"VSM model saved to {filepath}")
    
    def load(self, filepath: str):
        """
        Load a VSM model from disk.
        
        Args:
            filepath: Path to the saved model
        """
        filepath = Path(filepath)
        
        self.doc_vectors = np.load(filepath.with_suffix('.npy'))
        
        with open(filepath.with_suffix('.metadata.pkl'), 'rb') as f:
            import pickle
            metadata = pickle.load(f)
        
        self.vocabulary = metadata['vocabulary']
        self.vocabulary_dict = metadata['vocabulary_dict']
        self.doc_ids = metadata['doc_ids']
        self.doc_norms = metadata['doc_norms']
        
        logger.info(f"VSM model loaded from {filepath}")
    
    def get_statistics(self) -> Dict:
        """
        Get VSM model statistics.
        
        Returns:
            Dictionary containing model statistics
        """
        return {
            'num_documents': len(self.doc_ids),
            'vocabulary_size': len(self.vocabulary),
            'vector_dimensions': self.doc_vectors.shape[1] if self.doc_vectors is not None else 0,
            'avg_vector_sparsity': float(np.mean(self.doc_vectors == 0)) if self.doc_vectors is not None else 0
        }


def create_vsm_model(documents: Dict[int, Tuple[str, str]], 
                    preprocessor, inverted_index=None) -> VectorSpaceModel:
    """
    Factory function to create and build a VSM model.
    
    Args:
        documents: Dictionary mapping doc_id to (title, text)
        preprocessor: TextPreprocessor instance
        inverted_index: Optional pre-built InvertedIndex
        
    Returns:
        Built VectorSpaceModel instance
    """
    vsm = VectorSpaceModel(inverted_index)
    vsm.documents = documents  # Store for result retrieval
    vsm.fit(documents, preprocessor)
    return vsm
