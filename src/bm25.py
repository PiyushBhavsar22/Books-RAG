"""
BM25 Retrieval Model Implementation

Implements the Okapi BM25 (BM25) ranking function:
- BM25 scoring formula
- Parameter tuning (k1, b)
- Efficient batch scoring
"""

import math
from collections import defaultdict
from typing import Dict, List, Tuple, Set, Optional
import numpy as np
import logging

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class BM25Model:
    """
    BM25 probabilistic retrieval model implementation.
    
    BM25 formula:
    score(D, Q) = Σ IDF(qi) * (tf(qi, D) * (k1 + 1)) / 
                  (tf(qi, D) + k1 * (1 - b + b * |D| / avgdl))
    
    where:
    - tf(qi, D) = term frequency of qi in document D
    - |D| = document length
    - avgdl = average document length in collection
    - k1 = term frequency saturation parameter (typically 1.2-2.0)
    - b = document length normalization parameter (typically 0.75)
    - IDF(qi) = inverse document frequency
    """
    
    def __init__(self, inverted_index=None, k1: float = 1.2, b: float = 0.75):
        """
        Initialize the BM25 model.
        
        Args:
            inverted_index: Optional pre-built InvertedIndex instance
            k1: Term frequency saturation parameter (default: 1.2)
            b: Document length normalization parameter (default: 0.75)
        """
        self.inverted_index = inverted_index
        self.k1 = k1
        self.b = b
        
        # Collection statistics
        self.num_docs = 0
        self.avg_doc_length = 0.0
        self.doc_lengths = {}
        
        # Precomputed IDF values
        self.idf_cache = {}
    
    def fit(self, documents: Dict[int, Tuple[str, str]], 
            preprocessor) -> 'BM25Model':
        """
        Build the BM25 index from documents.
        
        Args:
            documents: Dictionary mapping doc_id to (title, text)
            preprocessor: TextPreprocessor instance
            
        Returns:
            Self for method chaining
        """
        logger.info("Building BM25 index...")
        
        # Build inverted index first
        if self.inverted_index is None:
            from src.inverted_index import create_inverted_index
            self.inverted_index = create_inverted_index(documents, preprocessor)
        
        # Collect collection statistics
        self.num_docs = self.inverted_index.num_docs
        self.doc_lengths = self.inverted_index.doc_lengths.copy()
        self.avg_doc_length = self.inverted_index.get_avg_document_length()
        
        logger.info(f"BM25 index built: {self.num_docs} documents, "
                   f"avg length: {self.avg_doc_length:.2f}")
        return self
    
    def _calculate_idf(self, term: str) -> float:
        """
        Calculate IDF for a term.
        
        Args:
            term: The search term
            
        Returns:
            IDF value
        """
        if term in self.idf_cache:
            return self.idf_cache[term]
        
        df = self.inverted_index.doc_frequencies.get(term, 0)
        
        if df == 0:
            idf = 0.0
        else:
            # Standard IDF formula
            idf = math.log((self.num_docs - df + 0.5) / (df + 0.5) + 1)
        
        self.idf_cache[term] = idf
        return idf
    
    def _calculate_bm25_score(self, doc_id: int, term: str) -> float:
        """
        Calculate BM25 score for a single term in a single document.
        
        Args:
            doc_id: Document identifier
            term: Search term
            
        Returns:
            BM25 score contribution from this term
        """
        # Get term frequency in document
        tf = self.inverted_index.index.get(term, {}).get(doc_id, 0)
        
        if tf == 0:
            return 0.0
        
        # Get IDF
        idf = self._calculate_idf(term)
        
        # Get document length
        doc_length = self.doc_lengths.get(doc_id, 0)
        
        # BM25 scoring formula
        numerator = tf * (self.k1 + 1)
        denominator = tf + self.k1 * (1 - self.b + self.b * doc_length / self.avg_doc_length)
        
        score = idf * (numerator / denominator)
        
        return score
    
    def search(self, query: str, preprocessor, top_k: int = 10,
              documents: Dict[int, Tuple[str, str]] = None) -> List[Tuple[int, float, str]]:
        """
        Search documents using BM25 scoring.
        
        Args:
            query: Search query string
            preprocessor: TextPreprocessor instance
            top_k: Number of top results to return
            documents: Original documents dictionary (for titles)
            
        Returns:
            List of (doc_id, score, title) tuples sorted by score descending
        """
        if self.inverted_index is None:
            raise ValueError("Model not fitted. Call fit() first.")
        
        # Preprocess query
        query_tokens = preprocessor.preprocess(query)
        
        if not query_tokens:
            logger.warning("Empty query after preprocessing")
            return []
        
        logger.debug(f"Searching for query: {query_tokens}")
        
        # Calculate BM25 scores for all documents
        # We'll optimize by only scoring documents that contain at least one query term
        candidate_docs = set()
        term_postings = {}
        
        for term in set(query_tokens):
            postings = self.inverted_index.index.get(term, {})
            term_postings[term] = postings
            candidate_docs.update(postings.keys())
        
        if not candidate_docs:
            logger.info(f"No documents match query: {query}")
            return []
        
        # Calculate scores for candidate documents
        doc_scores = {}
        
        for doc_id in candidate_docs:
            score = 0.0
            
            for term in query_tokens:
                tf = term_postings.get(term, {}).get(doc_id, 0)
                
                if tf > 0:
                    idf = self._calculate_idf(term)
                    doc_length = self.doc_lengths.get(doc_id, 0)
                    
                    numerator = tf * (self.k1 + 1)
                    denominator = tf + self.k1 * (1 - self.b + 
                                                self.b * doc_length / self.avg_doc_length)
                    
                    score += idf * (numerator / denominator)
            
            if score > 0:
                doc_scores[doc_id] = score
        
        # Sort by score and return top-k
        sorted_results = sorted(doc_scores.items(), key=lambda x: x[1], reverse=True)
        
        results = []
        for doc_id, score in sorted_results[:top_k]:
            if documents:
                title = documents.get(doc_id, (f"Document_{doc_id}", ""))[0]
            else:
                title = f"Document_{doc_id}"
            results.append((doc_id, score, title))
        
        logger.info(f"BM25 search for '{query}': {len(results)} results")
        return results
    
    def batch_search(self, queries: List[str], preprocessor, 
                    top_k: int = 10) -> Dict[str, List[Tuple[int, float, str]]]:
        """
        Perform batch search for multiple queries.
        
        Args:
            queries: List of query strings
            preprocessor: TextPreprocessor instance
            top_k: Number of results per query
            
        Returns:
            Dictionary mapping queries to their results
        """
        results = {}
        
        for query in queries:
            results[query] = self.search(query, preprocessor, top_k)
        
        return results
    
    def explain_score(self, doc_id: int, query: str, 
                     preprocessor) -> Dict:
        """
        Explain the BM25 score for a document given a query.
        
        Args:
            doc_id: Document identifier
            query: Search query
            preprocessor: TextPreprocessor instance
            
        Returns:
            Dictionary containing score breakdown
        """
        query_tokens = preprocessor.preprocess(query)
        
        explanation = {
            'doc_id': doc_id,
            'query': query,
            'query_tokens': query_tokens,
            'doc_length': self.doc_lengths.get(doc_id, 0),
            'avg_doc_length': self.avg_doc_length,
            'k1': self.k1,
            'b': self.b,
            'term_scores': {},
            'total_score': 0.0
        }
        
        total_score = 0.0
        
        for term in set(query_tokens):
            tf = self.inverted_index.index.get(term, {}).get(doc_id, 0)
            idf = self._calculate_idf(term)
            
            if tf > 0:
                doc_length = self.doc_lengths.get(doc_id, 0)
                
                numerator = tf * (self.k1 + 1)
                denominator = tf + self.k1 * (1 - self.b + 
                                            self.b * doc_length / self.avg_doc_length)
                
                term_score = idf * (numerator / denominator)
                total_score += term_score
                
                explanation['term_scores'][term] = {
                    'tf': tf,
                    'idf': idf,
                    'term_score': term_score
                }
        
        explanation['total_score'] = total_score
        
        return explanation
    
    def get_parameters(self) -> Dict:
        """
        Get current BM25 parameters.
        
        Returns:
            Dictionary containing model parameters
        """
        return {
            'k1': self.k1,
            'b': self.b,
            'num_docs': self.num_docs,
            'avg_doc_length': self.avg_doc_length
        }
    
    def set_parameters(self, k1: float = None, b: float = None):
        """
        Update BM25 parameters.
        
        Args:
            k1: New k1 value (optional)
            b: New b value (optional)
        """
        if k1 is not None:
            self.k1 = k1
            self.idf_cache.clear()  # Clear cache as IDF depends on document count
        
        if b is not None:
            self.b = b
        
        logger.info(f"BM25 parameters updated: k1={self.k1}, b={self.b}")


def create_bm25_model(documents: Dict[int, Tuple[str, str]], 
                     preprocessor, inverted_index=None,
                     k1: float = 1.2, b: float = 0.75) -> BM25Model:
    """
    Factory function to create and build a BM25 model.
    
    Args:
        documents: Dictionary mapping doc_id to (title, text)
        preprocessor: TextPreprocessor instance
        inverted_index: Optional pre-built InvertedIndex
        k1: BM25 k1 parameter
        b: BM25 b parameter
        
    Returns:
        Built BM25Model instance
    """
    bm25 = BM25Model(inverted_index, k1=k1, b=b)
    bm25.documents = documents  # Store for result retrieval
    bm25.fit(documents, preprocessor)
    return bm25
