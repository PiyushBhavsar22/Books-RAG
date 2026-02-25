"""
Inverted Index Construction Module

Implements a complete inverted index data structure:
- Index construction from preprocessed documents
- Index serialization and deserialization
- Index statistics and information
"""

import pickle
from collections import defaultdict
from typing import Dict, List, Set, Tuple, Optional
from pathlib import Path
import logging
import math

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class InvertedIndex:
    """
    Inverted index implementation for document retrieval.
    
    Data Structure:
        index: term -> {doc_id: frequency, ...}
        doc_lengths: doc_id -> document length (number of tokens)
        vocabulary: set of all terms in the index
    """
    
    def __init__(self):
        """Initialize an empty inverted index."""
        # term -> {doc_id: frequency}
        self.index = defaultdict(dict)
        
        # doc_id -> document length
        self.doc_lengths = {}
        
        # Set of all unique terms
        self.vocabulary = set()
        
        # Number of documents in the collection
        self.num_docs = 0
        
        # Total number of tokens in the collection
        self.total_tokens = 0
        
        # Document frequencies: term -> number of documents containing term
        self.doc_frequencies = defaultdict(int)
    
    def add_document(self, doc_id: int, tokens: List[str]):
        """
        Add a document to the inverted index.
        
        Args:
            doc_id: Unique document identifier
            tokens: List of preprocessed tokens from the document
        """
        # Count token frequencies for this document
        term_freq = defaultdict(int)
        for token in tokens:
            term_freq[token] += 1
        
        # Update document length
        self.doc_lengths[doc_id] = len(tokens)
        self.total_tokens += len(tokens)
        
        # Update index with term frequencies
        for term, freq in term_freq.items():
            self.index[term][doc_id] = freq
            self.vocabulary.add(term)
            
            # Track document frequency (increment once per document)
            if freq > 0 and doc_id not in self.index[term]:
                self.doc_frequencies[term] += 1
        
        self.num_docs += 1
        logger.debug(f"Added document {doc_id} with {len(tokens)} tokens, "
                    f"{len(term_freq)} unique terms")
    
    def add_batch(self, documents: Dict[int, List[str]]):
        """
        Add multiple documents to the index efficiently.
        
        Args:
            documents: Dictionary mapping doc_id to tokens
        """
        for doc_id, tokens in documents.items():
            self.add_document(doc_id, tokens)
        
        logger.info(f"Indexed {len(documents)} documents. "
                   f"Total vocabulary size: {len(self.vocabulary)}")
    
    def get_postings(self, term: str) -> Dict[int, int]:
        """
        Get postings list for a term.
        
        Args:
            term: The search term
            
        Returns:
            Dictionary mapping doc_id to term frequency
        """
        return self.index.get(term, {})
    
    def get_document_frequency(self, term: str) -> int:
        """
        Get document frequency for a term.
        
        Args:
            term: The search term
            
        Returns:
            Number of documents containing the term
        """
        return self.doc_frequencies.get(term, 0)
    
    def get_inverse_document_frequency(self, term: str) -> float:
        """
        Calculate IDF for a term.
        
        Args:
            term: The search term
            
        Returns:
            IDF value (log(N / df))
        """
        df = self.doc_frequencies.get(term, 0)
        if df == 0:
            return 0.0
        return math.log(self.num_docs / df)
    
    def get_term_frequency(self, term: str, doc_id: int) -> int:
        """
        Get term frequency in a specific document.
        
        Args:
            term: The search term
            doc_id: The document identifier
            
        Returns:
            Term frequency in the document
        """
        return self.index.get(term, {}).get(doc_id, 0)
    
    def get_avg_document_length(self) -> float:
        """
        Get average document length in the collection.
        
        Returns:
            Average number of tokens per document
        """
        if self.num_docs == 0:
            return 0.0
        return self.total_tokens / self.num_docs
    
    def build_from_documents(self, documents: Dict[int, Tuple[str, str]], 
                            preprocessor) -> 'InvertedIndex':
        """
        Build inverted index from raw documents.
        
        Args:
            documents: Dictionary mapping doc_id to (title, text)
            preprocessor: TextPreprocessor instance
            
        Returns:
            Self for method chaining
        """
        index_preprocessor = IndexPreprocessorWrapper(preprocessor)
        
        for doc_id, (title, text) in documents.items():
            tokens = index_preprocessor.preprocess_document(title, text)
            self.add_document(doc_id, tokens)
        
        return self
    
    def save(self, filepath: str):
        """
        Serialize and save the index to a file.
        
        Args:
            filepath: Path to save the pickled index
        """
        filepath = Path(filepath)
        filepath.parent.mkdir(parents=True, exist_ok=True)
        
        # Convert defaultdict to regular dict for pickle compatibility
        save_data = {
            'index': dict(self.index),
            'doc_lengths': self.doc_lengths,
            'vocabulary': list(self.vocabulary),
            'num_docs': self.num_docs,
            'total_tokens': self.total_tokens,
            'doc_frequencies': dict(self.doc_frequencies)
        }
        
        with open(filepath, 'wb') as f:
            pickle.dump(save_data, f)
        
        logger.info(f"Index saved to {filepath}")
    
    def load(self, filepath: str):
        """
        Load a serialized index from file.
        
        Args:
            filepath: Path to the pickled index file
        """
        filepath = Path(filepath)
        
        if not filepath.exists():
            raise FileNotFoundError(f"Index file not found: {filepath}")
        
        with open(filepath, 'rb') as f:
            load_data = pickle.load(f)
        
        self.index = defaultdict(dict, load_data['index'])
        self.doc_lengths = load_data['doc_lengths']
        self.vocabulary = set(load_data['vocabulary'])
        self.num_docs = load_data['num_docs']
        self.total_tokens = load_data['total_tokens']
        self.doc_frequencies = defaultdict(int, load_data['doc_frequencies'])
        
        logger.info(f"Index loaded from {filepath}")
    
    def get_statistics(self) -> Dict:
        """
        Get comprehensive index statistics.
        
        Returns:
            Dictionary containing index statistics
        """
        return {
            'num_documents': self.num_docs,
            'vocabulary_size': len(self.vocabulary),
            'total_tokens': self.total_tokens,
            'avg_doc_length': self.get_avg_document_length(),
            'num_unique_terms': len(self.index),
            'avg_postings_list_length': (
                sum(len(postings) for postings in self.index.values()) / 
                len(self.index) if self.index else 0
            )
        }
    
    def vocabulary_list(self) -> List[str]:
        """
        Get sorted list of vocabulary terms.
        
        Returns:
            Sorted list of all terms in the index
        """
        return sorted(self.vocabulary)


class IndexPreprocessorWrapper:
    """
    Wrapper to handle document preprocessing for indexing.
    """
    
    def __init__(self, preprocessor):
        self.preprocessor = preprocessor
    
    def preprocess_document(self, title: str, text: str) -> List[str]:
        """
        Preprocess document with title boost.
        """
        # Process title and text
        title_tokens = self.preprocessor.preprocess(title)
        body_tokens = self.preprocessor.preprocess(text)
        
        # Boost title tokens (add twice)
        return title_tokens * 2 + body_tokens
    
    def preprocess_query(self, query: str) -> List[str]:
        """
        Preprocess query.
        """
        return self.preprocessor.preprocess(query)


def create_inverted_index(documents: Dict[int, Tuple[str, str]], 
                         preprocessor) -> InvertedIndex:
    """
    Factory function to create and build an inverted index.
    
    Args:
        documents: Dictionary mapping doc_id to (title, text)
        preprocessor: TextPreprocessor instance
        
    Returns:
        Built InvertedIndex instance
    """
    index = InvertedIndex()
    index.build_from_documents(documents, preprocessor)
    return index
