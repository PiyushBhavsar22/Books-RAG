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
    """
    
    def __init__(self):
        """Initialize an empty inverted index."""
        self.index = defaultdict(dict)  # term -> {doc_id: frequency}
        self.doc_lengths = {}
        self.vocabulary = set()
        self.num_docs = 0
        self.total_tokens = 0
        self.doc_frequencies = defaultdict(int)
    
    def add_document(self, doc_id: int, tokens: List[str]):
        """Add a document to the inverted index."""
        term_freq = defaultdict(int)
        for token in tokens:
            term_freq[token] += 1
        
        self.doc_lengths[doc_id] = len(tokens)
        self.total_tokens += len(tokens)
        
        for term, freq in term_freq.items():
            self.index[term][doc_id] = freq
            self.vocabulary.add(term)
            self.doc_frequencies[term] += 1
        
        self.num_docs += 1
    
    def add_batch(self, documents: Dict[int, List[str]]):
        """Add multiple documents to the index efficiently."""
        for doc_id, tokens in documents.items():
            self.add_document(doc_id, tokens)
        
        logger.info(f"Indexed {len(documents)} documents. "
                   f"Total vocabulary size: {len(self.vocabulary)}")
    
    def get_postings(self, term: str) -> Dict[int, int]:
        """Get postings list for a term."""
        return self.index.get(term, {})
    
    def get_document_frequency(self, term: str) -> int:
        """Get document frequency for a term."""
        return self.doc_frequencies.get(term, 0)
    
    def get_inverse_document_frequency(self, term: str) -> float:
        """Calculate IDF for a term."""
        df = self.doc_frequencies.get(term, 0)
        if df == 0:
            return 0.0
        return math.log(self.num_docs / df)
    
    def get_term_frequency(self, term: str, doc_id: int) -> int:
        """Get term frequency in a specific document."""
        return self.index.get(term, {}).get(doc_id, 0)
    
    def get_avg_document_length(self) -> float:
        """Get average document length in the collection."""
        if self.num_docs == 0:
            return 0.0
        return self.total_tokens / self.num_docs
    
    def build_from_documents(self, documents: Dict[int, Tuple[str, str]], 
                            preprocessor) -> 'InvertedIndex':
        """
        Build inverted index from raw documents.
        """
        for doc_id, (title, text) in documents.items():
            # Process title and text with preprocessor
            title_tokens = preprocessor.preprocess(title)
            body_tokens = preprocessor.preprocess(text)
            
            # Boost title tokens (add twice)
            tokens = title_tokens * 2 + body_tokens
            
            self.add_document(doc_id, tokens)
        
        return self
    
    def save(self, filepath: str):
        """Serialize and save the index to a file."""
        filepath = Path(filepath)
        filepath.parent.mkdir(parents=True, exist_ok=True)
        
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
        """Load a serialized index from file."""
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
        """Get comprehensive index statistics."""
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
        """Get sorted list of vocabulary terms."""
        return sorted(self.vocabulary)


def create_inverted_index(documents: Dict[int, Tuple[str, str]], 
                         preprocessor) -> InvertedIndex:
    """
    Factory function to create and build an inverted index.
    """
    index = InvertedIndex()
    index.build_from_documents(documents, preprocessor)
    return index
