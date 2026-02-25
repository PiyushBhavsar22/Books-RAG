"""
Structured Data Search Module

Implements search over document metadata and structured fields:
- Field-based filtering and matching
- Boolean query processing
- Field-weighted scoring
"""

from typing import Dict, List, Set, Tuple, Optional
from dataclasses import dataclass
import re
import logging

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


@dataclass
class StructuredQuery:
    """
    Represents a structured query with field-specific terms.
    
    Attributes:
        title_terms: Terms to search in title field
        author_terms: Terms to search in author field
        genre_terms: Terms to search in genre field
        year_range: Tuple of (min_year, max_year) for year filtering
        boolean_and: Whether to use AND (True) or OR (False) logic
    """
    title_terms: List[str]
    author_terms: List[str]
    genre_terms: List[str]
    year_range: Optional[Tuple[int, int]] = None
    boolean_and: bool = True


class StructuredSearch:
    """
    Search engine for structured document metadata.
    
    Supports field-specific queries and boolean operations.
    """
    
    def __init__(self, metadata_df, documents: Dict[int, Tuple[str, str]]):
        """
        Initialize structured search with metadata and documents.
        
        Args:
            metadata_df: DataFrame containing document metadata
            documents: Dictionary mapping doc_id to (title, text)
        """
        self.metadata_df = metadata_df
        self.documents = documents
        
        # Build field indexes for efficient searching
        self.field_index = self._build_field_index()
        
        logger.info(f"Structured search initialized with {len(metadata_df)} documents")
    
    def _build_field_index(self) -> Dict:
        """
        Build indexes over structured fields for efficient retrieval.
        
        Returns:
            Dictionary containing field-specific indexes
        """
        field_index = {
            'title': {},      # term -> set of doc_ids
            'author': {},     # term -> set of doc_ids
            'genre': {},      # term -> set of doc_ids
            'year': {}        # year -> set of doc_ids
        }
        
        for idx, row in self.metadata_df.iterrows():
            doc_id = row.get('id', idx)
            
            # Index title field
            title = str(row.get('title', '')).lower()
            for word in title.split():
                if word not in field_index['title']:
                    field_index['title'][word] = set()
                field_index['title'][word].add(doc_id)
            
            # Index author field
            author = str(row.get('author', '')).lower()
            for word in author.split():
                if word not in field_index['author']:
                    field_index['author'][word] = set()
                field_index['author'][word].add(doc_id)
            
            # Index genre field
            genre = str(row.get('genre', '')).lower()
            for word in genre.split(','):
                word = word.strip()
                if word:
                    if word not in field_index['genre']:
                        field_index['genre'][word] = set()
                    field_index['genre'][word].add(doc_id)
            
            # Index year field
            try:
                year = int(row.get('year', 0))
                if year > 0:
                    if year not in field_index['year']:
                        field_index['year'][year] = set()
                    field_index['year'][year].add(doc_id)
            except (ValueError, TypeError):
                pass
        
        return field_index
    
    def _tokenize_query(self, query: str) -> List[str]:
        """
        Simple query tokenization.
        
        Args:
            query: Raw query string
            
        Returns:
            List of lowercase tokens
        """
        return query.lower().split()
    
    def _search_field(self, field: str, terms: List[str], 
                     and_mode: bool) -> Set[int]:
        """
        Search a specific field with given terms.
        
        Args:
            field: Field to search ('title', 'author', 'genre')
            terms: List of search terms
            and_mode: If True, use AND logic; if False, use OR logic
            
        Returns:
            Set of matching document IDs
        """
        if not terms:
            return set()
        
        # Get candidate sets for each term
        candidate_sets = []
        for term in terms:
            term_lower = term.lower()
            matching_docs = self.field_index.get(field, {}).get(term_lower, set())
            candidate_sets.append(matching_docs)
        
        if not candidate_sets:
            return set()
        
        # Combine based on boolean mode
        if and_mode:
            # AND: intersection of all term sets
            result = candidate_sets[0]
            for candidate_set in candidate_sets[1:]:
                result = result.intersection(candidate_set)
            return result
        else:
            # OR: union of all term sets
            result = set()
            for candidate_set in candidate_sets:
                result = result.union(candidate_set)
            return result
    
    def _apply_year_filter(self, doc_ids: Set[int], 
                          year_range: Tuple[int, int]) -> Set[int]:
        """
        Filter documents by publication year.
        
        Args:
            doc_ids: Set of document IDs to filter
            year_range: Tuple of (min_year, max_year)
            
        Returns:
            Filtered set of document IDs
        """
        min_year, max_year = year_range
        
        filtered_ids = set()
        for idx, row in self.metadata_df.iterrows():
            doc_id = row.get('id', idx)
            if doc_id not in doc_ids:
                continue
            
            try:
                year = int(row.get('year', 0))
                if min_year <= year <= max_year:
                    filtered_ids.add(doc_id)
            except (ValueError, TypeError):
                pass
        
        return filtered_ids
    
    def search(self, query: str, field_weights: Dict[str, float] = None,
              year_range: Tuple[int, int] = None,
              and_mode: bool = True, top_k: int = 10) -> List[Tuple[int, float, str]]:
        """
        Perform structured search over document metadata.
        
        Args:
            query: Search query string
            field_weights: Dictionary mapping fields to scoring weights
            year_range: Optional (min_year, max_year) filter
            and_mode: If True, use AND logic between terms; if False, use OR
            top_k: Number of top results to return
            
        Returns:
            List of (doc_id, score, title) tuples, sorted by score descending
        """
        # Default field weights
        if field_weights is None:
            field_weights = {'title': 2.0, 'author': 1.5, 'genre': 1.0}
        
        # Tokenize query
        tokens = self._tokenize_query(query)
        
        # Search each field
        field_results = {}
        for field, weight in field_weights.items():
            matches = self._search_field(field, tokens, and_mode)
            field_results[field] = (matches, weight)
        
        # Combine results with scoring
        doc_scores = defaultdict(float)
        
        for field, (matches, weight) in field_results.items():
            for doc_id in matches:
                # Score = weight * (number of matched terms / total terms)
                # This rewards documents that match more query terms
                field_match_count = sum(
                    1 for token in tokens 
                    if doc_id in self.field_index.get(field, {}).get(token.lower(), set())
                )
                field_score = (field_match_count / len(tokens)) * weight
                doc_scores[doc_id] += field_score
        
        # Apply year filter if specified
        if year_range is not None:
            filtered_ids = self._apply_year_filter(set(doc_scores.keys()), year_range)
            doc_scores = {doc_id: score for doc_id, score in doc_scores.items() 
                         if doc_id in filtered_ids}
        
        # Sort by score and return top-k results
        sorted_results = sorted(doc_scores.items(), key=lambda x: x[1], reverse=True)
        
        results = []
        for doc_id, score in sorted_results[:top_k]:
            title = self.documents.get(doc_id, (f"Document_{doc_id}", ""))[0]
            results.append((doc_id, score, title))
        
        logger.info(f"Structured search for '{query}': {len(results)} results")
        return results
    
    def parse_structured_query(self, query_string: str) -> StructuredQuery:
        """
        Parse a structured query string into components.
        
        Args:
            query_string: Query string with field prefixes (e.g., "title:war author:orwell")
            
        Returns:
            StructuredQuery object
        """
        title_terms = []
        author_terms = []
        genre_terms = []
        year_range = None
        
        # Pattern to match field:term pairs
        pattern = r'(\w+):("([^"]+)"|(\S+))'
        matches = re.findall(pattern, query_string)
        
        # Pattern to extract year range
        year_pattern = r'year\[(\d+)-(\d+)\]'
        year_matches = re.findall(year_pattern, query_string)
        
        if year_matches:
            year_range = (int(year_matches[0][0]), int(year_matches[0][1]))
        
        for field, _, quoted, unquoted in matches:
            term = quoted if quoted else unquoted
            
            if field.lower() == 'title':
                title_terms.append(term)
            elif field.lower() == 'author':
                author_terms.append(term)
            elif field.lower() == 'genre':
                genre_terms.append(term)
        
        # Extract remaining terms as general search terms
        remaining_query = re.sub(pattern, '', query_string)
        remaining_query = re.sub(year_pattern, '', remaining_query)
        general_terms = remaining_query.strip().split()
        
        return StructuredQuery(
            title_terms=title_terms + general_terms,
            author_terms=author_terms,
            genre_terms=genre_terms,
            year_range=year_range
        )
    
    def structured_search(self, structured_query: StructuredQuery, 
                         top_k: int = 10) -> List[Tuple[int, float, str]]:
        """
        Execute a structured query with explicit field specifications.
        
        Args:
            structured_query: Parsed StructuredQuery object
            top_k: Number of results to return
            
        Returns:
            List of (doc_id, score, title) tuples
        """
        # Default weights
        field_weights = {'title': 2.0, 'author': 1.5, 'genre': 1.0}
        
        # Search each field
        doc_scores = defaultdict(float)
        
        for field, terms, weight in [
            ('title', structured_query.title_terms, field_weights['title']),
            ('author', structured_query.author_terms, field_weights['author']),
            ('genre', structured_query.genre_terms, field_weights['genre'])
        ]:
            matches = self._search_field(field, terms, structured_query.boolean_and)
            
            for doc_id in matches:
                doc_scores[doc_id] += weight
        
        # Apply year filter
        if structured_query.year_range:
            filtered_ids = self._apply_year_filter(
                set(doc_scores.keys()), 
                structured_query.year_range
            )
            doc_scores = {doc_id: score for doc_id, score in doc_scores.items() 
                         if doc_id in filtered_ids}
        
        # Sort and return top-k
        sorted_results = sorted(doc_scores.items(), key=lambda x: x[1], reverse=True)
        
        results = []
        for doc_id, score in sorted_results[:top_k]:
            title = self.documents.get(doc_id, (f"Document_{doc_id}", ""))[0]
            results.append((doc_id, score, title))
        
        return results


# Import required for defaultdict
from collections import defaultdict
