"""
Text Preprocessing Module

Provides comprehensive text preprocessing capabilities:
- Tokenization using NLTK and spaCy
- Stopword removal
- Stemming and Lemmatization
- Text cleaning and normalization
"""

import re
import nltk
from nltk.tokenize import word_tokenize
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer, WordNetLemmatizer
import spacy
from typing import List, Set, Dict, Tuple, Optional
import logging

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Download required NLTK data
try:
    nltk.data.find('tokenizers/punkt')
except LookupError:
    nltk.download('punkt', quiet=True)

try:
    nltk.data.find('corpora/stopwords')
except LookupError:
    nltk.download('stopwords', quiet=True)

try:
    nltk.data.find('corpora/wordnet')
except LookupError:
    nltk.download('wordnet', quiet=True)


class TextPreprocessor:
    """
    Comprehensive text preprocessing pipeline.
    """
    
    def __init__(self, use_stemming: bool = False, use_lemmatization: bool = True):
        """
        Initialize the text preprocessor.
        
        Args:
            use_stemming: Whether to apply Porter stemming
            use_lemmatization: Whether to apply lemmatization (using spaCy)
        """
        self.use_stemming = use_stemming
        self.use_lemmatization = use_lemmatization
        
        # Initialize NLTK components
        self.stop_words = set(stopwords.words('english'))
        self.stemmer = PorterStemmer()
        
        # Initialize spaCy model
        try:
            self.nlp = spacy.load("en_core_web_sm")
            logger.info("spaCy model loaded successfully")
        except OSError:
            logger.warning("spaCy model not found. Run: python -m spacy download en_core_web_sm")
            self.nlp = None
        
    def clean_text(self, text: str) -> str:
        """
        Clean raw text by removing special characters and normalizing whitespace.
        
        Args:
            text: Raw input text
            
        Returns:
            Cleaned text string
        """
        # Convert to lowercase
        text = text.lower()
        
        # Remove special characters and digits (keep only letters and spaces)
        text = re.sub(r'[^a-z\s]', ' ', text)
        
        # Remove extra whitespace
        text = re.sub(r'\s+', ' ', text).strip()
        
        return text
    
    def tokenize_nltk(self, text: str) -> List[str]:
        """
        Tokenize text using NLTK's word_tokenize.
        
        Args:
            text: Input text
            
        Returns:
            List of tokens
        """
        return word_tokenize(text)
    
    def tokenize_spacy(self, text: str) -> List[str]:
        """
        Tokenize text using spaCy.
        
        Args:
            text: Input text
            
        Returns:
            List of tokens or empty list if spaCy unavailable
        """
        if self.nlp is None:
            logger.warning("spaCy not available, falling back to NLTK tokenization")
            return self.tokenize_nltk(text)
        
        doc = self.nlp(text)
        return [token.text for token in doc]
    
    def remove_stopwords(self, tokens: List[str]) -> List[str]:
        """
        Remove stopwords from token list.
        
        Args:
            tokens: List of tokens
            
        Returns:
            Filtered token list without stopwords
        """
        return [token for token in tokens if token not in self.stop_words and len(token) > 1]
    
    def apply_stemming(self, tokens: List[str]) -> List[str]:
        """
        Apply Porter stemming to tokens.
        
        Args:
            tokens: List of tokens
            
        Returns:
            Stemmed tokens
        """
        return [self.stemmer.stem(token) for token in tokens]
    
    def apply_lemmatization(self, tokens: List[str]) -> List[str]:
        """
        Apply lemmatization to tokens using spaCy.
        
        Args:
            tokens: List of tokens
            
        Returns:
            Lemmatized tokens
        """
        if self.nlp is None:
            logger.warning("spaCy not available, skipping lemmatization")
            return tokens
        
        # Join tokens, process with spaCy, extract lemmas
        text = ' '.join(tokens)
        doc = self.nlp(text)
        
        return [token.lemma_ for token in doc]
    
    def preprocess(self, text: str) -> List[str]:
        """
        Complete preprocessing pipeline.
        
        Args:
            text: Raw input text
            
        Returns:
            Preprocessed tokens ready for indexing
        """
        # Step 1: Clean text
        cleaned = self.clean_text(text)
        
        # Step 2: Tokenize
        tokens = self.tokenize_nltk(cleaned)
        
        # Step 3: Remove stopwords
        tokens = self.remove_stopwords(tokens)
        
        # Step 4: Apply stemming or lemmatization
        if self.use_lemmatization:
            tokens = self.apply_lemmatization(tokens)
        elif self.use_stemming:
            tokens = self.apply_stemming(tokens)
        
        return tokens
    
    def preprocess_batch(self, texts: Dict[int, Tuple[str, str]]) -> Dict[int, List[str]]:
        """
        Preprocess a batch of documents.
        
        Args:
            texts: Dictionary mapping doc_id to (title, text)
            
        Returns:
            Dictionary mapping doc_id to preprocessed tokens
        """
        processed = {}
        
        for doc_id, (title, text) in texts.items():
            tokens = self.preprocess(text)
            processed[doc_id] = tokens
            logger.debug(f"Processed document {doc_id}: {len(tokens)} tokens")
        
        logger.info(f"Preprocessed {len(processed)} documents")
        return processed


class IndexPreprocessor:
    """
    Preprocessor specifically optimized for index construction.
    Combines title and text for better retrieval.
    """
    
    def __init__(self):
        self.preprocessor = TextPreprocessor(use_lemmatization=True)
    
    def preprocess_document(self, title: str, text: str, 
                           title_weight: float = 2.0) -> List[str]:
        """
        Preprocess a document with title boost.
        
        Args:
            title: Document title
            text: Document body text
            title_weight: Multiplier for title tokens
            
        Returns:
            Preprocessed tokens with title boosted
        """
        # Preprocess title and text separately
        title_tokens = self.preprocessor.preprocess(title)
        body_tokens = self.preprocessor.preprocess(text)
        
        # Create weighted token list
        weighted_tokens = []
        
        # Add title tokens multiple times for boosting
        for _ in range(int(title_weight)):
            weighted_tokens.extend(title_tokens)
        
        # Add body tokens once
        weighted_tokens.extend(body_tokens)
        
        return weighted_tokens
    
    def preprocess_query(self, query: str) -> List[str]:
        """
        Preprocess a query string.
        
        Args:
            query: Query text
            
        Returns:
            Preprocessed query tokens
        """
        return self.preprocessor.preprocess(query)


def create_preprocessor(use_stemming: bool = False, 
                       use_lemmatization: bool = True) -> TextPreprocessor:
    """
    Factory function to create a TextPreprocessor instance.
    
    Args:
        use_stemming: Whether to use stemming
        use_lemmatization: Whether to use lemmatization
        
    Returns:
        Configured TextPreprocessor instance
    """
    return TextPreprocessor(use_stemming=use_stemming, 
                           use_lemmatization=use_lemmatization)
