"""
Text Preprocessing Module

Uses NLTK only (no spaCy).
"""

import re
import nltk
from nltk.tokenize import word_tokenize
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from typing import List, Dict, Set, Tuple

# Download required NLTK data (only if not already downloaded)
try:
    nltk.data.find('tokenizers/punkt')
except LookupError:
    nltk.download('punkt', quiet=True)

try:
    nltk.data.find('tokenizers/punkt_tab')
except LookupError:
    nltk.download('punkt_tab', quiet=True)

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
    Text preprocessing using NLTK.
    """
    
    def __init__(self, use_stemming: bool = False, use_lemmatization: bool = True):
        """
        Initialize preprocessor.
        """
        self.use_stemming = use_stemming
        self.use_lemmatization = use_lemmatization
        
        self.stop_words = set(stopwords.words('english'))
        self.lemmatizer = WordNetLemmatizer()
    
    def clean_text(self, text: str) -> str:
        """Clean text."""
        text = text.lower()
        text = re.sub(r'[^a-z\s]', ' ', text)
        text = re.sub(r'\s+', ' ', text).strip()
        return text
    
    def tokenize(self, text: str) -> List[str]:
        """Tokenize text."""
        return word_tokenize(text)
    
    def remove_stopwords(self, tokens: List[str]) -> List[str]:
        """Remove stopwords."""
        return [t for t in tokens if t not in self.stop_words and len(t) > 1]
    
    def lemmatize(self, tokens: List[str]) -> List[str]:
        """Lemmatize tokens."""
        return [self.lemmatizer.lemmatize(t) for t in tokens]
    
    def preprocess(self, text: str) -> List[str]:
        """Complete preprocessing pipeline."""
        cleaned = self.clean_text(text)
        tokens = self.tokenize(cleaned)
        tokens = self.remove_stopwords(tokens)
        if self.use_lemmatization:
            tokens = self.lemmatize(tokens)
        return tokens


class IndexPreprocessorWrapper:
    """Wrapper for document preprocessing."""
    
    def __init__(self, preprocessor: TextPreprocessor):
        self.preprocessor = preprocessor
    
    def preprocess_document(self, title: str, text: str) -> List[str]:
        """Preprocess document with title boost."""
        title_tokens = self.preprocessor.preprocess(title)
        body_tokens = self.preprocessor.preprocess(text)
        return title_tokens * 2 + body_tokens
    
    def preprocess_query(self, query: str) -> List[str]:
        """Preprocess query."""
        return self.preprocessor.preprocess(query)
