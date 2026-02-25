"""
RAG Web Application - FAST VERSION
Optimized for loading in under 1 minute.

Usage:
    streamlit run src/web_app_fast.py
"""

import streamlit as st
import sys
import os
import re
import math
import time
from pathlib import Path
from typing import Dict, List, Tuple, Optional
from collections import defaultdict

# Configure page
st.set_page_config(
    page_title="RAG Search - Fast",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Add project root to path
PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))


# ============================================================================
# CONFIGURATION - OPTIMIZED FOR SPEED
# ============================================================================

class Config:
    """Fast loading configuration."""
    
    # Paths
    METADATA_PATH = str(PROJECT_ROOT / "data" / "C:/Users/user/Downloads/metadata.csv")
    BOOKS_DIRECTORY = str(PROJECT_ROOT / "data" / "C:/Users/user/Downloads/books/books")
    INDEXES_DIRECTORY = str(PROJECT_ROOT / "E:/Project/Books-RAG/data/indexes")
    
    # FAST: Use sampling by default
    DEFAULT_SAMPLE_SIZE = 100  # Load only 100 docs for fast startup
    MAX_SAMPLE_SIZE = 500
    MIN_SAMPLE_SIZE = 10
    
    # Search settings
    DEFAULT_TOP_K = 10
    MAX_TOP_K = 20
    MIN_TOP_K = 3
    
    # UI settings
    MAX_TITLE_LENGTH = 80
    MAX_SNIPPET_LENGTH = 200


# ============================================================================
# LIGHTWEIGHT PREPROCESSOR (NO NLTK/SPACY NEEDED)
# ============================================================================

class FastPreprocessor:
    """
    Ultra-fast text preprocessor.
    Uses built-in Python only - no NLTK/spaCy downloads needed!
    """
    
    # Comprehensive stopwords (no NLTK download required)
    STOP_WORDS = frozenset({
        'the', 'a', 'an', 'and', 'or', 'but', 'in', 'on', 'at', 'to', 'for',
        'of', 'with', 'by', 'from', 'as', 'is', 'was', 'are', 'were', 'been',
        'be', 'have', 'has', 'had', 'do', 'does', 'did', 'will', 'would',
        'could', 'should', 'may', 'might', 'must', 'shall', 'can', 'need',
        'this', 'that', 'these', 'those', 'i', 'you', 'he', 'she', 'it',
        'we', 'they', 'what', 'which', 'who', 'whom', 'where', 'when', 'why',
        'how', 'all', 'each', 'every', 'both', 'few', 'more', 'most', 'other',
        'some', 'such', 'no', 'nor', 'not', 'only', 'own', 'same', 'so',
        'than', 'too', 'very', 'just', 'also', 'now', 'here', 'there',
        'then', 'once', 'if', 'about'
    })
    
    # Simple lemmatization
    LEMMA_MAP = {
        'adventures': 'adventure', 'journeys': 'journey', 'stories': 'story',
        'loves': 'love', 'mysteries': 'mystery', 'wars': 'war', 'battles': 'battle',
        'houses': 'house', 'children': 'child', 'friends': 'friend', 'books': 'book',
        'lives': 'life', 'things': 'thing', 'years': 'year', 'days': 'day',
        'times': 'time', 'worlds': 'world', 'people': 'person', 'countries': 'country',
        'running': 'run', 'walking': 'walk', 'coming': 'come', 'going': 'go',
        'having': 'have', 'making': 'make', 'taking': 'take', 'giving': 'give',
        'seeing': 'see', 'knowing': 'know', 'thinking': 'think', 'wanted': 'want',
        'needed': 'need', 'called': 'call', 'said': 'say', 'went': 'go',
        'came': 'come', 'took': 'take', 'became': 'become', 'began': 'begin'
    }
    
    TITLE_BOOST = 2
    
    @classmethod
    def preprocess(cls, text: str, title_boost: bool = False) -> List[str]:
        """Fast preprocessing without external libraries."""
        # Clean: lowercase, remove special chars
        text = text.lower()
        text = re.sub(r'[^a-z\s]', ' ', text)
        tokens = text.split()
        
        # Filter stopwords and short tokens
        tokens = [t for t in tokens if t not in cls.STOP_WORDS and len(t) > 2]
        
        # Simple lemmatization
        tokens = [cls.LEMMA_MAP.get(t, t) for t in tokens]
        
        return tokens * cls.TITLE_BOOST if title_boost else tokens
    
    @classmethod
    def preprocess_document(cls, title: str, text: str) -> List[str]:
        """Preprocess document with title boost."""
        title_tokens = cls.preprocess(title)
        body_tokens = cls.preprocess(text)
        return title_tokens + body_tokens
    
    @classmethod
    def preprocess_query(cls, query: str) -> List[str]:
        """Preprocess query."""
        return cls.preprocess(query)


# ============================================================================
# LIGHTWEIGHT INDEX (FASTER THAN ORIGINAL)
# ============================================================================

class FastIndex:
    """Optimized inverted index for fast loading."""
    
    def __init__(self):
        self.index = defaultdict(dict)
        self.doc_lengths = {}
        self.vocabulary = set()
        self.num_docs = 0
        self.doc_frequencies = defaultdict(int)
        self.total_tokens = 0
    
    def add_document(self, doc_id: int, tokens: List[str]):
        """Add document to index."""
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
    
    def add_batch(self, documents: Dict[int, Tuple[str, str]]):
        """Add multiple documents."""
        for doc_id, (title, text) in documents.items():
            tokens = FastPreprocessor.preprocess_document(title, text)
            self.add_document(doc_id, tokens)
    
    def get_avg_length(self) -> float:
        return self.total_tokens / self.num_docs if self.num_docs > 0 else 1.0


# ============================================================================
# BM25 SEARCH ENGINE (OPTIMIZED)
# ============================================================================

class FastBM25:
    """Optimized BM25 search engine."""
    
    def __init__(self, k1: float = 1.2, b: float = 0.75):
        self.index = None
        self.documents = {}
        self.k1 = k1
        self.b = b
        self.idf_cache = {}
    
    def fit(self, documents: Dict[int, Tuple[str, str]]) -> 'FastBM25':
        """Build index from documents."""
        self.index = FastIndex()
        self.documents = documents
        self.index.add_batch(documents)
        return self
    
    def _idf(self, term: str) -> float:
        """Calculate IDF with caching."""
        if term in self.idf_cache:
            return self.idf_cache[term]
        
        df = self.index.doc_frequencies.get(term, 0)
        n = self.index.num_docs
        
        if df == 0:
            idf = 0.0
        else:
            idf = math.log((n - df + 0.5) / (df + 0.5) + 1)
        
        self.idf_cache[term] = idf
        return idf
    
    def search(self, query: str, top_k: int = 10) -> List[Tuple[int, float, str]]:
        """Search using BM25."""
        if self.index is None:
            return []
        
        query_tokens = FastPreprocessor.preprocess_query(query)
        
        if not query_tokens:
            return []
        
        terms = set(query_tokens)
        avg_len = self.index.get_avg_length()
        
        # Find candidates
        candidates = set()
        postings = {}
        for term in terms:
            post = self.index.index.get(term, {})
            postings[term] = post
            candidates.update(post.keys())
        
        if not candidates:
            return []
        
        # Score documents
        scores = {}
        idf_vals = {t: self._idf(t) for t in terms}
        
        for doc_id in candidates:
            score = 0.0
            doc_len = self.index.doc_lengths.get(doc_id, 0)
            
            for term in terms:
                tf = postings[term].get(doc_id, 0)
                if tf > 0:
                    idf = idf_vals[term]
                    num = tf * (self.k1 + 1)
                    den = tf + self.k1 * (1 - self.b + self.b * doc_len / avg_len)
                    score += idf * (num / den)
            
            if score > 0:
                scores[doc_id] = score
        
        # Sort results
        sorted_scores = sorted(scores.items(), key=lambda x: x[1], reverse=True)
        
        results = []
        for doc_id, score in sorted_scores[:top_k]:
            title = self.documents.get(doc_id, (f"Document {doc_id}", ""))[0]
            results.append((doc_id, score, title))
        
        return results


# ============================================================================
# INDEX CACHING (SAVE/LOAD FOR SPEED)
# ============================================================================

def save_index(index: FastIndex, filepath: str):
    """Save index to file."""
    import pickle
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    
    data = {
        'index': dict(index.index),
        'doc_lengths': index.doc_lengths,
        'vocabulary': list(index.vocabulary),
        'num_docs': index.num_docs,
        'doc_frequencies': dict(index.doc_frequencies),
        'total_tokens': index.total_tokens
    }
    
    with open(filepath, 'wb') as f:
        pickle.dump(data, f)


def load_index(filepath: str) -> Optional[FastIndex]:
    """Load index from file."""
    import pickle
    
    if not os.path.exists(filepath):
        return None
    
    try:
        with open(filepath, 'rb') as f:
            data = pickle.load(f)
        
        index = FastIndex()
        index.index = defaultdict(dict, data['index'])
        index.doc_lengths = data['doc_lengths']
        index.vocabulary = set(data['vocabulary'])
        index.num_docs = data['num_docs']
        index.doc_frequencies = defaultdict(int, data['doc_frequencies'])
        index.total_tokens = data['total_tokens']
        
        return index
    except:
        return None


# ============================================================================
# DATA LOADING
# ============================================================================

def load_documents(loader, sample_size: Optional[int]) -> Dict[int, Tuple[str, str]]:
    """Load documents with sampling."""
    all_docs = loader.documents
    
    if sample_size and len(all_docs) > sample_size:
        sample_ids = list(all_docs.keys())[:sample_size]
        return {doc_id: all_docs[doc_id] for doc_id in sample_ids}
    
    return all_docs


# ============================================================================
# UI COMPONENTS
# ============================================================================

def render_header():
    """Render header."""
    st.title("⚡ RAG Search - Fast Loading")
    st.markdown("""
    <div style="background: linear-gradient(90deg, #00d4ff 0%, #7b2cbf 100%); 
                padding: 12px 18px; border-radius: 10px; margin: 10px 0;">
        <p style="color: white; margin: 0; font-size: 0.9rem;">
            🚀 Optimized for <b>speed</b> • BM25 Ranking • Sub-1-minute load time
        </p>
    </div>
    """, unsafe_allow_html=True)


def render_sidebar() -> Tuple[int, int]:
    """Render sidebar."""
    with st.sidebar:
        st.header("⚙️ Settings")
        st.markdown("---")
        
        # Sample size
        st.subheader("📦 Dataset")
        sample_size = st.slider(
            "Documents to load",
            min_value=10,
            max_value=500,
            value=Config.DEFAULT_SAMPLE_SIZE,
            help="Smaller = faster loading"
        )
        
        if st.button("🔄 Reload", type="secondary", use_container_width=True):
            st.session_state.clear()
            st.rerun()
        
        st.markdown("---")
        
        # Results
        st.subheader("📊 Results")
        top_k = st.slider("Results per page", 3, 20, 10)
        
        st.markdown("---")
        
        # Stats
        if 'stats' in st.session_state:
            st.subheader("📈 Stats")
            stats = st.session_state['stats']
            st.metric("Documents", stats.get('num_documents', 0))
            st.metric("Vocabulary", stats.get('vocabulary_size', 0))
            st.metric("Load Time", f"{stats.get('load_time', 0):.1f}s")
        
        st.markdown("---")
        st.caption("⚡ Fast loading version")
        
        return sample_size, top_k
    
    return Config.DEFAULT_SAMPLE_SIZE, Config.DEFAULT_TOP_K


def render_search_box() -> str:
    """Render search input."""
    col1, col2 = st.columns([5, 1])
    
    with col1:
        query = st.text_input(
            "🔍 Search",
            placeholder="adventure romance mystery...",
            label_visibility="collapsed"
        )
    
    with col2:
        st.markdown("<br>", unsafe_allow_html=True)
        search_clicked = st.button("🔍", type="primary")
    
    if search_clicked or (query and len(query) > 1):
        return query
    
    return ""


def render_sample_queries():
    """Render sample queries."""
    samples = [
        "adventure journey",
        "mystery thriller",
        "science fiction",
        "love romance",
        "war battle"
    ]
    
    st.markdown("**💡 Try:**")
    cols = st.columns(len(samples))
    for i, s in enumerate(samples):
        if cols[i].button(s, key=f"samp_{i}"):
            st.session_state['q'] = s
            st.rerun()


def render_results(query: str, results: List[Tuple[int, float, str]], documents: Dict):
    """Render search results."""
    if not results:
        st.warning(f"No results for '{query}'")
        return
    
    st.markdown(f"### 📋 Results for '{query}'")
    st.markdown(f"*{len(results)} documents found*")
    st.markdown("---")
    
    for rank, (doc_id, score, title) in enumerate(results, 1):
        display_title = title[:Config.MAX_TITLE_LENGTH]
        if len(title) > Config.MAX_TITLE_LENGTH:
            display_title += "..."
        
        # Get snippet
        doc_content = documents.get(doc_id, (title, ""))[1]
        snippet = doc_content[:Config.MAX_SNIPPET_LENGTH] if doc_content else ""
        
        with st.container():
            col1, col2 = st.columns([1, 15])
            with col1:
                st.markdown(f"**{rank}**")
            with col2:
                st.markdown(f"**{display_title}**")
                st.caption(f"ID: {doc_id} | Score: {score:.2f}")
            
            if snippet:
                with st.expander("📖 Preview"):
                    st.markdown(f"_{snippet}_")
            
            st.divider()


# ============================================================================
# MAIN APPLICATION
# ============================================================================

def main():
    """Main application."""
    
    # Custom CSS
    st.markdown("""
    <style>
    .stApp { background: linear-gradient(135deg, #1a1a2e 0%, #16213e 100%); }
    h1, h2, h3 { color: white !important; }
    p, div { color: #e0e0e0 !important; }
    .stButton > button {
        background: linear-gradient(90deg, #00d4ff 0%, #7b2cbf 100%);
        border-radius: 8px;
    }
    </style>
    """, unsafe_allow_html=True)
    
    # Initialize session state
    if 'initialized' not in st.session_state:
        st.session_state['initialized'] = False
        st.session_state['sample_size'] = Config.DEFAULT_SAMPLE_SIZE
        st.session_state['q'] = ""
    
    # Check for query param
    query_params = st.query_params
    if 'q' in query_params:
        st.session_state['q'] = query_params['q']
    
    # Render header
    render_header()
    
    # Sidebar
    sample_size, top_k = render_sidebar()
    
    # Get query
    current_q = st.session_state.get('q', "")
    st.session_state['q'] = ""
    query = render_search_box() or current_q
    
    # Sample queries
    if not query:
        render_sample_queries()
        st.markdown("---")
    
    # Initialize (if not done)
    if not st.session_state.get('initialized'):
        start_time = time.time()
        
        with st.spinner("⚡ Fast loading..."):
            progress_bar = st.progress(0)
            status = st.empty()
            
            # Step 1: Load data
            status.text("📂 Loading documents...")
            progress_bar.progress(20)
            
            from src.data_loader import DataLoader
            loader = DataLoader(Config.METADATA_PATH, Config.BOOKS_DIRECTORY)
            loader.load_metadata()
            loader.load_documents()
            
            # Sample documents
            status.text(f"📦 Processing {sample_size} documents...")
            progress_bar.progress(40)
            
            documents = load_documents(loader, sample_size)
            
            # Step 2: Build index
            status.text("🔤 Building search index...")
            progress_bar.progress(70)
            
            engine = FastBM25()
            engine.fit(documents)
            
            # Step 3: Done
            progress_bar.progress(100)
            load_time = time.time() - start_time
            
            status.success(f"✅ Ready in {load_time:.1f}s!")
            time.sleep(0.5)
            status.empty()
            
            # Store in session
            st.session_state['documents'] = documents
            st.session_state['engine'] = engine
            st.session_state['stats'] = {
                'num_documents': len(documents),
                'vocabulary_size': len(engine.index.vocabulary),
                'load_time': load_time
            }
            st.session_state['initialized'] = True
    
    # Perform search
    if query and len(query) > 1:
        with st.spinner("🔍 Searching..."):
            engine = st.session_state.get('engine')
            documents = st.session_state.get('documents', {})
            
            if engine:
                results = engine.search(query, top_k=top_k)
                render_results(query, results, documents)
    
    # Footer
    st.markdown("---")
    st.caption(f"⚡ Fast RAG | {st.session_state.get('stats', {}).get('load_time', 0):.1f}s load time")


if __name__ == "__main__":
    main()
