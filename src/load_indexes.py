"""
Index Manager - Save and load pre-built indexes for fast startup.

Usage:
    python src/load_indexes.py --build    # Build and save indexes
    python src/load_indexes.py --load     # Load pre-built indexes
"""

import sys
import os
import pickle
import time
from pathlib import Path
from collections import defaultdict
from typing import Dict, Tuple, Optional
import argparse

# Add project root
PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))


class IndexManager:
    """Manage saved indexes for fast loading."""
    
    def __init__(self, indexes_dir: str):
        self.indexes_dir = indexes_dir
        os.makedirs(indexes_dir, exist_ok=True)
        
        self.inverted_index_file = os.path.join(indexes_dir, "inverted_index.pkl")
        self.bm25_file = os.path.join(indexes_dir, "bm25_index.pkl")
        self.stats_file = os.path.join(indexes_dir, "stats.pkl")
    
    def build_and_save(self, sample_size: int = 100) -> Dict:
        """Build indexes and save to disk."""
        print("\n📦 Building and saving indexes...")
        start_time = time.time()
        
        # Import modules
        from src.data_loader import DataLoader
        from src.preprocessing import TextPreprocessor
        from src.bm25 import create_bm25_model
        
        # Configuration
        METADATA_PATH = str(PROJECT_ROOT / "data" / "metadata.csv")
        BOOKS_DIRECTORY = str(PROJECT_ROOT / "data" / "books")
        
        # Step 1: Load data
        print("   📂 Loading documents...")
        loader = DataLoader(METADATA_PATH, BOOKS_DIRECTORY)
        loader.load_metadata()
        loader.load_documents()
        
        # Sample if needed
        if sample_size and len(loader.documents) > sample_size:
            print(f"   📦 Sampling {sample_size} documents")
            all_docs = loader.documents
            doc_ids = list(all_docs.keys())[:sample_size]
            documents = {doc_id: all_docs[doc_id] for doc_id in doc_ids}
        else:
            documents = loader.documents
        
        print(f"   ✅ Loaded {len(documents)} documents")
        
        # Step 2: Build BM25
        print("   🔤 Building BM25 index...")
        preprocessor = TextPreprocessor(use_lemmatization=True)
        bm25_model = create_bm25_model(documents, preprocessor)
        
        # Step 3: Save
        print("   💾 Saving indexes...")
        
        # Save BM25 model
        with open(self.bm25_file, 'wb') as f:
            pickle.dump({
                'index': dict(bm25_model.inverted_index.index),
                'doc_lengths': bm25_model.inverted_index.doc_lengths,
                'vocabulary': list(bm25_model.inverted_index.vocabulary),
                'num_docs': bm25_model.inverted_index.num_docs,
                'doc_frequencies': dict(bm25_model.inverted_index.doc_frequencies),
                'total_tokens': bm25_model.inverted_index.total_tokens,
                'documents': documents,
                'k1': bm25_model.k1,
                'b': bm25_model.b
            }, f)
        
        # Save stats
        stats = {
            'num_documents': len(documents),
            'vocabulary_size': len(bm25_model.inverted_index.vocabulary),
            'total_tokens': bm25_model.inverted_index.total_tokens,
            'avg_doc_length': bm25_model.inverted_index.get_avg_document_length(),
            'sample_size': sample_size,
            'build_time': time.time() - start_time
        }
        
        with open(self.stats_file, 'wb') as f:
            pickle.dump(stats, f)
        
        elapsed = time.time() - start_time
        print(f"\n✅ Indexes saved in {elapsed:.1f}s")
        print(f"   📁 {self.bm25_file}")
        print(f"   📁 {self.stats_file}")
        
        return stats
    
    def load(self) -> Optional[Dict]:
        """Load pre-built indexes."""
        if not os.path.exists(self.bm25_file):
            return None
        
        print("\n⚡ Loading pre-built indexes...")
        start_time = time.time()
        
        # Load BM25 data
        with open(self.bm25_file, 'rb') as f:
            data = pickle.load(f)
        
        # Load stats
        with open(self.stats_file, 'rb') as f:
            stats = pickle.load(f)
        
        elapsed = time.time() - start_time
        print(f"✅ Loaded in {elapsed:.2f}s")
        print(f"   Documents: {stats['num_documents']}")
        print(f"   Vocabulary: {stats['vocabulary_size']}")
        
        return {
            'data': data,
            'stats': stats,
            'load_time': elapsed
        }


class FastBM25Loader:
    """Fast BM25 using loaded indexes."""
    
    def __init__(self, data: Dict, documents: Dict[int, Tuple[str, str]]):
        self.index = defaultdict(dict, data['index'])
        self.doc_lengths = data['doc_lengths']
        self.vocabulary = set(data['vocabulary'])
        self.num_docs = data['num_docs']
        self.doc_frequencies = defaultdict(int, data['doc_frequencies'])
        self.total_tokens = data['total_tokens']
        self.documents = documents
        self.k1 = data.get('k1', 1.2)
        self.b = data.get('b', 0.75)
        self.idf_cache = {}
    
    def _idf(self, term: str) -> float:
        if term in self.idf_cache:
            return self.idf_cache[term]
        
        df = self.doc_frequencies.get(term, 0)
        if df == 0:
            idf = 0.0
        else:
            idf = math.log((self.num_docs - df + 0.5) / (df + 0.5) + 1)
        
        self.idf_cache[term] = idf
        return idf
    
    def search(self, query: str, top_k: int = 10) -> list:
        import math
        from collections import defaultdict
        
        query_tokens = query.lower().split()
        query_tokens = [t for t in query_tokens if len(t) > 2]
        
        if not query_tokens:
            return []
        
        terms = set(query_tokens)
        avg_len = self.total_tokens / self.num_docs if self.num_docs > 0 else 1.0
        
        candidates = set()
        postings = {}
        for term in terms:
            post = self.index.get(term, {})
            postings[term] = post
            candidates.update(post.keys())
        
        if not candidates:
            return []
        
        scores = {}
        idf_vals = {t: self._idf(t) for t in terms}
        
        for doc_id in candidates:
            score = 0.0
            doc_len = self.doc_lengths.get(doc_id, 0)
            
            for term in terms:
                tf = postings[term].get(doc_id, 0)
                if tf > 0:
                    idf = idf_vals[term]
                    num = tf * (self.k1 + 1)
                    den = tf + self.k1 * (1 - self.b + self.b * doc_len / avg_len)
                    score += idf * (num / den)
            
            if score > 0:
                scores[doc_id] = score
        
        sorted_scores = sorted(scores.items(), key=lambda x: x[1], reverse=True)
        
        results = []
        for doc_id, score in sorted_scores[:top_k]:
            title = self.documents.get(doc_id, (f"Doc {doc_id}", ""))[0]
            results.append((doc_id, score, title))
        
        return results


def main():
    parser = argparse.ArgumentParser(description="Index Manager")
    parser.add_argument('--build', action='store_true', help='Build and save indexes')
    parser.add_argument('--load', action='store_true', help='Load saved indexes')
    parser.add_argument('--sample', type=int, default=100, help='Sample size for building')
    
    args = parser.parse_args()
    
    PROJECT_ROOT = Path(__file__).parent.parent
    INDEXES_DIR = str(PROJECT_ROOT / "indexes")
    
    manager = IndexManager(INDEXES_DIR)
    
    if args.build:
        stats = manager.build_and_save(args.sample)
        print(f"\n📊 Build complete: {stats['num_documents']} docs in {stats['build_time']:.1f}s")
    
    elif args.load:
        result = manager.load()
        if result:
            print(f"\n⚡ Loaded in {result['load_time']:.2f}s")
        else:
            print("\n❌ No saved indexes found. Run with --build first.")


if __name__ == "__main__":
    import math
    main()
