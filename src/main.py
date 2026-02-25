"""
Main RAG Application - Information Retrieval System
"""

import sys
import os

# Add parent directory to path for imports
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


# ============================================================================
# CONFIGURATION - SET YOUR PATHS HERE
# ============================================================================

METADATA_PATH = "E:/Project/Books-RAG/data/metadata.csv"
BOOKS_DIRECTORY = "E:/Project/Books-RAG/data/books"


# ============================================================================
# MAIN APPLICATION CLASS
# ============================================================================

class RAGApplication:
    """
    Complete RAG Application.
    """
    
    def __init__(self, metadata_path: str, books_directory: str):
        """
        Initialize the RAG application.
        """
        self.metadata_path = metadata_path
        self.books_directory = books_directory
        
        # Core components
        self.data_loader = None
        self.documents = {}
        self.preprocessor = None
        self.inverted_index = None
        self.structured_search = None
        self.vsm_model = None
        self.bm25_model = None
        
        print("\n" + "=" * 60)
        print("🚀 RAG APPLICATION - Information Retrieval System")
        print("=" * 60)
    
    def load_data(self):
        """Load documents and metadata."""
        print("\n📂 Loading Data...")
        
        from src.data_loader import DataLoader
        
        self.data_loader = DataLoader(self.metadata_path, self.books_directory)
        self.data_loader.load_metadata()
        self.documents = self.data_loader.load_documents()
        
        if not self.documents:
            print("\n❌ ERROR: No documents loaded!")
            print(f"   Check paths: {self.metadata_path}, {self.books_directory}")
            return False
        
        stats = self.data_loader.get_statistics()
        print(f"   ✅ Loaded {stats['total_documents']} documents")
        print(f"   📏 Average text length: {stats['avg_text_length']:.0f} characters")
        
        return True
    
    def preprocess_data(self):
        """Preprocess all documents."""
        print("\n🔤 Preprocessing Text...")
        
        from src.preprocessing import TextPreprocessor
        
        self.preprocessor = TextPreprocessor(
            use_stemming=False,
            use_lemmatization=True
        )
        
        # Show sample
        if self.documents:
            sample_id = list(self.documents.keys())[0]
            sample_title, sample_text = self.documents[sample_id]
            tokens = self.preprocessor.preprocess(sample_text[:500])
            print(f"   ✅ Sample: {sample_title[:40]}... ({len(tokens)} tokens)")
        
        return self.preprocessor
    
    def build_index(self):
        """Build the inverted index."""
        print("\n📑 Building Inverted Index...")
        
        from src.inverted_index import create_inverted_index
        
        self.inverted_index = create_inverted_index(
            self.documents, 
            self.preprocessor
        )
        
        stats = self.inverted_index.get_statistics()
        print(f"   ✅ Index built: {stats['num_documents']} docs, {stats['vocabulary_size']} terms")
        
        return self.inverted_index
    
    def initialize_retrieval_models(self):
        """Initialize all three retrieval models."""
        print("\n🧠 Initializing Retrieval Models...")
        
        # Model 1: Structured Search
        print("   📌 Structured Search...", end=" ")
        try:
            from src.structured_search import StructuredSearch
            self.structured_search = StructuredSearch(
                self.data_loader.metadata_df,
                self.documents
            )
            print("✅")
        except Exception as e:
            print(f"❌ ({e})")
            self.structured_search = None
        
        # Model 2: Vector Space Model
        print("   📌 Vector Space Model...", end=" ")
        try:
            from src.vsm import create_vsm_model
            self.vsm_model = create_vsm_model(
                self.documents,
                self.preprocessor,
                self.inverted_index
            )
            self.vsm_model.documents = self.documents
            print("✅")
        except Exception as e:
            print(f"❌ ({e})")
            self.vsm_model = None
        
        # Model 3: BM25
        print("   📌 BM25 Model...", end=" ")
        try:
            from src.bm25 import create_bm25_model
            self.bm25_model = create_bm25_model(
                self.documents,
                self.preprocessor,
                self.inverted_index
            )
            self.bm25_model.documents = self.documents
            print("✅")
        except Exception as e:
            print(f"❌ ({e})")
            self.bm25_model = None
    
    def run_sample_queries(self, queries: list = None):
        """Run sample queries using all three models."""
        if queries is None:
            queries = [
                "adventure journey",
                "love romance",
                "war battle",
                "mystery detective"
            ]
        
        print("\n" + "=" * 60)
        print("🔍 Running Sample Queries")
        print("=" * 60)
        
        for query in queries:
            print(f"\n🔎 Query: '{query}'")
            print("-" * 50)
            
            # Structured Search
            if self.structured_search:
                results = self.structured_search.search(query, top_k=5)
                print(f"   Structured: {', '.join([t[2][:20] for t in results[:3]])}")
            
            # VSM
            if self.vsm_model:
                results = self.vsm_model.search(query, self.preprocessor, top_k=5)
                print(f"   VSM (TF-IDF): {', '.join([t[2][:20] for t in results[:3]])}")
            
            # BM25
            if self.bm25_model:
                results = self.bm25_model.search(query, self.preprocessor, top_k=5)
                print(f"   BM25: {', '.join([t[2][:20] for t in results[:3]])}")
    
    def interactive_search(self):
        """Interactive search mode."""
        print("\n" + "=" * 60)
        print("🎮 INTERACTIVE SEARCH MODE")
        print("=" * 60)
        print("Type 'quit' to exit.\n")
        
        while True:
            query = input("🔍 Query: ").strip()
            
            if query.lower() in ['quit', 'exit']:
                print("\n👋 Goodbye!")
                break
            
            if not query:
                continue
            
            print(f"\n📋 Results for '{query}':")
            
            # Run all three models
            for model_name, model in [
                ('Structured', self.structured_search),
                ('VSM', self.vsm_model),
                ('BM25', self.bm25_model)
            ]:
                if model:
                    results = model.search(query, self.preprocessor, top_k=5)
                    if results:
                        print(f"   {model_name}: {', '.join([t[2][:25] for t in results[:3]])}")
    
    def run_evaluation(self, test_queries: dict = None):
        """Run evaluation on test queries."""
        if test_queries is None:
            test_queries = {
                "adventure": [1, 2],
                "romance": [3, 4],
                "mystery": [5, 6]
            }
        
        print("\n" + "=" * 60)
        print("📊 Evaluation Results")
        print("=" * 60)
        
        from src.evaluation import EvaluationMetrics
        
        evaluator = EvaluationMetrics(test_queries)
        
        for model_name, model in [
            ('Structured Search', self.structured_search),
            ('VSM', self.vsm_model),
            ('BM25', self.bm25_model)
        ]:
            if model is None:
                continue
            
            model_results = {}
            for query in test_queries.keys():
                results = model.search(query, self.preprocessor, top_k=10)
                metrics = evaluator.evaluate_retrieval(query, results)
                model_results[query] = metrics
            
            avg_ap = sum(m['average_precision'] for m in model_results.values()) / len(model_results)
            print(f"   {model_name}: MAP = {avg_ap:.4f}")


def main():
    """Main entry point."""
    try:
        app = RAGApplication(METADATA_PATH, BOOKS_DIRECTORY)
        
        if not app.load_data():
            return
        
        app.preprocess_data()
        app.build_index()
        app.initialize_retrieval_models()
        app.run_sample_queries()
        
        print("\n" + "=" * 60)
        print("OPTIONS: 1=More Queries, 2=Interactive, 3=Evaluate, 4=Exit")
        print("=" * 60)
        
        choice = input("\nChoice: ").strip()
        
        if choice == "1":
            q = input("Enter queries (comma-separated): ").strip().split(",")
            app.run_sample_queries([x.strip() for x in q if x.strip()])
        elif choice == "2":
            app.interactive_search()
        elif choice == "3":
            app.run_evaluation()
        
        print("\n👋 Done!")
        
    except Exception as e:
        print(f"\n❌ Error: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()
