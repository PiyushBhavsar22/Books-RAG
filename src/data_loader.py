"""
Data Loading and Metadata Handling Module

This module provides utilities for:
- Loading CSV metadata using pandas
- Reading book text files from the filesystem
- Mapping documents to their metadata
- Gracefully skipping missing files
"""

import os
import sys
import logging
from pathlib import Path
from typing import List, Dict, Tuple, Optional, TYPE_CHECKING

# Import pandas at the top level
import pandas as pd

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class DataLoader:
    """
    Handles loading and managing book documents and their metadata.
    """
    
    def __init__(self, metadata_path: str, books_directory: str):
        """
        Initialize the data loader.
        
        Args:
            metadata_path: Path to the CSV file containing book metadata
            books_directory: Path to the directory containing book text files
        """
        self.metadata_path = Path(metadata_path)
        self.books_directory = Path(books_directory)
        self.metadata_df = None  # type: pd.DataFrame
        self.documents = {}  # type: Dict[int, Tuple[str, str]]
        self.missing_files = []  # type: List[Tuple[int, str, str]]
        
    def load_metadata(self) -> pd.DataFrame:
        """
        Load metadata from CSV file.
        
        Returns:
            DataFrame containing book metadata
        """
        logger.info(f"Loading metadata from {self.metadata_path}")
        
        if not self.metadata_path.exists():
            error_msg = f"Metadata file not found: {self.metadata_path}"
            logger.error(error_msg)
            raise FileNotFoundError(error_msg)
        
        self.metadata_df = pd.read_csv(self.metadata_path)
        logger.info(f"Loaded {len(self.metadata_df)} metadata records")
        logger.info(f"Metadata columns: {list(self.metadata_df.columns)}")
        
        return self.metadata_df
    
    def load_documents(self, max_file_size_mb: int = 100) -> Dict[int, Tuple[str, str]]:
        """
        Load all available book text files from the books directory.
        
        Silently skips missing files without errors.
        
        Args:
            max_file_size_mb: Maximum file size in MB to load (skips larger files)
            
        Returns:
            Dictionary mapping document ID to (title, text) tuple
        """
        logger.info(f"Loading documents from {self.books_directory}")
        
        if not self.books_directory.exists():
            error_msg = f"Books directory not found: {self.books_directory}"
            logger.error(error_msg)
            raise FileNotFoundError(error_msg)
        
        if self.metadata_df is None:
            logger.error("Metadata not loaded. Call load_metadata() first.")
            raise ValueError("Metadata not loaded. Call load_metadata() first.")
        
        max_file_size_bytes = max_file_size_mb * 1024 * 1024
        
        # Check if metadata has 'id' column
        has_id_column = 'id' in self.metadata_df.columns
        
        # Track statistics
        loaded_count = 0
        skipped_missing = 0
        skipped_large = 0
        skipped_error = 0
        self.missing_files = []
        
        total_rows = len(self.metadata_df)
        
        for idx, row in self.metadata_df.iterrows():
            # Progress indicator every 100 rows
            if (idx + 1) % 100 == 0:
                logger.info(f"Processing row {idx + 1}/{total_rows}...")
            
            # Get document ID from metadata or use row index
            if has_id_column:
                try:
                    doc_id = int(row['id'])
                except (ValueError, TypeError):
                    # If 'id' column has non-integer values, skip this row
                    logger.debug(f"Row {idx}: Invalid ID '{row['id']}', using row index")
                    doc_id = idx + 1
            else:
                doc_id = idx + 1
            
            # Get title from metadata
            if 'title' in self.metadata_df.columns:
                title = str(row['title']) if pd.notna(row['title']) else f"Document_{doc_id}"
            else:
                title = f"Document_{doc_id}"
            
            # Find the text file
            text_file = self.books_directory / f"{doc_id}.txt"
            
            # Check if file exists
            if not text_file.exists():
                skipped_missing += 1
                self.missing_files.append((doc_id, title, "File not found"))
                continue
            
            # Check file size
            file_size = os.path.getsize(text_file)
            if file_size > max_file_size_bytes:
                skipped_large += 1
                logger.warning(f"Skipping large file ({file_size / 1024 / 1024:.1f}MB): {text_file.name}")
                continue
            
            # Read the file
            try:
                with open(text_file, 'r', encoding='utf-8', errors='ignore') as f:
                    text = f.read()
                    self.documents[doc_id] = (title, text)
                    loaded_count += 1
                    
            except Exception as e:
                skipped_error += 1
                logger.warning(f"Error reading {text_file.name}: {e}")
                continue
        
        # Log summary
        logger.info(f"Document loading complete:")
        logger.info(f"   ✅ Loaded: {loaded_count} documents")
        if skipped_missing > 0:
            logger.info(f"   ⏭️  Skipped (missing): {skipped_missing} files")
        if skipped_large > 0:
            logger.info(f"   ⏭️  Skipped (too large): {skipped_large} files")
        if skipped_error > 0:
            logger.info(f"   ⏭️  Skipped (error): {skipped_error} files")
        
        return self.documents
    
    def get_document_by_id(self, doc_id: int) -> Optional[Tuple[str, str]]:
        """
        Retrieve a document by its ID.
        
        Args:
            doc_id: The document identifier
            
        Returns:
            Tuple of (title, text) or None if not found
        """
        return self.documents.get(doc_id)
    
    def get_all_document_ids(self) -> List[int]:
        """
        Get list of all document IDs.
        
        Returns:
            List of document identifiers
        """
        return list(self.documents.keys())
    
    def filter_metadata_by_ids(self, doc_ids: List[int]) -> pd.DataFrame:
        """
        Filter metadata to only include specified document IDs.
        
        Args:
            doc_ids: List of document identifiers to include
            
        Returns:
            Filtered DataFrame
        """
        if self.metadata_df is None:
            return pd.DataFrame()
        
        if 'id' in self.metadata_df.columns:
            return self.metadata_df[self.metadata_df['id'].isin(doc_ids)]
        else:
            # Use index-based filtering
            valid_indices = [i for i in doc_ids if 0 <= i < len(self.metadata_df)]
            return self.metadata_df.iloc[valid_indices]
    
    def get_statistics(self) -> Dict:
        """
        Get statistics about the loaded dataset.
        
        Returns:
            Dictionary containing dataset statistics
        """
        stats = {
            'total_documents': len(self.documents),
            'metadata_columns': list(self.metadata_df.columns) if self.metadata_df is not None else [],
            'total_metadata_records': len(self.metadata_df) if self.metadata_df is not None else 0,
            'missing_files_count': len(self.missing_files)
        }
        
        # Calculate text statistics
        if self.documents:
            text_lengths = [len(text) for _, text in self.documents.values()]
            stats['avg_text_length'] = sum(text_lengths) / len(text_lengths)
            stats['min_text_length'] = min(text_lengths)
            stats['max_text_length'] = max(text_lengths)
        
        return stats
    
    def get_missing_files_report(self) -> List[Tuple[int, str, str]]:
        """
        Get list of missing files.
        
        Returns:
            List of tuples (doc_id, title, reason)
        """
        return self.missing_files
    
    def get_sample_documents(self, sample_size: int) -> Dict[int, Tuple[str, str]]:
        """
        Get a sample of documents for fast testing.
        
        Args:
            sample_size: Number of documents to sample
            
        Returns:
            Dictionary with sampled documents
        """
        if sample_size >= len(self.documents):
            return self.documents
        
        sample_ids = list(self.documents.keys())[:sample_size]
        return {doc_id: self.documents[doc_id] for doc_id in sample_ids}


def load_dataset(metadata_path: str, books_directory: str) -> Tuple[DataLoader, Dict[int, Tuple[str, str]]]:
    """
    Convenience function to load the entire dataset.
    
    Args:
        metadata_path: Path to the CSV metadata file
        books_directory: Path to the directory containing book texts
        
    Returns:
        Tuple of (DataLoader instance, documents dictionary)
    """
    loader = DataLoader(metadata_path, books_directory)
    loader.load_metadata()
    documents = loader.load_documents()
    
    return loader, documents


def load_dataset_with_sampling(
    metadata_path: str, 
    books_directory: str, 
    sample_size: int
) -> Tuple[DataLoader, Dict[int, Tuple[str, str]]]:
    """
    Load dataset with sampling for faster processing.
    
    Args:
        metadata_path: Path to the CSV metadata file
        books_directory: Path to the directory containing book texts
        sample_size: Number of documents to load (None for all)
        
    Returns:
        Tuple of (DataLoader instance, sampled documents dictionary)
    """
    loader = DataLoader(metadata_path, books_directory)
    loader.load_metadata()
    loader.load_documents()
    
    documents = loader.get_sample_documents(sample_size)
    
    logger.info(f"Loaded {len(documents)} documents (sampled from {loader.get_statistics()['total_documents']} available)")
    
    return loader, documents
