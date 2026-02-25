"""
Data Loading and Metadata Handling Module

This module provides utilities for:
- Loading CSV metadata using pandas
- Reading book text files from the filesystem
- Mapping documents to their metadata
"""

import os
import pandas as pd
from pathlib import Path
from typing import List, Dict, Tuple, Optional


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
        self.metadata_df = None
        self.documents = {}  # doc_id -> (title, text)
        
    def load_metadata(self) -> pd.DataFrame:
        """
        Load metadata from CSV file.
        
        Returns:
            DataFrame containing book metadata
        """
        self.metadata_df = pd.read_csv(self.metadata_path)
        return self.metadata_df
    
    def load_documents(self) -> Dict[int, Tuple[str, str]]:
        """
        Load all book text files from the books directory.
        
        Silently skips missing files without warnings.
        
        Returns:
            Dictionary mapping document ID to (title, text) tuple
        """
        # Check if metadata has 'id' column
        has_id_column = 'id' in self.metadata_df.columns
        
        for idx, row in self.metadata_df.iterrows():
            # Get document ID from metadata or use row index
            if has_id_column:
                doc_id = int(row['id'])
            else:
                doc_id = idx + 1  # Start from 1
            
            # Get title from metadata
            if 'title' in row:
                title = str(row['title'])
            else:
                title = f"Document_{doc_id}"
            
            # Try to find the text file (only if it exists)
            text_file = self.books_directory / f"{doc_id}.txt"
            
            if text_file.exists():
                with open(text_file, 'r', encoding='utf-8', errors='ignore') as f:
                    text = f.read()
                    self.documents[doc_id] = (title, text)
        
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
        if 'id' in self.metadata_df.columns:
            return self.metadata_df[self.metadata_df['id'].isin(doc_ids)]
        else:
            return self.metadata_df.iloc[doc_ids]
    
    def get_statistics(self) -> Dict:
        """
        Get statistics about the loaded dataset.
        
        Returns:
            Dictionary containing dataset statistics
        """
        stats = {
            'total_documents': len(self.documents),
            'metadata_columns': list(self.metadata_df.columns) if self.metadata_df is not None else [],
            'total_metadata_records': len(self.metadata_df) if self.metadata_df is not None else 0
        }
        
        # Calculate text statistics
        if self.documents:
            text_lengths = [len(text) for _, text in self.documents.values()]
            stats['avg_text_length'] = sum(text_lengths) / len(text_lengths)
            stats['min_text_length'] = min(text_lengths)
            stats['max_text_length'] = max(text_lengths)
        
        return stats


def load_dataset(metadata_path: str, books_directory: str) -> Tuple[DataLoader, Dict]:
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
