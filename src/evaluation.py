"""
Evaluation Module

Provides comprehensive evaluation metrics for Information Retrieval:
- Precision, Recall, F1-Score
- Average Precision (AP)
- Mean Average Precision (MAP)
- Precision-Recall Curve
- Statistical comparison utilities
"""

from typing import Dict, List, Tuple, Set, Optional
import numpy as np
from collections import defaultdict
import logging

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class EvaluationMetrics:
    """
    Comprehensive evaluation metrics for IR system evaluation.
    """
    
    def __init__(self, relevant_docs: Dict[str, Set[int]]):
        """
        Initialize evaluation metrics with ground truth.
        
        Args:
            relevant_docs: Dictionary mapping queries to sets of relevant document IDs
        """
        self.relevant_docs = relevant_docs
        self.results = {}
    
    def evaluate_retrieval(self, query: str, 
                          retrieved_docs: List[Tuple[int, float, str]],
                          cutoff: int = None) -> Dict:
        """
        Evaluate retrieval results for a single query.
        
        Args:
            query: The query string
            retrieved_docs: List of (doc_id, score, title) tuples
            cutoff: Optional cutoff position for precision calculation
            
        Returns:
            Dictionary containing evaluation metrics
        """
        # Get relevant documents for this query
        relevant = self.relevant_docs.get(query, set())
        
        if not relevant:
            logger.warning(f"No relevant documents defined for query: {query}")
            return {'error': 'No relevance judgments'}
        
        # Get retrieved document IDs
        if cutoff:
            retrieved = [doc_id for doc_id, _, _ in retrieved_docs[:cutoff]]
        else:
            retrieved = [doc_id for doc_id, _, _ in retrieved_docs]
        
        # Calculate metrics
        retrieved_set = set(retrieved)
        relevant_set = relevant
        
        # True positives, false positives, false negatives
        true_positives = len(retrieved_set.intersection(relevant_set))
        false_positives = len(retrieved_set - relevant_set)
        false_negatives = len(relevant_set - retrieved_set)
        
        # Precision
        if len(retrieved) > 0:
            precision = true_positives / len(retrieved)
        else:
            precision = 0.0
        
        # Recall
        if len(relevant) > 0:
            recall = true_positives / len(relevant)
        else:
            recall = 0.0
        
        # F1 Score
        if precision + recall > 0:
            f1 = 2 * precision * recall / (precision + recall)
        else:
            f1 = 0.0
        
        # Average Precision
        ap = self._calculate_average_precision(retrieved, relevant)
        
        # Precision at standard cutoffs
        p_at_5 = self._precision_at_k(retrieved, relevant, 5)
        p_at_10 = self._precision_at_k(retrieved, relevant, 10)
        p_at_20 = self._precision_at_k(retrieved, relevant, 20)
        
        metrics = {
            'query': query,
            'num_retrieved': len(retrieved),
            'num_relevant': len(relevant),
            'num_relevant_retrieved': true_positives,
            'precision': precision,
            'recall': recall,
            'f1_score': f1,
            'average_precision': ap,
            'p_at_5': p_at_5,
            'p_at_10': p_at_10,
            'p_at_20': p_at_20
        }
        
        self.results[query] = metrics
        return metrics
    
    def _calculate_average_precision(self, retrieved: List[int], 
                                    relevant: Set[int]) -> float:
        """
        Calculate Average Precision.
        
        Args:
            retrieved: List of retrieved document IDs in order
            relevant: Set of relevant document IDs
            
        Returns:
            Average Precision value
        """
        if not relevant:
            return 0.0
        
        relevant_set = relevant
        precisions = []
        num_relevant_retrieved = 0
        
        for i, doc_id in enumerate(retrieved):
            if doc_id in relevant_set:
                num_relevant_retrieved += 1
                precision_at_i = num_relevant_retrieved / (i + 1)
                precisions.append(precision_at_i)
        
        if not precisions:
            return 0.0
        
        return sum(precisions) / len(relevant)
    
    def _precision_at_k(self, retrieved: List[int], 
                       relevant: Set[int], k: int) -> float:
        """
        Calculate Precision at k.
        
        Args:
            retrieved: List of retrieved document IDs
            relevant: Set of relevant document IDs
            k: Cutoff position
            
        Returns:
            Precision at k
        """
        retrieved_k = retrieved[:k]
        
        if not retrieved_k:
            return 0.0
        
        num_relevant_retrieved = sum(1 for doc_id in retrieved_k if doc_id in relevant)
        
        return num_relevant_retrieved / k
    
    def evaluate_model(self, model_name: str, 
                      search_results: Dict[str, List[Tuple[int, float, str]]],
                      cutoff: int = None) -> Dict:
        """
        Evaluate a retrieval model on multiple queries.
        
        Args:
            model_name: Name of the model being evaluated
            search_results: Dictionary mapping queries to their retrieval results
            cutoff: Optional cutoff for precision calculation
            
        Returns:
            Dictionary containing aggregated evaluation metrics
        """
        query_metrics = {}
        
        for query, results in search_results.items():
            metrics = self.evaluate_retrieval(query, results, cutoff)
            query_metrics[query] = metrics
        
        # Calculate aggregated metrics
        num_queries = len(query_metrics)
        
        if num_queries == 0:
            return {'error': 'No queries to evaluate'}
        
        # Mean Average Precision (MAP)
        avg_precisions = [m['average_precision'] for m in query_metrics.values()]
        mean_ap = sum(avg_precisions) / len(avg_precisions) if avg_precisions else 0.0
        
        # Average P@10
        p_at_10_values = [m['p_at_10'] for m in query_metrics.values()]
        avg_p_at_10 = sum(p_at_10_values) / len(p_at_10_values) if p_at_10_values else 0.0
        
        # Overall precision and recall
        total_relevant = sum(m['num_relevant'] for m in query_metrics.values())
        total_retrieved = sum(m['num_retrieved'] for m in query_metrics.values())
        total_relevant_retrieved = sum(m['num_relevant_retrieved'] for m in query_metrics.values())
        
        overall_precision = total_relevant_retrieved / total_retrieved if total_retrieved > 0 else 0.0
        overall_recall = total_relevant_retrieved / total_relevant if total_relevant > 0 else 0.0
        
        # F1 Score
        if overall_precision + overall_recall > 0:
            overall_f1 = 2 * overall_precision * overall_recall / (overall_precision + overall_recall)
        else:
            overall_f1 = 0.0
        
        aggregated_metrics = {
            'model_name': model_name,
            'num_queries': num_queries,
            'mean_average_precision': mean_ap,
            'precision_at_10': avg_p_at_10,
            'overall_precision': overall_precision,
            'overall_recall': overall_recall,
            'overall_f1': overall_f1,
            'per_query_metrics': query_metrics
        }
        
        self.results[model_name] = aggregated_metrics
        
        logger.info(f"Evaluated model '{model_name}': MAP={mean_ap:.4f}")
        
        return aggregated_metrics


def compute_precision_at_k(retrieved: List[int], relevant: Set[int], k: int) -> float:
    """
    Standalone function to compute Precision at k.
    """
    if k <= 0 or not retrieved:
        return 0.0
    retrieved_k = retrieved[:k]
    num_relevant_retrieved = sum(1 for doc_id in retrieved_k if doc_id in relevant)
    return num_relevant_retrieved / k


def compute_average_precision(retrieved: List[int], relevant: Set[int]) -> float:
    """
    Standalone function to compute Average Precision.
    """
    if not relevant:
        return 0.0
    precisions = []
    num_relevant_retrieved = 0
    for i, doc_id in enumerate(retrieved):
        if doc_id in relevant:
            num_relevant_retrieved += 1
            precision_at_i = num_relevant_retrieved / (i + 1)
            precisions.append(precision_at_i)
    if not precisions:
        return 0.0
    return sum(precisions) / len(relevant)
