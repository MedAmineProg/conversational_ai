import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.feature_extraction.text import TfidfVectorizer
from scipy.spatial.distance import cdist
from scipy.stats import entropy
import matplotlib.pyplot as plt
import seaborn as sns
from typing import List, Dict, Tuple, Optional, Any, Callable, Union
import json
import pickle
from datetime import datetime
import logging
from dataclasses import dataclass, field
from collections import defaultdict, Counter
import warnings
import random
from abc import ABC, abstractmethod
warnings.filterwarnings('ignore')

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

@dataclass
class ActiveLearningConfig:
    """Configuration for active learning framework"""
    # Query strategies
    uncertainty_sampling: bool = True
    diversity_sampling: bool = True
    committee_sampling: bool = True
    density_weighted_sampling: bool = True
    expected_error_reduction: bool = True
    
    # Sampling parameters
    initial_labeled_size: int = 50
    query_batch_size: int = 10
    max_iterations: int = 20
    stopping_threshold: float = 0.95  # Stop if accuracy reaches this
    
    # Uncertainty parameters
    uncertainty_method: str = "entropy"  # "entropy", "margin", "least_confident"
    
    # Diversity parameters
    diversity_method: str = "kmeans"  # "kmeans", "maxmin", "core_set"
    diversity_weight: float = 0.3
    
    # Committee parameters
    committee_size: int = 5
    committee_disagreement_method: str = "vote_entropy"  # "vote_entropy", "consensus_entropy", "kl_divergence"
    
    # Density parameters
    density_method: str = "knn"  # "knn", "gaussian", "cluster_based"
    density_neighbors: int = 5
    
    # Feature extraction
    feature_method: str = "tfidf"  # "tfidf", "embeddings", "hybrid"
    max_features: int = 5000
    
    # Evaluation
    evaluation_frequency: int = 1
    cross_validation: bool = True
    cv_folds: int = 3
    
    # Saving
    save_intermediate_results: bool = True
    save_plots: bool = True
    save_models: bool = True

class QueryStrategy(ABC):
    """Abstract base class for query strategies"""
    
    @abstractmethod
    def select_samples(self, classifier, X_unlabeled: np.ndarray, 
                      X_labeled: np.ndarray, y_labeled: np.ndarray, 
                      n_samples: int) -> List[int]:
        """Select samples for labeling"""
        pass

class UncertaintySampling(QueryStrategy):
    """Uncertainty-based sampling strategies"""
    
    def __init__(self, method: str = "entropy"):
        self.method = method
    
    def select_samples(self, classifier, X_unlabeled: np.ndarray, 
                      X_labeled: np.ndarray, y_labeled: np.ndarray, 
                      n_samples: int) -> List[int]:
        """Select samples with highest uncertainty"""
        uncertainties = self._calculate_uncertainties(classifier, X_unlabeled)
        
        # Select top uncertain samples
        uncertain_indices = np.argsort(uncertainties)[-n_samples:]
        return uncertain_indices.tolist()
    
    def _calculate_uncertainties(self, classifier, X_unlabeled: np.ndarray) -> np.ndarray:
        """Calculate uncertainty scores for unlabeled samples"""
        uncertainties = []
        
        for sample in X_unlabeled:
            try:
                if hasattr(classifier, 'predict_proba'):
                    proba = classifier.predict_proba([sample])[0]
                elif hasattr(classifier, 'classify'):
                    result = classifier.classify(sample)
                    if isinstance(result, tuple) and len(result) >= 2:
                        # Assume result is (prediction, confidence)
                        conf = result[1]
                        # Convert confidence to probability distribution (simplified)
                        proba = np.array([1-conf, conf]) if conf > 0.5 else np.array([conf, 1-conf])
                    else:
                        proba = np.array([0.5, 0.5])  # Default uniform distribution
                else:
                    proba = np.array([0.5, 0.5])  # Default for classifiers without probability
                
                # Calculate uncertainty based on method
                if self.method == "entropy":
                    uncertainty = entropy(proba + 1e-8)  # Add small epsilon to avoid log(0)
                elif self.method == "margin":
                    sorted_proba = np.sort(proba)[::-1]
                    uncertainty = 1 - (sorted_proba[0] - sorted_proba[1])
                elif self.method == "least_confident":
                    uncertainty = 1 - np.max(proba)
                else:
                    uncertainty = entropy(proba + 1e-8)  # Default to entropy
                
                uncertainties.append(uncertainty)
            except Exception as e:
                logger.warning(f"Error calculating uncertainty: {str(e)}")
                uncertainties.append(0.5)  # Default uncertainty
        
        return np.array(uncertainties)

class DiversitySampling(QueryStrategy):
    """Diversity-based sampling strategies"""
    
    def __init__(self, method: str = "kmeans", feature_extractor=None):
        self.method = method
        self.feature_extractor = feature_extractor or TfidfVectorizer(max_features=1000)
        self.is_fitted = False
    
    def select_samples(self, classifier, X_unlabeled: np.ndarray, 
                      X_labeled: np.ndarray, y_labeled: np.ndarray, 
                      n_samples: int) -> List[int]:
        """Select diverse samples"""
        # Extract features
        if not self.is_fitted:
            # Fit on all available data
            all_data = np.concatenate([X_labeled, X_unlabeled])
            self.feature_extractor.fit(all_data)
            self.is_fitted = True
        
        X_unlabeled_features = self.feature_extractor.transform(X_unlabeled)
        X_labeled_features = self.feature_extractor.transform(X_labeled)
        
        if self.method == "kmeans":
            return self._kmeans_sampling(X_unlabeled_features, n_samples)
        elif self.method == "maxmin":
            return self._maxmin_sampling(X_unlabeled_features, X_labeled_features, n_samples)
        elif self.method == "core_set":
            return self._core_set_sampling(X_unlabeled_features, X_labeled_features, n_samples)
        else:
            return self._kmeans_sampling(X_unlabeled_features, n_samples)
    
    def _kmeans_sampling(self, X_unlabeled_features, n_samples: int) -> List[int]:
        """K-means based diversity sampling"""
        if X_unlabeled_features.shape[0] <= n_samples:
            return list(range(X_unlabeled_features.shape[0]))
        
        # Perform k-means clustering
        kmeans = KMeans(n_clusters=n_samples, random_state=42, n_init=10)
        cluster_labels = kmeans.fit_predict(X_unlabeled_features.toarray() if hasattr(X_unlabeled_features, 'toarray') else X_unlabeled_features)
        
        # Select one sample from each cluster (closest to centroid)
        selected_indices = []
        for cluster_id in range(n_samples):
            cluster_indices = np.where(cluster_labels == cluster_id)[0]
            if len(cluster_indices) > 0:
                # Find sample closest to centroid
                cluster_center = kmeans.cluster_centers_[cluster_id]
                cluster_samples = X_unlabeled_features[cluster_indices]
                
                if hasattr(cluster_samples, 'toarray'):
                    cluster_samples = cluster_samples.toarray()
                
                distances = cdist([cluster_center], cluster_samples)[0]
                closest_idx = cluster_indices[np.argmin(distances)]
                selected_indices.append(closest_idx)
        
        return selected_indices
    
    def _maxmin_sampling(self, X_unlabeled_features, X_labeled_features, n_samples: int) -> List[int]:
        """Max-min diversity sampling"""
        selected_indices = []
        
        # Convert sparse matrices to dense if needed
        if hasattr(X_unlabeled_features, 'toarray'):
            X_unlabeled_dense = X_unlabeled_features.toarray()
        else:
            X_unlabeled_dense = X_unlabeled_features
        
        if hasattr(X_labeled_features, 'toarray'):
            X_labeled_dense = X_labeled_features.toarray()
        else:
            X_labeled_dense = X_labeled_features
        
        # Start with the sample farthest from labeled data
        if len(X_labeled_dense) > 0:
            distances_to_labeled = cdist(X_unlabeled_dense, X_labeled_dense).min(axis=1)
            first_idx = np.argmax(distances_to_labeled)
        else:
            first_idx = np.random.randint(0, len(X_unlabeled_dense))
        
        selected_indices.append(first_idx)
        
        # Iteratively select samples that maximize minimum distance to selected samples
        for _ in range(n_samples - 1):
            if len(selected_indices) >= len(X_unlabeled_dense):
                break
            
            remaining_indices = [i for i in range(len(X_unlabeled_dense)) if i not in selected_indices]
            if not remaining_indices:
                break
            
            selected_samples = X_unlabeled_dense[selected_indices]
            max_min_distance = -1
            best_idx = None
            
            for idx in remaining_indices:
                sample = X_unlabeled_dense[idx:idx+1]
                min_distance = cdist(sample, selected_samples).min()
                
                if min_distance > max_min_distance:
                    max_min_distance = min_distance
                    best_idx = idx
            
            if best_idx is not None:
                selected_indices.append(best_idx)
        
        return selected_indices
    
    def _core_set_sampling(self, X_unlabeled_features, X_labeled_features, n_samples: int) -> List[int]:
        """Core-set based diversity sampling"""
        # Simplified core-set approach using farthest-first traversal
        return self._maxmin_sampling(X_unlabeled_features, X_labeled_features, n_samples)

class CommitteeSampling(QueryStrategy):
    """Committee-based sampling using multiple classifiers"""
    
    def __init__(self, committee_size: int = 5, disagreement_method: str = "vote_entropy"):
        self.committee_size = committee_size
        self.disagreement_method = disagreement_method
        self.committee = []
    
    def select_samples(self, classifier, X_unlabeled: np.ndarray, 
                      X_labeled: np.ndarray, y_labeled: np.ndarray, 
                      n_samples: int) -> List[int]:
        """Select samples with highest committee disagreement"""
        # Create committee by training multiple models on bootstrap samples
        self._create_committee(classifier, X_labeled, y_labeled)
        
        # Calculate disagreement for each unlabeled sample
        disagreements = self._calculate_disagreements(X_unlabeled)
        
        # Select samples with highest disagreement
        disagreement_indices = np.argsort(disagreements)[-n_samples:]
        return disagreement_indices.tolist()
    
    def _create_committee(self, base_classifier, X_labeled: np.ndarray, y_labeled: np.ndarray):
        """Create committee of classifiers using bootstrap sampling"""
        self.committee = []
        
        for i in range(self.committee_size):
            # Bootstrap sample
            n_samples = len(X_labeled)
            bootstrap_indices = np.random.choice(n_samples, size=n_samples, replace=True)
            X_bootstrap = X_labeled[bootstrap_indices]
            y_bootstrap = y_labeled[bootstrap_indices]
            
            # Create and train committee member
            # Note: This is a simplified approach - in practice, you'd want to create
            # actual copies of the classifier and retrain them
            committee_member = {
                'classifier': base_classifier,  # Simplified - should be a copy
                'training_data': (X_bootstrap, y_bootstrap)
            }
            
            self.committee.append(committee_member)
    
    def _calculate_disagreements(self, X_unlabeled: np.ndarray) -> np.ndarray:
        """Calculate disagreement scores for unlabeled samples"""
        disagreements = []
        
        for sample in X_unlabeled:
            # Get predictions from all committee members
            predictions = []
            confidences = []
            
            for member in self.committee:
                try:
                    classifier = member['classifier']
                    
                    if hasattr(classifier, 'predict_proba'):
                        proba = classifier.predict_proba([sample])[0]
                        pred = np.argmax(proba)
                        conf = np.max(proba)
                    elif hasattr(classifier, 'classify'):
                        result = classifier.classify(sample)
                        if isinstance(result, tuple):
                            pred, conf = result
                        else:
                            pred, conf = result, 0.5
                    else:
                        pred = classifier.predict([sample])[0]
                        conf = 0.5
                    
                    predictions.append(pred)
                    confidences.append(conf)
                except Exception as e:
                    logger.warning(f"Error getting committee prediction: {str(e)}")
                    predictions.append(0)
                    confidences.append(0.5)
            
            # Calculate disagreement based on method
            if self.disagreement_method == "vote_entropy":
                # Calculate entropy of vote distribution
                vote_counts = Counter(predictions)
                total_votes = len(predictions)
                vote_probs = [count / total_votes for count in vote_counts.values()]
                disagreement = entropy(vote_probs + [1e-8] * (len(vote_probs)))  # Add epsilon
            
            elif self.disagreement_method == "consensus_entropy":
                # Average entropy of individual predictions
                avg_confidence = np.mean(confidences)
                disagreement = 1 - avg_confidence
            
            else:  # Default to vote entropy
                vote_counts = Counter(predictions)
                total_votes = len(predictions)
                vote_probs = [count / total_votes for count in vote_counts.values()]
                disagreement = entropy(vote_probs + [1e-8] * (len(vote_probs)))
            
            disagreements.append(disagreement)
        
        return np.array(disagreements)

class DensityWeightedSampling(QueryStrategy):
    """Density-weighted uncertainty sampling"""
    
    def __init__(self, density_method: str = "knn", n_neighbors: int = 5, 
                 uncertainty_strategy: UncertaintySampling = None):
        self.density_method = density_method
        self.n_neighbors = n_neighbors
        self.uncertainty_strategy = uncertainty_strategy or UncertaintySampling()
        self.feature_extractor = TfidfVectorizer(max_features=1000)
        self.is_fitted = False
    
    def select_samples(self, classifier, X_unlabeled: np.ndarray, 
                      X_labeled: np.ndarray, y_labeled: np.ndarray, 
                      n_samples: int) -> List[int]:
        """Select samples based on uncertainty weighted by density"""
        # Extract features
        if not self.is_fitted:
            all_data = np.concatenate([X_labeled, X_unlabeled])
            self.feature_extractor.fit(all_data)
            self.is_fitted = True
        
        X_unlabeled_features = self.feature_extractor.transform(X_unlabeled)
        X_labeled_features = self.feature_extractor.transform(X_labeled)
        
        # Calculate uncertainties
        uncertainties = self.uncertainty_strategy._calculate_uncertainties(classifier, X_unlabeled)
        
        # Calculate densities
        densities = self._calculate_densities(X_unlabeled_features, X_labeled_features)
        
        # Combine uncertainty and density
        combined_scores = uncertainties * densities
        
        # Select top samples
        selected_indices = np.argsort(combined_scores)[-n_samples:]
        return selected_indices.tolist()
    
    def _calculate_densities(self, X_unlabeled_features, X_labeled_features) -> np.ndarray:
        """Calculate density scores for unlabeled samples"""
        if self.density_method == "knn":
            return self._knn_density(X_unlabeled_features, X_labeled_features)
        else:
            return self._knn_density(X_unlabeled_features, X_labeled_features)
    
    def _knn_density(self, X_unlabeled_features, X_labeled_features) -> np.ndarray:
        """Calculate KNN-based density scores"""
        densities = []
        
        # Convert sparse matrices to dense if needed
        if hasattr(X_unlabeled_features, 'toarray'):
            X_unlabeled_dense = X_unlabeled_features.toarray()
        else:
            X_unlabeled_dense = X_unlabeled_features
        
        if hasattr(X_labeled_features, 'toarray'):
            X_labeled_dense = X_labeled_features.toarray()
        else:
            X_labeled_dense = X_labeled_features
        
        for i, sample in enumerate(X_unlabeled_dense):
            # Calculate distances to all other samples
            all_samples = np.vstack([X_labeled_dense, X_unlabeled_dense])
            distances = cdist([sample], all_samples)[0]
            
            # Get k nearest neighbors (excluding self)
            k_nearest_distances = np.sort(distances)[1:self.n_neighbors+1]
            
            # Density is inverse of average distance to k nearest neighbors
            avg_distance = np.mean(k_nearest_distances)
            density = 1.0 / (avg_distance + 1e-8)  # Add epsilon to avoid division by zero
            
            densities.append(density)
        
        return np.array(densities)

class ActiveLearningFramework:
    """Comprehensive active learning framework"""
    
    def __init__(self, config: ActiveLearningConfig):
        self.config = config
        self.strategies = self._initialize_strategies()
        self.learning_history = []
        self.performance_history = []
        
        # Feature extractor
        if config.feature_method == "tfidf":
            self.feature_extractor = TfidfVectorizer(max_features=config.max_features)
        else:
            self.feature_extractor = TfidfVectorizer(max_features=config.max_features)
    
    def _initialize_strategies(self) -> Dict[str, QueryStrategy]:
        """Initialize query strategies based on configuration"""
        strategies = {}
        
        if self.config.uncertainty_sampling:
            strategies['uncertainty'] = UncertaintySampling(self.config.uncertainty_method)
        
        if self.config.diversity_sampling:
            strategies['diversity'] = DiversitySampling(self.config.diversity_method)
        
        if self.config.committee_sampling:
            strategies['committee'] = CommitteeSampling(
                self.config.committee_size, 
                self.config.committee_disagreement_method
            )
        
        if self.config.density_weighted_sampling:
            strategies['density_weighted'] = DensityWeightedSampling(
                self.config.density_method, 
                self.config.density_neighbors
            )
        
        return strategies
    
    def run_active_learning(self, classifier, X_pool: np.ndarray, y_pool: np.ndarray, 
                           oracle_function: Optional[Callable] = None) -> Dict[str, Any]:
        """Run active learning process"""
        logger.info("Starting active learning process...")
        
        # Initialize with random labeled set
        labeled_indices, unlabeled_indices = self._initialize_labeled_set(X_pool, y_pool)
        
        results = {
            'strategy_performance': defaultdict(list),
            'learning_curves': defaultdict(list),
            'selected_samples': defaultdict(list),
            'final_performance': {},
            'config': self.config
        }
        
        # Run active learning for each strategy
        for strategy_name, strategy in self.strategies.items():
            logger.info(f"Running active learning with {strategy_name} strategy...")
            
            strategy_results = self._run_strategy(
                strategy, classifier, X_pool, y_pool, 
                labeled_indices.copy(), unlabeled_indices.copy(), oracle_function
            )
            
            results['strategy_performance'][strategy_name] = strategy_results['performance_history']
            results['learning_curves'][strategy_name] = strategy_results['learning_curve']
            results['selected_samples'][strategy_name] = strategy_results['selected_samples']
            results['final_performance'][strategy_name] = strategy_results['final_performance']
        
        # Save results
        if self.config.save_intermediate_results:
            self._save_results(results)
        
        # Plot learning curves
        if self.config.save_plots:
            self._plot_learning_curves(results)
        
        return results
    
    def _initialize_labeled_set(self, X_pool: np.ndarray, y_pool: np.ndarray) -> Tuple[List[int], List[int]]:
        """Initialize labeled and unlabeled sets"""
        # Stratified sampling for initial labeled set
        labeled_indices, unlabeled_indices = train_test_split(
            range(len(X_pool)), 
            test_size=len(X_pool) - self.config.initial_labeled_size,
            stratify=y_pool,
            random_state=42
        )
        
        return labeled_indices, unlabeled_indices
    
    def _run_strategy(self, strategy: QueryStrategy, classifier, X_pool: np.ndarray, y_pool: np.ndarray,
                     labeled_indices: List[int], unlabeled_indices: List[int], 
                     oracle_function: Optional[Callable] = None) -> Dict[str, Any]:
        """Run active learning with a specific strategy"""
        performance_history = []
        learning_curve = []
        selected_samples = []
        
        for iteration in range(self.config.max_iterations):
            # Get current labeled and unlabeled data
            X_labeled = X_pool[labeled_indices]
            y_labeled = y_pool[labeled_indices]
            X_unlabeled = X_pool[unlabeled_indices]
            
            if len(unlabeled_indices) == 0:
                logger.info(f"No more unlabeled samples available at iteration {iteration}")
                break
            
            # Train classifier on current labeled data
            try:
                if hasattr(classifier, 'fit'):
                    classifier.fit(X_labeled, y_labeled)
                elif hasattr(classifier, 'train'):
                    classifier.train(X_labeled, y_labeled)
            except Exception as e:
                logger.warning(f"Error training classifier: {str(e)}")
            
            # Evaluate current performance
            if iteration % self.config.evaluation_frequency == 0:
                performance = self._evaluate_classifier(classifier, X_pool, y_pool, labeled_indices)
                performance_history.append(performance)
                learning_curve.append(len(labeled_indices))
                
                logger.info(f"Iteration {iteration}: Labeled samples: {len(labeled_indices)}, "
                          f"Accuracy: {performance['accuracy']:.4f}")
                
                # Check stopping criterion
                if performance['accuracy'] >= self.config.stopping_threshold:
                    logger.info(f"Stopping criterion reached: accuracy {performance['accuracy']:.4f}")
                    break
            
            # Select samples using strategy
            try:
                query_size = min(self.config.query_batch_size, len(unlabeled_indices))
                selected_relative_indices = strategy.select_samples(
                    classifier, X_unlabeled, X_labeled, y_labeled, query_size
                )
                
                # Convert relative indices to absolute indices
                selected_absolute_indices = [unlabeled_indices[i] for i in selected_relative_indices 
                                           if i < len(unlabeled_indices)]
                
                selected_samples.extend(selected_absolute_indices)
                
                # Simulate oracle labeling (or use provided oracle function)
                if oracle_function:
                    new_labels = oracle_function(X_pool[selected_absolute_indices])
                else:
                    new_labels = y_pool[selected_absolute_indices]  # Use true labels
                
                # Update labeled and unlabeled sets
                labeled_indices.extend(selected_absolute_indices)
                unlabeled_indices = [idx for idx in unlabeled_indices if idx not in selected_absolute_indices]
                
            except Exception as e:
                logger.error(f"Error in sample selection: {str(e)}")
                break
        
        # Final evaluation
        final_performance = self._evaluate_classifier(classifier, X_pool, y_pool, labeled_indices)
        
        return {
            'performance_history': performance_history,
            'learning_curve': learning_curve,
            'selected_samples': selected_samples,
            'final_performance': final_performance,
            'final_labeled_size': len(labeled_indices)
        }
    
    def _evaluate_classifier(self, classifier, X_pool: np.ndarray, y_pool: np.ndarray, 
                           labeled_indices: List[int]) -> Dict[str, float]:
        """Evaluate classifier performance"""
        # Use remaining data as test set
        test_indices = [i for i in range(len(X_pool)) if i not in labeled_indices]
        
        if len(test_indices) == 0:
            return {'accuracy': 1.0, 'f1': 1.0, 'precision': 1.0, 'recall': 1.0}
        
        X_test = X_pool[test_indices]
        y_test = y_pool[test_indices]
        
        # Get predictions
        try:
            if hasattr(classifier, 'predict'):
                y_pred = classifier.predict(X_test)
            elif hasattr(classifier, 'classify'):
                y_pred = [classifier.classify(sample) for sample in X_test]
                # Handle tuple returns
                y_pred = [pred[0] if isinstance(pred, tuple) else pred for pred in y_pred]
            else:
                y_pred = [0] * len(y_test)  # Default prediction
            
            # Calculate metrics
            accuracy = accuracy_score(y_test, y_pred)
            f1 = f1_score(y_test, y_pred, average='weighted')
            precision = precision_score(y_test, y_pred, average='weighted')
            recall = recall_score(y_test, y_pred, average='weighted')
            
            return {
                'accuracy': accuracy,
                'f1': f1,
                'precision': precision,
                'recall': recall
            }
        
        except Exception as e:
            logger.error(f"Error evaluating classifier: {str(e)}")
            return {'accuracy': 0.0, 'f1': 0.0, 'precision': 0.0, 'recall': 0.0}
    
    def _plot_learning_curves(self, results: Dict[str, Any]):
        """Plot learning curves for all strategies"""
        plt.figure(figsize=(15, 10))
        
        # Plot accuracy curves
        plt.subplot(2, 2, 1)
        for strategy_name, performance_history in results['strategy_performance'].items():
            learning_curve = results['learning_curves'][strategy_name]
            accuracies = [perf['accuracy'] for perf in performance_history]
            plt.plot(learning_curve, accuracies, marker='o', label=strategy_name)
        
        plt.xlabel('Number of Labeled Samples')
        plt.ylabel('Accuracy')
        plt.title('Learning Curves - Accuracy')
        plt.legend()
        plt.grid(True, alpha=0.3)
        
        # Plot F1 curves
        plt.subplot(2, 2, 2)
        for strategy_name, performance_history in results['strategy_performance'].items():
            learning_curve = results['learning_curves'][strategy_name]
            f1_scores = [perf['f1'] for perf in performance_history]
            plt.plot(learning_curve, f1_scores, marker='s', label=strategy_name)
        
        plt.xlabel('Number of Labeled Samples')
        plt.ylabel('F1 Score')
        plt.title('Learning Curves - F1 Score')
        plt.legend()
        plt.grid(True, alpha=0.3)
        
        # Plot precision curves
        plt.subplot(2, 2, 3)
        for strategy_name, performance_history in results['strategy_performance'].items():
            learning_curve = results['learning_curves'][strategy_name]
            precisions = [perf['precision'] for perf in performance_history]
            plt.plot(learning_curve, precisions, marker='^', label=strategy_name)
        
        plt.xlabel('Number of Labeled Samples')
        plt.ylabel('Precision')
        plt.title('Learning Curves - Precision')
        plt.legend()
        plt.grid(True, alpha=0.3)
        
        # Plot recall curves
        plt.subplot(2, 2, 4)
        for strategy_name, performance_history in results['strategy_performance'].items():
            learning_curve = results['learning_curves'][strategy_name]
            recalls = [perf['recall'] for perf in performance_history]
            plt.plot(learning_curve, recalls, marker='d', label=strategy_name)
        
        plt.xlabel('Number of Labeled Samples')
        plt.ylabel('Recall')
        plt.title('Learning Curves - Recall')
        plt.legend()
        plt.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        # Save plot
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        plt.savefig(f"active_learning_curves_{timestamp}.png", dpi=300, bbox_inches='tight')
        logger.info(f"Learning curves saved to active_learning_curves_{timestamp}.png")
        
        plt.show()
    
    def _save_results(self, results: Dict[str, Any]):
        """Save active learning results"""
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        
        # Convert results to JSON-serializable format
        json_results = {
            'strategy_performance': dict(results['strategy_performance']),
            'learning_curves': dict(results['learning_curves']),
            'final_performance': results['final_performance'],
            'config': {
                'initial_labeled_size': self.config.initial_labeled_size,
                'query_batch_size': self.config.query_batch_size,
                'max_iterations': self.config.max_iterations,
                'stopping_threshold': self.config.stopping_threshold,
                'uncertainty_method': self.config.uncertainty_method,
                'diversity_method': self.config.diversity_method,
                'committee_size': self.config.committee_size
            }
        }
        
        with open(f"active_learning_results_{timestamp}.json", 'w') as f:
            json.dump(json_results, f, indent=2)
        
        logger.info(f"Active learning results saved to active_learning_results_{timestamp}.json")

def main():
    """Demonstration of active learning framework"""
    # Configuration
    config = ActiveLearningConfig(
        uncertainty_sampling=True,
        diversity_sampling=True,
        committee_sampling=True,
        density_weighted_sampling=True,
        initial_labeled_size=20,
        query_batch_size=5,
        max_iterations=10,
        stopping_threshold=0.90,
        uncertainty_method="entropy",
        diversity_method="kmeans",
        committee_size=3,
        save_intermediate_results=True,
        save_plots=True
    )
    
    # Initialize active learning framework
    al_framework = ActiveLearningFramework(config)
    
    logger.info("Active learning framework initialized!")
    logger.info("To use this framework:")
    logger.info("1. Prepare your data pool (X_pool, y_pool)")
    logger.info("2. Call al_framework.run_active_learning(classifier, X_pool, y_pool)")
    logger.info("3. Optionally provide an oracle function for labeling")
    logger.info("4. Results will include learning curves and performance comparisons")
    
    return al_framework

if __name__ == "__main__":
    al_framework = main()