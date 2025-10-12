import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, brier_score_loss, log_loss
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from scipy import optimize
import matplotlib.pyplot as plt
import seaborn as sns
from typing import List, Dict, Tuple, Optional, Any, Callable
import json
import pickle
from datetime import datetime
import logging
from dataclasses import dataclass
from collections import defaultdict
import warnings
warnings.filterwarnings('ignore')

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

@dataclass
class CalibrationConfig:
    """Configuration for confidence calibration"""
    calibration_method: str = "platt"  # "platt", "isotonic", "temperature", "beta", "ensemble"
    temperature_scaling: bool = True
    platt_scaling: bool = True
    isotonic_regression: bool = True
    beta_calibration: bool = True
    ensemble_calibration: bool = True
    validation_split: float = 0.2
    n_bins: int = 10
    save_calibration_plots: bool = True
    save_calibrated_models: bool = True
    cross_validation_folds: int = 5
    optimization_method: str = "bfgs"  # "bfgs", "nelder-mead", "powell"
    early_stopping_patience: int = 10
    learning_rate: float = 0.001
    max_iterations: int = 1000

class TemperatureScaling(nn.Module):
    """Temperature scaling for neural network calibration"""
    
    def __init__(self, temperature: float = 1.0):
        super(TemperatureScaling, self).__init__()
        self.temperature = nn.Parameter(torch.ones(1) * temperature)
    
    def forward(self, logits):
        """Apply temperature scaling to logits"""
        return logits / self.temperature
    
    def fit(self, logits, labels, lr=0.01, max_iter=50):
        """Fit temperature parameter using validation data"""
        optimizer = optim.LBFGS([self.temperature], lr=lr, max_iter=max_iter)
        criterion = nn.CrossEntropyLoss()
        
        def eval_loss():
            optimizer.zero_grad()
            loss = criterion(self.forward(logits), labels)
            loss.backward()
            return loss
        
        optimizer.step(eval_loss)
        
        return self.temperature.item()

class PlattScaling:
    """Platt scaling for probability calibration"""
    
    def __init__(self):
        self.sigmoid = LogisticRegression()
    
    def fit(self, confidences: np.ndarray, labels: np.ndarray):
        """Fit Platt scaling parameters"""
        # Convert confidences to decision values (inverse sigmoid)
        decision_values = np.log(confidences / (1 - confidences + 1e-8))
        decision_values = decision_values.reshape(-1, 1)
        
        self.sigmoid.fit(decision_values, labels)
    
    def predict_proba(self, confidences: np.ndarray) -> np.ndarray:
        """Apply Platt scaling to confidences"""
        decision_values = np.log(confidences / (1 - confidences + 1e-8))
        decision_values = decision_values.reshape(-1, 1)
        
        return self.sigmoid.predict_proba(decision_values)[:, 1]

class BetaCalibration:
    """Beta calibration for probability calibration"""
    
    def __init__(self):
        self.a = 1.0
        self.b = 1.0
        self.c = 0.0
    
    def fit(self, confidences: np.ndarray, labels: np.ndarray):
        """Fit beta calibration parameters"""
        def negative_log_likelihood(params):
            a, b, c = params
            if a <= 0 or b <= 0:
                return np.inf
            
            # Beta calibration formula
            calibrated_probs = c + (1 - c) * (confidences ** a) / ((confidences ** a) + ((1 - confidences) ** b))
            calibrated_probs = np.clip(calibrated_probs, 1e-8, 1 - 1e-8)
            
            # Negative log-likelihood
            nll = -np.sum(labels * np.log(calibrated_probs) + (1 - labels) * np.log(1 - calibrated_probs))
            return nll
        
        # Optimize parameters
        initial_params = [1.0, 1.0, 0.0]
        bounds = [(0.1, 10), (0.1, 10), (0, 0.5)]
        
        result = optimize.minimize(
            negative_log_likelihood,
            initial_params,
            bounds=bounds,
            method='L-BFGS-B'
        )
        
        if result.success:
            self.a, self.b, self.c = result.x
        else:
            logger.warning("Beta calibration optimization failed, using default parameters")
    
    def predict_proba(self, confidences: np.ndarray) -> np.ndarray:
        """Apply beta calibration to confidences"""
        calibrated_probs = self.c + (1 - self.c) * (confidences ** self.a) / (
            (confidences ** self.a) + ((1 - confidences) ** self.b)
        )
        return np.clip(calibrated_probs, 1e-8, 1 - 1e-8)

class CalibrationMetrics:
    """Metrics for evaluating calibration quality"""
    
    @staticmethod
    def expected_calibration_error(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> float:
        """Calculate Expected Calibration Error (ECE)"""
        bin_boundaries = np.linspace(0, 1, n_bins + 1)
        bin_lowers = bin_boundaries[:-1]
        bin_uppers = bin_boundaries[1:]
        
        ece = 0
        for bin_lower, bin_upper in zip(bin_lowers, bin_uppers):
            # Find samples in this bin
            in_bin = (y_prob > bin_lower) & (y_prob <= bin_upper)
            prop_in_bin = in_bin.mean()
            
            if prop_in_bin > 0:
                accuracy_in_bin = y_true[in_bin].mean()
                avg_confidence_in_bin = y_prob[in_bin].mean()
                ece += np.abs(avg_confidence_in_bin - accuracy_in_bin) * prop_in_bin
        
        return ece
    
    @staticmethod
    def maximum_calibration_error(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> float:
        """Calculate Maximum Calibration Error (MCE)"""
        bin_boundaries = np.linspace(0, 1, n_bins + 1)
        bin_lowers = bin_boundaries[:-1]
        bin_uppers = bin_boundaries[1:]
        
        mce = 0
        for bin_lower, bin_upper in zip(bin_lowers, bin_uppers):
            in_bin = (y_prob > bin_lower) & (y_prob <= bin_upper)
            prop_in_bin = in_bin.mean()
            
            if prop_in_bin > 0:
                accuracy_in_bin = y_true[in_bin].mean()
                avg_confidence_in_bin = y_prob[in_bin].mean()
                mce = max(mce, np.abs(avg_confidence_in_bin - accuracy_in_bin))
        
        return mce
    
    @staticmethod
    def reliability_diagram_data(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Generate data for reliability diagram"""
        bin_boundaries = np.linspace(0, 1, n_bins + 1)
        bin_lowers = bin_boundaries[:-1]
        bin_uppers = bin_boundaries[1:]
        
        bin_centers = []
        bin_accuracies = []
        bin_counts = []
        
        for bin_lower, bin_upper in zip(bin_lowers, bin_uppers):
            in_bin = (y_prob > bin_lower) & (y_prob <= bin_upper)
            prop_in_bin = in_bin.mean()
            
            if prop_in_bin > 0:
                accuracy_in_bin = y_true[in_bin].mean()
                avg_confidence_in_bin = y_prob[in_bin].mean()
                count_in_bin = in_bin.sum()
                
                bin_centers.append(avg_confidence_in_bin)
                bin_accuracies.append(accuracy_in_bin)
                bin_counts.append(count_in_bin)
        
        return np.array(bin_centers), np.array(bin_accuracies), np.array(bin_counts)

class ConfidenceCalibrationSystem:
    """Comprehensive confidence calibration system"""
    
    def __init__(self, config: CalibrationConfig):
        self.config = config
        self.calibrators = {}
        self.calibration_results = {}
        self.metrics = CalibrationMetrics()
        
        # Device for neural network components
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        logger.info(f"Using device: {self.device}")
    
    def prepare_calibration_data(self, classifier, X_cal: np.ndarray, y_cal: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Prepare calibration data from classifier outputs"""
        confidences = []
        predictions = []
        
        for i, sample in enumerate(X_cal):
            try:
                if hasattr(classifier, 'predict_proba'):
                    proba = classifier.predict_proba([sample])[0]
                    conf = np.max(proba)
                    pred = np.argmax(proba)
                elif hasattr(classifier, 'classify'):
                    result = classifier.classify(sample)
                    if isinstance(result, tuple):
                        pred, conf = result
                    else:
                        pred, conf = result, 0.5
                else:
                    pred = classifier.predict([sample])[0]
                    conf = 0.5  # Default confidence
                
                confidences.append(conf)
                predictions.append(pred)
            except Exception as e:
                logger.warning(f"Error processing sample {i}: {str(e)}")
                confidences.append(0.5)
                predictions.append(0)
        
        # Convert to binary classification problem (correct vs incorrect)
        binary_labels = (np.array(predictions) == y_cal).astype(int)
        
        return np.array(confidences), binary_labels
    
    def fit_temperature_scaling(self, classifier, X_cal: np.ndarray, y_cal: np.ndarray) -> TemperatureScaling:
        """Fit temperature scaling calibrator"""
        logger.info("Fitting temperature scaling...")
        
        # Get logits from classifier (this would need to be adapted based on your classifier)
        # For demonstration, we'll use a placeholder
        confidences, binary_labels = self.prepare_calibration_data(classifier, X_cal, y_cal)
        
        # Convert confidences to logits (approximate)
        logits = np.log(confidences / (1 - confidences + 1e-8))
        logits_tensor = torch.FloatTensor(logits.reshape(-1, 1)).to(self.device)
        labels_tensor = torch.LongTensor(binary_labels).to(self.device)
        
        # Fit temperature scaling
        temp_scaler = TemperatureScaling().to(self.device)
        optimal_temp = temp_scaler.fit(logits_tensor, labels_tensor)
        
        logger.info(f"Optimal temperature: {optimal_temp:.4f}")
        return temp_scaler
    
    def fit_platt_scaling(self, classifier, X_cal: np.ndarray, y_cal: np.ndarray) -> PlattScaling:
        """Fit Platt scaling calibrator"""
        logger.info("Fitting Platt scaling...")
        
        confidences, binary_labels = self.prepare_calibration_data(classifier, X_cal, y_cal)
        
        platt_scaler = PlattScaling()
        platt_scaler.fit(confidences, binary_labels)
        
        return platt_scaler
    
    def fit_isotonic_regression(self, classifier, X_cal: np.ndarray, y_cal: np.ndarray) -> IsotonicRegression:
        """Fit isotonic regression calibrator"""
        logger.info("Fitting isotonic regression...")
        
        confidences, binary_labels = self.prepare_calibration_data(classifier, X_cal, y_cal)
        
        isotonic_scaler = IsotonicRegression(out_of_bounds='clip')
        isotonic_scaler.fit(confidences, binary_labels)
        
        return isotonic_scaler
    
    def fit_beta_calibration(self, classifier, X_cal: np.ndarray, y_cal: np.ndarray) -> BetaCalibration:
        """Fit beta calibration"""
        logger.info("Fitting beta calibration...")
        
        confidences, binary_labels = self.prepare_calibration_data(classifier, X_cal, y_cal)
        
        beta_scaler = BetaCalibration()
        beta_scaler.fit(confidences, binary_labels)
        
        logger.info(f"Beta parameters: a={beta_scaler.a:.4f}, b={beta_scaler.b:.4f}, c={beta_scaler.c:.4f}")
        return beta_scaler
    
    def fit_ensemble_calibration(self, classifier, X_cal: np.ndarray, y_cal: np.ndarray) -> Dict[str, Any]:
        """Fit ensemble of calibration methods"""
        logger.info("Fitting ensemble calibration...")
        
        # Fit individual calibrators
        calibrators = {}
        
        if self.config.platt_scaling:
            calibrators['platt'] = self.fit_platt_scaling(classifier, X_cal, y_cal)
        
        if self.config.isotonic_regression:
            calibrators['isotonic'] = self.fit_isotonic_regression(classifier, X_cal, y_cal)
        
        if self.config.beta_calibration:
            calibrators['beta'] = self.fit_beta_calibration(classifier, X_cal, y_cal)
        
        # Evaluate each calibrator on validation set
        try:
            X_cal_train, X_cal_val, y_cal_train, y_cal_val = train_test_split(
                X_cal, y_cal, test_size=0.3, random_state=42, stratify=y_cal
            )
        except ValueError as e:
            # Fallback to non-stratified split if stratification fails
            logger.warning(f"Stratified split failed in ensemble calibration: {e}. Using non-stratified split.")
            X_cal_train, X_cal_val, y_cal_train, y_cal_val = train_test_split(
                X_cal, y_cal, test_size=0.3, random_state=42
            )
        
        calibrator_scores = {}
        for name, calibrator in calibrators.items():
            # Get calibrated confidences
            confidences, binary_labels = self.prepare_calibration_data(classifier, X_cal_val, y_cal_val)
            
            if name == 'platt':
                calibrated_probs = calibrator.predict_proba(confidences)
            elif name == 'isotonic':
                calibrated_probs = calibrator.predict(confidences)
            elif name == 'beta':
                calibrated_probs = calibrator.predict_proba(confidences)
            
            # Calculate calibration metrics
            ece = self.metrics.expected_calibration_error(binary_labels, calibrated_probs)
            brier = brier_score_loss(binary_labels, calibrated_probs)
            
            calibrator_scores[name] = {
                'ece': ece,
                'brier_score': brier,
                'combined_score': ece + brier  # Simple combination
            }
        
        # Select best calibrator
        best_calibrator = min(calibrator_scores.keys(), 
                            key=lambda x: calibrator_scores[x]['combined_score'])
        
        logger.info(f"Best calibrator: {best_calibrator}")
        logger.info(f"Calibrator scores: {calibrator_scores}")
        
        return {
            'calibrators': calibrators,
            'scores': calibrator_scores,
            'best_calibrator': best_calibrator
        }
    
    def calibrate_classifier(self, classifier, X_cal: np.ndarray, y_cal: np.ndarray) -> Dict[str, Any]:
        """Main calibration method"""
        logger.info(f"Starting calibration with method: {self.config.calibration_method}")
        
        calibration_results = {
            'method': self.config.calibration_method,
            'calibrators': {},
            'metrics': {},
            'original_metrics': {}
        }
        
        # Split calibration data
        try:
            X_train, X_test, y_train, y_test = train_test_split(
                X_cal, y_cal, test_size=self.config.validation_split, 
                random_state=42, stratify=y_cal
            )
        except ValueError as e:
            # Fallback to non-stratified split if stratification fails
            logger.warning(f"Stratified split failed: {e}. Using non-stratified split.")
            X_train, X_test, y_train, y_test = train_test_split(
                X_cal, y_cal, test_size=self.config.validation_split, 
                random_state=42
            )
        
        # Get original (uncalibrated) metrics
        orig_confidences, orig_binary_labels = self.prepare_calibration_data(classifier, X_test, y_test)
        
        # Check if we have at least 2 classes for calibration
        unique_classes = np.unique(orig_binary_labels)
        if len(unique_classes) < 2:
            logger.warning(f"Insufficient classes for calibration: {unique_classes}. Skipping calibration.")
            return {
                'method': self.config.calibration_method,
                'calibrators': {},
                'metrics': {},
                'original_metrics': {'ece': 0.0, 'mce': 0.0, 'brier_score': 0.0, 'accuracy': 1.0},
                'warning': 'Insufficient classes for calibration'
            }
        
        original_metrics = {
            'ece': self.metrics.expected_calibration_error(orig_binary_labels, orig_confidences),
            'mce': self.metrics.maximum_calibration_error(orig_binary_labels, orig_confidences),
            'brier_score': brier_score_loss(orig_binary_labels, orig_confidences),
            'accuracy': accuracy_score(orig_binary_labels, (orig_confidences > 0.5).astype(int))
        }
        
        calibration_results['original_metrics'] = original_metrics
        logger.info(f"Original ECE: {original_metrics['ece']:.4f}")
        
        # Fit calibrators based on configuration
        if self.config.calibration_method == "temperature" and self.config.temperature_scaling:
            calibrator = self.fit_temperature_scaling(classifier, X_train, y_train)
            calibration_results['calibrators']['temperature'] = calibrator
        
        elif self.config.calibration_method == "platt" and self.config.platt_scaling:
            calibrator = self.fit_platt_scaling(classifier, X_train, y_train)
            calibration_results['calibrators']['platt'] = calibrator
        
        elif self.config.calibration_method == "isotonic" and self.config.isotonic_regression:
            calibrator = self.fit_isotonic_regression(classifier, X_train, y_train)
            calibration_results['calibrators']['isotonic'] = calibrator
        
        elif self.config.calibration_method == "beta" and self.config.beta_calibration:
            calibrator = self.fit_beta_calibration(classifier, X_train, y_train)
            calibration_results['calibrators']['beta'] = calibrator
        
        elif self.config.calibration_method == "ensemble" and self.config.ensemble_calibration:
            ensemble_result = self.fit_ensemble_calibration(classifier, X_train, y_train)
            calibration_results['calibrators'] = ensemble_result['calibrators']
            calibration_results['ensemble_info'] = {
                'scores': ensemble_result['scores'],
                'best_calibrator': ensemble_result['best_calibrator']
            }
        
        # Evaluate calibrated performance
        calibrated_metrics = self.evaluate_calibration(classifier, calibration_results, X_test, y_test)
        calibration_results['metrics'] = calibrated_metrics
        
        # Store results
        self.calibration_results[id(classifier)] = calibration_results
        
        return calibration_results
    
    def evaluate_calibration(self, classifier, calibration_results: Dict[str, Any], 
                           X_test: np.ndarray, y_test: np.ndarray) -> Dict[str, float]:
        """Evaluate calibration performance"""
        confidences, binary_labels = self.prepare_calibration_data(classifier, X_test, y_test)
        
        # Apply calibration based on method
        if self.config.calibration_method == "ensemble":
            best_calibrator_name = calibration_results['ensemble_info']['best_calibrator']
            calibrator = calibration_results['calibrators'][best_calibrator_name]
            
            if best_calibrator_name == 'platt':
                calibrated_probs = calibrator.predict_proba(confidences)
            elif best_calibrator_name == 'isotonic':
                calibrated_probs = calibrator.predict(confidences)
            elif best_calibrator_name == 'beta':
                calibrated_probs = calibrator.predict_proba(confidences)
        else:
            calibrator = list(calibration_results['calibrators'].values())[0]
            
            if self.config.calibration_method == "platt":
                calibrated_probs = calibrator.predict_proba(confidences)
            elif self.config.calibration_method == "isotonic":
                calibrated_probs = calibrator.predict(confidences)
            elif self.config.calibration_method == "beta":
                calibrated_probs = calibrator.predict_proba(confidences)
            else:  # temperature or other
                calibrated_probs = confidences  # Placeholder
        
        # Calculate calibrated metrics
        calibrated_metrics = {
            'ece': self.metrics.expected_calibration_error(binary_labels, calibrated_probs),
            'mce': self.metrics.maximum_calibration_error(binary_labels, calibrated_probs),
            'brier_score': brier_score_loss(binary_labels, calibrated_probs),
            'accuracy': accuracy_score(binary_labels, (calibrated_probs > 0.5).astype(int))
        }
        
        logger.info(f"Calibrated ECE: {calibrated_metrics['ece']:.4f}")
        logger.info(f"ECE improvement: {calibration_results['original_metrics']['ece'] - calibrated_metrics['ece']:.4f}")
        
        return calibrated_metrics
    
    def plot_reliability_diagram(self, classifier, X_test: np.ndarray, y_test: np.ndarray, 
                                save_path: Optional[str] = None):
        """Plot reliability diagram before and after calibration"""
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
        
        # Original confidences
        orig_confidences, binary_labels = self.prepare_calibration_data(classifier, X_test, y_test)
        
        # Get reliability diagram data
        bin_centers, bin_accuracies, bin_counts = self.metrics.reliability_diagram_data(
            binary_labels, orig_confidences, self.config.n_bins
        )
        
        # Plot original
        ax1.plot([0, 1], [0, 1], 'k--', label='Perfect Calibration')
        ax1.bar(bin_centers, bin_accuracies, width=0.08, alpha=0.7, 
               label=f'Original (ECE: {self.metrics.expected_calibration_error(binary_labels, orig_confidences):.3f})')
        ax1.set_xlabel('Mean Predicted Probability')
        ax1.set_ylabel('Fraction of Positives')
        ax1.set_title('Original Calibration')
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        
        # Plot calibrated (if available)
        classifier_id = id(classifier)
        if classifier_id in self.calibration_results:
            calibration_result = self.calibration_results[classifier_id]
            
            # Apply calibration
            if self.config.calibration_method == "ensemble":
                best_calibrator_name = calibration_result['ensemble_info']['best_calibrator']
                calibrator = calibration_result['calibrators'][best_calibrator_name]
                
                if best_calibrator_name == 'platt':
                    calibrated_probs = calibrator.predict_proba(orig_confidences)
                elif best_calibrator_name == 'isotonic':
                    calibrated_probs = calibrator.predict(orig_confidences)
                elif best_calibrator_name == 'beta':
                    calibrated_probs = calibrator.predict_proba(orig_confidences)
            else:
                calibrator = list(calibration_result['calibrators'].values())[0]
                
                if self.config.calibration_method == "platt":
                    calibrated_probs = calibrator.predict_proba(orig_confidences)
                elif self.config.calibration_method == "isotonic":
                    calibrated_probs = calibrator.predict(orig_confidences)
                elif self.config.calibration_method == "beta":
                    calibrated_probs = calibrator.predict_proba(orig_confidences)
                else:
                    calibrated_probs = orig_confidences
            
            # Get calibrated reliability diagram data
            cal_bin_centers, cal_bin_accuracies, cal_bin_counts = self.metrics.reliability_diagram_data(
                binary_labels, calibrated_probs, self.config.n_bins
            )
            
            # Plot calibrated
            ax2.plot([0, 1], [0, 1], 'k--', label='Perfect Calibration')
            ax2.bar(cal_bin_centers, cal_bin_accuracies, width=0.08, alpha=0.7,
                   label=f'Calibrated (ECE: {self.metrics.expected_calibration_error(binary_labels, calibrated_probs):.3f})')
            ax2.set_xlabel('Mean Predicted Probability')
            ax2.set_ylabel('Fraction of Positives')
            ax2.set_title(f'Calibrated ({self.config.calibration_method.title()})')
            ax2.legend()
            ax2.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            logger.info(f"Reliability diagram saved to {save_path}")
        
        plt.show()
    
    def save_calibration_results(self, save_path: Optional[str] = None):
        """Save calibration results and models"""
        if save_path is None:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            save_path = f"calibration_results_{timestamp}"
        
        # Save results as JSON (excluding non-serializable objects)
        results_for_json = {}
        for classifier_id, results in self.calibration_results.items():
            results_copy = results.copy()
            results_copy.pop('calibrators', None)  # Remove non-serializable calibrators
            results_for_json[str(classifier_id)] = results_copy
        
        with open(f"{save_path}.json", 'w') as f:
            json.dump(results_for_json, f, indent=2)
        
        # Save calibrators as pickle
        if self.config.save_calibrated_models:
            with open(f"{save_path}_calibrators.pkl", 'wb') as f:
                pickle.dump(self.calibration_results, f)
        
        logger.info(f"Calibration results saved to {save_path}")

def main():
    """Demonstration of confidence calibration system"""
    # Configuration
    config = CalibrationConfig(
        calibration_method="ensemble",
        temperature_scaling=True,
        platt_scaling=True,
        isotonic_regression=True,
        beta_calibration=True,
        ensemble_calibration=True,
        n_bins=10,
        save_calibration_plots=True,
        save_calibrated_models=True
    )
    
    # Initialize calibration system
    calibration_system = ConfidenceCalibrationSystem(config)
    
    logger.info("Confidence calibration system initialized!")
    logger.info("To use this system:")
    logger.info("1. Call calibration_system.calibrate_classifier(classifier, X_cal, y_cal)")
    logger.info("2. Use calibration_system.plot_reliability_diagram() to visualize results")
    logger.info("3. Save results with calibration_system.save_calibration_results()")
    
    return calibration_system

if __name__ == "__main__":
    calibration_system = main()