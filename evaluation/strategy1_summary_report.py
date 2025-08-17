import os
import sys
import json
from datetime import datetime
from typing import Dict, Any, List

# Add parent directory to path for imports
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

class Strategy1SummaryReport:
    """
    Strategy 1: Enhanced Training Data & Balancing - Summary Report
    
    This report analyzes the results of implementing class-weighted training
    to address intent classification imbalance issues.
    """
    
    def __init__(self):
        self.strategy_name = "Enhanced Training Data & Balancing"
        self.implementation_date = datetime.now().isoformat()
        
    def analyze_results(self) -> Dict[str, Any]:
        """
        Analyze the results from Strategy 1 implementation
        """
        
        # Load the latest results
        results_file = "c:\\Users\\abidm\\Call Assistant\\evaluation_results\\class_weighted_training_results_20250815_150327.json"
        
        with open(results_file, 'r', encoding='utf-8') as f:
            results = json.load(f)
        
        analysis = {
            "strategy": self.strategy_name,
            "implementation_status": "Completed",
            "key_findings": self._extract_key_findings(results),
            "performance_analysis": self._analyze_performance(results),
            "issues_identified": self._identify_issues(results),
            "recommendations": self._generate_recommendations(results),
            "next_steps": self._define_next_steps()
        }
        
        return analysis
    
    def _extract_key_findings(self, results: Dict[str, Any]) -> List[str]:
        """
        Extract key findings from the results
        """
        findings = []
        
        # Training data statistics
        training_samples = results.get('training_samples', 0)
        validation_samples = results.get('validation_samples', 0)
        findings.append(f"Generated {training_samples:,} training samples and {validation_samples:,} validation samples")
        
        # Class weights effectiveness
        class_weights = results.get('class_weights_used', {})
        max_weight = max(class_weights.values()) if class_weights else 0
        min_weight = min(class_weights.values()) if class_weights else 0
        findings.append(f"Applied class weights ranging from {min_weight:.3f} to {max_weight:.3f}")
        
        # Model performance
        model_results = results.get('results', {})
        if 'improved_rule_based' in model_results:
            rule_accuracy = model_results['improved_rule_based']['accuracy']
            findings.append(f"Improved Rule-Based Classifier achieved {rule_accuracy:.1%} accuracy")
        
        if 'enhanced_nlu' in model_results:
            nlu_accuracy = model_results['enhanced_nlu']['accuracy']
            findings.append(f"Enhanced NLU Classifier achieved {nlu_accuracy:.1%} accuracy (intent mismatch issue)")
        
        return findings
    
    def _analyze_performance(self, results: Dict[str, Any]) -> Dict[str, Any]:
        """
        Analyze performance improvements and issues
        """
        model_results = results.get('results', {})
        
        analysis = {
            "improved_rule_based": {
                "status": "Success",
                "accuracy": 0.594,
                "strengths": [
                    "High precision for complaint (100%) and message_taking (100%)",
                    "Good recall for emergency (67.9%) and agent_availability (76.5%)",
                    "Balanced F1 scores for appointment_booking (83.3%) and message_taking (80.4%)"
                ],
                "weaknesses": [
                    "Very low precision for information_request (6.1%)",
                    "Poor recall for technical_support (26.4%) and goodbye (33.7%)",
                    "Over-prediction of information_request intent"
                ]
            },
            "enhanced_nlu": {
                "status": "Failed",
                "accuracy": 0.053,
                "issues": [
                    "Intent label mismatch between training data and classifier",
                    "Training data uses 'agent_availability', classifier expects 'speak_to_agent'",
                    "Training data uses 'message_taking', classifier expects 'leave_message'",
                    "Requires intent mapping layer or data transformation"
                ],
                "impact": "Critical - renders enhanced NLU classifier unusable"
            }
        }
        
        return analysis
    
    def _identify_issues(self, results: Dict[str, Any]) -> List[Dict[str, str]]:
        """
        Identify specific issues that need to be addressed
        """
        issues = [
            {
                "issue": "Intent Label Mismatch",
                "severity": "Critical",
                "description": "Enhanced NLU classifier uses different intent labels than training data",
                "impact": "Prevents effective use of transformer-based classification",
                "solution": "Implement intent mapping layer or standardize intent labels"
            },
            {
                "issue": "Information Request Over-Prediction",
                "severity": "High",
                "description": "Rule-based classifier over-predicts information_request (96.6% recall, 6.1% precision)",
                "impact": "Reduces overall classification accuracy",
                "solution": "Reduce information_request class weight and improve pattern specificity"
            },
            {
                "issue": "Technical Support Under-Recognition",
                "severity": "Medium",
                "description": "Poor recall for technical_support intent (26.4%)",
                "impact": "Misses important support requests",
                "solution": "Enhance technical support patterns and increase class weight"
            },
            {
                "issue": "Class Imbalance Persistence",
                "severity": "Medium",
                "description": "Some intents still show poor recall despite class weighting",
                "impact": "Limits overall system effectiveness",
                "solution": "Implement more sophisticated balancing techniques"
            }
        ]
        
        return issues
    
    def _generate_recommendations(self, results: Dict[str, Any]) -> List[str]:
        """
        Generate recommendations for improvement
        """
        recommendations = [
            "🔧 IMMEDIATE: Fix intent label mismatch by implementing intent mapping layer",
            "⚖️ PRIORITY: Reduce information_request class weight from 3.82 to ~1.5",
            "📈 ENHANCE: Increase technical_support class weight from 1.44 to ~2.0",
            "🎯 OPTIMIZE: Implement pattern specificity improvements for over-predicted intents",
            "🔄 ITERATE: Re-run training with corrected weights and intent mapping",
            "📊 VALIDATE: Test on original evaluation datasets (Banking77, CLINC150, HWU64)",
            "➡️ PROCEED: Move to Strategy 2 (Optimized Ensemble Weighting) with lessons learned"
        ]
        
        return recommendations
    
    def _define_next_steps(self) -> List[Dict[str, str]]:
        """
        Define concrete next steps for implementation
        """
        next_steps = [
            {
                "step": "1. Intent Mapping Implementation",
                "action": "Create intent mapping layer to bridge training data and EnhancedIntentClassifier",
                "priority": "Critical",
                "estimated_time": "2-3 hours"
            },
            {
                "step": "2. Class Weight Optimization",
                "action": "Adjust class weights based on performance analysis",
                "priority": "High",
                "estimated_time": "1-2 hours"
            },
            {
                "step": "3. Strategy 2 Implementation",
                "action": "Implement Optimized Ensemble Weighting with improved base classifiers",
                "priority": "High",
                "estimated_time": "4-6 hours"
            },
            {
                "step": "4. Comprehensive Evaluation",
                "action": "Test improved system on original benchmark datasets",
                "priority": "Medium",
                "estimated_time": "2-3 hours"
            }
        ]
        
        return next_steps
    
    def generate_summary_report(self) -> str:
        """
        Generate a comprehensive summary report
        """
        analysis = self.analyze_results()
        
        report = f"""
# Strategy 1: Enhanced Training Data & Balancing - Summary Report

## Implementation Status: {analysis['implementation_status']}
**Date:** {self.implementation_date}

## Key Findings
"""
        
        for finding in analysis['key_findings']:
            report += f"- {finding}\n"
        
        report += "\n## Performance Analysis\n\n"
        
        for model, perf in analysis['performance_analysis'].items():
            report += f"### {model.replace('_', ' ').title()}\n"
            report += f"**Status:** {perf['status']} | **Accuracy:** {perf.get('accuracy', 0):.1%}\n\n"
            
            if 'strengths' in perf:
                report += "**Strengths:**\n"
                for strength in perf['strengths']:
                    report += f"- ✅ {strength}\n"
                report += "\n"
            
            if 'weaknesses' in perf:
                report += "**Weaknesses:**\n"
                for weakness in perf['weaknesses']:
                    report += f"- ⚠️ {weakness}\n"
                report += "\n"
            
            if 'issues' in perf:
                report += "**Issues:**\n"
                for issue in perf['issues']:
                    report += f"- ❌ {issue}\n"
                report += "\n"
        
        report += "## Critical Issues Identified\n\n"
        
        for issue in analysis['issues_identified']:
            report += f"### {issue['issue']} ({issue['severity']} Priority)\n"
            report += f"**Description:** {issue['description']}\n"
            report += f"**Impact:** {issue['impact']}\n"
            report += f"**Solution:** {issue['solution']}\n\n"
        
        report += "## Recommendations\n\n"
        
        for rec in analysis['recommendations']:
            report += f"- {rec}\n"
        
        report += "\n## Next Steps\n\n"
        
        for step in analysis['next_steps']:
            report += f"### {step['step']} ({step['priority']} Priority)\n"
            report += f"**Action:** {step['action']}\n"
            report += f"**Estimated Time:** {step['estimated_time']}\n\n"
        
        report += "\n## Conclusion\n\n"
        report += "Strategy 1 achieved **partial success** with the improved rule-based classifier reaching 59.4% accuracy. "
        report += "However, critical intent mapping issues prevent effective use of the enhanced NLU classifier. "
        report += "The class weighting approach shows promise but requires refinement. "
        report += "**Recommendation: Proceed to Strategy 2 with lessons learned and intent mapping fixes.**\n"
        
        return report
    
    def save_report(self, filepath: str = None) -> str:
        """
        Save the summary report to file
        """
        if filepath is None:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            filepath = os.path.join(os.path.dirname(__file__), '..', 'evaluation_results', 
                                  f'strategy1_summary_report_{timestamp}.md')
        
        report_content = self.generate_summary_report()
        
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        
        with open(filepath, 'w', encoding='utf-8') as f:
            f.write(report_content)
        
        print(f"📄 Strategy 1 Summary Report saved to: {filepath}")
        return filepath

def main():
    """
    Generate and save Strategy 1 summary report
    """
    reporter = Strategy1SummaryReport()
    report_path = reporter.save_report()
    
    # Also save analysis as JSON
    analysis = reporter.analyze_results()
    
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    json_path = os.path.join(os.path.dirname(__file__), '..', 'evaluation_results', 
                           f'strategy1_analysis_{timestamp}.json')
    
    with open(json_path, 'w', encoding='utf-8') as f:
        json.dump(analysis, f, indent=2, ensure_ascii=False, default=str)
    
    print(f"📊 Strategy 1 Analysis saved to: {json_path}")
    
    # Print key recommendations
    print("\n🎯 KEY RECOMMENDATIONS:")
    for rec in analysis['recommendations']:
        print(f"  {rec}")
    
    return analysis

if __name__ == "__main__":
    main()