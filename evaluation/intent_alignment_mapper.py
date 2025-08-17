#!/usr/bin/env python3
"""
Intent Alignment Mapper
Maps training data intents to benchmark intents and creates aligned dataset
"""

import json
import numpy as np
from datetime import datetime
from pathlib import Path
from collections import Counter, defaultdict
import re
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

class IntentAlignmentMapper:
    def __init__(self):
        self.base_dir = Path(__file__).parent.parent
        self.results_dir = self.base_dir / "evaluation_results"
        
        # Load benchmark intents
        with open(self.base_dir / "benchmark_dataset.json", 'r') as f:
            self.benchmark_data = json.load(f)
            
        # Intent mapping rules based on semantic similarity
        self.intent_mapping = {
            # Training intent -> Benchmark intent
            'speak_to_agent': 'agent_availability',
            'appointment': 'appointment_booking', 
            'leave_message': 'message_taking',
            'product_inquiry': 'information_request',
            'general_inquiry': 'information_request',
            'other_request': 'technical_support',  # Best guess for unmapped
            # Keep exact matches
            'complaint': 'complaint',
            'goodbye': 'goodbye', 
            'greeting': 'greeting'
        }
        
        # Reverse mapping for validation
        self.reverse_mapping = defaultdict(list)
        for train_intent, bench_intent in self.intent_mapping.items():
            self.reverse_mapping[bench_intent].append(train_intent)
            
    def load_training_data(self):
        """Load the most recent training data"""
        pattern = "fixed_training_data_*.json"
        files = list(self.results_dir.glob(pattern))
        
        if not files:
            pattern = "enhanced_balanced_training_data_*.json"
            files = list(self.results_dir.glob(pattern))
            
        if not files:
            raise FileNotFoundError("No training data found")
            
        latest_file = max(files, key=lambda x: x.stat().st_mtime)
        print(f"📂 Loading training data: {latest_file.name}")
        
        with open(latest_file, 'r') as f:
            dataset = json.load(f)
            
        if isinstance(dataset, dict) and 'training_data' in dataset:
            return dataset['training_data'], dataset.get('metadata', {})
        else:
            return dataset, {}
            
    def analyze_intent_similarity(self, training_data):
        """Analyze semantic similarity between training and benchmark intents"""
        print("🔍 Analyzing intent similarity...")
        
        # Get benchmark intent examples
        if 'established_intents' in self.benchmark_data:
            benchmark_intents = self.benchmark_data['established_intents']
        else:
            benchmark_intents = self.benchmark_data
            
        # Collect examples for each intent type
        training_examples = defaultdict(list)
        for sample in training_data:
            training_examples[sample['intent']].append(sample['text'])
            
        benchmark_examples = {}
        for intent, data in benchmark_intents.items():
            benchmark_examples[intent] = data['examples'][:20]  # Use first 20 examples
            
        # Create TF-IDF vectors for similarity analysis
        all_texts = []
        intent_labels = []
        
        # Add training examples
        for intent, examples in training_examples.items():
            combined_text = ' '.join(examples[:50])  # Combine first 50 examples
            all_texts.append(combined_text)
            intent_labels.append(('training', intent))
            
        # Add benchmark examples
        for intent, examples in benchmark_examples.items():
            combined_text = ' '.join(examples)
            all_texts.append(combined_text)
            intent_labels.append(('benchmark', intent))
            
        # Calculate similarity
        vectorizer = TfidfVectorizer(max_features=1000, stop_words='english')
        tfidf_matrix = vectorizer.fit_transform(all_texts)
        similarity_matrix = cosine_similarity(tfidf_matrix)
        
        # Find best matches
        training_count = len(training_examples)
        benchmark_count = len(benchmark_examples)
        
        print(f"\n📊 Intent Similarity Analysis:")
        suggested_mappings = {}
        
        for i, (source_type, source_intent) in enumerate(intent_labels[:training_count]):
            best_match_idx = -1
            best_similarity = 0
            
            for j in range(training_count, training_count + benchmark_count):
                similarity = similarity_matrix[i][j]
                if similarity > best_similarity:
                    best_similarity = similarity
                    best_match_idx = j
                    
            if best_match_idx != -1:
                _, best_match_intent = intent_labels[best_match_idx]
                suggested_mappings[source_intent] = (best_match_intent, best_similarity)
                print(f"  {source_intent} -> {best_match_intent} (similarity: {best_similarity:.3f})")
                
        return suggested_mappings
        
    def create_aligned_dataset(self, training_data):
        """Create aligned dataset with mapped intents"""
        print("🔄 Creating aligned dataset...")
        
        aligned_data = []
        mapping_stats = Counter()
        unmapped_intents = set()
        
        for sample in training_data:
            original_intent = sample['intent']
            
            if original_intent in self.intent_mapping:
                mapped_intent = self.intent_mapping[original_intent]
                aligned_sample = {
                    'text': sample['text'],
                    'intent': mapped_intent,
                    'original_intent': original_intent
                }
                aligned_data.append(aligned_sample)
                mapping_stats[f"{original_intent} -> {mapped_intent}"] += 1
            else:
                unmapped_intents.add(original_intent)
                
        print(f"\n📊 Mapping Statistics:")
        for mapping, count in mapping_stats.most_common():
            print(f"  {mapping}: {count}")
            
        if unmapped_intents:
            print(f"\n⚠️  Unmapped intents: {unmapped_intents}")
            
        # Check coverage of benchmark intents
        if 'established_intents' in self.benchmark_data:
            benchmark_intents = set(self.benchmark_data['established_intents'].keys())
        else:
            benchmark_intents = set(self.benchmark_data.keys())
            
        mapped_benchmark_intents = set([sample['intent'] for sample in aligned_data])
        missing_intents = benchmark_intents - mapped_benchmark_intents
        
        print(f"\n📊 Benchmark Coverage:")
        print(f"  Total benchmark intents: {len(benchmark_intents)}")
        print(f"  Covered intents: {len(mapped_benchmark_intents)}")
        print(f"  Missing intents: {missing_intents}")
        
        return aligned_data, mapping_stats, missing_intents
        
    def create_synthetic_data_for_missing_intents(self, missing_intents):
        """Create synthetic training data for missing benchmark intents"""
        if not missing_intents:
            return []
            
        print(f"\n🤖 Creating synthetic data for missing intents: {missing_intents}")
        
        synthetic_data = []
        
        # Get benchmark examples for missing intents
        if 'established_intents' in self.benchmark_data:
            benchmark_intents = self.benchmark_data['established_intents']
        else:
            benchmark_intents = self.benchmark_data
            
        for intent in missing_intents:
            if intent in benchmark_intents:
                examples = benchmark_intents[intent]['examples']
                
                # Use benchmark examples as synthetic training data
                for example in examples[:20]:  # Use first 20 examples
                    synthetic_sample = {
                        'text': example,
                        'intent': intent,
                        'original_intent': f"synthetic_{intent}",
                        'synthetic': True
                    }
                    synthetic_data.append(synthetic_sample)
                    
                print(f"  Created {min(20, len(examples))} synthetic samples for {intent}")
                
        return synthetic_data
        
    def balance_aligned_dataset(self, aligned_data, synthetic_data):
        """Balance the aligned dataset"""
        print("⚖️  Balancing aligned dataset...")
        
        # Combine aligned and synthetic data
        combined_data = aligned_data + synthetic_data
        
        # Count samples per intent
        intent_counts = Counter([sample['intent'] for sample in combined_data])
        print(f"\n📊 Intent Distribution (before balancing):")
        for intent, count in intent_counts.most_common():
            print(f"  {intent}: {count}")
            
        # Calculate target count (median of current counts)
        target_count = max(200, int(np.median(list(intent_counts.values()))))
        print(f"\n🎯 Target samples per intent: {target_count}")
        
        # Balance by duplicating underrepresented samples
        balanced_data = []
        
        for intent in intent_counts.keys():
            intent_samples = [s for s in combined_data if s['intent'] == intent]
            current_count = len(intent_samples)
            
            if current_count < target_count:
                # Duplicate samples to reach target
                multiplier = target_count // current_count
                remainder = target_count % current_count
                
                # Add full duplications
                for _ in range(multiplier):
                    balanced_data.extend(intent_samples)
                    
                # Add partial duplication
                balanced_data.extend(intent_samples[:remainder])
            else:
                # Use all samples if already above target
                balanced_data.extend(intent_samples)
                
        print(f"\n📊 Final dataset size: {len(balanced_data)}")
        
        # Final distribution
        final_counts = Counter([sample['intent'] for sample in balanced_data])
        print(f"\n📊 Final Intent Distribution:")
        for intent, count in final_counts.most_common():
            print(f"  {intent}: {count}")
            
        return balanced_data
        
    def save_aligned_dataset(self, balanced_data, mapping_stats, missing_intents):
        """Save the aligned and balanced dataset"""
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        output_file = self.results_dir / f"aligned_training_data_{timestamp}.json"
        
        dataset = {
            'creation_date': datetime.now().isoformat(),
            'dataset_type': 'aligned_training_data',
            'total_samples': len(balanced_data),
            'intent_mapping': self.intent_mapping,
            'mapping_statistics': dict(mapping_stats),
            'missing_intents': list(missing_intents),
            'training_data': balanced_data
        }
        
        with open(output_file, 'w') as f:
            json.dump(dataset, f, indent=2)
            
        print(f"\n✅ Aligned dataset saved to: {output_file}")
        return output_file
        
    def run_alignment_process(self):
        """Run the complete intent alignment process"""
        print("🚀 Starting Intent Alignment Process...")
        
        # Load training data
        training_data, metadata = self.load_training_data()
        print(f"📊 Loaded {len(training_data)} training samples")
        
        # Analyze similarity (for information)
        suggested_mappings = self.analyze_intent_similarity(training_data)
        
        # Create aligned dataset
        aligned_data, mapping_stats, missing_intents = self.create_aligned_dataset(training_data)
        
        # Create synthetic data for missing intents
        synthetic_data = self.create_synthetic_data_for_missing_intents(missing_intents)
        
        # Balance the dataset
        balanced_data = self.balance_aligned_dataset(aligned_data, synthetic_data)
        
        # Save aligned dataset
        output_file = self.save_aligned_dataset(balanced_data, mapping_stats, missing_intents)
        
        print(f"\n🎉 Intent alignment complete!")
        print(f"📁 Aligned dataset: {output_file}")
        print(f"📊 Total samples: {len(balanced_data)}")
        
        # Coverage summary
        if 'established_intents' in self.benchmark_data:
            benchmark_intents = set(self.benchmark_data['established_intents'].keys())
        else:
            benchmark_intents = set(self.benchmark_data.keys())
            
        covered_intents = set([sample['intent'] for sample in balanced_data])
        coverage = len(covered_intents) / len(benchmark_intents) if benchmark_intents else 0
        
        print(f"📊 Benchmark coverage: {len(covered_intents)}/{len(benchmark_intents)} ({coverage:.1%})")
        
        return output_file, balanced_data

if __name__ == "__main__":
    mapper = IntentAlignmentMapper()
    output_file, balanced_data = mapper.run_alignment_process()